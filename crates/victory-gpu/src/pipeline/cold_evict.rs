//! Cold eviction of binary-store-backed `VkPipeline`s via [`crate::remap::retire`].
//! Reloads happen transparently from the store on rebind (`VICTORY_PIPELINE_STORE=binary`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use victory_vulkan::pipeline::Pipeline;

mod budget_v2;
mod pressure;
mod sweeper;

/// Cached `VICTORY_MEM_BUDGET_V2` switch (default off; `1|on|true`).
#[inline]
pub(crate) fn mem_budget_v2() -> bool {
    budget_v2::enabled()
}

/// Returns latched `(world_entered_frame, world_entered_ms)` once in world.
pub(crate) fn world_entered_info() -> Option<(u64, u64)> {
    let (wf, wm) = world_entered(crate::frame::current(), now_ms(), super::bg_world::world_now());
    (wf != 0).then_some((wf, wm))
}

/// Monotonic milliseconds since first call, plus 1 (shared across budget modules).
#[inline]
pub(crate) fn monotonic_ms() -> u64 {
    now_ms()
}

/// Slot lifecycle states for evictable pipeline slots (compute and graphics).
pub(super) const STATE_EMPTY: u8 = 0;
pub(super) const STATE_READY: u8 = 1;
pub(super) const STATE_REFUSED: u8 = 2;
pub(super) const STATE_EVICTING: u8 = 3;

/// Default frame idle threshold before a previously-bound binary-store-backed
/// pipeline is evicted (`w242` proved `300` doubled reloads `132 -> 288`; `600`
/// matches `w241` while never-bound pipelines still evict aggressively at `150`).
pub(super) const DEFAULT_EVICT_FRAMES: u64 = 600;
/// Minimum wall-clock idle duration (ms) during boot so fast 800 FPS splash/loading
/// screens (~20-25 s) never evict primed gameplay pipelines right before world entry.
pub(super) const MIN_IDLE_MS: u64 = 30_000;
/// Default minimum wall-clock idle duration (ms) for previously-bound pipelines
/// once in steady-state gameplay (`30 s` avoids the `15 s` active-scene thrash seen in `w242`).
pub(super) const DEFAULT_STEADY_IDLE_MS: u64 = 30_000;
/// Default monotonic uptime (ms) after which steady-state idle thresholds apply
/// even before `bg_world::world_now()` flips.
pub(super) const DEFAULT_STEADY_AFTER_MS: u64 = 40_000;
/// Never-bound primed/prelinked pipelines keep an aggressive cap in steady state.
const NEVER_BOUND_MAX_FRAMES: u64 = 150;
const NEVER_BOUND_MAX_MS: u64 = 10_000;
/// Default host PSS threshold (MiB) above which cold eviction tightens its idle
/// thresholds to shed cold compute/whole/linked pipelines before exceeding the
/// 13.5 GiB Series X budget (`VICTORY_PIPELINE_COLD_EVICT_PRESSURE_PSS_MIB`; `0` disables).
pub(super) const DEFAULT_PRESSURE_PSS_MIB: u64 = 10_240;
/// Tighter frame threshold while host PSS >= pressure threshold
/// (`VICTORY_PIPELINE_COLD_EVICT_PRESSURE_FRAMES`).
pub(super) const DEFAULT_PRESSURE_FRAMES: u64 = 300;
/// Tighter wall-clock idle duration (ms) while host PSS >= pressure threshold
/// (`VICTORY_PIPELINE_COLD_EVICT_PRESSURE_IDLE_MS`).
pub(super) const DEFAULT_PRESSURE_IDLE_MS: u64 = 15_000;
/// Tighter never-bound thresholds once in-world and under PSS pressure.
const PRESSURE_NEVER_BOUND_FRAMES: u64 = 60;
const PRESSURE_NEVER_BOUND_MS: u64 = 5_000;
/// Minimum frame gap between global eviction sweeps.
const SWEEP_EVERY_FRAMES: u64 = 30;
/// After this many cold-evict reloads on the same slot, pin it for the run so
/// scene-active pipelines never thrash-reload (`0 -> 1x`, `1 -> 2x`, `2 -> 4x`, `3 -> pinned`).
pub(super) const MAX_RELOADS_BEFORE_PIN: u8 = 3;

static EVICTED_COMPUTE: AtomicU64 = AtomicU64::new(0);
static EVICTED_GRAPHICS: AtomicU64 = AtomicU64::new(0);
static EVICTED_NEVER_BOUND: AtomicU64 = AtomicU64::new(0);
static PARTS_EVICTED: AtomicU64 = AtomicU64::new(0);
static RELOADED: AtomicU64 = AtomicU64::new(0);
static PINNED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);
static PRESSURE_SWEEPS: AtomicU64 = AtomicU64::new(0);
static TRIMS: AtomicU64 = AtomicU64::new(0);
static TRIM_DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static NEXT_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);
static WORLD_ENTERED_FRAME: AtomicU64 = AtomicU64::new(0);
static WORLD_ENTERED_MS: AtomicU64 = AtomicU64::new(0);

fn world_entered(now_frame: u64, now_ms: u64, in_world: bool) -> (u64, u64) {
    if !in_world {
        return (
            WORLD_ENTERED_FRAME.load(Relaxed),
            WORLD_ENTERED_MS.load(Relaxed),
        );
    }
    let wf = match WORLD_ENTERED_FRAME.compare_exchange(
        0,
        now_frame.max(1),
        std::sync::atomic::Ordering::AcqRel,
        Relaxed,
    ) {
        Ok(_) => now_frame.max(1),
        Err(prev) => prev,
    };
    let wm = match WORLD_ENTERED_MS.compare_exchange(
        0,
        now_ms.max(1),
        std::sync::atomic::Ordering::AcqRel,
        Relaxed,
    ) {
        Ok(_) => now_ms.max(1),
        Err(prev) => prev,
    };
    (wf, wm)
}

fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("pipeline.cold_evicted_compute".to_owned(), EVICTED_COMPUTE.load(Relaxed)));
    out.push(("pipeline.cold_evicted_graphics".to_owned(), EVICTED_GRAPHICS.load(Relaxed)));
    out.push(("pipeline.cold_evicted_never_bound".to_owned(), EVICTED_NEVER_BOUND.load(Relaxed)));
    out.push(("pipeline.parts_evicted".to_owned(), PARTS_EVICTED.load(Relaxed)));
    out.push(("pipeline.cold_reloaded".to_owned(), RELOADED.load(Relaxed)));
    out.push(("pipeline.cold_evict_pinned".to_owned(), PINNED.load(Relaxed)));
    out.push(("pipeline.cold_destroyed".to_owned(), DESTROYED.load(Relaxed)));
    out.push(("pipeline.cold_evict_pressure_sweeps".to_owned(), PRESSURE_SWEEPS.load(Relaxed)));
    out.push(("pipeline.cold_evict_trims".to_owned(), TRIMS.load(Relaxed)));
    budget_v2::fields(out);
}

/// `VICTORY_PIPELINE_KEEP_USED` (default on; `=0` = a used graphics pipeline that idles is dropped too;
/// under `VICTORY_MEM_BUDGET_V2=1`, stays on unless `VICTORY_MEM_BUDGET_V2_EVICT_PIPELINES=1` is also set).
/// Dropping one risks NVIDIA `[vkrt] Analysis` UAF (`linked/evict.rs:36`) and loses draws while reloading.
pub(super) fn keep_used() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_KEEP_USED").ok();
        budget_v2::keep_used_from(
            raw.as_deref(),
            budget_v2::enabled(),
            budget_v2::evict_pipelines_enabled(),
        )
    })
}

#[inline]
pub(super) fn evict_frames_from(raw: Option<&str>) -> u64 {
    env_u64_from(raw, DEFAULT_EVICT_FRAMES)
}

#[inline]
fn env_u64_from(raw: Option<&str>, default: u64) -> u64 {
    raw.map(str::trim).filter(|s| !s.is_empty()).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// `VICTORY_PIPELINE_COLD_EVICT_FRAMES` (default `600`, `0` disables; `300` restores Wave 20-D).
#[inline]
pub(super) fn evict_frames() -> u64 {
    static N: AtomicU64 = AtomicU64::new(u64::MAX);
    let v = N.load(Relaxed);
    if v != u64::MAX {
        return v;
    }
    init_evict_frames(&N)
}

#[cold]
fn init_evict_frames(cell: &AtomicU64) -> u64 {
    register_counters();
    let raw = std::env::var("VICTORY_PIPELINE_COLD_EVICT_FRAMES").ok();
    let v = evict_frames_from(raw.as_deref());
    cell.store(v, Relaxed);
    v
}

/// `VICTORY_PIPELINE_COLD_EVICT_STEADY_IDLE_MS` (default `30_000`; `15_000` restores Wave 20-D).
fn steady_idle_ms() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_COLD_EVICT_STEADY_IDLE_MS").ok();
        env_u64_from(raw.as_deref(), DEFAULT_STEADY_IDLE_MS)
    })
}

/// `VICTORY_PIPELINE_COLD_EVICT_STEADY_AFTER_MS` (default `40_000`).
fn steady_after_ms() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_COLD_EVICT_STEADY_AFTER_MS").ok();
        env_u64_from(raw.as_deref(), DEFAULT_STEADY_AFTER_MS)
    })
}

/// `VICTORY_PIPELINE_COLD_EVICT_PRESSURE_PSS_MIB` (default `10_240`, `0` disables).
fn pressure_pss_mib() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_COLD_EVICT_PRESSURE_PSS_MIB").ok();
        env_u64_from(raw.as_deref(), DEFAULT_PRESSURE_PSS_MIB)
    })
}

/// `VICTORY_PIPELINE_COLD_EVICT_PRESSURE_FRAMES` (default `300`).
fn pressure_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_COLD_EVICT_PRESSURE_FRAMES").ok();
        env_u64_from(raw.as_deref(), DEFAULT_PRESSURE_FRAMES).max(1)
    })
}

/// `VICTORY_PIPELINE_COLD_EVICT_PRESSURE_IDLE_MS` (default `15_000`).
fn pressure_idle_ms() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_COLD_EVICT_PRESSURE_IDLE_MS").ok();
        env_u64_from(raw.as_deref(), DEFAULT_PRESSURE_IDLE_MS).max(1)
    })
}

/// `VICTORY_PIPELINE_COLD_EVICT_TRIM` (default on; `=0` disables coalesced `arena::trim_soon()`
/// after retired pipelines are destroyed).
fn trim_on_drop_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_PIPELINE_COLD_EVICT_TRIM")
            .map_or(true, |v| v.trim() != "0")
    })
}

/// Monotonic milliseconds since first call, plus 1 (0 means "never stamped").
#[inline]
pub(super) fn now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Whether a pipeline last bound at `(last_frame, last_ms)` is cold at `(now_frame, now_ms)`.
#[inline]
pub(super) fn is_cold(
    now_frame: u64,
    last_frame: u64,
    max_idle_frames: u64,
    now_ms: u64,
    last_ms: u64,
    min_idle_ms: u64,
) -> bool {
    max_idle_frames != 0
        && now_frame.saturating_sub(last_frame) >= max_idle_frames
        && now_ms.saturating_sub(last_ms) >= min_idle_ms
}

/// Sweep parameters computed once per global eviction pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Policy {
    pub(super) now_frame: u64,
    pub(super) max_idle_frames: u64,
    pub(super) now_ms: u64,
    pub(super) min_idle_ms: u64,
    pub(super) never_bound_frames: u64,
    pub(super) never_bound_ms: u64,
    pub(super) world_entered_frame: u64,
    pub(super) world_entered_ms: u64,
    pub(super) under_pressure: bool,
}

impl Policy {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        now_frame: u64,
        max_idle_frames: u64,
        now_ms: u64,
        in_world: bool,
        steady_after_ms: u64,
        steady_idle_ms: u64,
        world_entered_frame: u64,
        world_entered_ms: u64,
    ) -> Self {
        Self::build_with_pressure(
            now_frame,
            max_idle_frames,
            now_ms,
            in_world,
            steady_after_ms,
            steady_idle_ms,
            world_entered_frame,
            world_entered_ms,
            false,
            DEFAULT_PRESSURE_FRAMES,
            DEFAULT_PRESSURE_IDLE_MS,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_with_pressure(
        now_frame: u64,
        max_idle_frames: u64,
        now_ms: u64,
        in_world: bool,
        steady_after_ms: u64,
        steady_idle_ms: u64,
        world_entered_frame: u64,
        world_entered_ms: u64,
        under_pressure: bool,
        pressure_frames: u64,
        pressure_idle_ms: u64,
    ) -> Self {
        // Latch world entry once seen so a transient dip below 200 draws/frame
        // (cutscene/pause/loading hiccup) does not suspend never-bound eviction.
        let has_entered_world = in_world || world_entered_frame != 0;
        let steady = has_entered_world || now_ms > steady_after_ms;
        // When host PSS reaches the pressure threshold in steady state, tighten
        // thresholds to shed cold compute/whole/linked pipelines before hitting
        // the 13.5 GiB Series X budget (reloads stay protected by exponential
        // backoff and pinning at `MAX_RELOADS_BEFORE_PIN`).
        let (eff_max_frames, eff_min_ms, eff_never_frames, eff_never_ms) = if under_pressure && steady {
            (
                max_idle_frames.min(pressure_frames),
                steady_idle_ms.min(pressure_idle_ms),
                max_idle_frames.min(PRESSURE_NEVER_BOUND_FRAMES),
                steady_idle_ms.min(PRESSURE_NEVER_BOUND_MS),
            )
        } else {
            (
                max_idle_frames,
                if steady { steady_idle_ms } else { MIN_IDLE_MS },
                max_idle_frames.min(NEVER_BOUND_MAX_FRAMES),
                steady_idle_ms.min(NEVER_BOUND_MAX_MS),
            )
        };
        // Primed never-bound pipelines must NEVER be evicted before the title enters
        // the world (slow boots > 40 s otherwise evict all ~700 primed compute
        // pipelines right before gameplay starts), and once in-world their idle clock
        // starts at world entry rather than boot prime time.
        let (never_bound_frames, never_bound_ms) = if has_entered_world {
            (eff_never_frames, eff_never_ms)
        } else {
            (0, MIN_IDLE_MS)
        };
        Self {
            now_frame,
            max_idle_frames: eff_max_frames,
            now_ms,
            min_idle_ms: eff_min_ms,
            never_bound_frames,
            never_bound_ms,
            world_entered_frame,
            world_entered_ms,
            under_pressure: under_pressure && steady,
        }
    }

    #[inline]
    pub(super) fn is_cold_for(self, last_frame: u64, last_ms: u64, ever_bound: bool) -> bool {
        self.is_cold_with_backoff(last_frame, last_ms, ever_bound, 0)
    }

    /// Checks whether a slot is cold, applying exponential idle-threshold backoff
    /// (`1x`, `2x`, `4x`) after previous reloads and pinning once
    /// `reload_count >= MAX_RELOADS_BEFORE_PIN`.
    #[inline]
    pub(super) fn is_cold_with_backoff(
        self,
        last_frame: u64,
        last_ms: u64,
        ever_bound: bool,
        reload_count: u8,
    ) -> bool {
        if reload_count >= MAX_RELOADS_BEFORE_PIN {
            return false;
        }
        if ever_bound
            && budget_v2::enabled()
            && budget_v2::evict_pipelines_enabled()
            && budget_v2::is_boot_only_cold(self, last_frame, last_ms, reload_count)
        {
            return true;
        }
        let mult = 1u64 << reload_count;
        if ever_bound {
            is_cold(
                self.now_frame,
                last_frame,
                self.max_idle_frames.saturating_mul(mult),
                self.now_ms,
                last_ms,
                self.min_idle_ms.saturating_mul(mult),
            )
        } else {
            is_cold(
                self.now_frame,
                last_frame.max(self.world_entered_frame),
                self.never_bound_frames.saturating_mul(mult),
                self.now_ms,
                last_ms.max(self.world_entered_ms),
                self.never_bound_ms.saturating_mul(mult),
            )
        }
    }
}

/// Records that a compute pipeline was cold-evicted and retired.
#[inline]
pub(super) fn note_evicted_compute(n: u64) {
    register_counters();
    if n > 0 {
        EVICTED_COMPUTE.fetch_add(n, Relaxed);
    }
}

/// Records that a graphics pipeline was cold-evicted and retired.
#[inline]
pub(super) fn note_evicted_graphics(n: u64) {
    register_counters();
    if n > 0 {
        EVICTED_GRAPHICS.fetch_add(n, Relaxed);
    }
}

/// Records how many evicted pipelines had never been bound before eviction.
#[inline]
pub(super) fn note_evicted_never_bound(n: u64) {
    register_counters();
    if n > 0 {
        EVICTED_NEVER_BOUND.fetch_add(n, Relaxed);
    }
}

/// Records that a GPL library part was evicted and retired.
#[inline]
pub(super) fn note_part_evicted() {
    register_counters();
    PARTS_EVICTED.fetch_add(1, Relaxed);
}

/// Records that a cold-evicted pipeline was reloaded upon re-bind, and bumps the
/// slot's saturating reload counter (returning whether the slot just became pinned).
#[inline]
pub(super) fn note_slot_reloaded(reload_count: &std::sync::atomic::AtomicU8) -> bool {
    register_counters();
    RELOADED.fetch_add(1, Relaxed);
    #[allow(deprecated)]
    let prev = reload_count
        .fetch_update(std::sync::atomic::Ordering::AcqRel, Relaxed, |c| {
            Some(c.saturating_add(1))
        })
        .unwrap_or(MAX_RELOADS_BEFORE_PIN);
    let newly_pinned = prev < MAX_RELOADS_BEFORE_PIN && prev.saturating_add(1) >= MAX_RELOADS_BEFORE_PIN;
    if newly_pinned {
        PINNED.fetch_add(1, Relaxed);
    }
    newly_pinned
}

/// Deferred destructor wrapper sent to [`crate::remap::retire`].
/// Dropping the last `Arc<Pipeline>` here calls `vkDestroyPipeline` only after
/// the graphics queue is past `MARGIN` submissions and async compute drained.
struct RetiredPipeline(Option<Arc<Pipeline>>);

impl Drop for RetiredPipeline {
    fn drop(&mut self) {
        let last_owner = self.0.as_ref().is_some_and(|p| Arc::strong_count(p) == 1);
        let had_pipeline = self.0.take().is_some();
        if had_pipeline {
            DESTROYED.fetch_add(1, Relaxed);
        }
        if last_owner {
            TRIM_DIRTY.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Retires an evicted `Pipeline` through the timeline-safe deferred destroy queue.
pub(super) fn retire_pipeline(pipeline: Arc<Pipeline>) {
    crate::remap::retire(Box::new(RetiredPipeline(Some(pipeline))));
}

/// Whether the live device has the binary pipeline store active (cached once true/false).
pub(super) fn binary_store_active() -> bool {
    static STATE: AtomicUsize = AtomicUsize::new(0); // 0 = unknown, 1 = off, 2 = active
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let Some(queue) = crate::record::shared_if_open() else {
                return false;
            };
            let on = victory_vulkan::pipeline_binary::active(queue.device());
            STATE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Called from hot bind paths when `frame` advances; at most one sweep is asked for
/// every [`SWEEP_EVERY_FRAMES`] frames once `now_frame >= max_idle.min(NEVER_BOUND_MAX_FRAMES)`.
#[inline]
pub(super) fn maybe_sweep(now_frame: u64) {
    let max_idle = evict_frames();
    if max_idle == 0 || now_frame < max_idle.min(NEVER_BOUND_MAX_FRAMES) {
        return;
    }
    let next = NEXT_SWEEP_FRAME.load(Relaxed);
    if now_frame < next {
        return;
    }
    ask_sweep(now_frame, next);
}

#[cold]
fn ask_sweep(now_frame: u64, observed_next: u64) {
    if !binary_store_active() {
        return;
    }
    let target = now_frame.saturating_add(SWEEP_EVERY_FRAMES);
    if NEXT_SWEEP_FRAME
        .compare_exchange(observed_next, target, std::sync::atomic::Ordering::AcqRel, Relaxed)
        .is_err()
    {
        return;
    }
    sweeper::ask(now_frame);
}

/// One sweep over every pipeline slot, on the sweeper thread.
fn sweep(now_frame: u64) {
    static PRESSURE: parking_lot::Mutex<Option<pressure::Gate>> = parking_lot::Mutex::new(None);
    if trim_on_drop_enabled() && TRIM_DIRTY.swap(false, std::sync::atomic::Ordering::AcqRel) {
        TRIMS.fetch_add(1, Relaxed);
        victory_core::arena::trim_soon();
    }
    let ms = now_ms();
    let in_world = super::bg_world::world_now();
    let (wf, wm) = world_entered(now_frame, ms, in_world);
    let under_pressure = PRESSURE.lock().get_or_insert_default().over(
        pressure_pss_mib(),
        Instant::now(),
        || crate::host_os::own_resident_mib().map(|(rss, _)| rss),
        crate::host_os::own_pss_mib,
    );
    let policy = Policy::build_with_pressure(
        now_frame,
        evict_frames(),
        ms,
        in_world,
        steady_after_ms(),
        steady_idle_ms(),
        wf,
        wm,
        under_pressure,
        pressure_frames(),
        pressure_idle_ms(),
    );
    let policy = if budget_v2::enabled() {
        budget_v2::note_sweep();
        if budget_v2::evict_pipelines_enabled() {
            budget_v2::apply_policy(policy)
        } else {
            budget_v2::note_pipeline_evict_blocked();
            policy
        }
    } else {
        policy
    };
    if policy.under_pressure {
        PRESSURE_SWEEPS.fetch_add(1, Relaxed);
    }
    let compute = super::compute::evict_cold(policy);
    let graphics = super::vulkan::evict_cold(policy);
    if compute > 0 || graphics > 0 {
        tracing::info!(
            frame = now_frame,
            compute,
            graphics,
            max_idle = policy.max_idle_frames,
            min_idle_ms = policy.min_idle_ms,
            never_bound_frames = policy.never_bound_frames,
            never_bound_ms = policy.never_bound_ms,
            under_pressure = policy.under_pressure,
            total_compute = EVICTED_COMPUTE.load(Relaxed),
            total_graphics = EVICTED_GRAPHICS.load(Relaxed),
            total_never_bound = EVICTED_NEVER_BOUND.load(Relaxed),
            reloaded = RELOADED.load(Relaxed),
            pinned = PINNED.load(Relaxed),
            pressure_sweeps = PRESSURE_SWEEPS.load(Relaxed),
            trims = TRIMS.load(Relaxed),
            "cold-evicted binary-store-backed pipelines to deferred retire queue"
        );
    }
}

#[cfg(test)]
mod tests;
