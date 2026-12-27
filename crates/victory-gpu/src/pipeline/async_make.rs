//! Pipelines made off the thread that binds them (`docs/vulkan-dynamic-state.md`,
//! step 7).
//!
//! A title's thread that binds a pipeline the host has not made yet used to
//! stop in the driver's compiler until it was done: 10 ms for a UI shader with
//! a cold cache, seconds for the title's big ones (the warm job's p99 was
//! 10.8 s). Now (the default; `VICTORY_ASYNC_PIPELINES=0` is the old way)
//! the first bind starts the compile on a worker and answers "not yet", which is what a bind with no pipeline
//! already is: the draws that use it are dropped until it is ready (the next
//! frame that binds it finds it), instead of the whole frame waiting.
//!
//! **Lanes.** Graphics links, compute compiles and optimised relinks each have
//! their own workers. With one FIFO of 4 workers a world load queued ~600
//! graphics pipelines (GPL fast links, microseconds each) behind compute
//! compiles of seconds each, three workers sat in `create_compute_pipelines`
//! for over 10 s, and every world pass drew nothing: `draws=4864 drawn=0`,
//! 95 % of null binds "still being made on a worker" (`target/loop/mips-4`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use super::async_pool::{existing, pool};
use super::async_queue::Job;

/// Which workers a job runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Lane {
    /// Dedicated fast lane for fullscreen post-process, tonemap, sky, lighting,
    /// TAA2, UI, and other small graphics passes (< 48 KiB combined SPIR-V) so
    /// they never wait behind medium or giant world/mesh shader compiles.
    FastGraphics,
    /// Dedicated 2-worker lane for `GraphicsClass::Lighting` passes >= 48 KiB
    /// (`TL_PS_*`, `TL_PS_NoDir_*`, `PS_TAA2_*`, `ps_sky_*`, point/spot/capsule/
    /// quad lights, `PS_SSSResolve`): compiles 2-way in parallel without ever
    /// routing to `GiantGraphics` or waiting on `big_graphics_compile_lock()`.
    Lighting,
    /// Medium world geometry / mesh graphics pipelines (48..512 KiB SPIR-V):
    /// never touches `big_graphics_compile_lock()`, so 128..512 KiB GBuffer
    /// mesh shaders never stall behind >512 KiB compiles.
    Graphics,
    /// Giant graphics pipelines (>= 512 KiB combined SPIR-V): 2 workers on
    /// their own lane so multi-second compiles serialized on
    /// `big_graphics_compile_lock()` never starve `FastGraphics` or `Graphics`.
    GiantGraphics,
    /// A normal compute pipeline a bind is waiting for (10–50 ms compiles).
    Compute,
    /// Large compute pipelines (16 KiB+ container / 96..512 KiB SPIR-V):
    /// 3 workers so slow 224-512 KiB shaders drain in parallel without
    /// starving core world culling or lighting compute passes while still
    /// bounding peak compiler IR RAM.
    BigCompute,
    /// Compute pipelines whose SPIR-V is giant (> 512 KiB): 2 workers on their
    /// own lane so no other lane waits for them; shaders above 1 MiB serialize
    /// on `big_compile_lock()` so `libnvidia-glcore` never holds two
    /// multi-hundred-MiB compiler IR graphs simultaneously.
    GiantCompute,
    /// Work no bind waits for (an optimised relink of a pipeline that exists). Pinned to the
    /// E-cores like `Warm` (`VICTORY_WARM_CPUS`).
    Background,
    /// In-process background shader warmer (pinned to the E-cores by `topology::pin_idle_worker`
    /// -- `VICTORY_WARM_CPUS=e`, default, `inherit` = the compile-worker policy -- plus `SCHED_IDLE`, yields to
    /// foreground binds and pauses whenever rolling frame p99 exceeds 16.6 ms).
    Warm,
    /// Links of graphics pipelines whose library parts all exist (`VICTORY_LINK_LANE`): a
    /// sub-millisecond job that never waits behind a store import or a compile (w208: 33 pure
    /// links waited 13 ms median, 176 ms worst, in the queue of the lane that was importing).
    /// Declared last so the other lanes keep their indexes.
    Link,
}

impl Lane {
    pub(super) fn index(self) -> usize { self as usize }

    pub(super) fn name(self) -> &'static str {
        match self {
            Lane::FastGraphics => "pipeline-fast",
            Lane::Lighting => "pipeline-light",
            Lane::Graphics => "pipeline",
            Lane::GiantGraphics => "pipeline-giant",
            Lane::Compute => "pipeline-cs",
            Lane::BigCompute => "pipeline-cs-big",
            Lane::GiantCompute => "pipeline-cs-giant",
            Lane::Background => "pipeline-bg",
            Lane::Warm => "pipeline-warm",
            Lane::Link => "pipeline-link",
        }
    }

    /// Workers per lane (foreground default total = 22 == `COMPILE_WORKER_CAP`, the link lane's 2 included).
    pub(super) fn workers(self) -> usize {
        let key = match self {
            Lane::FastGraphics => "fast",
            Lane::Lighting => "lighting",
            Lane::Graphics => "graphics",
            Lane::GiantGraphics => "giant",
            Lane::Compute => "compute",
            Lane::BigCompute => "bigcompute",
            Lane::GiantCompute => "giantcompute",
            Lane::Background => "background",
            Lane::Warm => "warm",
            Lane::Link => "link",
        };
        super::async_workers::configured(key).unwrap_or_else(|| {
            if self.scales_with_cores() {
                super::async_workers::scaled(self.default_workers())
            } else {
                self.default_workers()
            }
        })
    }

    pub(super) fn scales_with_cores(self) -> bool {
        // Cached-link bursts (e.g. 64 PS_TiledWeathering links in 2 ms) queue behind 2 workers
        // and drop frames even with parts ready; scale Link like the small-job lanes.
        matches!(self, Lane::FastGraphics | Lane::Graphics | Lane::Compute | Lane::Link)
    }

    #[cfg(test)]
    pub(super) fn workers_for(self, cores: usize, available_mib: Option<u64>, scale: bool) -> usize {
        let base = self.default_workers();
        if scale && self.scales_with_cores() {
            super::async_workers::scaled_for(base, cores, available_mib)
        } else {
            base
        }
    }

    fn default_workers(self) -> usize {
        match self {
            // Dedicated fast lane for small graphics passes (< 48 KiB SPIR-V).
            Lane::FastGraphics => 3,
            // Dedicated 2-worker lane for `GraphicsClass::Lighting` (>= 48 KiB):
            // caps concurrent `TL_PS_*` compiles at 2 to bound peak PSS while
            // draining ~180 lighting pipelines without GiantGraphics starvation.
            Lane::Lighting => 2,
            // Medium graphics/mesh pipelines (48..512 KiB SPIR-V).
            Lane::Graphics => 3,
            // Giant graphics pipelines (>= 512 KiB non-lighting SPIR-V).
            Lane::GiantGraphics => 2,
            Lane::Compute => 3,
            Lane::BigCompute => 3,
            // 4 workers: up to 3 >1 MiB compiles run at once (`giant_permit`) beside a 0.5-1 MiB one.
            Lane::GiantCompute => 4,
            Lane::Background => 1,
            Lane::Warm => 1,
            Lane::Link => 2,
        }
    }
}

/// Combined SPIR-V below this routes to [`Lane::FastGraphics`].
pub(crate) const FAST_GRAPHICS_SPIRV: usize = 48 * 1024;
/// A single graphics compile above this SPIR-V size takes [`big_graphics_compile_lock`].
/// Kept at 512 KiB so concurrent driver IR graphs of huge shaders never stack up
/// in `other.anon` (+3.4 GiB PSS spike at 1 MiB).
pub(crate) const BIG_GRAPHICS_LOCK_SPIRV: usize = 512 * 1024;
/// Combined SPIR-V at or above this routes mesh pipelines to [`Lane::GiantGraphics`].
/// Aligned with [`BIG_GRAPHICS_LOCK_SPIRV`] (512 KiB) so 128..512 KiB GBuffer
/// mesh pipelines drain in parallel on `Lane::Graphics` instead of stalling
/// behind >512 KiB `big_graphics_compile_lock()` compiles on `Lane::GiantGraphics`.
pub(crate) const GIANT_GRAPHICS_SPIRV: usize = BIG_GRAPHICS_LOCK_SPIRV;
/// Non-mesh `VS+PS` pipelines also stay on `FastGraphics`/`Graphics` up to
/// [`BIG_GRAPHICS_LOCK_SPIRV`] (512 KiB).
pub(crate) const GIANT_NON_MESH_GRAPHICS_SPIRV: usize = BIG_GRAPHICS_LOCK_SPIRV;

/// A single `GraphicsClass::Lighting` compile above this SPIR-V size (1 MiB)
/// serializes on [`big_lighting_compile_lock`] rather than [`big_graphics_compile_lock`],
/// so 550–800 KiB `TL_PS_*` pipelines compile 2-way in parallel on [`Lane::Lighting`]
/// without ever waiting on giant mesh/GBuffer compiles.
pub(crate) const BIG_LIGHTING_LOCK_SPIRV: usize = 1024 * 1024;

/// Target graphics compile lane for a pipeline's combined SPIR-V size, mesh flag,
/// and priority class.
pub(crate) fn graphics_lane_for_spirv(
    combined_spirv_bytes: usize,
    is_mesh: bool,
    class: GraphicsClass,
) -> Lane {
    if combined_spirv_bytes < FAST_GRAPHICS_SPIRV {
        return Lane::FastGraphics;
    }
    if class.is_lighting() {
        return Lane::Lighting;
    }
    let giant = if is_mesh { GIANT_GRAPHICS_SPIRV } else { GIANT_NON_MESH_GRAPHICS_SPIRV };
    if combined_spirv_bytes < giant {
        Lane::Graphics
    } else {
        Lane::GiantGraphics
    }
}

/// Priority class for a graphics pipeline on `FastGraphics`/`Lighting`/`Graphics`/`GiantGraphics`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum GraphicsClass {
    /// Sub-tiered lighting/sky/TAA2 (`0`: primary sunlit/sky/TAA2/local lights,
    /// `1`: other directional `tl_ps_pbr_*`, `2`: `tl_ps_nodir_*` / `vs_tiledlighting`).
    Lighting(u8),
    /// Primary GBuffer geometry (`MS_VS_TransformD`, `PS_DeferredTextured`; Tier 1/2).
    GBuffer,
    /// Particles, decals, shadows, weathering, and other secondary passes (Tier 3).
    Secondary,
}

impl GraphicsClass {
    pub(crate) const fn is_lighting(self) -> bool {
        matches!(self, Self::Lighting(_))
    }
}

/// Classifies a shader name into its graphics priority tier.
pub(crate) fn classify_world_graphics(name: &str) -> GraphicsClass {
    let n = name.to_ascii_lowercase();
    if n.contains("tl_ps_pbr_material_standard")
        || n.contains("tl_ps_nodir_pbr_material_standard")
        || n.contains("ps_taa2_")
        // Keep the final composite and its exposure inputs ahead of secondary
        // draws after translation. The initial front-of-queue boost is lost
        // when a >48 KiB module moves off FastGraphics (46 s in w34-hostfix).
        || n.contains("ps_compositenmb")
        || n.contains("ps_compositenoise")
        || n.contains("ps_calculateexposure")
        || n.contains("ps_resetexposure")
        || n.contains("ps_sky_")
        || n.contains("ps_sssresolve")
        || n.contains("pspointlight")
        || n.contains("psspotlight")
        || n.contains("pscapsulelight")
        || n.contains("psquadlight")
    {
        GraphicsClass::Lighting(0)
    } else if n.contains("tl_ps_pbr_") && !n.contains("_nodir_") {
        GraphicsClass::Lighting(1)
    } else if n.contains("tl_ps_") || n.contains("vs_tiledlighting") {
        GraphicsClass::Lighting(2)
    } else if n.contains("ps_deferredtextured") || n.contains("ms_vs_transformd") {
        GraphicsClass::GBuffer
    } else {
        GraphicsClass::Secondary
    }
}

/// Classifies a shader hash by looking up its title name.
pub(crate) fn graphics_class_for_hash(hash: &str) -> GraphicsClass {
    victory_shaders::names::name_of(hash)
        .map(|name| classify_world_graphics(&name))
        .unwrap_or(GraphicsClass::Secondary)
}

/// Whether a shader name belongs to a critical world lighting, GBuffer, TAA2,
/// or sky graphics pass.
pub(crate) fn is_critical_world_graphics(name: &str) -> bool {
    classify_world_graphics(name) != GraphicsClass::Secondary
}

/// GBuffer shaders at or above this size (e.g. 1.1 MiB `MS_VS_TransformD`
/// taking 95s) drop to Tier 2 so they never starve `< 768 KiB` GBuffer or
/// `TL_PS_PBR_*` lighting shaders.
const MONSTER_GBUFFER_SPIRV: usize = 768 * 1024;
const TIER0_DIR_LIGHTING_OFFSET: usize = 500_000;
const TIER0_NODIR_LIGHTING_OFFSET: usize = 1_000_000;
const TIER1_GBUFFER_OFFSET: usize = 3_000_000;
const TIER2_MONSTER_OFFSET: usize = 10_000_000;
const TIER3_SECONDARY_OFFSET: usize = 20_000_000;

/// Size-ordered tiered queue priority for graphics pipelines:
/// - Tier 0 (`Lighting(0..=2)`): primary sunlit/sky/TAA2 (`0 + bytes`), other directional
///   `tl_ps_pbr_*` (`500_000 + bytes`), `tl_ps_nodir_*`/`vs_tiledlighting` (`1_000_000 + bytes`)
/// - Tier 1 (`GBuffer` `< 768 KiB`): `3_000_000 + spirv_bytes`
/// - Tier 2 (`GBuffer` `>= 768 KiB` monsters): `10_000_000 + spirv_bytes`
/// - Tier 3 (`Secondary`: particles/shadows/decals): `20_000_000 + spirv_bytes`
pub(crate) fn graphics_priority(class: GraphicsClass, spirv_bytes: usize) -> usize {
    match class {
        GraphicsClass::Lighting(0) => spirv_bytes.min(TIER1_GBUFFER_OFFSET - 1),
        GraphicsClass::Lighting(1) => {
            TIER0_DIR_LIGHTING_OFFSET.saturating_add(spirv_bytes).min(TIER1_GBUFFER_OFFSET - 1)
        }
        GraphicsClass::Lighting(_) => {
            TIER0_NODIR_LIGHTING_OFFSET.saturating_add(spirv_bytes).min(TIER1_GBUFFER_OFFSET - 1)
        }
        GraphicsClass::GBuffer if spirv_bytes < MONSTER_GBUFFER_SPIRV => {
            TIER1_GBUFFER_OFFSET.saturating_add(spirv_bytes)
        }
        GraphicsClass::GBuffer => TIER2_MONSTER_OFFSET.saturating_add(spirv_bytes),
        GraphicsClass::Secondary => TIER3_SECONDARY_OFFSET.saturating_add(spirv_bytes.max(1)),
    }
}

/// Returns a heavier lane to re-queue onto when `combined_spirv_bytes` exceeds
/// `current`'s tier, or `None` when `current` should compile the pipeline now.
pub(crate) fn graphics_next_tier(
    current: Lane,
    combined_spirv_bytes: usize,
    is_mesh: bool,
    class: GraphicsClass,
) -> Option<Lane> {
    let target = graphics_lane_for_spirv(combined_spirv_bytes, is_mesh, class);
    match (current, target) {
        (Lane::FastGraphics, Lane::Lighting | Lane::Graphics | Lane::GiantGraphics) => {
            Some(target)
        }
        (Lane::Graphics, Lane::Lighting | Lane::GiantGraphics) => Some(target),
        _ => None,
    }
}

/// Serializes giant compute shader compiles (> 1 MiB SPIR-V) and background
/// LTO relinks so `libnvidia-glcore` does not hold multiple 200-400 MiB IR
/// graphs in `other.anon` simultaneously.
pub(crate) fn big_compile_lock() -> super::big_gate::Guard {
    super::big_gate::COMPUTE.enter()
}

/// Serializes foreground giant non-lighting graphics/mesh shader compiles
/// separately from [`big_compile_lock`] and [`big_lighting_compile_lock`].
pub(crate) fn big_graphics_compile_lock() -> super::big_gate::Guard {
    super::big_gate::GRAPHICS.enter()
}

/// Serializes >1 MiB `GraphicsClass::Lighting` compiles only against each other,
/// never behind [`big_graphics_compile_lock`].
pub(crate) fn big_lighting_compile_lock() -> super::big_gate::Guard {
    super::big_gate::LIGHTING.enter()
}

/// Acquires the large-shader compile lock for a graphics stage when required.
/// `GraphicsClass::Lighting` never takes [`big_graphics_compile_lock`].
pub(crate) fn graphics_compile_lock(
    class: GraphicsClass,
    spirv_bytes: usize,
) -> Option<super::big_gate::Guard> {
    match class {
        GraphicsClass::Lighting(_) => {
            (spirv_bytes > BIG_LIGHTING_LOCK_SPIRV).then(big_lighting_compile_lock)
        }
        GraphicsClass::GBuffer | GraphicsClass::Secondary => {
            (spirv_bytes > BIG_GRAPHICS_LOCK_SPIRV).then(big_graphics_compile_lock)
        }
    }
}

/// While non-zero the compute lanes take nothing from their queues.
pub(super) static COMPUTE_HOLD: AtomicUsize = AtomicUsize::new(0);

/// Holds the compute lanes' workers back until dropped. The boot warmer
/// queues ~1000 compute pipelines in rpf order; a worker that popped the first
/// one found an empty queue and started whatever came first (a ray-tracing
/// resolve, 1 MiB of SPIR-V) ahead of everything queued a millisecond later,
/// and the 2 giant workers were busy for the first minute. Held, the queue is
/// complete before the first pop and the priority order applies from job one.
pub(crate) struct ComputeHold;

pub(crate) fn hold_compute() -> ComputeHold {
    COMPUTE_HOLD.fetch_add(1, Ordering::AcqRel);
    ComputeHold
}

impl Drop for ComputeHold {
    fn drop(&mut self) {
        COMPUTE_HOLD.fetch_sub(1, Ordering::AcqRel);
        for lane in [Lane::Compute, Lane::BigCompute, Lane::GiantCompute] {
            if let Some(pool) = existing(lane) {
                pool.ready.notify_all();
            }
        }
    }
}

/// Whether compiles run on workers: the default; `VICTORY_ASYNC_PIPELINES=0`
/// makes the binding thread wait for the compiler, the old way.
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_async_enabled(&ON),
    }
}

#[cold]
fn init_async_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_ASYNC_PIPELINES").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Runs `job` on a graphics worker, in the order jobs arrive.
pub(crate) fn submit(job: Job) {
    submit_to(Lane::Graphics, job);
}

/// Runs `job` on the dedicated `FastGraphics` lane so fullscreen post-process,
/// tonemap, and present composite passes never wait behind world-geometry or
/// mesh shader compiles.
pub(crate) fn submit_front(job: Job) {
    let pool = pool(Lane::FastGraphics);
    pool.queue.lock().push_front(job);
    pool.ready.notify_one();
}

/// `VICTORY_LINK_LANE=0` = a bind whose parts exist goes to the front of the fast lane (the old way).
pub(crate) fn link_lane() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_LINK_LANE").is_some_and(|v| v == "0"))
}

/// Runs a link whose parts are all made: on [`Lane::Link`] (front), or as `submit_front` did
/// with `VICTORY_LINK_LANE=0`.
pub(crate) fn submit_link(job: Job) {
    if !link_lane() {
        return submit_front(job);
    }
    let pool = pool(Lane::Link);
    pool.queue.lock().push_front(job);
    pool.ready.notify_one();
}

/// Compile jobs running on any lane now (foreground and warm).
pub(crate) fn active() -> usize {
    ACTIVE_COMPILERS.load(Ordering::Relaxed)
}

/// Current queued job count for `lane` (excluding jobs currently running on workers).
pub(crate) fn pending(lane: Lane) -> u64 {
    existing(lane).map_or(0, |pool| pool.queue.lock().len() as u64)
}

/// `(wanted, deferred)` queued on the foreground lanes (`Queue::split`).
pub(crate) fn pending_split() -> (u64, u64) {
    let each = FOREGROUND.map(|l| existing(l).map_or((0, 0), |p| p.queue.lock().split()));
    each.iter().fold((0, 0), |(w, d), &(a, b)| (w + a as u64, d + b as u64))
}

/// Runs `job` on a worker of `lane`, in the order that lane's jobs arrive.
pub(crate) fn submit_to(lane: Lane, job: Job) {
    submit_prioritized(lane, usize::MAX, job);
}

/// Runs `job` on a worker of `lane`, scheduling smaller `priority` values first
/// (with FIFO tie-breaking) so short compiles are not starved behind giant ones.
pub(crate) fn submit_prioritized(lane: Lane, priority: usize, job: Job) {
    let pool = pool(lane);
    pool.queue.lock().push(priority, None, job);
    pool.ready.notify_one();
}

/// Runs `job` on a worker of `lane`, dynamically boosting jobs whose shader
/// continues to be bound every frame while waiting in the queue.
pub(crate) fn submit_with_binds(lane: Lane, priority: usize, binds: Arc<AtomicU64>, job: Job) {
    submit_permit_job(lane, priority, binds, false, job);
}

/// [`submit_with_binds`] for a graphics build; `cheap` = its pipeline is in
/// the warm book (`super::known_hot`), so an idle worker of another lane may
/// take it while this lane's workers are stuck (`super::lane_borrow`).
pub(crate) fn submit_graphics(lane: Lane, priority: usize, binds: Arc<AtomicU64>, cheap: bool, job: Job) {
    let pool = pool(lane);
    let cheap_queued = {
        let mut queue = pool.queue.lock();
        queue.push_graphics(priority, Some(binds), cheap, job);
        queue.cheap_len()
    };
    pool.ready.notify_one();
    if cheap && super::lane_borrow::should_nudge(cheap_queued) {
        super::async_pool::nudge_borrowers(lane);
    }
}

/// [`submit_with_binds`]; `needs_permit` = the job compiles under a
/// `giant_permit` (its worker takes one with the job, `Queue::pop_reserving`).
pub(crate) fn submit_permit_job(lane: Lane, priority: usize, binds: Arc<AtomicU64>, needs_permit: bool, job: Job) {
    let pool = pool(lane);
    pool.queue.lock().push_job(priority, Some(binds), needs_permit, job);
    pool.ready.notify_one();
}

/// Rolling 1-second frame-time p99 threshold above which `Lane::Warm` pauses.
const P99_BUDGET_US: u64 = 16_600;
/// Total compile-worker concurrency cap (counted across foreground + warm).
const COMPILE_WORKER_CAP: usize = 22;

static P99_US: AtomicU64 = AtomicU64::new(0);
pub(super) static FOREGROUND_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static ACTIVE_COMPILERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct FrameWindow {
    hist: hdrhistogram::Histogram<u64>,
    started: std::time::Instant,
}

static FRAME_WINDOW: OnceLock<Mutex<FrameWindow>> = OnceLock::new();

fn frame_window() -> &'static Mutex<FrameWindow> {
    FRAME_WINDOW.get_or_init(|| {
        let hist = hdrhistogram::Histogram::<u64>::new_with_bounds(1, 1_000_000, 3)
            .expect("valid histogram bounds");
        Mutex::new(FrameWindow {
            hist,
            started: std::time::Instant::now(),
        })
    })
}

/// The lanes a bind waits on (not `Background` / `Warm`).
const FOREGROUND: [Lane; 8] = [
    Lane::FastGraphics, Lane::Lighting, Lane::Graphics, Lane::GiantGraphics, Lane::Compute, Lane::BigCompute, Lane::GiantCompute,
    Lane::Link,
];

pub(super) fn is_foreground(lane: Lane) -> bool {
    FOREGROUND.contains(&lane)
}

/// Whether foreground pipeline workers currently hold active or queued compiles,
/// used by background CPU warming ([`super::boot_warm`]) and [`Lane::Warm`] to
/// yield immediately.
pub(crate) fn foreground_busy() -> bool {
    FOREGROUND_ACTIVE.load(Ordering::Relaxed) > 0 || FOREGROUND.into_iter().any(|l| pending(l) > 0)
}

/// Whether a graphics lane has queued or running work. The boot warmer yields to
/// this and not to [`foreground_busy`]: the primed compute queue is hundreds
/// deep for minutes, and a warmer that waited for it translated nothing.
pub(crate) fn graphics_busy() -> bool {
    [Lane::FastGraphics, Lane::Lighting, Lane::Graphics, Lane::GiantGraphics, Lane::Link]
        .into_iter()
        .any(|l| pending(l) > 0)
}

/// Records the latest presented frame duration in milliseconds into the
/// rolling 1-second `hdrhistogram` window used to pace [`Lane::Warm`].
pub fn note_frame_ms(ms: f64) {
    let us = (ms.max(0.001) * 1000.0).round().clamp(1.0, 1_000_000.0) as u64;
    let mut win = frame_window().lock();
    if win.started.elapsed() >= std::time::Duration::from_secs(1) && !win.hist.is_empty() {
        P99_US.store(win.hist.value_at_quantile(0.99), Ordering::Relaxed);
        win.hist.reset();
        win.started = std::time::Instant::now();
    }
    let _ = win.hist.record(us);
    if win.hist.len() >= 4 {
        P99_US.store(win.hist.value_at_quantile(0.99), Ordering::Relaxed);
    }
}

/// Latest rolling 1-second frame-time p99 in milliseconds.
pub fn frame_p99_ms() -> f64 {
    P99_US.load(Ordering::Relaxed) as f64 / 1000.0
}

pub(crate) fn p99_exceeds_budget() -> bool {
    P99_US.load(Ordering::Relaxed) > P99_BUDGET_US
}

pub(crate) fn set_idle_priority() { crate::host_os::idle_priority() }

#[cfg(test)]
#[path = "async_make_hold_tests.rs"]
mod hold_tests;
#[cfg(test)]
#[path = "async_make_tests.rs"]
mod tests;
