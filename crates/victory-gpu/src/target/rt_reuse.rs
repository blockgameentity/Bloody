//! Cold GPU-written render-target reclamation & fence-synchronized reuse
//! ledger (`VICTORY_MEM_BUDGET_V2=1`, default OFF).
//!
//! Audit of `r200-w5-rt-all/alias-census.tsv` (frame 11,376, `6.10 GiB` across
//! `1,050` writable targets) showed:
//! - Active working set (age `0..60` frames): `409` images, `3.23 GiB`.
//! - Pre-world (`last_use < first_world_frame`): `489` images, **`2.27 GiB`**,
//!   of which `142` single-mip, single-layer 2D targets `>= 1 MiB` (mostly
//!   `3840x2160` splash/loading/menu buffers idle ~9,000 frames) total
//!   **`2.05 GiB`** (`90.3%` of all pre-world RT bytes).
//!
//! Only runs when `VICTORY_MEM_BUDGET_V2` is enabled. Protects:
//! - Every read-only uploaded target (`UPLOADED`, owned by `readonly_cap`),
//! - Every small LUT, cubemap, array, mip-chained, 1D, or 3D target,
//! - Every shared `VkImage` / aliased `TrackedImage` / UAV-twin owner,
//! - Every mapped, in-flight (`!prep::quiet`), or GPU-copied target,
//! - Any target recreated after a prior eviction (permanently pinned so a
//!   persistent buffer is never evicted twice).
//!
//! Eviction NEVER destroys a `VkImage` synchronously: every victim goes through
//! `made::retire` -> `crate::remap::retire`, and [`PoolLedger`] tracks its
//! `(due_gfx, due_compute)` fence pair until both queues have retired past it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Relaxed}};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{DESCRIPTIONS, TARGETS, UPLOADED};

/// Minimum frames between cold RT sweeps.
const SWEEP_EVERY_FRAMES: u64 = 64;
/// Maximum pre-world cold RTs retired per sweep (drains splash/menu 4K buffers quickly).
pub(super) const MAX_RECLAIM_PRE_WORLD_PER_SWEEP: usize = 32;
/// Maximum in-world cold transient RTs retired per sweep (keeps frame pacing flat).
pub(super) const MAX_RECLAIM_STEADY_PER_SWEEP: usize = 16;
/// Minimum allocation size (bytes) eligible for cold RT reclamation.
/// Keeps small BRDF LUTs, SH probes, and exposure buffers pinned forever.
pub(super) const MIN_RT_BYTES: u64 = 1 << 20;
/// Grace period after world entry before pre-world transient RTs may be evicted.
pub(super) const PRE_WORLD_GRACE_FRAMES: u64 = 600;
pub(super) const PRE_WORLD_GRACE_MS: u64 = 10_000;
/// Steady-state idle horizon before an in-world cold transient RT may be evicted.
pub(super) const STEADY_COLD_FRAMES: u64 = 1800;
pub(super) const STEADY_COLD_MS: u64 = 30_000;
/// Hard cap on tracked reuse ledger entries so host tracking stays tiny.
const MAX_LEDGER_ENTRIES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RtShape {
    pub(super) format_raw: i32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) usage_raw: u32,
    pub(super) alloc_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingRetire {
    pub(super) key: usize,
    pub(super) shape: RtShape,
    pub(super) due_gfx: u64,
    pub(super) due_compute: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EvictReason {
    PreWorld,
    SteadyCold,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RtProbe {
    pub(super) key: usize,
    pub(super) shape: RtShape,
    pub(super) last_used_frame: u64,
    pub(super) in_uploaded: bool,
    pub(super) gpu_writable: bool,
    pub(super) is_mapped: bool,
    pub(super) is_quiet: bool,
    pub(super) copied_must_stay: bool,
    pub(super) has_uav_twin: bool,
    pub(super) shared_image: bool,
    pub(super) is_2d: bool,
    pub(super) array_layers: u32,
    pub(super) mip_levels: u32,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct SkipTally {
    pub(super) uploaded: u64,
    pub(super) shared: u64,
    pub(super) small_or_shaped: u64,
    pub(super) young: u64,
    pub(super) pinned: u64,
    pub(super) protected: u64,
}

/// Tracks evicted keys, rebind-pinned keys, idle wall-clock timestamps, and
/// fence-gated retired RT shapes waiting for GPU completion.
#[derive(Default)]
pub(super) struct PoolLedger {
    evicted_keys: FxHashSet<usize>,
    pinned: FxHashSet<usize>,
    idle_since: FxHashMap<usize, (u64, u64)>,
    pending: Vec<PendingRetire>,
    completed_reused: u64,
    completed_reused_bytes: u64,
    recreated_pinned: u64,
}

impl PoolLedger {
    /// Marks keys still present after a previous eviction as permanently pinned
    /// so any persistent buffer is evicted at most once per run.
    pub(super) fn observe_live(&mut self, live_keys: &[usize]) -> u64 {
        if self.evicted_keys.is_empty() {
            return 0;
        }
        let mut newly_pinned = 0u64;
        for &key in live_keys {
            if self.evicted_keys.remove(&key) && self.pinned.insert(key) {
                newly_pinned += 1;
                self.recreated_pinned += 1;
            }
        }
        newly_pinned
    }

    pub(super) fn is_pinned(&self, key: usize) -> bool {
        self.pinned.contains(&key)
    }

    /// Updates and returns how long `key` has stayed at `last_used_frame` (ms).
    pub(super) fn idle_elapsed_ms(&mut self, key: usize, last_used_frame: u64, now_ms: u64) -> u64 {
        let entry = self.idle_since.entry(key).or_insert((last_used_frame, now_ms));
        if entry.0 != last_used_frame {
            *entry = (last_used_frame, now_ms);
            return 0;
        }
        now_ms.saturating_sub(entry.1)
    }

    /// Drops `idle_since` entries for keys no longer live in `TARGETS`.
    pub(super) fn prune_idle(&mut self, live: &FxHashSet<usize>) {
        if self.idle_since.len() > live.len().saturating_add(256) {
            self.idle_since.retain(|k, _| live.contains(k));
        }
    }

    /// Records a newly retired RT waiting on `(due_gfx, due_compute)`.
    pub(super) fn note_retired(&mut self, key: usize, shape: RtShape, due_gfx: u64, due_compute: u64) {
        self.evicted_keys.insert(key);
        self.idle_since.remove(&key);
        if self.pending.len() >= MAX_LEDGER_ENTRIES {
            self.pending.remove(0);
        }
        self.pending.push(PendingRetire {
            key,
            shape,
            due_gfx,
            due_compute,
        });
    }

    /// Promotes retired RTs whose `(due_gfx, due_compute)` fence pair has
    /// strictly completed on both queues.
    pub(super) fn advance_fences(&mut self, completed_gfx: u64, completed_compute: u64) -> usize {
        let mut promoted = 0usize;
        let mut i = 0;
        while i < self.pending.len() {
            let p = self.pending[i];
            if p.due_gfx <= completed_gfx && p.due_compute <= completed_compute {
                self.pending.swap_remove(i);
                self.completed_reused = self.completed_reused.saturating_add(1);
                self.completed_reused_bytes =
                    self.completed_reused_bytes.saturating_add(p.shape.alloc_bytes);
                promoted += 1;
            } else {
                i += 1;
            }
        }
        promoted
    }

    pub(super) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub(super) fn completed_reused(&self) -> u64 {
        self.completed_reused
    }

    pub(super) fn completed_reused_bytes(&self) -> u64 {
        self.completed_reused_bytes
    }

    #[cfg(test)]
    pub(super) fn recreated_pinned(&self) -> u64 {
        self.recreated_pinned
    }
}

/// Evaluates whether `probe` is a strictly safe cold RT candidate.
#[allow(clippy::too_many_arguments)]
pub(super) fn classify_candidate(
    probe: &RtProbe,
    now_frame: u64,
    now_ms: u64,
    world_entered_frame: u64,
    world_entered_ms: u64,
    pinned: bool,
    idle_ms: u64,
    skips: &mut SkipTally,
) -> Option<EvictReason> {
    if world_entered_frame == 0 {
        skips.young += 1;
        return None;
    }
    if probe.in_uploaded {
        skips.uploaded += 1;
        return None;
    }
    if !probe.gpu_writable
        || probe.is_mapped
        || !probe.is_quiet
        || probe.copied_must_stay
        || probe.has_uav_twin
    {
        skips.protected += 1;
        return None;
    }
    if probe.shared_image {
        skips.shared += 1;
        return None;
    }
    if !probe.is_2d
        || probe.array_layers != 1
        || probe.mip_levels != 1
        || probe.shape.alloc_bytes < MIN_RT_BYTES
    {
        skips.small_or_shaped += 1;
        return None;
    }
    if pinned {
        skips.pinned += 1;
        return None;
    }
    if probe.last_used_frame < world_entered_frame {
        if now_frame.saturating_sub(world_entered_frame) >= PRE_WORLD_GRACE_FRAMES
            && now_ms.saturating_sub(world_entered_ms) >= PRE_WORLD_GRACE_MS
        {
            return Some(EvictReason::PreWorld);
        }
        skips.young += 1;
        return None;
    }
    if now_frame.saturating_sub(probe.last_used_frame) >= STEADY_COLD_FRAMES
        && idle_ms >= STEADY_COLD_MS
    {
        return Some(EvictReason::SteadyCold);
    }
    skips.young += 1;
    None
}

/// Picks up to `max_pre_world` pre-world victims and up to `max_steady`
/// steady-cold victims, largest-first within each tier.
pub(super) fn pick_victims_split(
    mut candidates: Vec<(RtProbe, EvictReason)>,
    max_pre_world: usize,
    max_steady: usize,
) -> Vec<(RtProbe, EvictReason)> {
    if (max_pre_world == 0 && max_steady == 0) || candidates.is_empty() {
        return Vec::new();
    }
    candidates.sort_unstable_by(|(a, ra), (b, rb)| {
        let pa = u8::from(*ra != EvictReason::PreWorld);
        let pb = u8::from(*rb != EvictReason::PreWorld);
        pa.cmp(&pb)
            .then_with(|| b.shape.alloc_bytes.cmp(&a.shape.alloc_bytes))
            .then_with(|| a.last_used_frame.cmp(&b.last_used_frame))
            .then_with(|| a.key.cmp(&b.key))
    });
    let mut pre = 0usize;
    let mut steady = 0usize;
    let mut out = Vec::with_capacity(max_pre_world.saturating_add(max_steady));
    for item in candidates {
        match item.1 {
            EvictReason::PreWorld if pre < max_pre_world => {
                pre += 1;
                out.push(item);
            }
            EvictReason::SteadyCold if steady < max_steady => {
                steady += 1;
                out.push(item);
            }
            _ => {}
        }
        if pre >= max_pre_world && steady >= max_steady {
            break;
        }
    }
    out
}

#[cfg(test)]
pub(super) fn pick_victims(
    candidates: Vec<(RtProbe, EvictReason)>,
    max_evict: usize,
) -> Vec<(RtProbe, EvictReason)> {
    let mut sorted = pick_victims_split(candidates, max_evict, max_evict);
    sorted.truncate(max_evict);
    sorted
}

/// Reads exact VRAM totals from `victory_vulkan::vram_ledger`.
pub(super) fn vram_ledger_snapshot() -> (u64, u64, u64) {
    let mut total = 0u64;
    let mut image_block = 0u64;
    let mut over_6gib = 0u64;
    for (name, v) in victory_vulkan::vram_ledger::fields() {
        match name.as_str() {
            "vram_alloc.total.bytes" => total = v,
            "vram_alloc.image_block.bytes" => image_block = v,
            "vram_alloc.over_6gib_bytes" => over_6gib = v,
            _ => {}
        }
    }
    (total, image_block, over_6gib)
}

fn completed_timelines() -> (u64, u64) {
    let Some(q) = crate::record::shared_if_open() else {
        return (0, 0);
    };
    let gfx = q.completed_for(crate::record::QueueLane::Graphics).unwrap_or(0);
    let compute = q.completed_for(crate::record::QueueLane::Compute).unwrap_or(u64::MAX);
    (gfx, compute)
}

static LEDGER: Mutex<Option<PoolLedger>> = Mutex::new(None);
static LAST_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);
static SWEEPS: AtomicU64 = AtomicU64::new(0);
static EVICTED_PRE_WORLD: AtomicU64 = AtomicU64::new(0);
static EVICTED_COLD_STEADY: AtomicU64 = AtomicU64::new(0);
static FREED_BYTES: AtomicU64 = AtomicU64::new(0);
static RECREATED_PINNED: AtomicU64 = AtomicU64::new(0);
static PENDING_FENCE: AtomicU64 = AtomicU64::new(0);
static FENCE_COMPLETED_REUSED: AtomicU64 = AtomicU64::new(0);
static FENCE_COMPLETED_BYTES: AtomicU64 = AtomicU64::new(0);
static SKIP_UPLOADED: AtomicU64 = AtomicU64::new(0);
static SKIP_SHARED: AtomicU64 = AtomicU64::new(0);
static SKIP_SMALL_OR_SHAPED: AtomicU64 = AtomicU64::new(0);
static SKIP_YOUNG: AtomicU64 = AtomicU64::new(0);
static SKIP_PINNED: AtomicU64 = AtomicU64::new(0);
static SKIP_PROTECTED: AtomicU64 = AtomicU64::new(0);
static SKIP_RACED: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    let retired = FREED_BYTES.load(Relaxed);
    let completed_bytes = FENCE_COMPLETED_BYTES.load(Relaxed);
    let pending = PENDING_FENCE.load(Relaxed);
    let pinned = RECREATED_PINNED.load(Relaxed);
    let (ledger_total, ledger_images, ledger_over_6g) = vram_ledger_snapshot();
    out.push(("rt_reuse.enabled".into(), u64::from(crate::pipeline::cold_evict::mem_budget_v2())));
    out.push(("rt_reuse.sweeps".into(), SWEEPS.load(Relaxed)));
    out.push(("rt_reuse.evicted_pre_world".into(), EVICTED_PRE_WORLD.load(Relaxed)));
    out.push(("rt_reuse.evicted_cold_steady".into(), EVICTED_COLD_STEADY.load(Relaxed)));
    out.push(("rt_reuse.freed_bytes".into(), retired));
    out.push(("rt_reuse.retired_bytes".into(), retired));
    out.push(("rt_reuse.fence_completed_bytes".into(), completed_bytes));
    out.push(("rt_reuse.recreated_pinned".into(), pinned));
    out.push(("rt_reuse.pending_fence_retire".into(), pending));
    out.push(("rt_reuse.fence_completed_reused".into(), FENCE_COMPLETED_REUSED.load(Relaxed)));
    out.push(("rt_reuse.vram_ledger_total_bytes".into(), ledger_total));
    out.push(("rt_reuse.vram_ledger_image_block_bytes".into(), ledger_images));
    out.push(("rt_reuse.skip_uploaded".into(), SKIP_UPLOADED.load(Relaxed)));
    out.push(("rt_reuse.skip_shared".into(), SKIP_SHARED.load(Relaxed)));
    out.push(("rt_reuse.skip_small_or_shaped".into(), SKIP_SMALL_OR_SHAPED.load(Relaxed)));
    out.push(("rt_reuse.skip_young".into(), SKIP_YOUNG.load(Relaxed)));
    out.push(("rt_reuse.skip_pinned".into(), SKIP_PINNED.load(Relaxed)));
    out.push(("rt_reuse.skip_protected".into(), SKIP_PROTECTED.load(Relaxed)));
    out.push(("rt_reuse.skip_raced".into(), SKIP_RACED.load(Relaxed)));
    out.push(("mem_budget_v2.rt_retired_bytes".into(), retired));
    out.push(("mem_budget_v2.rt_fence_completed_bytes".into(), completed_bytes));
    out.push(("mem_budget_v2.rt_pending_fence".into(), pending));
    out.push(("mem_budget_v2.rt_recreated_pinned".into(), pinned));
    out.push(("mem_budget_v2.vram_ledger_total_bytes".into(), ledger_total));
    out.push(("mem_budget_v2.vram_ledger_image_block_bytes".into(), ledger_images));
    out.push(("mem_budget_v2.vram_ledger_over_6gib_bytes".into(), ledger_over_6g));
}

/// Runs a periodic fence-synchronized cold RT reclamation sweep when
/// `VICTORY_MEM_BUDGET_V2=1` is enabled. Single relaxed atomic load when off.
pub(super) fn maintain(current_frame: u64) -> (u64, u64) {
    if !crate::pipeline::cold_evict::mem_budget_v2() || current_frame == 0 {
        return (0, 0);
    }
    let prev = LAST_SWEEP_FRAME.load(Relaxed);
    if prev != 0 && current_frame < prev.saturating_add(SWEEP_EVERY_FRAMES) {
        return (0, 0);
    }
    if LAST_SWEEP_FRAME
        .compare_exchange(prev, current_frame, AcqRel, Relaxed)
        .is_err()
    {
        return (0, 0);
    }
    let Some((world_frame, world_ms)) = crate::pipeline::cold_evict::world_entered_info() else {
        return (0, 0);
    };
    SWEEPS.fetch_add(1, Relaxed);
    let now_ms = crate::pipeline::cold_evict::monotonic_ms();

    let mut raw_refs: FxHashMap<u64, u32> = FxHashMap::default();
    let mut snapshot = Vec::new();
    TARGETS.for_each(|key, t| {
        let raw = t.image.raw();
        *raw_refs.entry(raw).or_default() += 1;
        let desc = t.image.description();
        let ext = t.image.extent();
        snapshot.push((
            key,
            raw,
            Arc::strong_count(&t._tracked),
            t.last_used_frame.load(Relaxed),
            RtShape {
                format_raw: t.image.format_bits(),
                width: ext.width,
                height: ext.height,
                usage_raw: desc.usage.as_raw(),
                alloc_bytes: t.image.allocated_bytes().max(t.vram_bytes),
            },
            desc.is_2d(),
            desc.array_layers(),
            desc.mip_levels(),
            t.depth_uav_twin.is_some() || t.stencil_uav_twin.is_some(),
        ));
    });

    let live_keys: Vec<usize> = snapshot.iter().map(|s| s.0).collect();
    let live_set: FxHashSet<usize> = live_keys.iter().copied().collect();

    let mut skips = SkipTally::default();
    let mut candidates = Vec::new();
    {
        let mut guard = LEDGER.lock();
        let ledger = guard.get_or_insert_with(PoolLedger::default);
        let newly_pinned = ledger.observe_live(&live_keys);
        if newly_pinned > 0 {
            RECREATED_PINNED.fetch_add(newly_pinned, Relaxed);
        }
        ledger.prune_idle(&live_set);
        let (done_gfx, done_compute) = completed_timelines();
        ledger.advance_fences(done_gfx, done_compute);
        PENDING_FENCE.store(ledger.pending_len() as u64, Relaxed);
        FENCE_COMPLETED_REUSED.store(ledger.completed_reused(), Relaxed);
        FENCE_COMPLETED_BYTES.store(ledger.completed_reused_bytes(), Relaxed);

        for (key, raw, tracked_refs, last_used_frame, shape, is_2d, array_layers, mip_levels, has_uav_twin) in snapshot {
            let idle_ms = ledger.idle_elapsed_ms(key, last_used_frame, now_ms);
            let probe = RtProbe {
                key,
                shape,
                last_used_frame,
                in_uploaded: UPLOADED.contains(key),
                gpu_writable: DESCRIPTIONS.get(key).is_some_and(|d| d.gpu_writable()),
                is_mapped: super::super::mapped::is_mapped(key),
                is_quiet: super::super::prep::quiet(key),
                copied_must_stay: super::super::made::copied::must_stay(key),
                has_uav_twin,
                shared_image: tracked_refs > 1 || raw_refs.get(&raw).is_some_and(|&n| n > 1),
                is_2d,
                array_layers,
                mip_levels,
            };
            if let Some(reason) = classify_candidate(
                &probe,
                current_frame,
                now_ms,
                world_frame,
                world_ms,
                ledger.is_pinned(key),
                idle_ms,
                &mut skips,
            ) {
                candidates.push((probe, reason));
            }
        }
    }

    SKIP_UPLOADED.store(skips.uploaded, Relaxed);
    SKIP_SHARED.store(skips.shared, Relaxed);
    SKIP_SMALL_OR_SHAPED.store(skips.small_or_shaped, Relaxed);
    SKIP_YOUNG.store(skips.young, Relaxed);
    SKIP_PINNED.store(skips.pinned, Relaxed);
    SKIP_PROTECTED.store(skips.protected, Relaxed);

    let victims = pick_victims_split(
        candidates,
        MAX_RECLAIM_PRE_WORLD_PER_SWEEP,
        MAX_RECLAIM_STEADY_PER_SWEEP,
    );
    if victims.is_empty() {
        return (0, 0);
    }

    let mut retired = 0u64;
    let mut freed = 0u64;
    let mut retired_records = Vec::with_capacity(victims.len());
    for (v, reason) in victims {
        let still_ok = !UPLOADED.contains(v.key)
            && !super::super::mapped::is_mapped(v.key)
            && super::super::prep::quiet(v.key)
            && !super::super::made::copied::must_stay(v.key)
            && TARGETS
                .with_ref(v.key, |t| {
                    t.last_used_frame.load(Relaxed) == v.last_used_frame
                        && Arc::strong_count(&t._tracked) == 1
                        && t.depth_uav_twin.is_none()
                        && t.stencil_uav_twin.is_none()
                })
                .unwrap_or(false);
        if !still_ok {
            SKIP_RACED.fetch_add(1, Relaxed);
            continue;
        }
        super::super::made::retire(v.key);
        let (due_gfx, due_compute) = crate::remap::retire_due();
        retired_records.push((v.key, v.shape, due_gfx, due_compute));
        retired += 1;
        freed = freed.saturating_add(v.shape.alloc_bytes);
        match reason {
            EvictReason::PreWorld => EVICTED_PRE_WORLD.fetch_add(1, Relaxed),
            EvictReason::SteadyCold => EVICTED_COLD_STEADY.fetch_add(1, Relaxed),
        };
    }

    if retired > 0 {
        FREED_BYTES.fetch_add(freed, Relaxed);
        let mut guard = LEDGER.lock();
        let ledger = guard.get_or_insert_with(PoolLedger::default);
        for (key, shape, due_gfx, due_compute) in retired_records {
            ledger.note_retired(key, shape, due_gfx, due_compute);
        }
        PENDING_FENCE.store(ledger.pending_len() as u64, Relaxed);
        tracing::info!(
            retired,
            freed_mib = freed >> 20,
            total_freed_mib = FREED_BYTES.load(Relaxed) >> 20,
            recreated_pinned = RECREATED_PINNED.load(Relaxed),
            frame = current_frame,
            "VICTORY_MEM_BUDGET_V2: retired cold transient render targets via fence-safe queue"
        );
    }
    (retired, freed)
}

#[cfg(test)]
#[path = "rt_reuse_tests.rs"]
mod tests;
