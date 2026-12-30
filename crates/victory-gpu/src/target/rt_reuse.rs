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

#[path = "rt_reuse_ledger.rs"]
mod ledger;
use ledger::*;

/// Minimum frames between cold RT sweeps.
const SWEEP_EVERY_FRAMES: u64 = 64;
/// Maximum pre-world cold RTs retired per sweep (drains splash/menu 4K buffers quickly).
pub(super) const MAX_RECLAIM_PRE_WORLD_PER_SWEEP: usize = 32;
/// Maximum in-world cold transient RTs retired per sweep (keeps frame pacing flat).
pub(super) const MAX_RECLAIM_STEADY_PER_SWEEP: usize = 16;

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
static EVICTED_GPU_WRITTEN: AtomicU64 = AtomicU64::new(0);
static FREED_BYTES: AtomicU64 = AtomicU64::new(0);
static RECREATED_PINNED: AtomicU64 = AtomicU64::new(0);
static PENDING_FENCE: AtomicU64 = AtomicU64::new(0);
static PENDING_FENCE_BYTES: AtomicU64 = AtomicU64::new(0);
static PENDING_FENCE_GATE_HELD: AtomicU64 = AtomicU64::new(0);
static FENCE_POLLS: AtomicU64 = AtomicU64::new(0);
static FENCE_COMPLETED_REUSED: AtomicU64 = AtomicU64::new(0);
static FENCE_COMPLETED_BYTES: AtomicU64 = AtomicU64::new(0);
static SKIP_UPLOADED: AtomicU64 = AtomicU64::new(0);
static SKIP_SHARED: AtomicU64 = AtomicU64::new(0);
static SKIP_SMALL_OR_SHAPED: AtomicU64 = AtomicU64::new(0);
static SKIP_YOUNG: AtomicU64 = AtomicU64::new(0);
static SKIP_PINNED: AtomicU64 = AtomicU64::new(0);
static SKIP_PROTECTED: AtomicU64 = AtomicU64::new(0);
static SKIP_RACED: AtomicU64 = AtomicU64::new(0);

fn sync_pending_counters(ledger: &PoolLedger) {
    PENDING_FENCE.store(ledger.pending_len() as u64, Relaxed);
    PENDING_FENCE_BYTES.store(ledger.pending_bytes(), Relaxed);
    PENDING_FENCE_GATE_HELD.store(ledger.gate_held_len() as u64, Relaxed);
    FENCE_COMPLETED_REUSED.store(ledger.completed_reused(), Relaxed);
    FENCE_COMPLETED_BYTES.store(ledger.completed_reused_bytes(), Relaxed);
}

fn advance_ledger_fences(ledger: &mut PoolLedger, done_gfx: u64, done_compute: u64) -> usize {
    if retire_fix_enabled() {
        ledger.advance_fences_with_gate(
            done_gfx,
            done_compute,
            crate::record::xqueue::passed,
            crate::remap::bump_after_gate,
        )
    } else {
        ledger.advance_fences_with_gate(done_gfx, done_compute, |_| true, |g, c| (g, c))
    }
}

/// Polls completed GPU timelines for pending retired RTs without waiting for
/// the 64-frame sweep interval. Lock-free fast exit when nothing is pending or
/// `VICTORY_RT_RETIRE_FIX` / `VICTORY_MEM_SLIM_V3` is off.
pub(super) fn poll_completed() -> usize {
    if !retire_fix_enabled() || PENDING_FENCE.load(Relaxed) == 0 {
        return 0;
    }
    FENCE_POLLS.fetch_add(1, Relaxed);
    let (done_gfx, done_compute) = completed_timelines();
    let mut guard = LEDGER.lock();
    let Some(ledger) = guard.as_mut() else {
        PENDING_FENCE.store(0, Relaxed);
        PENDING_FENCE_BYTES.store(0, Relaxed);
        PENDING_FENCE_GATE_HELD.store(0, Relaxed);
        return 0;
    };
    let promoted = advance_ledger_fences(ledger, done_gfx, done_compute);
    sync_pending_counters(ledger);
    promoted
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    poll_completed();
    let retired = FREED_BYTES.load(Relaxed);
    let completed_bytes = FENCE_COMPLETED_BYTES.load(Relaxed);
    let pending = PENDING_FENCE.load(Relaxed);
    let pending_bytes = PENDING_FENCE_BYTES.load(Relaxed);
    let pinned = RECREATED_PINNED.load(Relaxed);
    let (ledger_total, ledger_images, ledger_over_6g) = vram_ledger_snapshot();
    out.push(("rt_reuse.enabled".into(), u64::from(crate::pipeline::cold_evict::mem_budget_v2())));
    out.push(("rt_reuse.retire_fix_enabled".into(), u64::from(retire_fix_enabled())));
    out.push(("rt_reuse.evict_written_enabled".into(), u64::from(evict_written_enabled())));
    out.push(("rt_reuse.sweeps".into(), SWEEPS.load(Relaxed)));
    out.push(("rt_reuse.evicted_pre_world".into(), EVICTED_PRE_WORLD.load(Relaxed)));
    out.push(("rt_reuse.evicted_cold_steady".into(), EVICTED_COLD_STEADY.load(Relaxed)));
    out.push(("rt_reuse.evicted_gpu_written".into(), EVICTED_GPU_WRITTEN.load(Relaxed)));
    out.push(("rt_reuse.freed_bytes".into(), retired));
    out.push(("rt_reuse.retired_bytes".into(), retired));
    out.push(("rt_reuse.fence_completed_bytes".into(), completed_bytes));
    out.push(("rt_reuse.recreated_pinned".into(), pinned));
    out.push(("rt_reuse.pending_fence_retire".into(), pending));
    out.push(("rt_reuse.pending_fence_bytes".into(), pending_bytes));
    out.push(("rt_reuse.fence_gate_held".into(), PENDING_FENCE_GATE_HELD.load(Relaxed)));
    out.push(("rt_reuse.fence_polls".into(), FENCE_POLLS.load(Relaxed)));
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
    out.push(("mem_budget_v2.rt_pending_fence_bytes".into(), pending_bytes));
    out.push(("mem_budget_v2.rt_recreated_pinned".into(), pinned));
    out.push(("mem_budget_v2.vram_ledger_total_bytes".into(), ledger_total));
    out.push(("mem_budget_v2.vram_ledger_image_block_bytes".into(), ledger_images));
    out.push(("mem_budget_v2.vram_ledger_over_6gib_bytes".into(), ledger_over_6g));
}

/// Runs a periodic fence-synchronized cold RT reclamation sweep when
/// `VICTORY_MEM_BUDGET_V2=1` is enabled. Single relaxed atomic load when off.
pub(super) fn maintain(current_frame: u64) -> (u64, u64) {
    poll_completed();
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
        advance_ledger_fences(ledger, done_gfx, done_compute);
        sync_pending_counters(ledger);

        let evict_written = evict_written_enabled();
        for (key, raw, tracked_refs, raw_last_used, shape, is_2d, array_layers, mip_levels, has_uav_twin) in snapshot {
            // Take the latest of render/SRV bind frame and storage/UAV bind frame
            // so a recently UAV-written RT is never misclassified as cold.
            let last_storage = crate::hazard::last_storage_frame(key).unwrap_or(0);
            let last_used_frame = raw_last_used.max(last_storage);
            let idle_ms = ledger.idle_elapsed_ms(key, last_used_frame, now_ms);
            // `made::copied::must_stay` ORs `hazard::gpu_written(key)` in front of
            // `is_copied(key)`. `is_copied` is only set for read-only (`!writable`)
            // textures, so blocking `must_stay` unconditionally starved all 1,066
            // GPU-written RTs in W12 (`rt_reuse.evicted_* = 0`).
            let must_stay = super::super::made::copied::must_stay(key);
            let copied_must_stay = if evict_written {
                must_stay && !crate::hazard::gpu_written(key)
            } else {
                must_stay
            };
            let probe = RtProbe {
                key,
                shape,
                last_used_frame,
                in_uploaded: UPLOADED.contains(key),
                gpu_writable: DESCRIPTIONS.get(key).is_some_and(|d| d.gpu_writable()),
                is_mapped: super::super::mapped::is_mapped(key),
                is_quiet: super::super::prep::quiet(key),
                copied_must_stay,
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

    let evict_written = evict_written_enabled();
    let mut retired = 0u64;
    let mut freed = 0u64;
    let mut retired_records = Vec::with_capacity(victims.len());
    for (v, reason) in victims {
        let was_gpu_written = crate::hazard::gpu_written(v.key);
        let must_stay = super::super::made::copied::must_stay(v.key);
        let copied_blocked = if evict_written {
            must_stay && !was_gpu_written
        } else {
            must_stay
        };
        let last_storage = crate::hazard::last_storage_frame(v.key).unwrap_or(0);
        let still_ok = !UPLOADED.contains(v.key)
            && !super::super::mapped::is_mapped(v.key)
            && super::super::prep::quiet(v.key)
            && !copied_blocked
            && TARGETS
                .with_ref(v.key, |t| {
                    t.last_used_frame.load(Relaxed).max(last_storage) == v.last_used_frame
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
        if was_gpu_written {
            EVICTED_GPU_WRITTEN.fetch_add(1, Relaxed);
        }
        let (due_gfx, due_compute, gate) = if retire_fix_enabled() {
            crate::remap::retire_due_with_gate()
        } else {
            let (g, c) = crate::remap::retire_due();
            (g, c, 0)
        };
        retired_records.push((v.key, v.shape, due_gfx, due_compute, gate));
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
        for (key, shape, due_gfx, due_compute, gate) in retired_records {
            ledger.note_retired_with_gate(key, shape, due_gfx, due_compute, gate);
        }
        sync_pending_counters(ledger);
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
