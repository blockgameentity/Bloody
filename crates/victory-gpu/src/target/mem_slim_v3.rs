//! `VICTORY_MEM_SLIM_V3=1` — dead host/VRAM overhead reclamation & cross-tier budget telemetry.
//!
//! Default-OFF runtime switch (no shader cache key change). Shares the single cached `AtomicU8`
//! state in [`victory_vulkan::blocks::mem_slim_v3`].
//!
//! Design contract (strict):
//! - **Never** evict, shrink, or cripple the title's live streaming or asset pools.
//! - Only reclaim provably dead/freed/orphaned host & VRAM overhead:
//!   1. Completely empty image blocks returned immediately via `blocks::trim_empty` (through
//!      `vram_ledger::Ledger::free_counted`).
//!   2. Completed staging overflow `HostBuffer`s once their submission timeline completes and
//!      no CPU writer holds an `Arc` (`staging::Uploads::reclaim_completed`).
//!   3. Barrier-dead (`LayoutAfter = UNDEFINED`), same-start stale duplicate, and fully
//!      covered idle render targets via `alias_census` + `made::retire` (deferred until the GPU
//!      timeline passes them).
//! - Auto-scales block and staging ring/overflow sizes per adapter tier:
//!   6 GB discrete (GTX 1060), 16 GB UMA (Steam Deck), 24 GB discrete (RTX 4090).

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vulkan::blocks::{self, BudgetProfile};

#[path = "mem_seriesx_v4.rs"]
pub(crate) mod mem_seriesx_v4;

/// Series X target combined title budget: 13.5 GiB.
pub const SERIES_X_BUDGET_BYTES: u64 = (13 * 1024 + 512) << 20;
/// Reference GTX 1060 discrete VRAM budget: 6 GiB.
pub const GTX_1060_VRAM_BUDGET_BYTES: u64 = 6 << 30;
/// Reference Steam Deck shared LPDDR5 budget: 16 GiB.
pub const STEAM_DECK_UMA_BUDGET_BYTES: u64 = 16 << 30;
/// Reference RTX 4090 discrete VRAM budget: 24 GiB.
pub const RTX_4090_VRAM_BUDGET_BYTES: u64 = 24 << 30;

static BLOCKS_TRIMMED: AtomicU64 = AtomicU64::new(0);
static BLOCKS_TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
static TARGETS_RECLAIMED_N: AtomicU64 = AtomicU64::new(0);
static TARGETS_RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);
static SWEEPS: AtomicU64 = AtomicU64::new(0);

/// Parses `VICTORY_MEM_SLIM_V3` (`1|on|true`, trimmed ASCII case-insensitive).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub fn parse_switch(value: Option<&str>) -> bool {
    blocks::parse_mem_slim_v3(value)
}

/// Whether `VICTORY_MEM_SLIM_V3=1` is enabled (cached single relaxed atomic load).
#[inline]
pub fn enabled() -> bool {
    blocks::mem_slim_v3()
}

/// Records dead/covered render targets reclaimed via `alias_census` + `made::retire`.
pub(super) fn note_targets_reclaimed(count: u64, bytes: u64) {
    if count > 0 {
        TARGETS_RECLAIMED_N.fetch_add(count, Relaxed);
        TARGETS_RECLAIMED_BYTES.fetch_add(bytes, Relaxed);
    }
}

/// Runs a non-blocking, fence-safe reclamation sweep over completed staging overflow buffers and
/// any completely empty image blocks. Safe to call periodically off the hot draw path.
pub(super) fn sweep() {
    if !enabled() {
        mem_seriesx_v4::sweep();
        return;
    }
    let Some(shared) = crate::record::shared() else {
        return;
    };
    let device = shared.device();
    // Ensure the adapter's memory tier is latched even if no staging upload happened yet.
    let _ = blocks::configure_budget_profile(device.memory_properties());
    let (ov_freed, ov_bytes) = device.reclaim_staging_if_init();
    let (blk_freed, blk_bytes) = blocks::trim_empty(device.device());
    if blk_freed > 0 {
        BLOCKS_TRIMMED.fetch_add(blk_freed, Relaxed);
        BLOCKS_TRIMMED_BYTES.fetch_add(blk_bytes, Relaxed);
    }
    SWEEPS.fetch_add(1, Relaxed);
    mem_seriesx_v4::sweep();
    if ov_freed > 0 || blk_freed > 0 {
        tracing::info!(
            staging_overflow_freed = ov_freed,
            staging_overflow_mib = ov_bytes >> 20,
            empty_blocks_freed = blk_freed,
            empty_blocks_mib = blk_bytes >> 20,
            "VICTORY_MEM_SLIM_V3: reclaimed completed staging overflow / empty image blocks"
        );
    }
}

/// Pure fence-safe deferred retirement queue.
///
/// An item submitted at timeline value `v` is never released until `completed >= v`. Handles
/// out-of-order sealing conservatively by scanning all entries rather than stopping at the head.
#[cfg_attr(not(test), allow(dead_code))]
pub struct FenceReclaimQueue<T> {
    pending: Vec<PendingItem<T>>,
    pending_bytes: u64,
    completed_count: u64,
    completed_bytes: u64,
}

struct PendingItem<T> {
    timeline_value: u64,
    bytes: u64,
    item: T,
}

#[cfg_attr(not(test), allow(dead_code))]
impl<T> Default for FenceReclaimQueue<T> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            pending_bytes: 0,
            completed_count: 0,
            completed_bytes: 0,
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl<T> FenceReclaimQueue<T> {
    pub fn push(&mut self, timeline_value: u64, bytes: u64, item: T) {
        self.pending_bytes = self.pending_bytes.saturating_add(bytes);
        self.pending.push(PendingItem {
            timeline_value,
            bytes,
            item,
        });
    }

    /// Removes and returns only items whose `timeline_value <= completed`.
    pub fn drain_completed(&mut self, completed: u64) -> Vec<(u64, T)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].timeline_value <= completed {
                let entry = self.pending.swap_remove(i);
                self.pending_bytes = self.pending_bytes.saturating_sub(entry.bytes);
                self.completed_count = self.completed_count.saturating_add(1);
                self.completed_bytes = self.completed_bytes.saturating_add(entry.bytes);
                out.push((entry.bytes, entry.item));
            } else {
                i += 1;
            }
        }
        out
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn pending_bytes(&self) -> u64 {
        self.pending_bytes
    }

    pub fn completed_count(&self) -> u64 {
        self.completed_count
    }

    pub fn completed_bytes(&self) -> u64 {
        self.completed_bytes
    }
}

/// Snapshot of host + VRAM budget accounting used in 6 GB / 16 GB UMA / 24 GB simulations.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetSnapshot {
    pub vram_live_bytes: u64,
    pub host_staging_bytes: u64,
    pub host_other_bytes: u64,
    pub image_rounding_bytes: u64,
    pub image_slack_bytes: u64,
    pub image_initial_overhead_bytes: u64,
    pub dead_targets_bytes: u64,
    pub staging_overflow_live_bytes: u64,
}

/// Computed savings & headroom summary for a given GPU budget tier.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetOutcome {
    pub profile: BudgetProfile,
    pub baseline_combined_bytes: u64,
    pub slim_combined_bytes: u64,
    pub saved_bytes: u64,
    pub staging_saved_bytes: u64,
    pub initial_block_saved_bytes: u64,
    pub rounding_saved_bytes: u64,
    pub dead_reclaimed_bytes: u64,
    pub slim_vram_bytes: u64,
    pub over_vram_budget_bytes: u64,
    pub over_series_x_bytes: u64,
}

/// Computes deterministic host + VRAM savings from turning `VICTORY_MEM_SLIM_V3=1` on for a GPU tier.
///
/// Conservative assumptions:
/// - Live texture bytes are NEVER shrunk (0% live-pool eviction).
/// - Initial 2-block saving: `2 * (256 MiB - profile.initial_block_bytes)`.
/// - Staging ring saving: `(128 MiB - profile.staging_ring_mib) << 20`.
/// - Fine slab rounding saving: ~45% of `image_rounding_bytes` (halved step across small,
///   medium, and extended `[1, 2) MiB` tiers; verified on CPU in `blocks::replay_tests`).
/// - Dead targets and completed staging overflow buffers reclaimed 100% after fence completion.
#[cfg_attr(not(test), allow(dead_code))]
pub fn simulate_budget(
    uma: bool,
    vram_budget_bytes: u64,
    snap: BudgetSnapshot,
) -> BudgetOutcome {
    let profile = BudgetProfile::for_gpu(uma, vram_budget_bytes, true);
    let legacy = BudgetProfile::LEGACY;

    let baseline_combined_bytes = snap
        .vram_live_bytes
        .saturating_add(snap.host_staging_bytes)
        .saturating_add(snap.host_other_bytes)
        .saturating_add(snap.dead_targets_bytes)
        .saturating_add(snap.staging_overflow_live_bytes);

    let staging_saved_bytes = legacy
        .staging_ring_mib
        .saturating_sub(profile.staging_ring_mib)
        .saturating_mul(1 << 20)
        .min(snap.host_staging_bytes);

    let initial_block_saved_bytes = 2u64
        .saturating_mul(
            legacy
                .initial_block_bytes
                .saturating_sub(profile.initial_block_bytes),
        )
        .min(snap.image_initial_overhead_bytes);

    // Conservative 45% estimate of the rounding waste recovered by halved slab steps.
    let rounding_saved_bytes = snap.image_rounding_bytes.saturating_mul(45) / 100;
    let dead_reclaimed_bytes = snap
        .dead_targets_bytes
        .saturating_add(snap.staging_overflow_live_bytes);

    let vram_saved = initial_block_saved_bytes
        .saturating_add(rounding_saved_bytes)
        .saturating_add(snap.dead_targets_bytes);
    let host_saved = staging_saved_bytes.saturating_add(snap.staging_overflow_live_bytes);
    let saved_bytes = vram_saved.saturating_add(host_saved);

    let slim_vram_bytes = snap
        .vram_live_bytes
        .saturating_add(snap.dead_targets_bytes)
        .saturating_sub(vram_saved);
    let slim_combined_bytes = baseline_combined_bytes.saturating_sub(saved_bytes);

    BudgetOutcome {
        profile,
        baseline_combined_bytes,
        slim_combined_bytes,
        saved_bytes,
        staging_saved_bytes,
        initial_block_saved_bytes,
        rounding_saved_bytes,
        dead_reclaimed_bytes,
        slim_vram_bytes,
        over_vram_budget_bytes: if uma {
            slim_combined_bytes.saturating_sub(vram_budget_bytes)
        } else {
            slim_vram_bytes.saturating_sub(vram_budget_bytes)
        },
        over_series_x_bytes: slim_combined_bytes.saturating_sub(SERIES_X_BUDGET_BYTES),
    }
}

fn ledger_totals(fields: &[(String, u64)]) -> (u64, u64, u64) {
    let mut vram = 0u64;
    let mut host = 0u64;
    let mut over_6g = 0u64;
    for (k, v) in fields {
        match k.as_str() {
            "vram_alloc.total.bytes" => vram = *v,
            "vk_host.total.bytes" => host = *v,
            "vram_alloc.over_6gib_bytes" => over_6g = *v,
            _ => {}
        }
    }
    (vram, host, over_6g)
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    let blk = blocks::stats();
    let trim = blocks::trim_stats();
    let stg = victory_vulkan::staging::stats();
    let ledger = victory_vulkan::vram_ledger::fields();
    let (vram_total, host_total, over_6g) = ledger_totals(&ledger);
    let combined = vram_total.saturating_add(host_total);
    let rounding = blk.used.saturating_sub(blk.needed);
    let slack = blk.bytes.saturating_sub(blk.used);

    for (name, val) in [
        ("enabled", u64::from(enabled())),
        ("sweeps", SWEEPS.load(Relaxed)),
        ("image_block_bytes", blk.bytes),
        ("image_block_used_bytes", blk.used),
        ("image_block_needed_bytes", blk.needed),
        ("image_block_rounding_bytes", rounding),
        ("image_block_slack_bytes", slack),
        ("image_block_slab_free_bytes", blk.slab_free),
        ("image_block_hole_bytes", blk.block_holes),
        ("image_block_count", blk.blocks as u64),
        ("image_block_small_count", blk.small as u64),
        ("image_block_made", blk.made),
        ("image_block_freed", blk.freed),
        ("image_block_freed_bytes", trim.freed_bytes),
        ("image_block_slabs", blk.slabs as u64),
        ("image_block_slab_images", blk.slab_images),
        ("blocks_trimmed", BLOCKS_TRIMMED.load(Relaxed).max(trim.blocks_trimmed)),
        ("blocks_trimmed_bytes", BLOCKS_TRIMMED_BYTES.load(Relaxed).max(trim.blocks_trimmed_bytes)),
        ("slabs_trimmed", trim.slabs_trimmed),
        ("slabs_trimmed_bytes", trim.slabs_trimmed_bytes),
        ("staging_ring_bytes", stg.ring_bytes),
        ("staging_ring_high_bytes", stg.ring_high_bytes),
        ("staging_overflow_live_bytes", stg.overflow_live_bytes),
        ("staging_overflow_peak_bytes", stg.overflow_peak_bytes),
        ("staging_overflow_reclaimed", stg.overflow_reclaimed),
        ("staging_overflow_reclaimed_bytes", stg.overflow_reclaimed_bytes),
        ("staging_refused", stg.refused),
        ("targets_reclaimed_n", TARGETS_RECLAIMED_N.load(Relaxed)),
        ("targets_reclaimed_bytes", TARGETS_RECLAIMED_BYTES.load(Relaxed)),
        ("vram_ledger_total_bytes", vram_total),
        ("vram_ledger_host_bytes", host_total),
        ("vram_ledger_over_6gib_bytes", over_6g),
        (
            "vram_ledger_over_13_5gib_bytes",
            combined.saturating_sub(SERIES_X_BUDGET_BYTES),
        ),
        ("combined_host_vram_bytes", combined),
        ("budget_target_13_5gib_bytes", SERIES_X_BUDGET_BYTES),
    ] {
        out.push((format!("mem_slim_v3.{name}"), val));
    }
    mem_seriesx_v4::fields(out);
}

/// Registers the `mem_slim_v3.*` and `mem_seriesx_v4.*` counter provider once.
pub(crate) fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        mem_seriesx_v4::mark_provider_attached();
        crate::counters::register_provider(fields);
    });
}

#[cfg(test)]
#[path = "mem_slim_v3_tests.rs"]
mod tests;
