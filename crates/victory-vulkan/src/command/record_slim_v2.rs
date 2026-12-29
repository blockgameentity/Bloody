//! `VICTORY_RECORD_SLIM_V2=1` (default OFF, runtime, no warm):
//! unified command-replay, barrier-narrowing/fusion, pass-close-avoidance, and
//! descriptor-cache fast paths behind one switch (`1|on|true`).
//!
//! When enabled, activates:
//! 1. `same_layout_v2` + `OpenTracker` (eliminates redundant same-layout
//!    `ImageMemoryBarrier2` entries and `BeginTarget` open barriers under
//!    `VICTORY_ATTACHMENTS_GENERAL`) with a single-pass `CommandBuffer::barrier`
//!    pipeline (rewrites attachment layouts *before* reduction/dedup/folding,
//!    skips duplicate `reduce::globals`, fast-paths 1-memory/0-image calls).
//! 2. Preserves `CommandBuffer::state` across `vkCmdPipelineBarrier2` (matching
//!    `VICTORY_BARRIER_KEEP_STATE=1`, unless `Live::BarrierKeepState` overrides).
//! 3. Drops pure half-open read-only D3D12 Enhanced Barrier batches (`SYNC_NONE`
//!    with no writes, `COMMON`, `DS_READ`, or `INDIRECT_ARGUMENT`) instead of
//!    synthesizing cross-stage barriers between unrelated reads.
//! 4. Exact-safe `SHADER_READ` vs `SHADER_SAMPLED_READ` / `SHADER_STORAGE_READ`
//!    same-side `MemoryBarrier2` merging in `barrier_tight_v2`.
//! 5. Per-image `src_exec` preservation in `title_barrier::later` so modelled
//!    `Barrier::Image` entries do not nuke `live = 0` for disjoint stages.
//! 6. Lock-free TLS descriptor caches in `victory-gpu/src/descriptor/`:
//!    `placed_shape_cache`, `slot_res_cache`, and 2048-slot `shape_cache` /
//!    `entry_cache` tables.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

static ON: AtomicU8 = AtomicU8::new(0);

static HALF_R2R_DROPPED: AtomicU64 = AtomicU64::new(0);
static SINGLE_PASS_CALLS: AtomicU64 = AtomicU64::new(0);
static MEM_FAST_PATH: AtomicU64 = AtomicU64::new(0);
static MEM_READ_MERGED: AtomicU64 = AtomicU64::new(0);
static LATER_IMG_PRESERVED: AtomicU64 = AtomicU64::new(0);
static BARRIER_KEPT_STATE: AtomicU64 = AtomicU64::new(0);

/// Parses `VICTORY_RECORD_SLIM_V2` (`1|on|true` enables; default OFF).
#[inline]
pub fn enabled_with(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1" | "on" | "true"))
}

/// Default OFF (`VICTORY_RECORD_SLIM_V2=1|on|true` enables; runtime, no warm).
#[inline]
pub fn enabled() -> bool {
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
fn init_enabled() -> bool {
    let on = enabled_with(std::env::var("VICTORY_RECORD_SLIM_V2").ok().as_deref());
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Overrides the switch in unit tests.
#[cfg(test)]
pub(crate) fn force(on: bool) {
    ON.store(if on { 2 } else { 1 }, Relaxed);
}

#[inline]
pub(crate) fn note_half_r2r_dropped(n: u64) {
    if n != 0 {
        HALF_R2R_DROPPED.fetch_add(n, Relaxed);
    }
}

#[inline]
pub(crate) fn note_single_pass_call() {
    SINGLE_PASS_CALLS.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_mem_fast_path() {
    MEM_FAST_PATH.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_mem_read_merged(n: u64) {
    if n != 0 {
        MEM_READ_MERGED.fetch_add(n, Relaxed);
    }
}

#[inline]
pub(crate) fn note_later_img_preserved(n: u64) {
    if n != 0 {
        LATER_IMG_PRESERVED.fetch_add(n, Relaxed);
    }
}

#[inline]
pub(crate) fn note_barrier_kept_state() {
    BARRIER_KEPT_STATE.fetch_add(1, Relaxed);
}

/// Stats fields exported into `gpu-stats-*.json` via `barrier_tight::fields`.
pub(crate) fn fields() -> Vec<(String, u64)> {
    [
        ("barrier_slim_v2_half_r2r_dropped", &HALF_R2R_DROPPED),
        ("barrier_slim_v2_single_pass_calls", &SINGLE_PASS_CALLS),
        ("barrier_slim_v2_mem_fast_path", &MEM_FAST_PATH),
        ("barrier_slim_v2_mem_read_merged", &MEM_READ_MERGED),
        ("barrier_slim_v2_later_img_preserved", &LATER_IMG_PRESERVED),
        ("barrier_slim_v2_barrier_kept_state", &BARRIER_KEPT_STATE),
    ]
    .into_iter()
    .map(|(n, c)| (n.to_owned(), c.load(Relaxed)))
    .collect()
}

#[cfg(test)]
#[path = "record_slim_v2_tests.rs"]
mod tests;
