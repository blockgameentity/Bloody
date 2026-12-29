//! `VICTORY_TILE_ASYNC_DEMOTE=1` (accepts `1|on|true`, default off): reduces `vram_tiles`
//! fault-service stalls (`fault.svc.gpu_wait` / `wait.tile_gate`) and collateral `cooling` PCIe
//! reads without compromising GPU/CPU memory coherency.
//!
//! ## Root causes measured in `r200-native4k-3200` and `r200-w5-rt-all`
//!
//! 1. **Fault `gpu_wait` dominates fault service time (98%):**
//!    `devmem.svc.phase.gpu_wait.us` = 5.99 s vs `readback` = 0.12 s (`r200-native4k-3200`);
//!    2.47 s vs 0.07 s (`r200-w5-rt-all`). Even though `gpu_written_demotes = 0` and
//!    `demoted_by.written = 8`, 85.4% of batched demotes (`6,301 / 7,377`) waited on the GPU
//!    and read back because `must_readback()` checked `gpu_writable`/`prot_none`/`pool` without
//!    checking whether *any* submission had been issued since `tile.born`.
//! 2. **Clean tiles blocked behind dirty tiles' GPU waits inside `demote_group`:**
//!    `demote_group` held all gates in the batch (up to 64 tiles; 16 with `NO_HITCH`) across
//!    `wait_for_tiles` + `readback_tiles_to_fd` (`demote_gate_us` = 2.52 s / 5.10 s;
//!    `wait.tile_gate` = 1.65 ms/frame on job threads). Splitting clean tiles into Phase 1
//!    demotes and releases their gates immediately before any GPU wait runs.
//! 3. **Redundant `read_ahead` after stale snapshot retries:**
//!    `on_fault` invoked `fault::read_ahead` unconditionally even after `Outcome::StaleRetry`
//!    or `Outcome::Gate`, adding another `wait_for_tiles` + batched readback while the
//!    faulting thread had not even unblocked (`snapshot_stale` = 465 of 1,159 in `r200-native4k-3200`).
//! 4. **Collateral `cooling` quarantine explosion (89.8 MB/f in `r200-native4k-3200`, 132.8 MB/f in `r200-w5-rt-all`):**
//!    `cooling.page.quarantine_bytes` = 525 MB (819 MB in `w5-rt-all`) vs 42 MB (25 MB) of
//!    actual CPU-touched pages; `cooling.collateral_bytes` = 260 MB (580 MB, 60-84% of cooling
//!    views); `backoff.probations` = 599 with `probation_bans` = 0; `demoted_by.fault` = 2,857
//!    across 2,774 distinct pages (1.03x); `lease.dropped` = 175 vs `came_back` = 28 (84% did
//!    not relapse). Tighter decay-based first holds/probations/leases and a collateral hold cap
//!    reclaim unchanged pages 2-2.5x faster while keeping doubling backoff and strike bans intact.

use std::sync::atomic::{
    AtomicU64, AtomicU8,
    Ordering::{Acquire, Relaxed, Release},
};

use parking_lot::MutexGuard;
use smallvec::SmallVec;

use super::demote::DemotePolicy;
use super::TileState;

/// Spin iterations on `tile.gate` before parking in the kernel futex.
pub(crate) const GATE_SPIN_ITERS: u32 = 64;
/// First mixed-view quarantine hold under `VICTORY_TILE_ASYNC_DEMOTE=1` (vs 60 default; `pool_promote`
/// caps at 30 when enabled). Raised from 32 -> 48 after `r200-w6-rt-all-v2` showed 32 triggered relapses.
pub(crate) const MIXEDQ_FIRST_HOLD: u64 = 48;
/// Maximum hold extension for a purely `Cause::Collateral` view (no CPU touch of its own).
/// Raised from 32 -> 64 after `r200-w6-rt-all-v2` showed 32 increased fault relapses by +74%.
pub(crate) const COLLATERAL_MAX_HOLD: u64 = 64;
/// First probation hold under `VICTORY_TILE_ASYNC_DEMOTE=1`: kept at 120 (matching `pool_promote` /
/// `vram_tiles_backoff`). Shrinking to 48 doubled `backoff.probations` (434 -> 886) and spiked
/// `cooling.cpu_bytes` 5.1x in `r200-w6-rt-all-v2`.
pub(crate) const FIRST_PROBATION_HOLD: u64 = 120;
/// Default quarantine lease under `VICTORY_TILE_ASYNC_DEMOTE=1` (vs 180 default). Raised from 96 -> 160
/// after `r200-w6-rt-all-v2` showed 66% relapse (`came_back=25` vs `dropped=13`).
pub(crate) const LEASE_FRAMES: u64 = 160;

/// Test hook: 0 = env decides, 1 = forced on, 2 = forced off.
#[cfg(test)]
pub(crate) static FORCE: AtomicU8 = AtomicU8::new(0);

static UNBORN_SKIPS: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT_CLEAN_SKIPS: AtomicU64 = AtomicU64::new(0);
static READAHEAD_STALE_SKIPS: AtomicU64 = AtomicU64::new(0);
static CLEAN_FIRST_BATCHES: AtomicU64 = AtomicU64::new(0);
static CLEAN_FIRST_TILES: AtomicU64 = AtomicU64::new(0);
static DEAD_GATES_DROPPED: AtomicU64 = AtomicU64::new(0);
static COLLATERAL_CAPPED: AtomicU64 = AtomicU64::new(0);
static COOLING_SAVED_FRAMES: AtomicU64 = AtomicU64::new(0);
static GATE_SPINS_WON: AtomicU64 = AtomicU64::new(0);
static GATE_CONTENDED: AtomicU64 = AtomicU64::new(0);

/// Parses a boolean runtime switch (`1|on|true`, case-insensitive, trimmed).
#[inline]
pub(crate) fn parse_switch(v: Option<&str>) -> bool {
    matches!(
        v.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true")
    )
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_switch(std::env::var("VICTORY_TILE_ASYNC_DEMOTE").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Release);
    on
}

/// Whether `VICTORY_TILE_ASYNC_DEMOTE` is active (default off; accepts `1|on|true`).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Acquire) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Outcome of a single-tile snapshot attempt, distinguishing exposed tiles from stale retries
/// so `on_fault` never triggers `read_ahead` on a retry or busy gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SnapshotOutcome {
    /// Host copy is current and aliases were exposed as `PROT_READ` (safe to read ahead).
    Exposed,
    /// Snapshot went stale due to a concurrent submission/rearm; caller will re-fault.
    StaleRetry,
    /// Tile died, vanished, or gate timed out.
    Skipped,
}

/// Sound test for whether any GPU submission could have written a tile since it was created.
///
/// `born` is sampled from `crate::devmem::issued()` inside `REG.lock()` before insertion and
/// publication, so no submission with `value <= born[lane]` could ever resolve this tile's
/// sparse-window address.
#[inline]
pub(super) fn no_submit_since_born(born: [u64; 2], issued: [u64; 2]) -> bool {
    issued[0] <= born[0] && issued[1] <= born[1]
}

/// Pure readback predicate (testable without a device or registry).
#[inline]
pub(super) fn needs_readback(
    async_demote: bool,
    policy: DemotePolicy,
    punched: bool,
    wrote: bool,
    gpu_writable: bool,
    prot_none: bool,
    any_pool_writable: bool,
    born: [u64; 2],
    issued: [u64; 2],
) -> bool {
    if policy == DemotePolicy::Written || punched || wrote {
        return true;
    }
    if async_demote && no_submit_since_born(born, issued) {
        return false;
    }
    policy != DemotePolicy::HostViewed && (gpu_writable || prot_none || any_pool_writable)
}

/// Sound readback check for `vram_tiles_demote`. Records `unborn_skips` when `VICTORY_TILE_ASYNC_DEMOTE=1`
/// proves that a potentially-writable tile had zero submissions issued since `born`.
#[inline]
pub(super) fn must_readback_tile(
    policy: DemotePolicy,
    tile: &TileState,
    prot_none: bool,
    aliases_writable: impl FnOnce() -> bool,
) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    let on = enabled();
    if policy == DemotePolicy::Written || tile.punched.load(SeqCst) || tile.wrote.load(SeqCst) {
        return true;
    }
    if on && no_submit_since_born(tile.born, crate::devmem::issued()) {
        UNBORN_SKIPS.fetch_add(1, Relaxed);
        return false;
    }
    if policy == DemotePolicy::HostViewed {
        return false;
    }
    tile.gpu_writable.load(SeqCst) || prot_none || aliases_writable()
}

/// Sound check for whether `snapshot_tile_to_read` / `seam_fast::enter_write` must wait on the GPU
/// and read the tile back to the host memfd.
#[inline]
pub(super) fn snapshot_needs_readback(tile: &TileState, issued: [u64; 2]) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    if !enabled() {
        return true;
    }
    if tile.punched.load(SeqCst) || tile.wrote.load(SeqCst) {
        return true;
    }
    if !tile.gpu_writable.load(SeqCst) || no_submit_since_born(tile.born, issued) {
        SNAPSHOT_CLEAN_SKIPS.fetch_add(1, Relaxed);
        return false;
    }
    true
}

/// Pure predicate: `read_ahead` should run only when a snapshot actually exposed the tile.
#[inline]
pub(super) fn should_read_ahead(async_demote: bool, outcome: SnapshotOutcome) -> bool {
    if !async_demote {
        return true;
    }
    let go = outcome == SnapshotOutcome::Exposed;
    if !go {
        READAHEAD_STALE_SKIPS.fetch_add(1, Relaxed);
    }
    go
}

/// Records a clean-first split inside `demote_group`.
#[inline]
pub(super) fn note_clean_first(clean_tiles: usize) {
    CLEAN_FIRST_BATCHES.fetch_add(1, Relaxed);
    CLEAN_FIRST_TILES.fetch_add(clean_tiles as u64, Relaxed);
}

/// Records a gate released immediately because its tile was already dead or gone.
#[inline]
pub(super) fn note_dead_gate_dropped() {
    DEAD_GATES_DROPPED.fetch_add(1, Relaxed);
}

/// Effective first hold for `mixedq` when `VICTORY_TILE_ASYNC_DEMOTE=1`.
#[inline]
pub(super) fn mixedq_first_hold(default: u64) -> u64 {
    if enabled() {
        default.min(MIXEDQ_FIRST_HOLD)
    } else {
        default
    }
}

/// Caps collateral hold duration so a non-CPU-struck neighbour view cannot cascade cooling for
/// hundreds of frames. Returns `(capped_until, saved_frames)`.
#[inline]
pub(super) fn cap_collateral_hold_with(async_demote: bool, until: u64, now: u64) -> (u64, u64) {
    if !async_demote {
        return (until, 0);
    }
    let cap = now.saturating_add(COLLATERAL_MAX_HOLD);
    if until > cap {
        (cap, until - cap)
    } else {
        (until, 0)
    }
}

#[inline]
pub(super) fn cap_collateral_hold(until: u64, now: u64) -> u64 {
    let (capped, saved) = cap_collateral_hold_with(enabled(), until, now);
    if saved != 0 {
        COLLATERAL_CAPPED.fetch_add(1, Relaxed);
        COOLING_SAVED_FRAMES.fetch_add(saved, Relaxed);
    }
    capped
}

/// Effective first probation hold (frames) when `VICTORY_TILE_ASYNC_DEMOTE=1`.
#[inline]
pub(super) fn first_probation(default: Option<u64>) -> Option<u64> {
    if enabled() {
        default.map(|d| d.min(FIRST_PROBATION_HOLD))
    } else {
        default
    }
}

/// Effective quarantine lease (frames) when `VICTORY_TILE_ASYNC_DEMOTE=1`.
#[inline]
pub(super) fn lease_frames(default: u64) -> u64 {
    if enabled() && default != 0 {
        default.min(LEASE_FRAMES)
    } else {
        default
    }
}

/// Spin-then-park acquisition for `tile.gate` when `VICTORY_TILE_ASYNC_DEMOTE=1` is active
/// (without double-spinning inside `no_hitch::lock_gate`).
#[inline]
pub(crate) fn lock_gate(gate: &parking_lot::Mutex<()>) -> MutexGuard<'_, ()> {
    if !enabled() {
        return super::written::no_hitch::lock_gate(gate);
    }
    if let Some(g) = gate.try_lock() {
        return g;
    }
    for _ in 0..GATE_SPIN_ITERS {
        std::hint::spin_loop();
        if let Some(g) = gate.try_lock() {
            GATE_SPINS_WON.fetch_add(1, Relaxed);
            return g;
        }
    }
    GATE_CONTENDED.fetch_add(1, Relaxed);
    let _span = crate::critspan::WAIT_TILE_GATE.span();
    let in_svc = crate::devmem::svc::in_service();
    if in_svc {
        crate::devmem::svc::phase(crate::devmem::svc::Phase::TileGate);
    }
    let g = gate.lock();
    if in_svc {
        crate::devmem::svc::phase(crate::devmem::svc::Phase::Answer);
    }
    g
}

/// Splits a batch's live indices into `(clean, dirty)` preserving key order.
/// Returns `true` when both subsets are non-empty (Phase 1 clean-first split applies).
#[inline]
pub(super) fn split_clean_dirty(total_live: usize, read_idx: &[usize]) -> (Vec<usize>, bool) {
    if !enabled() || read_idx.is_empty() || read_idx.len() >= total_live {
        return (Vec::new(), false);
    }
    let mut is_dirty: SmallVec<[bool; 64]> = smallvec::smallvec![false; total_live];
    for &i in read_idx {
        is_dirty[i] = true;
    }
    let clean: Vec<usize> = (0..total_live).filter(|&i| !is_dirty[i]).collect();
    let split = !clean.is_empty();
    (clean, split)
}

/// Counters exported under `vram_tiles.async_demote.*`.
pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    let items = [
        ("on", u64::from(enabled())),
        ("unborn_skips", UNBORN_SKIPS.load(Relaxed)),
        ("snapshot_clean_skips", SNAPSHOT_CLEAN_SKIPS.load(Relaxed)),
        ("readahead_stale_skips", READAHEAD_STALE_SKIPS.load(Relaxed)),
        ("clean_first_batches", CLEAN_FIRST_BATCHES.load(Relaxed)),
        ("clean_first_tiles", CLEAN_FIRST_TILES.load(Relaxed)),
        ("dead_gates_dropped", DEAD_GATES_DROPPED.load(Relaxed)),
        ("collateral_capped", COLLATERAL_CAPPED.load(Relaxed)),
        ("cooling_saved_frames", COOLING_SAVED_FRAMES.load(Relaxed)),
        ("gate_spins_won", GATE_SPINS_WON.load(Relaxed)),
        ("gate_contended", GATE_CONTENDED.load(Relaxed)),
    ];
    for (name, val) in items {
        out.push((format!("vram_tiles.async_demote.{name}"), val));
    }
}

#[cfg(test)]
#[path = "vram_tiles_async_demote_tests.rs"]
mod tests;
