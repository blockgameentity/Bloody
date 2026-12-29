//! `VICTORY_TILE_POOL_FAST=1` (accepts `1|on|true`, default off): eliminates `tile.gate` lock/fence
//! stalls (`wait.tile_gate`, `fault.svc.tile_gate`) during GPU waits and dampens CPU fault-demote
//! storms on hot pool-adjacent pages without weakening GPU/CPU coherency.
//!
//! ## Evidence (`r200-w6-base`, `r200-w6-rt-5`, `r200-w6-rt-7`, `r200-w6-rt-all-v2`)
//!
//! 1. **92–99% of `tile.gate` hold time is GPU waits, not readback:**
//!    - `keep_whole.demote_gate_us`: `12.90 s` (base), `13.88 s` (rt5), `10.40 s` (v2)
//!      vs `demote_gpu_us`: `8.80 s` / `4.86 s` / `6.55 s`
//!      vs `demote_readback_us`: `0.52 s` / `0.58 s` / `0.29 s`.
//!    - `devmem.svc.phase.gpu_wait.us`: `8.27 s` / `4.54 s` / `8.82 s`
//!      vs `devmem.svc.phase.readback.us`: `0.04 s` / `0.05 s` / `0.06 s`.
//!    - `demote_group`, `demote_key_waited`, and `snapshot_tile_to_read_status` all acquired
//!      `tile.gate` (up to 16–64 tiles at once) *before* calling `wait_for_tiles`, blocking every
//!      concurrent job thread (`wait.tile_gate`) and fault thread (`fault.svc.tile_gate`) for the
//!      entire 10–250 ms GPU timeline wait.
//! 2. **Unlocked pre-wait + bounded retry (sound in all `vram_tiles_wait` modes):**
//!    - Sample `pre_issued = crate::devmem::issued()` and run `wait_for_tiles` with **zero**
//!      `tile.gate`s held.
//!    - Re-acquire gates in key order, re-validate `Arc::ptr_eq`, `!dead`, and `must_readback`.
//!    - If `issued_now` has not advanced past `pre_issued` (and `!vram_tiles_wait::ledger_on()`),
//!      no newer submission can have written VRAM -> skip the gated `wait_for_tiles` completely!
//!    - Under `VICTORY_TILE_POOL_FAST=1`, if a submission raced in between pre-wait and gate lock,
//!      drop the gates and retry unlocked up to [`MAX_UNLOCKED_RETRIES`] times before falling back
//!      to a final gated wait (guaranteeing forward progress and zero livelock).
//! 3. **Fault-storm dampener (default-off under `VICTORY_TILE_POOL_FAST=1`):**
//!    - When a page suffers repeated CPU fault demotions inside [`STORM_WINDOW_FRAMES`], floor its
//!      cooldown (`120` on 2nd, `600` on 3rd+) so it cannot relapse into a rapid promote/fault/wait
//!      cycle while clean pool buffers remain fast-tracked.

use std::sync::Arc;
use std::sync::atomic::{
    AtomicU64, AtomicU8,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use std::time::Instant;

use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use victory_devmem::vram_tiles::PageKey;

use super::demote::DemotePolicy;
use super::TileState;

/// Maximum times a dirty tile/batch drops its gates to wait outside before falling back to a
/// final gated wait (bounds latency while guaranteeing forward progress under continuous submits).
pub(crate) const MAX_UNLOCKED_RETRIES: u32 = 2;
/// Window (frames) for detecting repeated CPU fault-demotes on one page.
pub(crate) const STORM_WINDOW_FRAMES: u64 = 120;
/// Cooldown floor (frames) on the 2nd fault inside `STORM_WINDOW_FRAMES`.
pub(crate) const STORM_REPEAT_HOLD: u64 = 120;
/// Cooldown floor (frames) on the 3rd+ fault inside `STORM_WINDOW_FRAMES`.
pub(crate) const STORM_HEAVY_HOLD: u64 = 600;
const STORM_MAX_PAGES: usize = 4096;
const STORM_QUARANTINE_CAP: usize = 32_768;

/// Test hook: 0 = env decides, 1 = forced on, 2 = forced off.
#[cfg(test)]
pub(crate) static FORCE: AtomicU8 = AtomicU8::new(0);

static UNLOCKED_WAITS: AtomicU64 = AtomicU64::new(0);
static UNLOCKED_WAITS_HIT: AtomicU64 = AtomicU64::new(0);
static UNLOCKED_WAITS_MISSED: AtomicU64 = AtomicU64::new(0);
static UNLOCKED_WAITS_RETRIED: AtomicU64 = AtomicU64::new(0);
static UNLOCKED_SNAPSHOT_WAITS: AtomicU64 = AtomicU64::new(0);
static STORM_CLAMPED: AtomicU64 = AtomicU64::new(0);
static PRE_WAIT_US: AtomicU64 = AtomicU64::new(0);
static GATED_FALLBACK_WAITS: AtomicU64 = AtomicU64::new(0);

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = super::async_demote::parse_switch(
        std::env::var("VICTORY_TILE_POOL_FAST").ok().as_deref(),
    );
    cell.store(if on { 2 } else { 1 }, Release);
    on
}

/// Whether `VICTORY_TILE_POOL_FAST` is active (default off; accepts `1|on|true`).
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

/// Whether unlocked GPU waits before taking `tile.gate` are active
/// (`VICTORY_TILE_POOL_FAST=1` or `VICTORY_TILE_ASYNC_DEMOTE=1`).
#[inline]
pub(crate) fn unlocked_wait_enabled() -> bool {
    enabled() || super::async_demote::enabled()
}

/// Pure soundness check: did an unlocked GPU wait covering `pre_waited` (`[gfx, cmp]`) already
/// cover every submission visible at `issued_now`?
///
/// In `Mode::Ledger`, alias additions between the pre-wait and gate lock could broaden the write
/// set, so `ledger_on` conservatively forces a re-check.
#[inline]
pub(crate) fn wait_covered_with(
    pre_waited: Option<[u64; 2]>,
    issued_now: [u64; 2],
    ledger_on: bool,
) -> bool {
    if ledger_on {
        return false;
    }
    match pre_waited {
        Some(done) => issued_now[0] <= done[0] && issued_now[1] <= done[1],
        None => false,
    }
}

/// Live wrapper for [`wait_covered_with`], updating hit/miss telemetry.
#[inline]
pub(crate) fn wait_covered(pre_waited: Option<[u64; 2]>, issued_now: [u64; 2]) -> bool {
    let hit = wait_covered_with(
        pre_waited,
        issued_now,
        crate::phys::vram_tiles_wait::ledger_on(),
    );
    if pre_waited.is_some() {
        if hit {
            UNLOCKED_WAITS_HIT.fetch_add(1, Relaxed);
        } else {
            UNLOCKED_WAITS_MISSED.fetch_add(1, Relaxed);
        }
    }
    hit
}

/// Records the elapsed microseconds of an unlocked `wait_for_tiles` call.
#[inline]
fn note_pre_wait(t0: Instant) {
    PRE_WAIT_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
    UNLOCKED_WAITS.fetch_add(1, Relaxed);
}

/// Pre-waits outside ALL `tile.gate`s for any tile in `tiles` that appears to need readback.
/// Returns `Some(pre_issued)` if a wait completed for that `issued()` snapshot.
pub(super) fn pre_wait_group(
    tiles: &[(PageKey, Arc<TileState>)],
    policy: DemotePolicy,
    already_waited: bool,
) -> Option<[u64; 2]> {
    if !unlocked_wait_enabled() || tiles.is_empty() {
        return None;
    }
    if already_waited && crate::phys::vram_tiles_wait::mode() == crate::phys::vram_tiles_wait::Mode::Off {
        return Some(crate::devmem::issued());
    }
    let dirty: Vec<(PageKey, &Arc<TileState>)> = {
        let reg = super::REG.lock_for(super::remap_fast::Inflight::None);
        tiles
            .iter()
            .filter_map(|(key, tile)| {
                let e = reg.get(*key)?;
                if Arc::ptr_eq(tile, &e.tile)
                    && !tile.dead.load(SeqCst)
                    && super::async_demote::must_readback_tile(policy, tile, e.prot_none, || {
                        e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va))
                    })
                {
                    Some((*key, tile))
                } else {
                    None
                }
            })
            .collect()
    };
    if dirty.is_empty() {
        return None;
    }
    let pre_issued = crate::devmem::issued();
    let t0 = Instant::now();
    let gpu = super::kw::timed_in(&super::kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
    super::sync::wait_for_tiles(&dirty);
    drop(gpu);
    note_pre_wait(t0);
    Some(pre_issued)
}

/// Pre-waits outside `tile.gate` for a single tile in `demote_key_waited`.
pub(super) fn pre_wait_single(
    key: PageKey,
    tile: &Arc<TileState>,
    policy: DemotePolicy,
    already_waited: bool,
) -> Option<[u64; 2]> {
    if !unlocked_wait_enabled() || tile.dead.load(SeqCst) {
        return None;
    }
    if already_waited && crate::phys::vram_tiles_wait::mode() == crate::phys::vram_tiles_wait::Mode::Off {
        return Some(crate::devmem::issued());
    }
    let needs = {
        let reg = super::REG.lock_for(super::remap_fast::Inflight::None);
        reg.get(key).is_some_and(|e| {
            Arc::ptr_eq(tile, &e.tile)
                && !tile.dead.load(SeqCst)
                && super::async_demote::must_readback_tile(policy, tile, e.prot_none, || {
                    e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va))
                })
        })
    };
    if !needs {
        return None;
    }
    let pre_issued = crate::devmem::issued();
    let t0 = Instant::now();
    let gpu = super::kw::timed_in(&super::kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
    super::sync::wait_for_tiles(&[(key, tile)]);
    drop(gpu);
    note_pre_wait(t0);
    Some(pre_issued)
}

/// Pre-waits outside `tile.gate` for `snapshot_tile_to_read_status` so fault-service GPU waits
/// never stall concurrent job threads on `wait.tile_gate`.
pub(super) fn pre_wait_snapshot(key: PageKey, tile: &Arc<TileState>) -> Option<[u64; 2]> {
    if !unlocked_wait_enabled() || tile.dead.load(SeqCst) {
        return None;
    }
    let pre_issued = crate::devmem::issued();
    if !super::async_demote::snapshot_needs_readback(tile, pre_issued) {
        return None;
    }
    let t0 = Instant::now();
    super::sync::wait_for_tiles(&[(key, tile)]);
    note_pre_wait(t0);
    UNLOCKED_SNAPSHOT_WAITS.fetch_add(1, Relaxed);
    Some(pre_issued)
}

/// Ensures `gates` holds a lock for every dirty tile in `dirty_keys` in ascending key order when
/// dropping-and-retrying before a gated wait. Returns `true` when `pre_waited` covered `issued_now`
/// (caller must re-validate live/dead entries under `REG` after a retry returned locks).
pub(super) fn wait_for_dirty_retry<'a>(
    tiles: &'a [(PageKey, Arc<TileState>)],
    dirty_keys: &[(PageKey, &'a Arc<TileState>)],
    gates: &mut [Option<MutexGuard<'a, ()>>],
    live_ti: &[usize],
    pre_waited: &mut Option<[u64; 2]>,
) -> bool {
    let issued_now = crate::devmem::issued();
    if wait_covered(*pre_waited, issued_now) {
        return true;
    }
    if dirty_keys.is_empty() {
        return true;
    }
    if enabled() {
        for _ in 0..MAX_UNLOCKED_RETRIES {
            UNLOCKED_WAITS_RETRIED.fetch_add(1, Relaxed);
            for &ti in live_ti {
                gates[ti] = None;
            }
            let target = crate::devmem::issued();
            let t0 = Instant::now();
            let gpu = super::kw::timed_in(&super::kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
            super::sync::wait_for_tiles(dirty_keys);
            drop(gpu);
            note_pre_wait(t0);
            *pre_waited = Some(target);
            // `live_ti` is strictly ascending (key order).
            for &ti in live_ti {
                gates[ti] = Some(super::async_demote::lock_gate(&tiles[ti].1.gate));
            }
            if wait_covered(*pre_waited, crate::devmem::issued()) {
                return true;
            }
        }
    }
    GATED_FALLBACK_WAITS.fetch_add(1, Relaxed);
    let gpu = super::kw::timed_in(&super::kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
    super::sync::wait_for_tiles(dirty_keys);
    drop(gpu);
    *pre_waited = Some(crate::devmem::issued());
    false
}

/// Bounded per-page CPU fault-storm detector.
#[derive(Default)]
pub(crate) struct StormDampener {
    seen: FxHashMap<PageKey, (u64, u32)>,
}

impl StormDampener {
    /// Records a CPU fault-demote of `key` at `now`. Returns a cooldown floor `until` frame when
    /// the page is thrashing (`>= 2` faults inside [`STORM_WINDOW_FRAMES`]).
    pub(crate) fn record(&mut self, key: PageKey, now: u64) -> Option<u64> {
        if self.seen.len() >= STORM_MAX_PAGES && !self.seen.contains_key(&key) {
            self.seen.retain(|_, (last, _)| now.saturating_sub(*last) <= STORM_WINDOW_FRAMES);
            if self.seen.len() >= STORM_MAX_PAGES {
                self.seen.clear();
            }
        }
        let e = self.seen.entry(key).or_insert((now, 0));
        if now.saturating_sub(e.0) > STORM_WINDOW_FRAMES {
            e.1 = 0;
        }
        e.0 = now;
        e.1 = e.1.saturating_add(1);
        match e.1 {
            0 | 1 => None,
            2 => Some(now.saturating_add(STORM_REPEAT_HOLD)),
            _ => Some(now.saturating_add(STORM_HEAVY_HOLD)),
        }
    }
}

static STORM: Mutex<Option<StormDampener>> = Mutex::new(None);

/// Applies the fault-storm cooldown floor when `VICTORY_TILE_POOL_FAST=1` is active.
/// Never shortens an existing cooldown and never overrides permanent bans.
pub(super) fn dampen_fault_storm<T>(
    reg: &mut victory_devmem::vram_tiles::TileRegistry<T>,
    key: PageKey,
    now: u64,
) {
    if !enabled() || reg.is_host(key) {
        return;
    }
    let floor = STORM.lock().get_or_insert_with(Default::default).record(key, now);
    let Some(floor_until) = floor else { return };
    let cur = reg.cooldown_until(key).unwrap_or(0);
    if cur < floor_until {
        let added = reg.quarantine_pages(&[key], floor_until, cur, now, STORM_QUARANTINE_CAP);
        if added != 0 {
            STORM_CLAMPED.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
pub(crate) fn test_reset_storm() {
    if let Some(s) = STORM.lock().as_mut() {
        s.seen.clear();
    }
}

/// Counters exported under `vram_tiles.pool_fast.*`.
pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, val) in [
        ("on", u64::from(enabled())),
        ("unlocked_waits", UNLOCKED_WAITS.load(Relaxed)),
        ("unlocked_waits_hit", UNLOCKED_WAITS_HIT.load(Relaxed)),
        ("unlocked_waits_missed", UNLOCKED_WAITS_MISSED.load(Relaxed)),
        ("unlocked_waits_retried", UNLOCKED_WAITS_RETRIED.load(Relaxed)),
        ("unlocked_snapshot_waits", UNLOCKED_SNAPSHOT_WAITS.load(Relaxed)),
        ("gated_fallback_waits", GATED_FALLBACK_WAITS.load(Relaxed)),
        ("storm_clamped", STORM_CLAMPED.load(Relaxed)),
        ("pre_wait_us", PRE_WAIT_US.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.pool_fast.{name}"), val));
    }
}

#[cfg(test)]
#[path = "vram_tiles_pool_fast_tests.rs"]
mod tests;
