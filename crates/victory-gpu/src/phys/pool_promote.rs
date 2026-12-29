//! `VICTORY_POOL_VRAM_PROMOTE=1` (default OFF): faster VRAM shadow promotion for page-aligned
//! large GPU buffers inside the title's pool (`devmem::pool`), plus bounded cooling cooldowns so
//! unchanged pages return to VRAM promptly instead of staying on PCIe.
//!
//! **Root cause (live RTX 4090 telemetry, `s60-emit-slim-v2` & `s60-seam-only`):**
//! 1. `host.pool` writes (`297.4 MB/f` in `s60-emit-slim-v2`, `351.9 MB/f` in `s60-seam-only`):
//!    98.4% (`216.25 GB` / `219.79 GB`) and 99.3% (`305.29 GB` / `307.55 GB`) come from **one**
//!    24 MiB page-aligned pool buffer (`0x70f4620000+25165824`, `page_off=0x0`). It IS eligible
//!    for `vram_shadow` and eventually gets `created|Ok(())`, but only after waiting ~17 s behind
//!    `delay_ms` (1500 ms), `cands_large`'s `LATE_HITS = 8` penalty (when `CANDS` is full),
//!    `GATHER` (900 ms), and `batch::in_turn()` sorting shortest-first (putting 24 MiB dead last).
//!    Across 25 runs, every missed frame writes ~36.2 GB (`1,438` dispatches x 24 MiB) to PCIe.
//! 2. `host.cooling` reads (`576.6 MB/f`) and writes (`165.1 MB/f`):
//!    `vram_tiles.cooling.probe` shows **82-86%** of cooling pages are never written by the CPU
//!    during their hold (`56/65` in `s60-emit-slim-v2`, `446/532` in `s60-seam-only`).
//!    `vram_tiles_smooth` (`smooth.on=1`) quadrupled fault cooldowns (`30 -> 120` frames), cut
//!    strikes (`3 -> 2`), quadrupled forgiveness (`600 -> 2400`), and dropped the graded 120-frame
//!    first probation in favor of an immediate 600-frame hold. Combined with mixed-view collateral
//!    holds (`1.66 GB` collateral vs `86 MB` CPU bytes), a single untouched page pins whole views
//!    on PCIe.
//!
//! **What `VICTORY_POOL_VRAM_PROMOTE=1` enables (all safety checks preserved):**
//! - Page-aligned pool buffers >= `VICTORY_POOL_VRAM_PROMOTE_MIN_KIB` (default 1024 KiB) skip
//!   `cands_large`'s `LATE_HITS = 8` penalty, skip `delay_ms` **once** per range (never retrying a
//!   refused/banned buffer), skip `GATHER`, and sort ahead of non-priority buffers in `batch::in_turn()`.
//!   All `vram_shadow` safety checks (`screen::cpu_written`, `bans`, `standing`, `seal`, GPU idle
//!   wait, trapped interior pages, fault demotion) run unchanged.
//! - Fault cooldowns cap back to `(base=30, max_strikes=3, forgive=600)` with the graded 120-frame
//!   first probation so one-time init touches return 4-5x sooner while true per-frame CPU writers
//!   still escalate (`120 -> 600 -> ban` / `30 -> 60 -> 120 -> ban`).
//! - First mixed-view quarantine hold caps to `30` frames (on the 16-frame fine grid); relapsing
//!   views still double exponentially and permanent (banned-page) views still start at `600` frames.
//! - `vram_tiles_args` tracks exact sub-page byte ranges (`overlaps_bytes`) alongside 64 KiB page
//!   blocking (`contains`/`any` stay page-wide for sparse tiles so split-brain cannot return).
//!
//! Counters: `vram_pool_promote.{on,fast_tracked,prioritized,shadows_created,late_skipped,skipped_repeat}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::Mutex;
use victory_devmem::GRANULE;

/// Most distinct pool ranges tracked for one-shot fast-tracking / priority ordering.
const MOST: usize = 256;
/// Default minimum byte length for pool-buffer fast-tracking (1 MiB).
const DEFAULT_MIN_KIB: u64 = 1024;
/// Bounded fault-cooldown parameters when `VICTORY_POOL_VRAM_PROMOTE=1`.
pub(crate) const FAULT_BASE_CAP: u64 = 30;
pub(crate) const FAULT_STRIKES_MIN: u32 = 3;
pub(crate) const FAULT_FORGIVE_CAP: u64 = 600;
/// Bounded first mixed-view quarantine hold (frames) when `VICTORY_POOL_VRAM_PROMOTE=1`.
pub(crate) const MIXED_FIRST_HOLD_CAP: u64 = 30;

static FAST_TRACKED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static PRIORITY: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Fast-track attempt counts per range under `VICTORY_TILE_POOL_FAST=1` (`u8::MAX` = settled/created).
static RETRY_BUDGET: Mutex<Vec<((u64, u64), u8)>> = Mutex::new(Vec::new());
static PRIORITY_NONEMPTY: AtomicBool = AtomicBool::new(false);

static C_FAST_TRACKED: AtomicU64 = AtomicU64::new(0);
static C_PRIORITIZED: AtomicU64 = AtomicU64::new(0);
static C_SHADOWS_CREATED: AtomicU64 = AtomicU64::new(0);
static C_LATE_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_SKIPPED_REPEAT: AtomicU64 = AtomicU64::new(0);
static C_RETRY_GRANTED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Tests: force switch on/off on this thread without mutating global env vars.
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = !matches!(
        std::env::var("VICTORY_POOL_VRAM_PROMOTE")
            .ok()
            .as_deref()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false")
    );
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_POOL_VRAM_PROMOTE` is active (default ON since `r200-w1-rt-clean`; `=0|off|false` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Minimum length (bytes) for pool fast-tracking (`VICTORY_POOL_VRAM_PROMOTE_MIN_KIB`, default 1024).
pub(crate) fn min_bytes() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_POOL_VRAM_PROMOTE_MIN_KIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_MIN_KIB)
            .max(64)
            << 10
    })
}

/// Pure eligibility predicate for pool-buffer shadow fast-tracking.
/// Requires page alignment (`start % GRANULE == 0`) so there are zero 4 KiB CPU seam edges.
#[inline]
pub(crate) fn qualifies(start: u64, len: u64, min_bytes: u64, max_bytes: u64, in_pool: bool) -> bool {
    in_pool && len >= min_bytes && len <= max_bytes && start >= 0x10000 && start % GRANULE == 0
}

/// Pure policy: whether `cands_large` should skip the `LATE_HITS = 8` penalty for a pool range.
#[inline]
pub(crate) fn skip_late_penalty_for(on: bool, start: u64, len: u64, min_bytes: u64, max_bytes: u64, in_pool: bool) -> bool {
    on && qualifies(start, len, min_bytes, max_bytes, in_pool)
}

pub(crate) fn skip_late_penalty(start: u64, len: u64, max_bytes: u64) -> bool {
    let min = cooling_slim_v2::effective_pool_min_bytes(min_bytes());
    if !enabled() || !qualifies(start, len, min, max_bytes, crate::devmem::pool::contains_range(start, len)) {
        return false;
    }
    C_LATE_SKIPPED.fetch_add(1, Relaxed);
    true
}

/// Marks `(start, len)` as fast-tracked (once per range by default, or up to 2 attempts under
/// `VICTORY_TILE_POOL_FAST=1` when the first attempt did not settle/create) and queued as priority
/// in `batch::in_turn`. Returns `true` when `delay_ms` may be skipped for this ripe pool buffer.
pub(crate) fn fast_track(start: u64, len: u64, max_bytes: u64) -> bool {
    let min = cooling_slim_v2::effective_pool_min_bytes(min_bytes());
    if !enabled() || !qualifies(start, len, min, max_bytes, crate::devmem::pool::contains_range(start, len)) {
        return false;
    }
    let pool_fast = crate::phys::vram_tiles::pool_fast::enabled();
    let mut tried = FAST_TRACKED.lock();
    if tried.contains(&(start, len)) {
        if pool_fast {
            let mut budget = RETRY_BUDGET.lock();
            if let Some(entry) = budget.iter_mut().find(|(r, _)| *r == (start, len))
                && entry.1 == 1
            {
                entry.1 = 2;
                drop(budget);
                drop(tried);
                let mut prio = PRIORITY.lock();
                if prio.len() < MOST && !prio.contains(&(start, len)) {
                    prio.push((start, len));
                    PRIORITY_NONEMPTY.store(true, Release);
                    C_PRIORITIZED.fetch_add(1, Relaxed);
                }
                C_RETRY_GRANTED.fetch_add(1, Relaxed);
                return true;
            }
        }
        C_SKIPPED_REPEAT.fetch_add(1, Relaxed);
        return false;
    }
    if tried.len() >= MOST {
        return false;
    }
    tried.push((start, len));
    drop(tried);
    if pool_fast {
        let mut budget = RETRY_BUDGET.lock();
        if budget.len() < MOST {
            budget.push(((start, len), 1));
        }
    }
    let mut prio = PRIORITY.lock();
    if prio.len() < MOST && !prio.contains(&(start, len)) {
        prio.push((start, len));
        PRIORITY_NONEMPTY.store(true, Release);
        C_PRIORITIZED.fetch_add(1, Relaxed);
    }
    C_FAST_TRACKED.fetch_add(1, Relaxed);
    true
}

/// Whether `(start, len)` is a fast-tracked pool buffer awaiting batch shadow creation.
/// Under `VICTORY_COOLING_SLIM_V2=1` (with `pcie_slim_v3` off), only the highest occupied size
/// tier (`>= 24 MiB` Mega > `>= 12 MiB` Giant > `>= 4 MiB` Large > `< 4 MiB` Small) reports
/// priority so 24–48 MiB writers move in Batch #1 ahead of smaller pool buffers.
#[inline]
pub(crate) fn is_priority(start: u64, len: u64) -> bool {
    if !PRIORITY_NONEMPTY.load(Acquire) {
        return false;
    }
    let slim = cooling_slim_v2::enabled();
    let v3 = crate::phys::pcie_slim_v3::enabled();
    let prio = PRIORITY.lock();
    if !prio.contains(&(start, len)) {
        return false;
    }
    let max_tier = if slim && !v3 {
        prio.iter().map(|&(_, l)| cooling_slim_v2::pool_priority_tier(l)).max().unwrap_or(0)
    } else {
        0
    };
    let allow = cooling_slim_v2::tiered_priority_filter(slim, v3, max_tier, len);
    if slim && !v3 && max_tier != 0 {
        cooling_slim_v2::note_pool_priority_decision(cooling_slim_v2::pool_priority_tier(len), !allow);
    }
    allow
}

/// Clears priority status once the shadow attempt settles (created or permanently refused).
pub(crate) fn finish_priority(start: u64, len: u64, created: bool) {
    if created {
        C_SHADOWS_CREATED.fetch_add(1, Relaxed);
        let mut budget = RETRY_BUDGET.lock();
        if let Some(entry) = budget.iter_mut().find(|(r, _)| *r == (start, len)) {
            entry.1 = u8::MAX;
        }
        drop(budget);
        if cooling_slim_v2::enabled() && FAST_TRACKED.lock().contains(&(start, len)) {
            cooling_slim_v2::note_pool_created();
        }
    }
    if !PRIORITY_NONEMPTY.load(Acquire) {
        return;
    }
    let mut prio = PRIORITY.lock();
    if let Some(pos) = prio.iter().position(|&r| r == (start, len)) {
        prio.swap_remove(pos);
        if prio.is_empty() {
            PRIORITY_NONEMPTY.store(false, Release);
        }
    }
}

/// Pure cooling policy: caps fault cooldown `(base, max_strikes, forgive)` when `on` is true so
/// unchanged pages (82-86% in live probe telemetry) do not sit off VRAM for 120-2400 frames.
#[inline]
pub(crate) fn fault_cooling_params_for(on: bool, limits: (u64, u32), forgive: u64) -> ((u64, u32), u64) {
    if !on {
        return (limits, forgive);
    }
    let base = limits.0.min(FAULT_BASE_CAP);
    let strikes = if limits.1 == 0 { 0 } else { limits.1.max(FAULT_STRIKES_MIN) };
    let forgive = if forgive == 0 { 0 } else { forgive.min(FAULT_FORGIVE_CAP) };
    ((base, strikes), forgive)
}

#[inline]
pub(crate) fn fault_cooling_params(limits: (u64, u32), forgive: u64) -> ((u64, u32), u64) {
    fault_cooling_params_for(enabled(), limits, forgive)
}

/// Pure cooling policy: keeps the graded first probation (`default`) when `on` is true, so a
/// one-time init touch returns in 120 frames instead of 600 while a repeated writer still bans on #3.
#[inline]
pub(crate) fn first_probation_for(on: bool, default: Option<u64>) -> Option<u64> {
    if on { default } else { None }
}

/// Pure cooling policy: caps first mixed-view quarantine hold to [`MIXED_FIRST_HOLD_CAP`] frames.
/// Permanent (banned-page) views still start at `LONG_HOLD` (600) in `mixedq::plan_backoff`.
#[inline]
pub(crate) fn cooling_base_frames_for(on: bool, default: u64) -> u64 {
    if on { default.min(MIXED_FIRST_HOLD_CAP) } else { default }
}

#[inline]
pub(crate) fn cooling_base_frames(default: u64) -> u64 {
    cooling_base_frames_for(enabled(), default)
}

#[cfg(test)]
pub(crate) fn test_reset() {
    FAST_TRACKED.lock().clear();
    PRIORITY.lock().clear();
    RETRY_BUDGET.lock().clear();
    PRIORITY_NONEMPTY.store(false, Release);
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("fast_tracked", C_FAST_TRACKED.load(Relaxed)),
        ("prioritized", C_PRIORITIZED.load(Relaxed)),
        ("shadows_created", C_SHADOWS_CREATED.load(Relaxed)),
        ("late_skipped", C_LATE_SKIPPED.load(Relaxed)),
        ("skipped_repeat", C_SKIPPED_REPEAT.load(Relaxed)),
        ("retry_granted", C_RETRY_GRANTED.load(Relaxed)),
    ] {
        out.push((format!("vram_pool_promote.{name}"), v));
    }
    cooling_slim_v2::counts(out);
}

#[cfg(test)]
#[path = "pool_promote_tests.rs"]
mod tests;

#[path = "cooling_slim_v2.rs"]
pub(crate) mod cooling_slim_v2;
