//! `VICTORY_PROMOTE_V4=1` (default OFF; `1|on|true`, trimmed ASCII case-insensitive, cached `AtomicU8`,
//! runtime only — no shader cache key change): accelerates `vram_shadow` candidate admission and watch
//! capacity while strictly preserving coherency, UMA/Steam Deck opt-out, and `budget.rs` VRAM caps.
//!
//! ## Audit of `r200-w6-rt-5` (and `r200-w6-base`)
//!
//! In `r200-w6-rt-5/report.txt`, `placement rt` reports **375.5 MB/f** `not_promoted` reads (`459,366`
//! views) and **11.8 MB/f** writes with queue state `quiet`. That `quiet` label is `placement_np.rs`
//! reading `vram_tiles::hot::ask_state(page) == AskState::Quiet` (the `vram_tiles_async` held table,
//! NOT `vram_shadow::quiet`). Those files (`vram_tiles*`, `pcie_slim_v3*`, `pool_promote*`) are owned
//! separately (W7-02/W7-03); 207 logged `host.not_promoted` lines are `reason=indirect_args` and 46 are
//! `reason=unpromoted_other`, with `vram_tiles.slab_bytes = 1 GiB` full (`live_tiles = 15,997`) and
//! `vram_tiles.async.drains_fruitless = 151/535`.
//!
//! Inside `vram_shadow`, the same runs show real admission and capacity bottlenecks:
//! 1. **Full `CANDS` table permanently rejects hits & new ranges (`cands.rs`)**:
//!    `turned_away = 13,869` (`40,412` in base), `expired = 0`, `unripe = 4,414` (`4,611` in base;
//!    316 large `>= 256 KiB` verdicts totaling **294.5 MiB** stuck at `hits=1 of 2`).
//! 2. **8-frame `LATE_HITS` penalty (`cands_large.rs`)**:
//!    `large.taken = 2,726` (`10,132` in base), `moved_late = 81` (`260` in base) waited 8 frames
//!    instead of 2–3 once `CANDS` filled.
//! 3. **Sequential `delay_ms` (1500 ms) + `LOOK_MS` (1000 ms) latency (`knobs.rs`, `large_move.rs`)**:
//!    Large buffers waited 1.5 s before `large_move::step` even started the 1.0 s `stamp_trace` look
//!    window (`0x7073840000+25 MiB` created at +16 s, `0x7071340000+37 MiB` at +18 s).
//! 4. **Watch / small-cap cliffs (`counters.rs`, `knobs.rs`, `large_move.rs`)**:
//!    `shared.watched = 343` (`506/512` in base, `evicted = 169`), `large_move.looks = 130` (past
//!    `LARGE_MOST = 128`).
//! 5. **Steady-state admission disabled (`steady.rs`)**:
//!    `steady.* = 0`. When enabled by V4 alone, only **page-trapped** (`!plan.is_small()`, `PROT_NONE`)
//!    ranges are admitted (unless `VICTORY_PROMOTE_V4_STEADY_SMALL=1`), keeping exact fault-based
//!    coherency on both CPU reads and CPU writes, while cutting `WINDOW` from 90 to 30 frames.
//!
//! Safety:
//! * Disabled on UMA / Steam Deck (`crate::devmem::unified_memory()`) once a device exists.
//! * `budget::budget()` (384 MiB on 6 GiB GTX 1060, 1024 MiB on RTX 4090) is strictly enforced.
//! * `counters::LOOK_MS` (1000 ms), `AFTER_MS` (2000 ms), `standing.rs`, and `screen.rs` stay intact.
//! * `max_bytes()` stays 64 MiB so no single buffer starves a 6 GiB card's shadow budget.
//!
//! Counters: `promote_v4.*`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// Lowered pre-watch admission delay (legacy `knobs::delay_ms()` = 1500 ms).
/// The full `counters::LOOK_MS` (1000 ms) + seal coherency window still runs afterwards.
pub(in crate::phys::vram_shadow) const DELAY_MS: u64 = 250;
/// Faster expiry of unripe 1-frame transient ranges (legacy `verdict::unripe_after()` = 8 s).
pub(in crate::phys::vram_shadow) const UNRIPE_IDLE: Duration = Duration::from_secs(3);
/// Candidate table capacity under V4 (legacy `cands::MAX` = 4096).
pub(in crate::phys::vram_shadow) const MAX_CANDS: usize = 8192;
/// Large candidate capacity under V4 (legacy `cands_large::MAX_LARGE` = 1024).
pub(in crate::phys::vram_shadow) const MAX_LARGE: usize = 2048;
/// Distinct frames required for a late-arriving watched+sealed large range (legacy `LATE_HITS` = 8).
pub(in crate::phys::vram_shadow) const LATE_HITS_WATCHED: u32 = 3;
/// Small/medium watch table capacity under V4 (legacy `counters::WATCH_MOST` = 512).
pub(in crate::phys::vram_shadow) const WATCH_MOST: usize = 1024;
/// Large watch table capacity under V4 (legacy `counters::LARGE_MOST` = 128).
pub(in crate::phys::vram_shadow) const LARGE_MOST: usize = 256;
/// Refused large-range backoff history cap under V4 (legacy `large_move::TRIES_MOST` = 256).
pub(in crate::phys::vram_shadow) const LARGE_TRIES_MOST: usize = 512;
/// Small shadow cap under V4 (matches `steady::SMALL_CAP`; legacy = 192 with counters / 64 bare).
pub(in crate::phys::vram_shadow) const SMALL_CAP: usize = 384;
/// Frames a range must be written before `steady.rs` promotes it under V4 (legacy `WINDOW` = 90).
pub(in crate::phys::vram_shadow) const STEADY_WINDOW: u64 = 30;
/// Steady tracking book capacity under V4 (legacy `steady::BOOK_MOST` = 8192).
pub(in crate::phys::vram_shadow) const STEADY_BOOK_MOST: usize = 16384;

static C_UMA_GATED: AtomicU64 = AtomicU64::new(0);
static C_CANDS_FAST_EXPIRED: AtomicU64 = AtomicU64::new(0);
static C_CANDS_HEADROOM_TAKEN: AtomicU64 = AtomicU64::new(0);
static C_LARGE_LATE_FAST_HITS: AtomicU64 = AtomicU64::new(0);
static C_LARGE_HEADROOM_TAKEN: AtomicU64 = AtomicU64::new(0);
static C_WATCH_HEADROOM_USED: AtomicU64 = AtomicU64::new(0);
static C_LARGE_WATCH_HEADROOM_USED: AtomicU64 = AtomicU64::new(0);
static C_STEADY_TRAPPED_ADMITTED: AtomicU64 = AtomicU64::new(0);
static C_STEADY_SMALL_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_STEADY_FAST_WINDOW: AtomicU64 = AtomicU64::new(0);
static C_BUDGET_REFUSED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_STEADY_SMALL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::phys::vram_shadow) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

#[cfg(test)]
pub(in crate::phys::vram_shadow) fn set_test_steady_small(val: Option<bool>) {
    TEST_STEADY_SMALL.with(|c| c.set(val));
}

/// Parses `1|on|true` (trimmed, ASCII case-insensitive). Everything else is off.
pub(in crate::phys::vram_shadow) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_flag(cell: &AtomicU8, name: &str) -> bool {
    let on = parse_enabled(std::env::var(name).ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Raw env switch (or test override), cached in an `AtomicU8`.
#[inline]
pub(in crate::phys::vram_shadow) fn raw_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_PROMOTE_V4"),
    }
}

/// Whether V4 is allowed on this device: `false` on UMA / Steam Deck once a device exists.
#[inline]
pub(in crate::phys::vram_shadow) fn enabled() -> bool {
    if !raw_enabled() {
        return false;
    }
    if crate::record::shared().is_some() && crate::devmem::unified_memory() {
        C_UMA_GATED.fetch_add(1, Relaxed);
        return false;
    }
    true
}

/// Opt-in companion switch for untrapped small steady shadows (`VICTORY_PROMOTE_V4_STEADY_SMALL=1`).
/// Off by default so `VICTORY_PROMOTE_V4=1` admits only page-trapped (`PROT_NONE`) steady ranges.
#[inline]
pub(in crate::phys::vram_shadow) fn steady_small_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_STEADY_SMALL.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_PROMOTE_V4_STEADY_SMALL"),
    }
}

/// Pure policy helper: whether a promotion of `len` bytes fits within `budget` (from `budget.rs`).
#[inline]
#[allow(dead_code)] // exercised by tests and policy checks
pub(in crate::phys::vram_shadow) fn fits_budget(live_bytes: u64, len: u64, budget: u64) -> bool {
    let ok = live_bytes.saturating_add(len) <= budget;
    if !ok {
        C_BUDGET_REFUSED.fetch_add(1, Relaxed);
    }
    ok
}

/// Pure policy helper: whether `[start, start + len)` has enough whole 4 KiB pages for a
/// fault-coherent trapped shadow (`PROT_NONE`).
#[inline]
#[allow(dead_code)] // exercised by tests and policy checks
pub(in crate::phys::vram_shadow) fn is_trapped_eligible(start: u64, len: u64) -> bool {
    super::super::plan::whole_pages(start, len) >= super::super::MIN_PAGES
}

#[inline]
pub(in crate::phys::vram_shadow) fn max_cands(legacy: usize) -> usize {
    if enabled() { MAX_CANDS } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn max_large(legacy: usize) -> usize {
    if enabled() { MAX_LARGE } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn late_hits(legacy: u32, watched: bool) -> u32 {
    if enabled() && watched {
        C_LARGE_LATE_FAST_HITS.fetch_add(1, Relaxed);
        LATE_HITS_WATCHED
    } else {
        legacy
    }
}

#[inline]
pub(in crate::phys::vram_shadow) fn watch_most(legacy: usize) -> usize {
    if enabled() { WATCH_MOST } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn large_most(legacy: usize) -> usize {
    if enabled() { LARGE_MOST } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn large_tries_most(legacy: usize) -> usize {
    if enabled() { LARGE_TRIES_MOST } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_cands_fast_expired(n: u64) {
    if n != 0 {
        C_CANDS_FAST_EXPIRED.fetch_add(n, Relaxed);
    }
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_cands_headroom_taken() {
    C_CANDS_HEADROOM_TAKEN.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_large_headroom_taken() {
    C_LARGE_HEADROOM_TAKEN.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_watch_headroom_used(len: usize, legacy: usize) {
    if len > legacy {
        C_WATCH_HEADROOM_USED.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_large_watch_headroom_used(len: usize, legacy: usize) {
    if len > legacy {
        C_LARGE_WATCH_HEADROOM_USED.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_steady_trapped_admitted() {
    C_STEADY_TRAPPED_ADMITTED.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_steady_small_skipped() {
    C_STEADY_SMALL_SKIPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_steady_fast_window() {
    C_STEADY_FAST_WINDOW.fetch_add(1, Relaxed);
}

pub(in crate::phys::vram_shadow) fn counts(out: &mut Vec<(String, u64)>) {
    let on = enabled();
    for (name, v) in [
        ("on", u64::from(on)),
        ("uma_gated", C_UMA_GATED.load(Relaxed)),
        ("cands_expire_enabled", u64::from(super::super::cands::on())),
        ("cands_fast_expired", C_CANDS_FAST_EXPIRED.load(Relaxed)),
        ("cands_headroom_taken", C_CANDS_HEADROOM_TAKEN.load(Relaxed)),
        ("large_late_fast_hits", C_LARGE_LATE_FAST_HITS.load(Relaxed)),
        ("large_headroom_taken", C_LARGE_HEADROOM_TAKEN.load(Relaxed)),
        ("watch_headroom_used", C_WATCH_HEADROOM_USED.load(Relaxed)),
        ("large_watch_headroom_used", C_LARGE_WATCH_HEADROOM_USED.load(Relaxed)),
        ("steady_trapped_admitted", C_STEADY_TRAPPED_ADMITTED.load(Relaxed)),
        ("steady_small_skipped", C_STEADY_SMALL_SKIPPED.load(Relaxed)),
        ("steady_fast_window", C_STEADY_FAST_WINDOW.load(Relaxed)),
        ("budget_refused", C_BUDGET_REFUSED.load(Relaxed)),
        ("delay_ms", super::delay_ms()),
        ("small_cap", super::small_cap() as u64),
    ] {
        out.push((format!("promote_v4.{name}"), v));
    }
}

#[cfg(test)]
#[path = "tests_promote_v4.rs"]
mod tests;
