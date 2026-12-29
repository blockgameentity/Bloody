//! `VICTORY_PCIE_SLIM_V3=1` (default OFF; `1|on|true`, no warm needed):
//! targets the remaining ~449 MB/f PCIe traffic observed in `r200-w3-rt-clean` / `r200-w3-emit7`
//! with `SEAM_ADAPT_V2=1` already active.
//!
//! 1. **Pool startup burst (`host.pool` write `68.1 MB/f` in `r200-w3-rt-clean`)**:
//!    98.3% (`104.87 GB` / `106.67 GB`) is one 24 MiB buffer (`0x70f4620000+25165824`) written
//!    ~2,083–4,167 times during the first 1–2 census frames before its shadow is created.
//!    `vram_shadow::batch::in_turn()` sorted priority pool buffers smallest-first, putting 24 MiB
//!    dead last behind 38 smaller buffers. With V3 on, priority pool buffers sort largest-first
//!    so the giant buffers move in Batch #1.
//! 2. **Expired-hold `AskState::Quiet` stall (`not_promoted` read `35.0 MB/f`, write `8.9 MB/f`)**:
//!    `vram_tiles_smooth` skips `Queue::lift_backoff()` on cooldown expiry (`backoff_lift_skipped=113`,
//!    `backoff_lifted=0`), and `lift_backoff` only pulled future timestamps back to `now` (still
//!    leaving them `Quiet` for another full `RETRY_AFTER = 2s`). V3 allows expiry-triggered lifts
//!    and expires future-backed-off entries immediately (keeping `strikes` intact so truly fruitless
//!    ranges back off again right away).
//! 3. **Bounded `Quiet` `unpromoted_other` diagnosis + re-ask**:
//!    On the deferred `placement-census` thread, classifies `AskState::Quiet` views into
//!    `coherent_defer` / `no_views` / `other_ready` and bounds re-asks of `other_ready` ranges
//!    (`REASK_CAP = 3` per page, `REASK_GAP = 1s`).
//! 4. **Mixed-view quarantine excess-hold cap (`cooling` `243.1 MB/f` R + `70.3 MB/f` W)**:
//!    94.6% of non-tile cooling pages are `quarantine` pages (`3.98 GB`), 50.9% pure `collateral`.
//!    Leaves `vram_tiles_seam_adapt.rs` constants `V2_QUARANTINE_FIRST`/`V2_QUARANTINE_MAX` and
//!    `Cause::Collateral` holds untouched (no `fallback_demote` storm), while capping `Cause::Until`
//!    own-hold escalation to at most `cause_hold + EXTRA_HOLD_CAP` (64 frames, 16-frame grid).
//! 5. **`indirect_args` sub-page diagnostics**:
//!    Records exact byte ranges in `vram_tiles_args` and counts edge-only disjoint views vs real
//!    byte overlaps without ever allowing sparse tiles on an `indirect_args` page (zero split-brain).
//!
//! Counters: `pcie_slim_v3.*`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_devmem::GRANULE;

/// Maximum extra frames a `Cause::Until` mixed-view quarantine may hold past its cause's cooldown.
pub(crate) const EXTRA_HOLD_CAP: u64 = 64;
const FINE_GRID: u64 = 16;
/// Per-page cap on census-triggered re-asks of `other_ready` `Quiet` pages.
pub(crate) const REASK_CAP: u32 = 3;
/// Minimum interval between census-triggered re-asks for the same page.
pub(crate) const REASK_GAP: Duration = Duration::from_secs(1);
const REASK_BOOK_MAX: usize = 4096;

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

pub(crate) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_enabled(std::env::var("VICTORY_PCIE_SLIM_V3").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_PCIE_SLIM_V3` is active (default OFF; `1|on|true`).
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

/// Sort key for `vram_shadow::batch::in_turn`.
/// Default (`v3 == false`): `(!prio, len, start)`.
/// With `v3 == true`: priority pool buffers sort largest-first so 24 MiB `0x70f4620000` moves first.
#[inline]
pub(crate) fn pool_batch_sort_key(v3: bool, prio: bool, len: u64, start: u64) -> (bool, u64, u64) {
    let order_len = if v3 && prio { u64::MAX - len } else { len };
    (!prio, order_len, start)
}

/// Caps a `Cause::Until` mixed-view quarantine end `planned` against the cause's finite `cause_hold`.
/// Returns `(final_until, frames_saved)`. Never shortens below `cause_hold`.
#[inline]
pub(crate) fn cap_until_hold(planned: u64, cause_hold: u64) -> (u64, u64) {
    let extra = if super::vram_shadow::args::split::enabled() {
        super::vram_shadow::args::split::SPLIT_EXTRA_HOLD_CAP
    } else {
        EXTRA_HOLD_CAP
    };
    cap_until_hold_with(planned, cause_hold, extra)
}

/// Pure helper for [`cap_until_hold`] with an explicit extra-hold cap.
#[inline]
pub(crate) fn cap_until_hold_with(planned: u64, cause_hold: u64, extra_cap: u64) -> (u64, u64) {
    let cap = cause_hold
        .saturating_add(extra_cap)
        .checked_next_multiple_of(FINE_GRID)
        .unwrap_or(u64::MAX);
    let capped = planned.min(cap).max(cause_hold);
    (capped, planned.saturating_sub(capped))
}

#[derive(Default)]
struct ReaskBook {
    pages: FxHashMap<u64, (u32, Instant)>,
}

impl ReaskBook {
    fn allow(&mut self, page: u64, now: Instant) -> bool {
        if self.pages.len() >= REASK_BOOK_MAX && !self.pages.contains_key(&page) {
            self.pages.retain(|_, (_, t)| now.saturating_duration_since(*t) < Duration::from_secs(30));
            if self.pages.len() >= REASK_BOOK_MAX {
                self.pages.clear();
            }
        }
        match self.pages.get_mut(&page) {
            Some((n, last)) => {
                if *n >= REASK_CAP || now.saturating_duration_since(*last) < REASK_GAP {
                    return false;
                }
                *n += 1;
                *last = now;
                true
            }
            None => {
                self.pages.insert(page, (1, now));
                true
            }
        }
    }
}

static REASKS: Mutex<Option<ReaskBook>> = Mutex::new(None);

static C_POOL_REORDERED: AtomicU64 = AtomicU64::new(0);
static C_QUIET_LIFTED: AtomicU64 = AtomicU64::new(0);
static C_QUIET_EXPIRED_NOW: AtomicU64 = AtomicU64::new(0);
static C_COOL_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_COOL_FRAMES_SAVED: AtomicU64 = AtomicU64::new(0);
static C_COOL_COLLATERAL_VIEWS: AtomicU64 = AtomicU64::new(0);
static C_COOL_COLLATERAL_FRAMES: AtomicU64 = AtomicU64::new(0);
static C_NP_COHERENT_V: AtomicU64 = AtomicU64::new(0);
static C_NP_COHERENT_B: AtomicU64 = AtomicU64::new(0);
static C_NP_NO_VIEWS_V: AtomicU64 = AtomicU64::new(0);
static C_NP_NO_VIEWS_B: AtomicU64 = AtomicU64::new(0);
static C_NP_READY_V: AtomicU64 = AtomicU64::new(0);
static C_NP_READY_B: AtomicU64 = AtomicU64::new(0);
static C_NP_REASKED_V: AtomicU64 = AtomicU64::new(0);
static C_NP_REASKED_B: AtomicU64 = AtomicU64::new(0);
static C_NP_CAPPED_V: AtomicU64 = AtomicU64::new(0);
static C_NP_CAPPED_B: AtomicU64 = AtomicU64::new(0);
static C_ARGS_EDGE_V: AtomicU64 = AtomicU64::new(0);
static C_ARGS_EDGE_B: AtomicU64 = AtomicU64::new(0);
static C_ARGS_OVERLAP_V: AtomicU64 = AtomicU64::new(0);
static C_ARGS_OVERLAP_B: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_pool_batch_reordered(n: u64) {
    if n != 0 {
        C_POOL_REORDERED.fetch_add(n, Relaxed);
    }
}

pub(crate) fn note_quiet_lifted(lifted: u64) {
    if lifted != 0 {
        C_QUIET_LIFTED.fetch_add(lifted, Relaxed);
        C_QUIET_EXPIRED_NOW.fetch_add(lifted, Relaxed);
    }
}

pub(crate) fn note_cool_capped(saved_frames: u64) {
    if saved_frames != 0 {
        C_COOL_CAPPED.fetch_add(1, Relaxed);
        C_COOL_FRAMES_SAVED.fetch_add(saved_frames, Relaxed);
    }
}

pub(crate) fn note_cool_collateral(hold_frames: u64) {
    C_COOL_COLLATERAL_VIEWS.fetch_add(1, Relaxed);
    C_COOL_COLLATERAL_FRAMES.fetch_add(hold_frames, Relaxed);
}

/// Classifies a `not_promoted` + `AskState::Quiet` view (deferred `placement-census` thread only)
/// and performs a bounded re-ask when the blocking page is actually ready to promote.
pub(crate) fn diagnose_quiet(page: u64, len: u64) {
    if !enabled() || len == 0 {
        return;
    }
    if super::vram_tiles::coherent::would_defer_new(page) {
        C_NP_COHERENT_V.fetch_add(1, Relaxed);
        C_NP_COHERENT_B.fetch_add(len, Relaxed);
        return;
    }
    let has_views = super::run_at(page)
        .filter(|r| r.fd >= 0 && r.va <= page && r.va.saturating_add(r.len) >= page.saturating_add(GRANULE))
        .and_then(|r| {
            let off = r.offset + (page - r.va);
            if off % GRANULE != 0 {
                return None;
            }
            let views_of = super::vram::BACKING_VIEWS.get().copied()?;
            Some(!views_of(r.backing, off, GRANULE).is_empty())
        })
        .unwrap_or(false);
    if !has_views {
        C_NP_NO_VIEWS_V.fetch_add(1, Relaxed);
        C_NP_NO_VIEWS_B.fetch_add(len, Relaxed);
        return;
    }
    C_NP_READY_V.fetch_add(1, Relaxed);
    C_NP_READY_B.fetch_add(len, Relaxed);
    let page_base = page & !(GRANULE - 1);
    let allowed = REASKS.lock().get_or_insert_with(ReaskBook::default).allow(page_base, Instant::now());
    if allowed {
        if super::vram_tiles::reask_quiet(page_base, len) {
            C_NP_REASKED_V.fetch_add(1, Relaxed);
            C_NP_REASKED_B.fetch_add(len, Relaxed);
        }
    } else {
        C_NP_CAPPED_V.fetch_add(1, Relaxed);
        C_NP_CAPPED_B.fetch_add(len, Relaxed);
    }
}

/// Counts whether a view classified `indirect_args` actually overlaps arg bytes or only shares a
/// 64 KiB page edge with a tiny indirect-args range.
pub(crate) fn note_args_view(address: u64, len: u64) {
    if !enabled() || len == 0 {
        return;
    }
    let overlaps = super::vram_tiles::written::args::overlaps_bytes(address, len);
    if super::vram_shadow::args::split::enabled() {
        super::vram_shadow::args::split::note_args_view_classification(overlaps);
    }
    if overlaps {
        C_ARGS_OVERLAP_V.fetch_add(1, Relaxed);
        C_ARGS_OVERLAP_B.fetch_add(len, Relaxed);
    } else {
        C_ARGS_EDGE_V.fetch_add(1, Relaxed);
        C_ARGS_EDGE_B.fetch_add(len, Relaxed);
    }
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("pool_batch_reordered", C_POOL_REORDERED.load(Relaxed)),
        ("quiet_backoff_lifted", C_QUIET_LIFTED.load(Relaxed)),
        ("quiet_expired_now", C_QUIET_EXPIRED_NOW.load(Relaxed)),
        ("cool_quarantine_capped", C_COOL_CAPPED.load(Relaxed)),
        ("cool_frames_saved", C_COOL_FRAMES_SAVED.load(Relaxed)),
        ("cool_collateral_views", C_COOL_COLLATERAL_VIEWS.load(Relaxed)),
        ("cool_collateral_frames", C_COOL_COLLATERAL_FRAMES.load(Relaxed)),
        ("np_quiet.coherent_defer_views", C_NP_COHERENT_V.load(Relaxed)),
        ("np_quiet.coherent_defer_bytes", C_NP_COHERENT_B.load(Relaxed)),
        ("np_quiet.no_views_views", C_NP_NO_VIEWS_V.load(Relaxed)),
        ("np_quiet.no_views_bytes", C_NP_NO_VIEWS_B.load(Relaxed)),
        ("np_quiet.other_ready_views", C_NP_READY_V.load(Relaxed)),
        ("np_quiet.other_ready_bytes", C_NP_READY_B.load(Relaxed)),
        ("np_quiet.reasked_views", C_NP_REASKED_V.load(Relaxed)),
        ("np_quiet.reasked_bytes", C_NP_REASKED_B.load(Relaxed)),
        ("np_quiet.reask_capped_views", C_NP_CAPPED_V.load(Relaxed)),
        ("np_quiet.reask_capped_bytes", C_NP_CAPPED_B.load(Relaxed)),
        ("args.edge_only_views", C_ARGS_EDGE_V.load(Relaxed)),
        ("args.edge_only_bytes", C_ARGS_EDGE_B.load(Relaxed)),
        ("args.overlap_views", C_ARGS_OVERLAP_V.load(Relaxed)),
        ("args.overlap_bytes", C_ARGS_OVERLAP_B.load(Relaxed)),
    ] {
        out.push((format!("pcie_slim_v3.{name}"), v));
    }
}

#[cfg(test)]
#[path = "pcie_slim_v3_tests.rs"]
mod tests;
