//! Lock-free fast-skip index for `vram_tiles::sync::on_remapped`.
//!
//! Live GTA6 (`w233-blood-simd`): `lock.reg.remap` was the #1 lock stall on the entire CPU
//! critical path (`1.34 ms/frame`, `1.30 ms` blocked, `0.04 ms` run). Nearly every title
//! `XMemMapPhysicalPages` remap does not overlap any live tile, excluded VA, or tile backing,
//! yet `on_remapped` unconditionally took the global `REG` mutex — even when `LIVE == 0`
//! (checking `has_rejected_views()`).
//!
//! This module keeps:
//! - `HAS_REJECTED` / `PENDING_CLEAR_REJECTED`: lock-free rejection-set tracking so `LIVE == 0`
//!   remaps never lock `REG`, and deferred clears are drained before any `promote_batch` check.
//! - `REMAP_INDEX`: an `ArcSwap` snapshot of sorted `excluded_spans` and merged `backing_ranges`,
//!   rebuilt incrementally on `RegGuard::drop` only when tiles or excluded VAs actually changed
//!   (never on `PROT_NONE` <-> `PROT_READ` flips).
//! - `REG_SEQ` + `INFLIGHT`: a seqlock and the current `REG` holder's mutation scope (`All`,
//!   `None` for read-only/flag-flip/remove-only holders, or `Range { va_lo, va_hi, backing }`).
//!
//! `VICTORY_VRAM_REMAP_FAST=0` disables the lock-free skip and restores unconditional `REG.lock()`.

use std::sync::{Arc, LazyLock, OnceLock};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicU8,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use arc_swap::ArcSwap;
use victory_devmem::GRANULE;

use super::reglock::Registry;

const MODE_ALL: u8 = 0;
const MODE_NONE: u8 = 1;
const MODE_RANGE: u8 = 2;

/// Backing sentinel meaning "this range scope inserts no backing tiles" (e.g. `exclude_host_range`).
pub(super) const NO_BACKING: u64 = u64::MAX;

/// What a `REG` lock scope may insert into `tiles`, `va_to_page`, or `excluded_vas`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Inflight {
    /// Conservative default: may insert anywhere (blocks lock-free remap skip).
    All,
    /// Read-only, flag-flip, or remove-only: never inserts a new tile, alias, or excluded VA.
    None,
    /// May only insert aliases/excluded VAs in `[va_lo, va_hi)` and/or tiles for `backing`
    /// (`NO_BACKING` when no tiles are inserted).
    Range { va_lo: u64, va_hi: u64, backing: u64 },
}

/// Snapshot of non-VA-map state needed to prove `on_remapped` is a no-op without locking `REG`.
#[derive(Default)]
struct RemapIndex {
    excluded_spans: Arc<[(u64, u64)]>,
    backing_ranges: Arc<[(u64, u64, u64)]>,
}

impl RemapIndex {
    #[inline]
    fn overlaps_excluded(&self, lo: u64, hi: u64) -> bool {
        if lo >= hi || self.excluded_spans.is_empty() {
            return false;
        }
        let idx = self.excluded_spans.partition_point(|&(_, s_hi)| s_hi <= lo);
        self.excluded_spans.get(idx).is_some_and(|&(s_lo, _)| s_lo < hi)
    }

    #[inline]
    fn has_backing_pages(&self, backing: u64, start_page: u64, end_page: u64) -> bool {
        if start_page >= end_page || self.backing_ranges.is_empty() {
            return false;
        }
        let idx = self
            .backing_ranges
            .partition_point(|&(b, _, hi)| b < backing || (b == backing && hi <= start_page));
        self.backing_ranges
            .get(idx)
            .is_some_and(|&(b, lo, _)| b == backing && lo < end_page)
    }
}

#[path = "vram_tiles_filter.rs"]
pub(super) mod filter;

/// Where the proof of [`try_skip_remap`] reads the tile keys and exclusions.
enum Books<'a> {
    /// Kept in step with every change (`vram_tiles_filter.rs`).
    Filter(&'a victory_devmem::vram_tiles::LiveFilters),
    /// Rebuilt at each release of `REG` after a change (`VICTORY_VRAM_PAGE_FILTER=0`).
    Index(arc_swap::Guard<Arc<RemapIndex>>),
}

impl Books<'_> {
    fn excluded(&self, lo: u64, hi: u64) -> bool {
        match self {
            Books::Filter(f) => f.may_exclude(lo, hi),
            Books::Index(i) => i.overlaps_excluded(lo, hi),
        }
    }

    fn tiles(&self, backing: u64, first: u64, end: u64) -> bool {
        match self {
            Books::Filter(f) => f.may_hold_tiles(backing, first, end),
            Books::Index(i) => i.has_backing_pages(backing, first, end),
        }
    }

    fn no_tiles(&self) -> bool {
        matches!(self, Books::Index(i) if i.backing_ranges.is_empty())
    }
}

fn books() -> Books<'static> {
    filter::filters().map_or_else(|| Books::Index(REMAP_INDEX.load()), Books::Filter)
}

static REMAP_INDEX: LazyLock<ArcSwap<RemapIndex>> =
    LazyLock::new(|| ArcSwap::from_pointee(RemapIndex::default()));

/// Even when `REG` is unlocked, odd while a holder is inside `REG`.
static REG_SEQ: AtomicU64 = AtomicU64::new(0);
static INFLIGHT_MODE: AtomicU8 = AtomicU8::new(MODE_ALL);
static INFLIGHT_LO: AtomicU64 = AtomicU64::new(0);
static INFLIGHT_HI: AtomicU64 = AtomicU64::new(u64::MAX);
static INFLIGHT_BACKING: AtomicU64 = AtomicU64::new(NO_BACKING);

/// Mirrors `reg.has_rejected_views()` for lock-free `LIVE == 0` remap checks.
static HAS_REJECTED: AtomicBool = AtomicBool::new(false);
/// Set by lock-free `on_remapped` skips; drained before reading `is_view_rejected` under `REG`.
static PENDING_CLEAR_REJECTED: AtomicBool = AtomicBool::new(false);

pub(super) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static FALLBACKS: AtomicU64 = AtomicU64::new(0);
pub(super) static ZERO_LIVE_SKIPS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_REMAP_FAST").map_or(true, |v| v.trim() != "0"))
}

#[inline]
pub(super) fn has_rejected() -> bool {
    HAS_REJECTED.load(Acquire)
}

#[inline]
pub(super) fn defer_clear_rejected() {
    if HAS_REJECTED.load(Acquire) {
        PENDING_CLEAR_REJECTED.store(true, Release);
    }
}

/// Clears `reg.view_rejected` if any lock-free remap deferred a clear.
#[inline]
pub(super) fn drain_pending_clear_rejected(reg: &mut Registry) {
    if PENDING_CLEAR_REJECTED.load(Acquire) && PENDING_CLEAR_REJECTED.swap(false, AcqRel) {
        reg.clear_rejected_views();
        sync_has_rejected(false);
    }
}

#[inline]
pub(super) fn sync_has_rejected(v: bool) {
    if HAS_REJECTED.load(Relaxed) != v {
        HAS_REJECTED.store(v, Release);
    }
}

/// Called inside `RegLock` immediately after acquiring the underlying mutex and before returning
/// the guard, publishing the holder's scope before incrementing `REG_SEQ` to odd.
#[inline]
pub(super) fn begin_lock(inflight: Inflight) {
    match inflight {
        Inflight::All => {
            INFLIGHT_MODE.store(MODE_ALL, Relaxed);
        }
        Inflight::None => {
            INFLIGHT_MODE.store(MODE_NONE, Relaxed);
        }
        Inflight::Range { va_lo, va_hi, backing } => {
            INFLIGHT_LO.store(va_lo, Relaxed);
            INFLIGHT_HI.store(va_hi, Relaxed);
            INFLIGHT_BACKING.store(backing, Relaxed);
            INFLIGHT_MODE.store(MODE_RANGE, Relaxed);
        }
    }
    REG_SEQ.fetch_add(1, Release);
}

/// Called inside `RegGuard::drop` before releasing the underlying mutex: publishes any dirty
/// `RemapIndex` slices and advances `REG_SEQ` back to even.
#[inline]
pub(super) fn end_lock(reg: &mut Registry) {
    sync_has_rejected(reg.has_rejected_views());
    let (tiles_dirty, excluded_dirty) = reg.take_remap_dirty();
    if (tiles_dirty || excluded_dirty) && filter::filters().is_none() {
        let prev = REMAP_INDEX.load();
        let excluded_spans = if excluded_dirty {
            Arc::from(reg.excluded_spans())
        } else {
            Arc::clone(&prev.excluded_spans)
        };
        let backing_ranges = if tiles_dirty {
            Arc::from(reg.backing_ranges())
        } else {
            Arc::clone(&prev.backing_ranges)
        };
        drop(prev);
        REMAP_INDEX.store(Arc::new(RemapIndex { excluded_spans, backing_ranges }));
    }
    REG_SEQ.fetch_add(1, Release);
}

#[inline]
fn inflight_overlaps_va(lo: u64, hi: u64) -> (bool, u64) {
    match INFLIGHT_MODE.load(Acquire) {
        MODE_NONE => (false, NO_BACKING),
        MODE_RANGE => {
            let v_lo = INFLIGHT_LO.load(Relaxed);
            let v_hi = INFLIGHT_HI.load(Relaxed);
            let backing = INFLIGHT_BACKING.load(Relaxed);
            (v_lo < hi && v_hi > lo, backing)
        }
        _ => (true, NO_BACKING),
    }
}

/// Attempts to prove that a remap of aligned `[lo, hi)` cannot affect any live tile, alias,
/// excluded VA, or overlapping in-flight `REG` mutation.
///
/// The caller must already have called `fast::bump_skip_epoch()` before calling this function so
/// any `promote_batch` that read books before this remap sees the bumped epoch when it locks `REG`.
///
/// Returns `true` if the remap is proven to be a no-op (any `view_rejected` clear is deferred via
/// `PENDING_CLEAR_REJECTED`), or `false` if the caller must acquire `REG.lock()`.
pub(super) fn try_skip_remap(
    lo: u64,
    hi: u64,
    run_at: impl Fn(u64) -> Option<super::super::PhysRun>,
) -> bool {
    try_skip_with(lo, hi, run_at, books)
}

fn try_skip_with<'a>(
    lo: u64,
    hi: u64,
    run_at: impl Fn(u64) -> Option<super::super::PhysRun>,
    books: impl Fn() -> Books<'a>,
) -> bool {
    if lo >= hi || !enabled() {
        return false;
    }
    for _ in 0..2 {
        let seq0 = REG_SEQ.load(Acquire);
        let locked = (seq0 & 1) == 1;
        let inflight_backing = if locked {
            let (va_hit, b) = inflight_overlaps_va(lo, hi);
            if va_hit {
                FALLBACKS.fetch_add(1, Relaxed);
                return false;
            }
            b
        } else {
            NO_BACKING
        };
        if super::PUBLISHED.load().owns_any(lo, hi - lo) {
            FALLBACKS.fetch_add(1, Relaxed);
            return false;
        }
        let books = books();
        if books.excluded(lo, hi) {
            FALLBACKS.fetch_add(1, Relaxed);
            return false;
        }
        if !books.no_tiles() || (locked && inflight_backing != NO_BACKING) {
            let mut at = lo;
            while at < hi {
                let Some(run) = run_at(at) else {
                    at = at.saturating_add(GRANULE);
                    continue;
                };
                let run_end = run.va.saturating_add(run.len).min(hi);
                let next = (run_end.saturating_add(GRANULE - 1) & !(GRANULE - 1))
                    .max(at.saturating_add(GRANULE));
                let first_page = (run.offset + (at - run.va)) / GRANULE;
                let last_page = (run.offset + (run_end.max(at + 1) - 1 - run.va)) / GRANULE;
                if (locked && inflight_backing != NO_BACKING && run.backing == inflight_backing)
                    || books.tiles(run.backing, first_page, last_page.saturating_add(1))
                {
                    FALLBACKS.fetch_add(1, Relaxed);
                    return false;
                }
                at = next.max(at.saturating_add(GRANULE));
            }
        }
        drop(books);
        defer_clear_rejected();
        if REG_SEQ.load(Acquire) == seq0 {
            SKIPPED.fetch_add(1, Relaxed);
            return true;
        }
    }
    FALLBACKS.fetch_add(1, Relaxed);
    false
}

pub(super) fn push_stats(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.remap.fast_skipped".into(), SKIPPED.load(Relaxed)));
    out.push(("vram_tiles.remap.fast_fallbacks".into(), FALLBACKS.load(Relaxed)));
    out.push(("vram_tiles.remap.zero_live_skips".into(), ZERO_LIVE_SKIPS.load(Relaxed)));
    filter::push_stats(out);
}

#[cfg(test)]
pub(super) fn reset_for_tests() {
    REMAP_INDEX.store(Arc::new(RemapIndex::default()));
    HAS_REJECTED.store(false, Release);
    PENDING_CLEAR_REJECTED.store(false, Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys::PhysRun;

    fn run(va: u64, backing: u64, offset: u64, len: u64) -> PhysRun {
        PhysRun { va, offset, len, backing, fd: -1, size: len + offset, keep: Arc::new(()) }
    }

    fn via_index(lo: u64, hi: u64, run_at: impl Fn(u64) -> Option<PhysRun>) -> bool {
        try_skip_with(lo, hi, run_at, || Books::Index(REMAP_INDEX.load()))
    }

    #[test]
    fn try_skip_respects_inflight_scopes_and_remap_index() {
        let _serial = crate::test_serial::lock();
        reset_for_tests();
        let saved_pub = super::super::PUBLISHED.load_full();
        super::super::PUBLISHED.store(Arc::default());

        let base = 0x10_0000_0000u64;
        // Excluded span blocks overlapping remap, allows disjoint remap.
        REMAP_INDEX.store(Arc::new(RemapIndex {
            excluded_spans: Arc::from([(base + 2 * GRANULE, base + 4 * GRANULE)]),
            backing_ranges: Arc::from([(7u64, 10u64, 14u64)]),
        }));
        let no_run = |_| None;
        assert!(!via_index(base + 2 * GRANULE, base + 3 * GRANULE, no_run));
        assert!(via_index(base + 4 * GRANULE, base + 6 * GRANULE, no_run));

        // Backing range hit blocks remap even without VA overlap.
        assert!(!via_index(base, base + GRANULE, |at| {
            Some(run(at, 7, 11 * GRANULE, GRANULE))
        }));
        assert!(via_index(base, base + GRANULE, |at| {
            Some(run(at, 7, 14 * GRANULE, GRANULE))
        }));
        assert!(via_index(base, base + GRANULE, |at| {
            Some(run(at, 8, 11 * GRANULE, GRANULE))
        }));

        // Simulate held REG lock across All, None, and Range scopes.
        begin_lock(Inflight::All);
        assert!(!via_index(base + 8 * GRANULE, base + 9 * GRANULE, no_run));
        REG_SEQ.fetch_add(1, Release);

        begin_lock(Inflight::None);
        assert!(via_index(base + 8 * GRANULE, base + 9 * GRANULE, no_run));
        REG_SEQ.fetch_add(1, Release);

        begin_lock(Inflight::Range {
            va_lo: base + 10 * GRANULE,
            va_hi: base + 12 * GRANULE,
            backing: 99,
        });
        assert!(!via_index(base + 11 * GRANULE, base + 13 * GRANULE, no_run));
        assert!(!via_index(base + 20 * GRANULE, base + 21 * GRANULE, |at| {
            Some(run(at, 99, 0, GRANULE))
        }));
        assert!(via_index(base + 20 * GRANULE, base + 21 * GRANULE, |at| {
            Some(run(at, 100, 0, GRANULE))
        }));
        REG_SEQ.fetch_add(1, Release);

        super::super::PUBLISHED.store(saved_pub);
        reset_for_tests();
    }

    #[test]
    fn deferred_clear_rejected_drains_under_reg_lock() {
        let _serial = crate::test_serial::lock();
        reset_for_tests();
        {
            let mut reg = super::super::REG.lock_for(Inflight::None);
            reg.mark_view_rejected((42, 7));
        }
        assert!(has_rejected());
        defer_clear_rejected();
        assert!(PENDING_CLEAR_REJECTED.load(Acquire));
        {
            let mut reg = super::super::REG.lock_for(Inflight::None);
            drain_pending_clear_rejected(&mut reg);
            assert!(!reg.has_rejected_views());
        }
        assert!(!has_rejected());
        assert!(!PENDING_CLEAR_REJECTED.load(Acquire));
        reset_for_tests();
    }

    #[test]
    #[ignore]
    fn bench_remap_lock_contention() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let _serial = crate::test_serial::lock();
        reset_for_tests();
        let saved_pub = super::super::PUBLISHED.load_full();
        super::super::PUBLISHED.store(Arc::default());
        let base = 0x20_0000_0000u64;
        REMAP_INDEX.store(Arc::new(RemapIndex {
            excluded_spans: Arc::from([(base, base + 4 * GRANULE)]),
            backing_ranges: Arc::from([(7u64, 10u64, 14u64)]),
        }));

        let run_case = |label: &str, scope: Inflight, fast_path: bool, hold_us: u64| -> (f64, f64) {
            let stop = AtomicBool::new(false);
            let readers = 4usize;
            let total_ops = AtomicU64::new(0);
            let total_ns = AtomicU64::new(0);
            let t0 = Instant::now();
            std::thread::scope(|s| {
                let stop_ref = &stop;
                let writer = s.spawn(move || {
                    while !stop_ref.load(Relaxed) {
                        let _g = super::super::REG.lock_for(scope);
                        if hold_us > 0 {
                            std::thread::sleep(Duration::from_micros(hold_us));
                        }
                        drop(_g);
                        std::thread::yield_now();
                    }
                });
                let mut hs = Vec::new();
                for r in 0..readers {
                    let ops_ref = &total_ops;
                    let ns_ref = &total_ns;
                    hs.push(s.spawn(move || {
                        let va = base + ((r as u64 + 16) * 16) * GRANULE;
                        let mut local = 0u64;
                        let rt0 = Instant::now();
                        while rt0.elapsed() < Duration::from_millis(200) {
                            if fast_path {
                                let skipped = try_skip_remap(va, va + GRANULE, |at| {
                                    Some(run(at, 123, 0, GRANULE))
                                });
                                std::hint::black_box(skipped);
                                if !skipped {
                                    let _g = super::super::REG.lock_for(Inflight::None);
                                    std::hint::black_box(&*_g);
                                }
                            } else {
                                let _g = super::super::REG.lock_for(Inflight::None);
                                std::hint::black_box(&*_g);
                            }
                            local += 1;
                        }
                        ops_ref.fetch_add(local, Relaxed);
                        ns_ref.fetch_add(rt0.elapsed().as_nanos() as u64, Relaxed);
                    }));
                }
                for h in hs {
                    h.join().unwrap();
                }
                stop.store(true, Relaxed);
                writer.join().unwrap();
            });
            let ops = total_ops.load(Relaxed) as f64;
            let wall_s = t0.elapsed().as_secs_f64();
            let ns_per_call = total_ns.load(Relaxed) as f64 / ops.max(1.0);
            let mops_s = ops / wall_s / 1e6;
            println!("{label}: {ns_per_call:.1} ns/call, {mops_s:.3} Mops/s ({ops:.0} ops)");
            (ns_per_call, mops_s)
        };

        for hold_us in [0u64, 50u64] {
            let (old_ns, old_m) = run_case(&format!("old REG.lock (hold={hold_us}us)"), Inflight::None, false, hold_us);
            let (new_none_ns, new_none_m) = run_case(&format!("fast try_skip Inflight::None (hold={hold_us}us)"), Inflight::None, true, hold_us);
            let (new_rng_ns, new_rng_m) = run_case(
                &format!("fast try_skip Inflight::Range (hold={hold_us}us)"),
                Inflight::Range { va_lo: base + 1024 * GRANULE, va_hi: base + 1028 * GRANULE, backing: 999 },
                true,
                hold_us,
            );
            println!(
                "  speedup hold={hold_us}us: None={:.1}x ({:.1}x thr), Range={:.1}x ({:.1}x thr)",
                old_ns / new_none_ns, new_none_m / old_m, old_ns / new_rng_ns, new_rng_m / old_m,
            );
        }

        super::super::PUBLISHED.store(saved_pub);
        reset_for_tests();
    }
}
