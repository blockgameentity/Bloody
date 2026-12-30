//! Indirect-argument pages stay host pages (`VICTORY_VRAM_TILES_ARGS_HOST`, default on; `=0` = old).
//!
//! **The defect (RW tiles, `VICTORY_VRAM_TILES_GPU_WRITTEN=1`).** A page of title memory has two copies once
//! it is a tile: the host import and the VRAM tile. A command names one of them when it is *recorded*, from
//! the tile map published at that moment (`stamp_device_address` for descriptors and root pointers,
//! `device_span_for` for indirect arguments), while the promoter and the demoters publish whenever they like
//! and the title records frame N+1 while frame N executes. The producer of a GPU-sized dispatch's arguments
//! (the screen-probe ray-binning chain, `151fe94a` and its scans, for `7de70a3e` TraceRays) and the
//! `DispatchIndirect` that reads them are recorded in the same list, some microseconds apart: when the page is
//! promoted between the two records the producer writes the host import and the dispatch reads the tile (a
//! snapshot from before the write): the grid is zero and the kernel's 3.5-13 ms vanish. w103 side 3 measured
//! it (`vram_tiles.split_brain_flip` 2,308 of 2,308, `split_brain_steady` 0: the map was published between the
//! two answers every time; `args_log`: `addr=0x73766bffb0 copy="host"`); the run that kept the page on the host
//! (`COHERENT=1`) kept the work, `7de70a3e` 13.1 ms/frame against 3.6-6.5 in the RW runs w138-w141 that lost
//! it in some sides.
//!
//! **The fix, narrow.** `COHERENT=1` holds back every GPU-written page that was recently answered from the host
//! (10.5M notes, 312 ms/frame of `table_stamp` in w103). Here only the pages a recorded `ExecuteIndirect` reads
//! its arguments or count from are kept host: they are tiny (12-20 bytes a command, one page of small counter
//! buffers: `0xf34646ff60`, 32 bytes, shares its 64 KiB page with 4-byte counter UAVs), so almost nothing is
//! lost to PCIe, and the page has one copy for the run: the promoter skips it (`keep_on_host`, `any_on_host`,
//! the re-check under `REG`), a tile that already exists is read back and demoted (`demote_written_range`, the
//! `GPU_WRITTEN=0` path) and the promoter's walk demotes one that slips in. Every later record of the producer's
//! views and of the dispatch resolves the host import. A writer's view that spans such a page and tiled
//! neighbours is a mixed view, which `keep_whole` already demotes whole, so the producer's output stays
//! coherent too.
//!
//! **Not covered.** The frame in which a page is first read as arguments: a producer recorded earlier against
//! the tile window, a demotion that reads the tile back before that producer ran. One frame per page (the
//! arguments of one kernel sit at one address every frame), counted by `vram_tiles.args_host.demoted`.
//! Under `GPU_WRITTEN=0` every written page is host already and this does nothing.
//!
//! Counters: `vram_tiles.args_host.{pages,notes,demoted,skips,overflow}`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::RwLock;
use rustc_hash::FxHashSet;
use victory_devmem::GRANULE;

#[path = "vram_tiles_args_split.rs"]
pub(crate) mod split_wire;

/// Most pages kept: arguments are small, a run has tens of them.
const PAGES_MOST: usize = 4096;
/// Most bytes one call keeps (`stride * max` of a long run is not a page count worth trusting).
pub(crate) const RANGE_MOST: u64 = 4 << 20;
const LOG_FIRST: u64 = 16;

static PAGES: RwLock<Option<FxHashSet<u64>>> = RwLock::new(None);
static PAGES_NONEMPTY: AtomicBool = AtomicBool::new(false);
/// Exact `[start, end, last_ms)` byte ranges recorded when `VICTORY_POOL_VRAM_PROMOTE=1` or
/// `VICTORY_ARGS_SHADOW_SPLIT=1` (coalesced and bounded; stale ranges pruned in split mode).
static BYTE_RANGES: RwLock<Vec<(u64, u64, u64)>> = RwLock::new(Vec::new());
static BYTE_RANGES_NONEMPTY: AtomicBool = AtomicBool::new(false);
static BYTE_RANGES_EXPIRED: AtomicU64 = AtomicU64::new(0);
static BYTE_RANGES_EVICTED: AtomicU64 = AtomicU64::new(0);
const BYTE_RANGES_MOST: usize = 4096;
/// Freshness window (ms) for local `BYTE_RANGES` fallback under `VICTORY_ARGS_SHADOW_SPLIT=1`,
/// aligned with `vram_shadow::args::split::KEEP_MS`.
pub(super) const BYTE_RANGES_KEEP_MS: u64 = 10_000;

fn local_now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}
static NOTES: AtomicU64 = AtomicU64::new(0);
static MARKED: AtomicU64 = AtomicU64::new(0);
static DEMOTED: AtomicU64 = AtomicU64::new(0);
static SKIPS: AtomicU64 = AtomicU64::new(0);
static OVERFLOW: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Ranges (or page pairs when `VICTORY_EI_NOTES_PAGE!=0`) this thread kept already.
    static SEEN: RefCell<FxHashSet<(u64, u64)>> = RefCell::new(FxHashSet::default());
}

fn switch_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// `VICTORY_VRAM_TILES_ARGS_HOST` (default on; `=0` = old).
#[inline]
fn switch() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_switch(&STATE),
    }
}

#[cold]
fn init_switch(state: &AtomicU8) -> bool {
    let on = switch_on(std::env::var_os("VICTORY_VRAM_TILES_ARGS_HOST").as_deref());
    state.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Test hook: 0 = env decides, 1 = on, 2 = off.
#[cfg(test)]
pub(crate) static PAGE_KEYED_FORCE: AtomicU8 = AtomicU8::new(0);

/// `VICTORY_EI_NOTES_PAGE` (default on; `=0` = byte-exact `(start, len)` keys in `SEEN` and `ei_notes`).
#[inline]
pub(crate) fn page_keyed() -> bool {
    #[cfg(test)]
    match PAGE_KEYED_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_page_keyed(&STATE),
    }
}

#[cold]
fn init_page_keyed(state: &AtomicU8) -> bool {
    let on = switch_on(std::env::var_os("VICTORY_EI_NOTES_PAGE").as_deref());
    state.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether arguments pages are kept host: tiles on, GPU-written pages allowed to be tiles (otherwise they all
/// stay host), switch on.
#[inline]
pub(crate) fn active() -> bool {
    #[cfg(test)]
    if super::TEST_TRACKING.load(Relaxed) {
        return true;
    }
    switch() && super::super::enabled() && super::allowed()
}

/// Inclusive page indices of a non-empty range.
#[inline]
pub(crate) fn pages_of(start: u64, len: u64) -> (u64, u64) {
    (start / GRANULE, start.saturating_add(len.max(1) - 1) / GRANULE)
}

#[cfg(test)]
pub(crate) fn clear_seen_here() {
    SEEN.with(|s| s.borrow_mut().clear());
}

/// `[start, start + len)` is read as indirect arguments or an indirect count by a recorded command.
pub(crate) fn note(start: u64, len: u64) {
    if len == 0 || start < 0x10000 || !active() {
        return;
    }
    let len = len.min(RANGE_MOST);
    let key = if page_keyed() {
        let (lo, hi) = pages_of(start, len);
        (lo | (1u64 << 63), hi)
    } else {
        (start, len)
    };
    let repeat = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() > 1 << 14 {
            s.clear();
        }
        !s.insert(key)
    });
    // A repeat is free unless a tile came back under it (it cannot while the page is kept; a promotion
    // that was in flight when the page was first noted is retired by the promoter's walk, this is the fast way).
    if repeat && !super::super::owns(start, len) {
        return;
    }
    NOTES.fetch_add(1, Relaxed);
    super::no_hitch::note_args_range(start, len);
    let fresh = mark(start, len);
    if fresh == 0 && !super::super::owns(start, len) {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    // The set is published before the demotion: `batch`'s `any_on_host` check under `REG` then refuses an
    // in-flight promotion, exactly as `written::note` orders it.
    let demoted = super::no_hitch::demote_args_range(start, len);
    let n = MARKED.fetch_add(fresh, Relaxed);
    DEMOTED.fetch_add(demoted, Relaxed);
    if n < LOG_FIRST && fresh != 0 {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            pages = fresh,
            demoted,
            "vram_tiles: indirect-argument pages kept on the host (one copy: the producer and the dispatch resolve the same address)"
        );
    }
}

/// Puts the pages of `[start, start + len)` in the set; how many were new.
fn mark(start: u64, len: u64) -> u64 {
    if crate::phys::pool_promote::enabled()
        || crate::phys::pcie_slim_v3::enabled()
        || split_wire::enabled()
    {
        record_byte_range(start, len);
    }
    let (lo, hi) = pages_of(start, len);
    if PAGES_NONEMPTY.load(Acquire)
        && hi.saturating_sub(lo) < 64
        && PAGES
            .read()
            .as_ref()
            .is_some_and(|set| (lo..=hi).all(|p| set.contains(&p)))
    {
        return 0;
    }
    let mut fresh = 0u64;
    let mut pages = PAGES.write();
    let set = pages.get_or_insert_with(FxHashSet::default);
    for p in lo..=hi {
        if set.contains(&p) {
            continue;
        }
        if set.len() >= PAGES_MOST {
            OVERFLOW.fetch_add(1, Relaxed);
            break;
        }
        set.insert(p);
        fresh += 1;
    }
    if fresh != 0 {
        PAGES_NONEMPTY.store(true, Release);
    }
    fresh
}

fn record_byte_range(start: u64, len: u64) {
    record_byte_range_at(start, len, local_now_ms());
}

fn record_byte_range_at(start: u64, len: u64, now_ms: u64) {
    let end = start.saturating_add(len.max(1));
    let mut ranges = BYTE_RANGES.write();
    if let Some(entry) = ranges.iter_mut().find(|(a, b, _)| *a <= start && end <= *b) {
        entry.2 = entry.2.max(now_ms);
        return;
    }
    if let Some(entry) = ranges.iter_mut().find(|(a, b, _)| *a < end && start < *b) {
        entry.0 = entry.0.min(start);
        entry.1 = entry.1.max(end);
        entry.2 = entry.2.max(now_ms);
        return;
    }
    if ranges.len() >= BYTE_RANGES_MOST {
        if split_wire::enabled() {
            let before = ranges.len();
            ranges.retain(|&(_, _, t)| now_ms.saturating_sub(t) <= BYTE_RANGES_KEEP_MS);
            let expired = (before - ranges.len()) as u64;
            if expired != 0 {
                BYTE_RANGES_EXPIRED.fetch_add(expired, Relaxed);
            }
        }
        if ranges.len() >= BYTE_RANGES_MOST {
            // Keep the newest half so active indirect-args ranges stay tracked instead of dropping new ones.
            let mut times: Vec<u64> = ranges.iter().map(|&(_, _, t)| t).collect();
            times.sort_unstable();
            let cutoff = times[times.len() / 2];
            let before = ranges.len();
            ranges.retain(|&(_, _, t)| t >= cutoff);
            if ranges.len() >= BYTE_RANGES_MOST {
                let half = ranges.len() / 2;
                ranges.drain(0..half);
            }
            let evicted = (before - ranges.len()) as u64;
            if evicted != 0 {
                BYTE_RANGES_EVICTED.fetch_add(evicted, Relaxed);
            }
        }
    }
    ranges.push((start, end, now_ms));
    BYTE_RANGES_NONEMPTY.store(true, Release);
}

/// Whether `[start, start + len)` overlaps an exact recorded indirect-argument byte range.
/// Sparse tiles still use page-wide [`contains`] / [`any`] so split-brain cannot return.
#[inline]
pub(crate) fn overlaps_bytes(start: u64, len: u64) -> bool {
    if !BYTE_RANGES_NONEMPTY.load(Acquire) {
        return false;
    }
    let end = start.saturating_add(len.max(1));
    BYTE_RANGES.read().iter().any(|&(a, b, _)| a < end && start < b)
}

#[inline]
pub(super) fn with_timed_byte_ranges<R>(f: impl FnOnce(&[(u64, u64, u64)]) -> R) -> R {
    if !BYTE_RANGES_NONEMPTY.load(Acquire) {
        return f(&[]);
    }
    let ranges = BYTE_RANGES.read();
    f(&ranges)
}

/// Admission decision for `[start, start + len)` against live exact `indirect_args` spans.
#[inline]
pub(crate) fn admit_range(
    start: u64,
    len: u64,
) -> (
    crate::phys::vram_shadow::args::split::GranuleSplit,
    crate::phys::vram_shadow::args::split::AdmitDecision,
) {
    split_wire::admit_range(start, len)
}

/// Whether `[start, start + len)` is a large buffer exempt from speculative `args_arena` blocks.
#[inline]
pub(crate) fn is_args_arena_exempt(start: u64, len: u64) -> bool {
    split_wire::is_args_arena_exempt(start, len)
}

/// Whether `[start, start + len)` shares a 64 KiB page with an `indirect_args` range while its
/// exact bytes remain disjoint from every recorded `indirect_args` range.
#[inline]
pub(crate) fn edge_only_disjoint(start: u64, len: u64) -> bool {
    if !PAGES_NONEMPTY.load(Acquire) || overlaps_bytes(start, len) {
        return false;
    }
    let (lo, hi) = pages_of(start, len);
    PAGES.read().as_ref().is_some_and(|s| (lo..=hi).any(|p| s.contains(&p)))
}

#[cfg(test)]
pub(crate) fn test_mark_range(start: u64, len: u64) {
    mark(start, len);
}

#[cfg(test)]
pub(crate) fn test_mark_range_at(start: u64, len: u64, at_ms: u64) {
    record_byte_range_at(start, len, at_ms);
    let (lo, hi) = pages_of(start, len);
    let mut pages = PAGES.write();
    let set = pages.get_or_insert_with(FxHashSet::default);
    for p in lo..=hi {
        set.insert(p);
    }
    PAGES_NONEMPTY.store(true, Release);
}

#[cfg(test)]
pub(crate) fn test_byte_ranges_len() -> usize {
    BYTE_RANGES.read().len()
}

#[cfg(test)]
pub(crate) fn test_forget_page(start: u64, pages: u64) {
    forget(start, pages);
    let lo = start & !(GRANULE - 1);
    let hi = lo.saturating_add(pages.saturating_mul(GRANULE));
    let mut ranges = BYTE_RANGES.write();
    ranges.retain(|&(a, b, _)| !(a < hi && lo < b));
    if ranges.is_empty() {
        BYTE_RANGES_NONEMPTY.store(false, Release);
    }
}

#[cfg(test)]
fn forget(start: u64, pages: u64) {
    if let Some(set) = PAGES.write().as_mut() {
        for p in 0..pages {
            set.remove(&(start / GRANULE + p));
        }
        if set.is_empty() {
            PAGES_NONEMPTY.store(false, Release);
        }
    }
}

/// Whether the page at `va` holds indirect arguments (the promoter leaves it on the host).
#[inline]
pub(crate) fn contains(va: u64) -> bool {
    PAGES_NONEMPTY.load(Acquire) && PAGES.read().as_ref().is_some_and(|s| s.contains(&(va / GRANULE)))
}

/// [`contains`] for any alias of a page (one lock).
#[inline]
pub(super) fn any(vas: &[u64]) -> bool {
    !vas.is_empty()
        && PAGES_NONEMPTY.load(Acquire)
        && PAGES.read().as_ref().is_some_and(|s| vas.iter().any(|&va| s.contains(&(va / GRANULE))))
}

/// A skip the promoter counted.
pub(super) fn skipped() {
    SKIPS.fetch_add(1, Relaxed);
}

fn fields(out: &mut Vec<(String, u64)>) {
    let pages = if PAGES_NONEMPTY.load(Acquire) {
        PAGES.read().as_ref().map_or(0, |s| s.len() as u64)
    } else {
        0
    };
    let byte_ranges = if BYTE_RANGES_NONEMPTY.load(Acquire) {
        BYTE_RANGES.read().len() as u64
    } else {
        0
    };
    out.push(("vram_tiles.args_host.byte_ranges".into(), byte_ranges));
    out.push((
        "vram_tiles.args_host.byte_ranges_expired".into(),
        BYTE_RANGES_EXPIRED.load(Relaxed),
    ));
    out.push((
        "vram_tiles.args_host.byte_ranges_evicted".into(),
        BYTE_RANGES_EVICTED.load(Relaxed),
    ));
    split_wire::counts(out);
    for (n, v) in [
        ("pages", pages),
        ("notes", NOTES.load(Relaxed)),
        ("demoted", DEMOTED.load(Relaxed)),
        ("skips", SKIPS.load(Relaxed)),
        ("overflow", OVERFLOW.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.args_host.{n}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_args_tests.rs"]
mod tests;
