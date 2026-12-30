//! Pages a GPU dispatch writes stay host pages (`VICTORY_VRAM_TILES_GPU_WRITTEN=0`).
//!
//! A command's buffer address is chosen when it is recorded: the sparse-window address while its
//! page is a live tile, the host import otherwise. The promoter runs on its own thread and the title
//! records frame N+1 while frame N runs, so a consumer recorded before a page was promoted reads the
//! host copy while a producer recorded after it writes the tile (ceiling doc section 6: TraceRays
//! sized by zero counts, the G-buffer coming and going). A page only read by the GPU has the same
//! bytes behind both addresses, so promoting it cannot lose work. Every compute dispatch's UAV
//! ranges (`taint::on_dispatch`) mark their 64 KiB pages here, and the promoter skips marked pages.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::RwLock;
use rustc_hash::FxHashSet;
use victory_devmem::GRANULE;

#[path = "vram_tiles_args.rs"]
pub(crate) mod args;

#[path = "vram_tiles_no_hitch.rs"]
pub(crate) mod no_hitch;

#[path = "vram_tiles_ring.rs"]
pub(crate) mod ring;

/// Whether GPU-written pages may become tiles (default off: safe; `=1` opts into the old behaviour).
#[inline]
pub(crate) fn allowed() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_allowed(&ON),
    }
}

#[cold]
fn init_allowed(on_cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = allowed_for(std::env::var_os("VICTORY_VRAM_TILES_GPU_WRITTEN").as_deref());
    on_cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

fn allowed_for(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Whether dispatches must report their writes.
#[inline]
pub(crate) fn tracking() -> bool {
    #[cfg(test)] if TEST_TRACKING.load(Relaxed) { return true; }
    super::enabled() && (!allowed() || super::coherent::wants_marks() || super::hostview::wants_marks())
}

/// Tests and benches: report tracking on without a device.
#[cfg(test)]
pub(crate) static TEST_TRACKING: AtomicBool = AtomicBool::new(false);

static PAGES: RwLock<Option<FxHashSet<u64>>> = RwLock::new(None);
static PAGES_NONEMPTY: AtomicBool = AtomicBool::new(false);
pub(super) static MARKED: AtomicU64 = AtomicU64::new(0);
pub(super) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static DEMOTED: AtomicU64 = AtomicU64::new(0);

/// The most bytes one UAV range marks: a view of a whole heap is not a write of all of it.
const RANGE_MOST: u64 = 256 << 20;

/// The ranges longer than [`RANGE_MOST`], whole. Their pages past it are not marked one by one, but a host view over a tile must not
/// trust one of them ([`recorded`]).
static BIG: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());
static BIG_ANY: AtomicBool = AtomicBool::new(false);

fn note_big(start: u64, len: u64) {
    let end = start.saturating_add(len);
    let mut big = BIG.write();
    if !big.iter().any(|&(lo, hi)| lo <= start && end <= hi) {
        big.retain(|&(lo, hi)| !(start <= lo && hi <= end));
        big.push((start, end));
        BIG_ANY.store(true, Release);
    }
}

struct ThreadWritten {
    /// Ranges this thread already marked (a dispatch repeats its views every frame).
    seen: FxHashSet<(u64, u64)>,
    /// Generation corresponding to `clean` (invariant: `clean` is a subset of `seen`).
    clean_gen: u64,
    /// Ranges confirmed not tile-owned at `clean_gen`.
    clean: FxHashSet<(u64, u64)>,
}

impl Default for ThreadWritten {
    fn default() -> Self {
        Self { seen: FxHashSet::default(), clean_gen: u64::MAX, clean: FxHashSet::default() }
    }
}

thread_local! {
    /// Lists of ranges whose last call here changed nothing (`note_repeat`).
    static REPEAT: super::super::note_repeat::Repeat = const { super::super::note_repeat::Repeat::new() };
    /// Combined per-thread seen/clean cache (single TLS lookup and single `RefCell` borrow).
    static THREAD_STATE: RefCell<ThreadWritten> = RefCell::new(ThreadWritten::default());
}

/// Pages `[start, start + len)` of each range are written by the GPU.
/// Returns the number of live tiles demoted by this call.
pub(crate) fn note(ranges: &[(u64, u64)]) -> u64 {
    note_told(ranges).0
}

/// Like [`note_told`] over multiple range slices in one call: checks one combined `note_repeat`
/// key, reads `generation()` once, and borrows `THREAD_STATE` once instead of once per slice
/// (`VICTORY_ROOT_DISPATCH_FAST=1`).
pub(crate) fn note_told_batch(batches: &[&[(u64, u64)]]) -> (u64, bool) {
    if batches.iter().all(|b| b.is_empty()) {
        return (0, true);
    }
    let tiles_gen = super::generation();
    let gen_even = tiles_gen & 1 == 0;
    let repeat = (gen_even && super::super::note_repeat::enabled()).then(|| {
        let mut h = batches.len() as u64;
        for &ranges in batches {
            h = (h.rotate_left(17) ^ (ranges.len() as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for &(a, l) in ranges {
                h = (h.rotate_left(29) ^ a).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                h = (h.rotate_left(31) ^ l).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            }
        }
        h | 1
    });
    if let Some(key) = repeat
        && REPEAT.with(|r| r.seen(key, tiles_gen))
    {
        return (0, true);
    }
    let mut fresh: smallvec::SmallVec<[(u64, u64); 8]> = smallvec::SmallVec::new();
    let mut still_live: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
    let mut settled = true;
    THREAD_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.seen.len() > 1 << 16 {
            st.seen.clear();
            st.clean.clear();
            st.clean_gen = tiles_gen;
        } else if st.clean_gen != tiles_gen || st.clean.len() > 1 << 16 {
            st.clean_gen = tiles_gen;
            st.clean.clear();
        }
        for &ranges in batches {
            for &(a, l) in ranges {
                if l == 0 {
                    continue;
                }
                if gen_even && st.clean.contains(&(a, l)) {
                    continue;
                }
                if st.seen.insert((a, l)) {
                    fresh.push((a, l));
                    settled = false;
                } else if super::owns(a, l.min(RANGE_MOST)) {
                    still_live.push((a, l.min(RANGE_MOST)));
                    settled = false;
                } else if gen_even && super::generation() == tiles_gen {
                    st.clean.insert((a, l));
                } else {
                    settled = false;
                }
            }
        }
    });
    if settled
        && let Some(key) = repeat
        && super::generation() == tiles_gen
    {
        REPEAT.with(|r| r.remember(key, tiles_gen));
    }
    for &(start, len) in fresh.iter().filter(|r| r.1 > RANGE_MOST) {
        note_big(start, len);
    }
    finish_note(fresh, still_live, settled, gen_even)
}

fn finish_note(
    fresh: smallvec::SmallVec<[(u64, u64); 8]>,
    mut newly: smallvec::SmallVec<[(u64, u64); 4]>,
    settled: bool,
    gen_even: bool,
) -> (u64, bool) {
    if !fresh.is_empty() {
        let mut total_pages = 0u64;
        for &(start, len) in &fresh {
            let (lo, hi) = pages_of(start, len.min(RANGE_MOST));
            total_pages = total_pages.saturating_add(hi - lo + 1);
            if total_pages > 64 {
                break;
            }
        }
        let all_present = total_pages <= 64
            && PAGES_NONEMPTY.load(Acquire)
            && PAGES.read().as_ref().is_some_and(|set| {
                fresh.iter().all(|&(start, len)| {
                    let (lo, hi) = pages_of(start, len.min(RANGE_MOST));
                    (lo..=hi).all(|p| set.contains(&p))
                })
            });
        if all_present {
            for &(start, len) in &fresh {
                let len = len.min(RANGE_MOST);
                if super::owns(start, len) {
                    newly.push((start, len));
                }
            }
        } else {
            let mut pages = PAGES.write();
            let set = pages.get_or_insert_with(FxHashSet::default);
            for &(start, len) in &fresh {
                let len = len.min(RANGE_MOST);
                let (lo, hi) = pages_of(start, len);
                let mut any = false;
                for p in lo..=hi {
                    if set.insert(p) {
                        MARKED.fetch_add(1, Relaxed);
                        any = true;
                    }
                }
                if any || super::owns(start, len) {
                    newly.push((start, len));
                }
            }
            if !set.is_empty() && !PAGES_NONEMPTY.load(Relaxed) {
                PAGES_NONEMPTY.store(true, Release);
            }
        }
    }
    let viewed = if fresh.is_empty() { 0 } else { super::hostview::written(&fresh) };
    if newly.is_empty() {
        return (viewed, settled && gen_even && viewed == 0);
    }
    #[cfg(test)]
    if TEST_TRACKING.load(Relaxed) {
        TEST_ASKED.lock().extend_from_slice(&newly);
    }
    if allowed() {
        return (viewed, false);
    }
    let mut total = viewed;
    for (start, len) in newly {
        let demoted = super::sync::demote_written_range(start, len);
        if demoted != 0 {
            DEMOTED.fetch_add(demoted, Relaxed);
            total += demoted;
        }
    }
    (total, false)
}

/// [`note`], and whether it found nothing to do and will find nothing for these ranges until the tile generation moves.
pub(crate) fn note_told(ranges: &[(u64, u64)]) -> (u64, bool) {
    if ranges.is_empty() {
        return (0, true);
    }
    let tiles_gen = super::generation();
    let gen_even = tiles_gen & 1 == 0;
    // The same list under the same tile generation, whose last call found nothing to do (`VICTORY_NOTE_REPEAT`).
    let repeat = (gen_even && super::super::note_repeat::enabled()).then(|| super::super::note_repeat::Repeat::key(ranges));
    if let Some(key) = repeat
        && REPEAT.with(|r| r.seen(key, tiles_gen))
    {
        return (0, true);
    }
    let mut fresh: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
    let mut still_live: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
    // Every range known and confirmed not tile-owned at `tiles_gen`: nothing in this call needs doing again.
    let mut settled = true;
    THREAD_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.seen.len() > 1 << 16 {
            st.seen.clear();
            st.clean.clear();
            st.clean_gen = tiles_gen;
        } else if st.clean_gen != tiles_gen || st.clean.len() > 1 << 16 {
            st.clean_gen = tiles_gen;
            st.clean.clear();
        }
        for &(a, l) in ranges {
            if l == 0 {
                continue;
            }
            // Invariant: `clean` is a subset of `seen`, so a hit in `clean` skips hashing `seen`.
            if gen_even && st.clean.contains(&(a, l)) {
                continue;
            }
            if st.seen.insert((a, l)) {
                fresh.push((a, l));
                settled = false;
            } else if super::owns(a, l.min(RANGE_MOST)) {
                still_live.push((a, l.min(RANGE_MOST)));
                settled = false;
            } else if gen_even && super::generation() == tiles_gen {
                st.clean.insert((a, l));
            } else {
                settled = false;
            }
        }
    });
    if settled
        && let Some(key) = repeat
        && super::generation() == tiles_gen
    {
        static REGISTERED: AtomicBool = AtomicBool::new(false);
        if !REGISTERED.load(Relaxed) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::counters::register_provider(super::super::note_repeat::fields));
            REGISTERED.store(true, Relaxed);
        }
        REPEAT.with(|r| r.remember(key, tiles_gen));
    }
    let mut newly = still_live;
    for &(start, len) in fresh.iter().filter(|r| r.1 > RANGE_MOST) {
        note_big(start, len);
    }
    if !fresh.is_empty() {
        let mut total_pages = 0u64;
        for &(start, len) in &fresh {
            let (lo, hi) = pages_of(start, len.min(RANGE_MOST));
            total_pages = total_pages.saturating_add(hi - lo + 1);
            if total_pages > 64 {
                break;
            }
        }
        let all_present = total_pages <= 64
            && PAGES_NONEMPTY.load(Acquire)
            && PAGES.read().as_ref().is_some_and(|set| {
                fresh.iter().all(|&(start, len)| {
                    let (lo, hi) = pages_of(start, len.min(RANGE_MOST));
                    (lo..=hi).all(|p| set.contains(&p))
                })
            });
        if all_present {
            for &(start, len) in &fresh {
                let len = len.min(RANGE_MOST);
                if super::owns(start, len) {
                    newly.push((start, len));
                }
            }
        } else {
            let mut pages = PAGES.write();
            let set = pages.get_or_insert_with(FxHashSet::default);
            for &(start, len) in &fresh {
                let len = len.min(RANGE_MOST);
                let (lo, hi) = pages_of(start, len);
                let mut any = false;
                for p in lo..=hi {
                    if set.insert(p) {
                        MARKED.fetch_add(1, Relaxed);
                        any = true;
                    }
                }
                if any || super::owns(start, len) {
                    newly.push((start, len));
                }
            }
            // Publish before unlocking, paired with the reset under the same guard.
            if !set.is_empty() && !PAGES_NONEMPTY.load(Relaxed) {
                PAGES_NONEMPTY.store(true, Release);
            }
        }
    }
    // The marks are in: a tile whose host copy a view reads goes home before the writer resolves its address. (Only the ranges new to
    // this thread: it did this for the others when it marked them, and a marked page gets no grant.)
    let viewed = if fresh.is_empty() { 0 } else { super::hostview::written(&fresh) };
    if newly.is_empty() {
        return (viewed, settled && gen_even && viewed == 0);
    }
    #[cfg(test)]
    if TEST_TRACKING.load(Relaxed) {
        TEST_ASKED.lock().extend_from_slice(&newly);
    }
    // `GPU_WRITTEN=1`: the marks only classify pages (`coherent::defer_new`, `hostview`); no other tile is demoted.
    if allowed() {
        return (viewed, false);
    }
    // Check `REG` directly (not `PUBLISHED`) after dropping `PAGES`: pairs with `batch`'s
    // `any_on_host` check under `REG` so an in-flight promotion can never slip past.
    let mut total = viewed;
    for (start, len) in newly {
        let demoted = super::sync::demote_written_range(start, len);
        if demoted != 0 {
            DEMOTED.fetch_add(demoted, Relaxed);
            total += demoted;
        }
    }
    (total, false)
}

/// Every GPU-write path reports through this when tracking is on (UAV views at creation, dispatch
/// root UAVs, copy destinations, readbacks, indirect args/counts, deferred writes).
pub(crate) fn note_range(start: u64, len: u64) {
    if tracking() && start >= 0x10000 && len != 0 {
        let _ = note(&[(start, len)]);
    }
}

/// Inclusive page indices of a non-empty range.
fn pages_of(start: u64, len: u64) -> (u64, u64) {
    (start / GRANULE, start.saturating_add(len.max(1) - 1) / GRANULE)
}

/// Tests (while `TEST_TRACKING`): the ranges whose live tiles a note asked to send home, in order.
#[cfg(test)]
pub(crate) static TEST_ASKED: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());

/// Tests: the marked pages (sorted) and the mark / skip / demote counters; `reset` empties them first.
#[cfg(test)]
pub(crate) fn test_state(reset: bool) -> (Vec<u64>, [u64; 3]) {
    if reset {
        let mut pages = PAGES.write();
        *pages = None;
        PAGES_NONEMPTY.store(false, Release);
        BIG.write().clear();
        BIG_ANY.store(false, Release);
        for c in [&MARKED, &SKIPPED, &DEMOTED] {
            c.store(0, Relaxed);
        }
    }
    let mut pages: Vec<u64> = PAGES.read().as_ref().map(|s| s.iter().copied().collect()).unwrap_or_default();
    pages.sort_unstable();
    (pages, [MARKED.load(Relaxed), SKIPPED.load(Relaxed), DEMOTED.load(Relaxed)])
}

/// Whether a GPU command was recorded writing the page at `va` (`tracking` on).
#[inline]
pub(super) fn marked(va: u64) -> bool {
    PAGES_NONEMPTY.load(Acquire) && PAGES.read().as_ref().is_some_and(|s| s.contains(&(va / GRANULE)))
}

/// Whether a GPU command may have been recorded writing the page at `va`: [`marked`], and the ranges too long to mark by page.
pub(super) fn recorded(va: u64) -> bool {
    marked(va) || (BIG_ANY.load(Acquire) && BIG.read().iter().any(|&(lo, hi)| lo < va.saturating_add(GRANULE) && va < hi))
}

/// Whether the page at `va` must stay on the host (counted as a skip).
pub(super) fn keep_on_host(va: u64) -> bool {
    if crate::phys::vram_shadow::keep_off_tiles(va) {
        return true;
    }
    if args::contains(va) {
        args::skipped();
        return true;
    }
    if ring::contains(va) {
        ring::skipped();
        return true;
    }
    if no_hitch::keep_on_host(va) {
        return true;
    }
    if allowed() {
        return false;
    }
    let hit = crate::devmem::pool::is_gpu_writable(va)
        || (PAGES_NONEMPTY.load(Acquire) && PAGES.read().as_ref().is_some_and(|s| s.contains(&(va / GRANULE))));
    if hit {
        SKIPPED.fetch_add(1, Relaxed);
    }
    hit
}

/// Whether any alias VA in `vas` must stay on the host (single lock acquisition).
pub(super) fn any_on_host(vas: &[u64]) -> bool {
    if vas.iter().any(|&va| crate::phys::vram_shadow::keep_off_tiles(va)) {
        return true;
    }
    if args::any(vas) {
        args::skipped();
        return true;
    }
    if ring::any(vas) {
        ring::skipped();
        return true;
    }
    if no_hitch::any_on_host(vas) {
        return true;
    }
    if allowed() || vas.is_empty() {
        return false;
    }
    let hit = vas.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va))
        || (PAGES_NONEMPTY.load(Acquire)
            && PAGES
                .read()
                .as_ref()
                .is_some_and(|s| vas.iter().any(|&va| s.contains(&(va / GRANULE)))));
    if hit {
        SKIPPED.fetch_add(1, Relaxed);
    }
    hit
}

/// Diagnostic label for `[start, start + len)`, consulting `args::split` when enabled.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn reason_range(start: u64, len: u64) -> Option<&'static str> {
    if args::split_wire::enabled() && !args::admit_range(start, len).1.allows_shadow() {
        return Some("indirect_args");
    }
    reason(start)
}

/// Diagnostic label when `va` is kept on the host under `GPU_WRITTEN=0`.
pub(super) fn reason(va: u64) -> Option<&'static str> {
    if args::contains(va) {
        return Some("indirect_args");
    }
    if ring::contains(va) {
        return Some("skin_ring");
    }
    if let Some(why) = no_hitch::reason(va) {
        return Some(why);
    }
    if allowed() {
        return None;
    }
    if crate::devmem::pool::is_gpu_writable(va) {
        return Some("gpu_writable");
    }
    (PAGES_NONEMPTY.load(Acquire) && PAGES.read().as_ref().is_some_and(|s| s.contains(&(va / GRANULE))))
        .then_some("gpu_written")
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::*;

    #[test]
    fn gpu_written_promotion_is_off_by_default() {
        assert!(!allowed_for(None));
        assert!(!allowed_for(Some(OsStr::new("0"))));
        assert!(!allowed_for(Some(OsStr::new(""))));
        assert!(allowed_for(Some(OsStr::new("1"))));
    }

    #[test]
    fn gpu_writable_pool_pages_stay_on_host_by_default() {
        let _serial = crate::test_serial::lock();
        let base = 0x74_1000_0000u64;
        crate::devmem::pool::note_anon_memfd(base, GRANULE);
        assert!(keep_on_host(base));
        assert!(any_on_host(&[base]));
        assert_eq!(reason(base), Some("gpu_writable"));
        crate::devmem::pool::forget_anon_memfd(base);
    }

    fn pending() -> u32 {
        REPEAT.with(|r| r.pending())
    }

    /// A list noted again under the same tile generation is answered from the thread's memo, and answers what the walk answers.
    #[test]
    fn a_repeated_list_is_skipped_only_under_the_same_tile_generation() {
        let _serial = crate::test_serial::lock();
        TEST_TRACKING.store(true, Relaxed);
        let ranges = [(0x7000_0000u64, 0x4000u64), (0x7100_0000, 0x2000)];
        for (mode, expect) in [(1u64, 1u32), (2, 0)] {
            super::super::super::note_repeat::FORCE.store(mode, Relaxed);
            let base = pending();
            let r = [(ranges[0].0 + mode * 0x1000_0000, 0x4000), (ranges[1].0 + mode * 0x1000_0000, 0x2000)];
            let answers: Vec<u64> = (0..3).map(|_| note(&r)).collect();
            assert_eq!(answers, [0, 0, 0]);
            assert_eq!(pending() - base, expect, "mode {mode}: calls answered from the memo");
        }
        super::super::super::note_repeat::FORCE.store(1, Relaxed);
        let r = [(0x9000_0000u64, 0x4000u64)];
        for _ in 0..3 {
            note(&r);
        }
        let base = pending();
        super::super::stamp::begin_publish();
        super::super::stamp::end_publish();
        note(&r);
        assert_eq!(pending(), base, "a new tile generation is not skipped");
        note(&r);
        note(&r);
        assert_eq!(pending(), base + 2, "and is learned again under it: the two calls after are skipped");
        super::super::super::note_repeat::FORCE.store(0, Relaxed);
        TEST_TRACKING.store(false, Relaxed);
    }

    #[test]
    fn a_range_marks_every_page_it_touches_and_only_those() {
        assert_eq!(pages_of(0, 1), (0, 0));
        assert_eq!(pages_of(GRANULE - 4, 8), (0, 1));
        assert_eq!(pages_of(3 * GRANULE, GRANULE), (3, 3));
        assert_eq!(pages_of(3 * GRANULE + 1, GRANULE), (3, 4));
    }
}
