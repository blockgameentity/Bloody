//! Cutting chunk imports around ranges that must not be pinned (design `docs/design/memmig.md` 2.1).
//!
//! A host-pointer import pins and *commits* every page of its range. Three things want pages left out:
//! granules released after migrating to VRAM (`devmem`: a hole punched under a pin frees nothing),
//! render-target backing that has a VRAM image (never CPU-touched, committed only by the import), and
//! windows the GPU never references (`VICTORY_PHYS_WINDOW_MIB`: import 8 MiB around the address instead
//! of 256 MiB). The unit of exclusion is a 64 KiB page of a *backing* (not a title address: aliased
//! views of the same pages share the pin).
//!
//! `clip` turns the standard chunk plan into a smaller one (same type, so `place` needs no new case);
//! `retire_over` retires the live chunks that cover pages about to be released and reports when the
//! driver really let go (the chunk is freed only after the GPU is past it).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use super::{CHUNKS, CHUNK, Chunk, PhysRun, Plan, Slot};

/// Exclusion granule: the console page, the devmem granule.
pub(crate) const PAGE: u64 = 64 << 10;

static EXCLUDED: Mutex<BTreeSet<(u64, u64)>> = Mutex::new(BTreeSet::new());
/// Whether [`EXCLUDED`] holds anything, kept under its lock: [`excluded_va`] answers the common
/// "nothing is excluded" without the lock (every root publish and import asks, on every recording thread).
static ANY_EXCLUDED: AtomicBool = AtomicBool::new(false);
/// Chunks retired by [`retire_over`]: `(backing, start, len, the chunk)`; dead = the pin is gone.
static RETIRING: Mutex<Vec<(u64, u64, u64, Weak<Chunk>)>> = Mutex::new(Vec::new());
pub(super) static CLIPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static RETIRED: AtomicU64 = AtomicU64::new(0);
pub(super) static RESIDENT_BEFORE: AtomicU64 = AtomicU64::new(0);
pub(super) static IMPORTED: AtomicU64 = AtomicU64::new(0);

/// Marks `[at, at+len)` of `backing` as never to be imported.
pub(crate) fn exclude(backing: u64, at: u64, len: u64) {
    let mut s = EXCLUDED.lock();
    for p in at / PAGE..(at + len).div_ceil(PAGE) {
        s.insert((backing, p));
    }
    ANY_EXCLUDED.store(!s.is_empty(), Ordering::Release);
}

pub(crate) fn include(backing: u64, at: u64, len: u64) {
    let mut s = EXCLUDED.lock();
    for p in at / PAGE..(at + len).div_ceil(PAGE) {
        s.remove(&(backing, p));
    }
    ANY_EXCLUDED.store(!s.is_empty(), Ordering::Release);
}

pub(crate) fn excluded_bytes() -> u64 {
    EXCLUDED.lock().len() as u64 * PAGE
}

fn excluded_at(backing: u64, at: u64) -> bool {
    EXCLUDED.lock().contains(&(backing, at / PAGE))
}

/// Whether any page of `[at, at+len)` is excluded (the pre-import worker skips such chunks).
pub(crate) fn any_excluded(backing: u64, at: u64, len: u64) -> bool {
    EXCLUDED.lock().range((backing, at / PAGE)..(backing, (at + len).div_ceil(PAGE))).next().is_some()
}

/// The exclusion switches in force: whether any exclusion exists, and the import window (0 = a chunk).
pub(crate) fn active(window: u64) -> bool {
    window != 0 || !EXCLUDED.lock().is_empty()
}

/// `VICTORY_PHYS_WINDOW_MIB`: import this much around an address instead of a whole chunk (0 = off).
pub(crate) fn window() -> u64 {
    static W: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("VICTORY_PHYS_WINDOW_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// A clipped chunk's id in the chunk table: unique per `(start, len)` and never a plain index.
pub(crate) fn clipped_id(start: u64, len: u64, align: u64) -> u64 {
    (1 << 63) | ((start / align) << 17) | (len / align)
}

/// The chunk plan cut to the part around `address` that has no excluded page, and to `window` bytes
/// (a power of two, 0 = unlimited). `None`: `address` itself is excluded or nothing aligned is left.
/// `ex(at)` says whether the backing byte offset `at` is excluded.
pub(crate) fn clip_with(plan: &Plan, run: &PhysRun, address: u64, align: u64, window: u64, ex: &dyn Fn(u64) -> bool) -> Option<Plan> {
    let at_of = |va: u64| run.offset + (va - run.va);
    if ex(at_of(address)) {
        return None;
    }
    let (mut lo, mut hi) = (address & !(PAGE - 1), (address | (PAGE - 1)) + 1);
    lo = lo.max(plan.va_lo);
    hi = hi.min(plan.va_hi);
    if window != 0 {
        // Windows are aligned in the backing, so two addresses of one window share one import.
        let a = at_of(address);
        let w_lo = run.va + ((a & !(window - 1)).max(run.offset) - run.offset);
        let w_hi = run.va + (((a & !(window - 1)) + window).min(run.offset + run.len) - run.offset);
        lo = lo.max(plan.va_lo.max(w_lo));
        hi = hi.min(plan.va_hi.min(w_hi));
        // Re-extend inside the window until the first excluded page on either side.
        let (wl, wh) = (plan.va_lo.max(w_lo), plan.va_hi.min(w_hi));
        while lo > wl && !ex(at_of(lo - PAGE.min(lo - wl))) {
            lo -= PAGE.min(lo - wl);
        }
        while hi < wh && !ex(at_of(hi)) {
            hi = (hi + PAGE).min(wh);
        }
    } else {
        while lo > plan.va_lo && !ex(at_of(lo - PAGE.min(lo - plan.va_lo))) {
            lo -= PAGE.min(lo - plan.va_lo);
        }
        while hi < plan.va_hi && !ex(at_of(hi)) {
            hi = (hi + PAGE).min(plan.va_hi);
        }
    }
    if (lo, hi) == (plan.va_lo, plan.va_hi) {
        return Some(*plan);
    }
    // Inward to the import alignment, in the backing.
    let at_lo = at_of(lo).next_multiple_of(align);
    let at_hi = at_of(hi) & !(align - 1);
    let (lo, hi) = (run.va + (at_lo - run.offset), run.va + (at_hi.checked_sub(run.offset)?));
    if at_hi <= at_lo || address < lo || address >= hi || at_hi - at_lo > CHUNK {
        return None;
    }
    Some(Plan { chunk: clipped_id(at_lo, at_hi - at_lo, align), start: at_lo, len: at_hi - at_lo, va_lo: lo, va_hi: hi, into: 0 })
}

pub(crate) fn clip(plan: &Plan, run: &PhysRun, address: u64, align: u64) -> Option<Plan> {
    if !active(window()) {
        return Some(*plan);
    }
    let r = clip_with(plan, run, address, align, window(), &|at| excluded_at(run.backing, at));
    if r.is_some_and(|p| p != *plan) {
        CLIPPED.fetch_add(1, Relaxed);
    }
    r
}

/// Starts of chunk key `idx` and its size: a plain index is `idx * size`, a clipped id is decoded.
fn key_start(idx: u64, size: u64, align: u64) -> u64 {
    if idx >> 63 == 1 { ((idx >> 17) & ((1 << 45) - 1)) * align } else { idx * size }
}

/// Retires every live chunk of `backing` that covers a byte of `[at, at+len)` (its windows leave the
/// import table, the buffer is freed once the GPU is past it) and answers whether no such chunk is
/// still alive: `true` = the pages are no longer pinned by any chunk. Call again until `true`.
/// `size`/`align` are the chunk size and import alignment (from the adapter limits).
pub(crate) fn retire_over(backing: u64, at: u64, len: u64, size: u64, align: u64) -> bool {
    let hit: Vec<(u64, Arc<Chunk>)> = {
        let mut all = CHUNKS.write();
        let Some(map) = all.as_mut() else { return pinned_by_retiring(backing, at, len) };
        let keys: Vec<u64> = map
            .iter()
            .filter_map(|(&(b, idx), s)| {
                let Slot::Ready(c) = s else { return None };
                let st = key_start(idx, size, align);
                (b == backing && st < at + len && at < st + c.len).then_some(idx)
            })
            .collect();
        keys.into_iter()
            .filter_map(|i| match map.remove(&(backing, i)) {
                Some(Slot::Ready(c)) => Some((i, c)),
                _ => None,
            })
            .collect()
    };
    for (idx, c) in hit {
        crate::resource::drop_windows_of_buffer(c.buffer);
        RETIRING.lock().push((backing, key_start(idx, size, align), c.len, Arc::downgrade(&c)));
        RETIRED.fetch_add(1, Relaxed);
        let bytes = c.len;
        crate::remap::retire_unlisted(c, bytes);
    }
    pinned_by_retiring(backing, at, len)
}

/// `true` when no retired chunk covering the range is still alive.
fn pinned_by_retiring(backing: u64, at: u64, len: u64) -> bool {
    let mut r = RETIRING.lock();
    r.retain(|(_, _, _, w)| w.strong_count() > 0);
    !r.iter().any(|&(b, s, l, _)| b == backing && s < at + len && at < s + l)
}

pub(crate) use super::os::resident_bytes;

pub(crate) fn fields() -> [(&'static str, u64); 6] {
    [
        ("rt_punched_bytes", RT_PUNCHED.load(Relaxed)),
        ("clipped_plans", CLIPPED.load(Relaxed)),
        ("retired_chunks", RETIRED.load(Relaxed)),
        ("excluded_bytes", excluded_bytes()),
        ("chunk_bytes", IMPORTED.load(Relaxed)),
        ("chunk_forced_commit_bytes", IMPORTED.load(Relaxed).saturating_sub(RESIDENT_BEFORE.load(Relaxed))),
    ]
}

/// Whether the pages behind title address `address` are excluded from imports.
pub(crate) fn excluded_va(address: u64) -> bool {
    if !ANY_EXCLUDED.load(Ordering::Acquire) || EXCLUDED.lock().is_empty() {
        return false;
    }
    super::run_at(address).is_some_and(|r| excluded_at(r.backing, r.offset + (address - r.va)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u64 = 4096;
    const BASE: u64 = 0x2_0000_0000;

    fn run(len: u64) -> PhysRun {
        PhysRun { va: BASE, offset: 0, len, backing: 7, fd: -1, size: len, keep: Arc::new(()) }
    }

    fn plan_of(r: &PhysRun) -> Plan {
        super::super::plan(r, r.va, CHUNK, A, u64::MAX).unwrap()
    }

    fn ex(set: &'static [u64]) -> impl Fn(u64) -> bool {
        move |at| set.contains(&(at / PAGE))
    }

    #[test]
    fn nothing_excluded_is_the_plain_chunk_plan() {
        let _serial = crate::test_serial::lock();
        let r = run(CHUNK);
        let p = plan_of(&r);
        assert_eq!(clip_with(&p, &r, BASE + 12345, A, 0, &|_| false), Some(p));
    }

    #[test]
    fn a_chunk_is_cut_at_the_excluded_pages_around_the_address() {
        let _serial = crate::test_serial::lock();
        let r = run(CHUNK);
        let p = plan_of(&r);
        // Pages 10 and 100 are excluded: an address at page 50 gets pages 11..100.
        let got = clip_with(&p, &r, BASE + 50 * PAGE + 7, A, 0, &ex(&[10, 100])).unwrap();
        assert_eq!((got.va_lo, got.va_hi), (BASE + 11 * PAGE, BASE + 100 * PAGE));
        assert_eq!((got.start, got.len, got.into), (11 * PAGE, 89 * PAGE, 0));
        assert!(got.va_lo <= BASE + 50 * PAGE + 7 && BASE + 50 * PAGE + 7 < got.va_hi);
        // The id is unique per (start, len) and never a plain index.
        assert_eq!(got.chunk >> 63, 1);
        let other = clip_with(&p, &r, BASE + 150 * PAGE, A, 0, &ex(&[10, 100])).unwrap();
        assert_ne!(got.chunk, other.chunk);
        assert_eq!(other.va_lo, BASE + 101 * PAGE);
    }

    #[test]
    fn an_excluded_address_is_refused_and_neighbours_survive() {
        let _serial = crate::test_serial::lock();
        let r = run(CHUNK);
        let p = plan_of(&r);
        assert_eq!(clip_with(&p, &r, BASE + 10 * PAGE + 1, A, 0, &ex(&[10])), None);
        let left = clip_with(&p, &r, BASE + 9 * PAGE, A, 0, &ex(&[10])).unwrap();
        assert_eq!((left.va_lo, left.va_hi), (BASE, BASE + 10 * PAGE));
    }

    #[test]
    fn a_window_imports_only_the_aligned_neighbourhood() {
        let _serial = crate::test_serial::lock();
        let r = run(CHUNK);
        let p = plan_of(&r);
        let w = 8 << 20;
        let got = clip_with(&p, &r, BASE + 9 * (1 << 20) + 5, A, w, &|_| false).unwrap();
        assert_eq!((got.start, got.len), (8 << 20, 8 << 20), "the 8 MiB window holding the address");
        // Two addresses of one window share one import id.
        let again = clip_with(&p, &r, BASE + 15 * (1 << 20), A, w, &|_| false).unwrap();
        assert_eq!(got.chunk, again.chunk);
        // An excluded page inside the window cuts it further.
        let cut = clip_with(&p, &r, BASE + 9 * (1 << 20), A, w, &ex(&[(12 << 20) / PAGE])).unwrap();
        assert_eq!((cut.start, cut.start + cut.len), (8 << 20, 12 << 20));
    }

    #[test]
    fn a_run_not_at_the_chunk_start_clips_in_backing_offsets() {
        let _serial = crate::test_serial::lock();
        let mut r = run(CHUNK / 2);
        r.offset = 3 * PAGE;
        let p = plan_of(&r);
        let at_excl = (3 + 20) * PAGE; // backing page 23 = va page 20
        let got = clip_with(&p, &r, BASE + 5 * PAGE, A, 0, &move |at| at / PAGE == at_excl / PAGE).unwrap();
        assert_eq!((got.va_hi, got.start), (BASE + 20 * PAGE, 3 * PAGE));
    }

    #[test]
    fn retire_with_no_chunks_is_unpinned_and_exclusion_bookkeeping_works() {
        let _serial = crate::test_serial::lock();
        assert!(retire_over(0xDEAD, 0, PAGE, CHUNK, A));
        exclude(0xBEEF, PAGE, 3 * PAGE);
        assert!(any_excluded(0xBEEF, 0, 2 * PAGE));
        assert!(!any_excluded(0xBEEF, 5 * PAGE, PAGE));
        include(0xBEEF, PAGE, 3 * PAGE);
        assert!(!any_excluded(0xBEEF, 0, 10 * PAGE));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mincore_counts_untouched_memfd_pages_as_not_resident() {
        let _serial = crate::test_serial::lock();
        // SAFETY: a private memfd, sized and mapped; every call is checked.
        unsafe {
            let fd = libc::memfd_create(c"clip".as_ptr(), 0);
            assert!(fd >= 0);
            let len = 64 * 4096usize;
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) as *mut u8;
            assert_ne!(p as isize, -1);
            assert_eq!(resident_bytes(p, len), 0, "untouched: nothing committed");
            for page in [3usize, 4, 40] {
                *p.add(page * 4096) = 1;
            }
            assert_eq!(resident_bytes(p, len), 3 * 4096, "the title's writes are the only commit");
            // The import's pin faults the rest in: what populate-write does to every page.
            assert_eq!(libc::madvise(p.cast(), len, libc::MADV_POPULATE_WRITE), 0);
            assert_eq!(resident_bytes(p, len), len as u64, "import-forced commit");
            libc::munmap(p.cast(), len);
            libc::close(fd);
        }
    }
}

/// `VICTORY_PHYS_SKIP_RT`: `1` keeps the backing pages of render targets / UAV textures that have a
/// VRAM image out of every import (they are GPU-written, the title's CPU never touched them: the
/// import is what commits them); `punch` also frees the pages already committed (their bytes are the
/// image's, never the memfd's).
fn rt_mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("VICTORY_PHYS_SKIP_RT").ok().as_deref() {
        Some("1") => 1,
        Some("punch") => 2,
        _ => 0,
    })
}

/// Pages waiting for their chunks to let go: `(backing, at, len, a dup of the backing fd)`.
static RT_PENDING: Mutex<Vec<(u64, u64, u64, i32)>> = Mutex::new(Vec::new());
static RT_PUNCHED: AtomicU64 = AtomicU64::new(0);

/// A render target / UAV texture image now stands for title memory `[start, start+len)`.
pub(crate) fn rt_backed(start: u64, len: u64) {
    if rt_mode() == 0 {
        return;
    }
    let end = start.saturating_add(len);
    let mut va = start;
    while va < end {
        let Some(run) = super::run_at(va) else { break };
        let n = (run.va + run.len - va).min(end - va);
        let at = run.offset + (va - run.va);
        let (at_lo, at_hi) = (at.next_multiple_of(PAGE), (at + n) & !(PAGE - 1));
        if at_hi > at_lo {
            exclude(run.backing, at_lo, at_hi - at_lo);
            // A dup of the books' fd (-1 where backings cannot be punched), closed in `maintain`.
            let fd = if rt_mode() == 2 { super::os::dup_backing(run.fd) } else { -1 };
            RT_PENDING.lock().push((run.backing, at_lo, at_hi - at_lo, fd));
        }
        va += n.max(1);
    }
}

/// Retires the chunks over pending render-target pages and, in `punch` mode, frees the pages once
/// the driver let go. Cheap when nothing is pending; call a few times a second.
pub(crate) fn maintain() {
    if RT_PENDING.lock().is_empty() {
        return;
    }
    let Some((size, align)) = super::chunk_geometry() else { return };
    let items = std::mem::take(&mut *RT_PENDING.lock());
    let mut keep = Vec::new();
    for (backing, at, len, fd) in items {
        if !retire_over(backing, at, len, size, align) {
            keep.push((backing, at, len, fd));
            continue;
        }
        if fd >= 0 {
            if super::os::punch(fd, at, len) {
                RT_PUNCHED.fetch_add(len, Relaxed);
            }
            super::os::close_backing(fd);
        }
    }
    RT_PENDING.lock().extend(keep);
}
