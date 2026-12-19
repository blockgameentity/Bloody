//! The trimmed plan against the standard one: the same window, a smaller import around it, and on real
//! memfd mappings the commit an import's pin makes.

use std::sync::Arc;

use parking_lot::Mutex;

use super::*;
use crate::phys::{CHUNK, plan};

const PAGE: u64 = 64 << 10;
const MIB: u64 = 1 << 20;
const BASE: u64 = 0x6000_0000_0000;

/// What the fake books say is shown: `(backing, offset, len)`.
static SHOWN: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());

fn fake_views(backing: u64, off: u64, len: u64) -> Views {
    SHOWN
        .lock()
        .iter()
        .filter(|s| s.0 == backing && s.1 < off + len && off < s.1 + s.2)
        .map(|s| (0, s.2, s.1))
        .collect()
}

fn run(va: u64, backing: u64, offset: u64, len: u64, size: u64, fd: i32) -> PhysRun {
    PhysRun { va, offset, len, backing, fd, size, keep: Arc::new(()) }
}

fn fresh(shown: &[(u64, u64, u64)]) -> std::sync::MutexGuard<'static, ()> {
    use std::sync::Mutex as StdMutex; // a plain guard for the test body only, never held across a lock of ours
    static ONE: StdMutex<()> = StdMutex::new(());
    let g = ONE.lock().unwrap_or_else(|e| e.into_inner());
    reset();
    *SHOWN.lock() = shown.to_vec();
    g
}

#[test]
fn ranges_join_across_a_small_gap_only() {
    let v = [(0, 4 * PAGE, 0), (0, 2 * PAGE, 6 * PAGE), (0, PAGE, 100 * PAGE), (0, PAGE, 3 * PAGE)];
    assert_eq!(mapped_ranges(&v, 0, 1000 * PAGE, 0), vec![(0, 4 * PAGE), (6 * PAGE, 8 * PAGE), (100 * PAGE, 101 * PAGE)]);
    assert_eq!(mapped_ranges(&v, 0, 1000 * PAGE, 2 * PAGE), vec![(0, 8 * PAGE), (100 * PAGE, 101 * PAGE)]);
    assert_eq!(mapped_ranges(&v, 2 * PAGE, 7 * PAGE, 0), vec![(2 * PAGE, 4 * PAGE), (6 * PAGE, 7 * PAGE)], "cut to the chunk");
}

#[test]
fn the_hull_is_the_range_holding_the_window_rounded_outward_and_cut_to_the_chunk() {
    let r = [(10 * PAGE + 100, 20 * PAGE + 5), (50 * PAGE, 60 * PAGE)];
    assert_eq!(hull(&r, (12 * PAGE, 13 * PAGE), 0, 256 * PAGE, 4096), Some((10 * PAGE, 20 * PAGE + 4096)));
    assert_eq!(hull(&r, (12 * PAGE, 13 * PAGE), 0, 256 * PAGE, 8 * PAGE), Some((8 * PAGE, 24 * PAGE)), "a multiple of the quantum");
    assert_eq!(hull(&r, (12 * PAGE, 13 * PAGE), 11 * PAGE, 15 * PAGE, 4096), Some((11 * PAGE, 15 * PAGE)), "chunk bounds win");
    assert_eq!(hull(&r, (30 * PAGE, 31 * PAGE), 0, 256 * PAGE, 4096), None, "an unmapped window has no hull");
    assert_eq!(hull(&r, (18 * PAGE, 52 * PAGE), 0, 256 * PAGE, 4096), None, "a window across two ranges has none either");
}

/// Every probe of every run reads the same (backing, offset) through the trimmed plan as through the
/// standard one, with the same window, and the part holds the whole window.
fn check(runs: &[PhysRun], chunk: u64, align: u64, gap: u64) {
    for r in runs {
        let mut at = r.va;
        while at < r.va + r.len {
            let std_plan = plan(r, at, chunk, align, u64::MAX).unwrap();
            let t = plan_with(r, &std_plan, align, Some(fake_views), gap).unwrap_or(std_plan);
            assert_eq!((t.va_lo, t.va_hi), (std_plan.va_lo, std_plan.va_hi), "the window is the standard window");
            assert!(t.start >= std_plan.start && t.start + t.len <= std_plan.start + std_plan.len, "inside the standard chunk");
            assert!(t.into + (t.va_hi - t.va_lo) <= t.len, "the window is inside the part");
            assert_eq!(t.start % align, 0);
            assert_eq!(t.len % align, 0);
            for probe in [at, (at + PAGE / 2).min(r.va + r.len - 1)] {
                if probe < t.va_lo || probe >= t.va_hi {
                    continue;
                }
                let in_part = t.start + t.into + (probe - t.va_lo);
                let in_std = std_plan.start + std_plan.into + (probe - std_plan.va_lo);
                assert_eq!(in_part, in_std, "the same backing byte");
            }
            at += 5 * PAGE + PAGE / 3;
        }
    }
}

#[test]
fn a_sparse_backing_is_imported_around_its_mapped_ranges() {
    let _g = fresh(&[(1, 0, 8 * MIB), (1, 40 * MIB, 4 * MIB), (1, 200 * MIB, MIB)]);
    let _serial = crate::test_serial::lock();
    let runs = [run(BASE, 1, 0, 8 * MIB, 256 * MIB, -1), run(BASE + 0x1000_0000, 1, 40 * MIB, 4 * MIB, 256 * MIB, -1)];
    let first = plan(&runs[0], BASE + MIB, CHUNK, 4096, u64::MAX).unwrap();
    let t = plan_with(&runs[0], &first, 4096, Some(fake_views), 2 * MIB).unwrap();
    assert_eq!((t.start, t.len), (0, 8 * MIB), "the 8 MiB mapped range, not the 256 MiB chunk");
    let second = plan(&runs[1], BASE + 0x1000_0000, CHUNK, 4096, u64::MAX).unwrap();
    let t2 = plan_with(&runs[1], &second, 4096, Some(fake_views), 2 * MIB).unwrap();
    assert_eq!((t2.start, t2.len), (40 * MIB, 4 * MIB));
    assert_ne!(t.chunk, t2.chunk);
    assert_eq!(t.chunk >> 63, 1, "never a standard chunk key");
    check(&runs, CHUNK, 4096, 2 * MIB);
    check(&runs, 16 * MIB, 4096, 0);
    check(&runs, 16 * MIB, PAGE, 64 * MIB);
}

#[test]
fn a_fully_mapped_chunk_keeps_its_standard_plan() {
    let _g = fresh(&[(2, 0, 256 * MIB)]);
    let _serial = crate::test_serial::lock();
    let r = run(BASE, 2, 0, 256 * MIB, 256 * MIB, -1);
    let p = plan(&r, BASE + 3 * MIB, CHUNK, 4096, u64::MAX).unwrap();
    assert_eq!(plan_with(&r, &p, 4096, Some(fake_views), 8 * MIB), None);
}

#[test]
fn growth_is_served_by_a_larger_part_and_old_addresses_by_the_old_one() {
    let _g = fresh(&[(3, 0, 4 * MIB)]);
    let _serial = crate::test_serial::lock();
    let a = run(BASE, 3, 0, 4 * MIB, 256 * MIB, -1);
    let pa = plan(&a, BASE, CHUNK, 4096, u64::MAX).unwrap();
    let ta = plan_with(&a, &pa, 4096, Some(fake_views), 0).unwrap();
    assert_eq!((ta.start, ta.len), (0, 4 * MIB));
    // The title maps the 4 MiB after it, shown as a run that continues the first (the books join them).
    SHOWN.lock().push((3, 4 * MIB, 4 * MIB));
    let grown = run(BASE, 3, 0, 8 * MIB, 256 * MIB, -1);
    // The books now show one 8 MiB run: its window is the whole run, which the 4 MiB part cannot hold.
    let pb = plan(&grown, BASE + MIB, CHUNK, 4096, u64::MAX).unwrap();
    let tb = plan_with(&grown, &pb, 4096, Some(fake_views), 0).unwrap();
    assert_eq!((tb.start, tb.len), (0, 8 * MIB));
    assert_ne!(tb.chunk, ta.chunk);
    assert_eq!((tb.va_lo, tb.va_hi), (pb.va_lo, pb.va_hi), "the window is still the standard one");
    // An alias run of bytes the first part holds is served by it, not by the larger one.
    let alias = run(BASE + 0x2000_0000, 3, MIB, 2 * MIB, 256 * MIB, -1);
    let pc = plan(&alias, alias.va, CHUNK, 4096, u64::MAX).unwrap();
    let tc = plan_with(&alias, &pc, 4096, Some(fake_views), 0).unwrap();
    assert_eq!(tc.chunk, ta.chunk, "the smallest live part holding the window");
    assert_eq!(tc.into, MIB);
    assert_eq!(fields().into_iter().find(|f| f.0 == "trim_overlap_bytes").unwrap().1, 4 * MIB, "4 MiB pinned by both parts");
}

#[test]
fn a_window_the_books_do_not_show_or_no_hook_keeps_the_standard_plan() {
    let _g = fresh(&[(4, 100 * MIB, MIB)]);
    let _serial = crate::test_serial::lock();
    let r = run(BASE, 4, 0, 4 * MIB, 256 * MIB, -1);
    let p = plan(&r, BASE, CHUNK, 4096, u64::MAX).unwrap();
    assert_eq!(plan_with(&r, &p, 4096, Some(fake_views), 8 * MIB), None, "a remap in flight");
    assert_eq!(plan_with(&r, &p, 4096, None, 8 * MIB), None, "no books hook");
}

#[test]
fn the_vram_pool_sees_a_live_part_as_a_host_chunk() {
    let _g = fresh(&[(5, 40 * MIB, 4 * MIB)]);
    let _serial = crate::test_serial::lock();
    let r = run(BASE, 5, 40 * MIB, 4 * MIB, 512 * MIB, -1);
    let p = plan(&r, BASE, CHUNK, 4096, u64::MAX).unwrap();
    let t = plan_with(&r, &p, 4096, Some(fake_views), 0).unwrap();
    assert!(host_part_in(5, 0, CHUNK, 4096, &|id| id == t.chunk));
    assert!(!host_part_in(5, 1, CHUNK, 4096, &|_| true), "another chunk");
    assert!(!host_part_in(5, 0, CHUNK, 4096, &|_| false), "not alive");
}

#[cfg(target_os = "linux")]
mod real {
    use super::*;
    use crate::phys::map_view;

    fn memfd(len: usize) -> i32 {
        // SAFETY: a private memfd of ours.
        unsafe {
            let fd = libc::memfd_create(c"trim".as_ptr(), 0);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            fd
        }
    }

    /// Bytes of the backing in the page cache.
    fn cached(fd: i32, len: u64) -> u64 {
        let v = map_view(fd, 0, len, 4096).unwrap();
        crate::phys::clip::resident_bytes(v.ptr, len as usize)
    }

    /// What the driver's import does to its range: faults every page in, writable.
    fn pin(fd: i32, start: u64, len: u64) {
        let v = map_view(fd, start, len, 4096).unwrap();
        // SAFETY: the view above.
        assert_eq!(unsafe { libc::madvise(v.ptr.cast(), len as usize, libc::MADV_POPULATE_WRITE) }, 0);
    }

    /// The title writes (non-zero) into every mapped granule of `ranges`.
    fn write(fd: i32, ranges: &[(u64, u64)]) {
        for &(a, l) in ranges {
            let v = map_view(fd, a, l, 4096).unwrap();
            // SAFETY: inside the view.
            unsafe { std::ptr::write_bytes(v.ptr, 7, l as usize) };
        }
    }

    const MAPPED: [(u64, u64); 2] = [(0, 8 * MIB), (40 * MIB, 4 * MIB)];

    #[test]
    fn the_trimmed_import_commits_the_mapped_part_not_the_chunk() {
        let _g = fresh(&[(6, 0, 8 * MIB), (6, 40 * MIB, 4 * MIB)]);
        let _serial = crate::test_serial::lock();
        let chunk = 64 * MIB;
        // Standard: one import of the whole chunk.
        let std_fd = memfd(chunk as usize);
        write(std_fd, &MAPPED);
        assert_eq!(cached(std_fd, chunk), 12 * MIB, "only the title's writes before the import");
        pin(std_fd, 0, chunk);
        assert_eq!(cached(std_fd, chunk), chunk, "the pin commits all of it: 52 MiB forced");
        // Trimmed: the plan of each run, gap 2 MiB.
        let fd = memfd(chunk as usize);
        write(fd, &MAPPED);
        for (k, (off, len)) in MAPPED.iter().enumerate() {
            let r = run(BASE + k as u64 * 0x1000_0000, 6, *off, *len, chunk, fd);
            let p = plan(&r, r.va, chunk, 4096, u64::MAX).unwrap();
            let t = plan_with(&r, &p, 4096, Some(fake_views), 2 * MIB).unwrap();
            assert_eq!((t.start, t.len), (*off, *len));
            pin(fd, t.start, t.len);
        }
        assert_eq!(cached(fd, chunk), 12 * MIB, "nothing is forced: the mapped pages were resident already");
    }

    #[test]
    fn a_bridged_gap_is_the_only_extra_commit() {
        let _g = fresh(&[(7, 0, 8 * MIB), (7, 10 * MIB, 2 * MIB)]);
        let _serial = crate::test_serial::lock();
        let chunk = 64 * MIB;
        let fd = memfd(chunk as usize);
        write(fd, &[(0, 8 * MIB), (10 * MIB, 2 * MIB)]);
        let r = run(BASE, 7, 0, 8 * MIB, chunk, fd);
        let p = plan(&r, r.va, chunk, 4096, u64::MAX).unwrap();
        let t = plan_with(&r, &p, 4096, Some(fake_views), 2 * MIB).unwrap();
        assert_eq!((t.start, t.len), (0, 12 * MIB), "the 2 MiB gap is bridged");
        pin(fd, t.start, t.len);
        assert_eq!(cached(fd, chunk), 12 * MIB, "10 MiB written + the 2 MiB gap");
    }

    #[test]
    fn before_an_import_nothing_can_be_given_back() {
        // A hole punched in a never-written range is refaulted by the import's pin: the only way not
        // to commit an unmapped page is not to import it.
        let chunk = 16 * MIB;
        let fd = memfd(chunk as usize);
        write(fd, &[(0, MIB)]);
        assert!(crate::phys::os::punch(fd, 8 * MIB, 4 * MIB));
        assert_eq!(cached(fd, chunk), MIB);
        pin(fd, 0, chunk);
        assert_eq!(cached(fd, chunk), chunk, "refaulted, punched or not");
    }
}
