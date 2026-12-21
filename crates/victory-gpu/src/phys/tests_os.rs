//! The chunk translation on real backings (a memfd on Linux, a pagefile-backed
//! section on Windows), CPU only: views of one backing at two addresses read the
//! same bytes, `compare` flags a translation one page off, and `map_view` keeps
//! the import alignment for any offset.

use super::*;

const PG: u64 = 4096;

/// An anonymous backing of `len` bytes, owned by the test.
struct TestBacking(i32);

impl TestBacking {
    #[cfg(target_os = "linux")]
    fn new(len: u64) -> Self {
        // SAFETY: a memfd of our own.
        let fd = unsafe { libc::memfd_create(c"phys-test".as_ptr(), 0) };
        assert!(fd >= 0);
        // SAFETY: as above.
        assert_eq!(unsafe { libc::ftruncate(fd, len as libc::off_t) }, 0);
        Self(fd)
    }

    #[cfg(windows)]
    fn new(len: u64) -> Self {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, PAGE_READWRITE, SEC_COMMIT};
        // SAFETY: a pagefile-backed section of our own.
        let h = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, (len >> 32) as u32, len as u32, std::ptr::null())
        };
        assert!(!h.is_null(), "CreateFileMappingW");
        Self(h as isize as i32)
    }
}

impl Drop for TestBacking {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        // SAFETY: an owned fd.
        unsafe {
            libc::close(self.0)
        };
        #[cfg(windows)]
        // SAFETY: an owned handle.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.0 as isize as _)
        };
    }
}

fn fill(view: &View, pages: u64) {
    for p in 0..pages {
        // SAFETY: inside the view.
        unsafe { std::ptr::write_bytes(view.ptr.add((p * PG) as usize), (p + 1) as u8, PG as usize) };
    }
}

#[test]
fn a_view_of_a_real_backing_reads_the_bytes_the_title_address_does() {
    let _serial = crate::test_serial::lock();
    // Two real mappings of one backing, as the XMem books show a texture pool
    // mapped twice; the chunk translation compared on actual memory.
    let len = 64 * PG;
    let b = TestBacking::new(len);
    let a = map_view(b.0, 0, len, PG).expect("the title's view");
    fill(&a, 64);
    // The title shows pages 8..24 of the backing at `t` (another mapping, at a
    // 4 KiB offset the Windows 64 KiB granularity cannot start a view at).
    let t = map_view(b.0, 8 * PG, 16 * PG, PG).expect("the shown range");
    assert_eq!(t.ptr as u64 % PG, 0);
    let r = PhysRun { va: t.ptr as u64, offset: 8 * PG, len: 16 * PG, backing: 1, fd: b.0, size: len, keep: Arc::new(()) };
    // Chunks of 4 pages cut the run in windows; every window compares equal.
    for k in 0..16 {
        let p = plan(&r, r.va + k * PG, 4 * PG, PG, u64::MAX).unwrap();
        assert!(compare(&r, &p), "window {k}");
    }
    // A wrong translation (one page off) is caught.
    let wrong = PhysRun { offset: 9 * PG, ..r.clone() };
    let p = plan(&wrong, wrong.va, 4 * PG, PG, u64::MAX).unwrap();
    assert!(!compare(&wrong, &p), "a run that names the wrong pages reads other bytes");
    // A write through the title's mapping is seen through a chunk view (one
    // backing, two addresses): what the GPU reads after the import.
    let chunk = map_view(b.0, 0, len, PG).expect("a chunk view");
    // SAFETY: inside both views.
    unsafe {
        *t.ptr.add(5) = 0xAB;
        assert_eq!(*chunk.ptr.add((8 * PG) as usize + 5), 0xAB);
    }
}

#[test]
fn a_view_keeps_the_import_alignment_and_the_offset_for_any_start() {
    let _serial = crate::test_serial::lock();
    let len = 512 * PG; // 2 MiB
    let b = TestBacking::new(len);
    let whole = map_view(b.0, 0, len, PG).unwrap();
    fill(&whole, 512);
    for (offset, align) in [(0, PG), (3 * PG, PG), (16 * PG, 64 << 10), (17 * PG, PG), (32 * PG, 64 << 10), (64 * PG, 256 << 10), (128 * PG, 1 << 20)] {
        let n = 8 * PG;
        let v = map_view(b.0, offset, n, align).unwrap_or_else(|| panic!("view at {offset:#x} align {align:#x}"));
        assert_eq!(v.ptr as u64 % align, 0, "address {:#x} keeps alignment {align:#x}", v.ptr as u64);
        for p in 0..8 {
            // SAFETY: inside both views.
            let (x, y) = unsafe { (*v.ptr.add((p * PG) as usize), *whole.ptr.add((offset + p * PG) as usize)) };
            assert_eq!(x, y, "page {p} of the view at {offset:#x}");
            assert_eq!(x as u64, offset / PG + p + 1);
        }
    }
    assert!(map_view(-1, 0, PG, PG).is_none(), "no backing, no view");
}

#[test]
fn an_odd_tail_is_not_served_and_the_served_part_compares_equal() {
    let _serial = crate::test_serial::lock();
    // A 100 KiB backing seen at `t` with a 64 KiB import alignment: the first
    // 64 KiB are served by a window, the 36 KiB tail is left to the old path.
    let len = 100 << 10;
    let b = TestBacking::new(len);
    let a = map_view(b.0, 0, len, PG).unwrap();
    fill(&a, len / PG);
    let t = map_view(b.0, 0, len, PG).unwrap();
    let r = PhysRun { va: t.ptr as u64, offset: 0, len, backing: 2, fd: b.0, size: len, keep: Arc::new(()) };
    let p = plan(&r, r.va, 1 << 20, 64 << 10, u64::MAX).unwrap();
    assert_eq!((p.start, p.len), (0, 64 << 10));
    assert!(compare(&r, &p));
    assert!(plan(&r, r.va + (80 << 10), 1 << 20, 64 << 10, u64::MAX).is_none());
}

#[test]
fn aliases_of_one_real_backing_resolve_to_one_identity() {
    let _serial = crate::test_serial::lock();
    // Two views of the same pages at two addresses: the lookup names the same
    // (backing, offset) for both, so the texture/chunk caches share one entry.
    static RUNS: parking_lot::Mutex<Vec<PhysRun>> = parking_lot::Mutex::new(Vec::new());
    fn lookup(addr: u64) -> Option<PhysRun> {
        RUNS.lock().iter().find(|r| addr >= r.va && addr < r.va + r.len).cloned()
    }
    let len = 32 * PG;
    let b = TestBacking::new(len);
    let v1 = map_view(b.0, 0, len, PG).unwrap();
    let v2 = map_view(b.0, 0, len, PG).unwrap();
    assert_ne!(v1.ptr, v2.ptr);
    *RUNS.lock() = [&v1, &v2]
        .map(|v| PhysRun { va: v.ptr as u64, offset: 4 * PG, len: 8 * PG, backing: 77, fd: b.0, size: len, keep: Arc::new(()) })
        .to_vec();
    let x = backing::backing_of_with(lookup, v1.ptr as u64 + 100, PG).unwrap();
    let y = backing::backing_of_with(lookup, v2.ptr as u64 + 100, PG).unwrap();
    assert_eq!(x, y);
    assert_eq!(x, PhysBacking::Contiguous { backing: 77, offset: 4 * PG + 100 });
    RUNS.lock().clear();
}

#[test]
fn resident_bytes_counts_what_was_touched() {
    let _serial = crate::test_serial::lock();
    let len = 64 * PG;
    let b = TestBacking::new(len);
    let v = map_view(b.0, 0, len, PG).unwrap();
    let before = clip::resident_bytes(v.ptr, len as usize);
    for p in [3u64, 4, 40] {
        // SAFETY: inside the view.
        unsafe { *v.ptr.add((p * PG) as usize) = 1 };
    }
    let after = clip::resident_bytes(v.ptr, len as usize);
    assert!(after >= before + 3 * PG, "touching three pages made them resident ({before} -> {after})");
}

/// A page-aligned request is one `mmap` (no reservation to cut): same bytes, same alignment, one mapping, and
/// the `munmap` on drop takes all of it away.
#[cfg(target_os = "linux")]
#[test]
fn a_page_aligned_view_is_one_mapping_with_the_bytes_of_the_reserved_one() {
    let _serial = crate::test_serial::lock();
    let maps = || std::fs::read_to_string("/proc/self/maps").unwrap().lines().count();
    let len = 32 * PG;
    let b = TestBacking::new(len);
    let seed = map_view(b.0, 0, len, PG).unwrap();
    fill(&seed, 32);
    drop(seed);
    let before = maps();
    for (off, n) in [(0, 32 * PG), (4 * PG, 8 * PG), (31 * PG, PG), (5 * PG, 3 * PG + 17)] {
        let direct = os::map_view_inner(b.0, off, n, PG, true).unwrap();
        let reserved = os::map_view_inner(b.0, off, n, PG, false).unwrap();
        assert_eq!(direct.ptr as u64 % PG, 0);
        assert_ne!(direct.ptr, reserved.ptr);
        // SAFETY: both map `n` bytes.
        let (x, y) = unsafe { (std::slice::from_raw_parts(direct.ptr, n as usize), std::slice::from_raw_parts(reserved.ptr, n as usize)) };
        assert_eq!(x, y, "the same bytes at {off}+{n}");
        assert_eq!(x[0], (off / PG + 1) as u8);
        // A store through one is visible through the other (one page cache).
        // SAFETY: writable shared views.
        unsafe { direct.ptr.write(0xEE) };
        assert_eq!(unsafe { reserved.ptr.read() }, 0xEE);
        unsafe { direct.ptr.write(x[0].wrapping_sub(0xEE).wrapping_add(0xEE)) };
        assert!(maps() <= before + 2, "two views, at most two mappings");
    }
    assert!(maps() <= before, "every view unmapped: nothing left behind (a reservation tail would stay)");
    // An alignment above a page still takes the reservation: the address is a multiple of it.
    let big = os::map_view_inner(b.0, 0, 4 * PG, 16 * PG, true).unwrap();
    assert_eq!(big.ptr as u64 % (16 * PG), 0);
}
