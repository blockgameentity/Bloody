use super::*;

const P: usize = 4096;

/// A mapping of `pages` anonymous pages, all `PROT_NONE`.
fn closed_map(pages: usize) -> u64 {
    // SAFETY: a fresh anonymous mapping of our own.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), pages * P, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    assert_ne!(p, libc::MAP_FAILED);
    p as u64
}

/// Whether the kernel lets a write land in the page at `addr` (a `read(2)` into it: `EFAULT` where it is not
/// writable, never a signal).
fn writable(addr: u64) -> bool {
    let mut fds = [0i32; 2];
    // SAFETY: a pipe of our own, one byte through it, closed below.
    unsafe {
        assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
        assert_eq!(libc::write(fds[1], [1u8].as_ptr().cast(), 1), 1);
        let got = libc::read(fds[0], addr as *mut _, 1);
        libc::close(fds[0]);
        libc::close(fds[1]);
        got == 1
    }
}

fn unmap(addr: u64, pages: usize) {
    // SAFETY: our own mapping (a hole in it is fine).
    unsafe { libc::munmap(addr as *mut _, pages * P) };
}

/// The mechanism: a bare `mprotect` over a range with an unmapped page in the middle stops there (`ENOMEM`) and
/// leaves every page after it closed. This is what `unprotect` used to do after releasing its trap counts.
#[test]
fn a_bare_mprotect_over_a_hole_leaves_the_pages_after_it_closed() {
    let base = closed_map(4);
    unmap(base + P as u64, 1);
    let rw = libc::PROT_READ | libc::PROT_WRITE;
    // SAFETY: protection change of our own mapping.
    let r = unsafe { libc::mprotect(base as *mut _, 4 * P, rw) };
    assert_eq!(r, -1);
    assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::ENOMEM));
    assert!(writable(base), "the page before the hole was opened");
    assert!(!writable(base + 2 * P as u64), "the pages after the hole stayed PROT_NONE: an orphan");
    assert!(!writable(base + 3 * P as u64));
    unmap(base, 4);
}

#[test]
fn open_rw_opens_the_pages_after_a_hole_and_counts_the_fallback() {
    let base = closed_map(5);
    unmap(base + 2 * P as u64, 1);
    let before = PARTIAL_OPENS.load(Relaxed);
    open_rw(base, 5 * P as u64).expect("a hole is not an error: there is nothing to open there");
    for i in [0u64, 1, 3, 4] {
        assert!(writable(base + i * P as u64), "page {i}");
    }
    assert_eq!(PARTIAL_OPENS.load(Relaxed), before + 1);
    assert!(SKIPPED_PAGES.load(Relaxed) >= 1);
    unmap(base, 5);
    // A clean range takes the one-call path.
    let whole = closed_map(3);
    let n = PARTIAL_OPENS.load(Relaxed);
    open_rw(whole, 3 * P as u64).unwrap();
    assert_eq!(PARTIAL_OPENS.load(Relaxed), n);
    assert!((0..3).all(|i| writable(whole + i * P as u64)));
    unmap(whole, 3);
}

#[test]
fn the_verdict_table() {
    // (on, ever, watched)
    assert_eq!(classify(false, true, true), Verdict::Foreign, "off: the title's fault");
    assert_eq!(classify(false, false, true), Verdict::Foreign, "a granule we never closed is the title's own");
    assert_eq!(classify(true, false, false), Verdict::Foreign);
    assert_eq!(classify(true, false, true), Verdict::Foreign);
    assert_eq!(classify(false, true, false), Verdict::Foreign);
    assert_eq!(classify(true, true, false), Verdict::Open, "closed by us, no holder in the bucket: a stray page");
    assert_eq!(classify(true, true, true), Verdict::PassedClosed, "a holder may still want the page: counted, loud");
}

/// The hook's path end to end on a real page: a closed page of a granule we noted, bucket not watched, is opened and
/// the access may be retried; the same page with a counted bucket, or a page of a granule never noted, is not touched.
#[test]
fn recover_opens_only_a_noted_page_of_an_unwatched_bucket() {
    let base = closed_map(16);
    let (noted, other) = (base, base + 8 * P as u64);
    // Not enabled yet: nothing is known, nothing is opened.
    assert!(!recover(noted, false));
    assert!(!ever_closed(noted));
    note_range(noted, P as u64);
    assert!(ever_closed(noted) && ever_closed(noted + 100));
    assert!(MODE.load(Relaxed) == 1);

    // A counted bucket: left alone and counted.
    let passed = PASSED_CLOSED.load(Relaxed);
    assert!(!recover(noted, true));
    assert_eq!(PASSED_CLOSED.load(Relaxed), passed + 1);
    assert!(!writable(noted));

    // An unwatched bucket: opened (the whole 64 KiB granule is "ours", the page that faulted is the one opened).
    let before = RECOVERED.load(Relaxed);
    assert!(recover(noted + 123, false));
    assert!(writable(noted));
    assert_eq!(RECOVERED.load(Relaxed), before + 1);
    assert!(!writable(other), "only the faulting page: the rest of the mapping is untouched");

    // An address in a granule nobody noted (a mapping 4 GiB away): the title's own protection, left alone.
    let far = closed_map(1) + (4 << 30);
    assert!(!ever_closed(far));
    assert!(!recover(far, false));
    unmap(base, 16);
}

#[test]
fn a_page_that_cannot_be_opened_is_reported_not_retried() {
    let base = closed_map(1);
    note_range(base, P as u64);
    unmap(base, 1);
    let failed = RECOVER_FAILED.load(Relaxed);
    assert!(!recover(base, false), "an unmapped page has nothing to open: the fault is real");
    assert_eq!(RECOVER_FAILED.load(Relaxed), failed + 1);
}

/// A shared read-write mapping of `pages` pages of a memfd, each filled with its number + 1.
fn shared_map(pages: usize) -> u64 {
    // SAFETY: a fresh memfd and mapping of our own; the descriptor is not needed once it is mapped.
    unsafe {
        let fd = libc::memfd_create(c"orphan-test".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0 && libc::ftruncate(fd, (pages * P) as i64) == 0);
        let p = libc::mmap(std::ptr::null_mut(), pages * P, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
        assert_ne!(p, libc::MAP_FAILED);
        libc::close(fd);
        for i in 0..pages {
            std::ptr::write_bytes(p.cast::<u8>().add(i * P), i as u8 + 1, P);
        }
        p as u64
    }
}

/// Whether the kernel can read the page at `addr` (a `write(2)` out of it), and the byte there.
fn readable(addr: u64) -> Option<u8> {
    let mut fds = [0i32; 2];
    let mut b = 0u8;
    // SAFETY: a pipe of our own, at most one byte through it, closed below.
    unsafe {
        assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
        let got = libc::write(fds[1], addr as *const _, 1) == 1;
        if got {
            assert_eq!(libc::read(fds[0], (&raw mut b).cast(), 1), 1);
        }
        libc::close(fds[0]);
        libc::close(fds[1]);
        got.then_some(b)
    }
}

/// Reads and writes every byte of the page for real: a marker left behind is a SIGSEGV of the test process.
fn use_page(addr: u64, want: u8) {
    // SAFETY: a page of our own mapping, open as the caller asserted.
    unsafe {
        for o in 0..P {
            let at = (addr as *mut u8).add(o);
            assert_eq!(at.read_volatile(), want, "the marker changed no byte");
            at.write_volatile(want);
        }
    }
}

fn markers() -> bool {
    let on = super::marker::supported();
    if !on {
        eprintln!("skipped: no guard markers on this kernel");
    }
    on
}

/// Why the lift is needed: `mprotect` alone reports success and the page stays closed.
#[test]
fn a_marker_outlives_mprotect() {
    if !markers() {
        return;
    }
    let base = shared_map(2);
    super::marker::install(base, P as u64).unwrap();
    assert!(readable(base).is_none() && !writable(base) && writable(base + P as u64));
    // SAFETY: protection change of our own mapping.
    assert_eq!(unsafe { libc::mprotect(base as *mut _, P, libc::PROT_READ | libc::PROT_WRITE) }, 0);
    assert!(readable(base).is_none(), "a retry of the access would fault for ever");
    super::marker::lift(base, P as u64);
    use_page(base, 1);
    unmap(base, 2);
}

#[test]
fn open_page_and_recover_open_a_guarded_page_for_good() {
    if !markers() {
        return;
    }
    let base = shared_map(32);
    // Closed both ways: a marker over a read-write mapping, and over one that is `PROT_NONE` or `PROT_READ` too.
    for (i, prot) in [libc::PROT_READ | libc::PROT_WRITE, libc::PROT_NONE, libc::PROT_READ].into_iter().enumerate() {
        let page = base + (i * P) as u64;
        super::marker::install(page, P as u64).unwrap();
        // SAFETY: protection change of our own mapping.
        assert_eq!(unsafe { libc::mprotect(page as *mut _, P, prot) }, 0);
        assert!(readable(page).is_none());
        assert!(open_page(page));
        use_page(page, i as u8 + 1);
    }
    // The fault hook's path: a page noted, its bucket not watched.
    let stray = base + 20 * P as u64;
    note_range(stray, P as u64);
    super::marker::install(stray, P as u64).unwrap();
    assert!(recover(stray + 77, false));
    use_page(stray, 21);
    unmap(base, 32);
}

#[test]
fn open_rw_lifts_markers_past_holes_and_in_partial_ranges() {
    if !markers() {
        return;
    }
    let base = shared_map(12);
    let at = |i: u64| base + i * P as u64;
    super::marker::install(base, 12 * P as u64).unwrap();
    // SAFETY: our own mapping: two holes, a `PROT_NONE` page and a read-only one among the guarded.
    unsafe {
        assert_eq!(libc::munmap(at(3) as *mut _, P), 0);
        assert_eq!(libc::munmap(at(7) as *mut _, 2 * P), 0);
        assert_eq!(libc::mprotect(at(5) as *mut _, P, libc::PROT_NONE), 0);
        assert_eq!(libc::mprotect(at(6) as *mut _, P, libc::PROT_READ), 0);
    }
    // A part of the range, ending inside it: the rest stays closed.
    open_rw(at(1), 9 * P as u64).unwrap();
    for i in [1u64, 2, 4, 5, 6, 9] {
        use_page(at(i), i as u8 + 1);
    }
    assert!([0u64, 10, 11].iter().all(|&i| readable(at(i)).is_none()));
    open_rw(base, 12 * P as u64).unwrap();
    for i in [0u64, 10, 11] {
        use_page(at(i), i as u8 + 1);
    }
    unmap(base, 12);
}

/// Lifting is idempotent and stays inside its range.
#[test]
fn lifting_where_there_is_no_marker_or_no_memory_is_harmless() {
    if !markers() {
        return;
    }
    let base = shared_map(3);
    super::marker::install(at_page(base, 1), P as u64).unwrap();
    super::marker::lift(base, 0);
    super::marker::lift(at_page(base, 0), P as u64);
    assert!(readable(at_page(base, 1)).is_none(), "only what was asked for");
    super::marker::lift(base, 3 * P as u64);
    super::marker::lift(base, 3 * P as u64);
    (0..3).for_each(|i| use_page(at_page(base, i), i as u8 + 1));
    unmap(base, 3);
    super::marker::lift(base, 3 * P as u64);
}

fn at_page(base: u64, i: u64) -> u64 {
    base + i * P as u64
}

/// The last holder lets go of the bucket while the fault is being answered: the page is nobody's any more, so the access
/// is made again instead of reaching the title on a count read before.
#[test]
fn a_bucket_released_during_the_answer_is_retried() {
    use crate::devmem::host::TRAP;
    let base = closed_map(1);
    note_range(base, P as u64);
    let trap = TRAP.get_or_init(|| victory_devmem::park::Trap::new().unwrap());
    trap.protected(base);
    let server = std::thread::spawn(move || {
        let mut done = 0;
        while done == 0 {
            done = TRAP.get().unwrap().serve_once(true, |a, _| {
                TRAP.get().unwrap().unprotected(a);
                false
            });
        }
    });
    let retried = crate::devmem::fault_ctx(base + 8, 0, 0, true);
    server.join().unwrap();
    assert!(retried && writable(base));
    unmap(base, 1);
}
