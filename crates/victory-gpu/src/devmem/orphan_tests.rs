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
