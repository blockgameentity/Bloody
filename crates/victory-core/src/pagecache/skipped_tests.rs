use super::*;
use std::io::Write as _;

fn drained(book: &Book) -> Vec<(u64, u64)> {
    let calls = Mutex::new(Vec::new());
    book.drain(|_, at, len| calls.lock().push((at, len)), Duration::ZERO);
    let mut calls = calls.into_inner();
    calls.sort_unstable();
    calls
}

#[test]
fn skipped_ranges_come_out_once_each_and_never_a_gap() {
    let book = Book::default();
    let file = tempfile::tempfile().unwrap();
    // Forwards, read again, overlapping, and apart; through another descriptor of the same file too.
    let same = file.try_clone().unwrap();
    for (f, at, len) in [(&file, 0, 100), (&file, 100, 50), (&same, 0, 100), (&file, 400, 10), (&same, 405, 20), (&file, 7, 0)] {
        book.note(f, at, len);
    }
    book.note(&file, u64::MAX, 2);
    assert_eq!(book.state.lock().files.len(), 1, "one open file a pack");
    assert_eq!(drained(&book), [(0, 150), (400, 25)]);
    assert_eq!(book.dropped.load(Relaxed), 175);
    assert_eq!(drained(&book), [], "and only once");
    assert_eq!(book.drains.load(Relaxed), 1, "an empty book is no drain");
}

#[test]
fn a_long_range_goes_in_steps() {
    let book = Book::default();
    let file = tempfile::tempfile().unwrap();
    book.note(&file, 5, STEP * 2 + 1);
    assert_eq!(drained(&book), [(5, STEP), (5 + STEP, STEP), (5 + 2 * STEP, 1)]);
}

#[test]
fn a_full_book_joins_first_and_then_refuses() {
    let book = Book::default();
    let file = tempfile::tempfile().unwrap();
    // Backwards: each touches the one before but none extends the last, so only the join makes room.
    for i in (0..8).rev() {
        book.note_up_to(&file, i * 10, 10, 8);
    }
    book.note_up_to(&file, 1000, 10, 8);
    assert_eq!(book.refused.load(Relaxed), 0);
    assert_eq!(book.state.lock().ranges, 2);
    // Apart: nothing to join.
    for i in 0..8 {
        book.note_up_to(&file, 2000 + i * 100, 10, 8);
    }
    assert_eq!(book.refused.load(Relaxed), 20);
    assert_eq!(book.state.lock().ranges, 8);
    let noted = book.noted.load(Relaxed);
    assert_eq!(drained(&book).iter().map(|r| r.1).sum::<u64>(), noted);
}

/// Pages of `file` in the page cache.
#[cfg(target_os = "linux")]
fn cached_pages(file: &File, len: usize) -> usize {
    use std::os::fd::AsRawFd as _;
    // SAFETY: a read-only mapping of an open file, looked at with `mincore` and never read, then unmapped.
    unsafe {
        let at = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), 0);
        assert_ne!(at, libc::MAP_FAILED);
        let mut seen = vec![0u8; len.div_ceil(4096)];
        assert_eq!(libc::mincore(at, len, seen.as_mut_ptr()), 0);
        libc::munmap(at, len);
        seen.iter().filter(|&&p| p & 1 != 0).count()
    }
}

/// The point of it: after a drain the pages that were read are out of the page cache, the others are not touched.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn a_drain_takes_the_read_pages_out_of_the_cache() {
    const LEN: usize = 8 << 20;
    // Not in the temporary directory: that may be a tmpfs, whose pages are the file.
    let mut file = tempfile::tempfile_in(env!("CARGO_MANIFEST_DIR")).unwrap();
    file.write_all(&vec![0x5a; LEN]).unwrap();
    file.sync_all().unwrap();
    let before = cached_pages(&file, LEN);
    assert!(before >= 2000, "{before} of 2048 pages cached after the write");
    let book = Book::default();
    for i in 0..16 {
        book.note(&file, i * (256 << 10), 256 << 10);
    }
    book.drain(super::super::drop_range, Duration::ZERO);
    let after = cached_pages(&file, LEN);
    assert!((900..=1100).contains(&after), "half was read and dropped, {after} pages are left");
}

#[test]
fn cap_bytes_v2_triggers_drain_before_pressure() {
    let book = Book::default();
    let file = tempfile::tempfile().unwrap();
    assert_eq!(book.should_drain(false, Some(100)), (false, false), "empty book never drains");
    book.note(&file, 0, 60);
    assert_eq!(book.should_drain(false, None), (false, false), "no cap when switch is off");
    assert_eq!(book.should_drain(false, Some(100)), (false, false), "below cap stays cached");
    assert_eq!(book.should_drain(true, Some(100)), (true, false), "memory pressure always drains");
    book.note(&file, 60, 40);
    assert_eq!(book.should_drain(false, Some(100)), (true, true), "at cap drains proactively");
}

#[test]
fn reclaim_zero_tightens_policy_and_wakes_immediately_at_cap() {
    let default = BookPolicy::for_mode(true, false);
    let zero = BookPolicy::for_mode(true, true);
    assert_eq!(default.cap_bytes, Some(CAP_BYTES_V2));
    assert_eq!(zero.cap_bytes, Some(CAP_BYTES_ZERO));
    assert!(zero.cap_bytes.unwrap() < default.cap_bytes.unwrap());
    assert!(zero.look < default.look && zero.step < default.step && zero.proactive_reclaim);

    let book = Book::default();
    book.cap_wake_bytes.store(128, Relaxed);
    let file = tempfile::tempfile().unwrap();
    book.note(&file, 0, 64);
    assert_eq!(book.cap_wakes.load(Relaxed), 0);
    book.note(&file, 64, 64);
    assert_eq!(book.cap_wakes.load(Relaxed), 1, "crossing cap wakes worker immediately");

    // Step size under reclaim_zero splits long ranges into 32 MiB chunks.
    let calls = Mutex::new(Vec::new());
    book.note(&file, 0, STEP_ZERO * 2 + 7);
    book.drain_step(|_, at, len| calls.lock().push((at, len)), STEP_ZERO, Duration::ZERO);
    let mut calls = calls.into_inner();
    calls.sort_unstable();
    assert_eq!(calls, [(0, STEP_ZERO), (STEP_ZERO, STEP_ZERO), (STEP_ZERO * 2, 7)]);
}
