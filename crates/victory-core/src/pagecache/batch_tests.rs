use std::cell::RefCell;
use std::sync::mpsc;

use super::*;

fn temp() -> File {
    tempfile::tempfile().unwrap()
}

/// Advises everything pending on this thread; the `(offset, len)` of each call.
fn flush(q: &Queue) -> Vec<(u64, u64)> {
    let calls = RefCell::new(Vec::new());
    let batch = Queue::take(&mut q.state.lock());
    q.advise(batch, |_, offset, len| calls.borrow_mut().push((offset, len)));
    calls.into_inner()
}

fn get(counter: &AtomicU64) -> u64 {
    counter.load(Relaxed)
}

#[test]
fn only_one_turns_it_on() {
    assert!(on(Some("1"), false) && on(Some(" 1 "), false));
    assert!(!on(None, false) && !on(Some("0"), false) && !on(Some(""), false));
}

#[cfg(unix)]
#[test]
fn touching_and_overlapping_ranges_merge_and_gaps_stay() {
    let (q, f) = (Queue::default(), temp());
    // 0..30 from three (out of order, one inside another), a gap of one byte, 31..41.
    for (start, len) in [(31, 10), (10, 20), (0, 10), (12, 3)] {
        assert!(q.offer(start, len, || f.try_clone()));
    }
    assert_eq!(flush(&q), [(0, 30), (31, 10)]);
    let s = &q.stats;
    assert_eq!((get(&s.ranges_in), get(&s.bytes_in), get(&s.advises), get(&s.merged)), (4, 43, 2, 2));
    let state = q.state.lock();
    assert_eq!((state.held_ranges, state.held_bytes), (0, 0));
}

#[test]
fn ranges_of_two_files_never_merge() {
    let q = Queue::default();
    assert!(q.offer(0, 10, || Ok(temp())));
    assert!(q.offer(10, 10, || Ok(temp())));
    let mut calls = flush(&q);
    calls.sort_unstable();
    assert_eq!(calls, [(0, 10), (10, 10)]);
}

#[test]
fn a_file_its_reader_closed_is_still_open_at_its_drop() {
    use std::io::{Read as _, Seek as _, Write as _};
    let q = Queue::default();
    let mut f = temp();
    f.write_all(b"pages").unwrap();
    assert!(q.offer(0, 5, || f.try_clone()));
    drop(f);
    let batch = Queue::take(&mut q.state.lock());
    let seen = RefCell::new(String::new());
    q.advise(batch, |mut file, _, _| {
        file.rewind().unwrap();
        file.read_to_string(&mut seen.borrow_mut()).unwrap();
    });
    assert_eq!(seen.into_inner(), "pages");
}

/// No worker runs here, so an offer that waited for room would hang.
#[test]
fn a_full_queue_refuses_without_opening_and_counts_until_the_drops_are_done() {
    let (q, f) = (Queue::default(), temp());
    for i in 0..MAX_RANGES as u64 {
        assert!(q.offer(i * 2, 1, || f.try_clone()));
    }
    let refused = |q: &Queue| !q.offer(0, 7, || panic!("opened a file for a full queue"));
    assert!(refused(&q));
    // Taken but not advised yet: still held.
    let batch = Queue::take(&mut q.state.lock());
    assert!(refused(&q));
    assert_eq!((get(&q.stats.full_skips), get(&q.stats.full_skip_bytes)), (2, 14));
    q.advise(batch, |_, _, _| {});
    assert!(q.offer(0, 7, || f.try_clone()));
}

#[test]
fn bytes_are_bounded_and_one_large_range_goes_alone() {
    let (q, f) = (Queue::default(), temp());
    assert!(q.offer(0, MAX_BYTES + 1, || f.try_clone()));
    assert!(!q.offer(0, 1, || f.try_clone()));
    flush(&q);
    assert!(q.offer(0, MAX_BYTES, || f.try_clone()));
    assert!(!q.offer(0, 1, || f.try_clone()));
    assert_eq!(get(&q.stats.held_max_bytes), MAX_BYTES + 1);
}

#[test]
fn a_failed_open_and_an_empty_range_hold_nothing() {
    let q = Queue::default();
    assert!(!q.offer(0, 9, || Err(io::Error::other("no descriptor"))));
    assert!(!q.offer(0, 0, || Ok(temp())));
    let state = q.state.lock();
    assert_eq!((state.held_ranges, state.held_bytes, state.pending.len()), (0, 0, 0));
    assert_eq!((get(&q.stats.clone_fails), get(&q.stats.ranges_in)), (1, 0));
}

#[test]
fn the_worker_drops_a_lone_range_and_then_the_next() {
    let q: &'static Queue = Box::leak(Box::new(Queue::default()));
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || q.run(move |_, offset, len| tx.send((offset, len)).unwrap()));
    for offset in [0, 100] {
        assert!(q.offer(offset, 10, || Ok(temp())));
        assert_eq!(rx.recv_timeout(Duration::from_secs(20)).unwrap(), (offset, 10));
    }
}

#[test]
fn reclaim_zero_uses_tighter_batch_limits() {
    let normal = BatchLimits::for_mode(false);
    let zero = BatchLimits::for_mode(true);
    assert_eq!((normal.delay, normal.max_bytes, normal.flush_bytes), (DELAY, MAX_BYTES, FLUSH_BYTES));
    assert_eq!((zero.delay, zero.max_bytes, zero.flush_bytes), (DELAY_ZERO, MAX_BYTES_ZERO, FLUSH_BYTES_ZERO));
    assert!(zero.max_bytes < normal.max_bytes && zero.delay < normal.delay);
    let q = Queue::with_limits(zero);
    let f = temp();
    assert!(q.offer(0, MAX_BYTES_ZERO, || f.try_clone()));
    assert!(!q.offer(0, 1, || f.try_clone()), "tighter cap rejects overflow");
    assert_eq!(get(&q.stats.full_skips), 1);
}
