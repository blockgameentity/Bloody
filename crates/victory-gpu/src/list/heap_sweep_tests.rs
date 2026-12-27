use super::super::{Heap, HEAP, Seen, State, heap_stamp::commit};
use super::*;

fn heap_over(mem: &[[u32; 8]]) -> Heap {
    Heap {
        start: mem.as_ptr() as u64,
        count: mem.len() as u32,
        step: 32,
        seen: Vec::new(),
        cursor: 0,
        high_written: 0,
        last_sweep: None,
        dirty: Vec::new(),
        retries: None,
        next_retry_due: None,
        retry_bounds: None,
        rescan: false,
    }
}

#[test]
fn the_sweep_window_is_split_off_and_never_overlaps_announced_ranges() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    let mem = vec![[0u32; 8]; 4000];
    let mut heap = heap_over(&mem);
    heap.high_written = 100;
    // An announced write inside the first sweep window (cursor 0, 1024 descriptors).
    heap.dirty.push((heap.start + 10 * heap.step, 5));
    let (now, later, looked) = heap.gather_split(std::time::Instant::now(), true);
    let now: Vec<usize> = now.iter().map(|j| j.i).collect();
    let later: Vec<usize> = later.iter().map(|j| j.i).collect();
    assert_eq!(now, (10..15).collect::<Vec<_>>(), "the announced write stays with the publish");
    assert!(!later.iter().any(|i| (10..15).contains(i)), "the sweep leaves those to the publish");
    assert_eq!(later.len() + now.len(), looked, "every descriptor looked at is queued once (all Open)");
    assert_eq!(later.len(), 1024 - 5, "the sweep window is the rest of 0..1024");
    // Without the split everything is one list, as before.
    let mut heap = heap_over(&mem);
    heap.dirty.push((heap.start + 10 * heap.step, 5));
    let (jobs, _) = heap.gather_at(std::time::Instant::now());
    assert_eq!(jobs.len(), 1024);
}

#[test]
fn only_views_that_are_not_unordered_access_are_deferrable() {
    let _serial = crate::test_serial::lock();
    let mem = vec![[0u32; 8]; 4];
    let base = mem.as_ptr() as u64;
    crate::descriptor::test_record(base, View::Constant(0x1_0000, 256));
    // Recording a UAV queries its resource memory for dispatch hints.
    let key = crate::resource::test_committed(crate::resource::ResourceDesc::sampled(28, 8, 8)) as usize;
    crate::descriptor::test_record(base + 32, View::Unordered(key, 0, None));
    let constant = crate::descriptor::record_at(base).expect("a record");
    let uav = crate::descriptor::record_at(base + 32).expect("a record");
    assert!(deferrable(constant), "a constant buffer view may be stamped by the worker");
    assert!(!deferrable(uav), "a UAV is stamped before the next submission");
    assert!(!deferrable([0; 3]), "a slot that is no record stays inline");
    crate::descriptor::forget(key);
}

#[test]
fn a_worker_result_never_overwrites_a_slot_a_publish_took_over() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    let mut mem = vec![[0u32; 8]; 4];
    let old = [0x4549_5676u32, 1, 1];
    let new = [0x4549_5676u32, 2, 2];
    mem[1][0..3].copy_from_slice(&new);
    mem[2][0..3].copy_from_slice(&old);
    let start = mem.as_ptr() as u64;
    let mut heap = heap_over(&mem);
    heap.seen = vec![Seen([0; 3], State::Open); 4];
    // Slot 1: deferred for `old`, then the title wrote `new` and a publish stamped it.
    heap.seen[1] = Seen(new, State::Done);
    // Slot 2: deferred for `old`, still carrying it.
    heap.seen[2] = Seen(old, State::Deferred);
    *HEAP.lock() = heap;
    let results = vec![(1, old, State::Done, false), (2, old, State::Done, false)];
    commit(start, 4, 32, results, true);
    let heap = HEAP.lock();
    assert_eq!(heap.seen[1], Seen(new, State::Done), "the publish's newer stamp stands");
    assert_eq!(heap.seen[2].1, State::Done, "the deferred slot is recorded");
    drop(heap);
    *HEAP.lock() = Heap::empty(0, 0, 0, false);
}

#[test]
fn a_full_backlog_hands_the_jobs_back() {
    let _serial = crate::test_serial::lock();
    let jobs: Vec<Job> = (0..MOST_PENDING + 1).map(|i| Job { i, words: [0; 3] }).collect();
    let back = submit(0, 0, 32, jobs).expect_err("more than the backlog holds");
    assert_eq!(back.len(), MOST_PENDING + 1);
    assert!(submit(0, 0, 32, Vec::new()).is_ok(), "nothing to do is not a refusal");
}
