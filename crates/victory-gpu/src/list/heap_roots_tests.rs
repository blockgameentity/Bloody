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
        rescan: true,
    }
}

#[test]
fn gather_queues_new_and_changed_descriptors_only() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    let mem = vec![[0u32; 8]; 8];
    let mut heap = heap_over(&mem);
    let (jobs, looked) = heap.gather();
    assert_eq!((looked, jobs.len()), (8, 8), "a first scan queues every slot");
    // 2 was stamped, 5 got the stand-in and is owed an image, the rest hold nothing.
    for j in &jobs {
        let state = match j.i {
            2 => State::Done,
            5 => State::Deferred,
            _ => State::Open,
        };
        heap.seen[j.i] = (j.words, state);
    }
    heap.dirty.push((heap.start, 8));
    let (jobs, _) = heap.gather();
    let again: Vec<usize> = jobs.iter().map(|j| j.i).collect();
    assert!(!again.contains(&2) && !again.contains(&5), "stamped and owed ones are left alone: {again:?}");
    assert_eq!(again.len(), 6, "the empty slots are tried again");
}

#[test]
fn a_scan_reports_the_highest_descriptor_that_holds_anything() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    let mut mem = vec![[0u32; 8]; 16];
    mem[9][1] = 7;
    mem[3][0] = 1;
    let mut heap = heap_over(&mem);
    let _ = heap.gather();
    let fields = crate::counters::fields();
    let high = fields.iter().find(|(n, _)| n == "heap.nonzero_high").map(|(_, v)| *v);
    assert_eq!(high, Some(10), "index 9 is the last one set, so ten descriptors reach it");
}

#[test]
fn a_rewritten_descriptor_is_queued_again() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    let mut mem = vec![[0u32; 8]; 4];
    let mut heap = heap_over(&mem);
    let (jobs, _) = heap.gather();
    for j in &jobs {
        heap.seen[j.i] = (j.words, State::Deferred);
    }
    mem[1][1] = 9;
    heap.dirty.push((heap.start, 4));
    let (jobs, _) = heap.gather();
    assert_eq!(jobs.iter().map(|j| j.i).collect::<Vec<_>>(), [1]);
}

#[test]
fn a_descriptor_whose_texture_was_not_made_is_looked_at_again() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    let mem = vec![[0u32; 8]; 4];
    let mut heap = heap_over(&mem);
    let (jobs, _) = heap.gather();
    for j in &jobs {
        heap.seen[j.i] = (j.words, State::Deferred);
    }
    heap.dirty.clear();
    let slot2 = heap.start + 2 * heap.step;
    let reopened = heap.reopen(vec![slot2, heap.start - 32, heap.start + 99 * heap.step], 4);
    assert_eq!(reopened, [2]);
    let (jobs, _) = heap.gather();
    assert_eq!(jobs.iter().map(|j| j.i).collect::<Vec<_>>(), [2], "only the slot given back, others outside the heap ignored");
}

#[test]
fn bounded_retry_revisits_slot_on_delay_and_stops_after_max_retries() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    // Large heap where slot 4000 is far outside the initial FAST_WINDOW (1024).
    let mut mem = vec![[0u32; 8]; 5000];
    let words = [0x4549_5676u32, 0xAAAA_0001, 0x0000_0001];
    mem[4000][0..3].copy_from_slice(&words);
    let mut heap = heap_over(&mem);
    let t0 = std::time::Instant::now();
    let (jobs, _) = heap.gather_at(t0);
    for j in &jobs {
        heap.seen[j.i] = (j.words, State::Done);
    }
    heap.last_sweep = Some(t0);
    heap.cursor = 0;

    // Schedule bounded retry for slot 4000 (simulating unmapped placed texture).
    heap.seen[4000] = (words, State::Open);
    heap.record_retry(4000, words, t0);

    // Before RETRY_DELAY, slot 4000 is NOT revisited (no tight spin).
    let (early, _) = heap.gather_at(t0);
    assert!(early.is_empty(), "must wait for RETRY_DELAY, got {} jobs", early.len());

    // At t0 + RETRY_DELAY, slot 4000 IS revisited despite cursor being at 0.
    let mut t = t0;
    for attempt in 1..=MAX_RETRIES {
        t += RETRY_DELAY;
        heap.last_sweep = Some(t);
        let (due, _) = heap.gather_at(t);
        let ids: Vec<usize> = due.iter().map(|j| j.i).collect();
        assert_eq!(ids, [4000], "attempt {attempt} should revisit slot 4000");
        heap.seen[4000] = (words, State::Open);
        heap.record_retry(4000, words, t);
    }

    // After MAX_RETRIES consecutive failures for the same words, fast retry stops.
    assert!(
        heap.retries.as_ref().is_none_or(|m| !m.contains_key(&4000)),
        "retry entry must be dropped once MAX_RETRIES is reached"
    );
    t += RETRY_DELAY;
    heap.last_sweep = Some(t);
    let (after_cap, _) = heap.gather_at(t);
    assert!(after_cap.is_empty(), "permanently unmapped slot must stop spinning");

    // Rewriting the slot with new words gets a fresh retry budget.
    let new_words = [0x4549_5676u32, 0xAAAA_0002, 0x0000_0002];
    mem[4000][0..3].copy_from_slice(&new_words);
    heap.record_retry(4000, new_words, t);
    t += RETRY_DELAY;
    heap.last_sweep = Some(t);
    let (fresh, _) = heap.gather_at(t);
    assert_eq!(fresh.iter().map(|j| j.i).collect::<Vec<_>>(), [4000]);
}

#[test]
fn retiring_matching_heap_clears_range_and_resets_state() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    let mem = vec![[0u32; 8]; 4];
    let start = mem.as_ptr() as u64;
    {
        let mut heap = HEAP.lock();
        *heap = heap_over(&mem);
        RANGE.0.store(start, Ordering::Relaxed);
        RANGE.1.store(start + 4 * 32, Ordering::Relaxed);
    }
    retire(start, 99);
    assert_eq!(RANGE.0.load(Ordering::Relaxed), start, "mismatched count stays");
    retire(start, 4);
    assert_eq!(RANGE.0.load(Ordering::Relaxed), 0);
    assert_eq!(RANGE.1.load(Ordering::Relaxed), 0);
    assert_eq!(HEAP.lock().start, 0);
}
