use super::*;

pub(in crate::list) struct TestRangeGuard {
    prev: (u64, u64),
}

impl TestRangeGuard {
    pub(in crate::list) fn new(start: u64, end: u64) -> Self {
        let prev = (RANGE.0.load(Ordering::Relaxed), RANGE.1.load(Ordering::Relaxed));
        RANGE.0.store(start, Ordering::Relaxed);
        RANGE.1.store(end, Ordering::Release);
        Self { prev }
    }
}

impl Drop for TestRangeGuard {
    fn drop(&mut self) {
        RANGE.0.store(self.prev.0, Ordering::Relaxed);
        RANGE.1.store(self.prev.1, Ordering::Release);
    }
}

// Exercise the fallback scan with every slot initially open. The empty-slot
// fast path and its first write are covered by heap_stamp's tests.
impl Heap {
    fn gather(&mut self) -> (Vec<Job>, usize) {
        self.gather_at(std::time::Instant::now())
    }

    pub(super) fn gather_at(&mut self, now: std::time::Instant) -> (Vec<Job>, usize) {
        let (jobs, later, looked) = self.gather_inner(now, false, false);
        assert!(later.is_empty());
        (jobs, looked)
    }

    pub(super) fn gather_split(&mut self, now: std::time::Instant, split: bool) -> (Vec<Job>, Vec<Job>, usize) {
        self.gather_inner(now, split, false)
    }
}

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

/// `bs3`: a buffer descriptor stamped `Done` kept the device address of an
/// import that was retired later (the instance buffer's slot `0xf4700220` held
/// `0x13420000`, a hole in the guard table), because a `Done` slot is looked at
/// again only when its title words change. A retire now reopens exactly the
/// slots stamped from it, and the next publish gives them the new address.
#[test]
fn a_retired_import_gets_its_heap_slots_stamped_again_and_no_others() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    use crate::descriptor::View;
    use crate::resource::{hold_import, retire_imports};
    let mut mem = vec![[0u32; 8]; 4];
    let start = mem.as_mut_ptr() as u64;
    let (buf_a, buf_b) = (vec![0u8; 8192], vec![0u8; 8192]);
    let a = (buf_a.as_ptr() as u64 + 4095) & !4095;
    let b = (buf_b.as_ptr() as u64 + 4095) & !4095;
    hold_import(a, 4096, 0xA1, 0x1000_0000);
    hold_import(b, 4096, 0xB1, 0x2000_0000);
    crate::descriptor::test_record(start, View::Constant(a + 0x40, 256));
    crate::descriptor::test_record(start + 32, View::Constant(b + 0x80, 256));
    RANGE.0.store(start, Ordering::Relaxed);
    RANGE.1.store(start + 4 * 32, Ordering::Relaxed);
    RETRY.lock().clear();
    // SAFETY: slot `i` of `mem`, alive for the test; the stamp writes `+16` through `start`.
    let addr_at = |i: u64| unsafe { ((start + i * 32 + 16) as *const u64).read_unaligned() };

    let mut heap = heap_over(&mem);
    let stamp_all = |heap: &mut Heap| -> Vec<usize> {
        let (jobs, _) = heap.gather();
        for j in &jobs {
            let state = match stamp_slot_with(heap.start + j.i as u64 * 32, Some(j.words)) {
                Stamp::Done => State::Done,
                Stamp::Owed => State::Deferred,
                Stamp::Nothing | Stamp::Retry => State::Open,
            };
            heap.seen[j.i] = (j.words, state);
        }
        jobs.iter().map(|j| j.i).filter(|&i| i < 2).collect()
    };
    assert_eq!(stamp_all(&mut heap), [0, 1]);
    assert_eq!((addr_at(0), addr_at(1)), (0x1000_0040, 0x2000_0080));
    assert!(stamp_all(&mut heap).is_empty(), "stamped slots are left alone");

    // The import behind slot 0 is retired and made again elsewhere.
    assert_eq!(retire_imports(a, a + 4096), 1);
    hold_import(a, 4096, 0xA2, 0x3000_0000);
    // `gather` must not steal URGENT_RETRY out from under synchronous `flush_urgent`.
    assert!(stamp_all(&mut heap).is_empty(), "gather leaves urgent buffer restamps for flush_urgent");
    assert!(heap_stamp::urgent_pending());
    flush_urgent();
    assert!(!heap_stamp::urgent_pending());
    assert_eq!(addr_at(0), 0x3000_0040, "the live import's address");
    assert_eq!(addr_at(1), 0x2000_0080, "the other import's slot is untouched");
    assert!(stamp_all(&mut heap).is_empty());

    retire_imports(a, a + 4096);
    retire_imports(b, b + 4096);
    heap_stamp::clear_urgent();
    RANGE.0.store(0, Ordering::Relaxed);
    RANGE.1.store(0, Ordering::Relaxed);
    RETRY.lock().clear();
}

/// A buffer descriptor stamped while no import covered its buffer holds the
/// title's own pointer (`device_address_of`'s answer then; `bs3` had 38 such
/// slots, refused by the pointer guard). The heap scan keeps it `Done`, so
/// before, it stayed that way after the bytes were imported. Now a physical
/// window (`hold_chunk`) or an import (`hold_import`, the shape of
/// `register_import`) over bytes no import covered reopens exactly those slots,
/// and the next publish stamps the device address.
#[test]
fn a_slot_stamped_with_a_title_pointer_is_stamped_again_once_its_bytes_are_imported() {
    let _serial = crate::test_serial::lock();
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    crate::counters::reset_heap_marks_for_test();
    use crate::descriptor::View;
    use crate::resource::{hold_chunk, hold_import, retire_imports};
    let mut mem = vec![[0u32; 8]; 4];
    let start = mem.as_mut_ptr() as u64;
    let (buf_a, buf_b, buf_c) = (vec![0u8; 8192], vec![0u8; 8192], vec![0u8; 8192]);
    let page = |v: &Vec<u8>| (v.as_ptr() as u64 + 4095) & !4095;
    let (a, b, c) = (page(&buf_a), page(&buf_b), page(&buf_c));
    hold_import(c, 4096, 0xC1, 0x6000_0000);
    crate::descriptor::test_record(start, View::Constant(a + 0x40, 256));
    crate::descriptor::test_record(start + 32, View::Constant(b + 0x80, 256));
    crate::descriptor::test_record(start + 64, View::Constant(c + 0x20, 256));
    RANGE.0.store(start, Ordering::Relaxed);
    RANGE.1.store(start + 4 * 32, Ordering::Relaxed);
    RETRY.lock().clear();
    // SAFETY: slot `i` of `mem`, alive for the test; the stamp writes `+16` through `start`.
    let addr_at = |i: u64| unsafe { ((start + i * 32 + 16) as *const u64).read_unaligned() };
    let mut heap = heap_over(&mem);
    let stamp_all = |heap: &mut Heap| -> Vec<usize> {
        let (jobs, _) = heap.gather();
        for j in &jobs {
            let state = match stamp_slot_with(heap.start + j.i as u64 * 32, Some(j.words)) {
                Stamp::Done => State::Done,
                Stamp::Owed => State::Deferred,
                Stamp::Nothing | Stamp::Retry => State::Open,
            };
            heap.seen[j.i] = (j.words, state);
        }
        jobs.iter().map(|j| j.i).filter(|&i| i < 3).collect()
    };
    assert_eq!(stamp_all(&mut heap), [0, 1, 2]);
    assert_eq!((addr_at(0), addr_at(1)), (a + 0x40, b + 0x80), "no import yet: the title's pointers");
    assert_eq!(addr_at(2), 0x6000_0020);
    assert!(stamp_all(&mut heap).is_empty(), "all three are Done");

    let covered = |n: &str| {
        let mut out = Vec::new();
        crate::list::stamp_index::fields_for_test(&mut out);
        out.iter().find(|(k, _)| k == n).map_or(0, |(_, v)| *v)
    };
    let before = covered("stamp_index.covered");
    // A physical window lands over `a` (nothing was imported there).
    hold_chunk(&crate::phys::Place { va_lo: a, va_hi: a + 4096, buffer: 0xA1, device: 0x7000_0000, into: 0 });
    flush_urgent();
    assert_eq!(addr_at(0), 0x7000_0040, "the window's device address");
    assert_eq!(addr_at(1), b + 0x80, "unimported slot stays untouched");
    // An import of `b` and the page after it (nothing there before either).
    hold_import(b, 8192, 0xB1, 0x8000_0000);
    flush_urgent();
    assert_eq!(addr_at(1), 0x8000_0080);
    assert_eq!(addr_at(2), 0x6000_0020, "a slot of an import that did not move is untouched");
    assert_eq!(covered("stamp_index.covered") - before, 2);
    assert!(stamp_all(&mut heap).is_empty());
    // A moved import (a window re-placed over `c` at another device address)
    // is a retire, not a cover: the slot is stamped again all the same.
    hold_chunk(&crate::phys::Place { va_lo: c, va_hi: c + 4096, buffer: 0xC2, device: 0x6800_0000, into: 0 });
    flush_urgent();
    assert_eq!(addr_at(2), 0x6800_0020);
    assert_eq!(covered("stamp_index.covered") - before, 2);

    for (v, n) in [(a, 4096), (b, 8192), (c, 4096)] {
        retire_imports(v, v + n);
    }
    heap_stamp::clear_urgent();
    RANGE.0.store(0, Ordering::Relaxed);
    RANGE.1.store(0, Ordering::Relaxed);
    RETRY.lock().clear();
}

mod async_publish_tests {
    use super::*;

    #[test]
    fn tile_import_can_read_geometry_during_publication() {
        let _serial = crate::test_serial::lock();
        let held = HEAP.lock();
        assert_eq!(geometry(), (held.start != 0).then_some((held.start, held.count, held.step)));
    }

    #[test]
    fn word_and_needs_publish_stay_lock_free_while_publish_lock_is_held() {
        let _serial = crate::test_serial::lock();
        let held = PUBLISH.lock();
        FAST_DEV_ADDR.store(0xD000_0000, Ordering::Release);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
        FAST_NEXT_SWEEP_MS.store(0, Ordering::Relaxed);

        let done = std::sync::Arc::new(AtomicBool::new(false));
        let done_t = done.clone();
        let handle = std::thread::spawn(move || {
            assert!(!needs_publish(0xD000_0000));
            assert!(needs_publish(0xC000_0000));
            assert_eq!(word(), Some((RESOURCE_HEAP_SLOT, 0xD000_0000)));
            done_t.store(true, Ordering::Release);
        });
        handle.join().unwrap();
        assert!(done.load(Ordering::Acquire));

        test_published(0);
        FAST_NEEDS_WORK.store(false, Ordering::Release);
        drop(held);
    }
}
