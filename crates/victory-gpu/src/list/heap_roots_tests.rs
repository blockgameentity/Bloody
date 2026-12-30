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
        next_retry_due: None,
        retry_bounds: None,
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
        heap.seen[j.i] = Seen(j.words, state);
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
        heap.seen[j.i] = Seen(j.words, State::Deferred);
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
        heap.seen[j.i] = Seen(j.words, State::Deferred);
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
        heap.seen[j.i] = Seen(j.words, State::Done);
    }
    heap.last_sweep = Some(t0);
    heap.cursor = 0;

    // Schedule bounded retry for slot 4000 (simulating unmapped placed texture).
    heap.seen[4000] = Seen(words, State::Open);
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
        heap.seen[4000] = Seen(words, State::Open);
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
            heap.seen[j.i] = Seen(j.words, state);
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
            heap.seen[j.i] = Seen(j.words, state);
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

    #[test]
    fn wrote_and_start_addr_do_not_block_while_heap_lock_is_held() {
        let _serial = crate::test_serial::lock();
        crate::counters::reset_heap_marks_for_test();
        let mut mem = vec![[0u32; 8]; 8];
        let start = mem.as_ptr() as u64;
        let _guard = TestRangeGuard::new(start, start + 8 * 32);
        let prev_step = STEP.swap(32, Ordering::Relaxed);
        DIRTY_PENDING.lock().clear();
        FAST_NEEDS_WORK.store(false, Ordering::Release);

        let held = HEAP.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let h = std::thread::spawn(move || {
            assert_eq!(start_addr(), start);
            wrote(start + 2 * 32, 2);
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .expect("wrote()/start_addr() must not block on HEAP");
        h.join().unwrap();
        drop(held);

        assert!(FAST_NEEDS_WORK.load(Ordering::Acquire));
        let mut heap = heap_over(&mem);
        let (jobs, _) = heap.gather();
        for j in &jobs {
            heap.seen[j.i] = Seen(j.words, State::Done);
        }
        mem[3][1] = 0x1234;
        wrote(start + 2 * 32, 2);
        let (jobs, _) = heap.gather();
        assert_eq!(jobs.iter().map(|j| j.i).collect::<Vec<_>>(), [3]);

        // Overflowing DIRTY_MOST sets rescan on drain.
        let mut p = DIRTY_PENDING.lock();
        p.clear();
        for i in 0..=DIRTY_MOST {
            p.note_wrote(start, 32, start + (i as u64 * 2) * 32, 1);
        }
        assert!(p.rescan);
        drop(p);
        heap.rescan = false;
        heap.drain_pending();
        assert!(heap.rescan && heap.dirty.is_empty());

        DIRTY_PENDING.lock().clear();
        STEP.store(prev_step, Ordering::Relaxed);
    }
}

/// w144-ab: a publish that is stuck in its stamp phase must not hold the title's threads. The test stands in for
/// the heap-publish thread (`publish_once(false)`), keeps its stamp phase from ending with `STAMP_GATE`, zeroes
/// the address as a retired import does, and asks `word()` from another thread.
mod light_publish_tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    const DEV: u64 = 0x7000_0000;

    struct Setup {
        _mem: Vec<u8>,
        start: u64,
    }

    fn setup() -> Setup {
        let mut mem = vec![0u8; 3 * 4096];
        let start = (mem.as_ptr() as u64 + 4095) & !4095;
        let off = (start - mem.as_ptr() as u64) as usize;
        // Put one VIEW_TAG slot in the heap so `publish_once` enters `stamp_jobs`
        // rather than skipping straight past the stamp phase on the empty-jobs fast path.
        mem[off..off + 4].copy_from_slice(b"vVIE");
        mem[off + 4..off + 8].copy_from_slice(&1u32.to_le_bytes());
        mem[off + 8..off + 12].copy_from_slice(&1u32.to_le_bytes());
        crate::resource::hold_import(start, 4096, 0xE1, DEV);
        {
            let mut heap = HEAP.lock();
            *heap = Heap::empty(start, 4, 32, false);
            heap.seen = vec![Seen([0; 3], State::Open); 4];
        }
        RANGE.0.store(start, Ordering::Relaxed);
        RANGE.1.store(start + 4 * 32, Ordering::Release);
        IMPORTED_START.store(0, Ordering::Release);
        FAST_DEV_ADDR.store(0, Ordering::Release);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
        Setup { _mem: mem, start }
    }

    impl Drop for Setup {
        fn drop(&mut self) {
            crate::resource::retire_imports(self.start, self.start + 4096);
            *HEAP.lock() = Heap::empty(0, 0, 32, false);
            RANGE.0.store(0, Ordering::Relaxed);
            RANGE.1.store(0, Ordering::Relaxed);
            IMPORTED_START.store(0, Ordering::Release);
            light::reset();
            light::TEST_ON.with(|t| t.set(None));
            test_published(0);
        }
    }

    /// Runs `word()` on a thread; `Some(answer)` if it returned within `wait`.
    fn word_within(wait: Duration) -> (Option<Option<(u32, u64)>>, std::thread::JoinHandle<()>) {
        let (tx, rx) = mpsc::channel();
        let on = light::TEST_ON.with(std::cell::Cell::get);
        let h = std::thread::spawn(move || {
            light::TEST_ON.with(|t| t.set(on));
            let _ = tx.send(word());
        });
        (rx.recv_timeout(wait).ok(), h)
    }

    fn worker_in_stamp_phase(on: bool) -> (Setup, parking_lot::MutexGuard<'static, ()>, std::thread::JoinHandle<()>) {
        light::TEST_ON.with(|t| t.set(Some(on)));
        let s = setup();
        light::test_mark(true);
        let gate = super::heap_stamp::STAMP_GATE.lock();
        // The switch is thread-local in tests: the worker stand-in sets it for itself.
        let h = std::thread::spawn(move || {
            light::TEST_ON.with(|t| t.set(Some(on)));
            publish_once(false);
        });
        (s, gate, h)
    }

    #[test]
    fn a_stuck_stamp_phase_does_not_hold_a_title_thread_that_finds_the_address_zero() {
        let _serial = crate::test_serial::lock();
        let (_s, gate, worker) = worker_in_stamp_phase(true);
        // The worker publishes the address after its import and gather, before it stamps.
        let t0 = std::time::Instant::now();
        while FAST_DEV_ADDR.load(Ordering::Acquire) == 0 {
            assert!(t0.elapsed() < Duration::from_secs(5), "the worker never published the address");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(PUBLISH.try_lock().is_some(), "the worker let go of PUBLISH before stamping");
        // An import over the heap is retired: the address is 0 again, the worker is still stamping.
        FAST_DEV_ADDR.store(0, Ordering::Release);
        let (answer, h) = word_within(Duration::from_secs(5));
        assert_eq!(answer, Some(Some((RESOURCE_HEAP_SLOT, DEV))), "word() waited for the stamp phase");
        h.join().unwrap();
        drop(gate);
        worker.join().unwrap();
        assert_eq!(FAST_DEV_ADDR.load(Ordering::Acquire), DEV);
    }

    #[test]
    fn with_the_switch_off_a_title_thread_waits_for_the_whole_publish() {
        let _serial = crate::test_serial::lock();
        let (_s, gate, worker) = worker_in_stamp_phase(false);
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(FAST_DEV_ADDR.load(Ordering::Acquire), 0, "off: the address comes at the end of the publish");
        let (answer, h) = word_within(Duration::from_millis(300));
        assert_eq!(answer, None, "off: word() queues behind the publish, as before");
        drop(gate);
        worker.join().unwrap();
        h.join().unwrap();
        assert_eq!(FAST_DEV_ADDR.load(Ordering::Acquire), DEV);
    }

    /// `cargo nextest run -p victory-gpu bench_word_latency --run-ignored all --no-capture`: how long a title thread
    /// waits for `word()` while a worker publish is stuck 400 ms in its stamp phase and the address is 0.
    #[test]
    #[ignore = "bench"]
    fn bench_word_latency_during_a_stuck_stamp_phase() {
        let _serial = crate::test_serial::lock();
        for on in [false, true] {
            let (_s, gate, worker) = worker_in_stamp_phase(on);
            std::thread::sleep(Duration::from_millis(50));
            FAST_DEV_ADDR.store(0, Ordering::Release);
            let t0 = std::time::Instant::now();
            let (tx, rx) = mpsc::channel();
            let h = std::thread::spawn(move || {
                light::TEST_ON.with(|t| t.set(Some(on)));
                let _ = tx.send(word());
                t0.elapsed()
            });
            std::thread::sleep(Duration::from_millis(400));
            drop(gate);
            let waited = h.join().unwrap();
            assert!(rx.recv().is_ok());
            worker.join().unwrap();
            println!("BENCH heap light publish={on}: word() returned after {waited:?} (stamp phase held 400 ms)");
        }
    }

    #[test]
    fn the_first_publish_stays_serial_and_the_light_path_waits_for_it() {
        let _serial = crate::test_serial::lock();
        light::TEST_ON.with(|t| t.set(Some(true)));
        let _s = setup();
        light::reset();
        assert!(!light::active(), "nothing is light before the first publish stamped the heap");
        // A title thread asking before any publish does the whole publish itself.
        let (answer, h) = word_within(Duration::from_secs(5));
        assert_eq!(answer, Some(Some((RESOURCE_HEAP_SLOT, DEV))));
        h.join().unwrap();
        assert!(light::active());
    }
}

mod wave10_heap_publish_tests {
    use super::*;
    use std::time::Duration;

    const DEV: u64 = 0x7100_0000;

    struct Setup {
        _mem: Vec<u8>,
        start: u64,
    }

    impl Setup {
        fn new(init_done: bool) -> Self {
            let mem = vec![0u8; 3 * 4096];
            let start = (mem.as_ptr() as u64 + 4095) & !4095;
            crate::resource::hold_import(start, 4096, 0xF1, DEV);
            {
                let mut heap = HEAP.lock();
                *heap = Heap::empty(start, 4, 32, false);
                heap.seen = vec![Seen([0; 3], if init_done { State::Done } else { State::Open }); 4];
                heap.last_sweep = Some(std::time::Instant::now());
            }
            RANGE.0.store(start, Ordering::Relaxed);
            RANGE.1.store(start + 4 * 32, Ordering::Release);
            invalidate_import();
            FAST_DEV_ADDR.store(0, Ordering::Release);
            FAST_NEEDS_WORK.store(true, Ordering::Release);
            Self { _mem: mem, start }
        }
    }

    impl Drop for Setup {
        fn drop(&mut self) {
            crate::resource::retire_imports(self.start, self.start + 4096);
            *HEAP.lock() = Heap::empty(0, 0, 32, false);
            RANGE.0.store(0, Ordering::Relaxed);
            RANGE.1.store(0, Ordering::Relaxed);
            invalidate_import();
            test_published(0);
            FAST_NEEDS_WORK.store(false, Ordering::Release);
        }
    }

    #[test]
    fn import_span_runs_outside_heap_lock_and_respects_concurrent_retire() {
        let _serial = crate::test_serial::lock();
        let s = Setup::new(true);

        // 1. Prove `publish_once` does NOT hold `HEAP_LOCK` while importing.
        let gate = IMPORT_GATE.lock();
        let worker = std::thread::spawn(|| publish_once(false));
        let t0 = std::time::Instant::now();
        while PUBLISH.try_lock().is_some() {
            assert!(t0.elapsed() < Duration::from_secs(5), "worker never entered publish_once");
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            HEAP.try_lock().is_some(),
            "HEAP_LOCK must NOT be held while publish_once runs import_span"
        );
        // Retire while import_span is in flight: worker keeps FAST_NEEDS_WORK = true.
        on_import_retired(s.start, s.start + 4096);
        assert_eq!(IMPORTED_START.load(Ordering::Acquire), 0);
        assert!(FAST_NEEDS_WORK.load(Ordering::Acquire));
        drop(gate);
        assert_eq!(worker.join().unwrap(), Some((RESOURCE_HEAP_SLOT, DEV)));

        // 2. Deterministically prove a stale import epoch cannot overwrite `IMPORTED_START = 0`
        // (hold `PUBLISH` so the background `heap-publish` worker cannot re-import before we assert).
        {
            let _pub = PUBLISH.lock();
            invalidate_import();
            let stale_epoch = *IMPORT_EPOCH_LOCK.lock();
            on_import_retired(s.start, s.start + 4096);
            assert!(ensure_imported(s.start, 4, 32, stale_epoch).is_some());
            assert_eq!(
                IMPORTED_START.load(Ordering::Acquire),
                0,
                "stale import must not overwrite concurrent invalidation"
            );
            assert!(
                FAST_NEEDS_WORK.load(Ordering::Acquire),
                "FAST_NEEDS_WORK set by concurrent retire must stay true"
            );
        }

        // 3. Next publish without concurrent retire records IMPORTED_START and IMPORTED_COUNT.
        let got = publish_once(false);
        assert_eq!(got, Some((RESOURCE_HEAP_SLOT, DEV)));
        assert_eq!(IMPORTED_START.load(Ordering::Acquire), s.start);
        assert_eq!(IMPORTED_COUNT.load(Ordering::Acquire), 4);
    }

    #[test]
    fn publish_once_empty_jobs_fast_path_skips_stamp_and_updates_dev_addr() {
        let _serial = crate::test_serial::lock();
        let s = Setup::new(true);
        // Pre-mark imported so publish_once goes straight to gather (0 jobs).
        IMPORTED_COUNT.store(4, Ordering::Relaxed);
        IMPORTED_START.store(s.start, Ordering::Release);
        // Hold STAMP_GATE: if publish_once entered stamp_jobs despite 0 jobs, it would deadlock here.
        let _stamp_gate = heap_stamp::STAMP_GATE.lock();
        let got = publish_once(false);
        assert_eq!(got, Some((RESOURCE_HEAP_SLOT, DEV)));
        assert_eq!(FAST_DEV_ADDR.load(Ordering::Acquire), DEV);
        // Also verify stamp_jobs_into empty input fast path does not touch STAMP_GATE.
        let mut out = vec![(0usize, [0u32; 3], State::Done, false)];
        heap_stamp::stamp_jobs_into(s.start, 32, &[], &mut out);
        assert!(out.is_empty());
    }
}

#[test]
fn parse_timing_overrides_default_and_clamp() {
    assert_eq!(parse_coalesce_ms(None), PUBLISH_COALESCE_MS);
    assert_eq!(parse_coalesce_ms(Some("")), PUBLISH_COALESCE_MS);
    assert_eq!(parse_coalesce_ms(Some("bad")), PUBLISH_COALESCE_MS);
    assert_eq!(parse_coalesce_ms(Some("0")), 0);
    assert_eq!(parse_coalesce_ms(Some(" 8 ")), 8);
    assert_eq!(parse_coalesce_ms(Some("999")), 100);

    let default_sweep = SWEEP_INTERVAL.as_millis() as u64;
    assert_eq!(parse_sweep_ms(None), default_sweep);
    assert_eq!(parse_sweep_ms(Some("")), default_sweep);
    assert_eq!(parse_sweep_ms(Some("bad")), default_sweep);
    assert_eq!(parse_sweep_ms(Some("0")), 1);
    assert_eq!(parse_sweep_ms(Some(" 16 ")), 16);
    assert_eq!(parse_sweep_ms(Some("999")), 250);
}

#[test]
fn pending_future_retry_does_not_block_clean_sweep_skipping_and_due_retry_still_restamps() {
    let _serial = crate::test_serial::lock();
    crate::counters::reset_heap_marks_for_test();
    publish_detile_fast::TEST_ON.with(|c| c.set(Some(true)));
    publish_detile_fast::clear_clean_blocks();
    publish_detile_fast::clear_leftover();

    let mut mem = vec![[0u32; 8]; 5000];
    let words = [0x4549_5676u32, 0xBEEF_0001, 0x0000_0001];
    mem[4000][0..3].copy_from_slice(&words);
    let mut heap = heap_over(&mem);
    let t0 = std::time::Instant::now();
    let (jobs, _) = heap.gather_at(t0);
    for j in &jobs {
        heap.seen[j.i] = Seen(j.words, State::Done);
    }
    heap.last_sweep = Some(t0);
    heap.cursor = 0;
    heap.record_retry(4000, words, t0);
    assert!(heap.retry_bounds.is_some());

    let (_, _, skipped_before) = publish_detile_fast::local_stats();
    // Sweep clean block 0..1024 while retry at slot 4000 is not yet due: marks block clean.
    let (j1, looked1) = heap.gather_at(t0 + sweep_interval());
    assert!(j1.is_empty());
    assert_eq!(looked1, FAST_WINDOW);
    // Rewind cursor to 0 and sweep again within CLEAN_TTL_MS: must skip 0..1024 despite retry_bounds.is_some().
    heap.cursor = 0;
    heap.last_sweep = Some(t0);
    let (j2, looked2) = heap.gather_at(t0 + sweep_interval());
    assert!(j2.is_empty());
    assert_eq!(looked2, 0, "clean block must be skipped even while non-due retry exists");
    let (_, _, skipped_after) = publish_detile_fast::local_stats();
    assert_eq!(skipped_after - skipped_before, FAST_WINDOW as u64);

    // Split-sweep mode must also mark clean blocks even while retry_bounds.is_some().
    heap.cursor = 1024;
    let (j3, later3, looked3) = heap.gather_split(t0 + 2 * sweep_interval(), true);
    assert!(j3.is_empty() && later3.is_empty());
    assert_eq!(looked3, FAST_WINDOW);
    heap.cursor = 1024;
    heap.last_sweep = Some(t0 + sweep_interval());
    let (_, _, looked4) = heap.gather_split(t0 + 2 * sweep_interval(), true);
    assert_eq!(looked4, 0, "split sweep must skip clean block while non-due retry exists");
    let (_, _, skipped_split) = publish_detile_fast::local_stats();
    assert_eq!(skipped_split - skipped_after, FAST_WINDOW as u64);

    // Once RETRY_DELAY elapses, slot 4000 must still be scanned and restamped even if block 3 was clean.
    let now_ms = fast_now_ms();
    publish_detile_fast::mark_sweep_ranges_clean(&[(3072, 4096)], now_ms);
    let (due_jobs, _) = heap.gather_at(t0 + RETRY_DELAY);
    assert_eq!(due_jobs.iter().map(|j| j.i).collect::<Vec<_>>(), [4000]);

    publish_detile_fast::clear_clean_blocks();
    publish_detile_fast::TEST_ON.with(|c| c.set(None));
}
