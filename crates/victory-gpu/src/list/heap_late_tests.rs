use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use super::*;
use crate::descriptor::View;
use crate::resource::{hold_import, retire_imports};

const HEAP_DEV: u64 = 0x7200_0000;
const BUF_DEV: u64 = 0x5_0000_0000;
const LONG: Duration = Duration::from_secs(20);

/// A heap of `count` slots and a buffer of 1 MiB the records view; both imported.
struct Setup {
    _mem: Vec<u8>,
    _buf: Vec<u8>,
    start: u64,
    count: u32,
    buf: u64,
    on: bool,
}

fn page(v: &[u8]) -> u64 {
    (v.as_ptr() as u64 + 4095) & !4095
}

impl Setup {
    fn new(count: u32, on: bool) -> Self {
        let bytes = (count as usize * 32).next_multiple_of(4096);
        let (mem, bufv) = (vec![0u8; bytes + 4096], vec![0u8; (1 << 20) + 4096]);
        let (start, buf) = (page(&mem), page(&bufv));
        hold_import(start, bytes as u64, 0xE1, HEAP_DEV);
        hold_import(buf, 1 << 20, 0xE2, BUF_DEV);
        RETRY.lock().clear();
        *HEAP.lock() = Heap::empty(start, count, 32, true);
        *GEOMETRY.write() = Some((start, count, 32));
        RANGE.0.store(start, Ordering::Relaxed);
        RANGE.1.store(start + u64::from(count) * 32, Ordering::Release);
        invalidate_import();
        test_published(0);
        light::reset();
        *LATE.inner.lock() = Inner::default();
        switch(on);
        Setup { _mem: mem, _buf: bufv, start, count, buf, on }
    }

    fn slot(&self, i: usize) -> u64 {
        self.start + i as u64 * 32
    }

    /// The title writes slot `i`: a constant buffer view `n * 256` bytes into the buffer.
    fn write(&self, i: usize, n: u64) {
        crate::descriptor::test_record(self.slot(i), View::Constant(self.buf + n * 256, 256));
        wrote(self.slot(i), 1);
    }

    fn address(&self, i: usize) -> u64 {
        // SAFETY: inside `_mem`, alive as long as `self`; stamps write whole words.
        unsafe { ((self.slot(i) + 16) as *const u64).read_volatile() }
    }

    fn stamped(&self, i: usize, n: u64) -> bool {
        self.address(i) == BUF_DEV + n * 256
    }

    fn bytes(&self) -> Vec<u8> {
        // SAFETY: as above; nobody stamps any more.
        unsafe { std::slice::from_raw_parts(self.start as *const u8, self.count as usize * 32) }.to_vec()
    }

    fn state(&self, i: usize) -> State {
        HEAP.lock().seen[i].1
    }

    /// A publish of the title's thread or of the worker, on a thread of its own.
    fn publish(&self, title: bool) -> std::thread::JoinHandle<(Option<(u32, u64)>, Duration)> {
        let on = self.on;
        std::thread::spawn(move || {
            switch(on);
            let began = Instant::now();
            let got = if title { word() } else { publish_once(false) };
            (got, began.elapsed())
        })
    }

    fn settle(&self) {
        LATE.finish(LATE.mark());
        assert!(LATE.active().is_empty());
        LATE.commit();
    }
}

fn switch(on: bool) {
    TEST_ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    light::TEST_ON.with(|t| t.set(Some(true)));
}

impl Drop for Setup {
    fn drop(&mut self) {
        *TEST_STAMP.lock() = None;
        LATE.finish(LATE.mark());
        *LATE.inner.lock() = Inner::default();
        retire_imports(self.start, self.start + (u64::from(self.count) * 32).next_multiple_of(4096));
        retire_imports(self.buf, self.buf + (1 << 20));
        *HEAP.lock() = Heap::empty(0, 0, 32, false);
        *GEOMETRY.write() = None;
        RANGE.0.store(0, Ordering::Relaxed);
        RANGE.1.store(0, Ordering::Release);
        invalidate_import();
        light::reset();
        test_published(0);
        TEST_ON.store(0, Ordering::Relaxed);
        light::TEST_ON.with(|t| t.set(None));
        DIRTY_PENDING.lock().clear();
        heap_pending::clear_all();
        FAST_NEEDS_WORK.store(false, Ordering::Release);
    }
}

fn soon(what: &str, mut ready: impl FnMut() -> bool) {
    let began = Instant::now();
    while !ready() {
        assert!(began.elapsed() < LONG, "never: {what}");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Stamps of `slot` stop until the gate opens; `met` counts them.
struct Stuck {
    open: Arc<AtomicBool>,
    met: Arc<AtomicUsize>,
}

impl Drop for Stuck {
    fn drop(&mut self) {
        self.open.store(true, Ordering::SeqCst);
    }
}

fn stick(slot: u64) -> Stuck {
    let (open, met) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let (o, m) = (open.clone(), met.clone());
    *TEST_STAMP.lock() = Some(Arc::new(move |s| {
        if s == slot {
            m.fetch_add(1, Ordering::SeqCst);
            while !o.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_micros(200));
            }
        }
    }));
    Stuck { open, met }
}

#[test]
fn a_random_run_leaves_the_same_bytes_and_states_with_the_switch_on_and_off() {
    let _serial = crate::test_serial::lock();
    let mut left = Vec::new();
    for on in [false, true] {
        let s = Setup::new(700, on);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        for i in 0..400 {
            s.write(i, next(4096));
        }
        assert_eq!(s.publish(true).join().unwrap().0, Some((RESOURCE_HEAP_SLOT, HEAP_DEV)));
        for _ in 0..60 {
            for _ in 0..next(40) {
                s.write(next(700) as usize, next(4096));
            }
            assert!(s.publish(false).join().unwrap().0.is_some());
        }
        s.settle();
        let states: Vec<Seen> = HEAP.lock().seen.clone();
        // The views' addresses differ from run to run: the buffer is another allocation. Compare what the stamp left.
        let stamps: Vec<Vec<u8>> = s.bytes().chunks_exact(32).map(|r| r[16..].to_vec()).collect();
        left.push((stamps, states.iter().map(|s| s.1).collect::<Vec<_>>()));
    }
    assert_eq!(left[0].1, left[1].1, "states");
    assert!(left[0].1.iter().filter(|s| **s == State::Done).count() > 400);
    let same = |k: usize| left.iter().map(|l| &l.0[k][..8]).collect::<Vec<_>>();
    for k in 0..700 {
        assert_eq!(same(k)[0], same(k)[1], "the address in slot {k}");
    }
}

#[test]
fn a_stuck_slot_holds_neither_the_publish_nor_the_other_slots() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(64, true);
    assert!(s.publish(true).join().unwrap().0.is_some());
    let stuck = stick(s.slot(5));
    (0..40).for_each(|i| s.write(i, i as u64 + 1));
    let mark = settle::mark();
    let (_, took) = s.publish(false).join().unwrap();
    assert!(took < Duration::from_millis(500), "the publish waited for the stuck slot: {took:?}");
    assert!(mark.settled(), "the writes were taken");
    soon("the others", || (0..40).filter(|&i| i != 5).all(|i| s.stamped(i, i as u64 + 1)));
    soon("only the stuck one is owed", || LATE.active() == [s.slot(5)]);
    LATE.commit();
    assert!((0..40).filter(|&i| i != 5).all(|i| s.state(i) == State::Done));
    assert_eq!((s.stamped(5, 6), s.state(5)), (false, State::Deferred), "its record is the title's own until then");
    // A later write is taken and stamped although slot 5 still sticks.
    s.write(50, 9);
    s.publish(false).join().unwrap();
    soon("the later write", || s.stamped(50, 9));
    stuck.open.store(true, Ordering::SeqCst);
    soon("slot 5", || s.stamped(5, 6));
    s.settle();
    assert_eq!(s.state(5), State::Done);
}

#[test]
fn a_slot_written_again_during_its_stamp_is_stamped_again_by_one_thread() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(64, true);
    assert!(s.publish(true).join().unwrap().0.is_some());
    let stuck = stick(s.slot(3));
    s.write(3, 1);
    s.publish(false).join().unwrap();
    soon("the first stamp", || stuck.met.load(Ordering::SeqCst) == 1);
    for n in [2, 3] {
        s.write(3, n);
        s.publish(false).join().unwrap();
    }
    assert_eq!(stuck.met.load(Ordering::SeqCst), 1, "no second thread is at it");
    assert_eq!(LATE.active().len(), 1);
    stuck.open.store(true, Ordering::SeqCst);
    s.settle();
    assert_eq!(stuck.met.load(Ordering::SeqCst), 2, "once for the first words, once for the last");
    assert!(s.stamped(3, 3));
    assert_eq!(s.state(3), State::Done);
}

#[test]
fn the_first_publish_returns_with_every_slot_stamped_and_side_by_side() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(128, true);
    (0..96).for_each(|i| s.write(i, i as u64));
    *TEST_STAMP.lock() = Some(Arc::new(|_| std::thread::sleep(Duration::from_millis(5))));
    let (got, took) = s.publish(true).join().unwrap();
    assert_eq!(got, Some((RESOURCE_HEAP_SLOT, HEAP_DEV)));
    assert!((0..96).all(|i| s.stamped(i, i as u64)), "the title saw a slot without its stamp");
    assert!(took < Duration::from_millis(96 * 5 * 3 / 4), "one after the other: {took:?}");
}

#[test]
fn the_worker_stamps_ahead_of_the_first_publish_which_still_waits_for_the_rest() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(64, true);
    let stuck = stick(s.slot(7));
    (0..20).for_each(|i| s.write(i, i as u64 + 1));
    assert_eq!(s.publish(false).join().unwrap().0, None);
    soon("the others", || LATE.active() == [s.slot(7)]);
    assert_eq!(FAST_DEV_ADDR.load(Ordering::Acquire), 0, "the title does not get the address from the worker");
    assert!(!light::active());
    // Written after the worker looked: the title's own publish takes it.
    s.write(30, 77);
    let title = s.publish(true);
    std::thread::sleep(Duration::from_millis(100));
    assert!(!title.is_finished(), "slot 7 is not stamped yet");
    stuck.open.store(true, Ordering::SeqCst);
    assert_eq!(title.join().unwrap().0, Some((RESOURCE_HEAP_SLOT, HEAP_DEV)));
    assert!((0..20).all(|i| s.stamped(i, i as u64 + 1)) && s.stamped(30, 77));
    assert!(light::active());
}

#[test]
fn slots_of_a_heap_that_went_away_are_dropped_and_a_result_of_it_is_not_recorded() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(64, true);
    assert!(s.publish(true).join().unwrap().0.is_some());
    // Every thread is at a slot; more are queued.
    let open = Arc::new(AtomicBool::new(false));
    let (o, met) = (open.clone(), Arc::new(AtomicUsize::new(0)));
    let m = met.clone();
    *TEST_STAMP.lock() = Some(Arc::new(move |_| {
        m.fetch_add(1, Ordering::SeqCst);
        while !o.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_micros(200));
        }
    }));
    (0..60).for_each(|i| s.write(i, 1));
    s.publish(false).join().unwrap();
    let at = met.load(Ordering::SeqCst);
    assert!(at < 60);
    retire(s.start, s.count);
    open.store(true, Ordering::SeqCst);
    LATE.finish(LATE.mark());
    soon("nothing owed", || LATE.active().is_empty());
    assert!(met.load(Ordering::SeqCst) <= at + THREADS, "queued slots of the old heap were stamped");
    LATE.commit();
    assert!(LATE.inner.lock().entries.is_empty() && HEAP.lock().seen.is_empty());
}

#[test]
fn writers_beside_the_worker_end_with_every_slot_right() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(1024, true);
    assert!(s.publish(true).join().unwrap().0.is_some());
    // One stamp in 64 is slow.
    let n = AtomicUsize::new(0);
    *TEST_STAMP.lock() = Some(Arc::new(move |_| {
        if n.fetch_add(1, Ordering::Relaxed).is_multiple_of(64) {
            std::thread::sleep(Duration::from_millis(3));
        }
    }));
    let stop = AtomicBool::new(false);
    let longest = Mutex::new(Duration::ZERO);
    std::thread::scope(|t| {
        let writers: Vec<_> = (0..4usize)
            .map(|w| {
                let s = &s;
                t.spawn(move || {
                    // Each its own slots, as the title's threads do.
                    for round in 0..200u64 {
                        for i in (w..1024).step_by(4 * 8) {
                            let i = i + 4 * (round as usize % 8);
                            s.write(i, (round * 7 + i as u64) % 4096);
                        }
                        std::thread::yield_now();
                    }
                })
            })
            .collect();
        t.spawn(|| {
            switch(true);
            while !stop.load(Ordering::Acquire) {
                let began = Instant::now();
                publish_once(false);
                let mut l = longest.lock();
                *l = (*l).max(began.elapsed());
            }
        });
        writers.into_iter().for_each(|w| w.join().unwrap());
        stop.store(true, Ordering::Release);
    });
    s.publish(false).join().unwrap();
    s.settle();
    for i in 0..1024usize {
        let last = 192 + (i as u64 / 4) % 8;
        assert!(s.stamped(i, (last * 7 + i as u64) % 4096), "slot {i} holds {:#x}", s.address(i));
        assert_eq!(s.state(i), State::Done, "slot {i}");
    }
    println!("longest publish {:?}", longest.lock());
}

#[test]
fn a_stamp_that_panics_is_counted_and_owes_nothing() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(64, true);
    assert!(s.publish(true).join().unwrap().0.is_some());
    let bad = s.slot(2);
    *TEST_STAMP.lock() = Some(Arc::new(move |at| assert_ne!(at, bad, "meant to panic")));
    let before = tally::panicked.load(Ordering::Relaxed);
    (0..8).for_each(|i| s.write(i, 1));
    s.publish(false).join().unwrap();
    s.settle();
    assert_eq!(tally::panicked.load(Ordering::Relaxed), before + 1);
    assert!((0..8).filter(|&i| i != 2).all(|i| s.stamped(i, 1)));
    assert_eq!(s.state(2), State::Open, "looked at again");
}

#[test]
fn the_first_publish_waits_for_a_write_made_while_the_worker_stamped_the_slot() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(64, true);
    let stuck = stick(s.slot(7));
    s.write(7, 1);
    s.publish(false).join().unwrap();
    soon("the first stamp", || stuck.met.load(Ordering::SeqCst) == 1);
    s.write(7, 2);
    let (slot, met) = (s.slot(7), Arc::new(AtomicUsize::new(0)));
    let m = met.clone();
    // The second stamp is slow: a publish that waited for the first alone returns before it.
    *TEST_STAMP.lock() = Some(Arc::new(move |at| {
        if at == slot {
            m.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(100));
        }
    }));
    let title = s.publish(true);
    soon("handed over again", || LATE.inner.lock().entries.get(&slot).is_some_and(|e| e.again.is_some()));
    stuck.open.store(true, Ordering::SeqCst);
    assert!(title.join().unwrap().0.is_some());
    assert_eq!(met.load(Ordering::SeqCst), 1);
    assert!(s.stamped(7, 2), "the title got the address before its last write was stamped");
}

#[test]
fn publish_smooth_defaults_off_so_bindless_slots_are_not_left_unstamped() {
    assert!(!parse_enabled(None));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("false")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some("on")));
    assert!(parse_enabled(Some("true")));
}

#[test]
fn a_stuck_slot_from_an_earlier_publish_does_not_burn_budget_on_later_fast_publishes() {
    let _serial = crate::test_serial::lock();
    let s = Setup::new(64, true);
    assert!(s.publish(true).join().unwrap().0.is_some());
    let stuck = stick(s.slot(5));
    s.write(5, 1);
    s.publish(false).join().unwrap();
    soon("slot 5 started", || stuck.met.load(Ordering::SeqCst) == 1);
    let mut fast_total = Duration::ZERO;
    for k in 0..8usize {
        s.write(20 + k, (k + 1) as u64);
        let (got, took) = s.publish(false).join().unwrap();
        assert!(got.is_some());
        fast_total += took;
        soon("fast slot", || s.stamped(20 + k, (k + 1) as u64));
    }
    // Without per-publish range waiting, 8 publishes would each sleep the full 8 ms BUDGET (>= 64 ms).
    assert!(fast_total < BUDGET * 4, "8 fast publishes stalled behind ancient stuck slot: {fast_total:?}");
    stuck.open.store(true, Ordering::SeqCst);
    s.settle();
    assert!(s.stamped(5, 1));
}
