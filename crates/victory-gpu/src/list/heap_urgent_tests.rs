use super::*;
use std::sync::Barrier;
use std::time::{Duration, Instant};

/// Slot `i` (address `i * 32`) is owed version `want[i]`; a stamp reads it, works, and writes it to `have[i]`.
struct Model {
    want: Vec<AtomicU64>,
    have: Vec<AtomicU64>,
    handed: Mutex<Vec<u64>>,
    refuse: Option<u64>,
    spin: Duration,
}

impl Model {
    fn new(n: usize) -> Self {
        Self {
            want: (0..n).map(|_| AtomicU64::new(0)).collect(),
            have: (0..n).map(|_| AtomicU64::new(0)).collect(),
            handed: Mutex::new(Vec::new()),
            refuse: None,
            spin: Duration::ZERO,
        }
    }

    fn work(&self, slot: u64) {
        let i = (slot / 32) as usize;
        let v = self.want[i].load(Ordering::SeqCst);
        let t = Instant::now();
        while t.elapsed() < self.spin {
            std::hint::spin_loop();
        }
        self.have[i].store(v, Ordering::SeqCst);
    }
}

impl Work for &Model {
    fn stamp(&self, slot: u64) -> bool {
        if self.refuse == Some(slot) {
            return false;
        }
        self.work(slot);
        true
    }

    fn hand_over(&self, slots: &[u64]) {
        self.handed.lock().extend_from_slice(slots);
    }
}

/// A [`Work`] of closures.
struct Fns<S, H>(S, H);

impl<S: Fn(u64) -> bool + Sync, H: Fn(&[u64]) + Sync> Work for Fns<S, H> {
    fn stamp(&self, slot: u64) -> bool {
        self.0(slot)
    }

    fn hand_over(&self, slots: &[u64]) {
        self.1(slots);
    }
}

/// [`Fns`] whose slot `.1` is not ready.
struct NotReady<W>(W, u64);

impl<W: Work> Work for NotReady<W> {
    fn ready(&self, slot: u64) -> bool {
        slot != self.1
    }

    fn stamp(&self, slot: u64) -> bool {
        self.0.stamp(slot)
    }

    fn hand_over(&self, slots: &[u64]) {
        self.0.hand_over(slots);
    }
}

/// Five threads retire slots and flush, as recording threads do: at every return the slots a thread retired before its
/// call hold at least the version it asked for, whoever stamped them.
fn retire_and_flush(help: bool) {
    let u = Urgent::new();
    let mut m = Model::new(64);
    m.spin = Duration::from_nanos(200);
    std::thread::scope(|s| {
        for t in 0..5u64 {
            let (u, m) = (&u, &m);
            s.spawn(move || {
                let mut x = t + 1;
                for _ in 0..3000 {
                    let mut mine = Vec::new();
                    for _ in 0..6 {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let i = (x >> 40) % 64;
                        let v = m.want[i as usize].fetch_add(1, Ordering::SeqCst) + 1;
                        mine.push((i, v));
                    }
                    u.enqueue(mine.iter().map(|&(i, _)| i * 32));
                    u.flush(help, || m);
                    for (i, v) in mine {
                        let have = m.have[i as usize].load(Ordering::SeqCst);
                        assert!(have >= v, "slot {i} holds {have}, retired at {v}");
                    }
                }
            });
        }
    });
    assert!(!u.pending());
    assert!(u.queue.lock().active.is_empty());
}

#[test]
fn no_thread_leaves_before_the_slots_retired_before_its_call_are_stamped() {
    retire_and_flush(true);
}

#[test]
fn the_old_single_flusher_keeps_the_same_rule() {
    retire_and_flush(false);
}

#[test]
fn a_slow_slot_holds_up_neither_the_other_slots_nor_the_rule() {
    let u = Urgent::new();
    let (stuck, release, left) = (AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false));
    let done = AtomicU64::new(0);
    let work = || {
        Fns(
            |slot| {
                if slot == 0 {
                    stuck.store(true, Ordering::SeqCst);
                    while !release.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                }
                done.fetch_add(1, Ordering::SeqCst);
                true
            },
            |_: &[u64]| {},
        )
    };
    u.enqueue((0..100).map(|i| i * 32));
    std::thread::scope(|s| {
        s.spawn(|| u.flush(true, work));
        while !stuck.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        s.spawn(|| {
            u.flush(true, work);
            left.store(true, Ordering::SeqCst);
        });
        // The second thread does all but what the first claimed with slot 0.
        while done.load(Ordering::SeqCst) < 100 - CLAIM as u64 {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        assert!(!left.load(Ordering::SeqCst), "slot 0 is still owed");
        assert!(u.pending(), "a third thread waits as well");
        release.store(true, Ordering::SeqCst);
    });
    assert!(left.load(Ordering::SeqCst));
    assert_eq!(done.load(Ordering::SeqCst), 100, "each slot once");
    assert!(!u.pending());
}

/// A slot another thread is stuck on: a recording thread takes the rest and goes on, a submission's flush still waits for it.
#[test]
fn a_recording_flush_waits_for_no_stuck_slot_and_the_submissions_does() {
    let u = Urgent::new();
    let (stuck, release, left) = (AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false));
    let done = AtomicU64::new(0);
    let work = || {
        Fns(
            |slot| {
                if slot == 0 {
                    stuck.store(true, Ordering::SeqCst);
                    while !release.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                }
                done.fetch_add(1, Ordering::SeqCst);
                true
            },
            |_: &[u64]| {},
        )
    };
    u.enqueue((0..100).map(|i| i * 32));
    std::thread::scope(|s| {
        s.spawn(|| u.flush(true, work));
        while !stuck.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        assert!(u.flush_ready(work), "slot 0 is still owed");
        assert_eq!(done.load(Ordering::SeqCst), 100 - CLAIM as u64, "all but the claim of slot 0");
        s.spawn(|| {
            u.flush(true, work);
            left.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(20));
        assert!(!left.load(Ordering::SeqCst));
        release.store(true, Ordering::SeqCst);
    });
    assert_eq!(done.load(Ordering::SeqCst), 100, "each slot once");
    assert!(!u.pending() && !u.flush_ready(|| Fns(|_| panic!("nothing is owed"), |_: &[u64]| {})));
}

#[test]
fn a_slot_that_would_wait_is_left_unclaimed_for_the_full_flush() {
    let u = Urgent::new();
    let seen = Mutex::new(Vec::new());
    let work = || Fns(|slot| { seen.lock().push(slot); true }, |_: &[u64]| {});
    u.enqueue((0..12).map(|i| i * 32));
    // Slot 5 lies in the second claim: only the first is taken, however often recording comes by.
    for _ in 0..3 {
        assert!(u.flush_ready(|| NotReady(work(), 5 * 32)));
        assert_eq!(*seen.lock(), [0, 32, 64, 96]);
    }
    u.flush(true, work);
    let mut all = seen.lock().clone();
    all.sort_unstable();
    assert_eq!(all, (0..12).map(|i| i * 32).collect::<Vec<u64>>());
    assert!(!u.pending());
}

/// Recording threads retire and pass by, a submitting thread flushes: at each of its returns every slot retired before
/// its call holds the version asked for.
#[test]
fn a_submission_sees_every_slot_retired_before_it_stamped() {
    let u = Urgent::new();
    let mut m = Model::new(64);
    m.spin = Duration::from_nanos(200);
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for t in 0..4u64 {
            let (u, m, stop) = (&u, &m, &stop);
            s.spawn(move || {
                let mut x = t + 1;
                while !stop.load(Ordering::Relaxed) {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let i = (x >> 40) % 64;
                    m.want[i as usize].fetch_add(1, Ordering::SeqCst);
                    u.enqueue(std::iter::once(i * 32));
                    u.flush_ready(|| NotReady(m, 7 * 32));
                }
            });
        }
        let mut x = 99u64;
        for _ in 0..3000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let i = (x >> 40) % 64;
            let v = m.want[i as usize].fetch_add(1, Ordering::SeqCst) + 1;
            u.enqueue(std::iter::once(i * 32));
            u.flush(true, || &m);
            let have = m.have[i as usize].load(Ordering::SeqCst);
            if have < v {
                stop.store(true, Ordering::Relaxed);
                panic!("slot {i} holds {have}, retired at {v}");
            }
        }
        stop.store(true, Ordering::Relaxed);
    });
    u.flush(true, || &m);
    assert!(!u.pending());
}

#[test]
fn refused_slots_are_handed_over_once_before_the_flush_returns() {
    let u = Urgent::new();
    let mut m = Model::new(16);
    m.refuse = Some(5 * 32);
    u.enqueue([3u64, 5, 5, 7, 5].into_iter().map(|i| i * 32));
    u.flush(true, || &m);
    assert_eq!(*m.handed.lock(), [5 * 32]);
    assert!(!u.pending());
}

#[test]
fn a_stamp_that_panics_leaves_its_slots_to_the_publish_and_nobody_waiting() {
    let u = Urgent::new();
    let handed = Mutex::new(Vec::new());
    u.enqueue((0..6).map(|i| i * 32));
    let hit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        u.flush(true, || Fns(|slot| if slot == 32 { panic!("stamp") } else { true }, |s: &[u64]| handed.lock().extend_from_slice(s)));
    }));
    assert!(hit.is_err());
    assert!(!FLUSHING.get(), "the thread may flush again");
    // The claim it died in is accounted for; the unclaimed slots are the next thread's.
    assert!(u.pending());
    u.flush(true, || Fns(|_| true, |s: &[u64]| handed.lock().extend_from_slice(s)));
    assert_eq!(*handed.lock(), [32, 64, 96]);
    assert!(!u.pending());
}

/// Another thread retires a slot during the stamp: the flush does not take it up (nor give it to the publish, its thread
/// would find nothing to wait for), the next flush stamps it.
#[test]
fn slots_other_threads_retire_meanwhile_stay_queued_for_their_own_flush() {
    let u = Urgent::new();
    let seen = Mutex::new(Vec::new());
    u.enqueue(std::iter::once(0));
    u.flush(true, || {
        Fns(
            |slot| {
                seen.lock().push(slot);
                std::thread::scope(|s| {
                    s.spawn(|| u.enqueue(std::iter::once(slot + 32)));
                });
                true
            },
            |_: &[u64]| panic!("another thread's slot went to the publish"),
        )
    });
    assert_eq!(*seen.lock(), [0], "what another thread retired during the call is not owed by it");
    assert!(u.pending());
    u.flush(true, || Fns(|slot| { seen.lock().push(slot); true }, |_: &[u64]| {}));
    assert_eq!(*seen.lock(), [0, 32]);
    assert!(!u.pending());
}

#[test]
fn slots_a_stamp_retires_are_stamped_too_and_an_endless_run_goes_to_the_publish() {
    let u = Urgent::new();
    let seen = Mutex::new(Vec::new());
    let handed = Mutex::new(Vec::new());
    // Slot 0 retires slot 1 (its tile goes home), and asks for a flush inside the stamp: not waited for.
    u.enqueue(std::iter::once(0));
    let nested = || Fns(|_: u64| -> bool { unreachable!() }, |_: &[u64]| {});
    u.flush(true, || {
        Fns(
            |slot| {
                seen.lock().push(slot);
                if slot == 0 {
                    u.enqueue(std::iter::once(32));
                    u.flush(true, nested);
                }
                true
            },
            |s: &[u64]| handed.lock().extend_from_slice(s),
        )
    });
    assert_eq!(*seen.lock(), [0, 32]);
    assert!(handed.lock().is_empty() && !u.pending());

    let n = AtomicU64::new(0);
    u.enqueue(std::iter::once(0));
    u.flush(true, || {
        Fns(
            |slot| {
                n.fetch_add(1, Ordering::SeqCst);
                u.enqueue(std::iter::once(slot + 32));
                true
            },
            |s: &[u64]| {
                assert!(u.pending(), "a thread that comes now waits for the hand-over");
                handed.lock().extend_from_slice(s);
            },
        )
    });
    assert_eq!(n.load(Ordering::SeqCst), ROUNDS as u64);
    assert_eq!(*handed.lock(), [ROUNDS as u64 * 32]);
    assert!(!u.pending());
}

/// A slot a stamp retired is still waited for when another thread has taken it into a batch of its own, and a batch with no
/// such slot is not.
#[test]
fn later_rounds_wait_for_batches_of_stamp_retired_slots_only() {
    let u = Urgent::new();
    u.enqueue(std::iter::once(0));
    let (first, own) = u.take(false);
    assert!(own && first.len() == 1);
    // As a stamp does: retired while the thread is flushing.
    FLUSHING.set(true);
    u.enqueue(std::iter::once(32));
    FLUSHING.set(false);
    let (mixed, own) = u.take(true);
    assert!(own, "the stamp-retired slot is taken");
    assert_eq!(mixed.iter().map(|b| b.slots.to_vec()).collect::<Vec<_>>(), [vec![32]]);
    u.enqueue(std::iter::once(64));
    let (mixed, own) = u.take(true);
    assert!(!own, "a slot no stamp retired stays queued");
    assert_eq!(mixed.len(), 1);
    assert!(u.pending());
    u.flush(true, || Fns(|_| true, |_: &[u64]| {}));
    assert!(!u.pending());
}

#[test]
fn clearing_forgets_queued_slots() {
    let u = Urgent::new();
    u.enqueue(std::iter::once(64));
    u.clear();
    assert!(!u.pending());
    u.flush(true, || Fns(|_| panic!("nothing is queued"), |_: &[u64]| {}));
}

#[test]
fn fast_flush_completes_every_slot_and_defers_contended_stripes() {
    let u = Urgent::new();
    let mut m = Model::new(64);
    m.spin = Duration::from_nanos(200);
    std::thread::scope(|s| {
        for t in 0..5u64 {
            let (u, m) = (&u, &m);
            s.spawn(move || {
                let mut x = t + 1;
                for _ in 0..3000 {
                    let mut mine = Vec::new();
                    for _ in 0..6 {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let i = (x >> 40) % 64;
                        let v = m.want[i as usize].fetch_add(1, Ordering::SeqCst) + 1;
                        mine.push((i, v));
                    }
                    u.enqueue(mine.iter().map(|&(i, _)| i * 32));
                    u.flush_with(true, true, || m);
                    for (i, v) in mine {
                        let have = m.have[i as usize].load(Ordering::SeqCst);
                        assert!(have >= v, "slot {i} holds {have}, retired at {v}");
                    }
                }
            });
        }
    });
    assert!(!u.pending());
    assert!(u.queue.lock().active.is_empty());
}

#[test]
fn fast_flush_deferred_stripe_runs_after_uncontended_slots_and_is_panic_safe() {
    let u = Urgent::new();
    let order = Mutex::new(Vec::new());
    let handed = Mutex::new(Vec::new());
    let ready = AtomicBool::new(false);
    let release = AtomicBool::new(false);
    let batch = Batch::new((0..4).map(|i| i * 32).collect());
    std::thread::scope(|s| {
        s.spawn(|| {
            let _guard = stripe(0).lock();
            ready.store(true, Ordering::SeqCst);
            while !release.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
        });
        while !ready.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let release_ref = &release;
        let order_ref = &order;
        let work = Fns(
            |slot| {
                order_ref.lock().push(slot);
                if slot == 96 {
                    release_ref.store(true, Ordering::SeqCst);
                }
                true
            },
            |s: &[u64]| handed.lock().extend_from_slice(s),
        );
        u.stamp_claim(&batch, &work, 0, 4, true);
    });
    let got = order.into_inner();
    assert_eq!(got.len(), 4);
    assert_eq!(*got.last().unwrap(), 0, "contended slot 0 must be deferred after uncontended slots: {got:?}");
    assert!(handed.lock().is_empty());

    // Panic during deferred slot 0 hands over remaining deferred slot 32.
    let handed2 = Mutex::new(Vec::new());
    let batch2 = Batch::new(vec![0, 32]);
    let hit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ready2 = AtomicBool::new(false);
        let release2 = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let _g0 = stripe(0).lock();
                let _g1 = stripe(32).lock();
                ready2.store(true, Ordering::SeqCst);
                while !release2.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
            });
            while !ready2.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            release2.store(true, Ordering::SeqCst);
            let work = Fns(
                |slot| {
                    if slot == 0 {
                        panic!("deferred boom");
                    }
                    true
                },
                |s: &[u64]| handed2.lock().extend_from_slice(s),
            );
            u.stamp_claim(&batch2, &work, 0, 2, true);
        });
    }));
    assert!(hit.is_err());
    let mut h = handed2.into_inner();
    h.sort_unstable();
    assert!(h.contains(&32), "un-stamped deferred slot 32 must be handed over: {h:?}");
}

/// Time a thread spends in a flush: five threads, a batch of 200 slots of 300 ns, one of them 2 ms (a tile that goes home).
///
/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_urgent_flush --no-capture`
#[test]
#[ignore = "bench"]
fn bench_urgent_flush() {
    const THREADS: usize = 5;
    const ROUNDS: usize = 300;
    for (name, slow, n) in [("200 slots", None, 200u64), ("200 slots, one 2 ms", Some(Duration::from_millis(2)), 200), ("4 slots", None, 4)] {
        // Alone, together, together without waiting (thread 0 is then the publish worker or the submission: it does wait).
        for (help, ready) in [(false, false), (true, false), (true, true), (false, false), (true, false), (true, true)] {
            let u = Urgent::new();
            let barrier = Barrier::new(THREADS);
            let spin = |d: Duration| {
                let t = Instant::now();
                while t.elapsed() < d {
                    std::hint::spin_loop();
                }
            };
            let mut all: Vec<f64> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..THREADS)
                    .map(|t| {
                        let (u, barrier) = (&u, &barrier);
                        s.spawn(move || {
                            let mut took = Vec::new();
                            for _ in 0..ROUNDS {
                                barrier.wait();
                                if t == 0 {
                                    u.enqueue((0..n).map(|i| i * 32));
                                }
                                barrier.wait();
                                let at = Instant::now();
                                let work = || {
                                    let stamp = |slot| {
                                        spin(if slot == 0 { slow.unwrap_or(Duration::from_nanos(300)) } else { Duration::from_nanos(300) });
                                        true
                                    };
                                    NotReady(Fns(stamp, |_: &[u64]| {}), if slow.is_some() { 0 } else { u64::MAX })
                                };
                                if ready && t != 0 {
                                    u.flush_ready(work);
                                } else {
                                    u.flush(help, work);
                                }
                                if t != 0 {
                                    took.push(at.elapsed().as_secs_f64() * 1e6);
                                }
                            }
                            took
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            all.sort_by(f64::total_cmp);
            let mean = all.iter().sum::<f64>() / all.len() as f64;
            println!("{name:<22} help={help:<5} ready={ready:<5} mean {mean:8.1} us  p50 {:8.1}  p99 {:8.1}", all[all.len() / 2], all[all.len() * 99 / 100]);
        }
    }
    let u = Urgent::new();
    let t = Instant::now();
    for _ in 0..10_000_000 {
        std::hint::black_box(&u).flush(true, || Fns(|_| true, |_: &[u64]| {}));
    }
    println!("nothing queued: {:.2} ns", t.elapsed().as_secs_f64() * 1e9 / 1e7);
}
