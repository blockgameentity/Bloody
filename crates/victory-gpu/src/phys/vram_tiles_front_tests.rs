use std::time::{Duration, Instant};

use super::super::{Asked, Queue, pages};
use super::{Front, ns};
use victory_devmem::GRANULE as P;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// One thread's way of asking: `Front` first (`table` on or off), the queue when no entry holds the request.
struct Asker {
    front: Front,
    table: bool,
    /// How often the queue was asked.
    locks: u64,
}

impl Asker {
    fn new(table: bool) -> Self {
        Asker { front: Front::new(), table, locks: 0 }
    }

    /// `Ok(asked)` from the queue, or `Err(())` for a request the front skipped.
    fn request(&mut self, q: &mut Queue, address: u64, span: u64, epoch: u64, now: Instant) -> Result<Asked, ()> {
        let (lo, hi) = pages(address, span);
        let held = self.front.until(lo, hi, epoch);
        if held != 0 && ns(now) < held {
            return Err(());
        }
        self.locks += 1;
        let (asked, quiet) = q.push_quiet(address, span, now);
        if !asked.dropped {
            self.front.remember(lo, hi, epoch, ns(quiet), self.table);
        }
        Ok(asked)
    }
}

/// What the worker does with the queue between requests.
fn work(q: &mut Queue, rng: &mut Rng, now: Instant) {
    let batch = q.take();
    // Some walks promote something, most do not.
    let fruitless: Vec<bool> = batch.iter().map(|_| rng.below(4) != 0).collect();
    q.finish_with(&batch, &fruitless, now, Duration::from_secs(8));
}

fn same(a: &Queue, b: &Queue) -> bool {
    a.pending == b.pending && a.held == b.held && a.strikes == b.strikes
}

#[test]
fn skipped_requests_leave_the_queue_as_the_asks_would() {
    let base = Instant::now();
    for seed in [0x9e37_79b9_7f4a_7c15u64, 0x1234_5678_9abc_def1, 77, 4242, 9001] {
        for table in [true, false] {
            let mut rng = Rng(seed);
            let (mut reference, mut with_front) = (Queue::default(), Queue::default());
            let mut asker = Asker::new(table);
            let (mut now, mut epoch, mut skipped) = (base, 1u64, 0u64);
            for step in 0..6000 {
                now += Duration::from_millis(match rng.below(60) {
                    0 => 2500,
                    1..=3 => 300,
                    _ => rng.below(8),
                });
                match rng.below(12) {
                    0 => {
                        // The worker takes what is pending, in both.
                        work(&mut reference, &mut Rng(seed ^ step), now);
                        work(&mut with_front, &mut Rng(seed ^ step), now);
                    }
                    1 if rng.below(8) == 0 => epoch += 1,
                    _ => {
                        // Constant-buffer-sized asks, a few big ones, over a few hundred pages; shifted by a seam now and then.
                        let page = 0x1_0000_0000 + rng.below(600) * P;
                        let (address, span) = match rng.below(10) {
                            0 => (page + rng.below(P), 3 * P + rng.below(P)),
                            1 => (page, 1 + rng.below(8 * P)),
                            _ => (page + rng.below(P), 1 + rng.below(512)),
                        };
                        let want = reference.push_quiet(address, span, now).0;
                        match asker.request(&mut with_front, address, span, epoch, now) {
                            Ok(asked) => assert_eq!(asked, want, "step {step}, seed {seed:#x}"),
                            Err(()) => {
                                skipped += 1;
                                assert_eq!(want, Asked::default(), "step {step}, seed {seed:#x} (table {table}): a skipped request would have queued something");
                            }
                        }
                    }
                }
                assert!(same(&reference, &with_front), "step {step}, seed {seed:#x} (table {table}): the queues differ");
            }
            assert!(skipped > 200, "the front must skip requests ({skipped})");
        }
    }
}

/// A thread cycling over more pages than the old ring held: how often it asks the queue.
fn locks_of_a_cycle(table: bool, pages_cycled: u64, rounds: u64) -> u64 {
    let (mut q, base) = (Queue::default(), Instant::now());
    let mut asker = Asker::new(table);
    let mut now = base;
    for r in 0..rounds {
        for i in 0..pages_cycled {
            now += Duration::from_micros(20);
            let _ = asker.request(&mut q, 0x1_0000_0000 + i * P + 0x100, 256, 1, now);
        }
        // The worker walks what was queued once, early.
        if r == 0 {
            work(&mut q, &mut Rng(1), now);
        }
    }
    asker.locks
}

#[test]
fn a_cycle_over_hundreds_of_pages_asks_the_queue_once_per_page() {
    let (pages_cycled, rounds) = (700, 50);
    let old = locks_of_a_cycle(false, pages_cycled, rounds);
    let new = locks_of_a_cycle(true, pages_cycled, rounds);
    println!("promotion requests of a {pages_cycled}-page cycle, {rounds} rounds: queue asked {old} times by the 64-entry ring, {new} by the table");
    assert!(old >= pages_cycled * rounds / 2, "a FIFO of 64 never holds a cycle of {pages_cycled} ({old})");
    assert!(new <= pages_cycled + pages_cycled / 4, "the table holds the cycle ({new})");
}

#[test]
fn an_entry_holds_its_bytes_under_its_epoch_only() {
    let mut f = Front::new();
    let until = ns(Instant::now()) + 5_000_000_000;
    f.remember(10 * P, 12 * P, 3, until, true);
    assert_eq!(f.until(10 * P, 11 * P, 3), until);
    assert_eq!(f.until(10 * P, 12 * P, 3), until);
    assert_eq!(f.until(10 * P, 13 * P, 3), 0, "past the entry's end");
    assert_eq!(f.until(9 * P, 11 * P, 3), 0, "before the entry's start");
    assert_eq!(f.until(10 * P, 11 * P, 4), 0, "another tile map epoch");
    // The ring alone (the table off) answers the same.
    let mut g = Front::new();
    g.remember(10 * P, 12 * P, 3, until, false);
    assert_eq!(g.until(11 * P, 12 * P, 3), until);
    assert_eq!(g.until(11 * P, 12 * P, 4), 0);
}

/// `VICTORY_PROMOTE_FRONT_KEEP`: remaps do not move the epoch, a lifted backoff and a refused give-back do. The queue ends up as
/// if every request had asked it, step by step.
#[test]
fn entries_that_outlive_a_remap_leave_the_queue_as_the_asks_would() {
    let base = Instant::now();
    for seed in [0x9e37_79b9_7f4a_7c15u64, 0x1234_5678_9abc_def1, 77, 4242, 9001] {
        let mut rng = Rng(seed);
        let (mut reference, mut kept) = (Queue::default(), Queue::default());
        let mut askers = [Asker::new(true), Asker::new(true), Asker::new(false)];
        let (mut now, mut epoch, mut skipped, mut lifts) = (base, 1u64, 0u64, 0u64);
        for step in 0..12_000u64 {
            now += Duration::from_millis(match rng.below(60) {
                0 => 2500,
                1..=3 => 300,
                _ => rng.below(8),
            });
            match rng.below(24) {
                0 | 1 => {
                    work(&mut reference, &mut Rng(seed ^ step), now);
                    work(&mut kept, &mut Rng(seed ^ step), now);
                }
                2 => {
                    // An overdue drain: half of the batch was not walked.
                    let refused = [&mut reference, &mut kept].map(|q| {
                        let batch = q.take();
                        let (walked, rest) = batch.split_at(batch.len() / 2);
                        q.finish_with(walked, &vec![true; walked.len()], now, Duration::from_secs(8));
                        q.give_back(rest)
                    });
                    epoch += u64::from(refused[1] != 0);
                }
                3 if rng.below(8) == 0 => {
                    assert_eq!(reference.lift_backoff(now), {
                        let lifted = kept.lift_backoff(now);
                        epoch += u64::from(lifted != 0);
                        lifts += lifted;
                        lifted
                    });
                }
                _ => {
                    let page = 0x1_0000_0000 + rng.below(300) * P;
                    let (address, span) = match rng.below(10) {
                        0 => (page + rng.below(P), 3 * P + rng.below(P)),
                        1 => (page, 1 + rng.below(8 * P)),
                        _ => (page + rng.below(P), 1 + rng.below(512)),
                    };
                    let want = reference.push_quiet(address, span, now).0;
                    let who = &mut askers[rng.below(3) as usize];
                    match who.request(&mut kept, address, span, epoch, now) {
                        Ok(asked) => assert_eq!(asked, want, "step {step}, seed {seed:#x}"),
                        Err(()) => {
                            skipped += 1;
                            assert_eq!(want, Asked::default(), "step {step}, seed {seed:#x}: a skipped request would have queued something");
                        }
                    }
                }
            }
            assert!(same(&reference, &kept), "step {step}, seed {seed:#x}: the queues differ");
        }
        assert!(skipped > 200 && lifts > 100, "skipped {skipped}, lifted {lifts}");
    }
}

#[test]
fn a_remap_moves_the_epoch_only_without_the_switch() {
    use super::{Live, answers_shortened, epoch, live};
    let tile_map = super::super::super::fast::bump_skip_epoch;
    live::set(Live::PromoteFrontKeep, Some(0));
    let old = epoch();
    tile_map();
    assert_ne!(epoch(), old);
    live::set(Live::PromoteFrontKeep, Some(1));
    let kept = epoch();
    tile_map();
    assert_eq!(answers_shortened(0), 0);
    assert_eq!(epoch(), kept);
    assert_ne!(kept & super::KEPT, old & super::KEPT, "entries of the two ways are never mixed");
    assert_eq!(answers_shortened(3), 3);
    assert_ne!(epoch(), kept);
    live::set(Live::PromoteFrontKeep, None);
}

/// Five stamping threads over 700 pages each, one of which the others share, with a remap every 330 us (w406: ~430k in ~140 s).
#[test]
#[ignore = "bench: prints timings"]
fn bench_front_keep() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    let run = |keep: bool| {
        let queue = parking_lot::Mutex::new(Queue::default());
        let (epoch, stop) = (AtomicU64::new(1), AtomicBool::new(false));
        let mut out = (0u64, 0u64, 0u64);
        std::thread::scope(|s| {
            let threads: Vec<_> = (0..5u64)
                .map(|t| {
                    let (queue, epoch, stop) = (&queue, &epoch, &stop);
                    s.spawn(move || {
                        let (mut front, mut rng) = (Front::new(), Rng(0x9e37 + t));
                        let (mut asks, mut locks, mut ns_in) = (0u64, 0u64, 0u64);
                        while !stop.load(Relaxed) {
                            let begin = Instant::now();
                            for _ in 0..64 {
                                let (lo, hi) = pages(0x1_0000_0000 + (t * 500 + rng.below(700)) * P + 0x100, 256);
                                let e = epoch.load(Relaxed);
                                let held = front.until(lo, hi, e);
                                asks += 1;
                                if held != 0 && super::definitely_before(held) {
                                    continue;
                                }
                                let now = Instant::now();
                                locks += 1;
                                let (asked, quiet) = queue.lock().push_quiet(lo, hi - lo, now);
                                if !asked.dropped {
                                    front.remember(lo, hi, e, ns(quiet), true);
                                }
                            }
                            ns_in += begin.elapsed().as_nanos() as u64;
                            // The rest of a table: ~64 asks in 300 us, about the live rate of a heavy frame.
                            let rest = Instant::now();
                            while rest.elapsed() < Duration::from_micros(300) {
                                std::hint::spin_loop();
                            }
                        }
                        (asks, locks, ns_in)
                    })
                })
                .collect();
            let begin = Instant::now();
            while begin.elapsed() < Duration::from_millis(1500) {
                std::thread::sleep(Duration::from_micros(270));
                if !keep {
                    epoch.fetch_add(1, Relaxed);
                }
                let mut q = queue.lock();
                let batch = q.take();
                q.finish_with(&batch, &[], Instant::now(), Duration::from_secs(8));
            }
            stop.store(true, Relaxed);
            for t in threads {
                let (a, l, n) = t.join().expect("a stamping thread");
                out = (out.0 + a, out.1 + l, out.2 + n);
            }
        });
        out
    };
    for round in 0..5 {
        for keep in if round % 2 == 0 { [false, true] } else { [true, false] } {
            let (asks, locks, ns_in) = run(keep);
            println!("keep {keep}: {} ns an ask, {} % took the lock ({asks} asks)", ns_in / asks, locks * 100 / asks);
        }
    }
}
