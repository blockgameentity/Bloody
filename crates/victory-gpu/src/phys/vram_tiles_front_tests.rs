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
