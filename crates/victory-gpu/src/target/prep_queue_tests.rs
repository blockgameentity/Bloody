//! Every slot written is looked at once, whoever wakes whom.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

const STOP: u64 = u64::MAX;

/// What `rounds` random writes of `writers` threads leave the workers to look at: (looked at, sorted; wakes).
/// `linger`: 0 = never, 1 = always, 2 = flipped all the time.
fn play(seed: u64, writers: u64, linger: u8) -> (Vec<u64>, u64) {
    let queue = Queue::new(1 << 20);
    let (on, wakes) = (AtomicBool::new(linger != 0), AtomicU64::new(0));
    let seen = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..2)
            .map(|w| {
                let (queue, on, seen) = (&queue, &on, &seen);
                s.spawn(move || {
                    let mut me = queue.worker();
                    let mut mine = Vec::new();
                    loop {
                        let slot = queue.take(&mut me, || on.load(SeqCst));
                        if slot == STOP {
                            break;
                        }
                        mine.push(slot);
                        // Now and then an image to make.
                        if (slot ^ seed) % 61 == w {
                            queue.hand_over(&mut me);
                            std::thread::sleep(Duration::from_micros(slot % 700));
                        }
                    }
                    seen.lock().extend(mine);
                })
            })
            .collect();
        let writers: Vec<_> = (0..writers)
            .map(|t| {
                let (queue, on, wakes) = (&queue, &on, &wakes);
                s.spawn(move || {
                    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (t + 1);
                    let mut next = t << 32;
                    for _ in 0..400 {
                        x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                        let n = 1 + (x >> 40) % 5;
                        let slots: Vec<u64> = (next..next + n).collect();
                        next += n;
                        if linger == 2 && x >> 60 == 0 {
                            on.fetch_xor(true, SeqCst);
                        }
                        let (dropped, unwatched) = queue.put(&slots);
                        assert_eq!(dropped, 0);
                        if unwatched || !on.load(SeqCst) {
                            wakes.fetch_add(1, SeqCst);
                            queue.wake();
                        }
                        if (x >> 50) % 4 == 0 {
                            std::thread::sleep(Duration::from_micros((x >> 30) % 200));
                        }
                    }
                })
            })
            .collect();
        writers.into_iter().for_each(|w| w.join().unwrap());
        // Without another write every slot must still be looked at.
        let until = Instant::now() + Duration::from_secs(20);
        while queue.len() != 0 {
            assert!(Instant::now() < until, "a slot was left lying: {} queued, watched {}", queue.len(), queue.watched());
            std::thread::sleep(Duration::from_millis(1));
        }
        for w in workers {
            while !w.is_finished() {
                queue.put(&[STOP]);
                queue.wake();
                std::thread::sleep(Duration::from_millis(1));
            }
            w.join().unwrap();
        }
    });
    let mut seen = seen.into_inner();
    seen.sort_unstable();
    (seen, wakes.into_inner())
}

#[test]
fn a_lingering_worker_looks_at_what_a_woken_one_does() {
    for seed in 0..12 {
        let (old, _) = play(seed, 5, 0);
        assert!(old.windows(2).all(|w| w[0] != w[1]), "each slot once");
        assert_eq!(play(seed, 5, 1).0, old, "seed {seed}");
        assert_eq!(play(seed, 5, 2).0, old, "seed {seed}, flipped");
    }
}

/// Runs a worker until `f` returns; the slots it looked at.
fn with_worker(queue: &Queue, f: impl FnOnce()) -> Vec<u64> {
    std::thread::scope(|s| {
        let w = s.spawn(|| {
            let (mut me, mut seen) = (queue.worker(), Vec::new());
            loop {
                match queue.take(&mut me, || true) {
                    STOP => return seen,
                    slot => seen.push(slot),
                }
            }
        });
        f();
        while !w.is_finished() {
            queue.put(&[STOP]);
            queue.wake();
            std::thread::sleep(Duration::from_millis(1));
        }
        w.join().unwrap()
    })
}

fn until(what: &str, f: impl Fn() -> bool) {
    let end = Instant::now() + Duration::from_secs(20);
    while !f() {
        assert!(Instant::now() < end, "{what}");
        std::thread::sleep(Duration::from_micros(200));
    }
}

#[test]
fn a_watched_queue_needs_no_wake_and_a_quiet_one_is_let_go() {
    let queue = Queue::new(64);
    let seen = with_worker(&queue, || {
        queue.put(&[1]);
        queue.wake();
        until("the watch is taken", || queue.watched());
        queue.put(&[2, 3]);
        until("looked at without a wake", || queue.len() == 0);
        until("let go after a quiet time", || !queue.watched());
        assert_eq!(queue.put(&[4]), (0, true), "now a write has to wake");
        queue.wake();
        until("woken", || queue.len() == 0);
    });
    assert_eq!(seen, [1, 3, 2, 4]);
}

#[test]
fn the_watch_is_given_back_before_slow_work_and_by_a_dying_worker() {
    let queue = Queue::new(64);
    queue.put(&[1, 2]);
    let mut me = queue.worker();
    assert_eq!(queue.take(&mut me, || true), 2);
    assert_eq!(queue.put(&[3]), (0, false), "watched");
    queue.hand_over(&mut me);
    assert_eq!(queue.put(&[4]), (0, true), "nobody looks: wake");
    assert_eq!(queue.take(&mut me, || true), 4);
    let mut other = queue.worker();
    assert_eq!(queue.take(&mut other, || true), 3, "a second worker takes slots beside the watch");
    drop(other);
    assert!(queue.watched(), "and does not give up what it does not hold");
    drop(me);
    assert!(!queue.watched());
    let mut me = queue.worker();
    assert_eq!(queue.take(&mut me, || false), 1);
    assert!(!queue.watched(), "switched off: no watch");
}

/// Both workers sit in a slow import while a level's descriptors are written: four caps of slots, some twice.
fn burst(put: fn(&Queue, &[u64]) -> (u64, bool)) -> (u64, Vec<u64>) {
    const CAP: usize = 256;
    let queue = Queue::new(CAP);
    let (lost, busy, go) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    let seen = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..2)
            .map(|_| {
                s.spawn(|| {
                    let mut me = queue.worker();
                    loop {
                        let slot = queue.take(&mut me, || true);
                        if slot == STOP {
                            return;
                        }
                        if slot < 2 {
                            queue.hand_over(&mut me);
                            busy.fetch_add(1, SeqCst);
                            while !go.load(SeqCst) {
                                std::thread::sleep(Duration::from_micros(100));
                            }
                        }
                        seen.lock().push(slot);
                    }
                })
            })
            .collect();
        for first in 0..2 {
            put(&queue, &[first]);
            queue.wake();
            until("a worker is stuck", || busy.load(SeqCst) == first + 1);
        }
        std::thread::scope(|w| {
            for t in 0..4u64 {
                let (queue, lost) = (&queue, &lost);
                w.spawn(move || {
                    let slots: Vec<u64> = (0..CAP as u64).map(|i| 100 + t * 1000 + i).collect();
                    for piece in slots.chunks(7) {
                        lost.fetch_add(put(queue, piece).0, SeqCst);
                    }
                    lost.fetch_add(put(queue, &slots[..CAP / 8]).0, SeqCst);
                });
            }
        });
        go.store(true, SeqCst);
        queue.wake();
        until("all is looked at", || queue.len() == 0);
        for w in workers {
            while !w.is_finished() {
                queue.put(&[STOP]);
                queue.wake();
                std::thread::sleep(Duration::from_millis(1));
            }
            w.join().unwrap();
        }
    });
    let mut seen = seen.into_inner();
    seen.sort_unstable();
    (lost.into_inner(), seen)
}

#[test]
fn a_burst_past_the_cap_loses_no_slot_that_is_kept() {
    let (lost, seen) = burst(Queue::put);
    assert_eq!(lost, 4 * (256 + 32) - 256, "the old queue");
    assert_eq!(seen.len(), 2 + 256);
    for _ in 0..8 {
        let (_, mut seen) = burst(Queue::put_all);
        seen.dedup();
        let all: Vec<u64> = (0..2).chain((0..4).flat_map(|t| (0..256).map(move |i| 100 + t * 1000 + i))).collect();
        assert_eq!(seen, all);
    }
}

#[test]
fn a_kept_queue_is_the_old_one_below_its_cap_and_looks_at_each_last_write_above_it() {
    let mut x = 1u64;
    let mut rand = move |n: u64| {
        x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (x >> 33) % n
    };
    for cap in [4usize, 64, 4096] {
        let (mut old, mut kept) = (Slots::new(cap), Slots::new(cap));
        // Slots written since they were last looked at.
        let mut open = std::collections::HashSet::new();
        for _ in 0..4000 {
            if rand(3) != 0 {
                let slot = rand(300);
                let gone = (old.push(slot, false), kept.push(slot, true));
                assert_eq!(gone.0, gone.1);
                open.insert(slot);
            } else {
                let was_empty = kept.len() == 0;
                let (a, b) = (old.pop(), kept.pop());
                assert!(a.is_none() || a == b, "newest first, as before");
                assert!(cap < 4000 || a == b);
                assert_eq!(b.is_none(), was_empty);
                b.inspect(|slot| _ = open.remove(slot));
            }
            assert!(kept.len() <= cap + 300, "each slot is set aside once");
        }
        while let Some(slot) = kept.pop() {
            open.remove(&slot);
        }
        assert!(open.is_empty(), "cap {cap}: {open:?}");
        assert!(kept.is_aside.is_none_or(|s| s.is_empty()));
    }
}
