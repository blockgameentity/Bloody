//! The rendezvous protocol of `lane_rendezvous.rs`, run on real threads.
//!
//! The emitted SPIR-V has two phases per exchange, each an arrival by the
//! subgroup's elected lane (`fetch_add`, release) and an acquire poll for the
//! arrival count `lane_rendezvous::targets(n)` names. The simulator in `sim.rs`
//! is one invocation, so it cannot run two halves against each other; this
//! model is the same protocol over `std::sync::atomic` with the same targets,
//! two threads for the two host subgroups of one console wave, in the shape of
//! `CS_DefragHeap_ComputeRelocations`'s look-back loop: every iteration each
//! lane publishes a fresh word and every lane reads lane 63's. A reader that
//! is slower than the owner of lane 63 must still see the word of *its own*
//! iteration (no run-ahead overwrite), and a lane of the owning half reads its
//! own word, not another instance's.

use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;
use std::time::Duration;

use super::lane_rendezvous::{SPIN_LIMIT, targets};

const LANES: usize = 64;

struct Wave {
    words: [AtomicU32; LANES],
    count: AtomicU32,
}

/// The word lane `lane` publishes in iteration `k`.
fn word(k: u32, lane: usize) -> u32 {
    k.wrapping_mul(0x9e37_79b1) ^ (lane as u32).wrapping_mul(0x85eb_ca6b).wrapping_add(1)
}

/// One subgroup's side: `lanes` are its console lanes, `slow` yields between
/// phases to let the other half run ahead. Returns what each lane read.
fn half(wave: &Wave, lanes: std::ops::Range<usize>, iterations: u32, slow: u32) -> Vec<u32> {
    let mut seen = Vec::new();
    for n in 0..iterations {
        for lane in lanes.clone() {
            wave.words[lane].store(word(n, lane), Ordering::Relaxed);
        }
        let (published, consumed) = targets(n);
        wave.count.fetch_add(1, Ordering::AcqRel);
        poll(wave, published);
        for _ in lanes.clone() {
            seen.push(wave.words[63].load(Ordering::Relaxed));
        }
        if slow > 0 && n % slow == 0 {
            thread::sleep(Duration::from_micros(50));
        }
        wave.count.fetch_add(1, Ordering::AcqRel);
        poll(wave, consumed);
    }
    seen
}

fn poll(wave: &Wave, target: u32) {
    let mut spins = 0;
    while wave.count.load(Ordering::Acquire) < target {
        spins += 1;
        assert!(spins < SPIN_LIMIT * 64, "the rendezvous never completed");
        std::hint::spin_loop();
    }
}

fn run(iterations: u32, slow_lo: u32, slow_hi: u32) {
    let wave = Wave {
        words: std::array::from_fn(|_| AtomicU32::new(0)),
        count: AtomicU32::new(0),
    };
    let (lo, hi) = thread::scope(|s| {
        let lo = s.spawn(|| half(&wave, 0..32, iterations, slow_lo));
        let hi = s.spawn(|| half(&wave, 32..64, iterations, slow_hi));
        (lo.join().unwrap(), hi.join().unwrap())
    });
    for (lane_half, seen) in [(0, lo), (1, hi)] {
        assert_eq!(seen.len(), iterations as usize * 32);
        for (at, got) in seen.iter().enumerate() {
            let k = (at / 32) as u32;
            assert_eq!(*got, word(k, 63), "half {lane_half}, iteration {k}: stale or overwritten");
        }
    }
    assert_eq!(wave.count.load(Ordering::Relaxed), 4 * iterations);
}

#[test]
fn both_halves_read_lane_63_of_their_own_iteration() {
    run(5000, 0, 0);
}

/// The reader of lane 63 (the low half) is slow: the owner must wait at the
/// consumed phase instead of overwriting the word an iteration too soon.
#[test]
fn a_slow_reader_never_sees_the_owner_run_ahead() {
    run(2000, 7, 0);
}

#[test]
fn a_slow_owner_never_leaves_the_reader_with_an_older_word() {
    run(2000, 0, 5);
}
