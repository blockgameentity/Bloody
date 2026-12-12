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

/// Waits for `target` arrivals. The GPU's bound is a spin count ([`SPIN_LIMIT`] per wait); a
/// CPU thread can be preempted for longer than any spin count lasts (the slow half sleeps,
/// and on a loaded machine `SPIN_LIMIT * 64` spins ran out in ~30 ms while the partner was
/// off its core), so this model's deadlock check is wall time, after the spins.
fn poll(wave: &Wave, target: u32) {
    let mut spins = 0;
    let mut since: Option<std::time::Instant> = None;
    while wave.count.load(Ordering::Acquire) < target {
        spins += 1;
        if spins >= SPIN_LIMIT * 64 {
            let t = *since.get_or_insert_with(std::time::Instant::now);
            assert!(t.elapsed() < Duration::from_secs(20), "the rendezvous never completed");
            thread::yield_now();
        }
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

// ---- the collective instructions built on the exchange ----------------------
//
// Each half summarises itself, the halves swap the pair `(word, aux)` through
// the same two-phase protocol (`wave_exchange`), and the same selects the
// emitter writes combine them. The model checks the *results* against the
// console's definition over all 64 lanes, with random active masks.

struct Pair {
    words: [AtomicU32; 2],
    aux: [AtomicU32; 2],
    count: AtomicU32,
}

/// One half's side of one `wave_exchange`: publish `mine`, rendezvous, read the
/// partner's pair, rendezvous.
fn swap(p: &Pair, half: usize, n: u32, mine: [u32; 2]) -> [u32; 2] {
    p.words[half].store(mine[0], Ordering::Relaxed);
    p.aux[half].store(mine[1], Ordering::Relaxed);
    let (published, consumed) = targets(n);
    p.count.fetch_add(1, Ordering::AcqRel);
    while p.count.load(Ordering::Acquire) < published {
        std::hint::spin_loop();
    }
    let got = [
        p.words[1 - half].load(Ordering::Relaxed),
        p.aux[1 - half].load(Ordering::Relaxed),
    ];
    p.count.fetch_add(1, Ordering::AcqRel);
    while p.count.load(Ordering::Acquire) < consumed {
        std::hint::spin_loop();
    }
    got
}

/// Deterministic pseudo-random `u32`.
fn rnd(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

/// `v_readfirstlane`: lower half's first active word if it has one, else the
/// upper half's; `v_mbcnt_lo` prefix: the lower half's total plus the own
/// half's exclusive prefix; `s_bcnt1` of a mask: own + other count.
#[test]
fn first_lane_prefix_and_count_match_the_console_over_64_lanes() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    for round in 0..400u32 {
        // Active masks per half (include all-off halves), one word per lane.
        let mut masks = [rnd(&mut seed), rnd(&mut seed)];
        if round % 5 == 0 {
            masks[0] = 0;
        }
        if round % 7 == 0 {
            masks[1] = 0;
        }
        let vals: Vec<u32> = (0..64).map(|_| rnd(&mut seed)).collect();
        let pair = Pair {
            words: [AtomicU32::new(0), AtomicU32::new(0)],
            aux: [AtomicU32::new(0), AtomicU32::new(0)],
            count: AtomicU32::new(0),
        };
        let results: Vec<(u32, u32, Vec<u32>)> = thread::scope(|s| {
            let handles: Vec<_> = (0..2usize)
                .map(|half| {
                    let (pair, vals, masks) = (&pair, &vals, &masks);
                    s.spawn(move || {
                        let m = masks[half];
                        // The half's summary: first active word, any active.
                        let first = (m != 0).then(|| m.trailing_zeros() as usize);
                        let word = first.map_or(0, |l| vals[half * 32 + l]);
                        let any = u32::from(m != 0);
                        let [ow, oa] = swap(pair, half, 0, [word, any]);
                        let (lw, la, uw) = if half == 0 {
                            (word, any, ow)
                        } else {
                            (ow, oa, word)
                        };
                        let first_lane = if la != 0 { lw } else { uw };
                        // Total count of the mask, own plus other.
                        let own = m.count_ones();
                        let [other, _] = swap(pair, half, 1, [own, own]);
                        // The prefix: lower half's total when in the upper half.
                        let [lower, _] = swap(pair, half, 2, [own, own]);
                        let below = if half == 1 { lower } else { 0 };
                        let prefix: Vec<u32> = (0..32)
                            .map(|l| below + (m & ((1u32 << l) - 1)).count_ones())
                            .collect();
                        (first_lane, own + other, prefix)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // The console's answers over 64 lanes.
        let wave: u64 = u64::from(masks[0]) | u64::from(masks[1]) << 32;
        let want_first = (wave != 0).then(|| vals[wave.trailing_zeros() as usize]);
        for (half, (first, total, prefix)) in results.iter().enumerate() {
            if let Some(want) = want_first {
                assert_eq!(*first, want, "round {round} half {half}: first active lane");
            }
            assert_eq!(*total, wave.count_ones(), "round {round} half {half}: count");
            for (l, got) in prefix.iter().enumerate() {
                let lane = half * 32 + l;
                let want = (wave & ((1u64 << lane) - 1)).count_ones();
                assert_eq!(*got, want, "round {round} lane {lane}: mbcnt prefix");
            }
        }
    }
}

/// The wait protocol with the partner absent, in the look-back loop's shape:
/// 65,535 trips of two waits each. With only a per-wait bound every wait runs
/// it out (the arrival counter is behind for good); with the invocation's
/// total budget the polls stop at `TOTAL_SPIN_LIMIT` however many trips.
#[test]
fn an_absent_partner_costs_a_bounded_total_of_polls() {
    use super::lane_rendezvous::TOTAL_SPIN_LIMIT;
    let count = AtomicU32::new(0);
    let mut spent = 0u64;
    for n in 0..65_535u32 {
        let (published, consumed) = targets(n);
        count.fetch_add(1, Ordering::AcqRel);
        for target in [published, consumed] {
            let mut spins = 0u32;
            while count.load(Ordering::Acquire) < target
                && spins < SPIN_LIMIT
                && spent < u64::from(TOTAL_SPIN_LIMIT)
            {
                spins += 1;
                spent += 1;
            }
        }
        count.fetch_add(1, Ordering::AcqRel);
    }
    assert!(spent <= u64::from(TOTAL_SPIN_LIMIT));
    assert!(spent < 65_535 * 2 * u64::from(SPIN_LIMIT) / 100, "far below the per-wait product");
}
