//! Random title programs through the simulator ([`super::sim`]).
//!
//! A program is generated from a *reference* order in which every queue
//! `Wait` comes after the `Signal` (or CPU set) it waits for, so on the console
//! it cannot deadlock. The simulator then feeds the actors' events in an
//! independent random interleaving: a `Wait` regularly arrives before its
//! `Signal` (what holds are for), the release worker lags at random, and the
//! GPU lanes progress at random.

use super::model::Model;
use super::sim::{Config, Ev, Outcome, Program, Rng, run};
use crate::record::submit2::QueueLane;

/// A program over `queues` title queues (queue 0 direct, the others compute
/// queues; a compute queue's submission is compute-lane eligible 85 % of the
/// time when `async_lane`) and a CPU actor.
fn program(rng: &mut Rng, queues: usize, async_lane: bool) -> Program {
    let cpu = queues;
    let mut actors: Vec<(Option<usize>, Vec<Ev>)> = (0..queues).map(|q| (Some(0x1000 + q), Vec::new())).collect();
    actors.push((None, Vec::new()));
    let fence_of = |a: usize| 0xF000 + a;
    let mut values = vec![0u64; queues + 1];
    let mut signalled: Vec<(usize, usize, u64)> = Vec::new();
    let mut subs = 0;
    let steps = 8 + rng.below(70);
    for _ in 0..steps {
        let a = rng.below(queues as u64 + 1) as usize;
        if a == cpu {
            if rng.chance(40) {
                values[a] += 1;
                actors[a].1.push(Ev::CpuSet { fence: fence_of(a), value: values[a] });
                signalled.push((a, fence_of(a), values[a]));
            }
            continue;
        }
        let r = rng.below(100);
        let others: Vec<_> = signalled.iter().filter(|s| s.0 != a).copied().collect();
        let ev = if r < 75 && r >= 50 {
            values[a] += 1;
            signalled.push((a, fence_of(a), values[a]));
            Ev::Signal { fence: fence_of(a), value: values[a] }
        } else if r >= 75 && !others.is_empty() {
            let (_, fence, v) = others[rng.below(others.len() as u64) as usize];
            let value = if rng.chance(70) { v } else { 1 + rng.below(v) };
            Ev::Wait { fence, value }
        } else {
            let lane = if a > 0 && async_lane && rng.chance(85) { QueueLane::Compute } else { QueueLane::Graphics };
            subs += 1;
            Ev::Submit { sub: subs - 1, lane, slices: rng.below(4) as usize }
        };
        actors[a].1.push(ev);
    }
    Program { actors, subs }
}

struct Tally {
    runs: usize,
    holds: u64,
    wait_before_signal: u64,
    cross_waits: u64,
    skips: u64,
    abandoned: u64,
    forced: u64,
    bad: Vec<(u64, Outcome)>,
}

fn sweep(seeds: u64, queues: usize, async_lane: bool, cfg: Config) -> Tally {
    let mut t = Tally { runs: 0, holds: 0, wait_before_signal: 0, cross_waits: 0, skips: 0, abandoned: 0, forced: 0, bad: Vec::new() };
    for seed in 0..seeds {
        let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ queues as u64);
        let prog = program(&mut rng, queues, async_lane);
        // Several interleavings of the same program.
        for _ in 0..3 {
            let out = run(&prog, cfg, &mut rng);
            t.runs += 1;
            t.holds += out.holds;
            t.wait_before_signal += out.wait_before_signal;
            t.cross_waits += out.cross_waits;
            t.skips += out.skips;
            t.abandoned += out.abandoned;
            t.forced += out.forced;
            if !out.violations.is_empty() || out.deadlocked {
                t.bad.push((seed, out));
            }
        }
    }
    println!(
        "{} runs ({queues} queues, async {async_lane}, {cfg:?}): {} wait-before-signal, {} holds, {} cross-lane waits, ring skips {} abandoned {} forced {}, {} bad",
        t.runs,
        t.wait_before_signal,
        t.holds,
        t.cross_waits,
        t.skips,
        t.abandoned,
        t.forced,
        t.bad.len()
    );
    t
}

fn assert_clean(t: &Tally) {
    if let Some((seed, out)) = t.bad.first() {
        panic!("seed {seed}: deadlocked {} violations {:?}", out.deadlocked, &out.violations[..out.violations.len().min(6)]);
    }
}

const BIG_RING: u64 = 4096;

#[test]
fn async_lanes_with_holds_keep_every_dependency_and_never_deadlock() {
    for queues in [2, 3] {
        for late in [true, false] {
            let t = sweep(1500, queues, true, Config { holds: true, late, ring: BIG_RING, worker_eager: 50 });
            assert_clean(&t);
            assert!(t.holds > 100, "the sweep must exercise wait-before-signal holds ({})", t.holds);
            assert!(t.cross_waits > 100, "and cross-lane waits ({})", t.cross_waits);
            assert_eq!(t.abandoned + t.forced, 0, "a big ring never reuses a slice whose carrier is unissued");
        }
    }
}

#[test]
fn a_lazy_worker_only_delays_the_backlog() {
    let t = sweep(800, 3, true, Config { holds: true, late: true, ring: BIG_RING, worker_eager: 5 });
    assert_clean(&t);
}

#[test]
fn one_lane_with_holds_orders_wait_before_signal_too() {
    let t = sweep(1000, 3, false, Config { holds: true, late: false, ring: BIG_RING, worker_eager: 50 });
    assert_clean(&t);
    assert_eq!(t.cross_waits, 0, "one lane never waits across lanes");
}

#[test]
fn a_small_ring_reuses_only_what_both_lanes_passed_or_what_was_abandoned() {
    let t = sweep(1500, 3, true, Config { holds: true, late: true, ring: 12, worker_eager: 30 });
    for (seed, out) in &t.bad {
        assert!(!out.deadlocked, "seed {seed}: {:?}", out.violations);
        let slice_only = out.violations.iter().all(|v| v.starts_with("slice "));
        assert!(slice_only && out.abandoned + out.forced > 0, "seed {seed}: {:?}", out.violations);
    }
    assert!(t.skips > 0, "the small ring must hit pending slices");
}

#[test]
fn without_holds_a_wait_before_its_signal_runs_too_early() {
    // The gap this module closes: with holds off (the old bridge clamped to
    // what was issued), some interleavings order work wrongly. No deadlock either way.
    let t = sweep(600, 3, true, Config { holds: false, late: false, ring: BIG_RING, worker_eager: 50 });
    assert!(t.bad.iter().all(|(_, o)| !o.deadlocked));
    assert!(t.bad.iter().any(|(_, o)| o.violations.iter().any(|v| v.starts_with("wait "))), "expected early waits without holds");
}

#[test]
fn a_held_queue_keeps_its_order_and_the_signal_releases_it() {
    let mut m: Model<u32> = Model::new();
    let (direct, compute, fence) = (1, 2, 9);
    assert!(m.wait(compute, fence, 5, 0, true), "nothing signalled 5 yet");
    assert!(matches!(m.submit(compute, QueueLane::Compute, false, 10), super::model::Admit::Held));
    assert_eq!(m.signal(compute, 77, 1), super::model::Told::Held);
    assert!(m.next().is_none(), "held: nothing to hand out");
    let super::model::Admit::Now(t) = m.submit(direct, QueueLane::Graphics, false, 20) else { panic!("direct is free") };
    assert_eq!(t.waits, [0, 0]);
    m.issued(direct, QueueLane::Graphics, t.epoch, t.waits, Some(1));
    assert_eq!(m.signal(direct, fence, 5), super::model::Told::Now { point: [1, 0] });
    let Some(super::model::Next::Issue(t)) = m.next() else { panic!("released") };
    assert_eq!((t.payload, t.waits), (10, [1, 0]), "the compute lane waits for graphics 1");
    assert!(!m.passed(m.gate()), "the backlog submission is not issued yet");
    m.issued(compute, QueueLane::Compute, t.epoch, t.waits, Some(1));
    assert!(matches!(m.next(), Some(super::model::Next::Tell { fence: 77, value: 1, point: [1, 1] })));
    assert!(m.next().is_none() && !m.busy(compute) && m.passed(m.gate()));
    // A second submission needs no wait: the compute lane already waited for graphics 1.
    let super::model::Admit::Now(t) = m.submit(compute, QueueLane::Compute, false, 11) else { panic!() };
    assert_eq!(t.waits, [0, 0]);
}

#[test]
fn a_cpu_set_releases_a_hold_without_a_gpu_wait() {
    let mut m: Model<u32> = Model::new();
    assert!(m.wait(1, 5, 3, 2, true), "the CPU value 2 is short of 3");
    assert!(matches!(m.submit(1, QueueLane::Compute, false, 7), super::model::Admit::Held));
    assert_eq!(m.cpu_reached(5, 3), 1);
    let Some(super::model::Next::Issue(t)) = m.next() else { panic!("released") };
    assert_eq!((t.payload, t.waits), (7, [0, 0]));
}
