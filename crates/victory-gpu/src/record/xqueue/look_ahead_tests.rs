//! `Model::look_ahead` against what `Model::next` then does.

use super::model::{Admit, Callback, Model, Next};
use crate::record::submit2::QueueLane;

const LANE: QueueLane = QueueLane::Graphics;

/// The payloads `next` hands out from here on, each issued at once.
fn drain(m: &mut Model<u32>, value: &mut u64) -> Vec<u32> {
    let mut out = Vec::new();
    while let Some(n) = m.next() {
        if let Next::Issue(t) = n {
            out.push(t.payload);
            *value += 1;
            m.issued(t.queue, t.lane, t.epoch, t.waits, Some(*value));
        }
    }
    out
}

fn seen(m: &mut Model<u32>, own: usize, n: usize) -> Vec<(u32, bool)> {
    let mut out = Vec::new();
    m.look_ahead(own, |p, _, last| {
        out.push((*p, last));
        out.len() < n
    });
    out
}

#[test]
fn queues_take_turns_behind_the_one_being_issued() {
    let mut m = Model::new();
    let Admit::Now(t) = m.submit(1, LANE, false, 10) else { panic!() };
    for (q, p) in [(1, 11), (1, 12), (2, 20), (2, 21), (3, 30)] {
        m.submit_deferred(q, LANE, false, p, 1);
    }
    let want = [(20, false), (30, true), (11, false), (21, true), (12, true)];
    assert_eq!(seen(&mut m, 1, 9), want);
    assert_eq!(seen(&mut m, 1, 2), want[..2]);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert_eq!(drain(&mut m, &mut 1), want.map(|w| w.0));
}

#[test]
fn it_looks_past_signals_and_callbacks_and_stops_at_a_wait_nobody_met() {
    let mut m = Model::new();
    let Admit::Now(_) = m.submit(1, LANE, false, 10) else { panic!() };
    m.signal(1, 0xF, 5);
    m.run_after(1, Callback::new(|_| {}));
    m.submit_deferred(1, LANE, false, 11, 1);
    // Met by the signal in front of it, which has not been recorded yet.
    m.wait(1, 0xF, 5, 0, true);
    m.submit_deferred(1, LANE, false, 12, 1);
    m.wait(1, 0xF, 6, 0, true);
    m.submit_deferred(1, LANE, false, 13, 1);
    assert_eq!(seen(&mut m, 1, 9), [(11, false), (12, false)]);
    assert_eq!(m.stats.holds, 0, "looking settles nothing");
}

#[test]
fn a_random_backlog_without_holds_goes_out_as_seen() {
    let mut x = 0x249u64;
    let mut below = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    for _ in 0..300 {
        let mut m = Model::new();
        let Admit::Now(t) = m.submit(1, LANE, false, 0) else { panic!() };
        let mut signalled = 0;
        for p in 1..=below(30) as u32 {
            let q = 1 + below(4) as usize;
            match below(5) {
                0 => {
                    signalled += 1;
                    m.signal(1, 0xF, signalled);
                }
                1 => _ = m.run_after(1, Callback::new(|_| {})),
                _ => m.submit_deferred(q, LANE, false, p, 1),
            }
        }
        let want: Vec<u32> = seen(&mut m, 1, 99).into_iter().map(|s| s.0).collect();
        m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
        assert_eq!(drain(&mut m, &mut 1), want);
    }
}
