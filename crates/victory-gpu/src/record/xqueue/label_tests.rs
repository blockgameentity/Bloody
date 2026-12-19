//! `VICTORY_LABEL_POINTS` (`model::labels`): a value wait follows the point of the label write that
//! meets it, so the two lanes overlap what the title did not order.

use super::model::{Admit, Model, Next};
use crate::record::QueueLane::{self, Compute, Graphics};

const LABEL: usize = 1 << 63 | 0x7000;
const GFX: usize = 1;
const COMP: usize = 2;

fn precise(on: bool) -> Model<u32> {
    let mut m = Model::new();
    m.set_precise(on);
    m
}

/// Issues the submission `payload` of `queue` at once as `value` on `lane`; answers the waits it carried.
fn issue_now(m: &mut Model<u32>, queue: usize, lane: QueueLane, value_wait: bool, value: u64) -> [u64; 2] {
    let Admit::Now(t) = m.submit(queue, lane, value_wait, 0) else { panic!("held") };
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(value));
    t.waits
}

/// A graphics writer (value 1), unrelated graphics work after it (value 2, 3); the compute queue then
/// waits for the label the writer wrote. Without label points it follows all of graphics (3); with
/// them only the writer (1), so the compute list overlaps graphics values 2 and 3.
fn compute_after_writer(on: bool) -> [u64; 2] {
    let mut m = precise(on);
    issue_now(&mut m, GFX, Graphics, false, 1);
    m.label_issued(LABEL, 5, [1, 0]);
    issue_now(&mut m, GFX, Graphics, false, 2);
    issue_now(&mut m, GFX, Graphics, false, 3);
    // The label is met in memory (the writer is in flight): the caller joins it instead of holding.
    assert!(!m.wait(COMP, LABEL, 5, 5, true), "a met wait never holds the queue");
    issue_now(&mut m, COMP, Compute, true, 1)
}

#[test]
fn a_value_wait_follows_the_writer_not_everything_the_other_lane_issued() {
    assert_eq!(compute_after_writer(false), [3, 0], "off: the old rule, all of graphics");
    assert_eq!(compute_after_writer(true), [1, 0], "on: the writer's value only");
}

#[test]
fn a_hold_the_write_meets_ends_carrying_the_writers_point() {
    let mut m = precise(true);
    // Compute waits for a label nothing has written: held; then graphics issues unrelated work and the writer.
    assert!(m.wait(COMP, LABEL, 9, 0, true));
    assert!(matches!(m.submit(COMP, Compute, true, 7), Admit::Held));
    issue_now(&mut m, GFX, Graphics, false, 1);
    assert_eq!(m.label_issued(LABEL, 9, [2, 0]), 1, "one hold ended");
    issue_now(&mut m, GFX, Graphics, false, 2);
    issue_now(&mut m, GFX, Graphics, false, 3);
    let Some(Next::Issue(t)) = m.next() else { panic!("the released submission") };
    assert_eq!(t.payload, 7);
    assert_eq!(t.waits, [2, 0], "it waits for the writer (2), not for graphics 3");
}

#[test]
fn a_hold_the_poll_ends_gets_the_recorded_point_or_the_floor() {
    let mut m = precise(true);
    assert!(m.wait(COMP, LABEL, 4, 0, true));
    assert!(matches!(m.submit(COMP, Compute, true, 1), Admit::Held));
    issue_now(&mut m, GFX, Graphics, false, 1);
    issue_now(&mut m, GFX, Graphics, false, 2);
    // Memory shows the value (a CPU write the title made): no GPU order exists to follow.
    assert_eq!(m.cpu_reached(LABEL, 4), 1);
    let Some(Next::Issue(t)) = m.next() else { panic!("the released submission") };
    assert_eq!(t.waits, [0, 0]);
    // The same poll with a point recorded for the label earlier follows it.
    let mut m = precise(true);
    m.label_issued(LABEL, 6, [1, 0]);
    issue_now(&mut m, GFX, Graphics, false, 1);
    issue_now(&mut m, GFX, Graphics, false, 2);
    assert!(!m.wait(COMP, LABEL, 6, 0, true), "a recorded write resolves a wait at once");
    assert_eq!(issue_now(&mut m, COMP, Compute, true, 1), [1, 0]);
}

#[test]
fn a_graphics_wait_for_a_compute_label_follows_that_compute_value() {
    let mut m = precise(true);
    issue_now(&mut m, COMP, Compute, false, 1);
    m.label_issued(LABEL, 3, [0, 1]);
    issue_now(&mut m, COMP, Compute, false, 2);
    issue_now(&mut m, COMP, Compute, false, 3);
    assert!(!m.wait(GFX, LABEL, 3, 3, true));
    assert_eq!(issue_now(&mut m, GFX, Graphics, true, 1), [0, 1]);
}

#[test]
fn off_nothing_is_recorded_and_holds_end_without_a_point() {
    let mut m = precise(false);
    assert!(m.wait(COMP, LABEL, 9, 0, true));
    assert!(matches!(m.submit(COMP, Compute, true, 7), Admit::Held));
    issue_now(&mut m, GFX, Graphics, false, 1);
    assert_eq!(m.label_issued(LABEL, 9, [1, 0]), 0);
    assert!(m.next().is_none(), "the hold stands until the CPU says the value is there");
    m.cpu_reached(LABEL, 9);
    let Some(Next::Issue(t)) = m.next() else { panic!("released") };
    // The old rule follows everything graphics issued.
    assert_eq!(t.waits, [1, 0]);
}

/// Random two-lane runs: every submission that waits for a label met by a write on the other lane
/// ends up ordered after that write, by its own wait or one an earlier submission of its lane made
/// (the lane runs in order), whatever else was issued around it.
#[test]
fn a_value_wait_is_always_ordered_after_the_write_that_met_it_whatever_the_interleaving() {
    for seed in 1..=40u64 {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut m = precise(true);
        // Per lane: the last value issued and the highest value of the *other* lane its submissions waited for.
        let mut issued = [0u64; 2];
        let mut waited = [0u64; 2];
        // label index -> (lane, value) of its writer, written in increasing label values.
        let mut writers: Vec<(usize, u64)> = Vec::new();
        for _ in 0..600 {
            let queue = 1 + (next() % 4) as usize;
            let lane = if queue >= 3 { Compute } else { Graphics };
            let (l, o) = (lane.index(), lane.other().index());
            let mut needs: Option<(usize, u64)> = None;
            if !writers.is_empty() && next() % 3 == 0 {
                let which = (next() % writers.len() as u64) as usize;
                let value = which as u64 + 1;
                // Met on the CPU (the writer is issued, maybe still running): joins its point, never holds.
                assert!(!m.wait(queue, LABEL + which, value, value, true) || m.busy(queue));
                needs = Some(writers[which]);
            }
            let value_wait = needs.is_some();
            let t = match m.submit(queue, lane, value_wait, 0) {
                Admit::Now(t) => t,
                Admit::Held => continue,
            };
            issued[l] += 1;
            let v = issued[l];
            // What this submission waited for, plus what its lane's earlier submissions did.
            waited[l] = waited[l].max(t.waits[o]);
            if let Some((wl, wv)) = needs {
                if wl == o {
                    assert!(waited[l] >= wv, "seed {seed}: lane {l} value {v} follows lane {o} only to {} (writer {wv})", waited[l]);
                }
            }
            m.issued(t.queue, t.lane, t.epoch, t.waits, Some(v));
            // Sometimes the submission writes the next label.
            if next() % 4 == 0 {
                let index = writers.len();
                writers.push((l, v));
                let point = if l == 0 { [v, 0] } else { [0, v] };
                m.label_issued(LABEL + index, index as u64 + 1, point);
            }
        }
    }
}
