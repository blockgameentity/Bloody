//! Backlog merging of the model (`Model::merge_tail`).

use super::{Admit, Model, Next, QueueLane, QueueLane::{Compute, Graphics}};

#[test]
fn merged_payload_keeps_original_gate_until_issue() {
    let mut m = Model::new();
    assert!(m.wait(1, 5, 3, 0, true));
    assert!(matches!(m.submit(1, Graphics, false, vec![1]), Admit::Held));
    let gate = m.gate();
    assert_ne!(gate, 0);
    m.merge_tail(1, Graphics, false, false).unwrap().0.push(2);
    m.cpu_reached(5, 3);
    let Some(Next::Issue(t)) = m.next() else { panic!("missing ticket") };
    assert_eq!(t.payload, [1, 2]);
    assert!(!m.passed(gate));
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert!(m.passed(gate));
    assert!(m.next().is_none());
}

#[test]
fn no_merge_across_queue_lane_signal_or_wait() {
    let mut m = Model::new();
    m.wait(1, 5, 3, 0, true);
    m.submit(1, Graphics, false, 1);
    assert!(m.merge_tail(2, Graphics, false, false).is_none());
    assert!(m.merge_tail(1, Compute, false, false).is_none());
    assert!(m.merge_tail(1, Graphics, true, false).is_none());
    m.signal(1, 7, 1);
    assert!(m.merge_tail(1, Graphics, false, false).is_none());
    m.submit(1, Graphics, false, 2);
    m.wait(1, 8, 1, 0, true);
    assert!(m.merge_tail(1, Graphics, false, false).is_none());
    m.submit(1, Graphics, true, 3);
    assert!(m.merge_tail(1, Graphics, false, false).is_none());
}

#[test]
fn value_wait_merge_requires_both_precise_and_switch() {
    for (precise, allow, expect_merge) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, true, true),
    ] {
        let mut m = Model::new();
        m.set_precise(precise);
        m.submit_deferred(1, Graphics, true, vec![1u32], 2);
        let merged = m.merge_tail(1, Graphics, true, allow).is_some();
        assert_eq!(merged, expect_merge, "precise={precise} allow={allow}");
        if expect_merge {
            let (p, vw, epoch) = m.merge_tail(1, Graphics, false, true).unwrap();
            p.push(2);
            *vw |= false;
            assert!(epoch != 0);
            let Some(Next::Issue(t)) = m.next() else { panic!("issue") };
            assert_eq!(t.payload, [1, 2]);
            m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
        }
    }
    // Cross-lane/Wait/Signal/Run boundaries still block merging even when precise && allow.
    let mut m = Model::new();
    m.set_precise(true);
    m.submit_deferred(1, Graphics, true, vec![1u32], 1);
    m.wait(1, 9, 1, 0, true);
    assert!(m.merge_tail(1, Graphics, true, true).is_none(), "never across Wait");
    m.submit_deferred(1, Graphics, true, vec![2u32], 1);
    m.signal(1, 10, 1);
    assert!(m.merge_tail(1, Graphics, true, true).is_none(), "never across Signal");
    m.submit_deferred(1, Graphics, true, vec![3u32], 1);
    assert!(m.run_after(1, super::Callback::new(|_| {})).is_none());
    assert!(m.merge_tail(1, Graphics, true, true).is_none(), "never across Run");
    m.submit_deferred(1, Graphics, true, vec![4u32], 1);
    assert!(m.merge_tail(1, Compute, true, true).is_none(), "never across lane");
    assert!(m.merge_tail(2, Graphics, true, true).is_none(), "never across queue");
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OpPayload {
    ops: Vec<u32>,
    has_write: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Ops(usize, QueueLane, Vec<u32>, bool),
    Signal(usize, usize, u64),
    Run(usize, u32),
}

#[test]
fn randomised_merge_preserves_order_boundaries_writes_and_epochs() {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for trial in 0..200u32 {
        let precise = trial % 2 == 0;
        let allow_vw = (trial / 2) % 2 == 0;
        let mut ref_m: Model<OpPayload> = Model::new();
        let mut tst_m: Model<OpPayload> = Model::new();
        ref_m.set_precise(precise);
        tst_m.set_precise(precise);

        let mut seq = 1u32;
        let mut run_seq = 1u32;
        let mut fence_val = 1u64;
        let mut pending_fences: Vec<(usize, u64)> = Vec::new();
        let mut gates: Vec<(u64, u64)> = Vec::new();
        let mut ref_events: Vec<Event> = Vec::new();
        let mut tst_events: Vec<Event> = Vec::new();
        let mut ref_next_val = [1u64, 1u64];
        let mut tst_next_val = [1u64, 1u64];
        let mut merged_count = 0usize;

        let drain = |m: &mut Model<OpPayload>,
                     events: &mut Vec<Event>,
                     next_val: &mut [u64; 2]| {
            while let Some(n) = m.next() {
                match n {
                    Next::Issue(t) => {
                        if !precise && t.waits != [0, 0] {
                            let o = t.lane.other().index();
                            assert!(t.waits[o] <= m.lane_issued(t.lane.other()));
                        }
                        let v = next_val[t.lane.index()];
                        next_val[t.lane.index()] += 1;
                        events.push(Event::Ops(t.queue, t.lane, t.payload.ops, t.payload.has_write));
                        m.issued(t.queue, t.lane, t.epoch, t.waits, Some(v));
                    }
                    Next::Tell { fence, value, .. } => {
                        // Queue id unknown on Next::Tell; record under 0 and compare per-fence ordering too.
                        events.push(Event::Signal(0, fence, value));
                    }
                    Next::Run(cb, _) => {
                        cb.call([0, 0]);
                        events.push(Event::Run(0, 0));
                    }
                }
            }
        };

        for _ in 0..80 {
            let q = 1 + (next_u64() % 3) as usize;
            let action = next_u64() % 10;
            match action {
                0..=5 => {
                    let lane = if next_u64() % 2 == 0 { QueueLane::Graphics } else { QueueLane::Compute };
                    let vw = next_u64() % 3 != 0; // ~67% value_wait, matching w254
                    let has_write = next_u64() % 3 == 0;
                    let w = 1 + (next_u64() % 5);
                    let id = seq;
                    seq += 1;

                    let p_ref = OpPayload { ops: vec![id], has_write };
                    ref_m.submit_deferred(q, lane, vw, p_ref, w);

                    let p_tst = OpPayload { ops: vec![id], has_write };
                    let mut did_merge = false;
                    if let Some((prev, prev_vw, epoch)) = tst_m.merge_tail(q, lane, vw, allow_vw)
                        && !prev.has_write
                        && prev.ops.len() + p_tst.ops.len() <= 6
                    {
                        assert!(precise && allow_vw || (!vw && !*prev_vw));
                        prev.ops.extend_from_slice(&p_tst.ops);
                        prev.has_write = p_tst.has_write;
                        *prev_vw |= vw;
                        tst_m.charge_merge(epoch, w);
                        did_merge = true;
                        merged_count += 1;
                    }
                    if !did_merge {
                        tst_m.submit_deferred(q, lane, vw, p_tst, w);
                    }
                    assert_eq!(tst_m.unissued().1, ref_m.unissued().1, "total slice weight matches");
                    assert!(tst_m.unissued().0 <= ref_m.unissued().0);
                }
                6 => {
                    let f = 10 + (next_u64() % 3) as usize;
                    let v = fence_val;
                    fence_val += 1;
                    let _ = ref_m.signal(q, f, v);
                    let _ = tst_m.signal(q, f, v);
                }
                7 => {
                    let f = 10 + (next_u64() % 3) as usize;
                    let v = fence_val + (next_u64() % 2);
                    ref_m.wait(q, f, v, 0, true);
                    tst_m.wait(q, f, v, 0, true);
                    pending_fences.push((f, v));
                }
                8 => {
                    let rid = run_seq;
                    run_seq += 1;
                    if let Some(cb) = ref_m.run_after(q, super::Callback::new(|_| {})) {
                        cb.call([0, 0]);
                        ref_events.push(Event::Run(q, rid));
                    }
                    if let Some(cb) = tst_m.run_after(q, super::Callback::new(|_| {})) {
                        cb.call([0, 0]);
                        tst_events.push(Event::Run(q, rid));
                    }
                }
                _ => {
                    if let Some((f, v)) = pending_fences.pop() {
                        ref_m.cpu_reached(f, v);
                        tst_m.cpu_reached(f, v);
                    }
                    gates.push((ref_m.gate(), tst_m.gate()));
                    drain(&mut ref_m, &mut ref_events, &mut ref_next_val);
                    drain(&mut tst_m, &mut tst_events, &mut tst_next_val);
                }
            }
        }

        for (f, v) in pending_fences.drain(..) {
            ref_m.cpu_reached(f, v);
            tst_m.cpu_reached(f, v);
        }
        ref_m.force_release(1);
        ref_m.force_release(2);
        ref_m.force_release(3);
        tst_m.force_release(1);
        tst_m.force_release(2);
        tst_m.force_release(3);
        drain(&mut ref_m, &mut ref_events, &mut ref_next_val);
        drain(&mut tst_m, &mut tst_events, &mut tst_next_val);

        assert_eq!(ref_m.unissued(), (0, 0));
        assert_eq!(tst_m.unissued(), (0, 0));
        for (rg, tg) in gates {
            assert!(ref_m.passed(rg));
            assert!(tst_m.passed(tg));
        }

        // Per-queue op order and write boundaries must match exactly, and every fence
        // signal emitted from the backlog must match as a set.
        let by_queue = |evs: &[Event]| -> [Vec<(QueueLane, u32, bool)>; 4] {
            let mut out: [Vec<(QueueLane, u32, bool)>; 4] = Default::default();
            for e in evs {
                if let Event::Ops(q, lane, ops, has_write) = e {
                    for (i, &op) in ops.iter().enumerate() {
                        let is_last_write = *has_write && i + 1 == ops.len();
                        out[*q].push((*lane, op, is_last_write));
                    }
                }
            }
            out
        };
        assert_eq!(by_queue(&tst_events), by_queue(&ref_events), "trial={trial} precise={precise} allow_vw={allow_vw} merged={merged_count}");
        let mut ref_sigs: Vec<_> = ref_events.iter().filter_map(|e| match e { Event::Signal(_, f, v) => Some((*f, *v)), _ => None }).collect();
        let mut tst_sigs: Vec<_> = tst_events.iter().filter_map(|e| match e { Event::Signal(_, f, v) => Some((*f, *v)), _ => None }).collect();
        ref_sigs.sort();
        tst_sigs.sort();
        assert_eq!(tst_sigs, ref_sigs, "trial={trial} signals must match");
        let ref_runs = ref_events.iter().filter(|e| matches!(e, Event::Run(..))).count();
        let tst_runs = tst_events.iter().filter(|e| matches!(e, Event::Run(..))).count();
        assert_eq!(tst_runs, ref_runs, "trial={trial} run count must match");
        if precise && allow_vw {
            assert!(merged_count > 0 || trial > 10, "expected merges when precise && allow_vw");
        }
    }
}

#[test]
fn merged_weight_follows_one_epoch_through_issue_or_drop() {
    for drop_queue in [false, true] {
        let mut m = Model::new();
        m.submit_deferred(1, Graphics, false, (), 10);
        let (_, _, epoch) = m.merge_tail(1, Graphics, false, false).unwrap();
        m.charge_merge(epoch, 7);
        assert_eq!(m.unissued(), (1, 17));
        assert!(m.over_cap(4, 2, 20));
        assert!(!m.over_cap(3, 2, 20));
        if drop_queue {
            m.forget_queue(1);
        } else {
            let Some(Next::Issue(t)) = m.next() else { panic!("missing ticket") };
            assert_eq!(m.unissued(), (1, 17));
            m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
        }
        assert_eq!(m.unissued(), (0, 0));
    }
}
