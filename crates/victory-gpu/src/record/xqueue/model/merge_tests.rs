//! Backlog merging of the model (`Model::merge_tail`).

use super::{Admit, Model, Next, QueueLane::{Compute, Graphics}};

#[test]
fn merged_payload_keeps_original_gate_until_issue() {
    let mut m = Model::new();
    assert!(m.wait(1, 5, 3, 0, true));
    assert!(matches!(m.submit(1, Graphics, false, vec![1]), Admit::Held));
    let gate = m.gate();
    assert_ne!(gate, 0);
    m.merge_tail(1, Graphics, false).unwrap().0.push(2);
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
    assert!(m.merge_tail(2, Graphics, false).is_none());
    assert!(m.merge_tail(1, Compute, false).is_none());
    assert!(m.merge_tail(1, Graphics, true).is_none());
    m.signal(1, 7, 1);
    assert!(m.merge_tail(1, Graphics, false).is_none());
    m.submit(1, Graphics, false, 2);
    m.wait(1, 8, 1, 0, true);
    assert!(m.merge_tail(1, Graphics, false).is_none());
    m.submit(1, Graphics, true, 3);
    assert!(m.merge_tail(1, Graphics, false).is_none());
}

#[test]
fn merged_weight_follows_one_epoch_through_issue_or_drop() {
    for drop_queue in [false, true] {
        let mut m = Model::new();
        m.submit_deferred(1, Graphics, false, (), 10);
        let (_, epoch) = m.merge_tail(1, Graphics, false).unwrap();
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
