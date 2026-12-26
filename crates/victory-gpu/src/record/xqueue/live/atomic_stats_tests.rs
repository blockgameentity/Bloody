use super::*;

#[test]
fn atomic_stats_roundtrip_all_fields() {
    let s = Stats {
        signals: 1,
        waits: 2,
        wait_before_signal: 3,
        holds: 4,
        held_items: 5,
        resolved_by_signal: 6,
        resolved_by_cpu: 7,
        resolved_by_force: 8,
        unheld_waits: 9,
        cross_waits: 10,
        waits_elided: 11,
        value_waits: 12,
        dropped_items: 13,
    };
    let a = AtomicStats::new();
    a.store(s);
    assert_eq!(a.load(), s);
}

#[test]
fn atomic_label_stats_roundtrip_all_fields() {
    let s = super::super::model::LabelStats {
        gpu_waits: 1,
        holds_wide: 2,
        holds_fence: 3,
        holds_off: 4,
        holds_no_writer: 5,
        holds_value_pending: 6,
        resolved_at_wait: 7,
        evicted: 8,
    };
    let a = labels::AtomicLabelStats::new();
    a.store(s);
    let got = a.load();
    assert_eq!(got.gpu_waits, 1);
    assert_eq!(got.holds_wide, 2);
    assert_eq!(got.holds_fence, 3);
    assert_eq!(got.holds_off, 4);
    assert_eq!(got.holds_no_writer, 5);
    assert_eq!(got.holds_value_pending, 6);
    assert_eq!(got.resolved_at_wait, 7);
    assert_eq!(got.evicted, 8);
}

#[test]
fn model_hold_and_ready_helpers_match_holds_vec() {
    let mut m: Model<u8> = Model::new();
    assert!(!m.has_holds());
    assert_eq!(m.hold_count(), 0);
    assert!(!m.is_held(1));
    assert!(!m.has_ready());

    assert!(m.wait(1, 100, 5, 0, true));
    assert!(m.has_holds());
    assert_eq!(m.hold_count(), 1);
    assert!(m.is_held(1));
    assert!(!m.is_held(2));
    assert_eq!(m.holds().len(), 1);

    assert!(matches!(m.submit(1, QueueLane::Graphics, false, 7), Admit::Held));
    assert!(!m.has_ready());
    assert_eq!(m.cpu_reached(100, 5), 1);
    assert!(!m.has_holds());
    assert_eq!(m.hold_count(), 0);
    assert!(!m.is_held(1));
    assert!(m.has_ready());
}
