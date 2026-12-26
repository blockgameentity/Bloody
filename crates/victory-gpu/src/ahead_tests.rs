use super::*;
use crate::record::xqueue::model::{Admit, Next};
use victory_vulkan::stream::Command;

const LANE: QueueLane = QueueLane::Graphics;

fn pending(lists: usize) -> Pending {
    Pending {
        streams: (0..lists).map(|_| Stream::from_commands(vec![Command::Dispatch { x: 1, y: 1, z: 1 }])).collect(),
        lists,
        queue_kind: 3,
        slices: vec![], tables: None, heap_writes: Default::default(),
        enter_us: None,
        between_us: 0,
        planned_us: 0,
        writes: vec![],
        skin: vec![],
        tile_writes: None,
        stamp_ticket: 0,
        ahead: None,
        called: Default::default(),
    }
}

fn next(m: &mut Model<Pending>) -> Ticket<Pending> {
    match m.next() {
        Some(Next::Issue(t)) => t,
        _ => panic!("a submission"),
    }
}

fn issue(m: &mut Model<Pending>, t: Ticket<Pending>, value: u64) -> usize {
    let streams = match t.payload.ahead {
        Some(marked) => marked.take().0,
        None => t.payload.streams,
    };
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(value));
    streams.len()
}

fn backlog(n: usize) -> Model<Pending> {
    let mut m = Model::new();
    for i in 0..n {
        m.submit_deferred(1, LANE, false, pending(i + 1), 1);
    }
    m
}

#[test]
fn the_switch_is_off_unless_it_names_a_window() {
    assert_eq!([None, Some("0"), Some("x"), Some(" 4 "), Some("99")].map(setting), [0, 0, 0, 4, 16]);
}

#[test]
fn the_window_slides_one_submission_at_a_time_and_leaves_the_last_alone() {
    let mut m = backlog(6);
    let mut marks = Vec::new();
    for value in 1..=6 {
        let mut t = next(&mut m);
        let marked = mark_window(3, &mut m, &mut t).map(|(s, restart)| (s.len(), restart));
        marks.push((marked, t.payload.ahead.is_some()));
        assert_eq!(issue(&mut m, t, value), value as usize, "the streams come back");
    }
    let want = [
        (Some((3, true)), true),
        (Some((1, false)), true),
        (Some((1, false)), true),
        // Only the last is left behind it, which a later call may still be merged into.
        (None, true),
        (None, true),
        (None, false),
    ];
    assert_eq!(marks, want);
    assert_eq!(OUT.load(Relaxed), 0);
}

#[test]
fn nothing_is_marked_while_an_overtaken_window_runs_out() {
    let mut m = backlog(5);
    let mut t = next(&mut m);
    assert_eq!(mark_window(3, &mut m, &mut t).map(|s| s.0.len()), Some(3));
    issue(&mut m, t, 1);
    // A submission nobody planned for goes first.
    let Admit::Now(mut other) = m.submit(2, LANE, false, pending(1)) else { panic!() };
    assert!(mark_window(3, &mut m, &mut other).is_none());
    issue(&mut m, other, 2);
    for value in 3..5 {
        let mut t = next(&mut m);
        assert!(t.payload.ahead.is_some() && mark_window(3, &mut m, &mut t).is_none());
        issue(&mut m, t, value);
    }
    for _ in 0..3 {
        m.submit_deferred(1, LANE, false, pending(1), 1);
    }
    let mut t = next(&mut m);
    assert!(mark_window(3, &mut m, &mut t).is_some_and(|s| s.1), "a new chain, from what is issued");
}

#[test]
fn a_released_queue_leaves_the_worker_nothing_to_plan() {
    let mut m = backlog(4);
    let mut t = next(&mut m);
    let (specs, _) = mark_window(4, &mut m, &mut t).unwrap();
    m.forget_queue(1);
    assert_eq!(specs.iter().filter(|s| matches!(*s.0.lock(), Stage::Gone)).count(), specs.len() - 1);
    assert_eq!(OUT.load(Relaxed), 1, "the one being issued");
}

#[test]
fn a_window_closed_in_the_middle_drains_in_order_and_opens_again() {
    let mut m = backlog(9);
    let mut seen = Vec::new();
    // The in-run A/B turns the switch off with two marked ahead and on again once they are gone, then off and on while some are out.
    for (value, depth) in [4, 0, 0, 0, 4, 0, 4, 4, 0].into_iter().enumerate() {
        let value = value as u64 + 1;
        let mut t = next(&mut m);
        let ahead = t.payload.ahead.is_some();
        let new = mark_window(depth, &mut m, &mut t).map(|(s, restart)| (s.len(), restart));
        if depth == 0 {
            assert!(new.is_none(), "submission {value}: nothing new is marked");
        }
        seen.push((ahead, new));
        assert_eq!(issue(&mut m, t, value), value as usize, "every submission keeps its lists and its turn");
    }
    let want = [
        (false, Some((4, true))),
        (true, None),
        (true, None),
        (true, None),
        // Nothing was out: a new chain, from what is issued.
        (false, Some((4, true))),
        (true, None),
        // Two are still out and nothing went past them: the chain goes on.
        (true, None),
        (true, None),
        (false, None),
    ];
    assert_eq!(seen, want);
    assert_eq!(OUT.load(Relaxed), 0);
}

#[test]
fn what_was_not_marked_while_closed_starts_a_new_chain() {
    let mut m = backlog(3);
    let mut t = next(&mut m);
    assert_eq!(mark_window(2, &mut m, &mut t).map(|s| s.0.len()), Some(2));
    issue(&mut m, t, 1);
    // Closed: a submission nobody marked overtakes the marked one.
    let Admit::Now(mut other) = m.submit(2, LANE, false, pending(1)) else { panic!() };
    assert!(mark_window(0, &mut m, &mut other).is_none());
    issue(&mut m, other, 2);
    assert!(STALE.load(Relaxed), "seen although the window is closed");
    let mut t = next(&mut m);
    assert!(t.payload.ahead.is_some() && mark_window(4, &mut m, &mut t).is_none(), "open again, but not on that chain");
    issue(&mut m, t, 3);
    assert_eq!(OUT.load(Relaxed), 0);
}
