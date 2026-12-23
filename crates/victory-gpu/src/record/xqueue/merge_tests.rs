//! `VICTORY_SUBMIT_MERGE`: adjacent unissued submissions of one queue become one, through
//! `submit_pending_in` with an explicit [`Mode`] (no process switches).

use victory_vulkan::stream::{Command, Stream};

use super::live::{Live, Mode};
use crate::queue_issue::Pending;
use crate::record::submit2::QueueLane;

const Q: usize = 0x1000;
const FENCE: usize = 0xF000;

fn pending(lists: usize, offset: u64) -> Pending {
    Pending {
        streams: (0..lists).map(|_| Stream::from_commands(vec![Command::Dispatch { x: 1, y: 1, z: 1 }])).collect(),
        lists,
        queue_kind: 3,
        slices: vec![(0, offset)],
        enter_us: None,
        between_us: 0,
        planned_us: 0,
        writes: vec![],
        skin: vec![],
        tile_writes: None,
        stamp_ticket: 0,
    }
}

fn mode(merge: bool, max_lists: usize) -> Mode {
    Mode { asynchronous: false, copy_coalesce: false, merge, max_lists }
}

/// A model that issues nothing by itself: the first submission stays "issuing", so later ones queue.
fn live() -> &'static Live<Pending> {
    Box::leak(Box::new(Live::new(true, |_| {}, |_, _, _| {})))
}

fn tail(l: &'static Live<Pending>) -> Option<(usize, usize, usize)> {
    l.with_tail(Q, QueueLane::Graphics, |p| (p.lists, p.streams.len(), p.slices.len()))
}

#[test]
fn queued_neighbours_join_and_the_first_issues_alone() {
    let l = live();
    let m = mode(true, 24);
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(2, 1)).is_some());
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(3, 2)).is_none());
    assert_eq!(tail(l), Some((3, 3, 1)));
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(4, 3)).is_none());
    assert_eq!(tail(l), Some((7, 7, 2)), "lists, streams and slices of both, in order");
}

#[test]
fn off_means_one_submission_each() {
    let l = live();
    let m = mode(false, 24);
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 1)).is_some());
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 2)).is_none());
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 3)).is_none());
    assert_eq!(tail(l), Some((1, 1, 1)), "the tail is still the third submission alone");
}

#[test]
fn the_list_cap_starts_a_new_submission() {
    let l = live();
    let m = mode(true, 4);
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 1)).is_some());
    l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(2, 2));
    l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(2, 3));
    assert_eq!(tail(l), Some((4, 4, 2)));
    l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 4));
    assert_eq!(tail(l), Some((1, 1, 1)), "past the cap: a submission of its own");
}

#[test]
fn a_wait_or_a_signal_between_submissions_stops_the_merge() {
    let l = live();
    let m = mode(true, 24);
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 1)).is_some());
    l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 2));
    l.signal(Q, FENCE, 5);
    l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 3));
    assert_eq!(tail(l), Some((1, 1, 1)), "a signal between them keeps them apart");
    l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 4));
    assert_eq!(tail(l), Some((2, 2, 2)), "after it, neighbours join again");
}

#[test]
fn a_value_wait_submission_never_merges_either_way() {
    let l = live();
    let m = mode(true, 24);
    assert!(l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 1)).is_some());
    l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 2));
    l.submit_pending_in(m, Q, QueueLane::Graphics, true, pending(1, 3));
    assert_eq!(l.with_tail(Q, QueueLane::Graphics, |_| ()), None, "a value-wait tail is no merge target");
    l.submit_pending_in(m, Q, QueueLane::Graphics, false, pending(1, 4));
}

#[test]
fn async_merge_charges_every_slice_and_stops_at_callbacks() {
    let l = live();
    let lane = QueueLane::Graphics;
    // Keep the worker off this queue while we inspect its backlog.
    assert!(l.submit_pending_in(mode(false, 24), Q, lane, false, pending(1, 0)).is_some());
    let m = Mode { asynchronous: true, ..mode(true, 24) };
    for i in 1..=3 {
        l.submit_pending_in(m, Q, lane, false, pending(1, i));
    }
    assert_eq!(tail(l), Some((3, 3, 3)));
    assert_eq!(l.unissued(), (1, 6), "one slice plus one per call");
    l.run_after(Q, |_| {});
    l.submit_pending_in(m, Q, lane, false, pending(1, 4));
    assert_eq!(tail(l), Some((1, 1, 1)));
    assert_eq!(l.unissued(), (2, 8));
}
