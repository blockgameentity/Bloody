use victory_vulkan::stream::{Command, Stream};

use super::{HoldItem, ListInput, SegmentSink, is_state_only, met_in_writes, submit_planned};
use crate::queue::Written;
use crate::queue_issue::Pending;
use crate::record::QueueLane;

#[derive(Clone, Copy)]
struct TestWait {
    seq: u64,
    addr: u64,
    value: u64,
    met: bool,
    now: u64,
}

impl TestWait {
    fn label_fence(addr: u64) -> usize {
        (addr | (1 << 63)) as usize
    }
}

impl HoldItem for TestWait {
    fn seq(&self) -> u64 {
        self.seq
    }
    fn is_met(&self) -> bool {
        self.met
    }
    fn hold_now(&self) -> (usize, u64, u64) {
        (Self::label_fence(self.addr), self.value, self.now)
    }
    fn holds_for_written(&self, value: u64) -> bool {
        value >= self.value
    }
}

#[derive(Default)]
struct RecordingSink {
    completed: Option<u64>,
    waits: Vec<(usize, u64, u64)>,
    segments: Vec<Pending>,
    carried: Vec<(Vec<(u32, u64)>, QueueLane, u64)>,
    precise: bool,
    known: bool,
}

impl SegmentSink for RecordingSink {
    fn completed_for(&self, _: QueueLane) -> Option<u64> {
        self.completed
    }
    fn carry_slices(&mut self, slices: &[(u32, u64)], lane: QueueLane, done: u64) {
        self.carried.push((slices.to_vec(), lane, done));
    }
    fn queue_wait(&mut self, fence: usize, value: u64, now: u64) {
        self.waits.push((fence, value, now));
    }
    fn label_points(&self) -> bool {
        self.precise
    }
    fn label_known(&self, _: usize, _: u64) -> bool {
        self.known
    }
    fn issue_segment(&mut self, pending: Pending) {
        self.segments.push(pending);
    }
}

fn draw_stream() -> Stream {
    let mut s = Stream::new();
    s.push(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    s
}

#[test]
fn state_only_streams_are_classified_conservatively() {
    let empty = Stream::new();
    assert!(is_state_only(&empty));

    let mut state = Stream::new();
    state.push(Command::SetStencilReference(1));
    state.push(Command::SetViewport(Vec::new()));
    state.push(Command::SetScissor(Vec::new()));
    assert!(is_state_only(&state));

    let draw = draw_stream();
    assert!(!is_state_only(&draw));

    let barrier = Stream::from_commands(vec![Command::Barrier(Vec::new())]);
    assert!(!is_state_only(&barrier));
}

#[test]
fn adjacent_lists_waiting_on_same_or_lower_fence_value_coalesce() {
    let addr = 0x1000_0000u64;
    let inputs = vec![
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 1, addr, value: 10, met: false, now: 5 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 2, addr, value: 10, met: false, now: 5 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 3, addr, value: 8, met: false, now: 5 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, vec![(1, 99)], None, 0);
    assert_eq!(cuts, 0);
    assert_eq!(sink.waits.len(), 1, "coalesced into one xqueue wait");
    assert_eq!(sink.segments.len(), 1, "coalesced into one Vulkan submission");
    assert_eq!(sink.segments[0].streams.len(), 3);
    assert_eq!(sink.segments[0].slices, vec![(1, 99)]);
}

#[test]
fn higher_wait_or_intervening_lower_write_splits_when_required() {
    let addr = 0x2000_0000u64;
    // Wait >= 10, draw, then write 5 (invalidates active hold), then wait >= 8, draw -> must cut.
    let inputs = vec![
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 1, addr, value: 10, met: false, now: 0 }],
            ordered_writes: vec![(addr, Written::Value(5), 8, 2)],
            skin: Vec::new(),
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 3, addr, value: 8, met: false, now: 5 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, Vec::new(), None, 0);
    assert_eq!(cuts, 1);
    assert_eq!(sink.waits.len(), 2);
    assert_eq!(sink.segments.len(), 2);
}

#[test]
fn local_segment_write_satisfies_later_wait_without_cutting() {
    let addr = 0x3000_0000u64;
    let wait = TestWait { seq: 3, addr, value: 12, met: false, now: 0 };
    assert!(met_in_writes(&[(addr, Written::Value(12), 8)], addr, &wait));
    assert!(!met_in_writes(&[(addr, Written::GpuTimestamp, 8)], addr, &wait));

    let inputs = vec![
        ListInput {
            stream: draw_stream(),
            waits: Vec::new(),
            ordered_writes: vec![(addr, Written::Value(12), 8, 1)],
            skin: Vec::new(),
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![wait],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, Vec::new(), None, 0);
    assert_eq!(cuts, 0);
    assert!(sink.waits.is_empty());
    assert_eq!(sink.segments.len(), 1);
}

#[test]
fn timestamp_only_empty_segment_does_not_force_split_before_wait() {
    let addr = 0x4000_0000u64;
    let inputs = vec![
        ListInput {
            stream: Stream::new(),
            waits: Vec::new(),
            ordered_writes: vec![(0x5000, Written::GpuTimestamp, 8, 1)],
            skin: Vec::new(),
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 2, addr, value: 4, met: false, now: 0 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, Vec::new(), None, 0);
    assert_eq!(cuts, 0);
    assert_eq!(sink.segments.len(), 1);
    assert_eq!(sink.segments[0].writes.len(), 1);
}

#[test]
fn trailing_state_only_list_after_cut_still_delivers_slices() {
    let addr = 0x6000_0000u64;
    let mut state = Stream::new();
    state.push(Command::SetStencilReference(7));
    let inputs = vec![
        ListInput {
            stream: draw_stream(),
            waits: Vec::new(),
            ordered_writes: Vec::new(),
            skin: Vec::new(),
        },
        ListInput {
            stream: state,
            waits: vec![TestWait { seq: 2, addr, value: 9, met: false, now: 0 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, vec![(3, 42)], None, 0);
    assert_eq!(cuts, 1);
    assert_eq!(sink.segments.len(), 2);
    assert!(sink.segments[0].slices.is_empty());
    assert_eq!(sink.segments[1].slices, vec![(3, 42)]);
}

#[test]
fn already_met_waits_do_not_block_empty_slice_carry() {
    let inputs = vec![ListInput {
        stream: Stream::new(),
        waits: vec![TestWait { seq: 1, addr: 0x7000_0000, value: 1, met: true, now: 1 }],
        ordered_writes: Vec::new(),
        skin: Vec::new(),
    }];
    let mut sink = RecordingSink { completed: Some(11), ..Default::default() };
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, vec![(2, 77)], None, 0);
    assert_eq!(cuts, 0);
    assert!(sink.segments.is_empty());
    assert_eq!(sink.carried, vec![(vec![(2, 77)], QueueLane::Graphics, 11)]);
}

#[test]
fn a_met_wait_is_joined_to_its_label_point_only_with_label_points() {
    let addr = 0x6000_0000u64;
    let list = |met: bool, now: u64| ListInput {
        stream: draw_stream(),
        waits: vec![TestWait { seq: 1, addr, value: 7, met, now }],
        ordered_writes: Vec::new(),
        skin: Vec::new(),
    };
    // Off: a wait the memory already meets is skipped (the single lane runs in order).
    let mut off = RecordingSink::default();
    assert_eq!(submit_planned(&mut off, QueueLane::Compute, 2, true, vec![list(true, 9)], Vec::new(), None, 0), 0);
    assert!(off.waits.is_empty());
    // On: it still goes to the model, which joins the point of the write that met it; it never cuts
    // the submission (the value is there, so the queue cannot hold).
    let mut on = RecordingSink { precise: true, ..Default::default() };
    assert_eq!(submit_planned(&mut on, QueueLane::Compute, 2, true, vec![list(true, 9)], Vec::new(), None, 0), 0);
    assert_eq!(on.waits, vec![(TestWait::label_fence(addr), 7, 9)]);
    assert_eq!(on.segments.len(), 1);
    // A met wait whose second read no longer reaches the value is left alone (never a hold from here).
    let mut raced = RecordingSink { precise: true, ..Default::default() };
    submit_planned(&mut raced, QueueLane::Compute, 2, true, vec![list(true, 3)], Vec::new(), None, 0);
    assert!(raced.waits.is_empty());
    // An unmet wait still holds in both modes, and is not counted twice.
    let mut unmet = RecordingSink { precise: true, ..Default::default() };
    submit_planned(&mut unmet, QueueLane::Compute, 2, true, vec![list(false, 3)], Vec::new(), None, 0);
    assert_eq!(unmet.waits.len(), 1);
}

/// A write that reaches the wait was issued but memory does not show it yet (the title is told when the
/// GPU has run it): the wait joins its point, never cuts the submission and never holds.
#[test]
fn a_wait_a_recorded_write_reaches_is_joined_not_cut() {
    let addr = 0x6100_0000u64;
    let list = |streams: usize| -> Vec<ListInput<TestWait>> {
        (0..streams)
            .map(|i| ListInput {
                stream: draw_stream(),
                waits: if i == 1 { vec![TestWait { seq: 1, addr, value: 7, met: false, now: 3 }] } else { Vec::new() },
                ordered_writes: Vec::new(),
                skin: Vec::new(),
            })
            .collect()
    };
    let mut known = RecordingSink { precise: true, known: true, ..Default::default() };
    assert_eq!(submit_planned(&mut known, QueueLane::Graphics, 0, true, list(2), Vec::new(), None, 0), 0, "no cut");
    assert_eq!(known.segments.len(), 1, "one Vulkan submission");
    assert_eq!(known.waits, vec![(TestWait::label_fence(addr), 7, 3)], "joined, with the value memory has");
    // The writer is not issued: it cuts the submission and holds, as before.
    let mut unknown = RecordingSink { precise: true, ..Default::default() };
    assert_eq!(submit_planned(&mut unknown, QueueLane::Graphics, 0, true, list(2), Vec::new(), None, 0), 1);
    assert_eq!(unknown.segments.len(), 2);
    // With label points off a known write changes nothing (the sink says so).
    let mut off = RecordingSink { known: true, ..Default::default() };
    assert_eq!(submit_planned(&mut off, QueueLane::Graphics, 0, true, list(2), Vec::new(), None, 0), 1);
}
