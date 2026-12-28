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
            tables: None,
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 2, addr, value: 10, met: false, now: 5 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 3, addr, value: 8, met: false, now: 5 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, vec![(1, 99)], Default::default(), None, 0);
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
            tables: None,
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 3, addr, value: 8, met: false, now: 5 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, Vec::new(), Default::default(), None, 0);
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
            tables: None,
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![wait],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, Vec::new(), Default::default(), None, 0);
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
            tables: None,
        },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 2, addr, value: 4, met: false, now: 0 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, Vec::new(), Default::default(), None, 0);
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
            tables: None,
        },
        ListInput {
            stream: state,
            waits: vec![TestWait { seq: 2, addr, value: 9, met: false, now: 0 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        },
    ];
    let mut sink = RecordingSink::default();
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, vec![(3, 42)], Default::default(), None, 0);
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
        tables: None,
    }];
    let mut sink = RecordingSink { completed: Some(11), ..Default::default() };
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, vec![(2, 77)], Default::default(), None, 0);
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
        tables: None,
    };
    // Off: a wait the memory already meets is skipped (the single lane runs in order).
    let mut off = RecordingSink::default();
    assert_eq!(submit_planned(&mut off, QueueLane::Compute, 2, true, vec![list(true, 9)], Vec::new(), Default::default(), None, 0), 0);
    assert!(off.waits.is_empty());
    // On: it still goes to the model, which joins the point of the write that met it; it never cuts
    // the submission (the value is there, so the queue cannot hold).
    let mut on = RecordingSink { precise: true, ..Default::default() };
    assert_eq!(submit_planned(&mut on, QueueLane::Compute, 2, true, vec![list(true, 9)], Vec::new(), Default::default(), None, 0), 0);
    assert_eq!(on.waits, vec![(TestWait::label_fence(addr), 7, 9)]);
    assert_eq!(on.segments.len(), 1);
    // A met wait whose second read no longer reaches the value is left alone (never a hold from here).
    let mut raced = RecordingSink { precise: true, ..Default::default() };
    submit_planned(&mut raced, QueueLane::Compute, 2, true, vec![list(true, 3)], Vec::new(), Default::default(), None, 0);
    assert!(raced.waits.is_empty());
    // An unmet wait still holds in both modes, and is not counted twice.
    let mut unmet = RecordingSink { precise: true, ..Default::default() };
    submit_planned(&mut unmet, QueueLane::Compute, 2, true, vec![list(false, 3)], Vec::new(), Default::default(), None, 0);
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
                tables: None,
            })
            .collect()
    };
    let mut known = RecordingSink { precise: true, known: true, ..Default::default() };
    assert_eq!(submit_planned(&mut known, QueueLane::Graphics, 0, true, list(2), Vec::new(), Default::default(), None, 0), 0, "no cut");
    assert_eq!(known.segments.len(), 1, "one Vulkan submission");
    assert_eq!(known.waits, vec![(TestWait::label_fence(addr), 7, 3)], "joined, with the value memory has");
    // The writer is not issued: it cuts the submission and holds, as before.
    let mut unknown = RecordingSink { precise: true, ..Default::default() };
    assert_eq!(submit_planned(&mut unknown, QueueLane::Graphics, 0, true, list(2), Vec::new(), Default::default(), None, 0), 1);
    assert_eq!(unknown.segments.len(), 2);
    // With label points off a known write changes nothing (the sink says so).
    let mut off = RecordingSink { known: true, ..Default::default() };
    assert_eq!(submit_planned(&mut off, QueueLane::Graphics, 0, true, list(2), Vec::new(), Default::default(), None, 0), 1);
}

/// What a queue is handed, in order: a hold, or the label writes of one issued segment.
enum Handed {
    Wait(usize, u64),
    Writes(Vec<(u64, u64)>, usize),
}

#[derive(Default)]
struct OrderSink(Vec<Handed>);

impl SegmentSink for OrderSink {
    fn completed_for(&self, _: QueueLane) -> Option<u64> {
        Some(1)
    }
    fn carry_slices(&mut self, _: &[(u32, u64)], _: QueueLane, _: u64) {}
    fn queue_wait(&mut self, fence: usize, value: u64, _: u64) {
        self.0.push(Handed::Wait(fence, value));
    }
    fn issue_segment(&mut self, pending: Pending) {
        let writes = pending.writes.iter().map(|&(at, what, _)| match what {
            Written::Value(v) => (at, v),
            _ => unreachable!("only values are recorded here"),
        });
        let commands = pending.streams.iter().map(Stream::len).sum();
        self.0.push(Handed::Writes(writes.collect(), commands));
    }
}

/// The `VICTORY_FREE_HOOKS` window submits lists with empty streams: over random lists of label writes
/// and value waits, every write is handed over once, in recorded order, with no command, and a write
/// recorded after an unmet wait never goes before the queue holds for that wait (or an earlier write
/// already reaches it).
#[test]
fn free_submissions_hand_over_labels_and_waits_in_recorded_order() {
    let mut x = 0x9e37_79b9_u64;
    let mut next = |n: u64| {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (x >> 33) % n
    };
    let labels = [0x1000_u64, 0x2000, 0x3000];
    for round in 0..500 {
        let mut seq = 0;
        // Recorded order over all lists: `Ok` a write, `Err` a wait.
        let mut recorded: Vec<Result<(u64, u64), (u64, u64, bool)>> = Vec::new();
        let inputs: Vec<ListInput<TestWait>> = (0..1 + next(6))
            .map(|_| {
                let (mut waits, mut ordered_writes) = (Vec::new(), Vec::new());
                for _ in 0..next(6) {
                    seq += 1;
                    let (addr, value) = (labels[next(3) as usize], next(8));
                    if next(2) == 0 {
                        ordered_writes.push((addr, Written::Value(value), 8, seq));
                        recorded.push(Ok((addr, value)));
                    } else {
                        let met = next(4) == 0;
                        waits.push(TestWait { seq, addr, value, met, now: 0 });
                        recorded.push(Err((addr, value, met)));
                    }
                }
                ListInput { stream: Stream::new(), waits, ordered_writes, skin: Vec::new(), tables: None }
            })
            .collect();
        let mut sink = OrderSink::default();
        submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, Vec::new(), Default::default(), None, 0);

        let mut issued = Vec::new();
        // For each issued write, how many hand-overs came before its segment.
        let mut at = Vec::new();
        for (i, handed) in sink.0.iter().enumerate() {
            if let Handed::Writes(writes, commands) = handed {
                assert_eq!(*commands, 0, "round {round}: a free submission carries no command");
                for &w in writes {
                    issued.push(w);
                    at.push(i);
                }
            }
        }
        let writes: Vec<(u64, u64)> = recorded.iter().filter_map(|r| r.ok()).collect();
        assert_eq!(issued, writes, "round {round}");

        let mut before = 0;
        for (i, event) in recorded.iter().enumerate() {
            let &Err((addr, value, met)) = event else {
                before += 1;
                continue;
            };
            let reached = recorded[..i].iter().filter_map(|r| r.ok()).rfind(|&(a, _)| a == addr).is_some_and(|(_, v)| v >= value);
            if met || reached || before == writes.len() {
                continue;
            }
            let held = sink.0[..at[before]].iter().any(|h| matches!(h, Handed::Wait(f, v) if *f == TestWait::label_fence(addr) && *v >= value));
            assert!(held, "round {round}: a write after the wait for {addr:#x} >= {value} went first");
        }
    }
}

#[test]
fn value_hold_avoids_redundant_wait_reads() {
    use std::cell::Cell;
    struct CountingWait<'a> {
        inner: TestWait,
        met_reads: &'a Cell<usize>,
        hold_reads: &'a Cell<usize>,
    }
    impl HoldItem for CountingWait<'_> {
        fn seq(&self) -> u64 {
            self.inner.seq
        }
        fn is_met(&self) -> bool {
            self.met_reads.set(self.met_reads.get() + 1);
            self.inner.met
        }
        fn hold_now(&self) -> (usize, u64, u64) {
            self.hold_reads.set(self.hold_reads.get() + 1);
            (TestWait::label_fence(self.inner.addr), self.inner.value, self.inner.now)
        }
        fn holds_for_written(&self, value: u64) -> bool {
            value >= self.inner.value
        }
    }

    // Met wait with label points off: 1 is_met, 0 hold_now.
    let (m, h) = (Cell::new(0), Cell::new(0));
    let mut off = RecordingSink::default();
    submit_planned(
        &mut off,
        QueueLane::Graphics,
        0,
        true,
        vec![ListInput {
            stream: draw_stream(),
            waits: vec![CountingWait {
                inner: TestWait { seq: 1, addr: 0x8000_0000, value: 5, met: true, now: 5 },
                met_reads: &m,
                hold_reads: &h,
            }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        }],
        Vec::new(),
        Default::default(),
        None,
        0,
    );
    assert_eq!((m.get(), h.get()), (1, 0));

    // Unmet wait with no prior flush (label points off): 1 is_met, 1 hold_now (no re-read!).
    let (m, h) = (Cell::new(0), Cell::new(0));
    let mut off = RecordingSink::default();
    submit_planned(
        &mut off,
        QueueLane::Graphics,
        0,
        true,
        vec![ListInput {
            stream: draw_stream(),
            waits: vec![CountingWait {
                inner: TestWait { seq: 1, addr: 0x8000_0000, value: 5, met: false, now: 1 },
                met_reads: &m,
                hold_reads: &h,
            }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        }],
        Vec::new(),
        Default::default(),
        None,
        0,
    );
    assert_eq!((m.get(), h.get()), (1, 1));
    assert_eq!(off.waits.len(), 1);

    // Label points on + known write: 1 hold_now, 0 is_met (short-circuited).
    let (m, h) = (Cell::new(0), Cell::new(0));
    let mut known = RecordingSink { precise: true, known: true, ..Default::default() };
    submit_planned(
        &mut known,
        QueueLane::Graphics,
        0,
        true,
        vec![ListInput {
            stream: draw_stream(),
            waits: vec![CountingWait {
                inner: TestWait { seq: 1, addr: 0x8000_0000, value: 5, met: false, now: 1 },
                met_reads: &m,
                hold_reads: &h,
            }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        }],
        Vec::new(),
        Default::default(),
        None,
        0,
    );
    assert_eq!((m.get(), h.get()), (0, 1));
    assert_eq!(known.waits.len(), 1);
}

#[test]
fn each_segment_knows_the_slices_of_its_own_lists() {
    let addr = 0x3000_0000u64;
    let list = |seq, value, own: Vec<(u32, u64)>, tables: bool| ListInput {
        stream: draw_stream(),
        waits: vec![TestWait { seq, addr, value, met: false, now: 0 }],
        ordered_writes: Vec::new(),
        skin: Vec::new(),
        tables: tables.then_some(own),
    };
    for on in [true, false] {
        let mut lists = vec![list(1, 10, vec![(1, 7), (2, 7)], on), list(2, 20, vec![(3, 7)], on)];
        // The last segment has no draw of its own, only a value to write.
        lists.push(ListInput { stream: Stream::new(), ordered_writes: vec![(addr, Written::Value(40), 8, 9)], ..list(3, 30, vec![], on) });
        let mut sink = RecordingSink::default();
        let all = vec![(1, 7), (2, 7), (3, 7)];
        assert_eq!(submit_planned(&mut sink, QueueLane::Graphics, 0, true, lists, all.clone(), Default::default(), None, 0), 2);
        let tables: Vec<_> = sink.segments.iter().map(|s| s.tables.clone()).collect();
        if on {
            assert_eq!(tables, [Some(vec![(1, 7), (2, 7)]), Some(vec![(3, 7)]), Some(vec![])]);
        } else {
            assert_eq!(tables, [None, None, None]);
        }
        assert_eq!(sink.segments[2].slices, all, "the last segment still carries them all");
        assert!(sink.segments[..2].iter().all(|s| s.slices.is_empty()));
    }
}

#[test]
fn fused_cut_wait_preserves_exact_segment_wait_order_and_slices() {
    #[derive(Default)]
    struct FusedSink { events: Vec<String>, fused_calls: usize, last_slices: Vec<(u32, u64)> }
    impl SegmentSink for FusedSink {
        fn completed_for(&self, _: QueueLane) -> Option<u64> { None }
        fn carry_slices(&mut self, _: &[(u32, u64)], _: QueueLane, _: u64) {}
        fn queue_wait(&mut self, fence: usize, value: u64, _now: u64) { self.events.push(format!("W:{fence:#x}:{value}")); }
        fn issue_segment(&mut self, pending: Pending) {
            self.last_slices = pending.slices;
            self.events.push(format!("S:{}", pending.lists));
        }
        fn fuse_cut_wait(&self) -> bool { true }
        fn issue_then_wait(&mut self, pending: Pending, fence: usize, value: u64, _now: u64) -> bool {
            self.fused_calls += 1;
            self.events.push(format!("FUSED_S:{}_W:{fence:#x}:{value}", pending.lists));
            true
        }
    }
    let addr = 0x4000_0000u64;
    let fence = TestWait::label_fence(addr);
    let inputs = vec![
        ListInput { stream: draw_stream(), waits: Vec::new(), ordered_writes: Vec::new(), skin: Vec::new(), tables: None },
        ListInput {
            stream: draw_stream(),
            waits: vec![TestWait { seq: 1, addr, value: 42, met: false, now: 10 }],
            ordered_writes: Vec::new(),
            skin: Vec::new(),
            tables: None,
        },
    ];
    let mut sink = FusedSink::default();
    let slices = vec![(1, 5), (2, 9)];
    let cuts = submit_planned(&mut sink, QueueLane::Graphics, 0, true, inputs, slices.clone(), Default::default(), None, 0);
    assert_eq!((cuts, sink.fused_calls), (1, 1));
    assert_eq!(sink.events, vec![format!("FUSED_S:1_W:{fence:#x}:42"), "S:1".to_string()]);
    assert_eq!(sink.last_slices, slices);
}
