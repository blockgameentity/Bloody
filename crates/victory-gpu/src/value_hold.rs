//! `VICTORY_VALUE_WAIT_HOLD` (on by default): a submission cut at the lists that wait for a value.
//!
//! The title orders work between its queues with in-list `WaitOnValue`s on labels other lists write
//! at the bottom of the pipe (one graphics queue and four compute queues, measured: a compute list
//! waits for labels the graphics lists write and writes one a later graphics list waits for). On
//! the console each queue runs to its wait and stands there. Here one lane runs everything in call
//! order, so a submission whose wait is not met yet ran ahead of the work it waits for.
//!
//! With the switch, the lists of a submission are issued in segments: a list with a wait not met
//! yet starts a new segment, and the queue holds before it (a `crate::record::xqueue` wait on the
//! label, released when a label write of an issued segment meets it, or by the hold limit). Each
//! segment's label writes count for those holds when it is issued, so the lane order is the console's;
//! the title sees them in memory once the GPU has passed the segment (`crate::fence_async`). Told
//! early, it recycles skinning output the GPU has not drawn yet: that made the stretched peds.
//!
//! shortcut: a wait in the middle of a list holds the whole list (a cut inside a list would need
//! the list's bound state carried into the next command buffer); a wait a list's own earlier
//! write meets or a wait already held on the current un-flushed segment is not split for.

use victory_vulkan::stream::Stream;

use crate::list::ValueWait;
use crate::object::This;
use crate::queue::Written;
use crate::queue_issue::Pending;
use crate::record::{QueueLane, Shared};

/// What the first half of `ExecuteCommandLists` hands over.
pub(crate) struct Submission<'a> {
    pub queue: usize,
    pub queue_kind: u32,
    pub lane: QueueLane,
    pub value_wait: bool,
    pub lists: &'a [This],
    pub streams: Vec<Stream>,
    /// Per list, the waits it must hold for (`crate::list::take_value_waits`).
    pub holds: Vec<Vec<ValueWait>>,
    pub slices: Vec<(u32, u64)>,
    pub enter_us: Option<u64>,
    pub between_us: u64,
}

fn skip_empty_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_EMPTY_SUBMIT_SKIP").is_ok_and(|v| v.trim() == "0"))
}

/// True when `stream` contains only command-buffer-local state commands and no
/// draws, dispatches, clears, transfers, barriers, passes, or queries.
fn is_state_only(stream: &Stream) -> bool {
    use victory_vulkan::stream::Command;
    stream.commands().iter().all(|cmd| match cmd {
        Command::BindPipeline { .. }
        | Command::PushConstants { .. }
        | Command::BindHeaps(_)
        | Command::SetDescriptorOffsets { .. }
        | Command::BindDescriptorSets { .. }
        | Command::PushDescriptorBuffer { .. }
        | Command::SetViewport(_)
        | Command::SetScissor(_)
        | Command::SetStencilReference(_)
        | Command::Dynamic(_)
        | Command::BindVertexBuffers { .. }
        | Command::BindIndexBuffer { .. }
        | Command::DispatchHint(_) => true,
        Command::Barrier(_)
        | Command::BeginRendering { .. }
        | Command::EndRendering
        | Command::BeginTarget { .. }
        | Command::ClearTarget { .. }
        | Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::DrawIndirect { .. }
        | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasks { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. }
        | Command::MultiDraw { .. }
        | Command::MultiDrawIndexed { .. }
        | Command::Dispatch { .. }
        | Command::DispatchIndirect { .. }
        | Command::CopyBuffer { .. }
        | Command::CopyBufferToImage { .. }
        | Command::CopyImage { .. }
        | Command::CopyImageRegion(_)
        | Command::CopyDepthFromImage(_)
        | Command::CopyMemory(_)
        | Command::Accel(_)
        | Command::CopyImageToBuffer(_)
        | Command::ClearColorImage { .. }
        | Command::BeginConditional { .. }
        | Command::EndConditional
        | Command::ResetQueries { .. }
        | Command::BeginQuery { .. }
        | Command::EndQuery { .. }
        | Command::WriteTimestamp { .. }
        | Command::CopyQueryResults { .. } => false,
    })
}

trait HoldItem {
    fn seq(&self) -> u64;
    fn is_met(&self) -> bool;
    fn hold_now(&self) -> (usize, u64, u64);
    fn holds_for_written(&self, value: u64) -> bool;
}

impl HoldItem for ValueWait {
    fn seq(&self) -> u64 {
        self.seq
    }
    fn is_met(&self) -> bool {
        self.met()
    }
    fn hold_now(&self) -> (usize, u64, u64) {
        self.hold()
    }
    fn holds_for_written(&self, value: u64) -> bool {
        self.holds_for(value)
    }
}

fn met_in_writes<W: HoldItem>(writes: &[(u64, Written, usize)], wait_addr: u64, wait: &W) -> bool {
    writes.iter().rev().find(|(at, _, _)| *at == wait_addr).is_some_and(|(_, what, _)| match what {
        Written::Value(v) => wait.holds_for_written(*v),
        _ => false,
    })
}

fn label_addr_and_bytes(fence: usize) -> (u64, usize) {
    let raw = fence as u64;
    let wide = (raw >> 62) & 1 == 0;
    (raw & !(3 << 62), if wide { 8 } else { 4 })
}

fn ranges_overlap(a_start: u64, a_len: usize, b_start: u64, b_len: usize) -> bool {
    let a_end = a_start.saturating_add(a_len as u64);
    let b_end = b_start.saturating_add(b_len as u64);
    a_start < b_end && b_start < a_end
}

fn push_write(
    writes: &mut Vec<(u64, Written, usize)>,
    active_waits: &mut Vec<(usize, u64)>,
    write: (u64, Written, usize),
) {
    active_waits.retain(|&(fence, _)| {
        let (addr, len) = label_addr_and_bytes(fence);
        !ranges_overlap(addr, len, write.0, write.2)
    });
    writes.push(write);
}

fn has_ordered_writes(writes: &[(u64, Written, usize)]) -> bool {
    writes.iter().any(|(_, what, _)| matches!(what, Written::Value(_) | Written::From(_)))
}

trait SegmentSink {
    fn completed_for(&self, lane: QueueLane) -> Option<u64>;
    fn carry_slices(&mut self, slices: &[(u32, u64)], lane: QueueLane, done: u64);
    fn queue_wait(&mut self, fence: usize, value: u64, now: u64);
    fn issue_segment(&mut self, pending: Pending);
}

struct LiveSink {
    shared: &'static Shared,
    queue: usize,
    lane: QueueLane,
    value_wait: bool,
}

impl SegmentSink for LiveSink {
    fn completed_for(&self, lane: QueueLane) -> Option<u64> {
        self.shared.completed_for(lane)
    }

    fn carry_slices(&mut self, slices: &[(u32, u64)], lane: QueueLane, done: u64) {
        victory_vulkan::slice_carry::carried(slices, lane.index(), done);
    }

    fn queue_wait(&mut self, fence: usize, value: u64, now: u64) {
        self.shared.xq().wait(self.queue, fence, value, now);
    }

    fn issue_segment(&mut self, pending: Pending) {
        if let Some(ticket) = self.shared.xq().submit_pending(self.queue, self.lane, self.value_wait, pending) {
            crate::queue_issue::issue(self.shared, ticket);
        }
    }
}

struct ListInput<W> {
    stream: Stream,
    waits: Vec<W>,
    ordered_writes: Vec<(u64, Written, usize, u64)>,
    skin: Vec<crate::skin_order::Event>,
}

#[allow(clippy::too_many_arguments)]
fn submit_planned<W: HoldItem, S: SegmentSink>(
    sink: &mut S,
    lane: QueueLane,
    queue_kind: u32,
    skip_empty: bool,
    inputs: Vec<ListInput<W>>,
    slices: Vec<(u32, u64)>,
    enter_us: Option<u64>,
    between_us: u64,
) -> usize {
    let mut cuts = 0usize;
    let mut slices = Some(slices);
    let mut segment: Vec<Stream> = Vec::new();
    let mut writes: Vec<(u64, Written, usize)> = Vec::new();
    let mut skin: Vec<crate::skin_order::Event> = Vec::new();
    // (fence, value) already held via `queue_wait` at the head of the current un-flushed segment.
    let mut active_waits: Vec<(usize, u64)> = Vec::new();
    let mut issued_any = false;
    let mut queued_wait = false;

    let mut flush = |sink: &mut S,
                     segment: &mut Vec<Stream>,
                     writes: &mut Vec<(u64, Written, usize)>,
                     skin: &mut Vec<crate::skin_order::Event>,
                     active_waits: &mut Vec<(usize, u64)>,
                     queued_wait: bool,
                     last: bool| {
        active_waits.clear();
        // Short-circuit empty/state-only submissions when nothing waits/writes:
        // carry the published root-parameter slices directly on an already-completed value.
        if skip_empty
            && last
            && !issued_any
            && segment.is_empty()
            && writes.is_empty()
            && skin.is_empty()
            && !queued_wait
            && let Some(done) = sink.completed_for(lane).filter(|&d| d > 0)
        {
            if let Some(s) = slices.take()
                && !s.is_empty()
            {
                sink.carry_slices(&s, lane, done);
            }
            return;
        }
        let has_pending_slices = last && slices.as_ref().is_some_and(|s| !s.is_empty());
        // Skip genuinely empty segments unless carrying final slices or an initial no-op marker.
        if segment.is_empty()
            && writes.is_empty()
            && skin.is_empty()
            && !has_pending_slices
            && (issued_any || !last)
        {
            return;
        }
        issued_any = true;
        // The root-parameter slices go with the last segment: it is issued last, and a slice is
        // kept until the submission that carries it has run.
        let pending = Pending {
            lists: segment.len(),
            streams: std::mem::take(segment),
            queue_kind,
            slices: if last { slices.take().unwrap_or_default() } else { Vec::new() },
            enter_us,
            between_us,
            planned_us: enter_us.map_or(0, |_| crate::queue_timeline::unix_us()),
            writes: std::mem::take(writes),
            skin: std::mem::take(skin),
            tile_writes: None,
        };
        sink.issue_segment(pending);
    };

    for item in inputs {
        let mut held = item.ordered_writes.into_iter().peekable();
        for wait in &item.waits {
            while let Some(w) = held.next_if(|w| w.3 < wait.seq()) {
                push_write(&mut writes, &mut active_waits, (w.0, w.1, w.2));
            }
            let (fence, value, _) = wait.hold_now();
            let (wait_addr, _) = label_addr_and_bytes(fence);
            if wait.is_met()
                || met_in_writes(&writes, wait_addr, wait)
                || active_waits.iter().any(|&(f, v)| f == fence && v >= value)
            {
                continue;
            }
            if !segment.is_empty() || has_ordered_writes(&writes) || !skin.is_empty() {
                cuts += 1;
                flush(sink, &mut segment, &mut writes, &mut skin, &mut active_waits, queued_wait, false);
            }
            // Read now: an earlier segment just issued or another queue may have written it.
            if wait.is_met() {
                continue;
            }
            let (fence, value, now) = wait.hold_now();
            queued_wait = true;
            sink.queue_wait(fence, value, now);
            if let Some((_, existing)) = active_waits.iter_mut().find(|(f, _)| *f == fence) {
                *existing = (*existing).max(value);
            } else {
                active_waits.push((fence, value));
            }
        }
        if !skip_empty || !is_state_only(&item.stream) {
            segment.push(item.stream);
        }
        skin.extend(item.skin);
        for w in held {
            push_write(&mut writes, &mut active_waits, (w.0, w.1, w.2));
        }
    }
    flush(sink, &mut segment, &mut writes, &mut skin, &mut active_waits, queued_wait, true);
    cuts
}

/// Issues (or queues behind a hold) the submission in segments.
pub(crate) fn submit(shared: &'static Shared, s: Submission<'_>) {
    let Submission { queue, queue_kind, lane, value_wait, lists, streams, holds, slices, enter_us, between_us } = s;
    let inputs: Vec<ListInput<ValueWait>> = streams
        .into_iter()
        .zip(lists.iter().copied())
        .zip(holds)
        .map(|((stream, list), waits)| ListInput {
            stream,
            waits,
            ordered_writes: crate::fence_serial::take_ordered(list),
            skin: crate::skin_order::take(list),
        })
        .collect();
    let mut sink = LiveSink { shared, queue, lane, value_wait };
    let cuts = submit_planned(
        &mut sink,
        lane,
        queue_kind,
        skip_empty_enabled(),
        inputs,
        slices,
        enter_us,
        between_us,
    );
    if cuts > 0 {
        crate::list::value_wait_diag::cut(cuts);
    }
}

#[cfg(test)]
mod tests {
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
}
