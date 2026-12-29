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

#[inline]
fn skip_empty_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_skip_empty(&ON),
    }
}

#[cold]
fn init_skip_empty(slot: &std::sync::atomic::AtomicU8) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let on = !std::env::var("VICTORY_EMPTY_SUBMIT_SKIP").is_ok_and(|v| v.trim() == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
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
        | Command::Ambient(_)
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
    /// Single-read check used under `VICTORY_STAMP_HITCH_FREE=1`: `None` if already met/unmapped.
    fn check_hold(&self) -> Option<(usize, u64, u64)> {
        if self.is_met() { None } else { Some(self.hold_now()) }
    }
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
    fn check_hold(&self) -> Option<(usize, u64, u64)> {
        self.check_hold()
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
    /// `VICTORY_LABEL_POINTS`: a wait already met is joined to its label's point, not skipped.
    fn label_points(&self) -> bool {
        false
    }
    /// A write that reaches `fence >= value` was issued already (its point is recorded), though memory
    /// does not show it yet (the title is told when the GPU has run it).
    fn label_known(&self, _fence: usize, _value: u64) -> bool {
        false
    }
    fn issue_segment(&mut self, pending: Pending);
    /// Whether cutting a submission may fuse segment issue and wait under one lock.
    fn fuse_cut_wait(&self) -> bool {
        false
    }
    /// Issues `pending` and immediately queues a wait on `(fence, value)` (in that order).
    /// Returns `true` when the wait was already queued; `false` if the caller must still call `queue_wait`.
    fn issue_then_wait(&mut self, pending: Pending, _fence: usize, _value: u64, _now: u64) -> bool {
        self.issue_segment(pending);
        false
    }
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

    fn label_points(&self) -> bool {
        self.shared.xq().precise()
    }

    fn label_known(&self, fence: usize, value: u64) -> bool {
        self.shared.xq().label_known(fence, value)
    }

    fn issue_segment(&mut self, pending: Pending) {
        if let Some(ticket) = self.shared.xq().submit_pending(self.queue, self.lane, self.value_wait, pending) {
            crate::queue_issue::issue(self.shared, ticket);
        }
    }

    fn fuse_cut_wait(&self) -> bool {
        victory_vulkan::presenter::pacing_smooth_on() && crate::record::xqueue::async_on()
    }

    fn issue_then_wait(&mut self, pending: Pending, fence: usize, value: u64, now: u64) -> bool {
        match self
            .shared
            .xq()
            .submit_pending_then_wait(self.queue, self.lane, self.value_wait, pending, fence, value, now)
        {
            Some(ticket) => {
                crate::queue_issue::issue(self.shared, ticket);
                false
            }
            None => true,
        }
    }
}

struct ListInput<W> {
    stream: Stream,
    waits: Vec<W>,
    ordered_writes: Vec<(u64, Written, usize, u64)>,
    skin: Vec<crate::skin_order::Event>,
    /// The slices the list wrote, when each segment must know its own (`VICTORY_TABLE_MIRROR=issue`).
    tables: Option<Vec<(u32, u64)>>,
}

#[allow(clippy::too_many_arguments)]
fn submit_planned<W: HoldItem, S: SegmentSink>(
    sink: &mut S,
    lane: QueueLane,
    queue_kind: u32,
    skip_empty: bool,
    inputs: Vec<ListInput<W>>,
    slices: Vec<(u32, u64)>,
    heap_writes: crate::gpu_writes::uses::Set,
    enter_us: Option<u64>,
    between_us: u64,
) -> usize {
    submit_planned_with_opts(sink, lane, queue_kind, skip_empty, inputs, slices, heap_writes, enter_us, between_us, false)
}

#[allow(clippy::too_many_arguments)]
fn submit_planned_with_opts<W: HoldItem, S: SegmentSink>(
    sink: &mut S,
    lane: QueueLane,
    queue_kind: u32,
    skip_empty: bool,
    inputs: Vec<ListInput<W>>,
    slices: Vec<(u32, u64)>,
    heap_writes: crate::gpu_writes::uses::Set,
    enter_us: Option<u64>,
    between_us: u64,
    hitch_free: bool,
) -> usize {
    let mut cuts = 0usize;
    let mut slices = Some(slices);
    let mut segment: Vec<Stream> = Vec::new();
    let mut writes: Vec<(u64, Written, usize)> = Vec::new();
    let mut skin: Vec<crate::skin_order::Event> = Vec::new();
    // `Some` from the start when the lists tell theirs: a last segment without a list of its own reads no table.
    let mut tables: Option<Vec<(u32, u64)>> = inputs.iter().any(|i| i.tables.is_some()).then(Vec::new);
    // (fence, value) already held via `queue_wait` at the head of the current un-flushed segment.
    let mut active_waits: Vec<(usize, u64)> = Vec::new();
    let mut issued_any = false;
    let mut queued_wait = false;

    let mut flush = |sink: &mut S,
                     segment: &mut Vec<Stream>,
                     writes: &mut Vec<(u64, Written, usize)>,
                     skin: &mut Vec<crate::skin_order::Event>,
                     tables: &mut Option<Vec<(u32, u64)>>,
                     active_waits: &mut Vec<(usize, u64)>,
                     queued_wait: bool,
                     last: bool,
                     fuse_wait: Option<(usize, u64, u64)>| -> bool {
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
            return false;
        }
        let has_pending_slices = last && slices.as_ref().is_some_and(|s| !s.is_empty());
        // Skip genuinely empty segments unless carrying final slices or an initial no-op marker.
        if segment.is_empty()
            && writes.is_empty()
            && skin.is_empty()
            && !has_pending_slices
            && (issued_any || !last)
        {
            return false;
        }
        issued_any = true;
        // The root-parameter slices go with the last segment: it is issued last, and a slice is
        // kept until the submission that carries it has run.
        let pending = Pending {
            lists: segment.len(),
            streams: std::mem::take(segment),
            queue_kind,
            slices: if last { slices.take().unwrap_or_default() } else { Vec::new() },
            tables: tables.as_mut().map(std::mem::take),
            heap_writes: heap_writes.clone(),
            enter_us,
            between_us,
            planned_us: enter_us.map_or(0, |_| crate::queue_timeline::unix_us()),
            writes: std::mem::take(writes),
            skin: std::mem::take(skin),
            tile_writes: None,
            stamp_ticket: 0,
            ahead: None,
            called: crate::ab::frames::called(),
        };
        if let Some((fence, value, now)) = fuse_wait {
            sink.issue_then_wait(pending, fence, value, now)
        } else {
            sink.issue_segment(pending);
            false
        }
    };

    let label_points = sink.label_points();
    for item in inputs {
        let mut held = item.ordered_writes.into_iter().peekable();
        for wait in &item.waits {
            while let Some(w) = held.next_if(|w| w.3 < wait.seq()) {
                push_write(&mut writes, &mut active_waits, (w.0, w.1, w.2));
            }
            let (fence, value, now) = if label_points {
                let (fence, value, now) = wait.hold_now();
                let (wait_addr, _) = label_addr_and_bytes(fence);
                if met_in_writes(&writes, wait_addr, wait)
                    || active_waits.iter().any(|&(f, v)| f == fence && v >= value)
                {
                    continue;
                }
                let known = sink.label_known(fence, value);
                if known || wait.is_met() {
                    // The writer may still be running on the other lane: follow its point (met on the CPU,
                    // so this never holds the queue).
                    if now >= value || known {
                        sink.queue_wait(fence, value, now);
                        crate::record::xqueue::note_label_joined();
                    }
                    continue;
                }
                (fence, value, now)
            } else if hitch_free {
                let Some((fence, value, now)) = wait.check_hold() else {
                    continue;
                };
                let (wait_addr, _) = label_addr_and_bytes(fence);
                if met_in_writes(&writes, wait_addr, wait)
                    || active_waits.iter().any(|&(f, v)| f == fence && v >= value)
                {
                    continue;
                }
                (fence, value, now)
            } else {
                if wait.is_met() {
                    continue;
                }
                let (fence, value, now) = wait.hold_now();
                let (wait_addr, _) = label_addr_and_bytes(fence);
                if met_in_writes(&writes, wait_addr, wait)
                    || active_waits.iter().any(|&(f, v)| f == fence && v >= value)
                {
                    continue;
                }
                (fence, value, now)
            };
            let flushed = !segment.is_empty() || has_ordered_writes(&writes) || !skin.is_empty();
            let wait_fused = if flushed {
                cuts += 1;
                let fuse = sink.fuse_cut_wait().then_some((fence, value, now));
                flush(sink, &mut segment, &mut writes, &mut skin, &mut tables, &mut active_waits, queued_wait, false, fuse)
            } else {
                false
            };
            // Only re-read after a flush (an earlier segment just issued or another queue may have
            // written it while flushing).
            let (fence, value, now) = if wait_fused {
                (fence, value, now)
            } else if flushed {
                if label_points {
                    let known = sink.label_known(fence, value);
                    if known || wait.is_met() {
                        let (fence, value, now) = wait.hold_now();
                        sink.queue_wait(fence, value, now);
                        crate::record::xqueue::note_label_joined();
                        continue;
                    }
                    wait.hold_now()
                } else if hitch_free {
                    let Some(hold) = wait.check_hold() else {
                        continue;
                    };
                    hold
                } else if wait.is_met() {
                    continue;
                } else {
                    wait.hold_now()
                }
            } else {
                (fence, value, now)
            };
            queued_wait = true;
            if !wait_fused {
                sink.queue_wait(fence, value, now);
            }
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
        if let Some(mut own) = item.tables {
            tables.get_or_insert_default().append(&mut own);
        }
        for w in held {
            push_write(&mut writes, &mut active_waits, (w.0, w.1, w.2));
        }
    }
    flush(sink, &mut segment, &mut writes, &mut skin, &mut tables, &mut active_waits, queued_wait, true, None);
    cuts
}

/// Issues (or queues behind a hold) the submission in segments.
pub(crate) fn submit(shared: &'static Shared, s: Submission<'_>) {
    let Submission { queue, queue_kind, lane, value_wait, lists, streams, holds, slices, enter_us, between_us } = s;
    let per_list = crate::gpu_writes::on();
    let inputs: Vec<ListInput<ValueWait>> = streams
        .into_iter()
        .zip(lists.iter().copied())
        .zip(holds)
        .map(|((stream, list), waits)| ListInput {
            stream,
            waits,
            ordered_writes: crate::fence_serial::take_ordered(list),
            skin: crate::skin_order::take(list),
            tables: per_list.then(|| crate::list::roots::carry::of(&[list])),
        })
        .collect();
    let mut sink = LiveSink { shared, queue, lane, value_wait };
    let cuts = submit_planned_with_opts(
        &mut sink,
        lane,
        queue_kind,
        skip_empty_enabled(),
        inputs,
        slices,
        crate::gpu_writes::uses::of_lists(lists.iter().map(|&l| l as usize)),
        enter_us,
        between_us,
        crate::list::stamp_late::hitch_free(),
    );
    if cuts > 0 {
        crate::list::value_wait_diag::cut(cuts);
    }
}

#[cfg(test)]
#[path = "value_hold_tests.rs"]
mod tests;
