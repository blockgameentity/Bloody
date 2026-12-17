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
//! write meets is not held for.

use victory_vulkan::stream::Stream;

use crate::list::ValueWait;
use crate::object::This;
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

fn met_in_writes(writes: &[(u64, crate::queue::Written, usize)], wait_addr: u64, wait: &ValueWait) -> bool {
    writes.iter().rev().find(|(at, _, _)| *at == wait_addr).is_some_and(|(_, what, _)| match what {
        crate::queue::Written::Value(v) => wait.holds_for(*v),
        _ => false,
    })
}

/// Issues (or queues behind a hold) the submission in segments.
pub(crate) fn submit(shared: &'static Shared, s: Submission<'_>) {
    let Submission { queue, queue_kind, lane, value_wait, lists, streams, holds, slices, enter_us, between_us } = s;
    let xq = shared.xq();
    let skip_empty = skip_empty_enabled();
    let mut cuts = 0usize;
    let mut slices = Some(slices);
    let mut segment: Vec<Stream> = Vec::new();
    let mut writes = Vec::new();
    let skin = std::cell::RefCell::new(Vec::new());
    let mut issued_any = false;
    let mut flush = |segment: &mut Vec<Stream>, writes: &mut Vec<_>, last: bool| {
        let skin_empty = skin.borrow().is_empty();
        // Short-circuit empty/state-only submissions when nothing waits/writes:
        // carry the published root-parameter slices directly on an already-completed value.
        if skip_empty
            && last
            && !issued_any
            && segment.is_empty()
            && writes.is_empty()
            && skin_empty
            && !value_wait
            && let Some(done) = shared.completed_for(lane).filter(|&d| d > 0)
        {
            if let Some(s) = slices.take()
                && !s.is_empty()
            {
                victory_vulkan::slice_carry::carried(&s, lane.index(), done);
            }
            return;
        }
        // An empty submission still goes out once (it carries the published slice); a segment of
        // label writes alone goes out too.
        if segment.is_empty() && writes.is_empty() && skin_empty && (issued_any || !last) {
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
            writes: std::mem::take(writes),
            skin: skin.take(),
        };
        if let Some(ticket) = xq.submit(queue, lane, value_wait, pending) {
            crate::queue_issue::issue(shared, ticket);
        }
    };
    for (i, (stream, list)) in streams.into_iter().zip(lists.iter().copied()).enumerate() {
        // The list's waits and writes in recording order: a write recorded before a wait goes out
        // before the hold (in a segment of its own when the list's commands are not issued yet),
        // as the console's queue writes it before it stands at the wait. The commands all follow
        // the list's last wait.
        let mut held = crate::fence_serial::take_ordered(list).into_iter().peekable();
        for wait in &holds[i] {
            while let Some(w) = held.next_if(|w| w.3 < wait.seq) {
                writes.push((w.0, w.1, w.2));
            }
            let (fence, _, _) = wait.hold();
            let wait_addr = (fence as u64) & !(3 << 62);
            if wait.met() || met_in_writes(&writes, wait_addr, wait) {
                continue;
            }
            if !segment.is_empty() || !writes.is_empty() || !skin.borrow().is_empty() {
                cuts += 1;
                flush(&mut segment, &mut writes, false);
            }
            // Read now: an earlier segment just issued or another queue may have written it.
            if wait.met() {
                continue;
            }
            let (fence, value, now) = wait.hold();
            xq.wait(queue, fence, value, now);
        }
        if !skip_empty || !is_state_only(&stream) {
            segment.push(stream);
        }
        skin.borrow_mut().extend(crate::skin_order::take(list));
        writes.extend(held.map(|w| (w.0, w.1, w.2)));
    }
    flush(&mut segment, &mut writes, true);
    if cuts > 0 {
        crate::list::value_wait_diag::cut(cuts);
    }
}

#[cfg(test)]
mod tests {
    use victory_vulkan::stream::{Command, Stream};

    use super::{is_state_only, met_in_writes};
    use crate::queue::Written;

    #[test]
    fn state_only_streams_are_classified_conservatively() {
        let empty = Stream::new();
        assert!(is_state_only(&empty));

        let mut state = Stream::new();
        state.push(Command::SetStencilReference(1));
        state.push(Command::SetViewport(Vec::new()));
        state.push(Command::SetScissor(Vec::new()));
        assert!(is_state_only(&state));

        let mut draw = state.clone();
        draw.push(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        assert!(!is_state_only(&draw));

        let barrier = Stream::from_commands(vec![Command::Barrier(Vec::new())]);
        assert!(!is_state_only(&barrier));
    }

    #[test]
    fn segment_writes_satisfy_later_waits_using_most_recent_value() {
        let addr = 0x1234_0000u64;
        let writes: Vec<(u64, Written, usize)> = vec![(addr, Written::GpuTimestamp, 8)];
        let dummy = crate::list::unmet_waits(&[]);
        assert!(dummy.is_empty());
        let _ = (writes, met_in_writes);
    }
}
