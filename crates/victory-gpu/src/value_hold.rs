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

/// Issues (or queues behind a hold) the submission in segments.
pub(crate) fn submit(shared: &'static Shared, s: Submission<'_>) {
    let Submission { queue, queue_kind, lane, value_wait, lists, streams, holds, slices, enter_us, between_us } = s;
    let xq = shared.xq();
    let cuts = holds.iter().skip(1).filter(|h| !h.is_empty()).count();
    let mut slices = Some(slices);
    let mut segment: Vec<Stream> = Vec::new();
    let mut writes = Vec::new();
    let skin = std::cell::RefCell::new(Vec::new());
    let mut issued_any = false;
    let mut flush = |segment: &mut Vec<Stream>, writes: &mut Vec<_>, last: bool| {
        // An empty submission still goes out once (it carries the published slice); a segment of
        // label writes alone goes out too.
        if segment.is_empty() && writes.is_empty() && (issued_any || !last) {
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
            flush(&mut segment, &mut writes, false);
            // Read now: an earlier segment just issued may have written it.
            let (fence, value, now) = wait.hold();
            xq.wait(queue, fence, value, now);
        }
        segment.push(stream);
        skin.borrow_mut().extend(crate::skin_order::take(list));
        writes.extend(held.map(|w| (w.0, w.1, w.2)));
    }
    flush(&mut segment, &mut writes, true);
    if cuts > 0 {
        crate::list::value_wait_diag::cut(cuts);
    }
}
