//! Backlog peek/pop and wait-coverage helpers for release-worker drain coalescing.

use super::{FenceId, Item, Model, Point, QueueId, labels};
use crate::record::QueueLane;

impl<P> Model<P> {
    /// Whether the most recently popped `Next::Issue` carried `value_wait`.
    pub(in crate::record::xqueue) fn last_popped_vw(&self) -> bool {
        self.last_popped_vw
    }

    /// Peeks at the front item of `queue`'s backlog when unheld.
    pub(in crate::record::xqueue) fn peek_front(&self, queue: QueueId) -> Option<&Item<P>> {
        self.peek_at(queue, 0)
    }

    /// Peeks at the item at `idx` in `queue`'s backlog when unheld.
    pub(in crate::record::xqueue) fn peek_at(&self, queue: QueueId, idx: usize) -> Option<&Item<P>> {
        let q = self.queues.get(&queue)?;
        if q.hold.is_some() {
            return None;
        }
        q.backlog.get(idx)
    }

    /// Pops the front item of `queue`'s backlog.
    pub(in crate::record::xqueue) fn pop_front(&mut self, queue: QueueId) -> Option<Item<P>> {
        self.queues.get_mut(&queue)?.backlog.pop_front()
    }

    /// Returns `Some(point)` when `Wait(fence, value)` is already resolved and
    /// needs no additional GPU timeline wait beyond `waits`.
    pub(in crate::record::xqueue) fn wait_covered_by_ticket(
        &self,
        lane: QueueLane,
        waits: Point,
        fence: FenceId,
        value: u64,
    ) -> Option<Point> {
        let p = self.resolve(fence, value)?;
        let (l, o) = (lane.index(), lane.other().index());
        if p[o] > self.lanes[l].after.max(waits[o]) {
            return None;
        }
        if self.label_wait
            && self.precise
            && labels::is_label(fence)
            && p[l] > self.lanes[l].own_after.max(waits[l])
        {
            return None;
        }
        Some(p)
    }

    /// Records a resolved wait already verified covered by [`Self::wait_covered_by_ticket`].
    pub(in crate::record::xqueue) fn apply_covered_wait(
        &mut self,
        queue: QueueId,
        fence: FenceId,
        value: u64,
    ) {
        if let Some(p) = self.resolve(fence, value) {
            self.note_resolved(fence);
            let precise = self.precise;
            if let Some(q) = self.queues.get_mut(&queue) {
                labels::follow(q, fence, p, precise);
            }
        }
    }

    /// Keeps `sub_epoch` outstanding until `first_epoch` finishes issuing.
    pub(in crate::record::xqueue) fn attach_coalesced_epoch(
        &mut self,
        first_epoch: u64,
        sub_epoch: u64,
    ) {
        if sub_epoch == 0 {
            return;
        }
        if first_epoch == 0 {
            self.settle_epoch(sub_epoch);
            return;
        }
        self.coalesced_epochs
            .entry(first_epoch)
            .or_default()
            .push(sub_epoch);
    }

    /// Defers `Signal(fence, value)` until the fused ticket `first_epoch` finishes issuing.
    pub(in crate::record::xqueue) fn attach_fused_signal(
        &mut self,
        first_epoch: u64,
        fence: FenceId,
        value: u64,
    ) {
        debug_assert_ne!(first_epoch, 0);
        self.fused_signals
            .entry(first_epoch)
            .or_default()
            .push((fence, value));
    }

    /// Like [`Self::issued`], also recording and returning any deferred `Signal`s
    /// attached to `epoch` by `VICTORY_SUBMIT_FUSE` with the ticket's exact GPU point.
    pub(in crate::record::xqueue) fn issued_with_tells(
        &mut self,
        queue: QueueId,
        lane: QueueLane,
        epoch: u64,
        waits: Point,
        value: Option<u64>,
    ) -> smallvec::SmallVec<[(FenceId, u64, Point); 4]> {
        let (l, o) = (lane.index(), lane.other().index());
        if let Some(v) = value {
            self.lanes[l].issued = self.lanes[l].issued.max(v);
            self.lanes[l].after = self.lanes[l].after.max(waits[o]);
            self.label_note_issued(lane, waits);
        }
        if epoch != 0 {
            self.settle_epoch(epoch);
            if let Some(extra) = self.coalesced_epochs.remove(&epoch) {
                for sub_epoch in extra {
                    self.settle_epoch(sub_epoch);
                }
            }
        }
        let point = {
            let q = self.queues.entry(queue).or_default();
            if let Some(v) = value {
                q.pos[l] = q.pos[l].max(v);
            }
            q.issuing = false;
            q.pos
        };
        let mut tells = smallvec::SmallVec::<[(FenceId, u64, Point); 4]>::new();
        if epoch != 0
            && let Some(sigs) = self.fused_signals.remove(&epoch)
        {
            for (fence, fval) in sigs {
                self.record_point(fence, fval, point);
                tells.push((fence, fval, point));
            }
        }
        self.requeue(queue);
        tells
    }
}
