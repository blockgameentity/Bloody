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
        let q = self.queues.get(&queue)?;
        if q.hold.is_some() {
            return None;
        }
        q.backlog.front()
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
}
