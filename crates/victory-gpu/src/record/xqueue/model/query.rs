//! What the model answers without changing its queues.

use super::*;

impl<P> Model<P> {
    /// Whether `queue` has a hold, a backlog or a submission being issued.
    pub fn busy(&self, queue: QueueId) -> bool {
        self.queues.get(&queue).is_some_and(Queue::busy)
    }

    /// What makes `queue` busy: `(a hold, a submission being issued, backlog items)`.
    pub fn busy_kind(&self, queue: QueueId) -> (bool, bool, usize) {
        self.queues.get(&queue).map_or((false, false, 0), |q| (q.hold.is_some(), q.issuing, q.backlog.len()))
    }

    /// Where `queue` stands on each lane (what a `Signal` made now would
    /// follow), or `None` while a submission, a hold or a backlog makes it
    /// unknown.
    pub fn position(&self, queue: QueueId) -> Option<Point> {
        match self.queues.get(&queue) {
            None => Some([0, 0]),
            Some(q) if q.busy() => None,
            Some(q) => Some(q.pos),
        }
    }

    /// Whether any queue holds or has a backlog.
    pub fn any_backlog(&self) -> bool {
        self.queues.values().any(|q| q.hold.is_some() || !q.backlog.is_empty())
    }

    /// Whether any queue is ready for [`Model::next`] (zero allocation).
    pub fn has_ready(&self) -> bool {
        !self.ready.is_empty()
    }

    /// Number of queues currently held (O(1), zero allocation).
    pub fn hold_count(&self) -> usize {
        debug_assert_eq!(self.held_count, self.queues.values().filter(|q| q.hold.is_some()).count());
        self.held_count
    }

    /// Whether any queue is currently held (O(1), zero allocation).
    pub fn has_holds(&self) -> bool {
        self.held_count > 0
    }

    /// Whether `queue` is currently held (zero allocation).
    pub fn is_held(&self, queue: QueueId) -> bool {
        self.queues.get(&queue).is_some_and(|q| q.hold.is_some())
    }

    /// The number of the hold `queue` is in (each hold has its own), `None` when it is not held.
    pub fn hold_id(&self, queue: QueueId) -> Option<u64> {
        self.queues.get(&queue).filter(|q| q.hold.is_some()).map(|q| q.hold_id)
    }

    /// The point `queue`'s next work follows.
    pub fn pos(&self, queue: QueueId) -> Point {
        self.queues.get(&queue).map_or([0, 0], |q| q.pos)
    }

    /// Every hold: `(queue, fence, value)`.
    pub fn holds(&self) -> Holds {
        self.queues.iter().filter_map(|(id, q)| q.hold.map(|(f, v)| (*id, f, v))).collect()
    }

    /// The highest value issued on `lane`.
    pub fn lane_issued(&self, lane: QueueLane) -> u64 {
        self.lanes[lane.index()].issued
    }

    /// A wait of `lane` on the other lane up to `value` was submitted outside a
    /// ticket (the present's).
    pub fn note_lane_waited(&mut self, lane: QueueLane, value: u64) {
        let l = &mut self.lanes[lane.index()];
        l.after = l.after.max(value);
    }

    /// The value `lane` would still have to wait on the other lane for, to
    /// follow `point` (0 = nothing).
    pub fn wait_needed(&self, lane: QueueLane, point: Point) -> u64 {
        let need = point[lane.other().index()];
        if need > self.lanes[lane.index()].after { need } else { 0 }
    }

    /// The newest backlog epoch, 0 when nothing is queued: what something
    /// retired now must see [`passed`](Self::passed) before it is freed.
    pub fn gate(&self) -> u64 {
        if self.outstanding.is_empty() { 0 } else { self.next_epoch }
    }

    /// Whether every backlog submission up to `gate` has been issued.
    pub fn passed(&self, gate: u64) -> bool {
        self.outstanding.first_key_value().is_none_or(|(&e, _)| e > gate)
    }

    /// The oldest backlog epoch not yet issued (`u64::MAX` = none).
    pub fn oldest_outstanding(&self) -> u64 {
        self.outstanding.first_key_value().map_or(u64::MAX, |(&e, _)| e)
    }
}
