//! Points of fences, and the holds they end.

use super::*;

impl<P> Model<P> {
    pub(super) fn record_point(&mut self, fence: FenceId, value: u64, point: Point) {
        let f = self.fences.entry(fence).or_default();
        let at = f.points.entry(value).or_insert([0, 0]);
        *at = join(*at, point);
        while f.points.len() > POINTS_PER_FENCE {
            if let Some((_, p)) = f.points.pop_first() {
                f.floor = join(f.floor, p);
            }
        }
        let released = self.release_where(|h| h.0 == fence && h.1 <= value, Some(point));
        self.stats.resolved_by_signal += released;
    }

    /// The fence reached `value` on the CPU (a CPU signal, a bottom-of-pipe
    /// write, a told fence, a poll). Answers how many holds it ended.
    pub fn cpu_reached(&mut self, fence: FenceId, value: u64) -> u64 {
        let f = self.fences.entry(fence).or_default();
        f.cpu = f.cpu.max(value);
        let released = if self.precise {
            self.release_resolved(fence, value)
        } else {
            self.release_where(|h| h.0 == fence && h.1 <= value, None)
        };
        self.stats.resolved_by_cpu += released;
        released
    }

    /// Ends `queue`'s hold without a point (the fence is gone, or a hold
    /// outlived its limit). Answers whether there was one.
    pub fn force_release(&mut self, queue: QueueId) -> bool {
        let released = self.release_where_queue(queue);
        self.stats.resolved_by_force += u64::from(released);
        released
    }

    pub(super) fn release_where_queue(&mut self, queue: QueueId) -> bool {
        let Some(q) = self.queues.get_mut(&queue) else { return false };
        if q.hold.take().is_none() {
            return false;
        }
        self.held_count -= 1;
        self.requeue(queue);
        true
    }

    pub(super) fn release_where(&mut self, held: impl Fn((FenceId, u64)) -> bool, point: Option<Point>) -> u64 {
        if self.held_count == 0 {
            return 0;
        }
        let ids: smallvec::SmallVec<[QueueId; 8]> = self.queues.iter().filter(|(_, q)| q.hold.is_some_and(&held)).map(|(id, _)| *id).collect();
        self.held_count -= ids.len();
        for &id in &ids {
            let q = self.queues.get_mut(&id).expect("listed queue");
            let fence = q.hold.take().map_or(0, |h| h.0);
            if let Some(p) = point {
                labels::follow(q, fence, p, self.precise);
            }
            self.requeue(id);
        }
        ids.len() as u64
    }

    pub(super) fn requeue(&mut self, id: QueueId) {
        let Some(q) = self.queues.get_mut(&id) else { return };
        if !q.ready && q.hold.is_none() && !q.issuing && !q.backlog.is_empty() {
            q.ready = true;
            self.ready.push_back(id);
        }
    }
}
