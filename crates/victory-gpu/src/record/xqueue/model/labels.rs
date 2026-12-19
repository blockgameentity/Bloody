//! `VICTORY_LABEL_POINTS`: a value wait follows the label's writer, not everything the other lane issued.
//!
//! The title orders its queues with in-list `WaitOnValue`s on labels other lists write. A submission
//! carrying such a wait used to follow *everything* the other lane had issued
//! ([`Model::ticket`](super::Model)): safe, but with two lanes it makes a compute list wait for the
//! graphics work issued after its label's writer too, and a graphics list for compute lists
//! unrelated to its label, so the lanes barely overlap.
//!
//! With the switch every label write records a point (the writing submission's lane and value, at
//! its issue, exactly as a `Signal` does) and every wait on a label joins the point of the write
//! that reaches its value: a hold the write ends, a wait already met on the CPU (the label's value
//! is read in memory or as in flight, so the wait is skipped by the caller and only joined here),
//! or a hold the poll ends. A wait no recorded write reaches joins the fence's floor (a CPU set
//! needs no GPU wait, as for a `Signal`d fence). Lane timelines are in order, so the writer's value
//! completing means everything it waited for completed too.

use super::{Model, Point, QueueId, join};

impl<P> Model<P> {
    /// Turns the label points on ([`Live::new`](super::super::Live) reads `VICTORY_LABEL_POINTS`).
    pub fn set_precise(&mut self, on: bool) {
        self.precise = on;
    }

    /// Whether value waits follow label points.
    pub fn precise(&self) -> bool {
        self.precise
    }

    /// The submission that wrote the label `fence := value` was issued at `point`: later waits on the
    /// label join it, and holds it meets end with it. Answers how many holds ended; 0 and nothing
    /// recorded when label points are off.
    pub fn label_issued(&mut self, fence: usize, value: u64, point: Point) -> u64 {
        if !self.precise {
            return 0;
        }
        let before = self.stats.resolved_by_signal;
        self.record_point(fence, value, point);
        self.stats.resolved_by_signal - before
    }

    /// Ends the holds `fence >= value` meets on the CPU, each with the point its own wanted value
    /// resolves to (a recorded write, else the fence's floor).
    pub(super) fn release_resolved(&mut self, fence: usize, value: u64) -> u64 {
        let ids: Vec<(QueueId, Point)> = self
            .queues
            .iter()
            .filter_map(|(id, q)| q.hold.filter(|h| h.0 == fence && h.1 <= value).map(|h| (*id, h)))
            .map(|(id, h)| (id, self.resolve(h.0, h.1).unwrap_or([0, 0])))
            .collect();
        for &(id, p) in &ids {
            let q = self.queues.get_mut(&id).expect("listed queue");
            q.hold = None;
            q.pos = join(q.pos, p);
            self.requeue(id);
        }
        ids.len() as u64
    }
}
