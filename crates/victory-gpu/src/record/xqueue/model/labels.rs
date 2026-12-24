//! `VICTORY_LABEL_JOIN` (default on; the older `VICTORY_LABEL_POINTS=1` is the same switch): a value
//! wait follows the label's writer, not everything the other lane issued.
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
//!
//! **The writer's own lane too** (`VICTORY_LABEL_JOIN_WAIT`, default on): a label wait whose writer was
//! issued on the waiter's own lane gets a GPU timeline wait on the writer's
//! value as well. Submission order alone starts the two in order but does not make the waiter's
//! commands wait for the writer's bottom-of-pipe write, which is what the console's `WaitOnValue`
//! does. A wait an earlier submission of the lane made already covers later ones (Vulkan: a wait's second scope includes
//! every later command in submission order).

use super::{FenceId, Model, Point, Queue, QueueId, join};
use crate::record::QueueLane;

/// Label fences kept before the ones nothing holds are dropped (memory bound for a title that writes
/// many distinct addresses); a dropped label falls back to the CPU's view of its value.
const LABEL_FENCES: usize = 1 << 16;

/// What the label path did, by the counters `xqueue.label_*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LabelStats {
    /// GPU waits a submission carries because of a joined label (writer on the waiter's own lane).
    pub gpu_waits: u64,
    /// Holds on a 64-bit label (a 64-bit wait: the title's, w198 every one).
    pub holds_wide: u64,
    /// Holds on an ordinary fence (a title queue `Wait`, not a label).
    pub holds_fence: u64,
    /// Holds on a label with label points off.
    pub holds_off: u64,
    /// Holds on a label no write was ever recorded for (a CPU write, or a list not submitted yet).
    pub holds_no_writer: u64,
    /// Holds on a label written before, but not to the wanted value: the writer is not issued yet.
    pub holds_value_pending: u64,
    /// Waits that found their writer's point at once (no hold).
    pub resolved_at_wait: u64,
    /// Label fences dropped at the cap.
    pub evicted: u64,
}

/// Whether `fence` stands for a label (`crate::list::label_fence`: bit 63 set).
pub fn is_label(fence: FenceId) -> bool {
    (fence as u64) >> 63 != 0
}

/// `queue` follows `p`, the point of what `fence` was waited for: its position, and for a label
/// the part of it that must become a GPU wait.
pub(super) fn follow<P>(q: &mut Queue<P>, fence: FenceId, p: Point, precise: bool) {
    q.pos = join(q.pos, p);
    if precise && is_label(fence) {
        q.lbl = join(q.lbl, p);
    }
}

impl<P> Model<P> {
    /// Turns the label points on ([`Live::new`](super::super::Live) reads `VICTORY_LABEL_JOIN`).
    pub fn set_precise(&mut self, on: bool) {
        self.precise = on;
    }

    /// Whether value waits follow label points.
    pub fn precise(&self) -> bool {
        self.precise
    }

    /// Turns the GPU wait on the writer's own lane on (`VICTORY_LABEL_JOIN_WAIT`).
    pub fn set_label_wait(&mut self, on: bool) {
        self.label_wait = on;
    }

    /// The submission that wrote the label `fence := value` was issued at `point`: later waits on the
    /// label join it, and holds it meets end with it. Answers how many holds ended; 0 and nothing
    /// recorded when label points are off.
    pub fn label_issued(&mut self, fence: usize, value: u64, point: Point) -> u64 {
        if !self.precise {
            return 0;
        }
        if self.fences.len() > LABEL_FENCES {
            self.evict_labels();
        }
        let before = self.stats.resolved_by_signal;
        self.record_point(fence, value, point);
        self.stats.resolved_by_signal - before
    }

    /// Whether a recorded write reaches `fence >= value` (so a wait for it resolves without a hold).
    pub fn label_known(&self, fence: usize, value: u64) -> bool {
        self.precise && self.fences.get(&fence).is_some_and(|f| f.points.range(value..).next().is_some())
    }

    /// Ends the holds `fence >= value` meets on the CPU, each with the point its own wanted value
    /// resolves to (a recorded write, else the fence's floor).
    pub(super) fn release_resolved(&mut self, fence: usize, value: u64) -> u64 {
        if self.held_count == 0 {
            return 0;
        }
        let ids: smallvec::SmallVec<[(QueueId, Point); 8]> = self
            .queues
            .iter()
            .filter_map(|(id, q)| q.hold.filter(|h| h.0 == fence && h.1 <= value).map(|h| (*id, h)))
            .map(|(id, h)| (id, self.resolve(h.0, h.1).unwrap_or([0, 0])))
            .collect();
        self.held_count -= ids.len();
        for &(id, p) in &ids {
            let q = self.queues.get_mut(&id).expect("listed queue");
            q.hold = None;
            follow(q, fence, p, self.precise);
            self.requeue(id);
        }
        ids.len() as u64
    }

    /// A wait just held its queue on `fence`: why (the counters say what is left for the poll).
    pub(super) fn note_hold(&mut self, fence: FenceId) {
        let known_writes = self.fences.get(&fence).is_some_and(|f| !f.points.is_empty() || f.floor != [0, 0]);
        let s = &mut self.labels;
        s.holds_wide += u64::from(is_label(fence) && (fence as u64) >> 62 & 1 == 0);
        if !is_label(fence) {
            s.holds_fence += 1;
        } else if !self.precise {
            s.holds_off += 1;
        } else if known_writes {
            s.holds_value_pending += 1;
        } else {
            s.holds_no_writer += 1;
        }
    }

    /// A wait on `fence` resolved to a recorded point without holding.
    pub(super) fn note_resolved(&mut self, fence: FenceId) {
        if self.precise && is_label(fence) {
            self.labels.resolved_at_wait += 1;
        }
    }

    /// The GPU wait on the writer's own lane that `queue`'s submission on `lane` must carry for the
    /// labels it joined (see the module doc): put into `waits` when not covered already.
    pub(super) fn label_own_wait(&mut self, queue: QueueId, lane: QueueLane, waits: &mut Point) {
        if !self.label_wait {
            return;
        }
        let l = lane.index();
        let Some(q) = self.queues.get(&queue) else { return };
        let need = q.lbl[l];
        if need > self.lanes[l].own_after {
            waits[l] = need;
            self.labels.gpu_waits += 1;
        }
    }

    /// A ticket's submission was issued on `lane` after `waits`.
    pub(super) fn label_note_issued(&mut self, lane: QueueLane, waits: Point) {
        let l = lane.index();
        self.lanes[l].own_after = self.lanes[l].own_after.max(waits[l]);
    }

    /// Drops every label fence nothing holds (their next wait is met by the CPU's view of the label).
    fn evict_labels(&mut self) {
        let held: smallvec::SmallVec<[FenceId; 8]> =
            self.queues.values().filter_map(|q| q.hold.map(|h| h.0)).collect();
        let before = self.fences.len();
        if held.len() > 8 {
            let held_set: rustc_hash::FxHashSet<FenceId> = held.into_iter().collect();
            self.fences.retain(|f, _| !is_label(*f) || held_set.contains(f));
        } else {
            self.fences.retain(|f, _| !is_label(*f) || held.contains(f));
        }
        self.labels.evicted += (before - self.fences.len()) as u64;
        self.shrink_fences_if_sparse();
    }
}

#[cfg(test)]
mod evict_tests {
    use super::*;

    #[test]
    fn evict_labels_preserves_held_and_non_label_fences_and_shrinks() {
        let mut m: Model<u8> = Model::new();
        m.set_precise(true);
        let held_label = (1usize << 63) | 0x40;
        let regular_fence = 0x100usize;
        m.record_point(regular_fence, 1, [1, 0]);
        m.wait(1, held_label, 5, 0, true);
        for i in 0..8192usize {
            let f = (1usize << 63) | (0x1000 + i * 8);
            m.fences.insert(f, Default::default());
        }
        let spiked_cap = m.fences.capacity();
        assert!(spiked_cap > super::super::FENCE_SHRINK_CAP);

        m.evict_labels();
        assert!(m.fences.contains_key(&regular_fence));
        assert_eq!(m.labels.evicted, 8192);
        assert!(m.fences.capacity() < spiked_cap, "expected shrink from {spiked_cap}");
    }
}
