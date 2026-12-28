//! Dual-worker queue selection (`VICTORY_ASYNC_COMPUTE_FAST=1`): lets the
//! graphics worker (`xqueue-release`) and async compute worker
//! (`xqueue-compute`) pull independent work from the same [`Model`] without
//! either lane stalling behind the other's recording time or `Present`
//! callbacks, while keeping strict per-queue FIFO order (`q.issuing`).

use super::{Item, Model, Next, Point, QueueId, labels};
use crate::record::submit2::QueueLane;

/// Which worker thread is pulling work from [`Model::next_for`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::record::xqueue) enum WorkerLane {
    /// Issues `QueueLane::Graphics` tickets, `Item::Run` callbacks (e.g.
    /// `Present`), and shared control items (`Item::Wait`, `Item::Signal`).
    Graphics,
    /// Issues `QueueLane::Compute` tickets and shared control items
    /// (`Item::Wait`, `Item::Signal`). Never blocks on `Item::Run`.
    Compute,
}

impl WorkerLane {
    #[inline]
    pub(in crate::record::xqueue) const fn matches_submit(self, lane: QueueLane) -> bool {
        matches!(
            (self, lane),
            (WorkerLane::Graphics, QueueLane::Graphics) | (WorkerLane::Compute, QueueLane::Compute)
        )
    }

    #[inline]
    const fn accepts_item<P>(self, item: &Item<P>) -> bool {
        match item {
            Item::Wait { .. } | Item::Signal { .. } => true,
            Item::Run(_) => matches!(self, WorkerLane::Graphics),
            Item::Submit { lane, .. } => self.matches_submit(*lane),
        }
    }
}

/// Result of [`Model::next_for`]. When `next` is `Next::Run`, `run_queue` holds
/// the owning queue whose `issuing` flag was set so no second worker can pop
/// that queue's subsequent items until [`Model::finish_run`] runs.
pub(in crate::record::xqueue) struct NextFor<P> {
    pub(in crate::record::xqueue) next: Next<P>,
    pub(in crate::record::xqueue) run_queue: Option<QueueId>,
}

impl<P> Model<P> {
    /// Returns whether any ready queue has a front item `want` can process now.
    pub(in crate::record::xqueue) fn has_ready_for(&self, want: WorkerLane) -> bool {
        self.ready.iter().any(|&id| {
            let Some(q) = self.queues.get(&id) else {
                return false;
            };
            if q.hold.is_some() || q.issuing {
                return false;
            }
            q.backlog.front().is_some_and(|item| want.accepts_item(item))
        })
    }

    /// Pops the next item ready for `want` while skipping ready queues whose
    /// front item belongs exclusively to the other worker.
    ///
    /// Invariants preserved:
    /// - Strict per-queue FIFO order: `q.issuing` is set across both
    ///   `Next::Issue` (cleared by [`Self::issued`]) AND `Next::Run` (cleared
    ///   by [`Self::finish_run`]), so a single title queue never has two items
    ///   executing concurrently on different workers.
    /// - Strictly acyclic GPU wait graph: `Item::Signal` only records `q.pos`
    ///   after all earlier submissions of `q` have completed `issued()`.
    /// - Per-lane `after`/`own_after` serialization: only one worker thread
    ///   ever pulls `Submit` tickets for each `QueueLane`.
    pub(in crate::record::xqueue) fn next_for(&mut self, want: WorkerLane) -> Option<NextFor<P>> {
        let mut idx = 0;
        while idx < self.ready.len() {
            let id = self.ready[idx];
            let Some(q) = self.queues.get_mut(&id) else {
                self.ready.remove(idx);
                continue;
            };
            if q.hold.is_some() || q.issuing {
                q.ready = false;
                self.ready.remove(idx);
                continue;
            }
            let Some(front) = q.backlog.front() else {
                q.ready = false;
                self.ready.remove(idx);
                continue;
            };
            if !want.accepts_item(front) {
                idx += 1;
                continue;
            }
            let item = q.backlog.pop_front().expect("front just seen");
            match item {
                Item::Wait { fence, value } => match self.resolve(fence, value) {
                    Some(p) => {
                        let q = self.queues.get_mut(&id).expect("ready queue");
                        labels::follow(q, fence, p, self.precise);
                        // Stay at `idx` to inspect the next item of `id` immediately.
                    }
                    None => {
                        self.stats.wait_before_signal += 1;
                        self.stats.holds += 1;
                        self.note_hold(fence);
                        let q = self.queues.get_mut(&id).expect("ready queue");
                        q.hold = Some((fence, value));
                        q.hold_id = self.stats.holds;
                        self.held_count += 1;
                        q.ready = false;
                        self.ready.remove(idx);
                    }
                },
                Item::Signal { fence, value } => {
                    let point = q.pos;
                    self.record_point(fence, value, point);
                    return Some(NextFor {
                        next: Next::Tell { fence, value, point },
                        run_queue: None,
                    });
                }
                Item::Run(callback) => {
                    let pos = q.pos;
                    q.issuing = true;
                    q.ready = false;
                    self.ready.remove(idx);
                    return Some(NextFor {
                        next: Next::Run(callback, pos),
                        run_queue: Some(id),
                    });
                }
                Item::Submit { lane, value_wait, payload, epoch } => {
                    q.issuing = true;
                    q.ready = false;
                    self.ready.remove(idx);
                    self.last_popped_vw = value_wait;
                    return Some(NextFor {
                        next: Next::Issue(self.ticket(id, lane, value_wait, payload, epoch)),
                        run_queue: None,
                    });
                }
            }
        }
        None
    }

    /// Completes an in-flight `Next::Run` callback popped by [`Self::next_for`],
    /// clearing `q.issuing` and returning `queue` to `ready` if more work waits.
    pub(in crate::record::xqueue) fn finish_run(&mut self, queue: QueueId) {
        if let Some(q) = self.queues.get_mut(&queue) {
            q.issuing = false;
            self.requeue(queue);
        }
    }

    /// Current known point of `queue` (even while issuing). Used by empty
    /// compute fast-forwarding (`VICTORY_ASYNC_COMPUTE_FAST`).
    pub(in crate::record::xqueue) fn queue_pos(&self, queue: QueueId) -> Point {
        self.pos(queue)
    }
}
