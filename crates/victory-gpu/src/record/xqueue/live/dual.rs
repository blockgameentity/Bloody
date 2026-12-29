//! Dual-worker runtime driver (`VICTORY_ASYNC_COMPUTE_FAST=1`): runs
//! `xqueue-release` for graphics/callbacks and a dedicated `xqueue-compute`
//! thread for async compute submissions so neither lane stalls behind the
//! other's command-buffer recording or `Present`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use parking_lot::MutexGuard;

use super::super::model::WorkerLane;
use super::{Live, Next, POLL, Point, QueueId, State, fast_wake_on, picked_up, poll, xqueue_trim_on};

pub(super) static COMPUTE_WORKER_ISSUED: AtomicU64 = AtomicU64::new(0);
pub(super) static GRAPHICS_WORKER_ISSUED: AtomicU64 = AtomicU64::new(0);
pub(super) static ASYNC_FAST_EMPTY: AtomicU64 = AtomicU64::new(0);

/// Records one empty compute submission fast-forwarded without a `vkQueueSubmit2`.
pub(crate) fn note_async_fast_empty() {
    ASYNC_FAST_EMPTY.fetch_add(1, Relaxed);
}

pub(super) fn counts() -> [(&'static str, u64); 3] {
    [
        ("graphics_worker_issued", GRAPHICS_WORKER_ISSUED.load(Relaxed)),
        ("compute_worker_issued", COMPUTE_WORKER_ISSUED.load(Relaxed)),
        ("async_fast_empty", ASYNC_FAST_EMPTY.load(Relaxed)),
    ]
}

impl<P: Send + 'static> Live<P> {
    /// Enables dual-worker dispatch (`xqueue-release` for graphics + callbacks,
    /// `xqueue-compute` for compute). Must be called before submissions start.
    pub(crate) fn enable_dual_workers(&self) {
        self.dual.store(true, Relaxed);
    }

    #[inline]
    pub(super) fn dual_enabled(&self) -> bool {
        self.dual.load(Relaxed)
    }

    /// Current known `[graphics, compute]` point of `queue` (even while issuing).
    pub(crate) fn queue_pos(&self, queue: QueueId) -> Point {
        self.st().model.queue_pos(queue)
    }

    pub(super) fn start_compute(&'static self) {
        self.compute_started.call_once(|| {
            let spawned = std::thread::Builder::new()
                .name("xqueue-compute".into())
                .spawn(move || self.worker_dual(WorkerLane::Compute));
            if let Err(why) = spawned {
                tracing::error!(%why, "xqueue: failed to spawn xqueue-compute; disabling dual workers");
                self.dual.store(false, Relaxed);
            }
        });
    }

    /// Wakes whichever worker(s) have ready work in `st`.
    pub(super) fn kick_dual_workers(&'static self, st: &mut MutexGuard<'_, State<P>>, holding: u64) {
        let fast = fast_wake_on();
        if st.model.has_ready_for(WorkerLane::Graphics) || (!poll::thread_on() && holding > 0) {
            self.start();
            if !fast || st.wake_waiters > 0 {
                self.wake.notify_one();
            }
        }
        if st.model.has_ready_for(WorkerLane::Compute) {
            self.start_compute();
            if !fast || st.compute_waiters > 0 {
                self.compute_wake.notify_one();
            }
        }
    }

    /// Wakes parked workers after the poller resolved holds.
    pub(super) fn wake_ready_after_poll(&self, st: &mut MutexGuard<'_, State<P>>, holding_dropped: bool) {
        let fast = fast_wake_on();
        if !self.dual_enabled() {
            let should_wake = if fast {
                st.model.has_ready() && st.wake_waiters > 0
            } else {
                holding_dropped
            };
            if should_wake {
                self.wake.notify_one();
            }
            return;
        }
        let wake_g = if fast {
            st.model.has_ready_for(WorkerLane::Graphics) && st.wake_waiters > 0
        } else {
            holding_dropped || st.model.has_ready_for(WorkerLane::Graphics)
        };
        let wake_c = if fast {
            st.model.has_ready_for(WorkerLane::Compute) && st.compute_waiters > 0
        } else {
            holding_dropped || st.model.has_ready_for(WorkerLane::Compute)
        };
        if wake_g {
            self.wake.notify_one();
        }
        if wake_c {
            self.compute_wake.notify_one();
        }
    }

    pub(super) fn finish_run(&'static self, queue: QueueId) {
        let mut st = self.st();
        st.model.finish_run(queue);
        if st.drained_waiters > 0 {
            self.drained.notify_all();
        }
        self.kick(&mut st);
    }

    pub(super) fn worker_dual(&'static self, want: WorkerLane) {
        let is_compute = matches!(want, WorkerLane::Compute);
        let batched = super::wait_slim_v3::enabled();
        loop {
            let mut ahead = None;
            let mut batch = None;
            let next_single = {
                let mut st = self.st();
                let mut trimmed = false;
                loop {
                    if batched {
                        let drained = self.drain_batch_dual(&mut st, want);
                        if !drained.items.is_empty() {
                            batch = Some(drained);
                            break None;
                        }
                    } else if let Some(mut popped) = st.model.next_for(want) {
                        if let (Some(coalesce), Next::Issue(t)) = (self.coalesce.get(), &mut popped.next) {
                            coalesce(&mut st.model, t);
                        }
                        if !is_compute
                            && let (Some(look), Next::Issue(t)) = (self.look.get(), &mut popped.next)
                        {
                            ahead = look(&mut st.model, t);
                        }
                        // A `Signal` or resolved `Wait` may unblock work for the other worker.
                        self.kick(&mut st);
                        picked_up();
                        break Some((popped.next, popped.run_queue));
                    }
                    if st.drained_waiters > 0 {
                        self.drained.notify_all();
                    }
                    if !is_compute && !st.model.has_holds() {
                        let shrink = st.model.shrink_enabled();
                        st.clocks.idle(shrink);
                        st.model.shrink_idle();
                    }
                    if !trimmed && xqueue_trim_on() && victory_core::arena::trim_thread_due() {
                        trimmed = true;
                        MutexGuard::unlocked(&mut st, victory_core::arena::trim_thread_soon);
                        continue;
                    }
                    let cv = if is_compute { &self.compute_wake } else { &self.wake };
                    let wait_inc = |s: &mut State<P>| {
                        if is_compute {
                            s.compute_waiters += 1;
                        } else {
                            s.wake_waiters += 1;
                        }
                    };
                    let wait_dec = |s: &mut State<P>| {
                        if is_compute {
                            s.compute_waiters -= 1;
                        } else {
                            s.wake_waiters -= 1;
                        }
                    };
                    if !st.model.has_holds() {
                        wait_inc(&mut st);
                        cv.wait(&mut st);
                        wait_dec(&mut st);
                        continue;
                    }
                    if poll::thread_on() {
                        if !is_compute {
                            self.start_poller();
                            if !fast_wake_on() || st.poll_waiters > 0 {
                                self.poll_wake.notify_one();
                            }
                        }
                        wait_inc(&mut st);
                        cv.wait_for(&mut st, Duration::from_millis(20));
                        wait_dec(&mut st);
                    } else if !is_compute {
                        wait_inc(&mut st);
                        cv.wait_for(&mut st, POLL);
                        wait_dec(&mut st);
                        let before = super::HOLDING.load(Relaxed);
                        if self.poll(&mut st) && st.space_waiters > 0 {
                            self.space.notify_all();
                        }
                        if st.model.has_ready_for(WorkerLane::Compute)
                            && (!fast_wake_on() || st.compute_waiters > 0 || super::HOLDING.load(Relaxed) < before)
                        {
                            self.start_compute();
                            self.compute_wake.notify_one();
                        }
                    } else {
                        wait_inc(&mut st);
                        cv.wait_for(&mut st, POLL);
                        wait_dec(&mut st);
                    }
                }
            };
            if let Some(batch) = batch {
                self.execute_batch_dual(batch, is_compute);
                continue;
            }
            let Some((next, run_queue)) = next_single else {
                continue;
            };
            if !is_compute {
                super::release::WORKER_BUSY.store(true, Relaxed);
            }
            if let Some(begin) = ahead {
                begin();
            }
            match next {
                Next::Issue(t) => {
                    if is_compute {
                        COMPUTE_WORKER_ISSUED.fetch_add(1, Relaxed);
                    } else {
                        GRAPHICS_WORKER_ISSUED.fetch_add(1, Relaxed);
                    }
                    (self.issue)(t);
                }
                Next::Tell { fence, value, point } => (self.tell)(fence, value, point),
                Next::Run(callback, point) => {
                    super::ASYNC_RUNS.fetch_add(1, Relaxed);
                    callback.call(point);
                    if let Some(queue) = run_queue {
                        self.finish_run(queue);
                    }
                }
            }
            if !is_compute {
                super::release::WORKER_BUSY.store(false, Relaxed);
            }
        }
    }
}
