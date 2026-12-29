//! `VICTORY_WAIT_SLIM_V3=1` (default OFF): batched release-queue drains on
//! `xqueue-release` (and `xqueue-compute` in dual-worker mode).
//!
//! Instead of acquiring `STATE_LOCK`, calling `publish()`, and toggling
//! `WORKER_BUSY` once for every single `Next::Tell` / `Next::Run` / `Next::Issue`,
//! drains up to [`MAX_BATCH`] contiguous ready items under a single lock hold,
//! stopping immediately after the first `Next::Issue` (keeping other queues
//! un-popped so `submit_fuse` can keep coalescing newly arriving submits while
//! `issue()` runs). Executes all popped items in exact FIFO order outside the
//! lock.
//!
//! No shader cache key change. Portable across Linux and Windows.

use std::sync::Once;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use smallvec::SmallVec;

use super::super::model::{Next, QueueId, WorkerLane};
use super::{ASYNC_RUNS, Live, MutexGuard, State, dual, picked_up, release};

/// Maximum number of ready items drained per `STATE_LOCK` acquisition.
pub(super) const MAX_BATCH: usize = 32;

static RELEASE_BATCHES: AtomicU64 = AtomicU64::new(0);
static RELEASE_ITEMS: AtomicU64 = AtomicU64::new(0);
static RELEASE_US: AtomicU64 = AtomicU64::new(0);

/// Parses `VICTORY_WAIT_SLIM_V3`: default OFF; `1|on|true` (trimmed, ASCII
/// case-insensitive) enables.
pub(super) fn parse_enabled(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

static ENABLED: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_enabled() -> bool {
    let on = parse_enabled(std::env::var("VICTORY_WAIT_SLIM_V3").ok().as_deref());
    ENABLED.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        register_counters();
    }
    on
}

/// Whether `VICTORY_WAIT_SLIM_V3` is enabled (cached `AtomicU8`).
#[inline]
pub(super) fn enabled() -> bool {
    match ENABLED.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
fn register_counters() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("wait_slim_v3.release_batches".to_owned(), RELEASE_BATCHES.load(Relaxed)));
    out.push(("wait_slim_v3.release_items".to_owned(), RELEASE_ITEMS.load(Relaxed)));
    out.push(("wait_slim_v3.release_us".to_owned(), RELEASE_US.load(Relaxed)));
}

pub(super) struct BatchItem<P> {
    pub(super) next: Next<P>,
    pub(super) ahead: Option<Box<dyn FnOnce()>>,
    pub(super) run_queue: Option<QueueId>,
}

pub(super) struct Batch<P> {
    pub(super) items: SmallVec<[BatchItem<P>; 8]>,
    pub(super) has_heavy: bool,
}

impl<P: Send + 'static> Live<P> {
    /// Drains up to [`MAX_BATCH`] ready items under the already-held `STATE_LOCK`
    /// for the single-worker path. Consecutive `Next::Tell` and `Next::Run` items
    /// coalesce into one lock hold, one `publish()`, and one `picked_up()`; stops
    /// immediately after popping one `Next::Issue` so other queues remain open to
    /// `submit_fuse` while `issue()` executes.
    pub(super) fn drain_batch_single(&self, st: &mut MutexGuard<'_, State<P>>) -> Batch<P> {
        let mut items = SmallVec::<[BatchItem<P>; 8]>::new();
        let mut has_heavy = false;
        while items.len() < MAX_BATCH {
            let Some(mut next) = st.model.next() else {
                break;
            };
            let mut ahead = None;
            let stop = match &mut next {
                Next::Issue(t) => {
                    if let Some(coalesce) = self.coalesce.get() {
                        coalesce(&mut st.model, t);
                    }
                    if let Some(look) = self.look.get() {
                        ahead = look(&mut st.model, t);
                    }
                    has_heavy = true;
                    true
                }
                Next::Run(_, _) => {
                    has_heavy = true;
                    false
                }
                Next::Tell { .. } => false,
            };
            items.push(BatchItem {
                next,
                ahead,
                run_queue: None,
            });
            if stop {
                break;
            }
        }
        if !items.is_empty() {
            self.publish(st);
            picked_up();
            RELEASE_BATCHES.fetch_add(1, Relaxed);
            RELEASE_ITEMS.fetch_add(items.len() as u64, Relaxed);
        }
        Batch { items, has_heavy }
    }

    /// Executes a drained single-worker batch outside `STATE_LOCK` in exact FIFO order.
    pub(super) fn execute_batch_single(&'static self, batch: Batch<P>) {
        let started = Instant::now();
        if batch.has_heavy {
            release::WORKER_BUSY.store(true, Relaxed);
        }
        for item in batch.items {
            if let Some(begin) = item.ahead {
                begin();
            }
            match item.next {
                Next::Issue(t) => (self.issue)(t),
                Next::Tell { fence, value, point } => (self.tell)(fence, value, point),
                Next::Run(callback, point) => {
                    ASYNC_RUNS.fetch_add(1, Relaxed);
                    callback.call(point);
                }
            }
        }
        if batch.has_heavy {
            release::WORKER_BUSY.store(false, Relaxed);
        }
        let us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        if us > 0 {
            RELEASE_US.fetch_add(us, Relaxed);
        }
    }

    /// Drains up to [`MAX_BATCH`] ready items under the already-held `STATE_LOCK`
    /// for a dual-worker lane (`Graphics` or `Compute`). Accumulates `Next::Tell`
    /// items and stops after the first `Next::Issue` or `Next::Run` (preserving
    /// exact `finish_run` ordering). Calls `kick()` and `picked_up()` once per batch.
    pub(super) fn drain_batch_dual(
        &'static self,
        st: &mut MutexGuard<'_, State<P>>,
        want: WorkerLane,
    ) -> Batch<P> {
        let is_compute = matches!(want, WorkerLane::Compute);
        let mut items = SmallVec::<[BatchItem<P>; 8]>::new();
        let mut has_heavy = false;
        while items.len() < MAX_BATCH {
            let Some(mut popped) = st.model.next_for(want) else {
                break;
            };
            let mut ahead = None;
            let stop = match &mut popped.next {
                Next::Issue(t) => {
                    if let Some(coalesce) = self.coalesce.get() {
                        coalesce(&mut st.model, t);
                    }
                    if !is_compute
                        && let Some(look) = self.look.get()
                    {
                        ahead = look(&mut st.model, t);
                    }
                    has_heavy = true;
                    true
                }
                Next::Run(_, _) => {
                    has_heavy = true;
                    true
                }
                Next::Tell { .. } => false,
            };
            items.push(BatchItem {
                next: popped.next,
                ahead,
                run_queue: popped.run_queue,
            });
            if stop {
                break;
            }
        }
        if !items.is_empty() {
            // A `Signal` or resolved `Wait` in the batch may unblock work for the other worker.
            self.kick(st);
            picked_up();
            RELEASE_BATCHES.fetch_add(1, Relaxed);
            RELEASE_ITEMS.fetch_add(items.len() as u64, Relaxed);
        }
        Batch { items, has_heavy }
    }

    /// Executes a drained dual-worker batch outside `STATE_LOCK` in exact FIFO order.
    pub(super) fn execute_batch_dual(&'static self, batch: Batch<P>, is_compute: bool) {
        let started = Instant::now();
        if !is_compute && batch.has_heavy {
            release::WORKER_BUSY.store(true, Relaxed);
        }
        for item in batch.items {
            if let Some(begin) = item.ahead {
                begin();
            }
            match item.next {
                Next::Issue(t) => {
                    if is_compute {
                        dual::COMPUTE_WORKER_ISSUED.fetch_add(1, Relaxed);
                    } else {
                        dual::GRAPHICS_WORKER_ISSUED.fetch_add(1, Relaxed);
                    }
                    (self.issue)(t);
                }
                Next::Tell { fence, value, point } => (self.tell)(fence, value, point),
                Next::Run(callback, point) => {
                    ASYNC_RUNS.fetch_add(1, Relaxed);
                    callback.call(point);
                    if let Some(queue) = item.run_queue {
                        self.finish_run(queue);
                    }
                }
            }
        }
        if !is_compute && batch.has_heavy {
            release::WORKER_BUSY.store(false, Relaxed);
        }
        let us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        if us > 0 {
            RELEASE_US.fetch_add(us, Relaxed);
        }
    }
}

#[cfg(test)]
#[path = "wait_slim_v3_tests.rs"]
mod tests;
