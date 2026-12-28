//! The order between the async compute queue and work of ours that writes an existing image again.
//!
//! A stale texture is detiled into its own `VkImage` on the primary queue (`detile::run_detile_in_place`).
//! Its first barrier covers what the primary queue was given before it; a compute submission that may still
//! sample the old texels runs on another queue, which no barrier reaches. Two rules close that, both between
//! submissions that are already on a queue, so the wait graph has no cycle:
//!
//! - the rewrite waits on the GPU for the newest compute submission made before it (write after read; a
//!   timeline signal covers everything given to that queue earlier);
//! - every later compute submission waits for the rewrite, as for any image work of ours (`TransferSync::primary`).
//!
//! [`LaneOrder`] holds its lock over look, submit and note on both sides. Without it a compute submission
//! between the rewrite's look and its note would neither be waited for nor wait.
//!
//! Lock order: `queue_access` or `compute_access` first (one mutex on a device with one queue), then this one.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk::{self, Handle as _};
use parking_lot::Mutex;

use super::queue::TransferSync;
use crate::submit2::Sem;

/// `(semaphore, value)`.
type Point = (u64, u64);
type Points = smallvec::SmallVec<[Point; 4]>;

#[derive(Default)]
struct State {
    /// What the newest submission on the compute queue signals.
    newest: Option<Point>,
    /// The `newest` the primary queue has already waited for.
    waited: Option<Point>,
}

#[derive(Default)]
pub(super) struct LaneOrder(Mutex<State>);

static WAITS: AtomicU64 = AtomicU64::new(0);

/// Image rewrites that waited for the compute queue.
pub fn rewrite_waits() -> u64 {
    WAITS.load(Relaxed)
}

impl LaneOrder {
    /// Runs `submit` for the compute queue with the image work it has to wait for; `signal` is what it signals.
    fn compute(
        &self,
        sync: &TransferSync,
        signal: Option<Point>,
        submit: impl FnOnce(&Points) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut state = self.0.lock();
        let pending = sync.primary_pending();
        submit(&pending)?;
        sync.primary_waited(&pending);
        if signal.is_some() {
            state.newest = signal;
        }
        Ok(())
    }

    /// Runs `submit` for the primary queue with the compute work it has to wait for; `signal` is what it signals.
    fn rewrite(
        &self,
        sync: &TransferSync,
        signal: Point,
        submit: impl FnOnce(Option<Point>) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut state = self.0.lock();
        let wait = state.newest.filter(|_| state.newest != state.waited);
        submit(wait)?;
        sync.note_primary(signal.0, signal.1);
        if wait.is_some() {
            state.waited = wait;
            WAITS.fetch_add(1, Relaxed);
        }
        Ok(())
    }
}

fn sem((semaphore, value): Point) -> Sem {
    Sem::timeline(vk::Semaphore::from_raw(semaphore), value)
}

impl super::Device {
    /// See [`LaneOrder::compute`]. The caller holds [`Self::compute_access`].
    pub(crate) fn order_compute(
        &self,
        signals: &[Sem],
        submit: impl FnOnce(&[Sem]) -> Result<(), String>,
    ) -> Result<(), String> {
        // On the primary queue itself submission order and the barrier are enough.
        let signal = signals.iter().rfind(|s| s.value > 0 && self.has_async_compute());
        self.lane_order.compute(&self.transfer_sync, signal.map(|s| (s.semaphore.as_raw(), s.value)), |pending| {
            let waits: smallvec::SmallVec<[Sem; 4]> = pending.iter().map(|&p| sem(p)).collect();
            submit(&waits)
        })
    }

    /// See [`LaneOrder::rewrite`]. The caller holds [`Self::queue_access`].
    pub(crate) fn order_rewrite(
        &self,
        signal: Sem,
        submit: impl FnOnce(Option<Sem>) -> Result<(), String>,
    ) -> Result<(), String> {
        let signal = (signal.semaphore.as_raw(), signal.value);
        self.lane_order.rewrite(&self.transfer_sync, signal, |wait| submit(wait.map(sem)))
    }
}

#[cfg(test)]
#[path = "lane_order_tests.rs"]
mod tests;
