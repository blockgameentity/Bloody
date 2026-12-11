//! Async compute routing and cross-queue (`DIRECT <-> COMPUTE`) Vulkan timeline
//! semaphore synchronization bridge.
//!
//! When a device exposes an async compute queue (`Device::has_async_compute`)
//! and `VICTORY_ASYNC_COMPUTE != 0`, D3D12 `COMPUTE` (`kind == 2`) command list
//! submissions that contain only compute/copy/barrier commands run on the
//! dedicated compute `Ring` + `VkQueue`.
//!
//! Cross-queue ordering is preserved on the GPU without CPU stalls by mapping
//! D3D12 `ID3D12CommandQueue::Signal(fence, value)` / `Wait(fence, value)`
//! (and console `WaitOnValue` memory waits, plus intra-queue lane fallbacks)
//! to `vkQueueSubmit2` timeline semaphore wait values. Because waits only ever
//! reference values that have already been submitted to the opposite lane, the
//! cross-queue dependency graph is strictly acyclic (deadlock-free).

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use parking_lot::Mutex;
use victory_vulkan::command::streams_are_compute_eligible;
use victory_vulkan::stream::Stream;

/// D3D12 `D3D12_COMMAND_LIST_TYPE_COMPUTE`.
pub const D3D12_COMMAND_LIST_TYPE_COMPUTE: u32 = 2;

/// Maximum signal entries retained per D3D12 fence in the cross-queue bridge.
const MAX_SIGNALS_PER_FENCE: usize = 64;

/// Whether async compute queue routing is enabled (opt-in via
/// `VICTORY_ASYNC_COMPUTE=1`; disabled by default until out-of-order D3D12
/// `Wait`-before-`Signal`, dual-timeline `Fence` completion, and per-queue
/// `target_layout` synchronization are wired).
pub fn async_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASYNC_COMPUTE").is_some_and(|v| v == "1"))
}

/// Which Vulkan submission lane executes a D3D12 submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueLane {
    Graphics = 0,
    Compute = 1,
}

impl QueueLane {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn other(self) -> Self {
        match self {
            QueueLane::Graphics => QueueLane::Compute,
            QueueLane::Compute => QueueLane::Graphics,
        }
    }
}

/// Selects the Vulkan lane for a D3D12 `ExecuteCommandLists` submission.
///
/// Only `D3D12_COMMAND_LIST_TYPE_COMPUTE` (`kind == 2`) submissions with an
/// active async compute ring and 100% compute-queue-eligible commands are
/// routed to [`QueueLane::Compute`]; everything else safely falls back to
/// [`QueueLane::Graphics`].
pub fn select_lane(queue_kind: u32, async_compute_ready: bool, streams: &[Stream]) -> QueueLane {
    if queue_kind == D3D12_COMMAND_LIST_TYPE_COMPUTE
        && async_compute_ready
        && streams_are_compute_eligible(streams)
    {
        QueueLane::Compute
    } else {
        QueueLane::Graphics
    }
}

#[derive(Default)]
struct SyncState {
    /// Highest Vulkan timeline value actually submitted on each lane.
    last_issued: [u64; 2],
    /// Highest timeline value of `lane.other()` already awaited by `lane`.
    lane_waited: [u64; 2],
    /// Most recent `(lane, timeline_value)` submitted by each D3D12 queue.
    queue_last: HashMap<usize, (QueueLane, u64)>,
    /// Recorded `ID3D12CommandQueue::Signal` points per D3D12 fence.
    fence_signals: HashMap<usize, BTreeMap<u64, (QueueLane, u64)>>,
    /// Most recent signalling lane observed for each D3D12 fence.
    fence_last_lane: HashMap<usize, QueueLane>,
    /// Pending cross-queue timeline waits accumulated on each D3D12 queue
    /// (`[graphics_wait_val, compute_wait_val]`).
    pending_waits: HashMap<usize, [u64; 2]>,
}

/// Lock-light cross-queue D3D12 fence <-> Vulkan timeline semaphore bridge.
#[derive(Default)]
pub struct CrossQueueSync {
    state: Mutex<SyncState>,
}

impl CrossQueueSync {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that `queue_id` successfully submitted `timeline_value` on `lane`.
    pub fn on_submit(&self, queue_id: usize, lane: QueueLane, timeline_value: u64) {
        if timeline_value == 0 {
            return;
        }
        let mut s = self.state.lock();
        let slot = &mut s.last_issued[lane.index()];
        *slot = (*slot).max(timeline_value);
        if queue_id != 0 {
            s.queue_last.insert(queue_id, (lane, timeline_value));
        }
    }

    /// Records that `target_lane` successfully submitted a GPU wait for
    /// `target_lane.other()` up to `other_value`.
    pub fn note_waited(&self, target_lane: QueueLane, other_value: u64) {
        if other_value == 0 {
            return;
        }
        let mut s = self.state.lock();
        let slot = &mut s.lane_waited[target_lane.index()];
        *slot = (*slot).max(other_value);
    }

    /// Records a D3D12 `ID3D12CommandQueue::Signal(fence_id, fence_value)`
    /// mapping `fence_value` to the last Vulkan submission made by `queue_id`.
    pub fn on_signal(&self, queue_id: usize, fence_id: usize, fence_value: u64) {
        if queue_id == 0 || fence_id == 0 {
            return;
        }
        let mut s = self.state.lock();
        let Some(&(lane, tl_value)) = s.queue_last.get(&queue_id) else {
            return;
        };
        if tl_value == 0 {
            return;
        }
        s.fence_last_lane.insert(fence_id, lane);
        let signals = s.fence_signals.entry(fence_id).or_default();
        signals.insert(fence_value, (lane, tl_value));
        while signals.len() > MAX_SIGNALS_PER_FENCE {
            signals.pop_first();
        }
    }

    /// Records a D3D12 `ID3D12CommandQueue::Wait(fence_id, fence_value)` on
    /// `queue_id`, queuing a GPU timeline semaphore wait if the fence was
    /// signalled by the opposite lane (or conservatively syncing against the
    /// opposite lane's already-submitted work if the signal has not arrived).
    pub fn on_wait(&self, queue_id: usize, queue_kind: u32, fence_id: usize, fence_value: u64) {
        if queue_id == 0 || fence_id == 0 {
            return;
        }
        let mut s = self.state.lock();
        let resolved = s
            .fence_signals
            .get(&fence_id)
            .and_then(|signals| signals.range(fence_value..).next().map(|(_, &pair)| pair))
            .or_else(|| {
                let src_lane = s.fence_last_lane.get(&fence_id).copied().unwrap_or_else(|| {
                    if queue_kind == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                        QueueLane::Graphics
                    } else {
                        QueueLane::Compute
                    }
                });
                let issued = s.last_issued[src_lane.index()];
                (issued > 0).then_some((src_lane, issued))
            });
        if let Some((src_lane, tl_value)) = resolved
            && tl_value > 0
        {
            let entry = s.pending_waits.entry(queue_id).or_insert([0, 0]);
            let slot = &mut entry[src_lane.index()];
            *slot = (*slot).max(tl_value);
        }
    }

    /// Computes and consumes any cross-queue timeline wait required before
    /// `queue_id` submits on `target_lane`.
    ///
    /// Combines:
    /// 1. Pending `ID3D12CommandQueue::Wait` dependencies targeting `other`.
    /// 2. Intra-queue FIFO ordering when `queue_id` switched lanes (e.g. a
    ///    compute queue falling back to graphics or returning to compute).
    /// 3. Console `WaitOnValue` memory waits (`has_value_wait`).
    ///
    /// Returned values are strictly bounded by `last_issued[other]` so waits
    /// can never form a cycle.
    pub fn take_wait_for_submit(
        &self,
        queue_id: usize,
        target_lane: QueueLane,
        has_value_wait: bool,
    ) -> Option<(QueueLane, u64)> {
        let other = target_lane.other();
        let mut s = self.state.lock();
        let mut needed = 0u64;
        if let Some(pending) = s.pending_waits.get_mut(&queue_id) {
            needed = needed.max(pending[other.index()]);
            pending[other.index()] = 0;
        }
        if let Some(&(prev_lane, prev_val)) = s.queue_last.get(&queue_id)
            && prev_lane == other
        {
            needed = needed.max(prev_val);
        }
        if has_value_wait {
            needed = needed.max(s.last_issued[other.index()]);
        }
        // Invariant: never wait on a value not yet submitted to `other`.
        needed = needed.min(s.last_issued[other.index()]);
        if needed > s.lane_waited[target_lane.index()] {
            Some((other, needed))
        } else {
            None
        }
    }

    /// Consumes any pending `Compute` wait on `queue_id` before `Present` so
    /// swapchain blit / screenshot readback never observes half-written async
    /// compute output even when no `ExecuteCommandLists` sat between `Wait`
    /// and `Present`.
    pub fn take_present_compute_wait(&self, queue_id: usize) -> Option<u64> {
        let mut s = self.state.lock();
        let mut needed = 0u64;
        if let Some(pending) = s.pending_waits.get_mut(&queue_id) {
            needed = needed.max(pending[QueueLane::Compute.index()]);
            pending[QueueLane::Compute.index()] = 0;
        }
        if let Some(&(prev_lane, prev_val)) = s.queue_last.get(&queue_id)
            && prev_lane == QueueLane::Compute
        {
            needed = needed.max(prev_val);
        }
        needed = needed.min(s.last_issued[QueueLane::Compute.index()]);
        (needed > s.lane_waited[QueueLane::Graphics.index()]).then_some(needed)
    }

    /// Drops tracking entries for a destroyed D3D12 command queue.
    pub fn forget_queue(&self, queue_id: usize) {
        if queue_id == 0 {
            return;
        }
        let mut s = self.state.lock();
        s.queue_last.remove(&queue_id);
        s.pending_waits.remove(&queue_id);
    }

    /// Drops tracking entries for a destroyed D3D12 fence.
    pub fn forget_fence(&self, fence_id: usize) {
        if fence_id == 0 {
            return;
        }
        let mut s = self.state.lock();
        s.fence_signals.remove(&fence_id);
        s.fence_last_lane.remove(&fence_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_vulkan::stream::{Command, handles};

    #[test]
    fn select_lane_routes_eligible_compute_lists_and_falls_back_for_graphics() {
        let _serial = crate::test_serial::lock();
        let mut compute_stream = Stream::new();
        compute_stream.push(Command::unbind(handles::compute()));
        compute_stream.push(Command::Dispatch { x: 4, y: 4, z: 1 });

        let mut draw_stream = compute_stream.clone();
        draw_stream.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });

        assert_eq!(
            select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &[compute_stream.clone()]),
            QueueLane::Compute
        );
        assert_eq!(
            select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, false, &[compute_stream.clone()]),
            QueueLane::Graphics
        );
        assert_eq!(
            select_lane(0, true, &[compute_stream.clone()]),
            QueueLane::Graphics
        );
        assert_eq!(
            select_lane(D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &[compute_stream, draw_stream]),
            QueueLane::Graphics
        );
    }

    #[test]
    fn cross_queue_sync_bridges_direct_compute_fences_and_elides_duplicates() {
        let _serial = crate::test_serial::lock();
        let sync = CrossQueueSync::new();
        let direct_q = 0x1000;
        let compute_q = 0x2000;
        let fence_g2c = 0xF001;
        let fence_c2g = 0xF002;

        // DIRECT submits value 3, signals fence_g2c=10 -> COMPUTE waits fence_g2c=10.
        sync.on_submit(direct_q, QueueLane::Graphics, 3);
        sync.on_signal(direct_q, fence_g2c, 10);
        sync.on_wait(compute_q, D3D12_COMMAND_LIST_TYPE_COMPUTE, fence_g2c, 10);
        assert_eq!(
            sync.take_wait_for_submit(compute_q, QueueLane::Compute, false),
            Some((QueueLane::Graphics, 3))
        );
        sync.note_waited(QueueLane::Compute, 3);
        // Redundant wait for <= 3 is elided.
        sync.on_wait(compute_q, D3D12_COMMAND_LIST_TYPE_COMPUTE, fence_g2c, 10);
        assert_eq!(
            sync.take_wait_for_submit(compute_q, QueueLane::Compute, false),
            None
        );

        // COMPUTE submits value 1, signals fence_c2g=5 -> DIRECT waits fence_c2g=5.
        sync.on_submit(compute_q, QueueLane::Compute, 1);
        sync.on_signal(compute_q, fence_c2g, 5);
        sync.on_wait(direct_q, 0, fence_c2g, 5);
        assert_eq!(
            sync.take_wait_for_submit(direct_q, QueueLane::Graphics, false),
            Some((QueueLane::Compute, 1))
        );
        sync.note_waited(QueueLane::Graphics, 1);

        // Intra-queue lane fallback keeps strict FIFO order on the same D3D12 queue:
        // compute_q runs on Compute (val 2), then falls back to Graphics -> must wait Compute 2.
        sync.on_submit(compute_q, QueueLane::Compute, 2);
        assert_eq!(
            sync.take_wait_for_submit(compute_q, QueueLane::Graphics, false),
            Some((QueueLane::Compute, 2))
        );
        sync.note_waited(QueueLane::Graphics, 2);
        sync.on_submit(compute_q, QueueLane::Graphics, 4);
        // Returning to Compute -> must wait Graphics 4.
        assert_eq!(
            sync.take_wait_for_submit(compute_q, QueueLane::Compute, false),
            Some((QueueLane::Graphics, 4))
        );
        sync.note_waited(QueueLane::Compute, 4);

        // Console WaitOnValue forces cross-lane sync to latest submitted value.
        sync.on_submit(direct_q, QueueLane::Graphics, 7);
        assert_eq!(
            sync.take_wait_for_submit(compute_q, QueueLane::Compute, true),
            Some((QueueLane::Graphics, 7))
        );
        sync.note_waited(QueueLane::Compute, 7);

        // Present sync picks up pending Compute wait even without an intervening submit.
        sync.on_submit(compute_q, QueueLane::Compute, 3);
        sync.on_signal(compute_q, fence_c2g, 6);
        sync.on_wait(direct_q, 0, fence_c2g, 6);
        assert_eq!(sync.take_present_compute_wait(direct_q), Some(3));
        sync.note_waited(QueueLane::Graphics, 3);
        assert_eq!(sync.take_present_compute_wait(direct_q), None);

        // Wait before signal clamps to already-submitted values (deadlock-free).
        sync.on_submit(direct_q, QueueLane::Graphics, 9);
        sync.on_wait(compute_q, D3D12_COMMAND_LIST_TYPE_COMPUTE, 0xF999, 99);
        assert_eq!(
            sync.take_wait_for_submit(compute_q, QueueLane::Compute, false),
            Some((QueueLane::Graphics, 9))
        );

        sync.forget_queue(compute_q);
        sync.forget_fence(fence_g2c);
        sync.forget_fence(fence_c2g);
    }
}
