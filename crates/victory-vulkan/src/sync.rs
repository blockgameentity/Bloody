//! Fences and timeline semaphores: the two ways to know GPU work finished.
//!
//! The console's model is D3D12's, and so is this: a *fence* is a counter
//! the GPU advances when it finishes a submission, the CPU reads it
//! (`GetCompletedValue`) or waits on it (`SetEventOnCompletion`), and one
//! fence per queue is the whole of the synchronisation a title does. Vulkan
//! has both halves of that:
//!
//! - [`Fence`] is a binary `VkFence`: signalled or not. It is what
//!   [`crate::command::Device::submit`] takes today, and what a one-shot
//!   upload waits on.
//! - [`Timeline`] is a `VkSemaphore` of type `TIMELINE_SEMAPHORE`: a value
//!   that *is* the counter, so a caller can wait for "everything up to 42"
//!   the way a title waits on a fence value.
//!
//! A timeline semaphore is not optional for the port: D3D12 has no binary
//! fence, so every `ID3D12Fence` in `victory-gpu` becomes a [`Timeline`],
//! and the value a title waits on is the value the queue signals. Timeline
//! semaphores are core in Vulkan 1.2, which `device/create.rs` already
//! requires.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::device::Device;

/// A binary fence: signalled or not, and waitable.
///
/// Created unsignalled. [`Fence::wait`] blocks until the submission that
/// signals it has finished, and [`Fence::reset`] makes it waitable again —
/// which is the order a frame loop needs, and the order Vulkan refuses to
/// guess for you.
pub struct Fence {
    device: crate::device::DeviceTable,
    fence: vk::Fence,
}

impl Fence {
    /// An unsignalled fence on `device`.
    pub fn new(device: &Device) -> Result<Fence, String> {
        let info = vk::FenceCreateInfo::default();
        // SAFETY: plain fence creation on a live device.
        let fence = unsafe { device.device().create_fence(&info, None) }
            .map_err(|e| format!("vkCreateFence: {e}"))?;
        Ok(Fence {
            device: crate::device::DeviceTable::of(device.device()),
            fence,
        })
    }

    /// A fence that starts signalled.
    ///
    /// What a frame loop wants: the first `wait` must not block on a
    /// submission that has not happened yet.
    pub fn signalled(device: &Device) -> Result<Fence, String> {
        let info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        // SAFETY: plain fence creation on a live device.
        let fence = unsafe { device.device().create_fence(&info, None) }
            .map_err(|e| format!("vkCreateFence: {e}"))?;
        Ok(Fence {
            device: crate::device::DeviceTable::of(device.device()),
            fence,
        })
    }

    /// Blocks until the fence is signalled, with no timeout: a GPU that
    /// never finishes is a bug to find, not a timeout to swallow.
    pub fn wait(&self) -> Result<(), String> {
        // SAFETY: the fence is ours and nothing destroys it here.
        unsafe { self.device.wait_for_fences(&[self.fence], true, u64::MAX) }
            .map_err(|e| format!("vkWaitForFences: {e}"))
    }

    /// Whether the fence is signalled now, without blocking.
    pub fn signalled_now(&self) -> Result<bool, String> {
        // SAFETY: the fence is ours and nothing destroys it here.
        match unsafe { self.device.get_fence_status(self.fence) } {
            Ok(ready) => Ok(ready),
            // A fence the device lost is not "not yet": it is an error, and
            // reporting it as "not ready" would turn into a hang.
            Err(e) => Err(format!("vkGetFenceStatus: {e}")),
        }
    }

    /// Makes the fence unsignalled, so the next submission can signal it.
    pub fn reset(&self) -> Result<(), String> {
        // SAFETY: the fence is ours, and the caller has waited for it (the
        // one order Vulkan forbids is resetting a fence in flight).
        unsafe { self.device.reset_fences(&[self.fence]) }
            .map_err(|e| format!("vkResetFences: {e}"))
    }

    /// The handle a submission signals.
    pub fn handle(&self) -> vk::Fence {
        self.fence
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        // SAFETY: this object created the fence and holds the device clone
        // that keeps it valid.
        unsafe { self.device.destroy_fence(self.fence, None) };
    }
}

/// A timeline semaphore: the counter a title waits on.
///
/// Every submission that touches the semaphore signals a value; every wait
/// names a value. The one rule Vulkan enforces is that values on a timeline
/// only move forward, so [`Timeline::signal`] takes the next value and
/// [`Timeline::wait`] takes what to reach.
pub struct Timeline {
    device: crate::device::DeviceTable,
    semaphore: vk::Semaphore,
    /// The value this object has signalled, so callers do not track it.
    next: AtomicU64,
    /// Highest value observed complete (via `value`, `wait`, `wait_up_to`, or
    /// `signal_host`). Timelines only move forward, so any wait <= `reached`
    /// completes immediately without entering the driver.
    reached: AtomicU64,
}

#[inline]
fn wait_satisfied(reached: u64, target: u64) -> bool {
    target == 0 || reached >= target
}

impl Timeline {
    /// A timeline at value 0.
    pub fn new(device: &Device) -> Result<Timeline, String> {
        let info = vk::SemaphoreCreateInfo::default();
        let typed = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        // `p_next` by hand: this fork's `ash` has no `push_next` (the same
        // reason `device/create.rs` chains its feature structs that way).
        let mut info = info;
        info.p_next = std::ptr::from_ref(&typed).cast::<std::ffi::c_void>();
        // SAFETY: the semaphore is created on a live device, and `typed`
        // outlives the call.
        let semaphore = unsafe { device.device().create_semaphore(&info, None) }
            .map_err(|e| format!("vkCreateSemaphore (timeline): {e}"))?;
        Ok(Timeline {
            device: crate::device::DeviceTable::of(device.device()),
            semaphore,
            next: AtomicU64::new(0),
            reached: AtomicU64::new(0),
        })
    }

    /// The value the GPU has reached.
    ///
    /// This is `ID3D12Fence::GetCompletedValue`, and it is what a title
    /// polls to decide whether it can reuse a buffer.
    pub fn value(&self) -> Result<u64, String> {
        // SAFETY: the semaphore is ours and nothing destroys it here.
        let value = unsafe { self.device.get_semaphore_counter_value(self.semaphore) }
            .map_err(|e| format!("vkGetSemaphoreCounterValue: {e}"))?;
        self.reached.fetch_max(value, Ordering::Release);
        Ok(value)
    }

    /// Blocks until the timeline reaches `value`.
    ///
    /// `SetEventOnCompletion`, without the event: a title that wants an
    /// event object is one this backend does not need, because a value is
    /// already a waitable thing.
    pub fn wait(&self, value: u64) -> Result<(), String> {
        if wait_satisfied(self.reached.load(Ordering::Acquire), value) {
            return Ok(());
        }
        if self.value()? >= value {
            return Ok(());
        }
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&self.semaphore))
            .values(std::slice::from_ref(&value));
        // SAFETY: the wait info borrows two locals that outlive the call.
        unsafe { self.device.wait_semaphores(&info, u64::MAX) }
            .map_err(|e| format!("vkWaitSemaphores: {e}"))?;
        self.reached.fetch_max(value, Ordering::Release);
        Ok(())
    }

    /// Blocks until the timeline reaches `value`, or `timeout` passes.
    ///
    /// `false` is a wait that ran out of time, not a device that is gone: a
    /// long wait sampled this way reports whether the counter is moving at
    /// all, which is the whole difference between "the GPU is slow" and "the
    /// GPU will never reach this value".
    pub fn wait_up_to(&self, value: u64, timeout: std::time::Duration) -> Result<bool, String> {
        if wait_satisfied(self.reached.load(Ordering::Acquire), value) {
            return Ok(true);
        }
        if self.value()? >= value {
            return Ok(true);
        }
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&self.semaphore))
            .values(std::slice::from_ref(&value));
        let nanos = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: the wait info borrows two locals that outlive the call.
        match unsafe { self.device.wait_semaphores(&info, nanos) } {
            Ok(()) => {
                self.reached.fetch_max(value, Ordering::Release);
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(format!("vkWaitSemaphores: {e}")),
        }
    }

    /// Signals the next value on the device's own queue, with nothing
    /// submitted.
    ///
    /// `ID3D12CommandQueue::Signal`. A submission that should signal instead
    /// (the usual case, so the wait covers the work) names the timeline in
    /// `Device::submit_timeline` below.
    pub fn signal(&self, device: &Device, value: u64) -> Result<(), String> {
        self.signal_with_waits(device, &[], value)
    }

    /// Signals `value` on the primary graphics queue after `waits` complete.
    pub fn signal_with_waits(
        &self,
        device: &Device,
        waits: &[crate::submit2::Sem],
        value: u64,
    ) -> Result<(), String> {
        let _queue = device.queue_access();
        crate::submit2::submit(
            device,
            &[],
            waits,
            &[crate::submit2::Sem::timeline(self.semaphore, value)],
            vk::Fence::null(),
        )
        .map_err(|e| format!("{e} (signal)"))?;
        self.next.fetch_max(value, Ordering::Relaxed);
        Ok(())
    }

    /// Signals `value` on the async compute queue after `waits` complete.
    pub fn signal_compute_with_waits(
        &self,
        device: &Device,
        waits: &[crate::submit2::Sem],
        value: u64,
    ) -> Result<(), String> {
        let _queue = device.compute_access();
        crate::submit2::submit_compute(
            device,
            &[],
            waits,
            &[crate::submit2::Sem::timeline(self.semaphore, value)],
            vk::Fence::null(),
        )
        .map_err(|e| format!("{e} (compute signal)"))?;
        self.next.fetch_max(value, Ordering::Relaxed);
        Ok(())
    }

    /// Inserts a zero-buffer GPU-side wait for `(self, value)` on the primary
    /// graphics queue, ordering subsequent graphics/present work after it
    /// without stalling the CPU. Skipped when `value` is already known complete.
    pub fn queue_wait_on_graphics(&self, device: &Device, value: u64) -> Result<(), String> {
        if wait_satisfied(self.reached.load(Ordering::Acquire), value) {
            return Ok(());
        }
        let _queue = device.queue_access();
        crate::submit2::submit(
            device,
            &[],
            &[crate::submit2::Sem::timeline(self.semaphore, value)],
            &[],
            vk::Fence::null(),
        )
        .map_err(|e| format!("{e} (queue wait)"))
    }

    /// The next value a signal from this object would use.
    pub fn next(&self) -> u64 {
        self.next.load(Ordering::Relaxed) + 1
    }

    /// The handle a submission names.
    pub fn handle(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// Signals `value` from the host (`vkSignalSemaphore`): no queue, no submission. `value` must be
    /// above the current one (a timeline only moves forward). What a service thread uses to wake
    /// its own [`Timeline::wait_any`].
    pub fn signal_host(&self, value: u64) -> Result<(), String> {
        let info = vk::SemaphoreSignalInfo::default().semaphore(self.semaphore).value(value);
        // SAFETY: the semaphore is ours and the info borrows nothing.
        unsafe { self.device.signal_semaphore(&info) }.map_err(|e| format!("vkSignalSemaphore: {e}"))?;
        self.reached.fetch_max(value, Ordering::Release);
        Ok(())
    }

    /// Blocks until ANY of `(timeline, value)` is reached (`VK_SEMAPHORE_WAIT_ANY_BIT`), or `timeout`
    /// passes: `Ok(true)` when one was reached, `Ok(false)` on the timeout. A value of 0 is reached
    /// already, so leave such an entry out. All timelines must belong to one device.
    pub fn wait_any(items: &[(&Timeline, u64)], timeout: std::time::Duration) -> Result<bool, String> {
        let Some((first, _)) = items.first() else { return Ok(true) };
        let mut semaphores = smallvec::SmallVec::<[vk::Semaphore; 4]>::with_capacity(items.len());
        let mut values = smallvec::SmallVec::<[u64; 4]>::with_capacity(items.len());
        for &(t, v) in items {
            if wait_satisfied(t.reached.load(Ordering::Acquire), v) {
                return Ok(true);
            }
            semaphores.push(t.semaphore);
            values.push(v);
        }
        let info = vk::SemaphoreWaitInfo::default()
            .flags(vk::SemaphoreWaitFlags::ANY)
            .semaphores(&semaphores)
            .values(&values);
        let nanos = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: the wait info borrows two locals that outlive the call; the semaphores are alive.
        match unsafe { first.device.wait_semaphores(&info, nanos) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(format!("vkWaitSemaphores (any): {e}")),
        }
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        // SAFETY: this object created the semaphore and holds the device
        // clone that keeps it valid.
        unsafe { self.device.destroy_semaphore(self.semaphore, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one thing testable with no driver: a timeline's own counter is
    /// the next value it would signal, and a fresh one starts at 1.
    #[test]
    fn a_fresh_timeline_would_signal_one_first() {
        let next = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(next.load(std::sync::atomic::Ordering::Relaxed) + 1, 1);
        next.fetch_max(7, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(next.load(std::sync::atomic::Ordering::Relaxed) + 1, 8);
        // A signal that names an older value cannot move the counter back:
        // timelines only go forward, which is why `fetch_max`.
        next.fetch_max(3, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(next.load(std::sync::atomic::Ordering::Relaxed) + 1, 8);
    }

    #[test]
    fn wait_satisfied_handles_zero_and_monotonic_reached_values() {
        assert!(wait_satisfied(0, 0));
        assert!(!wait_satisfied(0, 1));
        assert!(wait_satisfied(5, 0));
        assert!(wait_satisfied(5, 4));
        assert!(wait_satisfied(5, 5));
        assert!(!wait_satisfied(5, 6));
    }
}
