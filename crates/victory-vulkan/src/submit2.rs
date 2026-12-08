//! `vkQueueSubmit2` (`docs/vulkan-1.4.md` step 6): one submission described
//! with `VkSubmitInfo2`, where a semaphore carries its own value and stage
//! mask instead of three parallel arrays and a `VkTimelineSemaphoreSubmitInfo`
//! chain.
//!
//! The behaviour is the one `vkQueueSubmit` had: every wait is at
//! `ALL_COMMANDS` (the backend sends rendering and simulation down one queue,
//! so no narrower stage can be vouched for) and every signal after
//! `ALL_COMMANDS`. A device without `synchronization2` falls back to the v1
//! call, which is what the caller used before.

use ash::vk;

use crate::device::Device;

/// A semaphore to wait on or signal, with its timeline value (ignored for a
/// binary semaphore).
#[derive(Clone, Copy, Debug)]
pub struct Sem {
    pub semaphore: vk::Semaphore,
    pub value: u64,
}

impl Sem {
    /// A binary semaphore.
    pub fn binary(semaphore: vk::Semaphore) -> Sem {
        Sem {
            semaphore,
            value: 0,
        }
    }

    /// A timeline semaphore at `value`.
    pub fn timeline(semaphore: vk::Semaphore, value: u64) -> Sem {
        Sem { semaphore, value }
    }

    fn info(self) -> vk::SemaphoreSubmitInfo<'static> {
        vk::SemaphoreSubmitInfo::default()
            .semaphore(self.semaphore)
            .value(self.value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
    }
}

/// Submits `buffers` on the device's primary queue, waiting for `waits` (plus
/// any pending async staging transfer barrier) and signalling `signals`, with
/// `fence` (null for none). The caller holds the queue lock.
pub fn submit(
    device: &Device,
    buffers: &[vk::CommandBuffer],
    waits: &[Sem],
    signals: &[Sem],
    fence: vk::Fence,
) -> Result<(), String> {
    if let Some((sem, val)) = device.pending_transfer_wait() {
        let mut all_waits = Vec::with_capacity(waits.len() + 1);
        all_waits.extend_from_slice(waits);
        all_waits.push(Sem::timeline(sem, val));
        submit_raw(device, device.queue(), buffers, &all_waits, signals, fence)?;
        device.mark_transfer_waited(val);
        Ok(())
    } else {
        submit_raw(device, device.queue(), buffers, waits, signals, fence)
    }
}

/// Submits `buffers` on an explicit `queue` (for example the async transfer
/// queue), waiting for `waits` and signalling `signals`, without injecting a
/// self-wait on pending transfer uploads. The caller holds `queue`'s lock.
pub fn submit_on(
    device: &Device,
    queue: vk::Queue,
    buffers: &[vk::CommandBuffer],
    waits: &[Sem],
    signals: &[Sem],
    fence: vk::Fence,
) -> Result<(), String> {
    submit_raw(device, queue, buffers, waits, signals, fence)
}

/// Submits `buffers` on [`Device::compute_queue`], waiting for `waits` (plus
/// any pending async staging transfer barrier not yet seen by compute) and
/// signalling `signals`. The caller holds [`Device::compute_access`].
pub fn submit_compute(
    device: &Device,
    buffers: &[vk::CommandBuffer],
    waits: &[Sem],
    signals: &[Sem],
    fence: vk::Fence,
) -> Result<(), String> {
    if let Some((sem, val)) = device.pending_transfer_wait_compute() {
        let mut all_waits = Vec::with_capacity(waits.len() + 1);
        all_waits.extend_from_slice(waits);
        all_waits.push(Sem::timeline(sem, val));
        submit_raw(
            device,
            device.compute_queue(),
            buffers,
            &all_waits,
            signals,
            fence,
        )?;
        device.mark_transfer_waited_compute(val);
        Ok(())
    } else {
        submit_raw(
            device,
            device.compute_queue(),
            buffers,
            waits,
            signals,
            fence,
        )
    }
}

fn submit_raw(
    device: &Device,
    queue: vk::Queue,
    buffers: &[vk::CommandBuffer],
    waits: &[Sem],
    signals: &[Sem],
    fence: vk::Fence,
) -> Result<(), String> {
    if !device.extensions.synchronization2 {
        return submit_v1(device, queue, buffers, waits, signals, fence);
    }
    let wait_infos: Vec<_> = waits.iter().map(|s| s.info()).collect();
    let signal_infos: Vec<_> = signals.iter().map(|s| s.info()).collect();
    let buffer_infos: Vec<_> = buffers
        .iter()
        .map(|b| vk::CommandBufferSubmitInfo::default().command_buffer(*b))
        .collect();
    let info = vk::SubmitInfo2::default()
        .wait_semaphore_infos(&wait_infos)
        .command_buffer_infos(&buffer_infos)
        .signal_semaphore_infos(&signal_infos);
    // SAFETY: `queue` is this device's and its lock is held by the caller;
    // the infos are locals that outlive the call, and the buffers were
    // recorded before they got here.
    unsafe { device.device().queue_submit2(queue, &[info], fence) }
        .map_err(|e| format!("vkQueueSubmit2: {e}"))
}

/// The v1 form of [`submit_raw`], for a device with no `synchronization2`.
fn submit_v1(
    device: &Device,
    queue: vk::Queue,
    buffers: &[vk::CommandBuffer],
    waits: &[Sem],
    signals: &[Sem],
    fence: vk::Fence,
) -> Result<(), String> {
    let wait_semaphores: Vec<_> = waits.iter().map(|s| s.semaphore).collect();
    let wait_values: Vec<_> = waits.iter().map(|s| s.value).collect();
    let signal_semaphores: Vec<_> = signals.iter().map(|s| s.semaphore).collect();
    let signal_values: Vec<_> = signals.iter().map(|s| s.value).collect();
    let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
    let timeline = vk::TimelineSemaphoreSubmitInfo::default()
        .wait_semaphore_values(&wait_values)
        .signal_semaphore_values(&signal_values);
    let mut submit = vk::SubmitInfo::default()
        .wait_semaphores(&wait_semaphores)
        .wait_dst_stage_mask(&stages)
        .command_buffers(buffers)
        .signal_semaphores(&signal_semaphores);
    submit.p_next = std::ptr::from_ref(&timeline).cast();
    // SAFETY: as `submit_raw`.
    unsafe { device.device().queue_submit(queue, &[submit], fence) }
        .map_err(|e| format!("vkQueueSubmit: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty-buffer-list submission that only signals a timeline: the
    /// shape `Timeline::signal` has, through both forms.
    #[test]
    fn a_timeline_signal_through_submit2_is_reached() {
        let Ok(Some(device)) = crate::device::create(c"victory-submit2-test", &[]) else {
            return;
        };
        let timeline = crate::sync::Timeline::new(&device).expect("a timeline");
        let _queue = device.queue_access();
        submit(
            &device,
            &[],
            &[],
            &[Sem::timeline(timeline.handle(), 5)],
            vk::Fence::null(),
        )
        .expect("submit2");
        drop(_queue);
        timeline.wait(5).expect("reached");
        assert!(timeline.value().unwrap() >= 5);
    }
}
