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
use ash::vk::Handle as _;
use smallvec::SmallVec;

use crate::device::Device;

/// A semaphore to wait on or signal, with its timeline value (ignored for a
/// binary semaphore).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// Appends a wait semaphore into `out`, coalescing duplicate timeline waits
/// (`value > 0`) on the same semaphore by taking the maximum required value.
/// Binary semaphores (`value == 0`) are always preserved as-is.
#[inline]
fn push_wait(out: &mut SmallVec<[Sem; 4]>, sem: Sem) {
    if sem.value > 0 {
        if let Some(existing) = out
            .iter_mut()
            .find(|s| s.value > 0 && s.semaphore == sem.semaphore)
        {
            existing.value = existing.value.max(sem.value);
            return;
        }
    }
    out.push(sem);
}

/// Builds the wait slice with `(sem, val)` merged in, stack-allocated for the common case.
#[inline]
fn merge_transfer_wait(waits: &[Sem], sem: vk::Semaphore, val: u64) -> SmallVec<[Sem; 4]> {
    let mut all_waits = SmallVec::<[Sem; 4]>::with_capacity(waits.len() + 1);
    for &w in waits {
        push_wait(&mut all_waits, w);
    }
    push_wait(&mut all_waits, Sem::timeline(sem, val));
    all_waits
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
        let all_waits = merge_transfer_wait(waits, sem, val);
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
/// any staged upload and any image work of ours on the primary queue not yet seen by compute) and
/// signalling `signals`. The caller holds [`Device::compute_access`].
pub fn submit_compute(
    device: &Device,
    buffers: &[vk::CommandBuffer],
    waits: &[Sem],
    signals: &[Sem],
    fence: vk::Fence,
) -> Result<(), String> {
    device.order_compute(signals, |primary| {
        let transfer = device.pending_transfer_wait_compute();
        let mut all_waits = SmallVec::<[Sem; 4]>::new();
        for &w in waits.iter().chain(primary) {
            push_wait(&mut all_waits, w);
        }
        if let Some((sem, val)) = transfer {
            push_wait(&mut all_waits, Sem::timeline(sem, val));
        }
        submit_raw(device, device.compute_queue(), buffers, &all_waits, signals, fence)?;
        if let Some((_, val)) = transfer {
            device.mark_transfer_waited_compute(val);
        }
        Ok(())
    })
}

/// Submits detiles of ours on the primary queue, signalling `signal`, and notes them as image work the compute
/// queue has to wait for. `rewrites`: one of them writes an image that may be in use, so it waits for what the
/// compute queue was given before it (`device/lane_order.rs`).
pub(crate) fn submit_detiles(
    device: &Device,
    buffers: &[vk::CommandBuffer],
    sparse: Option<(vk::Semaphore, u64)>,
    signal: Sem,
    rewrites: bool,
) -> Result<(), String> {
    let mut waits: SmallVec<[Sem; 2]> = sparse.map(|(sem, value)| Sem::timeline(sem, value)).into_iter().collect();
    let _queue = device.queue_access();
    if !rewrites {
        submit(device, buffers, &waits, &[signal], vk::Fence::null())?;
        device.note_primary_image_work(signal.semaphore, signal.value);
        return Ok(());
    }
    device.order_rewrite(signal, |compute| {
        waits.extend(compute);
        submit(device, buffers, &waits, &[signal], vk::Fence::null())
    })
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
    let mut wait_infos = SmallVec::<[vk::SemaphoreSubmitInfo<'static>; 4]>::with_capacity(waits.len());
    for s in waits {
        wait_infos.push(s.info());
    }
    let mut signal_infos = SmallVec::<[vk::SemaphoreSubmitInfo<'static>; 4]>::with_capacity(signals.len());
    for s in signals {
        signal_infos.push(s.info());
    }
    let mut buffer_infos = SmallVec::<[vk::CommandBufferSubmitInfo<'static>; 8]>::with_capacity(buffers.len());
    for b in buffers {
        buffer_infos.push(vk::CommandBufferSubmitInfo::default().command_buffer(*b));
    }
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
    let mut wait_semaphores = SmallVec::<[vk::Semaphore; 4]>::with_capacity(waits.len());
    let mut wait_values = SmallVec::<[u64; 4]>::with_capacity(waits.len());
    let mut stages = SmallVec::<[vk::PipelineStageFlags; 4]>::with_capacity(waits.len());
    for s in waits {
        wait_semaphores.push(s.semaphore);
        wait_values.push(s.value);
        stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
    }
    let mut signal_semaphores = SmallVec::<[vk::Semaphore; 4]>::with_capacity(signals.len());
    let mut signal_values = SmallVec::<[u64; 4]>::with_capacity(signals.len());
    for s in signals {
        signal_semaphores.push(s.semaphore);
        signal_values.push(s.value);
    }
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

    #[test]
    fn merge_transfer_wait_coalesces_timeline_waits_and_keeps_binary_waits() {
        use ash::vk::Handle;
        let s1 = vk::Semaphore::from_raw(1);
        let s2 = vk::Semaphore::from_raw(2);
        let b1 = vk::Semaphore::from_raw(3);

        // Existing lower timeline wait is raised in-place.
        let merged = merge_transfer_wait(&[Sem::binary(b1), Sem::timeline(s1, 4)], s1, 9);
        assert_eq!(merged.as_slice(), &[Sem::binary(b1), Sem::timeline(s1, 9)]);

        // Existing higher timeline wait is kept unchanged.
        let merged = merge_transfer_wait(&[Sem::timeline(s1, 12)], s1, 7);
        assert_eq!(merged.as_slice(), &[Sem::timeline(s1, 12)]);

        // Distinct semaphore is appended.
        let merged = merge_transfer_wait(&[Sem::timeline(s1, 5)], s2, 3);
        assert_eq!(merged.as_slice(), &[Sem::timeline(s1, 5), Sem::timeline(s2, 3)]);

        // Duplicate binary waits (value == 0) are never coalesced.
        let mut out = SmallVec::<[Sem; 4]>::new();
        push_wait(&mut out, Sem::binary(b1));
        push_wait(&mut out, Sem::binary(b1));
        assert_eq!(out.len(), 2);
    }
}
