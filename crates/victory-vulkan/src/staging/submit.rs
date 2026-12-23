//! Recording and submitting one staged copy on the title's queue (split out
//! of `mod.rs` for the line cap).

use std::sync::OnceLock;

use ash::vk;

use super::{Job, Staged, Uploads, commands, plan};
use crate::device::Device;
use crate::image::Image;
use crate::submit2::{self, Sem};

/// `VICTORY_ASYNC_TRANSFER=0` disables the async transfer queue for staging
/// uploads (default on whenever the device exposes an async transfer queue).
fn async_transfer_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ASYNC_TRANSFER").as_deref() != Ok("0"))
}

/// Returns the other queue's highest uncompleted timeline value that must be
/// awaited before signaling `value` on this queue, guaranteeing strictly
/// monotonic timeline signals across both `graphics -> transfer` and
/// `transfer -> graphics` transitions.
fn cross_queue_wait(other_queue_last: u64, done: u64) -> Option<u64> {
    (other_queue_last > done).then_some(other_queue_last)
}

impl Uploads {
    /// Records and submits; answers the timeline value the copy signals.
    pub(super) fn submit_copy(&self, device: &Device, job: &Job<'_>, staged: &Staged) -> Result<u64, String> {
        let region = [plan::region(&job.plan, staged.offset, job.image.format(), job.sub)];
        self.submit_regions(device, job.image, job.from, job.to, &region, staged)
    }

    /// Records `region` (copies out of `staged`'s buffer into `image`, which
    /// is in `from`, ending in `to_layout`) and submits; answers the timeline
    /// value it signals.
    pub(super) fn submit_regions(
        &self,
        device: &Device,
        image: &Image,
        from: vk::ImageLayout,
        to_layout: vk::ImageLayout,
        region: &[vk::BufferImageCopy],
        staged: &Staged,
    ) -> Result<u64, String> {
        let mut submit = self.submit.lock();
        let use_transfer_queue = async_transfer_enabled()
            && device.has_async_transfer()
            && from == vk::ImageLayout::UNDEFINED
            && image.is_transfer_concurrent();
        let use_transfer_pool = use_transfer_queue && submit.transfer_pool.is_some();
        let other_last = if use_transfer_queue {
            submit.last_graphics_value
        } else {
            submit.last_transfer_value
        };
        let mut done = submit.last_seen_done;
        let has_ready_cb = {
            let list = if use_transfer_pool {
                &submit.free_transfer
            } else {
                &submit.free
            };
            list.iter().any(|&(v, _)| v <= done)
        };
        let list_non_empty = if use_transfer_pool {
            !submit.free_transfer.is_empty()
        } else {
            !submit.free.is_empty()
        };
        if (list_non_empty && !has_ready_cb) || other_last > done {
            if let Ok(fresh) = self.timeline.value() {
                done = done.max(fresh);
                submit.last_seen_done = done;
            }
        }
        let (pool, free_list) = if let Some(tp) = submit.transfer_pool.filter(|_| use_transfer_pool) {
            (tp, &mut submit.free_transfer)
        } else {
            (submit.pool, &mut submit.free)
        };
        let cb = match free_list.iter().position(|&(v, _)| v <= done) {
            Some(at) => {
                let (_, cb) = free_list.swap_remove(at);
                // SAFETY: the timeline passed its last submission, and the
                // pool is externally synchronised by `submit`'s lock.
                unsafe {
                    self.device
                        .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                }
                .map_err(|e| format!("vkResetCommandBuffer (staging): {e}"))?;
                cb
            }
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the pool is ours and locked.
                unsafe { self.device.allocate_command_buffers(&info) }
                    .map_err(|e| format!("vkAllocateCommandBuffers (staging): {e}"))?[0]
            }
        };
        let value = submit.next + 1;
        let graphics_wait = cross_queue_wait(submit.last_graphics_value, done);
        let transfer_wait = cross_queue_wait(submit.last_transfer_value, done);
        let recorded = commands::record(
            device,
            cb,
            image,
            from,
            to_layout,
            region,
            staged.buffer.buffer(),
            use_transfer_queue,
        );
        let sent = recorded.and_then(|()| {
            if use_transfer_queue {
                let waits: [Sem; 1];
                let wait_slice = match graphics_wait {
                    Some(v) => {
                        waits = [Sem::timeline(self.timeline.handle(), v)];
                        &waits[..]
                    }
                    None => &[],
                };
                let _queue = device.transfer_access();
                submit2::submit_on(
                    device,
                    device.transfer_queue(),
                    &[cb],
                    wait_slice,
                    &[Sem::timeline(self.timeline.handle(), value)],
                    vk::Fence::null(),
                )
            } else {
                // Explicitly wait on `last_transfer_value` even if a prior
                // graphics submission already cleared `TransferSync::waited` —
                // otherwise this graphics-queue staging copy can overlap the
                // in-flight DMA transfer and signal `self.timeline = value`
                // before `last_transfer_value` completes (non-monotonic signal
                // + premature CB/HostBuffer reuse mid-DMA).
                let waits: [Sem; 1];
                let wait_slice = match transfer_wait {
                    Some(v) => {
                        waits = [Sem::timeline(self.timeline.handle(), v)];
                        &waits[..]
                    }
                    None => &[],
                };
                let res = {
                    let _queue = device.queue_access();
                    submit2::submit_on(
                        device,
                        device.queue(),
                        &[cb],
                        wait_slice,
                        &[Sem::timeline(self.timeline.handle(), value)],
                        vk::Fence::null(),
                    )
                };
                res?;
                if let Some(v) = transfer_wait {
                    device.mark_transfer_waited(v);
                }
                Ok(())
            }
        });
        match sent {
            Ok(()) => {
                crate::target_layout::set_writer(
                    image.handle(),
                    to_layout,
                    crate::target_layout::TargetWriter::TRANSFER,
                );
                if use_transfer_queue {
                    submit.last_transfer_value = value;
                    device.note_transfer_submitted(value);
                } else {
                    submit.last_graphics_value = value;
                }
                submit.next = value;
                if use_transfer_pool {
                    submit.free_transfer.push((value, cb));
                } else {
                    submit.free.push((value, cb));
                }
                Ok(value)
            }
            Err(e) => {
                if use_transfer_pool {
                    submit.free_transfer.push((0, cb));
                } else {
                    submit.free.push((0, cb));
                }
                Err(e)
            }
        }
    }

    /// Transitions `image` to `VK_IMAGE_LAYOUT_GENERAL` on the graphics queue
    /// if its tracked layout is not already `GENERAL`.
    pub fn transition_to_general(&self, device: &Device, image: &Image) -> Result<(), String> {
        let from = crate::target_layout::get(image.handle());
        if from == vk::ImageLayout::GENERAL {
            return Ok(());
        }
        let mut submit = self.submit.lock();
        let from = crate::target_layout::get(image.handle());
        if from == vk::ImageLayout::GENERAL {
            return Ok(());
        }
        let done = self.timeline.value().unwrap_or(0);
        let cb = match submit.free.iter().position(|&(v, _)| v <= done) {
            Some(at) => {
                let (_, cb) = submit.free.swap_remove(at);
                // SAFETY: the timeline passed its last submission, and the
                // pool is externally synchronised by `submit`'s lock.
                unsafe {
                    self.device
                        .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                }
                .map_err(|e| format!("vkResetCommandBuffer (transition): {e}"))?;
                cb
            }
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(submit.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the pool is ours and locked.
                unsafe { self.device.allocate_command_buffers(&info) }
                    .map_err(|e| format!("vkAllocateCommandBuffers (transition): {e}"))?[0]
            }
        };
        let value = submit.next + 1;
        let transfer_wait = cross_queue_wait(submit.last_transfer_value, done);
        let recorded =
            commands::record_transition(device, cb, image, from, vk::ImageLayout::GENERAL);
        let sent = recorded.and_then(|()| {
            let waits: [Sem; 1];
            let wait_slice = match transfer_wait {
                Some(v) => {
                    waits = [Sem::timeline(self.timeline.handle(), v)];
                    &waits[..]
                }
                None => &[],
            };
            let res = {
                let _queue = device.queue_access();
                submit2::submit_on(
                    device,
                    device.queue(),
                    &[cb],
                    wait_slice,
                    &[Sem::timeline(self.timeline.handle(), value)],
                    vk::Fence::null(),
                )
            };
            res?;
            if let Some(v) = transfer_wait {
                device.mark_transfer_waited(v);
            }
            Ok(())
        });
        match sent {
            Ok(()) => {
                submit.last_graphics_value = value;
                submit.next = value;
                submit.free.push((value, cb));
                crate::target_layout::set(image.handle(), vk::ImageLayout::GENERAL);
                Ok(())
            }
            Err(e) => {
                submit.free.push((0, cb));
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::cross_queue_wait;

    #[test]
    fn cross_queue_waits_enforce_strict_monotonicity_both_directions() {
        // Neither queue has uncompleted work.
        assert_eq!(cross_queue_wait(0, 0), None);
        assert_eq!(cross_queue_wait(5, 5), None);
        assert_eq!(cross_queue_wait(5, 6), None);
        // Graphics -> transfer: transfer waits for unreached graphics value.
        assert_eq!(cross_queue_wait(5, 3), Some(5));
        // Transfer -> graphics: graphics staging upload waits for unreached
        // transfer value even after a frame submit marked TransferSync waited.
        assert_eq!(cross_queue_wait(100, 99), Some(100));
    }
}
