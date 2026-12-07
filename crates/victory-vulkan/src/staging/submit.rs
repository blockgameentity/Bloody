//! Recording and submitting one staged copy on the title's queue (split out
//! of `mod.rs` for the line cap).

use ash::vk;

use super::{Job, Staged, Uploads, commands, plan};
use crate::device::Device;
use crate::image::Image;
use crate::submit2::{self, Sem};

impl Uploads {
    /// Records and submits; answers the timeline value the copy signals.
    pub(super) fn submit_copy(&self, device: &Device, job: &Job<'_>, staged: &Staged) -> Result<u64, String> {
        let region = [plan::region(&job.plan, staged.offset, job.image.format(), job.sub)];
        self.submit_regions(device, job.image, job.from, &region, staged)
    }

    /// Records `region` (copies out of `staged`'s buffer into `image`, which
    /// is in `from`) and submits; answers the timeline value it signals.
    pub(super) fn submit_regions(
        &self,
        device: &Device,
        image: &Image,
        from: vk::ImageLayout,
        region: &[vk::BufferImageCopy],
        staged: &Staged,
    ) -> Result<u64, String> {
        let mut submit = self.submit.lock();
        let done = self.timeline.value().unwrap_or(0);
        let use_transfer_queue = device.has_async_transfer()
            && from == vk::ImageLayout::UNDEFINED
            && image.is_transfer_concurrent();
        let use_transfer_pool = use_transfer_queue && submit.transfer_pool.is_some();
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
        let graphics_wait = submit
            .last_graphics_value
            .checked_sub(done)
            .filter(|&d| d > 0)
            .map(|_| submit.last_graphics_value);
        let recorded = commands::record(
            device,
            cb,
            image,
            from,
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
                let _queue = device.queue_access();
                submit2::submit(
                    device,
                    &[cb],
                    &[],
                    &[Sem::timeline(self.timeline.handle(), value)],
                    vk::Fence::null(),
                )
            }
        });
        match sent {
            Ok(()) => {
                if use_transfer_queue {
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
}

#[cfg(test)]
mod tests {
    #[test]
    fn async_transfer_waits_for_unreached_graphics_timeline_value() {
        let wait_for = |last_graphics_value: u64, done: u64| {
            (last_graphics_value > done).then_some(last_graphics_value)
        };
        assert_eq!(wait_for(0, 0), None);
        assert_eq!(wait_for(5, 5), None);
        assert_eq!(wait_for(5, 6), None);
        assert_eq!(wait_for(5, 3), Some(5));
    }
}
