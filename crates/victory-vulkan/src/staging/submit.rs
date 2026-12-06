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
        let cb = match submit.free.iter().position(|&(v, _)| v <= done) {
            Some(at) => {
                let (_, cb) = submit.free.swap_remove(at);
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
                    .command_pool(submit.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the pool is ours and locked.
                unsafe { self.device.allocate_command_buffers(&info) }
                    .map_err(|e| format!("vkAllocateCommandBuffers (staging): {e}"))?[0]
            }
        };
        let value = submit.next + 1;
        let recorded = commands::record(device, cb, image, from, region, staged.buffer.buffer());
        let sent = recorded.and_then(|()| {
            let _queue = device.queue_access();
            submit2::submit(
                device,
                &[cb],
                &[],
                &[Sem::timeline(self.timeline.handle(), value)],
                vk::Fence::null(),
            )
        });
        match sent {
            Ok(()) => {
                submit.next = value;
                submit.free.push((value, cb));
                Ok(value)
            }
            Err(e) => {
                submit.free.push((0, cb));
                Err(e)
            }
        }
    }
}
