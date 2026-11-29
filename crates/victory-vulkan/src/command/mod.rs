//! Recording: command pools, command buffers, and the submission that
//! sends them.
//!
//! This is the layer `victory-gpu` drives. Everything a caller does here is
//! safe: the handles Vulkan needs are taken by value, the one-shot flags and
//! subresource ranges are the ones this backend always uses, and every
//! `unsafe` block lives in this module with a `// SAFETY:` note saying why
//! it is sound. A caller never writes `unsafe` to draw a triangle.
//!
//! Two contracts are the caller's, and they are device-creation concerns
//! rather than recording ones:
//!
//! - [`CommandBuffer::begin_rendering`] is raw dynamic rendering
//!   (`vkCmdBeginRendering`), so the device must have been created with the
//!   feature enabled. `device/create.rs` queries it and refuses a device
//!   without it (`Extensions::dynamic_rendering`), so reaching a recorder
//!   means the call is defined.
//! - [`CommandBuffer::barrier`] is `vkCmdPipelineBarrier2`, so the device
//!   must have `VK_KHR_synchronization2` (core in 1.3). Synchronization 2 is
//!   not a preference: the 64-bit stage and access masks are what let a
//!   barrier name a stage the 1.0 `VkPipelineStageFlags` cannot.
//!
//! Nothing here owns a device. A [`Pool`] borrows the device it was made
//! from, and a [`CommandBuffer`] borrows its pool, so the borrow checker
//! refuses the one order Vulkan forbids: destroying a pool while a buffer
//! allocated from it is still alive.

mod record;
mod render;
mod transfer;

pub use record::{Barrier, CommandBuffer, Pool, whole};
pub use render::{attachment, render_area};
pub use transfer::{buffer_image_copy, whole_image};

use ash::vk;

use crate::device::Device;

impl Device {
    /// A command pool on this device's one queue family.
    ///
    /// The pool is created with `RESET_COMMAND_BUFFER` so a frame can reset
    /// its buffers instead of testing whether they were recorded at all;
    /// freeing them individually is the fast path and is what the pool is
    /// for.
    pub fn pool(&self) -> Result<Pool<'_>, String> {
        Pool::new(self)
    }

    /// Submits one recorded buffer and nothing else.
    ///
    /// Waiting happens at `ALL_COMMANDS`: the backend sends rendering and
    /// simulation down the same queue, so a caller that names one stage
    /// would be guessing about the other. `fence` may be
    /// `vk::Fence::null()`, which means the caller does not want to know
    /// when the work finished.
    pub fn submit(
        &self,
        buffer: &CommandBuffer<'_>,
        wait: &[vk::Semaphore],
        signal: &[vk::Semaphore],
        fence: vk::Fence,
    ) -> Result<(), String> {
        let buffers = [buffer.raw()];
        // Vulkan wants one destination stage per wait semaphore; it is
        // empty when nothing is waited on, and a mismatched length is what
        // turns into a validation error on a driver that checks.
        let stages: Vec<vk::PipelineStageFlags> =
            vec![vk::PipelineStageFlags::ALL_COMMANDS; wait.len()];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(wait)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&buffers)
            .signal_semaphores(signal);
        // SAFETY: the queue is this device's, the buffer was recorded from
        // `begin` to `end` before it got here, the semaphores and the fence
        // belong to the caller and are not being used by a second thread
        // during this call.
        unsafe { self.device().queue_submit(self.queue(), &[submit], fence) }
            .map_err(|e| format!("vkQueueSubmit: {e}"))
    }
}
