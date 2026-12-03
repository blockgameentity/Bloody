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

/// Every write a shader or a copy can make: what a barrier's source side
/// names when the producer is "whatever ran before".
pub const ALL_WRITES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_WRITE.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
        | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
);

/// Every read: what a barrier's destination side names when the consumer is
/// "whatever comes next".
pub const ALL_READS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_READ.as_raw()
        | vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
        | vk::AccessFlags2::UNIFORM_READ.as_raw()
        | vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw()
        | vk::AccessFlags2::TRANSFER_READ.as_raw()
        | vk::AccessFlags2::MEMORY_READ.as_raw(),
);

/// How many bytes of push constants Vulkan guarantees, which is the ceiling
/// a root signature's inline constants are checked against before a layout is
/// made that the driver would reject.
pub const PUSH_CONSTANT_BYTES: u32 = 128;

mod indirect;
pub mod issued;
mod owned;
mod record;
mod render;
mod transfer;

pub use indirect::{MultiDraw, MultiDrawIndexed};
pub use owned::Ring;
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
        let _queue = self.queue_access();
        unsafe { self.device().queue_submit(self.queue(), &[submit], fence) }
            .map_err(|e| format!("vkQueueSubmit: {e}"))
    }

    /// Submits `buffers` in order, waiting on and signalling timeline
    /// values.
    ///
    /// This is `Ring::submit`'s work, and a console title's
    /// `ExecuteCommandLists` with several lists: one submission, one
    /// semaphore signal after all of them.
    pub fn submit_timeline_many(
        &self,
        buffers: &[vk::CommandBuffer],
        timeline: &crate::sync::Timeline,
        wait_value: Option<u64>,
        signal_value: u64,
    ) -> Result<(), String> {
        if buffers.is_empty() {
            return Err("a submission needs at least one command buffer".to_owned());
        }
        let semaphores = [timeline.handle()];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let mut wait_semaphores: &[vk::Semaphore] = &[];
        let mut wait_stages: &[vk::PipelineStageFlags] = &[];
        if wait_value.is_some() {
            wait_semaphores = &semaphores;
            wait_stages = &stages;
        }
        let values: Vec<u64> = match wait_value {
            Some(wait) => vec![wait, signal_value],
            None => vec![signal_value],
        };
        let timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&values[..values.len() - 1])
            .signal_semaphore_values(&values[values.len() - 1..]);
        let mut submit = vk::SubmitInfo::default()
            .wait_semaphores(wait_semaphores)
            .wait_dst_stage_mask(wait_stages)
            .command_buffers(buffers)
            .signal_semaphores(&semaphores);
        submit.p_next = std::ptr::from_ref(&timeline_info).cast::<std::ffi::c_void>();
        // SAFETY: every buffer was recorded before it got here, `values` is a
        // local that outlives the call, and the queue is this device's.
        let _queue = self.queue_access();
        unsafe { self.device().queue_submit(self.queue(), &[submit], vk::Fence::null()) }
            .map_err(|e| format!("vkQueueSubmit (timeline, {} buffers): {e}", buffers.len()))
    }

    /// Submits one buffer, waiting on and signalling timeline values.
    ///
    /// The shape a console's queue submit has: "do not start until counter
    /// `wait_value`, and move the counter to `signal_value` when done". A
    /// title's `ID3D12CommandQueue::ExecuteCommandLists` followed by
    /// `Signal` is exactly this one call, which is why it exists rather than
    /// being two.
    pub fn submit_timeline(
        &self,
        buffer: &CommandBuffer<'_>,
        timeline: &crate::sync::Timeline,
        wait_value: Option<u64>,
        signal_value: u64,
    ) -> Result<(), String> {
        let buffers = [buffer.raw()];
        let semaphores = [timeline.handle()];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let mut wait_semaphores: &[vk::Semaphore] = &[];
        let mut wait_stages: &[vk::PipelineStageFlags] = &[];
        if wait_value.is_some() {
            wait_semaphores = &semaphores;
            wait_stages = &stages;
        }
        let values: Vec<u64> = match wait_value {
            Some(wait) => vec![wait, signal_value],
            None => vec![signal_value],
        };
        let timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&values[..values.len() - 1])
            .signal_semaphore_values(&values[values.len() - 1..]);
        let mut submit = vk::SubmitInfo::default()
            .wait_semaphores(wait_semaphores)
            .wait_dst_stage_mask(wait_stages)
            .command_buffers(&buffers)
            .signal_semaphores(&semaphores);
        submit.p_next = std::ptr::from_ref(&timeline_info).cast::<std::ffi::c_void>();
        // SAFETY: the buffer was recorded before it got here, every value in
        // `values` is a local that outlives the call, and the queue is this
        // device's.
        let _queue = self.queue_access();
        unsafe { self.device().queue_submit(self.queue(), &[submit], vk::Fence::null()) }
            .map_err(|e| format!("vkQueueSubmit (timeline): {e}"))
    }
}
