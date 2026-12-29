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

/// Where `VICTORY_PTR_CHECK`'s table address sits, past the title's own inline
/// constants. Kept equal to `victory_spirv_emit`'s `TABLE_PUSH_OFFSET` by a
/// test in `victory-spirv-emit`.
pub const POINTER_CHECK_OFFSET: u32 = 128;

/// Whether the pointer guard is on, read here for the same reason the emitter
/// reads it: the layout must declare the guard's range exactly when the
/// emitted shaders carry the check. **On by default** (see
/// `victory_spirv_emit::emitter::ptr_check::enabled`); `VICTORY_PTR_CHECK=0`
/// or the empty string is the opt-out.
pub fn pointer_check_enabled() -> bool {
    !std::env::var_os("VICTORY_PTR_CHECK").is_some_and(|v| v.is_empty() || v == "0")
}

/// Whether a layout declares the push range at [`POINTER_CHECK_OFFSET`]: for the guard's
/// table address, and for a folded workgroup's dispatch X (`crate::wg_fold`).
pub fn guard_range_wanted() -> bool {
    pointer_check_enabled() || crate::wg_fold::enabled()
}

pub mod ahead;
pub(crate) mod attach_general;
pub(crate) mod barrier_plan_blood;
pub(crate) mod record_fast_blood;
pub mod barrier_narrow_v3;
pub mod barrier_tight;
pub mod barrier_tight_v2;
pub mod record_slim_v2;
mod same_layout_open;
pub mod same_layout_v2;
#[cfg(all(test, target_os = "linux"))]
mod record_bench;
#[cfg(test)]
pub(crate) mod shapes;
mod compute;
mod dynamic;
mod indirect;
mod indirect_exact;
pub mod inplace;
pub mod issued;
pub mod null_bind;
mod quad_mask;
mod owned;
mod reduce;
mod record;
mod render;
mod state_cache;
mod transfer;

pub use crate::submit2::Sem;
pub use quad_mask::{QUAD_MASK_OFFSET, QUAD_MASK_STAGES, quad_mask_dynamic, quad_mask_dynamic_from};
pub(crate) use quad_mask::range as quad_mask_range;
pub use compute::{
    first_graphics_command, sanitize_barrier_for_compute, sanitize_stream_for_compute, stream_is_compute_eligible,
    streams_are_compute_eligible,
};
pub use indirect::{MultiDraw, MultiDrawIndexed};
pub(crate) use indirect_exact::{
    IndirectExactTracker, barriers_cover_indirect_read, count_widened_followups,
    indirect_census_enabled, omissions_possible,
};
#[cfg(test)]
pub(crate) use indirect_exact::widened as indirect_widened;
pub use indirect_exact::indirect_read_exact_enabled;
pub use owned::{Ring, RingQueue};
#[cfg(test)]
pub(crate) use record::{enhanced_memory_barrier_with, next_bind_state};
pub use record::{
    Barrier, CommandBuffer, Pool, d3d12_access_to_vk, d3d12_sync_to_stage, drop_r2r_enabled,
    enhanced_memory_barrier, enhanced_memory_barrier_info, whole,
};
pub use render::{attachment, render_area};
pub use transfer::{buffer_image_copy, whole_image};

use ash::vk;

use crate::device::Device;
use crate::submit2;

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
        let waits: smallvec::SmallVec<[Sem; 4]> = wait.iter().map(|s| Sem::binary(*s)).collect();
        let signals: smallvec::SmallVec<[Sem; 4]> = signal.iter().map(|s| Sem::binary(*s)).collect();
        // The buffer was recorded from `begin` to `end` before it got here,
        // and the semaphores and the fence belong to the caller, who is not
        // using them from a second thread during this call.
        let _queue = self.queue_access();
        submit2::submit(self, &[buffer.raw()], &waits, &signals, fence)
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
        let handle = timeline.handle();
        let wait = wait_value.map(|v| Sem::timeline(handle, v));
        self.submit_timeline_many_with_waits(buffers, timeline, wait.as_slice(), signal_value)
    }

    /// Submits `buffers` on the primary graphics queue, waiting on `waits`
    /// (which may include cross-queue timeline semaphores) and signalling
    /// `timeline` at `signal_value`.
    pub fn submit_timeline_many_with_waits(
        &self,
        buffers: &[vk::CommandBuffer],
        timeline: &crate::sync::Timeline,
        waits: &[Sem],
        signal_value: u64,
    ) -> Result<(), String> {
        if buffers.is_empty() {
            return Err("a submission needs at least one command buffer".to_owned());
        }
        let signals = [Sem::timeline(timeline.handle(), signal_value)];
        let _queue = self.queue_access();
        submit2::submit(self, buffers, waits, &signals, vk::Fence::null())
            .map_err(|e| format!("{e} (timeline, {} buffers)", buffers.len()))
    }

    /// Submits `buffers` on [`Device::compute_queue`], waiting on `waits`
    /// (such as a graphics timeline semaphore) and signalling `timeline` at
    /// `signal_value`.
    pub fn submit_compute_timeline_many(
        &self,
        buffers: &[vk::CommandBuffer],
        timeline: &crate::sync::Timeline,
        waits: &[Sem],
        signal_value: u64,
    ) -> Result<(), String> {
        if buffers.is_empty() {
            return Err("a submission needs at least one command buffer".to_owned());
        }
        let signals = [Sem::timeline(timeline.handle(), signal_value)];
        let _queue = self.compute_access();
        submit2::submit_compute(self, buffers, waits, &signals, vk::Fence::null())
            .map_err(|e| format!("{e} (compute timeline, {} buffers)", buffers.len()))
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
        let handle = timeline.handle();
        let waits: Vec<Sem> = wait_value
            .map(|v| Sem::timeline(handle, v))
            .into_iter()
            .collect();
        let signals = [Sem::timeline(handle, signal_value)];
        let _queue = self.queue_access();
        submit2::submit(self, &[buffer.raw()], &waits, &signals, vk::Fence::null())
            .map_err(|e| format!("{e} (timeline)"))
    }
}
