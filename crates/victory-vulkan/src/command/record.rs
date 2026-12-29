//! Pools, buffers and the recording lifecycle: allocate, begin, record,
//! end, submit.
//!
//! A [`Pool`] borrows its device and a [`CommandBuffer`] borrows its pool,
//! which is the whole safety story of allocation: Vulkan requires a pool to
//! outlive the buffers allocated from it and a device to outlive both, and
//! the borrow checker enforces that same three-level order here.
//!
//! Buffers are `PRIMARY` and `ONE_TIME_SUBMIT`: the backend records one
//! buffer per frame and resubmits nothing, which is the shape the presenter
//! already uses.

use ash::vk;

use crate::device::Device;

mod enhanced;
pub use enhanced::{d3d12_access_to_vk, d3d12_sync_to_stage, drop_r2r_enabled, enhanced_memory_barrier, enhanced_memory_barrier_info};
#[cfg(test)]
pub(crate) use enhanced::{enhanced_memory_barrier_full, enhanced_memory_barrier_full_rust, enhanced_memory_barrier_full_rust_with};
#[cfg(test)]
pub(crate) use enhanced::enhanced_memory_barrier_with;
#[cfg(test)]
use enhanced::enhanced_memory_barrier_opts;
mod dedup;
use dedup::{dedup_same_layout_images, reduce_memory_barriers};
#[cfg(test)]
pub(crate) use dedup::{reduce_memory_barriers_v2, reduce_memory_barriers_v2_rust, reduce_memory_barriers_with};
pub(super) fn reduce_memory_barriers_pub(memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>) {
    reduce_memory_barriers(memory);
}
pub(super) fn dedup_same_layout_images_pub(
    images: &mut smallvec::SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
) -> usize {
    dedup_same_layout_images(images)
}
mod bind;
pub(crate) use bind::next_bind_state;
pub(super) use bind::{invalidate_compute_raw_state, should_defer_fold_bind};
mod pool;
pub use pool::Pool;

/// One transition or one memory dependency, as a caller states it.
///
/// This is `vk::DependencyInfo` saying what moved: an image crossing from
/// one layout to another, or a memory dependency with no image behind it.
#[derive(Clone, Copy, Debug)]
pub enum Barrier {
    /// An image changing layout, with the stages and accesses on each side.
    Image {
        /// The image being transitioned.
        image: vk::Image,
        /// The image's aspects. `subresourceRange.aspectMask` must be valid
        /// for the image's format (`VUID-VkImageMemoryBarrier2-
        /// subresourceRange-09601`), and a depth target given the colour
        /// aspect is `-03320`; validation named the barrier as
        /// `pImageMemoryBarriers[1]`, the depth attachment of a `BeginTarget`.
        aspect: vk::ImageAspectFlags,
        /// The layout it is in now (`UNDEFINED` means "contents may be
        /// discarded", which is what a first use of a fresh image says).
        from: vk::ImageLayout,
        /// The layout it must be in before the following commands run.
        to: vk::ImageLayout,
        /// The stage that produced the work being waited for.
        src: vk::PipelineStageFlags2,
        /// The stage that must not start until the transition is visible.
        dst: vk::PipelineStageFlags2,
        /// What the source stage wrote.
        src_access: vk::AccessFlags2,
        /// What the destination stage is about to read or write.
        dst_access: vk::AccessFlags2,
    },
    /// A memory dependency naming no image: `ALL_COMMANDS` on both sides,
    /// the conservative reading of "these writes must be visible to those
    /// reads".
    Memory {
        /// What the writes being made visible were.
        src_access: vk::AccessFlags2,
        /// What the reads or writes that must observe them are.
        dst_access: vk::AccessFlags2,
    },
    /// A global memory barrier with explicit stage scopes (e.g. from D3D12
    /// Enhanced Barriers), avoiding full `ALL_COMMANDS` pipeline stalls.
    MemoryScoped {
        src_stage: vk::PipelineStageFlags2,
        dst_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_access: vk::AccessFlags2,
    },
}

impl Barrier {
    /// The memory barrier this states, for the plain case.
    fn memory(self) -> Option<vk::MemoryBarrier2<'static>> {
        match self {
            Barrier::Memory {
                src_access,
                dst_access,
            } => Some(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access),
            ),
            Barrier::MemoryScoped {
                src_stage,
                dst_stage,
                src_access,
                dst_access,
            } => Some(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .dst_stage_mask(dst_stage)
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access),
            ),
            Barrier::Image { .. } => None,
        }
    }
}

impl Barrier {

    /// The image barrier this states, for the image case.
    pub(crate) fn image_barrier(self) -> Option<vk::ImageMemoryBarrier2<'static>> {
        match self {
            Barrier::Image {
                image,
                aspect,
                from,
                to,
                src,
                dst,
                src_access,
                dst_access,
            } => Some(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src)
                    .dst_stage_mask(dst)
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .old_layout(from)
                    .new_layout(to)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range({
                        // Passes over sub-views of this image (mips, slices) make its transitions cover them all.
                        let (mips, layers) = crate::target_layout::barrier_extent(image);
                        whole_of(aspect).level_count(mips).layer_count(layers)
                    }),
            ),
            Barrier::Memory { .. } | Barrier::MemoryScoped { .. } => None,
        }
    }

    /// The image this barrier names, if it names one.
    pub fn image(&self) -> Option<vk::Image> {
        match self {
            Barrier::Image { image, .. } => Some(*image),
            Barrier::Memory { .. } | Barrier::MemoryScoped { .. } => None,
        }
    }

    /// The layouts this image crosses, if this is an image barrier.
    pub fn layouts(&self) -> Option<(vk::ImageLayout, vk::ImageLayout)> {
        match self {
            Barrier::Image { from, to, .. } => Some((*from, *to)),
            Barrier::Memory { .. } | Barrier::MemoryScoped { .. } => None,
        }
    }

    /// The two access masks, whichever kind of barrier this is.
    pub fn access(&self) -> (vk::AccessFlags2, vk::AccessFlags2) {
        match self {
            Barrier::Image {
                src_access,
                dst_access,
                ..
            }
            | Barrier::Memory {
                src_access,
                dst_access,
            }
            | Barrier::MemoryScoped {
                src_access,
                dst_access,
                ..
            } => (*src_access, *dst_access),
        }
    }
}

/// The whole of a colour image: one layer, one level, colour aspect.
///
/// Colour is what these image barriers cover: the images they name are the
/// render targets a frame writes.
pub fn whole() -> vk::ImageSubresourceRange {
    whole_of(vk::ImageAspectFlags::COLOR)
}

/// The whole of an image whose aspects are `aspect`: one layer, one level.
///
/// `whole()`'s colour-only answer was wrong over a depth target, and
/// validation said so twice: a `D32_SFLOAT_S8_UINT` attachment given
/// `COLOR_BIT` is `VUID-VkImageMemoryBarrier2-subresourceRange-09601` (the
/// mask must be valid for the format) and `-03320` (a combined
/// depth/stencil image needs both bits, `separateDepthStencilLayouts` being
/// off).
pub fn whole_of(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    let aspect = if aspect.is_empty() {
        vk::ImageAspectFlags::COLOR
    } else {
        aspect
    };
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .level_count(1)
        .layer_count(1)
}

/// A command buffer, with every operation safe to call.
///
/// The handle is private: a caller reaching a bare `vk::CommandBuffer` could
/// record into it behind this type's back.
pub struct CommandBuffer<'a> {
    /// Whether it will run on a compute-only queue: [`barrier`](Self::barrier) leaves graphics stages and accesses out.
    pub(crate) compute_only: bool,
    /// The backend's device, not the raw one: `barrier` has to know whether
    /// `synchronization2` was enabled, and that flag lives here.
    device: &'a Device,
    buffer: vk::CommandBuffer,
    /// Whether `begin` has run and `end` has not: the only state Vulkan
    /// accepts a recording command in.
    recording: bool,
    /// Whether a dynamic rendering pass is open, and whether a graphics
    /// pipeline is bound: the two things a draw needs and a console title does
    /// not have to be careful about, because its own pipeline always existed.
    ///
    /// Here it may not: `ID3D12Device` methods 0x1c8 and 0x218 answer
    /// `E_NOTIMPL`, so a title that binds one of those pipelines binds nothing
    /// and draws anyway (`VUID-vkCmdDraw-None-08606`, and a draw outside any
    /// pass is `VUID-vkCmdDraw-renderpass`). Dropping the draw is what a
    /// missing pipeline costs; recording it is what loses the device.
    pub(crate) pass_open: std::cell::Cell<bool>,
    pub(crate) graphics_pipeline: std::cell::Cell<bool>,
    /// Whether the bound graphics pipeline uses `VK_EXT_mesh_shader`.
    pub(crate) mesh_pipeline: std::cell::Cell<bool>,
    /// Whether a compute pipeline is bound: what a dispatch needs.
    pub(crate) compute_pipeline: std::cell::Cell<bool>,
    /// Whether the bound compute pipeline is a heap pipeline (no layout; its
    /// block comes by push data, `desc_heap::pipeline`).
    pub(crate) heap_compute: std::cell::Cell<bool>,
    /// The layout and word of the last quad-mask push (`super::quad_mask`), stated again before each draw.
    pub(crate) quad_mask: std::cell::Cell<Option<(vk::PipelineLayout, u32)>>,
    /// The folded sibling of the bound compute pipeline (`crate::wg_fold`), if it has one.
    pub(crate) fold: std::cell::Cell<Option<crate::wg_fold::Bound>>,
    /// Whether an index buffer has been bound in this recording.
    pub(crate) index_buffer: std::cell::Cell<bool>,
    /// Cached Vulkan state for redundant command elision (`VICTORY_CMD_STATE_DEDUP`).
    pub(crate) state: std::cell::RefCell<super::state_cache::StateCache>,
}

impl<'a> CommandBuffer<'a> {
    /// A view of a buffer this crate already allocated, for
    /// [`Ring`](super::Ring), which owns the pool and must still hand out a
    /// borrow that ends with the call.
    pub(crate) fn adopt(device: &'a Device, buffer: vk::CommandBuffer) -> CommandBuffer<'a> {
        CommandBuffer {
            compute_only: false,
            device,
            buffer,
            recording: false,
            pass_open: std::cell::Cell::new(false),
            graphics_pipeline: std::cell::Cell::new(false),
            mesh_pipeline: std::cell::Cell::new(false),
            compute_pipeline: std::cell::Cell::new(false),
            heap_compute: std::cell::Cell::new(false),
            quad_mask: std::cell::Cell::new(None),
            fold: std::cell::Cell::new(None),
            index_buffer: std::cell::Cell::new(false),
            state: std::cell::RefCell::new(super::state_cache::StateCache::new()),
        }
    }

    /// The raw handle, for submission and for a layer that must hold one.
    ///
    /// Any caller that records pipeline, push-constant, descriptor-set, or
    /// dynamic-state mutations through this handle must invalidate the
    /// affected entries in `self.state` (and `self.fold` via
    /// [`Self::invalidate_compute_raw`] for compute binds).
    pub fn raw(&self) -> vk::CommandBuffer {
        self.buffer
    }

    /// Invalidates compute pipeline, push constant, and folded-sibling state
    /// around an out-of-band raw compute bind/push (such as
    /// `indirect_clamp::gpu`).
    pub(crate) fn invalidate_compute_raw(&self) {
        let mut fold = self.fold.get();
        invalidate_compute_raw_state(&mut self.state.borrow_mut(), &mut fold);
        self.fold.set(fold);
    }

    /// The device the buffer was allocated on.
    pub fn device(&self) -> &'a ash::Device {
        self.device.device()
    }

    /// The backend's device, which is what a caller that has to ask *which
    /// extensions and features* the device got needs.
    pub fn backend_device(&self) -> &'a Device {
        self.device
    }

    /// Whether a recording is open right now.
    pub fn is_recording(&self) -> bool {
        self.recording
    }

    /// Starts recording as a buffer submitted once and then dropped —
    /// `ONE_TIME_SUBMIT`, which lets a driver move the contents into the
    /// submission.
    pub fn begin(&mut self) -> Result<(), String> {
        let flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        let info = vk::CommandBufferBeginInfo::default().flags(flags);
        // SAFETY: the buffer came from a live pool, was not recording (a
        // second begin would be a lost `end`), and nothing else records
        // into it.
        unsafe {
            self.device
                .device()
                .begin_command_buffer(self.buffer, &info)
        }
        .map_err(|e| format!("vkBeginCommandBuffer: {e}"))?;
        self.recording = true;
        self.pass_open.set(false);
        self.graphics_pipeline.set(false);
        self.mesh_pipeline.set(false);
        self.compute_pipeline.set(false);
        self.heap_compute.set(false);
        self.quad_mask.set(None);
        self.fold.set(None);
        self.index_buffer.set(false);
        self.state.borrow_mut().reset();
        Ok(())
    }

    /// Finishes recording, making the buffer submittable.
    pub fn end(&mut self) -> Result<(), String> {
        // SAFETY: recording is open, so the buffer is in the state
        // `vkEndCommandBuffer` requires.
        unsafe { self.device.device().end_command_buffer(self.buffer) }
            .map_err(|e| format!("vkEndCommandBuffer: {e}"))?;
        self.recording = false;
        Ok(())
    }

    /// Resets the buffer to its initial state, ready for `begin` again.
    ///
    /// The pool's `RESET_COMMAND_BUFFER` flag makes this legal. Resetting a
    /// buffer the device may still be executing is the caller's mistake to
    /// avoid: the fence it waits on is what proves it finished.
    pub fn reset(&mut self) -> Result<(), String> {
        // SAFETY: the pool allows individual resets, and the caller holds
        // the only reference to this buffer.
        unsafe {
            self.device
                .device()
                .reset_command_buffer(self.buffer, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|e| format!("vkResetCommandBuffer: {e}"))?;
        self.recording = false;
        Ok(())
    }
}

impl CommandBuffer<'_> {
    /// Makes `barriers` take effect before the following commands run.
    ///
    /// All of them are one `vkCmdPipelineBarrier2`, in the order given, so a
    /// caller can state a read-after-write and its reverse in one call.
    pub fn barrier(&self, barriers: &[Barrier]) {
        if barriers.is_empty() {
            return;
        }
        // `vkCmdPipelineBarrier2` needs `synchronization2` enabled on the
        // device. Calling it anyway is a null dispatch — a SIGSEGV — so this
        // is a refusal with a reason rather than a crash.
        if !self.device.extensions.synchronization2 {
            tracing::warn!("a barrier was skipped: the device has no synchronization2");
            return;
        }
        // `vkCmdPipelineBarrier2` with `ALL_COMMANDS` is illegal inside a
        // dynamic rendering pass (VUID-vkCmdPipelineBarrier2-renderpass).
        // `Stream::record` closes and reopens the pass around non-empty
        // barriers; guard here as well in case a caller invokes `barrier`
        // directly inside `begin_rendering`.
        if self.pass_is_open() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!("a barrier inside an open dynamic render pass was skipped");
            });
            return;
        }
        // `vkCmdPipelineBarrier2` does not disturb bound pipelines, dynamic
        // state, push constants, or descriptor sets. Out-of-band `commands.raw()`
        // mutators invalidate their own affected state (`indirect_clamp::gpu`,
        // `depth_copy::record`). Keep legacy invalidation unless opted in via
        // `VICTORY_BARRIER_KEEP_STATE=1`.
        let keep_state = super::state_cache::barrier_keep_state();
        if keep_state && super::record_slim_v2::enabled() {
            super::record_slim_v2::note_barrier_kept_state();
        }
        self.state.borrow_mut().maybe_invalidate_after_barrier(keep_state);
        crate::stats::barrier();
        // Most calls carry one dependency. Large batches spill without a
        // separate recording path or a change to the order of image transitions.
        let mut memory = smallvec::SmallVec::new();
        let mut images = smallvec::SmallVec::<[vk::ImageMemoryBarrier2<'_>; 4]>::new();
        let mut saw_mem = false;
        let mut saw_scoped_all = false;
        for &barrier in barriers {
            let barrier = if self.compute_only { super::compute::sanitize_barrier_for_compute(barrier) } else { barrier };
            match barrier {
                Barrier::Memory { .. } => saw_mem = true,
                Barrier::MemoryScoped {
                    src_stage,
                    dst_stage,
                    ..
                } if src_stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    && dst_stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS) =>
                {
                    saw_scoped_all = true;
                }
                _ => {}
            }
            if let Some(global) = barrier.memory() {
                memory.push(global);
            } else if let Some(image) = barrier.image_barrier() {
                images.push(image);
            }
        }
        let folded_all = if super::record_slim_v2::enabled() {
            super::same_layout_v2::slim_v2_reduce_and_fold(&mut memory, &mut images)
        } else {
            super::reduce::globals(&mut memory);
            reduce_memory_barriers(&mut memory);
            let mut dropped = super::reduce::same_layout_images(&memory, &mut images);
            dropped += dedup_same_layout_images(&mut images);
            if dropped > 0 { crate::barrier_census::note_same_layout_dropped(dropped); }
            let pre_fold_len = memory.len();
            let folded = super::reduce::fold_same_layout(&mut memory, &mut images);
            let mut fa = folded > 0 && memory[pre_fold_len..].iter().any(|m| {
                m.src_stage_mask.contains(vk::PipelineStageFlags2::ALL_COMMANDS) && m.dst_stage_mask.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            });
            if folded > 0 {
                crate::barrier_census::note_same_layout_folded(folded);
                reduce_memory_barriers(&mut memory);
                if !images.is_empty() {
                    let extra = super::reduce::same_layout_images(&memory, &mut images);
                    if extra > 0 { crate::barrier_census::note_same_layout_dropped(extra); }
                }
            }
            fa |= super::same_layout_v2::rewrite_and_fold(&mut memory, &mut images);
            fa
        };
        if memory.is_empty() && images.is_empty() {
            return;
        }
        crate::barrier_census::call(&memory, &images);
        crate::barrier_ask::note_emitted(&memory, &images, saw_mem, saw_scoped_all, folded_all);
        let dependency = vk::DependencyInfo::default()
            .memory_barriers(&memory)
            .image_memory_barriers(&images);
        // SAFETY: recording is open (every recording command of this type is
        // reached between `begin` and `end`), and the slices outlive it.
        unsafe {
            self.device
                .device()
                .cmd_pipeline_barrier2(self.buffer, &dependency);
        }
    }

    /// Binds a pipeline for a bind point, with the layout its commands need.
    ///
    /// The two are taken together because every later `push_constants` and
    /// `bind_descriptor_sets` needs the same layout, and a caller that kept
    /// them separately paired would eventually pair the wrong ones.
    ///
    /// These are raw handles rather than a typed pipeline because this crate
    /// has no pipeline module yet; when one lands this takes that type and
    /// nothing else changes.
    pub fn bind_pipeline(
        &self,
        bind_point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
    ) {
        // A null pipeline is not a bind: the driver dereferences the handle
        // and the process dies at an address inside it (signal 11 at a small
        // offset, which is a null-pointer field read dressed up as a driver
        // fault). A caller whose pipeline could not be made -- the device's
        // unimplemented creation slot answers `E_NOTIMPL` -- records the bind
        // anyway, so this is where that has to stop.
        //
        // A list recorded before its fast-linked pipeline was replaced and destroyed
        // (`VICTORY_PIPELINE_RETIRE_FAST`) still names the old handle: bind its replacement.
        let pipeline = crate::pipeline_live::redirect(pipeline);
        let is_mesh = bind_point == vk::PipelineBindPoint::GRAPHICS
            && pipeline != vk::Pipeline::null()
            && crate::pipeline::is_mesh_pipeline(pipeline);
        let (g, m, c) = next_bind_state(
            self.pass_is_open(),
            bind_point,
            pipeline,
            is_mesh,
            self.graphics_pipeline.get(),
            self.mesh_pipeline.get(),
            self.compute_pipeline.get(),
        );
        self.graphics_pipeline.set(g);
        self.mesh_pipeline.set(m);
        self.compute_pipeline.set(c);
        if is_mesh {
            self.state.borrow_mut().invalidate_mesh_topology();
        }
        if bind_point == vk::PipelineBindPoint::COMPUTE {
            self.heap_compute.set(pipeline != vk::Pipeline::null() && crate::desc_heap::pipeline::is_heap(pipeline));
            // `VICTORY_FOLD_LAZY_BIND`: a pipeline with a folded sibling is bound by its dispatch (`use_folded`),
            // which names the pipeline it runs; the title's bind would be replaced at once. Not for a heap
            // pipeline (its block goes by push data at the bind).
            let lazy = should_defer_fold_bind(
                crate::wg_fold::lazy_bind_enabled(),
                self.heap_compute.get(),
            );
            self.fold.set(
                (pipeline != vk::Pipeline::null() && layout != vk::PipelineLayout::null())
                    .then(|| crate::wg_fold::lookup_bound(pipeline, layout, lazy))
                    .flatten(),
            );
            if self.fold.get().is_some_and(|b| b.deferred) {
                return;
            }
        }
        if pipeline == vk::Pipeline::null() {
            self.state.borrow_mut().clear_pipeline(bind_point);
            super::null_bind::bound(bind_point);
            return;
        }
        if super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_pipeline(bind_point, pipeline)
        {
            return;
        }
        // `vkCmdBindPipeline` does not take the layout, but every later
        // push constant and descriptor bind does; a null one here is a
        // caller about to record a draw that names no constants.
        if layout == vk::PipelineLayout::null() {
            tracing::warn!(?bind_point, "pipeline bound without its layout");
        }
        // SAFETY: recording is open, and the pipeline was created on this
        // device from a layout compatible with `layout`.
        unsafe {
            self.device
                .device()
                .cmd_bind_pipeline(self.buffer, bind_point, pipeline)
        };
    }

    /// Binds a graphics pipeline: `bind_pipeline` with the point fixed.
    pub fn bind_graphics_pipeline(&self, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        self.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline, layout);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "barrier_sync_none_tests.rs"]
mod barrier_sync_none_tests;

#[cfg(test)]
#[path = "indirect_exact_tests.rs"]
mod indirect_exact_tests;

#[cfg(test)]
#[path = "barrier_keep_state_tests.rs"]
mod barrier_keep_state_tests;
