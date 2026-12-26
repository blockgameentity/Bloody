//! Compute dispatch, and moving bytes between buffers and images.
//!
//! Transfers are here rather than with the drawing calls because they are
//! the half of a frame that runs with no rendering pass open: a copy must
//! be outside `begin_rendering`/`end_rendering`, and keeping the two groups
//! apart in the source is what makes that visible.
//!
//! Every copy takes the extent and the full-image range from the caller's
//! data rather than guessing: a caller that copies half an image and a
//! helper that assumes whole rows disagree in silence, and the image that
//! comes out is wrong in a way no test catches.

use ash::vk;

use super::record::{CommandBuffer, whole};

/// The subresource range of a whole colour image.
pub fn whole_image() -> vk::ImageSubresourceRange {
    whole()
}

/// One buffer-to-image copy covering `extent` from the image's origin.
///
/// `buffer_row_length` and `buffer_image_height` are zero, which Vulkan
/// reads as "tightly packed": the bytes in the buffer are exactly the image
/// with no padding between rows. A caller with a padded staging buffer
/// builds its own `vk::BufferImageCopy` — this helper is the common case,
/// stated once so it cannot be got subtly wrong per call site.
pub fn buffer_image_copy(extent: vk::Extent2D) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
}

impl CommandBuffer<'_> {
    /// Copies `extent` from `src` (at `src_offset`) into `image`.
    ///
    /// The image must already be in `TRANSFER_DST_OPTIMAL` (or
    /// `GENERAL`): the layout transition is a
    /// [`barrier`](CommandBuffer::barrier) the caller states, because only
    /// the caller knows what the image's previous contents were.
    pub fn copy_buffer_to_image(
        &self,
        src: vk::Buffer,
        src_offset: vk::DeviceSize,
        image: vk::Image,
        extent: vk::Extent2D,
        regions: &[vk::BufferImageCopy],
    ) {
        let packed = [buffer_image_copy(extent)];
        let regions = if regions.is_empty() {
            &packed[..]
        } else {
            regions
        };
        let offset_regions: smallvec::SmallVec<[vk::BufferImageCopy; 8]>;
        let regions = if src_offset == 0 {
            regions
        } else {
            offset_regions = regions
                .iter()
                .map(|region| region.buffer_offset(region.buffer_offset + src_offset))
                .collect();
            &offset_regions
        };
        // SAFETY: recording is open; the image is in a transfer destination
        // layout and `src` was created with `TRANSFER_SRC`, both of which
        // are the caller's obligation, and the regions borrow for the call.
        unsafe {
            self.device().cmd_copy_buffer_to_image(
                self.raw(),
                src,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                regions,
            );
        }
    }

    /// Copies `size` bytes from `src` to `dst`.
    pub fn copy_buffer(
        &self,
        src: vk::Buffer,
        src_offset: vk::DeviceSize,
        dst: vk::Buffer,
        dst_offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) {
        if size == 0 {
            return;
        }
        let regions = [vk::BufferCopy {
            src_offset,
            dst_offset,
            size,
        }];
        // SAFETY: recording is open; both buffers are in the layouts and
        // usages a transfer needs, and the region borrows for the call.
        unsafe {
            self.device()
                .cmd_copy_buffer(self.raw(), src, dst, &regions)
        };
    }

    /// Copies `from` into `to`, whole on both sides: `CopyTextureRegion`.
    ///
    /// The same box and the same subresource, with no scaling. Both images
    /// must already be in `TRANSFER_SRC_OPTIMAL` and `TRANSFER_DST_OPTIMAL`:
    /// the transitions are barriers the caller states, because only the
    /// caller knows what the contents were.
    pub fn copy_image(&self, from: vk::Image, to: vk::Image, extent: vk::Extent2D) {
        self.copy_image_layers(from, to, extent, 0, 0);
    }

    /// Copies one layer, from `from_layer` of `from` to `to_layer` of `to`.
    ///
    /// A cubemap face or one slice of an array texture: what a console's
    /// array copy with a layer index means. A mip level is the same call
    /// with a different `mip_level`, stated as `copy_image_mip`.
    pub fn copy_image_layers(
        &self,
        from: vk::Image,
        to: vk::Image,
        extent: vk::Extent2D,
        from_layer: u32,
        to_layer: u32,
    ) {
        self.copy_image_mip(from, to, extent, 0, from_layer, 0, to_layer);
    }

    /// Copies one mip and one layer, which is the whole of a `CopyTextureRegion`.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_image_mip(
        &self,
        from: vk::Image,
        to: vk::Image,
        extent: vk::Extent2D,
        from_mip: u32,
        from_layer: u32,
        to_mip: u32,
        to_layer: u32,
    ) {
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .mip_level(from_mip)
            .base_array_layer(from_layer)
            .layer_count(1);
        let target = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .mip_level(to_mip)
            .base_array_layer(to_layer)
            .layer_count(1);
        let copy = [vk::ImageCopy::default()
            .src_subresource(layers)
            .dst_subresource(target)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })];
        // SAFETY: recording is open, both images were created by this device
        // and are in their transfer layouts (the caller's obligation, stated
        // above), and `copy` is a local that outlives the call.
        unsafe {
            self.device().cmd_copy_image(
                self.raw(),
                from,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                to,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            )
        };
    }

    /// `vkCmdCopyImage` of explicit regions, both images in `GENERAL`.
    pub fn copy_image_regions(&self, from: vk::Image, to: vk::Image, regions: &[vk::ImageCopy]) {
        // SAFETY: recording is open outside a pass, both images were made by
        // this device and are in `GENERAL` (the caller's barrier), and the
        // regions borrow for the call.
        unsafe {
            self.device().cmd_copy_image(
                self.raw(),
                from,
                vk::ImageLayout::GENERAL,
                to,
                vk::ImageLayout::GENERAL,
                regions,
            )
        };
    }

    /// Clears `image` to one colour, over its whole single-mip level.
    ///
    /// `layout` must be `TRANSFER_DST_OPTIMAL` or `GENERAL`; a clear is a
    /// transfer, so it cannot be recorded inside a rendering pass and the
    /// image must have been transitioned first.
    pub fn clear_color_image(&self, image: vk::Image, layout: vk::ImageLayout, color: [f32; 4]) {
        self.clear_color_subresource(image, layout, color, 0, 0);
    }

    /// [`Self::clear_color_image`] over one mip and one array slice.
    pub fn clear_color_subresource(
        &self,
        image: vk::Image,
        layout: vk::ImageLayout,
        color: [f32; 4],
        mip: u32,
        layer: u32,
    ) {
        let clear = vk::ClearColorValue { float32: color };
        let ranges = [whole_image().base_mip_level(mip).base_array_layer(layer)];
        // SAFETY: recording is open, the image is in a layout a clear may
        // write, and the range and the colour borrow for the call.
        unsafe {
            self.device()
                .cmd_clear_color_image(self.raw(), image, layout, &clear, &ranges);
        }
    }

    /// Makes the folded sibling (`true`) or the base pipeline (`false`) the bound compute pipeline
    /// when the bound one has a sibling (`crate::wg_fold`); a bind starts on the base.
    pub(crate) fn use_folded(&self, folded: bool) {
        let Some(mut bound) = self.fold.get() else { return };
        // `Bound::want`: nothing when that pipeline is bound; else its handle (also when the title's bind was left
        // for this dispatch, `VICTORY_FOLD_LAZY_BIND`).
        let pipeline = {
            let mut state = self.state.borrow_mut();
            select_fold_bind(&mut state, super::state_cache::enabled(), &mut bound, folded)
        };
        self.fold.set(Some(bound));
        if let Some(pipeline) = pipeline {
            // SAFETY: recording is open outside a pass; both pipelines were made on this layout.
            unsafe { self.device().cmd_bind_pipeline(self.raw(), vk::PipelineBindPoint::COMPUTE, pipeline) };
        }
    }
}

/// Decides whether `use_folded` must emit `vkCmdBindPipeline`, keeping
/// `StateCache` and `Bound` consistent across lazy binds and dedupe.
pub(super) fn select_fold_bind(
    state: &mut super::state_cache::StateCache,
    dedup: bool,
    bound: &mut crate::wg_fold::Bound,
    folded: bool,
) -> Option<vk::Pipeline> {
    let pipeline = bound.want(folded)?;
    if dedup {
        if state.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline) {
            return None;
        }
    } else {
        state.set_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
    }
    Some(pipeline)
}

impl CommandBuffer<'_> {

    /// Zero selects the original GPU-supplied width in an indirect-capable sibling.
    pub(crate) fn bind_folded(&self, layout: vk::PipelineLayout, x: u32) {
        self.use_folded(true);
        self.state
            .borrow_mut()
            .invalidate_push_range(crate::wg_fold::X_PUSH_OFFSET, crate::wg_fold::X_PUSH_SIZE as usize);
        // SAFETY: recording is open with a compute pipeline bound and no pass open; the
        // sibling was only registered when this layout declared the wg_fold push range.
        unsafe {
            self.device().cmd_push_constants(
                self.raw(),
                layout,
                crate::wg_fold::X_PUSH_STAGES,
                crate::wg_fold::X_PUSH_OFFSET,
                &x.to_le_bytes(),
            );
        }
    }

    /// Dispatches `x` by `y` by `z` workgroups.
    pub fn dispatch(&self, x: u32, y: u32, z: u32) {
        // `VUID-vkCmdDispatch-None-08606`: a compute pipeline must be bound.
        // Same story as a draw -- the title's pipeline may be one the device
        // could not make -- and the same answer: no pipeline, no dispatch.
        // A dispatch needs the *compute* pipeline, and nothing else.
        //
        // This asked for both flags (`graphics_pipeline.get() &&
        // compute_pipeline.get()`), so no dispatch could ever run unless a
        // graphics pipeline also happened to be bound in the same command
        // buffer -- measured: `dispatched=0` in every run, through every bind,
        // compute or not. On this console the fetch shader that loads a
        // title's vertex attributes is a compute pass, so nothing ever had
        // vertices to draw either.
        let bound = self.compute_pipeline.get();
        crate::command::issued::note(bound, true);
        if !bound {
            return;
        }
        // `VICTORY_DISPATCH_TEST=skip`: no title dispatch reaches the GPU. The
        // bisect for a hang no layer names: the title's compute passes run
        // since they got pipelines, and a shader that loops forever (on a
        // flag another pass or the CPU was to write) is a fence that never
        // signals.
        static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SKIP
            .get_or_init(|| std::env::var_os("VICTORY_DISPATCH_TEST").is_some_and(|v| v == "skip"))
        {
            return;
        }
        // `VUID-vkCmdDispatch-renderpass`: no dispatch inside a rendering
        // pass. The console has no passes, so a title dispatches between two
        // draws of one target; dropped by name rather than recorded wrong.
        if self.pass_open.get() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::warn!(
                    dropped = n,
                    "a dispatch inside a rendering pass is not recorded"
                );
            }
            return;
        }
        // `VICTORY_WG_FOLD`: a pipeline with a folded sibling runs it, with `k` of its workgroups
        // in each (`crate::wg_fold`); the original X is pushed for the tail guard.
        // A dispatch of fewer groups than the fold would not fill one folded workgroup: base.
        if let Some(bound) = self.fold.get()
            && x >= bound.binding.k
        {
            if bound.binding.folded == vk::Pipeline::null() {
                crate::wg_fold::queue_pending(bound.base);
                self.use_folded(false);
                self.fold.set(None);
                // SAFETY: recording is open with the base compute pipeline bound and no pass open.
                unsafe { self.device().cmd_dispatch(self.raw(), x, y, z) };
                return;
            }
            if !bound.direct_used {
                crate::wg_fold::note_direct_used(bound.base);
                let mut updated = bound;
                updated.direct_used = true;
                self.fold.set(Some(updated));
            }
            self.bind_folded(bound.layout, x);
            // SAFETY: the folded pipeline is bound outside a pass.
            unsafe {
                self.device().cmd_dispatch(self.raw(), x.div_ceil(bound.binding.k), y, z);
            }
            crate::wg_fold::FOLDED_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        self.use_folded(false);
        // SAFETY: recording is open with a compute pipeline bound and no pass
        // open; a zero workgroup count is legal and runs nothing.
        unsafe { self.device().cmd_dispatch(self.raw(), x, y, z) };
    }
}
