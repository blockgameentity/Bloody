//! Drawing: dynamic rendering, the pipeline state a draw needs, and the
//! draw itself.
//!
//! There is no render pass object here and no framebuffer. Rendering start
//! and end are declared around a set of image views
//! (`vkCmdBeginRendering`/`vkCmdEndRendering`), which is what the console's
//! titles want: their targets change per pass and a compatibility-correct
//! `VkRenderPass` per permutation is API bookkeeping with no upside.
//!
//! Dynamic rendering is a device-creation contract: the feature must have
//! been enabled when the device was made. `device/create.rs` asks for it and
//! refuses a device that lacks it (`Extensions::dynamic_rendering`), so this
//! layer never records an undefined call.

use ash::vk;

use super::record::CommandBuffer;

/// The area a rendering pass covers: the whole extent, from the origin.
pub fn render_area(extent: vk::Extent2D) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    }
}

/// One colour attachment that is cleared on load and stored on completion.
///
/// The load and store ops are fixed because every target this backend
/// renders into is fully overdrawn by the pass that opens it; a caller that
/// needs to preserve contents is a caller with a different attachment, and
/// that is a shape to add when a title needs it rather than a flag to leave
/// wrong by default.
pub fn attachment(
    view: vk::ImageView,
    layout: vk::ImageLayout,
    clear: vk::ClearValue,
) -> vk::RenderingAttachmentInfo<'static> {
    attachment_with(view, layout, clear, vk::AttachmentLoadOp::CLEAR)
}

/// One attachment stored on completion, loaded as `load` says: a title's
/// target that earlier passes drew into is kept (`LOAD`), not cleared.
pub fn attachment_with(
    view: vk::ImageView,
    layout: vk::ImageLayout,
    clear: vk::ClearValue,
    load: vk::AttachmentLoadOp,
) -> vk::RenderingAttachmentInfo<'static> {
    vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(layout)
        .load_op(load)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(clear)
}

impl CommandBuffer<'_> {
    /// Opens a rendering pass over `color` (and `depth`) and clears it.
    ///
    /// `clears` is indexed by attachment: one per colour view, and one more
    /// for the depth attachment when there is one. A caller that passes
    /// fewer clears than attachments gets `UNDEFINED` for the missing ones
    /// rather than a panic — a clear value is a value, and refusing to
    /// record is worse than recording a deterministic one.
    ///
    /// Every attachment is assumed to already be in
    /// `COLOR_ATTACHMENT_OPTIMAL` (`DEPTH_ATTACHMENT_OPTIMAL` for depth);
    /// the transition is a [`barrier`](CommandBuffer::barrier) the caller
    /// states, because only the caller knows what the previous pass did.
    pub fn begin_rendering(
        &self,
        color: &[vk::ImageView],
        depth: Option<vk::ImageView>,
        extent: vk::Extent2D,
        clears: &[vk::ClearValue],
    ) {
        let color_attachments: smallvec::SmallVec<[vk::RenderingAttachmentInfo<'_>; 8]> = color
            .iter()
            .enumerate()
            .map(|(index, view)| {
                attachment(
                    *view,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    clears.get(index).copied().unwrap_or_default(),
                )
            })
            .collect();
        let depth_attachment = depth.map(|view| {
            attachment(
                view,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                clears.get(color.len()).copied().unwrap_or_default(),
            )
        });
        let mut info = vk::RenderingInfo::default()
            .render_area(render_area(extent))
            .layer_count(1)
            .color_attachments(&color_attachments);
        if let Some(ref depth_attachment) = depth_attachment {
            info = info.depth_attachment(depth_attachment);
        }
        let device = self.device();
        // SAFETY: recording is open; the attachment infos and the image
        // views they name borrow for the duration of the call, and the
        // device was created with dynamic rendering enabled.
        unsafe { device.cmd_begin_rendering(self.raw(), &info) };
        crate::stats::pass_opened();
        self.pass_open.set(true);
        // The pass's whole area, as viewport 0 and scissor 0.
        //
        // Both are *dynamic* state here -- `crate::pipeline` creates every
        // pipeline with them dynamic, because a title's viewport is not known
        // when its pipeline is -- so a draw without them is
        // `VUID-vkCmdDraw-None-07831` (no viewport) and `-07832` (no scissor).
        // A pass is what fixes the area, so setting them here means no caller
        // can open a pass and then draw with neither.
        self.set_viewport(&[viewport_of(extent)]);
        self.set_scissor(&[scissor_of(extent)]);
    }

    /// [`begin_rendering`](Self::begin_rendering) with a load op per
    /// attachment: a title's target keeps what earlier passes drew unless it
    /// holds nothing yet (`crate::target_layout`).
    pub fn begin_rendering_loads(
        &self,
        color: &[(vk::ImageView, vk::AttachmentLoadOp)],
        depth: Option<(vk::ImageView, vk::AttachmentLoadOp, bool)>,
        extent: vk::Extent2D,
        clears: &[vk::ClearValue],
    ) {
        let depth_split =
            depth.map(|(view, load, stencil)| (view, load, stencil.then_some(load)));
        self.begin_rendering_loads_split(color, depth_split, extent, clears);
    }

    /// [`begin_rendering_loads`](Self::begin_rendering_loads) with independent
    /// depth and stencil load ops, so fusing a depth-only or stencil-only clear
    /// into `LOAD_OP_CLEAR` preserves the untouched plane with `LOAD_OP_LOAD`.
    pub fn begin_rendering_loads_split(
        &self,
        color: &[(vk::ImageView, vk::AttachmentLoadOp)],
        depth: Option<(
            vk::ImageView,
            vk::AttachmentLoadOp,
            Option<vk::AttachmentLoadOp>,
        )>,
        extent: vk::Extent2D,
        clears: &[vk::ClearValue],
    ) {
        let color_attachments: smallvec::SmallVec<[vk::RenderingAttachmentInfo<'_>; 8]> = color
            .iter()
            .enumerate()
            .map(|(index, (view, load))| {
                attachment_with(
                    *view,
                    super::attach_general::driver_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                    clears.get(index).copied().unwrap_or_default(),
                    *load,
                )
            })
            .collect();
        let depth_clear = clears.get(color.len()).copied().unwrap_or_default();
        let depth_attachment = depth.map(|(view, depth_load, _)| {
            attachment_with(
                view,
                super::attach_general::driver_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                depth_clear,
                depth_load,
            )
        });
        let stencil_attachment = depth.and_then(|(view, _, stencil_load)| {
            stencil_load.map(|load| {
                attachment_with(
                    view,
                    super::attach_general::driver_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                    depth_clear,
                    load,
                )
            })
        });
        let mut info = vk::RenderingInfo::default()
            .render_area(render_area(extent))
            .layer_count(1)
            .color_attachments(&color_attachments);
        if let Some(ref depth_attachment) = depth_attachment {
            info = info.depth_attachment(depth_attachment);
        }
        if let Some(ref stencil_attachment) = stencil_attachment {
            info = info.stencil_attachment(stencil_attachment);
        }
        // SAFETY: as `begin_rendering`.
        unsafe { self.device().cmd_begin_rendering(self.raw(), &info) };
        crate::stats::pass_opened();
        self.pass_open.set(true);
        self.set_viewport(&[viewport_of(extent)]);
        self.set_scissor(&[scissor_of(extent)]);
    }

    /// Clears attachments of the open pass (`vkCmdClearAttachments`), over
    /// the whole `extent`: a title clearing the target it is drawing into.
    pub fn clear_attachments(&self, clears: &[vk::ClearAttachment], extent: vk::Extent2D) {
        let rects = [vk::ClearRect {
            rect: render_area(extent),
            base_array_layer: 0,
            layer_count: 1,
        }];
        // SAFETY: a pass is open (the caller checked) and names the attachments.
        unsafe {
            self.device()
                .cmd_clear_attachments(self.raw(), clears, &rects)
        };
    }

    /// [`Self::clear_attachments`] over rectangles of the pass area (D3D12 clear
    /// rectangles: not clipped by the scissor, in texels of the attachment).
    pub fn clear_attachments_rects(&self, clears: &[vk::ClearAttachment], rects: &[vk::Rect2D]) {
        let rects: smallvec::SmallVec<[vk::ClearRect; 4]> = rects
            .iter()
            .map(|rect| vk::ClearRect { rect: *rect, base_array_layer: 0, layer_count: 1 })
            .collect();
        if rects.is_empty() {
            return;
        }
        // SAFETY: a pass is open (the caller checked) and names the attachments.
        unsafe { self.device().cmd_clear_attachments(self.raw(), clears, &rects) };
    }

    /// Clears one mip and one slice of a depth/stencil image outside a pass.
    pub fn clear_depth_subresource(
        &self,
        image: vk::Image,
        layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        value: vk::ClearDepthStencilValue,
        mip: u32,
        layer: u32,
    ) {
        let ranges = [vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(1)];
        // SAFETY: recording is open, outside a pass, the image in a layout a clear may write.
        unsafe {
            self.device()
                .cmd_clear_depth_stencil_image(self.raw(), image, layout, &value, &ranges)
        };
    }

    /// Clears a depth/stencil image outside a pass; `layout` is `GENERAL`
    /// or `TRANSFER_DST_OPTIMAL`, `aspect` the planes the title cleared.
    pub fn clear_depth_image(
        &self,
        image: vk::Image,
        layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        value: vk::ClearDepthStencilValue,
    ) {
        let ranges = [vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(vk::REMAINING_MIP_LEVELS)
            .layer_count(vk::REMAINING_ARRAY_LAYERS)];
        // SAFETY: recording is open, outside a pass, the image in a layout a clear may write.
        unsafe {
            self.device()
                .cmd_clear_depth_stencil_image(self.raw(), image, layout, &value, &ranges)
        };
    }

    /// Closes the rendering pass `begin_rendering` opened.
    pub fn end_rendering(&self) {
        if !self.pass_open.replace(false) {
            // Nothing open: `vkCmdEndRendering` with no pass is
            // `VUID-vkCmdEndRendering-None-06161`, and on this driver it is a
            // device loss rather than a message.
            return;
        }
        let device = self.device();
        // SAFETY: recording is open and a rendering pass is the one
        // `begin_rendering` opened; the pair is the only way to reach here.
        unsafe { device.cmd_end_rendering(self.raw()) };
        // A graphics bind does not survive the pass it was made in: the next
        // pass needs its own. Leaving the flag set is how the gate came to
        // believe a pipeline was bound while the driver had none -- a bind
        // issued *outside* a pass does not take, and this flag was set for it
        // all the same.
        self.graphics_pipeline.set(false);
        self.mesh_pipeline.set(false);
        self.state
            .borrow_mut()
            .clear_pipeline(vk::PipelineBindPoint::GRAPHICS);
    }

    /// Sets viewports, from index 0.
    pub fn set_viewport(&self, viewports: &[vk::Viewport]) {
        if viewports.is_empty() {
            return;
        }
        // Warn (up to 4) only on degenerate/invalid viewports; debug-log normal ones.
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static WARNED: AtomicU64 = AtomicU64::new(0);
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let bad = viewports.iter().any(|v| !v.x.is_finite() || !v.y.is_finite() || !v.width.is_finite() || !v.height.is_finite() || v.width <= 0.0 || v.height == 0.0 || !(0.0..=1.0).contains(&v.min_depth) || !(0.0..=1.0).contains(&v.max_depth));
            if bad && WARNED.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(viewports = ?viewports, "degenerate viewport set");
            } else if !bad && SEEN.load(Ordering::Relaxed) < 4 && SEEN.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::debug!(viewports = ?viewports, "a viewport is set");
            }
        }
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_viewport(viewports)
        {
            return;
        }
        // SAFETY: recording is open; the slice borrows for the call.
        unsafe { self.device().cmd_set_viewport(self.raw(), 0, viewports) };
    }

    /// Sets the stencil reference of both faces (`vkCmdSetStencilReference`):
    /// a title's `OMSetStencilRef`, for the pipelines that test it.
    pub fn set_stencil_reference(&self, reference: u32) {
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_stencil_ref(reference)
        {
            return;
        }
        // SAFETY: recording is open; this is state, legal in or out of a pass.
        unsafe {
            self.device().cmd_set_stencil_reference(
                self.raw(),
                vk::StencilFaceFlags::FRONT_AND_BACK,
                reference,
            )
        };
    }

    /// Sets scissor rectangles, from index 0.
    pub fn set_scissor(&self, scissors: &[vk::Rect2D]) {
        if scissors.is_empty() {
            return;
        }
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static WARNED: AtomicU64 = AtomicU64::new(0);
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let bad = scissors.iter().any(|s| s.offset.x < 0 || s.offset.y < 0 || s.extent.width == 0 || s.extent.height == 0);
            if bad && WARNED.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(scissors = ?scissors, "degenerate scissor set");
            } else if !bad && SEEN.load(Ordering::Relaxed) < 4 && SEEN.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::debug!(scissors = ?scissors, "a scissor is set");
            }
        }
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_scissor(scissors) {
            return;
        }
        crate::mesh_test::note_scissor(scissors);
        // SAFETY: recording is open; the slice borrows for the call.
        unsafe { self.device().cmd_set_scissor(self.raw(), 0, scissors) };
    }

    /// Binds vertex buffers, starting at binding `first`.
    pub fn bind_vertex_buffers(&self, first: u32, buffers: &[(vk::Buffer, vk::DeviceSize)]) {
        if buffers.is_empty() {
            return;
        }
        if super::state_cache::enabled() && super::state_cache::ext_enabled() && self.state.borrow_mut().same_or_set_vertex_buffers(first, buffers) {
            return;
        }
        // A bind names a handful of buffers (D3D12 allows 16): on the stack,
        // since this runs for every vertex bind of every list submitted.
        const INLINE: usize = 16;
        if buffers.len() <= INLINE {
            let mut handles = [vk::Buffer::null(); INLINE];
            let mut offsets = [0 as vk::DeviceSize; INLINE];
            for (at, (buffer, offset)) in buffers.iter().enumerate() {
                handles[at] = *buffer;
                offsets[at] = *offset;
            }
            let n = buffers.len();
            // SAFETY: recording is open; both arrays live for the call and
            // Vulkan reads exactly `n` of each.
            unsafe {
                self.device().cmd_bind_vertex_buffers(
                    self.raw(),
                    first,
                    &handles[..n],
                    &offsets[..n],
                )
            };
            return;
        }
        let handles: Vec<vk::Buffer> = buffers.iter().map(|(buffer, _)| *buffer).collect();
        let offsets: Vec<vk::DeviceSize> = buffers.iter().map(|(_, offset)| *offset).collect();
        // SAFETY: recording is open; both vectors live for the call and
        // Vulkan reads exactly `buffers.len()` of each.
        unsafe {
            self.device()
                .cmd_bind_vertex_buffers(self.raw(), first, &handles, &offsets)
        };
    }

    /// Binds the index buffer the following `draw_indexed` uses.
    pub fn bind_index_buffer(
        &self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        index_type: vk::IndexType,
        size: vk::DeviceSize,
    ) {
        if super::state_cache::enabled() && super::state_cache::ext_enabled() && self.state.borrow_mut().same_or_set_index_buffer(buffer, offset, index_type, size) {
            return;
        }
        // Vulkan 1.4 `maintenance5`: the bound range ends where the title's
        // view does, so an index read past it is out of range (zero under
        // robustness) instead of whatever the buffer holds next. `0` is "to
        // the end of the buffer", the old binding.
        if size > 0 && self.backend_device().extensions.maintenance5 {
            // SAFETY: as below; `offset + size` lies in the buffer, which the
            // caller's view states.
            unsafe {
                self.device()
                    .cmd_bind_index_buffer2(self.raw(), buffer, offset, size, index_type)
            };
            self.index_buffer.set(true);
            return;
        }
        // SAFETY: recording is open, and `buffer` was created with
        // `INDEX_BUFFER` usage (or is `VK_NULL_HANDLE` under Vulkan 1.4
        // `maintenance6`), which is the caller's one obligation.
        unsafe {
            self.device()
                .cmd_bind_index_buffer(self.raw(), buffer, offset, index_type)
        };
        self.index_buffer.set(true);
    }

    /// Ensures an index buffer is bound before an indexed draw.
    ///
    /// On Vulkan 1.4 (`maintenance6`), binding `VK_NULL_HANDLE` is valid and
    /// avoids `VUID-vkCmdDrawIndexed-None-07312` when a title issues an
    /// indexed draw whose console index buffer was not mirrored.
    pub(crate) fn ensure_index_buffer(&self) -> bool {
        if self.index_buffer.get() {
            return true;
        }
        if self.backend_device().extensions.maintenance6 {
            self.bind_index_buffer(vk::Buffer::null(), 0, vk::IndexType::UINT16, 0);
            return true;
        }
        false
    }

    /// Whether a rendering pass is open: what a graphics bind needs.
    pub(crate) fn pass_is_open(&self) -> bool {
        self.pass_open.get()
    }

    /// Whether a vertex/classic draw may be recorded now: a rendering pass is
    /// open and a non-mesh graphics pipeline is bound. Every draw asks here first, so this also
    /// puts the quad mask in force (`super::quad_mask`).
    pub(crate) fn can_draw(&self) -> bool {
        let can = self.pass_open.get() && self.graphics_pipeline.get() && !self.mesh_pipeline.get();
        if can {
            self.restate_quad_mask();
        }
        can
    }

    /// Whether a mesh-shader draw may be recorded now: a rendering pass is open
    /// and a `VK_EXT_mesh_shader` graphics pipeline is bound.
    pub(crate) fn can_draw_mesh(&self) -> bool {
        let can = self.pass_open.get() && self.graphics_pipeline.get() && self.mesh_pipeline.get();
        if can {
            self.restate_quad_mask();
        }
        can
    }
    /// Notes what became of a draw this list was asked to record.
    ///
    /// `can_draw` is a gate two console states can close -- no render pass
    /// open, no graphics pipeline bound -- and a closed gate records nothing
    /// while looking exactly like a draw that was recorded. Counting both
    /// sides is what tells a frame that drew from a frame that could not.
    fn note_draw(&self, recorded: bool) {
        crate::command::issued::note(recorded, false);
    }
    /// Records that a graphics pipeline is bound (or, for a null one, that
    /// none is).
    pub(crate) fn bind_graphics(&self, bound: bool) {
        self.graphics_pipeline.set(bound);
        if !bound {
            self.state.borrow_mut().invalidate_graphics();
        }
    }
    /// Draws `vertex_count` vertices, `instance_count` times.
    pub fn draw(&self, vertex_count: u32, instance_count: u32, first: u32, first_instance: u32) {
        self.note_draw(self.can_draw());
        if !self.can_draw() {
            return;
        }
        // SAFETY: recording is open inside a rendering pass with a graphics
        // pipeline bound, and a zero count is legal (it draws nothing).
        unsafe {
            self.device().cmd_draw(
                self.raw(),
                vertex_count,
                instance_count,
                first,
                first_instance,
            )
        };
    }

    /// Draws indexed geometry, `instance_count` times.
    pub fn draw_indexed(
        &self,
        index_count: u32,
        instance_count: u32,
        first: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        self.note_draw(self.can_draw());
        if !self.can_draw() || !self.ensure_index_buffer() {
            return;
        }
        // SAFETY: as `draw`; the index buffer is bound.
        unsafe {
            self.device().cmd_draw_indexed(
                self.raw(),
                index_count,
                instance_count,
                first,
                vertex_offset,
                first_instance,
            )
        };
    }

    /// Draws `count` draws whose arguments are read from `buffer`.
    pub fn draw_indirect(&self, buffer: vk::Buffer, offset: vk::DeviceSize, count: u32) {
        let ok = self.can_draw() && count > 0;
        self.note_draw(ok);
        if !ok {
            return;
        }
        // SAFETY: recording is open; `buffer` holds `count` valid
        // `VkDrawIndirectCommand` at `offset`, which is the caller's
        // obligation, and `stride` is the command's own size.
        unsafe {
            self.device().cmd_draw_indirect(
                self.raw(),
                buffer,
                offset,
                count,
                std::mem::size_of::<vk::DrawIndirectCommand>() as u32,
            )
        };
    }

    /// Dispatches `x * y * z` mesh-shader workgroups (`VK_EXT_mesh_shader`).
    pub fn draw_mesh_tasks(&self, x: u32, y: u32, z: u32) {
        let ext = self.backend_device().mesh_shader_ext();
        let ok = self.can_draw_mesh() && x > 0 && y > 0 && z > 0 && ext.is_some();
        self.note_draw(ok);
        let (true, Some(ext)) = (ok, ext) else {
            return;
        };
        // SAFETY: recording is open, a graphics pass & mesh pipeline are active,
        // and `VK_EXT_mesh_shader` is enabled on this device.
        unsafe { ext.cmd_draw_mesh_tasks(self.raw(), x, y, z) };
    }
}

/// The whole of `extent`, as a viewport.
/// Flipped like `crate::stream::handles::viewport`: a console title's `+y` is
/// the top of its target.
fn viewport_of(extent: vk::Extent2D) -> vk::Viewport {
    vk::Viewport {
        x: 0.0,
        y: extent.height as f32,
        width: extent.width as f32,
        height: -(extent.height as f32),
        min_depth: 0.0,
        max_depth: 1.0,
    }
}

/// The whole of `extent`, as a scissor rectangle.
fn scissor_of(extent: vk::Extent2D) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    }
}
