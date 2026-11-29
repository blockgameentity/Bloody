//! Drawing: dynamic rendering, the pipeline state a draw needs, and the
//! draw itself.
//!
//! There is no render pass object here and no framebuffer. Rendering start
//! and end are declared around a set of image views
//! (`vkCmdBeginRendering`/`vkCmdEndRendering`), which is what the console's
//! titles want: their targets change per pass and a compatibility-correct
//! `VkRenderPass` per permutation is API bookkeeping with no upside.
//!
//! Dynamic rendering is the caller's contract at device creation:
//! `VK_KHR_dynamic_rendering` (core in 1.3) must have been enabled when the
//! device was made, and that check lives in `device/create.rs` beside the
//! other extensions. Recording it here without the extension is undefined
//! behaviour on the driver, not an error this layer can catch.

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
    vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(layout)
        .load_op(vk::AttachmentLoadOp::CLEAR)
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
        let color_attachments: Vec<vk::RenderingAttachmentInfo<'_>> = color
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
    }

    /// Closes the rendering pass `begin_rendering` opened.
    pub fn end_rendering(&self) {
        let device = self.device();
        // SAFETY: recording is open and a rendering pass is the one
        // `begin_rendering` opened; the pair is the only way to reach here.
        unsafe { device.cmd_end_rendering(self.raw()) };
    }

    /// Sets viewports, from index 0.
    pub fn set_viewport(&self, viewports: &[vk::Viewport]) {
        if viewports.is_empty() {
            return;
        }
        // SAFETY: recording is open; the slice borrows for the call.
        unsafe { self.device().cmd_set_viewport(self.raw(), 0, viewports) };
    }

    /// Sets scissor rectangles, from index 0.
    pub fn set_scissor(&self, scissors: &[vk::Rect2D]) {
        if scissors.is_empty() {
            return;
        }
        // SAFETY: recording is open; the slice borrows for the call.
        unsafe { self.device().cmd_set_scissor(self.raw(), 0, scissors) };
    }

    /// Binds vertex buffers, starting at binding `first`.
    pub fn bind_vertex_buffers(&self, first: u32, buffers: &[(vk::Buffer, vk::DeviceSize)]) {
        if buffers.is_empty() {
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
    ) {
        // SAFETY: recording is open, and `buffer` was created with
        // `INDEX_BUFFER` usage, which is the caller's one obligation.
        unsafe {
            self.device()
                .cmd_bind_index_buffer(self.raw(), buffer, offset, index_type)
        };
    }

    /// Draws `vertex_count` vertices, `instance_count` times.
    pub fn draw(&self, vertex_count: u32, instance_count: u32, first: u32, first_instance: u32) {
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
}
