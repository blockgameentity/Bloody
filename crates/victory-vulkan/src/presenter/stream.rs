//! A recorded `Stream` played into the swapchain image (milestone 8 of
//! `docs/vulkan-backend.md`): the path `frame.rs` drives.

use ash::vk;

use super::{Presenter, Status, subresource_range};

impl Presenter {
    /// Draws one frame of a recorded [`Stream`](crate::stream::Stream) and
    /// presents it.
    ///
    /// This is the milestone-8 path: the frame is not "clear and present" but
    /// "whatever the console recorded", played into a dynamic rendering pass
    /// over the swapchain image. The pass's attachment is this presenter's
    /// own image, so the stream's draw commands need no render pass of their
    /// own — what a caller records is what the window shows.
    ///
    /// A stream that names `BeginRendering` itself is refused rather than
    /// nested: Vulkan has one rendering pass at a time, and a stream that
    /// opens its own is a stream recorded for a render target rather than
    /// for the window.
    pub fn frame_stream(&mut self, stream: &crate::stream::Stream) -> Result<Status, String> {
        if stream
            .commands()
            .iter()
            .any(|c| matches!(c, crate::stream::Command::BeginRendering { .. }))
        {
            return Err(
                "a frame stream may not open its own rendering pass: the window's pass is \
                 this presenter's"
                    .to_owned(),
            );
        }
        let device = self.device.device();
        // SAFETY: as `frame`: the fence belongs to this presenter and its
        // last signal has been waited for.
        unsafe { device.wait_for_fences(&[self.in_flight], true, u64::MAX) }
            .map_err(|e| format!("vkWaitForFences: {e}"))?;
        let (index, status) = self.swapchain.acquire(self.acquired, vk::Fence::null())?;
        if status == Status::OutOfDate {
            let (width, height) = self.size;
            self.rebuild(width, height)?;
            return Ok(Status::OutOfDate);
        }
        let index = index as usize;
        let Some(&buffer) = self.buffers.get(index) else {
            return Err(format!("no command buffer for image {index}"));
        };
        // SAFETY: the fence is ours and nothing this frame submits has been
        // sent yet.
        unsafe { device.reset_fences(&[self.in_flight]) }
            .map_err(|e| format!("vkResetFences: {e}"))?;
        // SAFETY: the buffer came from our pool and its previous submission
        // has completed (the fence above).
        unsafe {
            device
                .reset_command_buffer(buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer: {e}"))?;
        }
        self.record_stream(buffer, index, stream)?;

        let buffers = [buffer];
        let waits = [self.acquired];
        let stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signals = [self.rendered[index]];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&buffers)
            .signal_semaphores(&signals);
        // SAFETY: the queue, buffers and semaphores are this presenter's.
        let queue = self.device.queue_access();
        unsafe { device.queue_submit(self.device.queue(), &[submit], self.in_flight) }
            .map_err(|e| format!("vkQueueSubmit: {e}"))?;
        let status =
            self.swapchain
                .present(self.device.queue(), index as u32, self.rendered[index])?;
        drop(queue);
        self.last = status;
        Ok(status)
    }

    /// Records `stream` into `buffer` inside a pass over image `index`.
    fn record_stream(
        &self,
        buffer: vk::CommandBuffer,
        index: usize,
        stream: &crate::stream::Stream,
    ) -> Result<(), String> {
        let device = self.device.device();
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the buffer is ours, reset above and not recording.
        unsafe { device.begin_command_buffer(buffer, &begin) }
            .map_err(|e| format!("vkBeginCommandBuffer: {e}"))?;
        let range = subresource_range();
        let image = self.swapchain.images()[index];
        let to_draw = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        // SAFETY: recording into our own buffer on the calling thread.
        unsafe {
            device.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_draw],
            );
        }
        // The pass over the window's image: one colour attachment, cleared,
        // and the stream's own commands recorded inside it. The command
        // buffer borrow is `adopt`ed from the raw handle because the pool is
        // this presenter's, which is the same shape `Ring` uses.
        let commands = crate::command::CommandBuffer::adopt(&self.device, buffer);
        let Some(&view) = self.swapchain.views().get(index) else {
            return Err(format!("no image view for image {index}"));
        };
        let extent = vk::Extent2D {
            width: self.size.0,
            height: self.size.1,
        };
        // The pass's own clear values are passed as data rather than as an
        // attachment structure, because `begin_rendering` builds the
        // attachment from the view, the layout and the clear it is given.
        let clears = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: self.clear_color,
            },
        }];
        commands.begin_rendering(&[view], None, extent, &clears);
        stream.record(&commands)?;
        commands.end_rendering();
        let to_present = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        // SAFETY: as above.
        unsafe {
            device.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            device
                .end_command_buffer(buffer)
                .map_err(|e| format!("vkEndCommandBuffer: {e}"))?;
        }
        Ok(())
    }
}
