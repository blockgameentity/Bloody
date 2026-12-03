//! A window's frames on Vulkan: acquire an image, clear it, submit, present.
//!
//! This is the milestone-2 path from `docs/vulkan-backend.md`: a real
//! swapchain on a real surface, driven by our own command buffers and
//! semaphores, with no D3D12 anywhere in it. The three results Vulkan
//! returns that are not failures (`SUBOPTIMAL_KHR`, `NOT_READY`,
//! `OUT_OF_DATE`) are classified by [`crate::present`] and never treated as
//! errors, which is what keeps a resize from being a crash.
//!
//! Everything here is skipped cleanly on a machine with no driver: the
//! caller gets `Err` with the driver's message, and nothing is left open.

use std::sync::Arc;

use ash::vk;
use ash::vk::Handle;

use crate::device::Device;
use crate::loader::entry;
use crate::swapchain::{Options, Status, Surface, Swapchain};

mod blit;
pub mod stats;

pub use blit::Source;

/// A swapchain, the command buffers that draw into it, and the semaphores
/// that order the frames.
pub struct Presenter {
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swapchain: Swapchain,
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    /// Signalled when an acquired image is ours to write.
    acquired: vk::Semaphore,
    /// One per image: signalled when its image is ready to present.
    rendered: Vec<vk::Semaphore>,
    /// Signalled when the last submission finished, so a frame cannot
    /// overwrite buffers still in flight.
    in_flight: vk::Fence,
    /// The size the swapchain was built for; a resize rebuilds it.
    size: (u32, u32),
    /// What the last present did, for a caller that wants to log it.
    pub last: Status,
    /// The colour the pass clears the image to, before the stream's own
    /// commands run: black unless a caller says otherwise.
    clear_color: [f32; 4],
    /// Whether frames come from [`Presenter::present_image`]: the swapchain
    /// is `UNORM` and takes a transfer destination.
    blit: bool,
    /// What the presents did, for the report ([`stats`]).
    pub stats: stats::Stats,
    /// The surface, when this presenter made it (a window's): destroyed
    /// after the swapchain and before the device, which is the order its
    /// declaration gives. A struct drops its fields top to bottom, so the
    /// device, which owns the instance, is last. (Before this, the device
    /// was the first field: it was destroyed before the swapchain that
    /// lived on it, and a surface made inside a closure was destroyed
    /// before its swapchain even presented, a segfault in the first frame.)
    owned: Option<crate::surface::Surface>,
    device: Arc<Device>,
}

impl Presenter {
    /// A presenter for `surface` at `width` x `height`.
    ///
    /// `device` is taken by value: the presenter owns the device it
    /// presents on. `surface` stays the caller's, who must keep it alive
    /// past the presenter; [`Presenter::open_window`] owns it instead.
    pub fn open(
        device: Device,
        surface: u64,
        width: u32,
        height: u32,
    ) -> Result<Presenter, String> {
        Presenter::build(Arc::new(device), vk::SurfaceKHR::from_raw(surface), None, false, width, height)
    }

    /// A presenter on a shared device, over a window's surface, for frames
    /// that come from [`Presenter::present_image`]. It owns the surface and
    /// holds the device alive (the title's own queue uses the same one).
    pub fn open_window(
        device: Arc<Device>,
        surface: crate::surface::Surface,
        width: u32,
        height: u32,
    ) -> Result<Presenter, String> {
        let raw = surface.handle();
        Presenter::build(device, raw, Some(surface), true, width, height)
    }

    fn build(
        device: Arc<Device>,
        surface: vk::SurfaceKHR,
        owned: Option<crate::surface::Surface>,
        blit: bool,
        width: u32,
        height: u32,
    ) -> Result<Presenter, String> {
        let entry = entry().map_err(str::to_owned)?;
        let surface_loader = ash::khr::surface::Instance::load(entry, device.instance());
        // The queue family has to be able to present to this surface.
        // SAFETY: the surface and adapter belong to this device's instance.
        let supported = unsafe {
            surface_loader.get_physical_device_surface_support(
                device.physical(),
                device.queue_family(),
                surface,
            )
        }
        .map_err(|e| format!("vkGetPhysicalDeviceSurfaceSupportKHR: {e}"))?;
        if !supported {
            return Err("the device's queue family cannot present to this surface".to_owned());
        }
        let swapchain = Swapchain::with_options(
            device.instance(),
            &surface_loader,
            device.device(),
            device.physical(),
            Surface {
                handle: surface,
                width,
                height,
            },
            None,
            Options { blit },
        )?;
        let pool = create_pool(&device)?;
        let mut presenter = Presenter {
            device,
            surface_loader,
            surface,
            swapchain,
            pool,
            buffers: Vec::new(),
            acquired: vk::Semaphore::null(),
            rendered: Vec::new(),
            in_flight: vk::Fence::null(),
            size: (width, height),
            last: Status::Ok,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            blit,
            stats: stats::Stats::new(),
            owned,
        };
        presenter.stats.mode = format!("{:?}", presenter.swapchain.present_mode());
        presenter.sync()?;
        tracing::info!(
            width,
            height,
            images = presenter.buffers.len(),
            "Vulkan swapchain ready"
        );
        Ok(presenter)
    }

    /// The image format the swapchain was created with.
    pub fn format(&self) -> vk::SurfaceFormatKHR {
        self.swapchain.format()
    }

    /// The size the swapchain was built for.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Rebuilds the swapchain for a new window size.
    ///
    /// A zero size is a minimised window: nothing is presented rather than
    /// asking Vulkan for an extent it rejects.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        if (width, height) == self.size || width == 0 || height == 0 {
            return Ok(());
        }
        self.rebuild(width, height)
    }

    /// Rebuilds the swapchain whether or not the size changed: `OutOfDate`
    /// means the surface no longer matches even at the same size.
    fn rebuild(&mut self, width: u32, height: u32) -> Result<(), String> {
        let old = self.swapchain.handle();
        let next = Swapchain::with_options(
            self.device.instance(),
            &self.surface_loader,
            self.device.device(),
            self.device.physical(),
            Surface {
                handle: self.surface,
                width,
                height,
            },
            Some(old),
            Options { blit: self.blit },
        )?;
        // The old swapchain is destroyed by the assignment below, and a present
        // of one of its images may still be queued: wait for the queue (not the
        // device: the title's other threads are not ours to stop). Present
        // fences retire this wait (docs/vulkan-1.4.md step 4).
        let waited = std::time::Instant::now();
        self.wait_queue()?;
        self.stats.resize_wait(waited.elapsed());
        self.swapchain = next;
        self.stats.mode = format!("{:?}", self.swapchain.present_mode());
        self.size = (width, height);
        self.sync()?;
        tracing::info!(width, height, "Vulkan swapchain rebuilt");
        Ok(())
    }

    /// Waits until the device's queue has finished everything it was given.
    fn wait_queue(&self) -> Result<(), String> {
        let _queue = self.device.queue_access();
        // SAFETY: the queue is this device's and its lock is held.
        unsafe { self.device.device().queue_wait_idle(self.device.queue()) }
            .map_err(|e| format!("vkQueueWaitIdle: {e}"))
    }

    /// Draws one frame of `color` and presents it.
    ///
    /// Returns what the present did; `Suboptimal` and `OutOfDate` mean the
    /// next call rebuilds the swapchain, and neither is an error.
    pub fn frame(&mut self, color: [f32; 4]) -> Result<Status, String> {
        let began = std::time::Instant::now();
        let device = self.device.device();
        // SAFETY: the fence belongs to this presenter and every submission
        // that signals it has been waited for by an earlier call.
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

        // SAFETY: the fence is ours, and nothing this frame submits has been
        // sent yet.
        unsafe { device.reset_fences(&[self.in_flight]) }
            .map_err(|e| format!("vkResetFences: {e}"))?;
        // SAFETY: the buffer was allocated from our pool and its previous
        // submission has completed (the fence above).
        unsafe {
            device
                .reset_command_buffer(buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer: {e}"))?;
        }

        self.record(buffer, index, color)?;

        let buffers = [buffer];
        let waits = [self.acquired];
        let stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signals = [self.rendered[index]];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&buffers)
            .signal_semaphores(&signals);
        // SAFETY: the queue, buffers and semaphores are this presenter's,
        // and `in_flight` is reset above.
        let queue = self.device.queue_access();
        unsafe { device.queue_submit(self.device.queue(), &[submit], self.in_flight) }
            .map_err(|e| format!("vkQueueSubmit: {e}"))?;
        let status =
            self.swapchain
                .present(self.device.queue(), index as u32, self.rendered[index])?;
        drop(queue);
        self.stats.frame(began, std::time::Duration::ZERO);
        self.stats.publish(self.size);
        self.last = status;
        Ok(status)
    }

    /// The device the frames run on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The clear colour a frame's pass starts from.
    ///
    /// Recorded rather than decided: a run that shows a title's first menu
    /// wants the menu's own background, and a run with no title wants black.
    pub fn recolor(&mut self, color: [f32; 4]) {
        self.clear_color = color;
    }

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

    /// Records the clear into `buffer`, which belongs to image `index`.
    fn record(
        &self,
        buffer: vk::CommandBuffer,
        index: usize,
        color: [f32; 4],
    ) -> Result<(), String> {
        let device = self.device.device();
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the buffer is ours, reset above and not recording.
        unsafe { device.begin_command_buffer(buffer, &begin) }
            .map_err(|e| format!("vkBeginCommandBuffer: {e}"))?;

        let range = subresource_range();
        let image = self.swapchain.images()[index];
        // The image is in `PRESENT_SRC` from the previous present (or
        // `UNDEFINED` the first time): either way this frame takes it to
        // `COLOR_ATTACHMENT_OPTIMAL` for the clear, then back to
        // `PRESENT_SRC` for the compositor.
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
        let clear = vk::ClearColorValue { float32: color };
        // SAFETY: as above; the image belongs to our swapchain and is
        // transitioning to the layout the clear names.
        unsafe {
            device.cmd_clear_color_image(
                buffer,
                image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                &clear,
                &[range],
            );
        }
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

    /// Allocates the command buffers and semaphores for the current image
    /// count, discarding any earlier ones.
    fn sync(&mut self) -> Result<(), String> {
        self.release();
        let device = self.device.device();
        let count = self.swapchain.images().len().max(1) as u32;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: the pool is ours and this is the only thread allocating
        // from it.
        self.buffers = unsafe { device.allocate_command_buffers(&allocate) }
            .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?;
        let info = vk::SemaphoreCreateInfo::default();
        // SAFETY: plain semaphore creation on our device.
        self.acquired = unsafe { device.create_semaphore(&info, None) }
            .map_err(|e| format!("vkCreateSemaphore: {e}"))?;
        for _ in 0..count {
            // SAFETY: as above.
            let semaphore = unsafe { device.create_semaphore(&info, None) }
                .map_err(|e| format!("vkCreateSemaphore: {e}"))?;
            self.rendered.push(semaphore);
        }
        let fence = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        // SAFETY: as above.
        self.in_flight = unsafe { device.create_fence(&fence, None) }
            .map_err(|e| format!("vkCreateFence: {e}"))?;
        Ok(())
    }

    /// Frees everything [`sync`](Self::sync) allocated. Safe to call twice.
    fn release(&mut self) {
        let device = self.device.device();
        self.buffers.clear();
        if self.acquired != vk::Semaphore::null() {
            // SAFETY: the semaphore is ours and nothing waits on it (the
            // last frame's fence was waited for).
            unsafe { device.destroy_semaphore(self.acquired, None) };
            self.acquired = vk::Semaphore::null();
        }
        for semaphore in self.rendered.drain(..) {
            // SAFETY: as above.
            unsafe { device.destroy_semaphore(semaphore, None) };
        }
        if self.in_flight != vk::Fence::null() {
            // SAFETY: as above.
            unsafe { device.destroy_fence(self.in_flight, None) };
            self.in_flight = vk::Fence::null();
        }
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        // SAFETY: the device is idle-able and ours; the fence makes sure no
        // submission is still running before anything is freed. The handle
        // is cloned so `release` can still take `&mut self`.
        let device = self.device.device().clone();
        unsafe {
            // The queue, not the device: the device may be the title's, shared.
            let _queue = self.device.queue_access();
            let _ = device.queue_wait_idle(self.device.queue());
            if self.in_flight != vk::Fence::null() {
                let _ = device.wait_for_fences(&[self.in_flight], true, u64::MAX);
            }
        }
        self.release();
        // SAFETY: the pool is ours and its command buffers are gone.
        unsafe {
            if self.pool != vk::CommandPool::null() {
                device.destroy_command_pool(self.pool, None);
            }
        }
        // Then the fields, in declaration order: the swapchain, the surface
        // this presenter made (if it did), and last the device.
    }
}

/// A command pool whose buffers are recorded fresh every frame.
fn create_pool(device: &Device) -> Result<vk::CommandPool, String> {
    let info = vk::CommandPoolCreateInfo::default()
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
        .queue_family_index(device.queue_family());
    // SAFETY: the family came from this device's adapter, and nothing else
    // allocates from the pool yet.
    unsafe { device.device().create_command_pool(&info, None) }
        .map_err(|e| format!("vkCreateCommandPool: {e}"))
}

/// The whole of a colour image: one layer, one level, colour aspect.
fn subresource_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}
