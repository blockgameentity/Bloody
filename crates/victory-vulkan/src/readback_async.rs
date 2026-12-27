//! A readback that is submitted now and read later: the copy goes into the
//! queue behind everything already recorded (the barrier orders it), and the
//! caller gets a [`Pending`] it polls. Nothing here waits for the GPU:
//! `target/loop/b17/1-vram_pool-0` froze the title's present thread for 30 s in a
//! `vkQueueWaitIdle` taken while holding the queue locks (the title's own
//! watchdog then fired), so a dump must never wait on the thread that presents.

use ash::vk;

use crate::buffer::{Buffer, Usage};
use crate::command::Barrier;
use crate::device::Device;
use crate::footprint::ALIGNMENT;
use crate::heap::Heap;
use crate::image::Image;
use crate::resource::HEAP_ALIGNMENT;
use crate::sync::Fence;
use crate::upload::copy_for;

/// A submitted image-to-buffer copy whose bytes are not read yet.
pub struct Pending {
    device: crate::device::DeviceTable,
    pool: vk::CommandPool,
    fence: Option<Fence>,
    buffer: Option<Buffer>,
    staging: Option<Heap>,
    size: u64,
}

// SAFETY: the heap's mapped pointer and the buffer belong to this value alone;
// they are only touched by whoever holds the `Pending`, one thread at a time.
unsafe impl Send for Pending {}

/// Records and submits the copy of `(mip, layer)` of `image` (in `current`) into a
/// host-visible buffer of `size` bytes, and returns without waiting.
pub fn begin(
    device: &Device,
    image: &Image,
    current: vk::ImageLayout,
    (mip, layer): (u32, u32),
    (width, height): (u32, u32),
    size: u64,
    aspect: vk::ImageAspectFlags,
) -> Result<Pending, String> {
    let mut staging = crate::readback::staging(device, size.saturating_add(HEAP_ALIGNMENT))?;
    // SAFETY: the heap is ours, on this device; the buffer is dropped before it.
    let buffer = match unsafe { Buffer::new(device.device(), &staging, size, ALIGNMENT, Usage { transfer: true, ..Usage::default() }) } {
        Ok(b) => b,
        Err(e) => {
            // SAFETY: nothing was submitted against the heap.
            unsafe { staging.destroy(device.device()) };
            return Err(e);
        }
    };
    let pool = match device.pool() {
        Ok(p) => p,
        Err(e) => {
            drop(buffer);
            // SAFETY: as above.
            unsafe { staging.destroy(device.device()) };
            return Err(e);
        }
    };
    let fence = match Fence::new(device) {
        Ok(f) => f,
        Err(e) => {
            drop(buffer);
            // SAFETY: as above.
            unsafe { staging.destroy(device.device()) };
            return Err(e);
        }
    };
    let result = (|| -> Result<(), String> {
        let mut commands = pool.buffer()?;
        commands.begin()?;
        commands.barrier(&[Barrier::Image {
            image: image.handle(),
            aspect: image.aspects(),
            from: current,
            to: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            src: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst: vk::PipelineStageFlags2::TRANSFER,
            src_access: crate::command::ALL_WRITES,
            dst_access: vk::AccessFlags2::TRANSFER_READ,
        }]);
        let mut copy = [copy_for(width, height)];
        copy[0].image_subresource.mip_level = mip;
        copy[0].image_subresource.base_array_layer = layer;
        copy[0].image_subresource.aspect_mask = aspect;
        // SAFETY: recording is open; the image is in the transfer source layout the
        // barrier put it in; the buffer holds the tight extent.
        unsafe {
            commands.device().cmd_copy_image_to_buffer(
                commands.raw(),
                image.handle(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer.handle(),
                &copy,
            )
        };
        commands.barrier(&[Barrier::Image {
            image: image.handle(),
            aspect: image.aspects(),
            from: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            to: vk::ImageLayout::GENERAL,
            src: vk::PipelineStageFlags2::TRANSFER,
            dst: vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access: vk::AccessFlags2::TRANSFER_READ,
            dst_access: crate::command::ALL_READS,
        }]);
        commands.end()?;
        device.submit(&commands, &[], &[], fence.handle())
    })();
    let raw_pool = pool.raw();
    // The pool is destroyed by `Pending` once the fence has passed, never earlier.
    std::mem::forget(pool);
    let mut pending = Pending {
        device: crate::device::DeviceTable::of(device.device()),
        pool: raw_pool,
        fence: Some(fence),
        buffer: Some(buffer),
        staging: Some(staging),
        size,
    };
    if let Err(e) = result {
        // Nothing (or an unknown amount) was submitted: do not free what the GPU may use.
        pending.leak();
        return Err(e);
    }
    Ok(pending)
}

impl Pending {
    /// Whether the copy has finished, without blocking.
    pub fn poll(&self) -> Result<bool, String> {
        self.fence.as_ref().map_or(Ok(true), Fence::signalled_now)
    }

    /// The bytes and the resources freed, once [`Pending::poll`] said yes.
    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        // SAFETY: the fence passed, so the copy wrote the buffer and nothing else touches it.
        let bytes = unsafe { self.buffer.as_ref().ok_or("readback already taken")?.read(0, self.size as usize) };
        self.free();
        bytes
    }

    /// Polls until `ceiling`; past it the resources are leaked (the GPU may still own them).
    pub fn wait_bounded(self, ceiling: std::time::Duration) -> Result<Vec<u8>, String> {
        let started = std::time::Instant::now();
        loop {
            if self.poll()? {
                return self.finish();
            }
            if started.elapsed() > ceiling {
                let mut me = self;
                me.leak();
                return Err(format!("the readback's submission has not finished after {ceiling:?}: the copy is skipped"));
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Gives up on the copy: the memory stays allocated (a hung submission may still write it).
    pub fn leak(&mut self) {
        std::mem::forget(self.fence.take());
        std::mem::forget(self.buffer.take());
        std::mem::forget(self.staging.take());
        self.pool = vk::CommandPool::null();
    }

    fn free(&mut self) {
        self.fence = None;
        drop(self.buffer.take());
        if let Some(mut staging) = self.staging.take() {
            // SAFETY: the fence passed; the buffer bound into it is dropped.
            unsafe { staging.destroy(&self.device) };
        }
        if self.pool != vk::CommandPool::null() {
            // SAFETY: its one command buffer finished with the fence.
            unsafe { self.device.destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        // Dropped unread: if the copy has not finished, leak rather than free under the GPU.
        match self.poll() {
            Ok(true) => self.free(),
            _ => self.leak(),
        }
    }
}
