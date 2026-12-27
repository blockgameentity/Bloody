//! A range of one buffer copied into a host window, submitted now and waited for later.
//!
//! A diagnostic dump keeps what the card wrote in a device-local [`Staging`] (it costs no host
//! memory) and moves it to the host one piece at a time through one reused host-visible
//! window: [`begin`] records and submits the copy of one range, [`Drain::wait_bounded`] waits
//! for its fence. Like [`crate::readback_async`] nothing here waits for the card inside the
//! caller's submit lock: `begin` is what runs under it, the wait is outside.

use ash::vk;

use crate::command::Barrier;
use crate::copy_memory::Staging;
use crate::device::Device;
use crate::sync::Fence;

/// A submitted buffer-to-window copy whose bytes are not usable yet.
pub struct Drain {
    device: crate::device::DeviceTable,
    pool: vk::CommandPool,
    fence: Option<Fence>,
}

// SAFETY: the pool and fence belong to this value alone; Vulkan handles are numbers and the
// owner polls and frees from one thread at a time.
unsafe impl Send for Drain {}

/// Records and submits `len` bytes of `src` at `src_offset` into the start of `window`,
/// and returns without waiting. The caller holds whatever lock the queue needs.
pub fn begin(device: &Device, src: vk::Buffer, src_offset: u64, window: &Staging, len: u64) -> Result<Drain, String> {
    if len == 0 || len > window.size() {
        return Err(format!("{len} bytes do not fit a {} byte window", window.size()));
    }
    let pool = device.pool()?;
    let fence = Fence::new(device)?;
    let result = (|| -> Result<(), String> {
        let mut commands = pool.buffer()?;
        commands.begin()?;
        commands.copy_buffer(src, src_offset, window.buffer(), 0, len);
        commands.barrier(&[Barrier::MemoryScoped {
            src_stage: vk::PipelineStageFlags2::TRANSFER,
            dst_stage: vk::PipelineStageFlags2::HOST,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_access: vk::AccessFlags2::HOST_READ,
        }]);
        commands.end()?;
        device.submit(&commands, &[], &[], fence.handle())
    })();
    let raw_pool = pool.raw();
    // The pool is destroyed by `Drain` once the fence has passed, never earlier.
    std::mem::forget(pool);
    let mut drain = Drain { device: crate::device::DeviceTable::of(device.device()), pool: raw_pool, fence: Some(fence) };
    if let Err(e) = result {
        // Nothing (or an unknown amount) was submitted: do not free what the card may use.
        drain.leak();
        return Err(e);
    }
    Ok(drain)
}

impl Drain {
    /// Whether the copy has finished.
    pub fn poll(&self) -> Result<bool, String> {
        self.fence.as_ref().map_or(Ok(true), Fence::signalled_now)
    }

    /// Polls until `ceiling`; past it the fence and pool are leaked (the card may still own them).
    pub fn wait_bounded(mut self, ceiling: std::time::Duration) -> Result<(), String> {
        let started = std::time::Instant::now();
        loop {
            if self.poll()? {
                self.free();
                return Ok(());
            }
            if started.elapsed() > ceiling {
                self.leak();
                return Err(format!("the drain copy has not finished after {ceiling:?}"));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn leak(&mut self) {
        std::mem::forget(self.fence.take());
        self.pool = vk::CommandPool::null();
    }

    fn free(&mut self) {
        self.fence = None;
        if self.pool != vk::CommandPool::null() {
            // SAFETY: its one command buffer finished with the fence.
            unsafe { self.device.destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}

impl Drop for Drain {
    fn drop(&mut self) {
        match self.poll() {
            Ok(true) => self.free(),
            _ => self.leak(),
        }
    }
}
