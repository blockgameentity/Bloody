//! A ring of recorded buffers owned together with the device they came from.
//!
//! [`Pool`](super::Pool) borrows its device and a
//! [`CommandBuffer`](super::CommandBuffer) borrows its pool, which is the
//! right shape for a caller that already owns a device. A title's command
//! stream does not: it creates the device at boot and then hands out
//! recordings for the process's life, so the two have to live in one object
//! and be no self-referential struct.
//!
//! [`Ring`] is that object. It owns the [`Device`], creates the pool and the
//! buffers itself, and hands a recording out only for the length of a
//! closure ([`Ring::record`]): the borrow exists while commands are being
//! recorded and is gone when the closure returns, so nothing points into the
//! ring after the call and Rust never has to prove a self-reference.
//!
//! Every buffer is `ONE_TIME_SUBMIT` and reset before each recording, which
//! is the shape a console command allocator has: a frame takes the allocator
//! it used three frames ago, resets it, records, submits.

use ash::vk;

use super::record::CommandBuffer;
use crate::device::Device;
use crate::sync::Timeline;

/// A device, its command pool, and `count` buffers recorded round-robin.
pub struct Ring {
    device: std::sync::Arc<Device>,
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
}

impl Ring {
    /// `count` primary buffers on `device`'s one queue family, taking
    /// ownership of the device.
    pub fn new(device: impl Into<std::sync::Arc<Device>>, count: u32) -> Result<Ring, String> {
        let device: std::sync::Arc<Device> = device.into();
        if count == 0 {
            return Err("a command ring needs at least one buffer".to_owned());
        }
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.queue_family());
        // SAFETY: the family index came from this device's own adapter, and
        // the pool is created before any buffer is allocated from it.
        let pool = unsafe { device.device().create_command_pool(&info, None) }
            .map_err(|e| format!("vkCreateCommandPool: {e}"))?;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: the pool was just created on this device and the ring
        // holds the only reference to it.
        let buffers = match unsafe { device.device().allocate_command_buffers(&allocate) } {
            Ok(buffers) => buffers,
            Err(e) => {
                // SAFETY: the pool was created above and owns nothing else.
                unsafe { device.device().destroy_command_pool(pool, None) };
                return Err(format!("vkAllocateCommandBuffers: {e}"));
            }
        };
        Ok(Ring {
            device,
            pool,
            buffers,
        })
    }

    /// The device the ring records on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The same device as a shared handle, for a caller that needs it
    /// without borrowing the ring (the device is immutable after creation).
    pub fn shared_device(&self) -> std::sync::Arc<Device> {
        std::sync::Arc::clone(&self.device)
    }

    /// How many buffers the ring holds.
    pub fn len(&self) -> usize {
        self.buffers.len()
    }

    /// Whether the ring holds nothing, which [`Ring::new`] never makes.
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    /// Grows the ring to hold at least `needed` command buffers, allocating
    /// extra primary buffers from the existing pool when a submission has more
    /// lists than the initial count.
    pub fn ensure(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.buffers.len() {
            return Ok(());
        }
        let extra = u32::try_from(needed - self.buffers.len())
            .map_err(|_| format!("too many command buffers requested: {needed}"))?;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(extra);
        // SAFETY: `self.pool` belongs exclusively to this `Ring` and outlives
        // all allocated command buffers (freed together in `Drop`).
        let more = unsafe { self.device.device().allocate_command_buffers(&allocate) }
            .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?;
        self.buffers.extend(more);
        Ok(())
    }

    /// Resets `slot`, records into it with `record`, and ends it, so the
    /// buffer is submittable when this returns.
    ///
    /// A slot past the ring is refused here rather than panicking: a title
    /// that names a frame's buffer by index is one whose index came from its
    /// own arithmetic, and a refusal names the number.
    pub fn record(
        &mut self,
        slot: usize,
        record: impl FnOnce(&mut CommandBuffer<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(&handle) = self.buffers.get(slot) else {
            return Err(format!(
                "no command buffer at slot {slot}: the ring holds {}",
                self.buffers.len()
            ));
        };
        // SAFETY: the pool allows individual resets, this ring holds the only
        // reference to the buffer, and the caller of a previous submission in
        // this slot has waited for it (the fence a submission handed back is
        // what proves it finished).
        unsafe {
            self.device
                .device()
                .reset_command_buffer(handle, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|e| format!("vkResetCommandBuffer: {e}"))?;
        let mut buffer = CommandBuffer::adopt(&self.device, handle);
        buffer.begin()?;
        record(&mut buffer)?;
        // A recording never ends inside a rendering pass.
        //
        // The title opens a pass and its list ends after the pass's last
        // draw: `list/state.rs` closes a pass only when the title sets its
        // targets again, so the last pass of a list is still open here. That
        // is `VUID-vkEndCommandBuffer-commandBuffer-00060`, and on a driver
        // without validation it is a command buffer submitted mid-pass.
        // `end_rendering` is idempotent -- it does nothing when no pass is
        // open -- so this costs a check per recording.
        buffer.end_rendering();
        buffer.end()
    }

    /// Submits `slots` in the order given, waiting on and signalling
    /// timeline values.
    ///
    /// This is a console queue's `ExecuteCommandLists` followed by `Signal`:
    /// the semaphore's counter is the fence value the title reads, and the
    /// wait is `SetEventOnCompletion` before the work rather than after it.
    pub fn submit(
        &mut self,
        slots: &[usize],
        timeline: &Timeline,
        wait: Option<u64>,
        signal: u64,
    ) -> Result<(), String> {
        if slots.is_empty() {
            return Err("a submission needs at least one command buffer".to_owned());
        }
        let mut handles = Vec::with_capacity(slots.len());
        for slot in slots {
            match self.buffers.get(*slot) {
                Some(&handle) => handles.push(handle),
                None => {
                    return Err(format!(
                        "no command buffer at slot {slot}: the ring holds {}",
                        self.buffers.len()
                    ));
                }
            }
        }
        self.device
            .submit_timeline_many(&handles, timeline, wait, signal)
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        // SAFETY: every buffer in the ring came from this pool, and the ring
        // holds the only reference to either; destroying the pool frees the
        // buffers with it. The device is dropped after this field, so the
        // pool is destroyed while its device is still alive.
        unsafe {
            self.device.device().destroy_command_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_existing_ring_grows_for_larger_submissions() {
        let Ok(Some(device)) = crate::device::create(c"victory ring test", &[]) else {
            return;
        };
        let mut ring = Ring::new(device, 2).expect("2-slot ring");
        assert_eq!(ring.len(), 2);
        ring.ensure(2).expect("already big enough");
        assert_eq!(ring.len(), 2);
        ring.ensure(5).expect("grows to 5");
        assert_eq!(ring.len(), 5);
        ring.ensure(3).expect("does not shrink");
        assert_eq!(ring.len(), 5);
    }
}
