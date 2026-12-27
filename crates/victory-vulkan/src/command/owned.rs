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

use std::sync::OnceLock;

use ash::vk;
use rayon::prelude::*;

use super::record::CommandBuffer;
use crate::device::Device;
use crate::submit2::Sem;
use crate::sync::Timeline;

/// Which device queue a [`Ring`] allocates command pools for and submits to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingQueue {
    /// Primary graphics/compute queue ([`Device::queue`], [`Device::graphics_family`]).
    Graphics,
    /// Async compute queue ([`Device::compute_queue`], [`Device::compute_family`]).
    Compute,
}

/// Dedicated pool for parallel `ExecuteCommandLists` stream recording so
/// multi-list submissions do not contend with shader compilation or DStorage.
pub(super) fn recording_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(2, 8);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("vk-record-{i}"))
            .build()
            .inspect_err(|e| tracing::warn!(%e, "vk-record pool unavailable; recording serially"))
            .ok()
    })
    .as_ref()
}

/// One ring slot owns its own `VkCommandPool` and `VkCommandBuffer`, allowing
/// independent slots to record concurrently on separate threads without
/// violating Vulkan's external-synchronization contract on `VkCommandPool`.
pub(super) struct Slot {
    pool: vk::CommandPool,
    buffer: vk::CommandBuffer,
    /// The pool is of a queue family without graphics.
    compute_only: bool,
}

impl Slot {
    pub(super) fn allocate(device: &Device, queue_family: u32, compute_only: bool) -> Result<Slot, String> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        // SAFETY: the family index came from this device's own adapter, and
        // each slot exclusively owns its pool and buffer until `Ring::drop`.
        let pool = unsafe { device.device().create_command_pool(&info, None) }
            .map_err(|e| format!("vkCreateCommandPool: {e}"))?;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` was just created on this device and owns nothing else.
        let buffers = match unsafe { device.device().allocate_command_buffers(&allocate) } {
            Ok(buffers) => buffers,
            Err(e) => {
                // SAFETY: `pool` was just created and owns no allocated buffers.
                unsafe { device.device().destroy_command_pool(pool, None) };
                return Err(format!("vkAllocateCommandBuffers: {e}"));
            }
        };
        let Some(buffer) = buffers.into_iter().next() else {
            // SAFETY: `pool` owns nothing else.
            unsafe { device.device().destroy_command_pool(pool, None) };
            return Err("vkAllocateCommandBuffers returned nothing".to_owned());
        };
        Ok(Slot { pool, buffer, compute_only })
    }

    /// The buffer goes with its pool. The GPU is done with it.
    pub(super) fn destroy(&self, device: &Device) {
        // SAFETY: the buffer came from this pool, which nothing else refers to, on `device`.
        unsafe { device.device().destroy_command_pool(self.pool, None) };
    }

    pub(super) fn record(
        &mut self,
        device: &Device,
        record: impl FnOnce(&mut CommandBuffer<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        // SAFETY: this slot owns its pool exclusively, no other thread accesses
        // `self.pool` or `self.buffer`, and the caller waited on the last
        // timeline value that used this slot.
        unsafe {
            device
                .device()
                .reset_command_buffer(self.buffer, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|e| format!("vkResetCommandBuffer: {e}"))?;
        let mut buffer = CommandBuffer::adopt(device, self.buffer);
        buffer.compute_only = self.compute_only;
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
}

/// A device and `count` per-slot `(VkCommandPool, VkCommandBuffer)` pairs.
pub struct Ring {
    device: std::sync::Arc<Device>,
    queue: RingQueue,
    queue_family: u32,
    slots: Vec<Slot>,
}

impl Ring {
    /// `count` primary buffers (each with its own pool) on `device`'s primary
    /// graphics queue family, taking ownership of the device.
    pub fn new(device: impl Into<std::sync::Arc<Device>>, count: u32) -> Result<Ring, String> {
        Self::on_queue(device, count, RingQueue::Graphics)
    }

    /// `count` primary buffers (each with its own pool) on `device`'s async
    /// compute queue family ([`Device::compute_family`]).
    pub fn new_compute(
        device: impl Into<std::sync::Arc<Device>>,
        count: u32,
    ) -> Result<Ring, String> {
        Self::on_queue(device, count, RingQueue::Compute)
    }

    fn on_queue(
        device: impl Into<std::sync::Arc<Device>>,
        count: u32,
        queue: RingQueue,
    ) -> Result<Ring, String> {
        let device: std::sync::Arc<Device> = device.into();
        if count == 0 {
            return Err("a command ring needs at least one buffer".to_owned());
        }
        let queue_family = match queue {
            RingQueue::Graphics => device.graphics_family(),
            RingQueue::Compute => device.compute_family(),
        };
        let mut ring = Ring {
            device,
            queue,
            queue_family,
            slots: Vec::with_capacity(count as usize),
        };
        ring.ensure(count as usize)?;
        Ok(ring)
    }

    /// Which queue this ring submits to.
    pub fn queue(&self) -> RingQueue {
        self.queue
    }

    /// The queue family index this ring's command pools were created for.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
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
        self.slots.len()
    }

    /// Whether the ring holds nothing, which [`Ring::new`] never makes.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Grows the ring to hold at least `needed` command buffer slots.
    pub fn ensure(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.slots.len() {
            return Ok(());
        }
        let extra = needed - self.slots.len();
        let compute_only = self.queue == RingQueue::Compute && self.queue_family != self.device.graphics_family();
        self.slots.reserve(extra);
        for _ in 0..extra {
            self.slots
                .push(Slot::allocate(&self.device, self.queue_family, compute_only)?);
        }
        Ok(())
    }

    /// The command buffer at `slot`.
    #[cfg(test)]
    pub(crate) fn raw(&self, slot: usize) -> vk::CommandBuffer {
        self.slots[slot].buffer
    }

    /// `spare`'s command buffer, already recorded, takes the place of `slot`'s, which the GPU is done with
    /// and which `spare` holds after this (`super::ahead`).
    pub fn swap(&mut self, slot: usize, spare: &mut super::ahead::Spare) {
        std::mem::swap(&mut self.slots[slot], &mut spare.slot);
    }

    /// Resets `slot`, records into it with `record`, and ends it, so the
    /// buffer is submittable when this returns.
    pub fn record(
        &mut self,
        slot: usize,
        record: impl FnOnce(&mut CommandBuffer<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let len = self.slots.len();
        let Some(entry) = self.slots.get_mut(slot) else {
            return Err(format!(
                "no command buffer at slot {slot}: the ring holds {len}"
            ));
        };
        entry.record(&self.device, record)
    }

    /// Records `tasks` concurrently into slots `0..tasks.len()`, each on its
    /// own exclusive `VkCommandPool` + `VkCommandBuffer`.
    pub fn record_zipped<T, F>(&mut self, tasks: &mut [T], f: F) -> Result<(), String>
    where
        T: Send,
        F: Fn(usize, &mut T, &mut CommandBuffer<'_>) -> Result<(), String> + Sync,
    {
        self.record_zipped_at(0, tasks, f)
    }

    /// [`record_zipped_at`](Self::record_zipped_at) from slot 0 with the longest list on this thread
    /// (`super::inplace`): `lengths[i]` is how much `tasks[i]` records.
    pub fn record_in_place<T, F>(&mut self, tasks: &mut [T], lengths: &[usize], f: &F) -> Result<(), String>
    where
        T: Send,
        F: Fn(usize, &mut T, &mut CommandBuffer<'_>) -> Result<(), String> + Sync,
    {
        self.record_in_place_at(0, tasks, lengths, f)
    }

    /// [`record_in_place`](Self::record_in_place) into slots `base..base + tasks.len()`.
    pub fn record_in_place_at<T, F>(&mut self, base: usize, tasks: &mut [T], lengths: &[usize], f: &F) -> Result<(), String>
    where
        T: Send,
        F: Fn(usize, &mut T, &mut CommandBuffer<'_>) -> Result<(), String> + Sync,
    {
        let Some(slots) = self.slots.get_mut(base..base + tasks.len()) else {
            return Err(format!("no command buffers for {} lists from slot {base}", tasks.len()));
        };
        if lengths.len() != tasks.len() {
            return Err(format!("{} lengths for {} lists", lengths.len(), tasks.len()));
        }
        super::inplace::record(&self.device, slots, tasks, lengths, f)
    }

    /// [`record_zipped`](Self::record_zipped) into slots `base..base + tasks.len()`
    /// (a bank of a ring with several, `victory-gpu`'s `VICTORY_RING_DEPTH`).
    /// The index `f` gets is the task's, counted from 0.
    pub fn record_zipped_at<T, F>(&mut self, base: usize, tasks: &mut [T], f: F) -> Result<(), String>
    where
        T: Send,
        F: Fn(usize, &mut T, &mut CommandBuffer<'_>) -> Result<(), String> + Sync,
    {
        if tasks.is_empty() {
            return Ok(());
        }
        if base + tasks.len() > self.slots.len() {
            return Err(format!(
                "no command buffer at slot {}: the ring holds {}",
                base + tasks.len() - 1,
                self.slots.len()
            ));
        }
        let device = &self.device;
        let slot_slice = &mut self.slots[base..base + tasks.len()];
        if let [task] = tasks {
            return slot_slice[0].record(device, |commands| f(0, task, commands));
        }
        // The lists were planned under this thread's arm of an in-run A/B: they are recorded under it.
        let view = victory_core::ab::live::current();
        match recording_pool() {
            Some(pool) => pool.install(|| {
                slot_slice
                    .par_iter_mut()
                    .zip(tasks.par_iter_mut())
                    .enumerate()
                    .try_for_each(|(idx, (slot, task))| {
                        victory_core::ab::live::with(view, || slot.record(device, |commands| f(idx, task, commands)))
                    })
            }),
            _ => slot_slice
                .iter_mut()
                .zip(tasks.iter_mut())
                .enumerate()
                .try_for_each(|(idx, (slot, task))| {
                    slot.record(device, |commands| f(idx, task, commands))
                }),
        }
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
        let handle = timeline.handle();
        let wait = wait.map(|v| Sem::timeline(handle, v));
        self.submit_with_waits(slots, timeline, wait.as_slice(), signal)
    }

    /// Submits `slots` in order on this ring's queue ([`RingQueue::Graphics`]
    /// or [`RingQueue::Compute`]), waiting on arbitrary `waits` (including
    /// cross-queue timeline semaphores) and signalling `timeline` at `signal`.
    pub fn submit_with_waits(
        &mut self,
        slots: &[usize],
        timeline: &Timeline,
        waits: &[Sem],
        signal: u64,
    ) -> Result<(), String> {
        if slots.is_empty() {
            return Err("a submission needs at least one command buffer".to_owned());
        }
        let mut handles = smallvec::SmallVec::<[vk::CommandBuffer; 16]>::with_capacity(slots.len());
        for slot in slots {
            match self.slots.get(*slot) {
                Some(entry) => handles.push(entry.buffer),
                None => {
                    return Err(format!(
                        "no command buffer at slot {slot}: the ring holds {}",
                        self.slots.len()
                    ));
                }
            }
        }
        match self.queue {
            RingQueue::Graphics => self
                .device
                .submit_timeline_many_with_waits(&handles, timeline, waits, signal),
            RingQueue::Compute => self
                .device
                .submit_compute_timeline_many(&handles, timeline, waits, signal),
        }
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        for slot in self.slots.drain(..) {
            slot.destroy(&self.device);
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
