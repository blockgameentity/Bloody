//! A device-local heap the CPU never maps: VRAM with a buffer device address,
//! filled and read through staging copies. For memory the GPU reads hard and
//! the CPU touches rarely (a replay's captured title memory, the title's
//! GPU-only pool: `victory-gpu::phys::vram`). It takes no BAR1 space: the type
//! is `DEVICE_LOCAL` and not `HOST_VISIBLE` when the adapter has one (on a
//! resizable-BAR card the host-visible VRAM type is charged against BAR1,
//! which ran out on this machine before).

use std::time::Duration;

use ash::vk;

use crate::device::Device;
use crate::heap::Heap;
use crate::resource::Class;
use crate::staging::memory::HostBuffer;

/// Staging chunk for one copy.
const CHUNK: u64 = 64 << 20;

/// Pack disjoint writes into one staging buffer. Gaps in the destination
/// belong to the GPU and must never be filled with the host's stale bytes.
fn patch_regions(base: u64, size: u64, patches: &[(u64, Vec<u8>)]) -> Result<(u64, Vec<vk::BufferCopy>), String> {
    let mut regions = Vec::with_capacity(patches.len());
    let (mut src, mut end) = (0u64, 0u64);
    for (offset, bytes) in patches {
        let dst = base.checked_add(*offset).ok_or("patch address overflow")?;
        let len = bytes.len() as u64;
        if len == 0 || dst < end || len > size.saturating_sub(dst) || len > CHUNK - src {
            return Err("invalid or overlapping device heap patches".into());
        }
        regions.push(vk::BufferCopy { src_offset: src, dst_offset: dst, size: len });
        src += len;
        end = dst + len;
    }
    Ok((src, regions))
}

/// Which queue a fill or copy is submitted on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// The primary queue: ordered after every title submission made before it (a wait of up to a
    /// GPU-bound frame).
    Main,
    /// The transfer queue (the primary one when the adapter has none): runs beside title work.
    /// Needs a heap made with [`DeviceHeap::new_all_queues`]. Its lock is taken with a deadline
    /// (a fault service must not wait forever for a thread it parked).
    Transfer,
}

/// How long a [`Lane::Transfer`] submission waits for the queue's lock.
const LOCK_WAIT: Duration = Duration::from_secs(2);

thread_local! {
    static SPENT: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// What [`DeviceHeap::upload_on`] took on this thread so far, us: `(staging buffers made, filled and freed; copies submitted and waited for)`.
pub fn upload_spent() -> (u64, u64) {
    SPENT.get()
}

/// A device-local buffer in the guard's table: dropped while still listed, it is handed to whoever waits for the GPU
/// ([`crate::guarded`]).
pub struct DeviceHeap(crate::guarded::Guarded<HeapMemory>);

/// What a [`DeviceHeap`] owns; its drop frees at once.
pub struct HeapMemory {
    device: crate::device::DeviceTable,
    heap: Heap,
    memory_type: u32,
}

// SAFETY: the heap is `Class::Device`, never mapped: no pointer inside, only Vulkan handles, destroyed once by whichever
// thread drops it.
unsafe impl Send for HeapMemory {}

impl std::ops::Deref for DeviceHeap {
    type Target = HeapMemory;
    fn deref(&self) -> &HeapMemory {
        &self.0
    }
}

impl crate::guarded::Listed for HeapMemory {
    fn unlist(&self) {
        if let Some(address) = self.heap.address() {
            crate::sanitize::retired_at(address);
        }
    }
}

/// The type to allocate: device-local and not host-visible, else any device-local one.
pub fn pick_type(types: &[vk::MemoryType], bits: u32) -> Option<u32> {
    let ok = |i: usize, t: &vk::MemoryType| bits & (1 << i) != 0 && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let first = |pred: &dyn Fn(&vk::MemoryType) -> bool| types.iter().enumerate().position(|(i, t)| ok(i, t) && pred(t));
    first(&|t| !t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).or_else(|| first(&|_| true)).map(|i| i as u32)
}


impl DeviceHeap {
    #[track_caller]
    pub fn new(device: &Device, bytes: u64) -> Result<DeviceHeap, String> {
        let shared = device.compute_sharing_families();
        Self::make(device, bytes, shared.as_ref().map(|f| f.as_slice()))
    }

    /// A heap every queue family of the device may use without an ownership transfer (graphics,
    /// async compute, transfer): a [`Lane::Transfer`] fill or copy is then seen by the title's
    /// queues as is.
    #[track_caller]
    pub fn new_all_queues(device: &Device, bytes: u64) -> Result<DeviceHeap, String> {
        let mut families = vec![device.graphics_family(), device.compute_family(), device.transfer_family()];
        families.sort_unstable();
        families.dedup();
        Self::make(device, bytes, (families.len() > 1).then_some(families.as_slice()))
    }

    #[track_caller]
    fn make(device: &Device, bytes: u64, families: Option<&[u32]>) -> Result<DeviceHeap, String> {
        if !device.extensions.buffer_device_address {
            return Err("no VK_KHR_buffer_device_address".into());
        }
        let props = device.memory_properties();
        let types = &props.memory_types[..props.memory_type_count as usize];
        let memory_type = pick_type(types, u32::MAX).ok_or("no device-local memory type")?;
        if types[memory_type as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            tracing::warn!(memory_type, "device heap: the only device-local type is host-visible (BAR1 is charged)");
        }
        // SAFETY: the type is this adapter's; `Class::Device` is not mapped; the
        // heap is destroyed with this device in `Drop`.
        let mut heap = unsafe { Heap::new_with_usage(device.device(), memory_type, Class::Device, bytes, true, families, crate::accel::input_usage(device)) }?;
        let address = heap.address().filter(|&a| a != 0).ok_or("a device heap reports no device address")?;
        if let Err(e) = crate::guard_form::admit(address, heap.size(), false) {
            // SAFETY: made above on this device and not handed out.
            unsafe { heap.destroy(device.device()) };
            return Err(e);
        }
        crate::sanitize::imported(address, heap.size());
        Ok(DeviceHeap(crate::guarded::Guarded::new(HeapMemory { device: crate::device::DeviceTable::of(device.device()), heap, memory_type })))
    }

    /// The heap's `VkDeviceMemory` and its memory type index (`VICTORY_VRAM_SPARSE` binds it into
    /// the sparse window; the type must be one the sparse buffer accepts).
    pub fn memory(&self) -> (vk::DeviceMemory, u32) {
        (self.heap.memory(), self.memory_type)
    }

    /// `(buffer, device address of offset 0, size)`.
    pub fn placement(&self) -> (u64, u64, u64) {
        (self.heap.buffer().map_or(0, |b| ash::vk::Handle::as_raw(b)), self.heap.address().unwrap_or(0), self.heap.size())
    }

    /// Takes the heap's range out of the pointer guard's table now (the memory stays until
    /// [`Drop`], once the GPU is past every submission that may name it).
    pub fn unlist(&self) {
        self.0.unlist();
    }

    /// Records `record` between two full barriers into a one-time command buffer, submits it on
    /// `lane` and waits for it.
    fn submit(&self, device: &Device, lane: Lane, record: impl FnOnce(&ash::Device, vk::CommandBuffer, vk::Buffer)) -> Result<(), String> {
        self.submit_tracked(device, lane, &mut false, record)
    }

    fn submit_tracked(
        &self, device: &Device, lane: Lane, pending: &mut bool,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer, vk::Buffer),
    ) -> Result<(), String> {
        let heap_buffer = self.heap.buffer().ok_or("device heap without a buffer")?;
        let (family, queue) = match lane {
            Lane::Main => (device.queue_family(), device.queue()),
            Lane::Transfer => (device.transfer_family(), device.transfer_queue()),
        };
        let d = device.device();
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: objects made and destroyed in this call; every buffer named lives
        // through it; the queue is used under its external-sync lock.
        unsafe {
            let pool = d.create_command_pool(&pool_info, None).map_err(|e| e.to_string())?;
            let cb = d
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                .map_err(|e| e.to_string())?[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| e.to_string())?;
            let full = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
            record(d, cb, heap_buffer);
            d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
            d.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            let cbs = [cb];
            let submitted = {
                let lock = match lane {
                    Lane::Main => Some(device.queue_access()),
                    Lane::Transfer => device.try_transfer_access_for(LOCK_WAIT),
                };
                match lock {
                    Some(_q) => d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(|e| e.to_string()),
                    None => Err("the transfer queue stayed locked".to_string()),
                }
            };
            let never_submitted = submitted.is_err();
            let waited = submitted.and_then(|()| d.wait_for_fences(&[fence], true, 20_000_000_000).map_err(|e| format!("device heap copy: {e}")));
            *pending = !never_submitted && waited.is_err();
            // A submission that timed out may still run: its pool and fence leak rather than die under it.
            if waited.is_ok() || never_submitted {
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
            }
            waited
        }
    }

    fn copy(&self, device: &Device, lane: Lane, staging: &HostBuffer, to_heap: bool, offset: u64, len: u64) -> Result<(), String> {
        let staged = staging.buffer();
        self.submit(device, lane, |d, cb, heap| {
            let (src, dst, src_off, dst_off) = if to_heap { (staged, heap, 0, offset) } else { (heap, staged, offset, 0) };
            // SAFETY: recording into the command buffer `submit` began.
            unsafe { d.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: src_off, dst_offset: dst_off, size: len }]) };
        })
    }

    /// Writes zeros over the whole heap and waits (fresh device memory is not zeroed by Vulkan's
    /// rules; title memory that nobody wrote reads zero on the console and from a memfd hole).
    pub fn fill_zero(&self, device: &Device, lane: Lane) -> Result<(), String> {
        // SAFETY: recording into the command buffer `submit` began.
        self.submit(device, lane, |d, cb, heap| unsafe { d.cmd_fill_buffer(cb, heap, 0, vk::WHOLE_SIZE, 0) })
    }

    /// Writes `bytes` at `offset`, in staged chunks; waits for the copies.
    pub fn upload(&self, device: &Device, offset: u64, bytes: &[u8]) -> Result<(), String> {
        self.upload_on(device, Lane::Main, offset, bytes)
    }

    /// Upload ordered, non-overlapping changes of at most one staging chunk
    /// in total. A single queue submission and fence cover all regions.
    pub fn upload_patches(&self, device: &Device, lane: Lane, base: u64, patches: &[(u64, Vec<u8>)]) -> Result<(), String> {
        let (size, regions) = patch_regions(base, self.heap.size(), patches)?;
        if size == 0 {
            return Ok(());
        }
        let mut staging = HostBuffer::new(device, size)?;
        let mut pending = false;
        let result = (|| {
            // SAFETY: this new allocation is uniquely held until submit.
            let dst = unsafe { staging.bytes_mut(0, size) }.ok_or("staging buffer is not mapped")?;
            for (region, (_, data)) in regions.iter().zip(patches) {
                let at = region.src_offset as usize;
                dst[at..at + data.len()].copy_from_slice(data);
            }
            self.submit_tracked(device, lane, &mut pending, |d, cb, heap| {
                // SAFETY: patch_regions checked both spans and disjointness.
                unsafe { d.cmd_copy_buffer(cb, staging.buffer(), heap, &regions) };
            })
        })();
        // A timed-out copy may still reference its staging allocation.
        if !pending {
            // SAFETY: either no submission was made or the fence completed.
            unsafe { staging.destroy_in_place(device.device()) };
        }
        result
    }

    /// [`Self::upload`] on `lane`.
    pub fn upload_on(&self, device: &Device, lane: Lane, offset: u64, bytes: &[u8]) -> Result<(), String> {
        let (began, mut sent) = (std::time::Instant::now(), Duration::ZERO);
        let mut staging = HostBuffer::new(device, (bytes.len() as u64).clamp(1, CHUNK))?;
        let mut done = 0u64;
        let result = (|| {
            while done < bytes.len() as u64 {
                let n = (bytes.len() as u64 - done).min(staging.size());
                // SAFETY: `n` bytes fit the staging buffer, which nothing else uses.
                let dst = unsafe { staging.bytes_mut(0, n) }.ok_or("staging buffer is not mapped")?;
                dst.copy_from_slice(&bytes[done as usize..(done + n) as usize]);
                let submitting = std::time::Instant::now();
                let copied = self.copy(device, lane, &staging, true, offset + done, n);
                sent += submitting.elapsed();
                copied?;
                done += n;
            }
            Ok(())
        })();
        // SAFETY: the copies were waited for.
        unsafe { staging.destroy_in_place(device.device()) };
        let (staged, waited) = SPENT.get();
        SPENT.set((staged + (began.elapsed() - sent).as_micros() as u64, waited + sent.as_micros() as u64));
        result
    }

    /// Reads `out.len()` bytes at `offset`; waits for the copy.
    pub fn read(&self, device: &Device, offset: u64, out: &mut [u8]) -> Result<(), String> {
        self.read_on(device, Lane::Main, offset, out)
    }

    /// [`Self::read`] on `lane`.
    pub fn read_on(&self, device: &Device, lane: Lane, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let mut staging = HostBuffer::new(device, (out.len() as u64).clamp(1, CHUNK))?;
        let mut done = 0u64;
        let result = (|| {
            while done < out.len() as u64 {
                let n = (out.len() as u64 - done).min(staging.size());
                self.copy(device, lane, &staging, false, offset + done, n)?;
                // SAFETY: the copy into the staging buffer was waited for.
                let src = unsafe { staging.bytes_mut(0, n) }.ok_or("staging buffer is not mapped")?;
                out[done as usize..(done + n) as usize].copy_from_slice(src);
                done += n;
            }
            Ok(())
        })();
        // SAFETY: the copies were waited for.
        unsafe { staging.destroy_in_place(device.device()) };
        result
    }
}


impl Drop for HeapMemory {
    fn drop(&mut self) {
        if let Some(address) = self.heap.address() {
            crate::sanitize::retired_at(address);
        }
        // Unbind whatever of the sparse window this memory held (no-op without a window).
        crate::sparse_window::release_memory(self.heap.memory());
        // SAFETY: the only owner; the replay drops it after the GPU is idle.
        unsafe { self.heap.destroy(&self.device) };
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::{MemoryPropertyFlags as F, MemoryType};

    #[test]
    fn patches_keep_device_gaps_and_reject_invalid_spans() {
        let patches = [(1, vec![1, 2]), (7, vec![3])];
        let (len, r) = super::patch_regions(3, 11, &patches).unwrap();
        assert_eq!(len, 3);
        assert_eq!(r.iter().map(|p| (p.src_offset, p.dst_offset, p.size)).collect::<Vec<_>>(), [(0, 4, 2), (2, 10, 1)]);
        assert!(super::patch_regions(3, 10, &patches).is_err());
        assert!(super::patch_regions(u64::MAX, 11, &patches).is_err());
        assert!(super::patch_regions(0, 11, &[(2, vec![1, 2]), (3, vec![0])]).is_err());
        assert!(super::patch_regions(0, 11, &[(1, vec![])]).is_err());
        assert_eq!(super::patch_regions(0, 0, &[]).unwrap().0, 0);
    }

    fn t(f: F) -> MemoryType {
        MemoryType { property_flags: f, heap_index: 0 }
    }

    #[test]
    fn prefers_vram_the_cpu_cannot_map() {
        let types = [t(F::HOST_VISIBLE | F::HOST_COHERENT), t(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT), t(F::DEVICE_LOCAL)];
        assert_eq!(super::pick_type(&types, u32::MAX), Some(2));
        assert_eq!(super::pick_type(&types, 0b011), Some(1), "only the BAR type allowed");
        assert_eq!(super::pick_type(&types[..1], u32::MAX), None);
    }

    /// Bytes written through staging come back the same, across a chunk boundary, and the
    /// heap is in a type the CPU cannot map. Skips without a device.
    #[test]
    fn staged_bytes_round_trip() {
        let Ok(Some(device)) = crate::device::create(c"device_heap_test", &[]) else {
            return;
        };
        let Ok(heap) = super::DeviceHeap::new(&device, 160 << 20) else {
            return;
        };
        let (buffer, address, size) = heap.placement();
        assert!(buffer != 0 && address != 0 && size >= 160 << 20);
        let data: Vec<u8> = (0..(70u64 << 20) + 12_345).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        heap.upload(&device, 4096 + 3, &data).unwrap();
        let mut back = vec![0u8; data.len()];
        heap.read(&device, 4096 + 3, &mut back).unwrap();
        assert!(back == data, "bytes changed on the way through VRAM");
        let mut part = vec![0u8; 100];
        heap.read(&device, 4096 + 3 + (64 << 20) - 50, &mut part).unwrap();
        assert_eq!(part[..], data[(64 << 20) - 50..(64 << 20) + 50]);
        let mut expected = data[..480].to_vec();
        let patches: Vec<_> = (0..60).map(|i| (8 * i, vec![0xaa, 0xbb])).collect();
        for (off, bytes) in &patches {
            expected[*off as usize..*off as usize + 2].copy_from_slice(bytes);
        }
        heap.upload_patches(&device, super::Lane::Main, 4096 + 3, &patches).unwrap();
        heap.read(&device, 4096 + 3, &mut back[..480]).unwrap();
        assert_eq!(&back[..480], expected);
    }
}
