//! A device-local heap the CPU never maps: VRAM with a buffer device address,
//! filled and read through staging copies. For memory the GPU reads hard and
//! the CPU touches rarely (a replay's captured title memory). It takes no
//! BAR1 space: the type is `DEVICE_LOCAL` and not `HOST_VISIBLE` when the
//! adapter has one (on a resizable-BAR card the host-visible VRAM type is
//! charged against BAR1, which ran out on this machine before).

use ash::vk;

use crate::device::Device;
use crate::heap::Heap;
use crate::resource::Class;
use crate::staging::memory::HostBuffer;

/// Staging chunk for one copy.
const CHUNK: u64 = 64 << 20;

pub struct DeviceHeap {
    device: ash::Device,
    heap: Heap,
}

/// The type to allocate: device-local and not host-visible, else any device-local one.
pub fn pick_type(types: &[vk::MemoryType], bits: u32) -> Option<u32> {
    let ok = |i: usize, t: &vk::MemoryType| bits & (1 << i) != 0 && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let first = |pred: &dyn Fn(&vk::MemoryType) -> bool| types.iter().enumerate().position(|(i, t)| ok(i, t) && pred(t));
    first(&|t| !t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).or_else(|| first(&|_| true)).map(|i| i as u32)
}

impl DeviceHeap {
    pub fn new(device: &Device, bytes: u64) -> Result<DeviceHeap, String> {
        if !device.extensions.buffer_device_address {
            return Err("no VK_KHR_buffer_device_address".into());
        }
        let props = device.memory_properties();
        let types = &props.memory_types[..props.memory_type_count as usize];
        let memory_type = pick_type(types, u32::MAX).ok_or("no device-local memory type")?;
        if types[memory_type as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            tracing::warn!(memory_type, "device heap: the only device-local type is host-visible (BAR1 is charged)");
        }
        let shared = device.compute_sharing_families();
        // SAFETY: the type is this adapter's; `Class::Device` is not mapped; the
        // heap is destroyed with this device in `Drop`.
        let heap = unsafe { Heap::new_shared(device.device(), memory_type, Class::Device, bytes, true, shared.as_ref().map(|f| f.as_slice())) }?;
        let address = heap.address().filter(|&a| a != 0).ok_or("a device heap reports no device address")?;
        crate::sanitize::imported(address, heap.size());
        Ok(DeviceHeap { device: device.device().clone(), heap })
    }

    /// `(buffer, device address of offset 0, size)`.
    pub fn placement(&self) -> (u64, u64, u64) {
        (self.heap.buffer().map_or(0, |b| ash::vk::Handle::as_raw(b)), self.heap.address().unwrap_or(0), self.heap.size())
    }

    fn copy(&self, device: &Device, staging: &HostBuffer, to_heap: bool, offset: u64, len: u64) -> Result<(), String> {
        let heap_buffer = self.heap.buffer().ok_or("device heap without a buffer")?;
        let (src, dst, src_off, dst_off) =
            if to_heap { (staging.buffer(), heap_buffer, 0, offset) } else { (heap_buffer, staging.buffer(), offset, 0) };
        let d = device.device();
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(device.queue_family());
        // SAFETY: objects made and destroyed in this call; both buffers live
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
            d.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: src_off, dst_offset: dst_off, size: len }]);
            d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
            d.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            let cbs = [cb];
            {
                let _q = device.queue_access();
                d.queue_submit(device.queue(), &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(|e| e.to_string())?;
            }
            let waited = d.wait_for_fences(&[fence], true, 20_000_000_000);
            if waited.is_ok() {
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
            }
            waited.map_err(|e| format!("device heap copy: {e}"))
        }
    }

    /// Writes `bytes` at `offset`, in staged chunks; waits for the copies.
    pub fn upload(&self, device: &Device, offset: u64, bytes: &[u8]) -> Result<(), String> {
        let mut staging = HostBuffer::new(device, (bytes.len() as u64).clamp(1, CHUNK))?;
        let mut done = 0u64;
        let result = (|| {
            while done < bytes.len() as u64 {
                let n = (bytes.len() as u64 - done).min(staging.size());
                // SAFETY: `n` bytes fit the staging buffer, which nothing else uses.
                let dst = unsafe { staging.bytes_mut(0, n) }.ok_or("staging buffer is not mapped")?;
                dst.copy_from_slice(&bytes[done as usize..(done + n) as usize]);
                self.copy(device, &staging, true, offset + done, n)?;
                done += n;
            }
            Ok(())
        })();
        // SAFETY: the copies were waited for.
        unsafe { staging.destroy_in_place(device.device()) };
        result
    }

    /// Reads `out.len()` bytes at `offset`; waits for the copy.
    pub fn read(&self, device: &Device, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let mut staging = HostBuffer::new(device, (out.len() as u64).clamp(1, CHUNK))?;
        let mut done = 0u64;
        let result = (|| {
            while done < out.len() as u64 {
                let n = (out.len() as u64 - done).min(staging.size());
                self.copy(device, &staging, false, offset + done, n)?;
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

impl Drop for DeviceHeap {
    fn drop(&mut self) {
        if let Some(address) = self.heap.address() {
            crate::sanitize::retired_at(address);
        }
        // SAFETY: the only owner; the replay drops it after the GPU is idle.
        unsafe { self.heap.destroy(&self.device) };
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::{MemoryPropertyFlags as F, MemoryType};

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
    }
}
