//! TLSF/buddy Vulkan memory sub-allocator backed by `gpu-allocator`.
//!
//! Sub-allocates `VkDeviceMemory` blocks with built-in alignment, memory-type
//! selection, persistent CPU mapping, and live VRAM usage reporting — ready for
//! 3D textures, render targets, and dynamic buffers without exhausting the
//! driver's `maxMemoryAllocationCount`.

use ash::vk;
use ash::vk::Handle as _;
use ash_038::vk::Handle as _;
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use gpu_allocator::{AllocatorDebugSettings, MemoryLocation};
use parking_lot::Mutex;

use crate::device::Device;

/// Thread-safe Vulkan memory sub-allocator for a [`Device`].
pub struct GpuAllocator {
    inner: Mutex<Allocator>,
}

/// One sub-allocated block returned by [`GpuAllocator::allocate`].
pub struct SubAllocation {
    raw: Allocation,
}

impl SubAllocation {
    /// The underlying `VkDeviceMemory` handle in the workspace's `ash::vk` type.
    pub fn memory(&self) -> vk::DeviceMemory {
        vk::DeviceMemory::from_raw(unsafe { self.raw.memory() }.as_raw())
    }

    /// Byte offset inside [`Self::memory`].
    pub fn offset(&self) -> u64 {
        self.raw.offset()
    }

    /// Size in bytes of this sub-allocation.
    pub fn size(&self) -> u64 {
        self.raw.size()
    }

    /// Persistent CPU mapping when allocated in host-visible memory.
    pub fn mapped_ptr(&self) -> Option<std::ptr::NonNull<std::ffi::c_void>> {
        self.raw.mapped_ptr()
    }
}

impl GpuAllocator {
    /// Creates a `gpu-allocator` instance bound to `device`.
    pub fn new(device: &Device, buffer_device_address: bool) -> Result<Self, String> {
        let entry = unsafe { ash_038::Entry::load() }
            .map_err(|e| format!("gpu-allocator Vulkan loader: {e}"))?;
        let raw_instance = ash_038::vk::Instance::from_raw(device.instance().handle().as_raw());
        let raw_physical = ash_038::vk::PhysicalDevice::from_raw(device.physical().as_raw());
        let raw_device = ash_038::vk::Device::from_raw(device.device().handle().as_raw());
        // SAFETY: the raw handles come from `device`, which outlives this allocator.
        let instance = unsafe { ash_038::Instance::load(entry.static_fn(), raw_instance) };
        let dev = unsafe { ash_038::Device::load(instance.fp_v1_0(), raw_device) };
        let desc = AllocatorCreateDesc {
            instance,
            device: dev,
            physical_device: raw_physical,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address,
            allocation_sizes: Default::default(),
        };
        let allocator = Allocator::new(&desc)
            .map_err(|e| format!("gpu-allocator init failed: {e}"))?;
        Ok(Self {
            inner: Mutex::new(allocator),
        })
    }

    /// Sub-allocates device memory matching `requirements` and `location`.
    pub fn allocate(
        &self,
        name: &str,
        requirements: vk::MemoryRequirements,
        location: MemoryLocation,
        linear: bool,
    ) -> Result<SubAllocation, String> {
        let req = ash_038::vk::MemoryRequirements {
            size: requirements.size,
            alignment: requirements.alignment,
            memory_type_bits: requirements.memory_type_bits,
        };
        let desc = AllocationCreateDesc {
            name,
            requirements: req,
            location,
            linear,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        };
        let raw = self
            .inner
            .lock()
            .allocate(&desc)
            .map_err(|e| format!("gpu-allocator allocate({name}): {e}"))?;
        Ok(SubAllocation { raw })
    }

    /// Returns a sub-allocation back to its TLSF block.
    pub fn free(&self, allocation: SubAllocation) -> Result<(), String> {
        self.inner
            .lock()
            .free(allocation.raw)
            .map_err(|e| format!("gpu-allocator free: {e}"))
    }

    /// Snapshot of currently allocated bytes and active sub-allocations.
    pub fn stats(&self) -> (u64, usize) {
        let report = self.inner.lock().generate_report();
        (report.total_allocated_bytes, report.allocations.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_and_frees_suballocated_blocks() {
        let Ok(Some(device)) = crate::device::create(c"victory-allocator-test", &[]) else {
            return;
        };
        let alloc = GpuAllocator::new(&device, true).expect("allocator init");
        let req = vk::MemoryRequirements {
            size: 64 * 1024,
            alignment: 256,
            memory_type_bits: u32::MAX,
        };
        let gpu_block = alloc
            .allocate("test-gpu", req, MemoryLocation::GpuOnly, true)
            .expect("gpu alloc");
        let cpu_block = alloc
            .allocate("test-cpu", req, MemoryLocation::CpuToGpu, true)
            .expect("cpu alloc");
        assert!(cpu_block.mapped_ptr().is_some());
        assert_ne!(gpu_block.memory(), vk::DeviceMemory::null());
        let (bytes, count) = alloc.stats();
        assert!(bytes >= 128 * 1024, "bytes={bytes}");
        assert_eq!(count, 2);
        alloc.free(cpu_block).expect("free cpu");
        alloc.free(gpu_block).expect("free gpu");
        assert_eq!(alloc.stats().1, 0);
    }
}
