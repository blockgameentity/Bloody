//! Persistent structure storage and submission-local scratch / upload ranges.
//! A range returns to its slab only when the last submission or TLAS using it retires.
use ash::vk;
use parking_lot::Mutex;
use std::sync::Arc;
use victory_vulkan::{device::Device, suballoc::Suballoc};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Structure,
    Temporary,
    Upload,
}

struct Slab {
    device: &'static Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
    host: Option<usize>,
    allocator: Mutex<Suballoc>,
    kind: Kind,
}

impl Drop for Slab {
    fn drop(&mut self) {
        let d = self.device.device();
        // SAFETY: all ranges and their GPU users retired, or construction failed.
        unsafe {
            if self.host.is_some() {
                d.unmap_memory(self.memory);
            }
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

impl Slab {
    fn new(device: &'static Device, size: u64, kind: Kind) -> Option<Arc<Self>> {
        use vk::BufferUsageFlags as U;
        let usage = U::SHADER_DEVICE_ADDRESS
            | match kind {
                Kind::Structure => U::ACCELERATION_STRUCTURE_STORAGE_KHR,
                _ => U::STORAGE_BUFFER | U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            };
        let d = device.device();
        let info = vk::BufferCreateInfo::default().usage(usage).size(size);
        // SAFETY: single graphics queue. The partially built slab owns each
        // successful allocation and frees it on every error path.
        unsafe {
            let buffer = d.create_buffer(&info, None).ok()?;
            let mut slab = Self {
                device,
                buffer,
                memory: vk::DeviceMemory::null(),
                address: 0,
                host: None,
                allocator: Mutex::new(Suballoc::new(size)),
                kind,
            };
            let req = d.get_buffer_memory_requirements(buffer);
            let props = device.memory_properties();
            let types = &props.memory_types[..props.memory_type_count as usize];
            let ty = if kind == Kind::Upload {
                victory_vulkan::resource::memory_type(
                    req.memory_type_bits,
                    types,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
            } else {
                victory_vulkan::device_heap::pick_type(types, req.memory_type_bits)
            }?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty);
            alloc.p_next = std::ptr::from_mut(&mut flags).cast();
            slab.memory = d.allocate_memory(&alloc, None).ok()?;
            d.bind_buffer_memory(buffer, slab.memory, 0).ok()?;
            if kind == Kind::Upload {
                slab.host = Some(d.map_memory(slab.memory, 0, size, vk::MemoryMapFlags::empty()).ok()? as usize);
            }
            slab.address = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            (slab.address != 0).then(|| Arc::new(slab))
        }
    }
}

pub(super) struct Range {
    slab: Arc<Slab>,
    pub offset: u64,
    pub size: u64,
}

impl Range {
    pub fn address(&self) -> u64 {
        self.slab.address + self.offset
    }
    pub fn buffer(&self) -> vk::Buffer {
        self.slab.buffer
    }
    pub fn write(&mut self, data: &[u8]) -> Option<()> {
        if data.len() as u64 > self.size {
            return None;
        }
        let dst = (self.slab.host? as *mut u8).wrapping_add(self.offset as usize);
        // SAFETY: exclusively allocated coherent bytes before submission.
        unsafe { dst.copy_from_nonoverlapping(data.as_ptr(), data.len()) };
        Some(())
    }
}
impl Drop for Range {
    fn drop(&mut self) {
        let freed = self.slab.allocator.lock().free(self.offset, self.size);
        debug_assert!(freed);
    }
}

#[derive(Default)]
pub(super) struct Pool(Vec<Arc<Slab>>);

impl Pool {
    pub fn take(&mut self, d: &'static Device, kind: Kind, size: u64, align: u64) -> Option<Range> {
        if size == 0 || !align.is_power_of_two() {
            return None;
        }
        let size = size.checked_next_multiple_of(align)?;
        let reserve = |s: &Arc<Slab>| {
            if s.kind != kind || !s.address.is_multiple_of(align) {
                return None;
            }
            let offset = s.allocator.lock().allocate(size, align)?;
            Some(Range {
                slab: s.clone(),
                offset,
                size,
            })
        };
        if let Some(r) = self.0.iter().find_map(reserve) {
            return Some(r);
        }
        let granularity = if kind == Kind::Upload { 64 << 10 } else { super::SLAB };
        let slab = Slab::new(d, size.checked_next_multiple_of(granularity)?, kind)?;
        let range = reserve(&slab)?;
        self.0.push(slab);
        Some(range)
    }

    /// Keep a single idle slab per class to avoid allocation churn.
    pub fn trim(&mut self) {
        let mut idle = [false; 3];
        self.0.retain(|s| {
            if Arc::strong_count(s) > 1 {
                return true;
            }
            let cached = &mut idle[s.kind as usize];
            s.allocator.lock().capacity() <= super::SLAB && !std::mem::replace(cached, true)
        });
    }
}
