//! Persistent structure storage and submission-local scratch / upload ranges.
//! A range returns to its slab only when the last submission or TLAS using it retires.
use ash::vk;
use parking_lot::Mutex;
use std::sync::Arc;
use victory_vulkan::{device::Device, suballoc::Suballoc, vram_ledger::Ledger as _};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Structure,
    Temporary,
    Upload,
    /// The named cells (`cells`): read by shaders, written by the queue.
    Cells,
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
            d.free_counted(self.memory);
        }
    }
}

impl Slab {
    fn new(device: &'static Device, size: u64, kind: Kind) -> Option<Arc<Self>> {
        use vk::BufferUsageFlags as U;
        let usage = U::SHADER_DEVICE_ADDRESS
            | match kind {
                Kind::Structure => U::ACCELERATION_STRUCTURE_STORAGE_KHR,
                Kind::Cells => U::TRANSFER_DST,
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
            let ty = if matches!(kind, Kind::Upload | Kind::Cells) {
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
            slab.memory = d.allocate_counted(&alloc).ok()?;
            d.bind_buffer_memory(buffer, slab.memory, 0).ok()?;
            if matches!(kind, Kind::Upload | Kind::Cells) {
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
impl super::tally::Block for Range {
    fn write(&mut self, data: &[u8]) -> Option<()> {
        Range::write(self, data)
    }
    fn read(&self, out: &mut [u8]) -> Option<()> {
        if out.len() as u64 > self.size {
            return None;
        }
        let src = (self.slab.host? as *const u8).wrapping_add(self.offset as usize);
        // SAFETY: mapped coherent bytes of this range; the caller asks once the
        // card has passed the submission that wrote them.
        unsafe { src.copy_to_nonoverlapping(out.as_mut_ptr(), out.len()) };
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
pub(super) struct Pool {
    slabs: Vec<Arc<Slab>>,
    /// Why the last range that was not given was not.
    pub refused: Option<&'static str>,
}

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
        if let Some(r) = self.slabs.iter().find_map(reserve) {
            return Some(r);
        }
        let granularity = if matches!(kind, Kind::Upload | Kind::Cells) { 64 << 10 } else { super::SLAB };
        let bytes = size.checked_next_multiple_of(granularity)?;
        let held: u64 = self.slabs.iter().map(|s| s.allocator.lock().capacity()).sum();
        if !admits(held, bytes, budget()) {
            self.refused = Some("over budget");
            crate::dxr_host::count(crate::dxr_host::C::OverBudget, 1);
            return None;
        }
        let Some(slab) = Slab::new(d, bytes, kind) else {
            self.refused = Some("no device memory");
            crate::dxr_host::count(crate::dxr_host::C::AllocFailed, 1);
            return None;
        };
        let range = reserve(&slab)?;
        self.slabs.push(slab);
        Some(range)
    }

    /// Keep a single idle slab per class to avoid allocation churn.
    pub fn trim(&mut self) {
        let mut idle = [false; 4];
        self.slabs.retain(|s| {
            if Arc::strong_count(s) > 1 {
                return true;
            }
            let cached = &mut idle[s.kind as usize];
            s.allocator.lock().capacity() <= super::SLAB && !std::mem::replace(cached, true)
        });
    }
}

/// Device memory the host structures, their scratch and their inputs may hold
/// together (`VICTORY_HOST_RT_BUDGET_MIB`, default 1536; the 64 KiB of named
/// cells are beside it). Past it a structure is not made: its cell reads 0, a
/// miss, and `dxr.over_budget` counts.
fn budget() -> u64 {
    static MIB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIB.get_or_init(|| parse_budget(std::env::var("VICTORY_HOST_RT_BUDGET_MIB").ok().as_deref()))
}

fn parse_budget(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1536).saturating_mul(1 << 20)
}

fn admits(held: u64, add: u64, budget: u64) -> bool {
    held.checked_add(add).is_some_and(|total| total <= budget)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slab_past_the_budget_is_refused() {
        let budget = parse_budget(Some("8"));
        assert_eq!(budget, 8 << 20);
        assert!(admits(0, super::super::SLAB, budget));
        assert!(admits(4 << 20, 4 << 20, budget));
        assert!(!admits(4 << 20, (4 << 20) + 1, budget));
        assert!(!admits(u64::MAX, 1, budget));
        assert_eq!(parse_budget(None), 1536 << 20);
        assert_eq!(parse_budget(Some("junk")), 1536 << 20);
    }
}
