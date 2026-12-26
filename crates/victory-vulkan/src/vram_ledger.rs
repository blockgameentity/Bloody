//! Who holds the device memory: bytes and allocations of every live `vkAllocateMemory`, by owner.
//!
//! Until 2026-12-26 the counters named image blocks, dedicated images, tiles and shadows, and 1.3 GiB
//! of the driver's VRAM figure had no owner. Every allocation outside the device gates goes through
//! [`Ledger`] now (`tests::no_allocation_goes_around_the_ledger` reads the sources), so what is left
//! between [`fields`]' total and the driver's figure is the driver's own: pipeline code, its scratch,
//! page tables.
//!
//! An owner is the source file that asked: `#[track_caller]` runs through `Heap`, `Device::heap`,
//! `HostBuffer`, `DeviceHeap` and `Mirror`, so a new user of those has a name without giving one.

use std::collections::{BTreeMap, HashMap};
use std::panic::Location;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use ash::VkResult;
use ash::vk::{self, Handle as _};
use parking_lot::Mutex;

/// Where the bytes of an allocation are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
    /// A device-local heap: VRAM (`vram_alloc.*`).
    Vram,
    /// Another heap: host memory the driver allocated (`vk_host.*`).
    Host,
    /// Host pages that exist without Vulkan (`vk_import.*`): never to be added to the others.
    Import,
}

impl Place {
    fn prefix(self) -> &'static str {
        match self {
            Place::Vram => "vram_alloc",
            Place::Host => "vk_host",
            Place::Import => "vk_import",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    owner: &'static str,
    place: Place,
    bytes: u64,
}

/// Live allocations by `(device, memory)`.
type Live = HashMap<(u64, u64), Entry>;

static LIVE: Mutex<Option<Live>> = Mutex::new(None);
/// One bit a memory type: its heap is device-local.
static LOCAL_TYPES: AtomicU32 = AtomicU32::new(0);

fn local_types(props: &vk::PhysicalDeviceMemoryProperties) -> u32 {
    let types = &props.memory_types[..props.memory_type_count as usize];
    types.iter().enumerate().fold(0, |bits, (i, ty)| {
        let heap = props.memory_heaps[ty.heap_index as usize];
        bits | u32::from(heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)) << i
    })
}

/// Learns which memory types are VRAM: once a device exists, before it allocates.
pub(crate) fn init(props: &vk::PhysicalDeviceMemoryProperties) {
    LOCAL_TYPES.store(local_types(props), Relaxed);
}

fn place_of(local: u32, memory_type: u32) -> Place {
    if local.checked_shr(memory_type).unwrap_or(0) & 1 != 0 { Place::Vram } else { Place::Host }
}

fn note(key: (u64, u64), entry: Entry) {
    LIVE.lock().get_or_insert_default().insert(key, entry);
}

fn forget(key: (u64, u64)) {
    if let Some(live) = LIVE.lock().as_mut() {
        live.remove(&key);
    }
}

/// `vkAllocateMemory` and `vkFreeMemory`, counted.
pub trait Ledger {
    /// `vkAllocateMemory`, owned by the calling source file.
    ///
    /// # Safety
    /// As `vkAllocateMemory`; the memory must go back through [`Ledger::free_counted`].
    #[track_caller]
    unsafe fn allocate_counted(&self, info: &vk::MemoryAllocateInfo<'_>) -> VkResult<vk::DeviceMemory>;

    /// [`Ledger::allocate_counted`] under a name of its own, for a file with several kinds.
    ///
    /// # Safety
    /// As [`Ledger::allocate_counted`].
    unsafe fn allocate_named(&self, info: &vk::MemoryAllocateInfo<'_>, owner: &'static str) -> VkResult<vk::DeviceMemory>;

    /// [`Ledger::allocate_counted`] of an import of host pages.
    ///
    /// # Safety
    /// As [`Ledger::allocate_counted`].
    #[track_caller]
    unsafe fn import_counted(&self, info: &vk::MemoryAllocateInfo<'_>) -> VkResult<vk::DeviceMemory>;

    /// `vkFreeMemory`.
    ///
    /// # Safety
    /// As `vkFreeMemory`.
    unsafe fn free_counted(&self, memory: vk::DeviceMemory);
}

impl Ledger for ash::Device {
    #[track_caller]
    unsafe fn allocate_counted(&self, info: &vk::MemoryAllocateInfo<'_>) -> VkResult<vk::DeviceMemory> {
        // SAFETY: the caller upholds `vkAllocateMemory`'s rules.
        unsafe { self.allocate_named(info, Location::caller().file()) }
    }

    unsafe fn allocate_named(&self, info: &vk::MemoryAllocateInfo<'_>, owner: &'static str) -> VkResult<vk::DeviceMemory> {
        // SAFETY: as above.
        let memory = unsafe { self.allocate_memory(info, None) }?;
        let place = place_of(LOCAL_TYPES.load(Relaxed), info.memory_type_index);
        note((self.handle().as_raw(), memory.as_raw()), Entry { owner, place, bytes: info.allocation_size });
        Ok(memory)
    }

    #[track_caller]
    unsafe fn import_counted(&self, info: &vk::MemoryAllocateInfo<'_>) -> VkResult<vk::DeviceMemory> {
        let owner = Location::caller().file();
        // SAFETY: as above.
        let memory = unsafe { self.allocate_memory(info, None) }?;
        note((self.handle().as_raw(), memory.as_raw()), Entry { owner, place: Place::Import, bytes: info.allocation_size });
        Ok(memory)
    }

    unsafe fn free_counted(&self, memory: vk::DeviceMemory) {
        // Before the free: after it another thread may be given the same handle.
        forget((self.handle().as_raw(), memory.as_raw()));
        // SAFETY: the caller upholds `vkFreeMemory`'s rules.
        unsafe { self.free_memory(memory, None) };
    }
}

/// Counts a swapchain's images, which the driver allocates: their texels at four bytes each, an
/// estimate (no call reports the size).
pub(crate) fn swapchain_made(device: &ash::Device, handle: vk::SwapchainKHR, images: usize, extent: vk::Extent2D) {
    let bytes = images as u64 * u64::from(extent.width) * u64::from(extent.height) * 4;
    note((device.handle().as_raw(), handle.as_raw()), Entry { owner: "swapchain_estimate", place: Place::Vram, bytes });
}

pub(crate) fn swapchain_gone(device: &ash::Device, handle: vk::SwapchainKHR) {
    forget((device.handle().as_raw(), handle.as_raw()));
}

/// The counter name of an owner: a source path without what every path shares, or the name as given.
fn owner_name(owner: &str) -> String {
    let path = owner.rsplit_once("src/").map_or(owner, |(_, tail)| tail);
    let path = path.strip_suffix(".rs").unwrap_or(path);
    path.strip_suffix("/mod").unwrap_or(path).replace(['/', '.'], "_")
}

fn fields_of(live: &Live) -> Vec<(String, u64)> {
    let mut by: BTreeMap<(Place, String), (u64, u64)> = BTreeMap::new();
    for e in live.values() {
        for name in [owner_name(e.owner), "total".to_owned()] {
            let sum = by.entry((e.place, name)).or_default();
            sum.0 += e.bytes;
            sum.1 += 1;
        }
    }
    by.into_iter()
        .flat_map(|((place, name), (bytes, n))| {
            let p = place.prefix();
            [(format!("{p}.{name}.bytes"), bytes), (format!("{p}.{name}.n"), n)]
        })
        .collect()
}

/// `vram_alloc.<owner>.{bytes,n}`, `vk_host.*` and `vk_import.*`, each with a `total`.
pub fn fields() -> Vec<(String, u64)> {
    LIVE.lock().as_ref().map(fields_of).unwrap_or_default()
}

#[cfg(test)]
#[path = "vram_ledger_tests.rs"]
mod tests;
