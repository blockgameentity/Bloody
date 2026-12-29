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

/// Whether `VICTORY_VRAM_COMPACT_4K` is enabled by an env value (default OFF;
/// accepts `1|on|true`, trimmed and ASCII case-insensitive).
pub fn parse_compact_4k(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Whether `VICTORY_VRAM_COMPACT_4K=1` is active for this process (default OFF).
pub fn compact_4k() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_compact_4k(std::env::var("VICTORY_VRAM_COMPACT_4K").ok().as_deref());
        if on {
            tracing::info!(
                "VRAM compact 4K mode enabled (VICTORY_VRAM_COMPACT_4K=1): compact slabs, \
                 oldest-first block packing, dead/covered target reclaim, static BLAS compaction"
            );
        }
        on
    })
}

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

/// Reference 6 GiB discrete-GPU VRAM budget (GTX 1060 6 GB target).
pub const BUDGET_6GIB: u64 = 6 << 30;

impl Place {
    fn index(self) -> usize {
        self as usize
    }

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

#[derive(Default)]
struct Tracker {
    live: Live,
    live_total: [u64; 3],
    peak_total: [u64; 3],
    live_owner: BTreeMap<(Place, &'static str), u64>,
    peak_owner: BTreeMap<(Place, &'static str), u64>,
}

impl Tracker {
    fn insert(&mut self, key: (u64, u64), entry: Entry) {
        if let Some(prev) = self.live.insert(key, entry) {
            self.sub_totals(prev);
        }
        let p = entry.place.index();
        self.live_total[p] = self.live_total[p].saturating_add(entry.bytes);
        if self.live_total[p] > self.peak_total[p] {
            self.peak_total[p] = self.live_total[p];
        }
        let cur = self.live_owner.entry((entry.place, entry.owner)).or_default();
        *cur = cur.saturating_add(entry.bytes);
        let peak = self.peak_owner.entry((entry.place, entry.owner)).or_default();
        if *cur > *peak {
            *peak = *cur;
        }
    }

    fn remove(&mut self, key: (u64, u64)) {
        if let Some(prev) = self.live.remove(&key) {
            self.sub_totals(prev);
        }
    }

    fn sub_totals(&mut self, prev: Entry) {
        let p = prev.place.index();
        self.live_total[p] = self.live_total[p].saturating_sub(prev.bytes);
        if let Some(cur) = self.live_owner.get_mut(&(prev.place, prev.owner)) {
            *cur = cur.saturating_sub(prev.bytes);
        }
    }
}

static LIVE: Mutex<Option<Tracker>> = Mutex::new(None);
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
    if let Some(tracker) = LIVE.lock().as_mut() {
        tracker.remove(key);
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

fn peak_fields_of(tracker: &Tracker) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    for place in [Place::Vram, Place::Host, Place::Import] {
        let peak = tracker.peak_total[place.index()];
        if peak > 0 {
            out.push((format!("{}.peak_total.bytes", place.prefix()), peak));
        }
    }
    let mut vram_owner_peaks: BTreeMap<String, u64> = BTreeMap::new();
    for (&(place, owner), &peak) in &tracker.peak_owner {
        if place == Place::Vram && peak > 0 {
            let e = vram_owner_peaks.entry(owner_name(owner)).or_default();
            *e = (*e).max(peak);
        }
    }
    for (name, peak) in vram_owner_peaks {
        out.push((format!("vram_alloc.{name}.peak_bytes"), peak));
    }
    out.push(("vram_alloc.over_6gib_bytes".to_owned(), tracker.live_total[Place::Vram.index()].saturating_sub(BUDGET_6GIB)));
    out.push(("compact_4k.on".to_owned(), u64::from(compact_4k())));
    out
}

/// `vram_alloc.<owner>.{bytes,n,peak_bytes}`, `vk_host.*`, `vk_import.*`, each with a `total` and `peak_total`.
pub fn fields() -> Vec<(String, u64)> {
    LIVE.lock()
        .as_ref()
        .map(|tracker| {
            let mut out = fields_of(&tracker.live);
            out.extend(peak_fields_of(tracker));
            out
        })
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "vram_ledger_tests.rs"]
mod tests;
