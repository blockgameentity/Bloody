//! `VICTORY_SPARSE_WINDOW=1`: the title's GPU address window as one sparse
//! `VkBuffer`, so the hardware answers "is this address backed" instead of a
//! shader scanning a table (gate G7, `gates/g7_window.rs`).
//!
//! The buffer is created with `SPARSE_BINDING | SPARSE_RESIDENCY` and a device
//! address. With `residencyNonResidentStrict` an unbound page reads zero and a
//! write is dropped, and nothing faults. Default window covers `[0, 512 GiB)`
//! (clamped to `min(512 GiB, maxBufferSize)`).
//!
//! **Non-blocking binds.** Queue binds are batched in [`pending::PendingQueue`]
//! under `inner`, submitted without holding `inner` on `QUEUE` signaling a
//! timeline semaphore, and chained before title `vkQueueSubmit` via
//! [`flush_for_submit`]. `plan::type_ok` unconditionally rejects `memory_type = None`.

mod ahead;
mod bind;
mod books;
mod edge;
mod host_page;
mod overlay;
pub mod order;
pub mod pending;
pub mod plan;
pub mod slabs;
mod slabs_async;
mod slabs_copy;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

use ash::vk;
use parking_lot::Mutex;

pub use bind::{
    batch_begin, batch_end, bind, bind_typed, buffer_info, covers_va, drain,
    enqueue_bind, enqueue_binds, flush_for_submit, release, release_memory,
    release_memory_after_gpu, type_bits, window_info,
};
pub use books::{Books, Geometry};
pub use edge::{bind_host, host_import_memory_type};
pub use host_page::{HostPage, enqueue_host_pages, import_page, retire_host_page};
pub use order::Order;
pub use overlay::{demote_tile, enqueue_unbind_after, forget_host};
use pending::PendingQueue;

/// The memory handle type, for callers that do not depend on `ash`.
pub type Memory = vk::DeviceMemory;

use crate::device::{Device, SparseCaps};
use crate::sync::Timeline;

fn env_on(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether `VICTORY_SPARSE_DIRECT` asks for shader addresses folded into the `[0, 512 GiB)` window.
pub fn direct_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_SPARSE_DIRECT"))
}

/// Whether `VICTORY_VRAM_TILES=1`, `VICTORY_VRAM_TILES_FAST=1`, or `VICTORY_SPARSE_DIRECT=1`
/// is on (64 KiB `(backing, page_idx)` tile-backed VRAM).
pub fn tiles_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        env_on("VICTORY_VRAM_TILES") || env_on("VICTORY_VRAM_TILES_FAST") || direct_requested()
    })
}

/// Whether the fast/cooldown tile path is active (default ON whenever `tiles_requested()`,
/// opt-out via `VICTORY_VRAM_TILES_FAST=0`).
pub fn tiles_fast_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        tiles_requested() && !std::env::var_os("VICTORY_VRAM_TILES_FAST").is_some_and(|v| v == "0")
    })
}

/// `VICTORY_VRAM_SPARSE=1`: the VRAM pool's chunks are bound into the window at their title address.
pub fn vram_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_VRAM_SPARSE"))
}

/// Whether the sparse window is requested (`VICTORY_SPARSE_WINDOW`, `VICTORY_VRAM_SPARSE`,
/// `VICTORY_VRAM_TILES`, or `VICTORY_SPARSE_DIRECT`).
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_SPARSE_WINDOW") || vram_requested() || tiles_requested())
}

/// Whether sparse window is requested and `caps` + `family` support sparse buffer binding on queue `index`.
pub fn offered_with(
    caps: &SparseCaps,
    family: &vk::QueueFamilyProperties,
    index: usize,
) -> bool {
    requested()
        && caps.binding
        && caps.residency_buffer
        && family.queue_count as usize > index
        && family.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
}

/// Whether the switch is on and the adapter offers both sparse features and queue `index` of `family`.
pub fn offered(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    family: &vk::QueueFamilyProperties,
    index: usize,
) -> bool {
    if !requested() {
        return false;
    }
    // SAFETY: a handle of this instance.
    let f = unsafe { instance.get_physical_device_features(physical) };
    f.sparse_binding == vk::TRUE
        && f.sparse_residency_buffer == vk::TRUE
        && family.queue_count as usize > index
        && family.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
}

/// The queue binds go through, set by device creation.
static QUEUE: OnceLock<vk::Queue> = OnceLock::new();

/// Called by `device::create` with queue `sparse_index` of the family.
pub fn set_queue(queue: vk::Queue) {
    let _ = QUEUE.set(queue);
}

struct Window {
    geometry: Geometry,
    pad_bytes: u64,
    buffer: vk::Buffer,
    base: u64,
    /// Bytes of the buffer before window offset 0, which put `base` on a 4 GiB boundary: added where an offset meets the
    /// buffer itself ([`bind`]'s one call, [`buffer_info`]) and nowhere else.
    lead: u64,
    /// The sparse buffer's `memoryTypeBits`: memory of another type is refused ([`plan::type_ok`]).
    type_bits: u32,
    /// Timeline semaphore signaled by every `vkQueueBindSparse` batch (zero CPU fence stall).
    timeline: Timeline,
    next_signal: AtomicU64,
    last_signal: AtomicU64,
    completed_signal: AtomicU64,
    pending_hint: AtomicBool,
    /// Submissions since `sparse-ahead` last looked ([`ahead`]).
    since_pass: AtomicU32,
    raw: crate::device::DeviceTable,
    /// Lock ordering: ALWAYS `queue_lock` -> `inner`, never reverse; never hold either across `timeline.wait`.
    queue_lock: Mutex<()>,
    inner: Mutex<PendingQueue>,
    edge: edge::EdgePool,
}

static ORDER: OnceLock<Order> = OnceLock::new();

/// Called once by `victory-gpu` with the title lanes' timelines: binds that replace a live page
/// and unbinds then wait for the submissions issued before them ([`order`]).
pub fn set_order(o: Order) {
    let _ = ORDER.set(o);
}

static POOLS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The title's alias pool `at .. at + size` (the VRAM pool's range): logged once against the window.
pub fn note_pool(at: u64, size: u64) {
    if !vram_requested() && !tiles_requested() {
        return;
    }
    POOLS.lock().push((at, size));
    if let Some(Some(w)) = WINDOW.get() {
        log_pool(&w.geometry, at, size);
    }
}

fn log_pool(g: &Geometry, at: u64, size: u64) {
    use plan::Coverage::*;
    let (a, s, o) = (format_args!("{at:#x}"), size, format_args!("{:#x}", g.origin));
    match plan::coverage(g, at, size) {
        Inside => tracing::info!(pool = %a, size = s, origin = %o, "sparse_window: the alias pool lies inside the sparse window"),
        Partial { from, to } => tracing::warn!(
            pool = %a, size = s, origin = %o, from = format_args!("{from:#x}"), to = format_args!("{to:#x}"),
            "sparse_window: only part of the alias pool lies inside the sparse window; the rest keeps chunk addresses"
        ),
        Outside => tracing::warn!(pool = %a, size = s, origin = %o, "sparse_window: the alias pool lies OUTSIDE the sparse window; nothing of it is bound"),
    }
}

// SAFETY: the Vulkan handles are plain ids; queue access is under `queue_lock` and pending state under `inner`.
unsafe impl Send for Window {}
// SAFETY: as above.
unsafe impl Sync for Window {}

static WINDOW: OnceLock<Option<Window>> = OnceLock::new();

static COUNT: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
const BOUND: usize = 0;
const OUTSIDE: usize = 1;
const UNALIGNED: usize = 2;
const FAILED: usize = 3;
const UNBOUND: usize = 4;
const REPEAT: usize = 5;
const TYPE_REFUSED: usize = 6;
const CALLS: usize = 7;
const BIND_US: usize = 8;
const ORDERED: usize = 9;
const ORDERED_US: usize = 10;
const DEFERRED: usize = 11;
const DEFERRED_APPLIED: usize = 12;
const BATCHED: usize = 13;

/// `(name, value)` for the counters dump.
pub fn counts() -> impl Iterator<Item = (&'static str, u64)> {
    [
        "bound", "outside", "unaligned", "failed", "unbound", "repeat", "type_refused", "calls",
        "bind_us", "ordered", "ordered_us", "deferred_unbinds", "deferred_applied", "batched",
    ]
    .into_iter()
    .zip(COUNT.iter().map(|c| c.load(Relaxed)))
    .chain(ahead::counts())
}

fn gib(var: &str) -> Option<u64> {
    std::env::var(var)
        .ok()?
        .parse::<u64>()
        .ok()
        .map(|g| g << 30)
}

/// The window's size before the adapter's limits.
pub(crate) fn wanted_bytes() -> u64 {
    gib("VICTORY_SPARSE_WINDOW_GIB").unwrap_or(512 << 30)
}

fn create(device: &Device) -> Option<Window> {
    if QUEUE.get().is_none() {
        tracing::warn!("sparse_window: the device made no bind queue; window off");
        return None;
    }
    let allow_non_strict = std::env::var_os("VICTORY_SPARSE_ALLOW_NONSTRICT")
        .is_some_and(|v| !v.is_empty() && v != "0");
    if !device.extensions.sparse_strict && !allow_non_strict {
        tracing::warn!(
            "sparse_window: residencyNonResidentStrict is false (unbound reads undefined); window off"
        );
        return None;
    }
    let size = device.extensions.sparse.clamped_window_bytes(wanted_bytes());
    if size == 0 {
        tracing::warn!("sparse_window: adapter clamped window size to 0; window off");
        return None;
    }
    // Default origin is 0 so the entire `[0, 512 GiB)` title reservation space fits directly.
    let origin = gib("VICTORY_SPARSE_ORIGIN_GIB").unwrap_or(0);
    let raw = device.device();
    // The pad is never bound: an access that starts in the window's last bytes ends in the buffer (`guard_flat::window_word`).
    // The slack is room to start the window on a 4 GiB boundary: the guard then tells its addresses by their high dword alone.
    let (pad, slack) = crate::guard_form::window_room(size, device.extensions.sparse.max_sparse_buffer_bytes());
    let shared = device.compute_sharing_families();
    let mut info = vk::BufferCreateInfo::default()
        .size(size + pad + slack)
        .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | crate::accel::input_usage(device),
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    if let Some(families) = &shared {
        info = info
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(families);
    }
    // SAFETY: a valid create info on a live device with sparse features on.
    let buffer = match unsafe { raw.create_buffer(&info, None) } {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(%e, "sparse_window: the sparse buffer was refused; window off");
            return None;
        }
    };
    // SAFETY: the buffer was just made.
    let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
    let page = req.alignment;
    let address = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: made with SHADER_DEVICE_ADDRESS.
    let start = unsafe { raw.get_buffer_device_address(&address) };
    let lead = if slack == 0 { 0 } else { start.next_multiple_of(4 << 30) - start };
    let base = start + lead;
    if !crate::guard_form::window_ok(base, size + pad) {
        tracing::error!(
            base = format_args!("{base:#x}"),
            "sparse_window: the guard's flat table cannot name a window here (it starts below 64 GiB); window off. VICTORY_GUARD_FLAT=0 allows it"
        );
        // SAFETY: made above; nothing is bound to it and nothing names it.
        unsafe { raw.destroy_buffer(buffer, None) };
        return None;
    }
    let timeline = Timeline::new(device).ok()?;
    crate::sanitize::imported(base, size + pad);
    for &(at, len) in POOLS.lock().iter() {
        log_pool(&Geometry { origin, size, page }, at, len);
    }
    tracing::info!(
        size_gib = size >> 30,
        origin = format_args!("{origin:#x}"),
        base = format_args!("{base:#x}"),
        page,
        strict = device.extensions.sparse_strict,
        aliased = device.extensions.sparse.residency_aliased,
        "the sparse window is made"
    );
    Some(Window {
        geometry: Geometry { origin, size, page },
        pad_bytes: pad,
        buffer,
        base,
        lead,
        type_bits: req.memory_type_bits,
        timeline,
        next_signal: AtomicU64::new(0),
        last_signal: AtomicU64::new(0),
        completed_signal: AtomicU64::new(0),
        pending_hint: AtomicBool::new(false),
        since_pass: AtomicU32::new(0),
        raw: crate::device::DeviceTable::of(&raw),
        queue_lock: Mutex::new(()),
        inner: Mutex::new(PendingQueue::default()),
        edge: edge::EdgePool::default(),
    })
}

fn window(device: &Device) -> Option<&'static Window> {
    let w = WINDOW.get_or_init(|| create(device)).as_ref()?;
    if ahead::on() {
        ahead::start(|| ahead::pass(w));
    }
    Some(w)
}

/// Makes the window now and answers its device address (the shaders' fold base).
pub fn init(device: &Device) -> Result<u64, String> {
    if !requested() {
        return Err("VICTORY_SPARSE_WINDOW is not set".to_owned());
    }
    let w = window(device).ok_or("the sparse window could not be made")?;
    if w.geometry.size != victory_shader::emit::SPARSE_WINDOW_BYTES {
        return Err(format!(
            "VICTORY_SPARSE_DIRECT folds into {} bytes, the window is {}",
            victory_shader::emit::SPARSE_WINDOW_BYTES,
            w.geometry.size
        ));
    }
    if direct_requested() && w.pad_bytes < victory_shader::emit::SPARSE_PAD_BYTES {
        return Err(format!(
            "VICTORY_SPARSE_DIRECT needs {} bytes of tail pad past 512 GiB, adapter only allowed {}",
            victory_shader::emit::SPARSE_PAD_BYTES,
            w.pad_bytes
        ));
    }
    Ok(w.base)
}
