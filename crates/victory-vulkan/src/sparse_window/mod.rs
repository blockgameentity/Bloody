//! `VICTORY_SPARSE_WINDOW=1`: the title's GPU address window as one sparse
//! `VkBuffer`, so the hardware answers "is this address backed" instead of a
//! shader scanning a table (gate G7, `gates/g7_window.rs`).
//!
//! The buffer is created with `SPARSE_BINDING | SPARSE_RESIDENCY` and a device
//! address. With `residencyNonResidentStrict` an unbound page reads zero and a
//! write is dropped, and nothing faults. Every import (a per-mapping host
//! pointer import, or a window of a physical-page chunk) is bound into it at
//! `title address - origin`, which makes the device address of a title address
//! `base + (address - origin)`: a constant offset.
//!
//! **The queue.** Binds go through their own queue (index 1 of the family,
//! `device::create` asks for two when this is on) under this module's lock, and
//! wait on a fence, so they never touch the title's submission queue and the
//! memory is bound before the caller publishes an address into it.
//!
//! **Spec note.** An imported host-pointer memory type is host-visible only,
//! while a sparse buffer's `memoryTypeBits` is the device-local type, so binding
//! an import is outside the letter of `VkSparseMemoryBind` (the memory type is not
//! in the buffer's requirements). NVIDIA 595 accepts it and the gate's reads, writes
//! and CPU round trips are exact (G7). Nothing else is promised: the switch stays off by
//! default and every failure falls back to the plain import.
//!
//! **Limits found by G7.** `sparseAddressSpaceSize` and `maxBufferSize` are
//! both 2^40, but a 1 TiB buffer is placed at a non-zero base and its last pages
//! fall past the device's VA limit (`NV_ERR_INVALID_ARGUMENT`, device lost), so
//! the default window is 512 GiB.

mod books;
pub mod plan;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;
use parking_lot::Mutex;

pub use books::{Books, Geometry};

/// The memory handle type, for callers that do not depend on `ash`.
pub type Memory = vk::DeviceMemory;

use crate::device::Device;

/// Whether the switch is on (`VICTORY_SPARSE_WINDOW=1`).
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = |k: &str| std::env::var_os(k).is_some_and(|v| !v.is_empty() && v != "0");
        on("VICTORY_SPARSE_WINDOW") || vram_requested()
    })
}

/// `VICTORY_VRAM_SPARSE=1` (off): the VRAM pool's chunks are bound into the window at their title
/// address too (a view scattered over backing pages becomes device-contiguous). Implies the window.
pub fn vram_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_SPARSE").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// Whether `VICTORY_SPARSE_DIRECT` asks for shader addresses folded into the
/// window (needs `VICTORY_SPARSE_WINDOW` and a 512 GiB window).
pub fn direct_requested() -> bool {
    requested() && std::env::var_os("VICTORY_SPARSE_DIRECT").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether the switch is on and the adapter offers both sparse features and
/// queue `index` of `family`, which device creation then also requests.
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

/// Called by `device::create` with queue 1 of the family.
pub fn set_queue(queue: vk::Queue) {
    let _ = QUEUE.set(queue);
}

struct Window {
    geometry: Geometry,
    buffer: vk::Buffer,
    base: u64,
    /// The sparse buffer's `memoryTypeBits`: memory of another type is refused ([`plan::type_ok`]).
    type_bits: u32,
    fence: vk::Fence,
    raw: ash::Device,
    inner: Mutex<Books>,
}

// SAFETY: the Vulkan handles are plain ids, and every use of the queue and the
// fence is under `inner`'s lock.
unsafe impl Send for Window {}
// SAFETY: as above.
unsafe impl Sync for Window {}

static WINDOW: OnceLock<Option<Window>> = OnceLock::new();

/// `(bound, outside, unaligned, failed)` counters.
static COUNT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const BOUND: usize = 0;
const OUTSIDE: usize = 1;
const UNALIGNED: usize = 2;
const FAILED: usize = 3;
const UNBOUND: usize = 4;
const REPEAT: usize = 5;
const TYPE_REFUSED: usize = 6;

/// `(name, value)` for the counters dump.
pub fn counts() -> impl Iterator<Item = (&'static str, u64)> {
    ["bound", "outside", "unaligned", "failed", "unbound", "repeat", "type_refused"]
        .into_iter()
        .zip(COUNT.iter().map(|c| c.load(Relaxed)))
        .map(|(n, v)| (n, v))
}

fn gib(var: &str) -> Option<u64> {
    std::env::var(var)
        .ok()?
        .parse::<u64>()
        .ok()
        .map(|g| g << 30)
}

fn create(device: &Device) -> Option<Window> {
    let queue_ok = QUEUE.get().is_some();
    if !queue_ok {
        tracing::warn!(
            "VICTORY_SPARSE_WINDOW: the device made no bind queue (sparse binding or a second queue is missing); window off"
        );
        return None;
    }
    let size = gib("VICTORY_SPARSE_WINDOW_GIB").unwrap_or(512 << 30);
    // Direct mode: the window is `[0, 512 GiB)` (title memory is placed below it, `vm_range`,
    // `xmem/mapping/range.rs`); otherwise the top 512 GiB under 2^40.
    let default_origin = if direct_requested() { 0 } else { (1u64 << 40).saturating_sub(size) };
    let origin = gib("VICTORY_SPARSE_ORIGIN_GIB").unwrap_or(default_origin);
    let raw = device.device();
    // `VICTORY_SPARSE_DIRECT`: a never-bound tail so a folded base plus a u32 offset
    // and the access width stays inside the buffer (reads 0, writes dropped).
    let pad = if direct_requested() { victory_shader::emit::SPARSE_PAD_BYTES } else { 0 };
    let info = vk::BufferCreateInfo::default()
        .size(size + pad)
        .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
    // SAFETY: a valid create info on a live device with sparse features on.
    let buffer = match unsafe { raw.create_buffer(&info, None) } {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(%e, "VICTORY_SPARSE_WINDOW: the sparse buffer was refused; window off");
            return None;
        }
    };
    // SAFETY: the buffer was just made.
    let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
    let page = req.alignment;
    let address = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: made with SHADER_DEVICE_ADDRESS.
    let base = unsafe { raw.get_buffer_device_address(&address) };
    // SAFETY: a plain fence.
    let fence = unsafe { raw.create_fence(&vk::FenceCreateInfo::default(), None) }.ok()?;
    // An ordinary table range: at 512 GiB it is the widest, so the guard's two
    // branchless hot-range compares (`sanitize::HOT_ENTRIES`) admit it first.
    crate::sanitize::imported(base, size);
    tracing::info!(
        size_gib = size >> 30,
        origin = format_args!("{origin:#x}"),
        base = format_args!("{base:#x}"),
        page,
        "the sparse window is made"
    );
    Some(Window {
        geometry: Geometry { origin, size, page },
        buffer,
        base,
        type_bits: req.memory_type_bits,
        fence,
        raw: raw.clone(),
        inner: Mutex::new(Books::default()),
    })
}

fn window(device: &Device) -> Option<&'static Window> {
    WINDOW.get_or_init(|| create(device)).as_ref()
}

impl Window {
    /// One `vkQueueBindSparse` of `binds`, waited on. Caller holds `inner`.
    fn submit(&self, binds: &[vk::SparseMemoryBind]) -> Result<(), vk::Result> {
        let Some(queue) = QUEUE.get() else {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        };
        let raw = &self.raw;
        let buffer_binds = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(self.buffer)
            .binds(binds)];
        let info = [vk::BindSparseInfo::default().buffer_binds(&buffer_binds)];
        // SAFETY: the queue is this module's own and `inner` is held; the fence
        // is reset before use and waited before the lock goes.
        unsafe {
            raw.reset_fences(&[self.fence])?;
            raw.queue_bind_sparse(*queue, &info, self.fence)?;
            raw.wait_for_fences(&[self.fence], true, 20_000_000_000)
        }
    }
}

/// Binds `len` bytes of `memory` from `memory_offset` at title address `va`
/// into the window and answers the window's device address of `va`, or `None`
/// when the range is outside the window, not page aligned, or the bind failed
/// (the caller keeps the plain import). Waits for the bind: when this returns
/// `Some`, the GPU sees the memory there.
pub fn bind(device: &Device, va: u64, len: u64, memory: vk::DeviceMemory, memory_offset: u64) -> Option<u64> {
    bind_typed(device, va, len, memory, None, memory_offset)
}

/// [`bind`] of device memory of known type `memory_type` (a VRAM chunk, `VICTORY_VRAM_SPARSE`): a type
/// outside the sparse buffer's `memoryTypeBits` is refused (the caller keeps the chunk's own
/// address), and a placement already bound at that memory offset costs no queue work.
pub fn bind_typed(
    device: &Device,
    va: u64,
    len: u64,
    memory: vk::DeviceMemory,
    memory_type: Option<u32>,
    memory_offset: u64,
) -> Option<u64> {
    if !requested() {
        return None;
    }
    let w = window(device)?;
    let Some(off) = w.geometry.offset(va, len) else {
        let n = COUNT[OUTSIDE].fetch_add(1, Relaxed);
        if direct_requested() && n < 64 {
            // A direct-mode shader folds every address into the window: this range
            // reads 0 (the console would read the title's bytes). Not a valid run.
            tracing::warn!(
                va = format_args!("{va:#x}"),
                len,
                "VICTORY_SPARSE_DIRECT: a range outside the sparse window is unreachable for shaders"
            );
        } else if n < 8 {
            tracing::info!(
                va = format_args!("{va:#x}"),
                len,
                "a range outside the sparse window keeps its own import"
            );
        }
        return None;
    };
    if memory_offset % w.geometry.page != 0 {
        if direct_requested() {
            tracing::warn!(va = format_args!("{va:#x}"), "VICTORY_SPARSE_DIRECT: an unaligned import is unreachable for shaders");
        }
        COUNT[UNALIGNED].fetch_add(1, Relaxed);
        return None;
    }
    if !plan::type_ok(w.type_bits, memory_type) {
        COUNT[TYPE_REFUSED].fetch_add(1, Relaxed);
        return None;
    }
    use ash::vk::Handle;
    let owner = memory.as_raw();
    if memory_type.is_some() && w.inner.lock().is_bound(off, len, owner, memory_offset) {
        COUNT[REPEAT].fetch_add(1, Relaxed);
        return Some(w.geometry.address(w.base, va));
    }
    let bind = [vk::SparseMemoryBind::default()
        .resource_offset(off)
        .size(len)
        .memory(memory)
        .memory_offset(memory_offset)];
    let mut books = w.inner.lock();
    match w.submit(&bind) {
        Ok(()) => {
            books.bind(off, len, owner, memory_offset);
            COUNT[BOUND].fetch_add(1, Relaxed);
            Some(w.geometry.address(w.base, va))
        }
        Err(e) => {
            COUNT[FAILED].fetch_add(1, Relaxed);
            tracing::warn!(%e, va = format_args!("{va:#x}"), len, "a sparse bind failed; the range keeps its own import");
            None
        }
    }
}

/// Unbinds whatever of `va..va + len` is still `memory`'s. Call before the
/// memory is freed.
pub fn release(va: u64, len: u64, memory: vk::DeviceMemory) {
    let Some(Some(w)) = WINDOW.get() else { return };
    let Some(off) = w.geometry.offset(va, len) else {
        return;
    };
    use ash::vk::Handle;
    let mut books = w.inner.lock();
    let ranges = books.release(off, len, memory.as_raw());
    unbind(w, &ranges);
}

/// Unbinds every range `memory` holds (a chunk about to be freed).
pub fn release_memory(memory: vk::DeviceMemory) {
    let Some(Some(w)) = WINDOW.get() else { return };
    use ash::vk::Handle;
    let mut books = w.inner.lock();
    let ranges = books.release_all(memory.as_raw());
    unbind(w, &ranges);
}

fn unbind(w: &Window, ranges: &[std::ops::Range<u64>]) {
    if ranges.is_empty() {
        return;
    }
    let binds: Vec<_> = ranges
        .iter()
        .map(|r| {
            vk::SparseMemoryBind::default()
                .resource_offset(r.start)
                .size(r.end - r.start)
                .memory(vk::DeviceMemory::null())
        })
        .collect();
    if let Err(e) = w.submit(&binds) {
        COUNT[FAILED].fetch_add(1, Relaxed);
        tracing::warn!(%e, "a sparse unbind failed");
    } else {
        COUNT[UNBOUND].fetch_add(ranges.len() as u64, Relaxed);
    }
}

/// Makes the window now and answers its device address (the shaders' fold base).
/// `VICTORY_SPARSE_DIRECT` modules fold every address into
/// `base .. base + 2^39`, so the window must exist, be exactly 512 GiB and be
/// published before the first such shader runs.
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
    Ok(w.base)
}
