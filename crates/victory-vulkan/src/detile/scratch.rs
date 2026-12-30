//! The buffer path's switch, counters and scratch: one bounded device-local
//! buffer the detile shaders write linear rows into by device address and
//! `vkCmdCopyBufferToImage` reads, so a texture needs no storage view and no
//! descriptor set per mip.
//!
//! A range belongs to one texture from [`reserve`] until the detile timeline has
//! passed the value of the submission that copies out of it. A range never
//! submitted is given back when its [`Reservation`] drops. A full ring is not
//! waited for: that texture takes the storage-view path.
//!
//! On unified memory the scratch buffer is one more copy in the same RAM, so a texture that can be written through storage
//! views is ([`takes_scratch`]), unless `VICTORY_DETILE_BUFFER` is set to something else than `0`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::Mutex;

use crate::device::Device;
use crate::image::{Image, block_view_format, detile_view_bytes};
use crate::staging::ring::Ring;
use super::plan::{self, Region};
use super::{DetileDispatch, DetileStatic};
use smallvec::SmallVec;
use crate::vram_ledger::Ledger as _;

/// Scratch ranges are aligned to this (a multiple of [`super::plan::REGION_ALIGN`]).
const ALIGN: u64 = 256;
const DEFAULT_MIB: u64 = 48;

// 0 = unread, 1 = off, 2 = asked for, 3 = on because nothing was said.
static MODE: AtomicU8 = AtomicU8::new(0);

/// `VICTORY_DETILE_BUFFER=0` goes back to storage views (default on).
pub fn buffer_path_enabled() -> bool {
    mode() != 1
}

fn mode() -> u8 {
    match MODE.load(Relaxed) {
        0 => {
            let mode = match std::env::var("VICTORY_DETILE_BUFFER").as_deref() {
                Ok("0") => 1,
                Ok(v) if !v.is_empty() => 2,
                _ => 3,
            };
            MODE.store(mode, Relaxed);
            mode
        }
        mode => mode,
    }
}

/// Whether a texture goes through the scratch buffer: `mode` as in [`MODE`], `unified` memory, and whether the image can be
/// written through storage views instead.
fn takes_scratch(mode: u8, unified: bool, direct: bool) -> bool {
    match mode {
        1 => false,
        2 => true,
        _ => !(unified && direct),
    }
}

/// Whether the CPU and the GPU of `device` share one memory.
pub(super) fn unified(device: &Device) -> bool {
    use victory_devmem::uma::{MemHeap, is_uma};
    let (integrated, heaps) = device.memory_summary();
    let heaps: Vec<MemHeap> =
        heaps.into_iter().map(|(size, device_local, host_visible)| MemHeap { size, device_local, host_visible }).collect();
    // No RAM size here: a lone device-local, host-visible heap is taken for shared memory.
    is_uma(integrated, &heaps, 0)
}

/// Overrides the switch for what is prepared after this call (tests and benches).
pub fn set_buffer_path(on: bool) {
    MODE.store(if on { 2 } else { 1 }, Relaxed);
}

/// `VICTORY_DETILE_BUFFER_MIB`: the scratch buffer's size.
fn capacity_bytes() -> u64 {
    let mib = std::env::var("VICTORY_DETILE_BUFFER_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MIB);
    mib.clamp(1, 256) << 20
}

static TEXTURES: AtomicU64 = AtomicU64::new(0);
static VIEWS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static SCRATCH_BYTES: AtomicU64 = AtomicU64::new(0);
static FULL: AtomicU64 = AtomicU64::new(0);
static TOO_BIG: AtomicU64 = AtomicU64::new(0);

/// What the buffer path has done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferStats {
    /// Textures detiled through the scratch buffer.
    pub textures: u64,
    /// Storage views (and descriptor sets) those did not make.
    pub views_avoided: u64,
    /// Bytes copied from the scratch buffer into images.
    pub bytes: u64,
    /// Device-local bytes the scratch buffer holds.
    pub scratch_bytes: u64,
    /// Textures that took the storage-view path because the ring was full.
    pub fallback_full: u64,
    /// ... or because they are larger than the whole ring.
    pub fallback_too_big: u64,
}

pub fn buffer_stats() -> BufferStats {
    BufferStats {
        textures: TEXTURES.load(Relaxed),
        views_avoided: VIEWS_AVOIDED.load(Relaxed),
        bytes: BYTES.load(Relaxed),
        scratch_bytes: SCRATCH_BYTES.load(Relaxed),
        fallback_full: FULL.load(Relaxed),
        fallback_too_big: TOO_BIG.load(Relaxed),
    }
}

/// The ring's bookkeeping, device-free: who holds which bytes.
struct Arena {
    ring: Ring,
}

impl Arena {
    fn new(capacity: u64) -> Self {
        Arena { ring: Ring::new(capacity) }
    }

    /// `(segment, offset)` for `bytes`, freeing finished ranges (`done` asks the
    /// timeline, only when the ring is full).
    fn take(&mut self, bytes: u64, done: impl FnOnce() -> u64) -> Option<(u64, u64)> {
        if let Some(s) = self.ring.alloc(bytes, ALIGN) {
            return Some((s.id, s.offset));
        }
        self.ring.retire(done());
        // An empty ring whose head stands mid-buffer cannot wrap a large range
        // to the start: begin it anew (nothing holds a segment of it).
        if self.ring.live() == 0 {
            self.ring = Ring::new(self.ring.capacity());
        }
        self.ring.alloc(bytes, ALIGN).map(|s| (s.id, s.offset))
    }
}

struct Pool {
    device_raw: u64,
    epoch: u64,
    buffer: vk::Buffer,
    bda: u64,
    arena: Arena,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
/// A device that refused the scratch buffer is not asked again.
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// One texture's range of the scratch buffer.
pub(super) struct Reservation {
    epoch: u64,
    segment: u64,
    pub buffer: vk::Buffer,
    /// Offset of the range in `buffer`.
    pub offset: u64,
    /// Device address of the range.
    pub bda: u64,
}

impl Reservation {
    /// The submission that copies out of the range signals `value`.
    pub fn seal(self, value: u64) {
        self.set(value);
        std::mem::forget(self);
    }

    fn set(&self, value: u64) {
        if let Some(p) = POOL.lock().as_mut()
            && p.epoch == self.epoch
        {
            p.arena.ring.seal(self.segment, value);
        }
    }
}

impl Drop for Reservation {
    /// Never submitted: free as soon as the older ranges are.
    fn drop(&mut self) {
        self.set(0);
    }
}

/// `bytes` of scratch, or `None` (ring full, texture larger than the ring, or
/// no memory): the caller takes the storage-view path.
pub(super) fn reserve(
    device: &Device,
    bytes: u64,
    done: impl FnOnce() -> u64,
) -> Option<Reservation> {
    let raw = device.device().handle().as_raw();
    if REFUSED.load(Relaxed) == raw {
        return None;
    }
    let mut pool = POOL.lock();
    if pool.as_ref().is_none_or(|p| p.device_raw != raw) {
        static EPOCH: AtomicU64 = AtomicU64::new(0);
        let capacity = capacity_bytes();
        match alloc(device, capacity) {
            Ok((buffer, bda)) => {
                SCRATCH_BYTES.store(capacity, Relaxed);
                *pool = Some(Pool {
                    device_raw: raw,
                    epoch: EPOCH.fetch_add(1, Relaxed) + 1,
                    buffer,
                    bda,
                    arena: Arena::new(capacity),
                });
            }
            Err(why) => {
                REFUSED.store(raw, Relaxed);
                tracing::warn!(%why, "detile scratch buffer refused; textures use storage views");
                return None;
            }
        }
    }
    let p = pool.as_mut()?;
    if bytes > p.arena.ring.capacity() {
        TOO_BIG.fetch_add(1, Relaxed);
        return None;
    }
    let Some((segment, offset)) = p.arena.take(bytes, done) else {
        FULL.fetch_add(1, Relaxed);
        return None;
    };
    Some(Reservation { epoch: p.epoch, segment, buffer: p.buffer, offset, bda: p.bda + offset })
}

/// Oldest sealed timeline value holding the scratch ring's tail, if any.
pub(super) fn oldest_sealed() -> Option<u64> {
    POOL.lock().as_ref().and_then(|p| p.arena.ring.oldest_value())
}

/// Result of attempting a mandatory buffer-only scratch reservation.
pub(super) enum BufferedResult {
    Ready(Box<Buffered>),
    Full,
    TooBig,
    Refused(String),
}

/// Buffer-only path that requires only `TRANSFER_DST` (no `STORAGE`,
/// `MUTABLE_FORMAT`, `EXTENDED_USAGE`, or `BLOCK_TEXEL_VIEW_COMPATIBLE`).
pub(super) fn try_buffered_forced(
    device: &Device,
    st: &DetileStatic,
    image: &Image,
    elem_bytes: u32,
    is_block: bool,
    dispatches: &[DetileDispatch],
    done: impl FnOnce() -> u64,
) -> BufferedResult {
    let Some(pipes) = st.to_buffer.as_ref() else {
        return BufferedResult::Refused("detile buffer pipelines unavailable".to_owned());
    };
    if !matches!(elem_bytes, 1 | 2 | 4 | 8 | 16) {
        return BufferedResult::Refused(format!("unsupported buffer detile element size {elem_bytes}"));
    }
    let d = image.description();
    if !d.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        return BufferedResult::Refused("image lacks TRANSFER_DST usage".to_owned());
    }
    let target = plan::Target {
        width: d.width,
        height: d.height,
        depth: d.depth,
        mips: d.mips,
        layers: d.array_layers(),
        is_3d: d.is_3d(),
        block: if is_block { 4 } else { 1 },
        elem: elem_bytes,
    };
    let mut regions = SmallVec::new();
    let Some(bytes) = plan::plan(target, dispatches, &mut regions) else {
        return BufferedResult::Refused("detile dispatch outside image bounds".to_owned());
    };
    let raw = device.device().handle().as_raw();
    if REFUSED.load(Relaxed) == raw {
        return BufferedResult::Refused("detile scratch buffer refused on device".to_owned());
    }
    let before_full = FULL.load(Relaxed);
    let before_big = TOO_BIG.load(Relaxed);
    let Some(scratch) = reserve(device, bytes, done) else {
        if TOO_BIG.load(Relaxed) > before_big {
            return BufferedResult::TooBig;
        }
        if FULL.load(Relaxed) > before_full {
            return BufferedResult::Full;
        }
        return BufferedResult::Refused("detile scratch buffer allocation failed".to_owned());
    };
    BufferedResult::Ready(Box::new(Buffered {
        pipe: pipes.pipes[elem_bytes.trailing_zeros() as usize],
        layout: pipes.layout,
        regions,
        scratch,
    }))
}

/// One texture's way through the scratch buffer, made by [`try_buffered`].
pub(super) struct Buffered {
    pub pipe: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub regions: SmallVec<[Region; 16]>,
    pub scratch: Reservation,
}

impl Buffered {
    /// Exact byte span reserved inside the scratch buffer for this job.
    pub fn total_bytes(&self) -> u64 {
        self.regions
            .last()
            .map_or(0, |r| r.offset + r.bytes())
    }

    /// The submission that copies it signals `value`.
    pub fn submitted(self, value: u64) {
        TEXTURES.fetch_add(1, Relaxed);
        VIEWS_AVOIDED.fetch_add(self.regions.len() as u64, Relaxed);
        BYTES.fetch_add(self.regions.iter().map(Region::bytes).sum(), Relaxed);
        self.scratch.seal(value);
    }
}

/// The buffer path for one texture, or `None` for the storage-view path: switch
/// off, no buffer pipelines, an image nothing can be copied into, or no room in
/// the scratch ring. `done` asks the detile timeline, only when the ring is full.
pub(super) fn try_buffered(
    device: &Device,
    st: &DetileStatic,
    image: &Image,
    view_format: vk::Format,
    dispatches: &[DetileDispatch],
    done: impl FnOnce() -> u64,
) -> Option<Buffered> {
    let d = image.description();
    let direct = d.usage.contains(vk::ImageUsageFlags::STORAGE) && st.pipe_for(view_format).is_ok();
    if !takes_scratch(mode(), st.unified, direct) {
        return None;
    }
    let pipes = st.to_buffer.as_ref()?;
    if !d.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        return None;
    }
    let elem = detile_view_bytes(view_format)?;
    let target = plan::Target {
        width: d.width,
        height: d.height,
        depth: d.depth,
        mips: d.mips,
        layers: d.array_layers(),
        is_3d: d.is_3d(),
        block: if block_view_format(d.format).is_some() { 4 } else { 1 },
        elem,
    };
    let mut regions = SmallVec::new();
    let bytes = plan::plan(target, dispatches, &mut regions)?;
    let scratch = reserve(device, bytes, done)?;
    Some(Buffered {
        pipe: pipes.pipes[elem.trailing_zeros() as usize],
        layout: pipes.layout,
        regions,
        scratch,
    })
}

/// A device-local buffer the shaders write by address and copies read. It lives
/// as long as the process, like the runner's other buffers.
fn alloc(device: &Device, size: u64) -> Result<(vk::Buffer, u64), String> {
    let dev = device.device();
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: valid create info on a live device.
    let buffer = unsafe { dev.create_buffer(&info, None) }
        .map_err(|e| format!("vkCreateBuffer (detile scratch): {e}"))?;
    // SAFETY: just created.
    let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
    let props = device.memory_properties();
    let types = &props.memory_types[..props.memory_type_count as usize];
    let fits = |i: usize, host: bool| {
        let f = types[i].property_flags;
        req.memory_type_bits & (1 << i) != 0
            && f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && (host || !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
    };
    // Plain VRAM first; on a unified-memory device every type is host-visible.
    let index = (0..types.len())
        .find(|&i| fits(i, false))
        .or_else(|| (0..types.len()).find(|&i| fits(i, true)));
    let made = index.ok_or_else(|| "no device-local memory type".to_owned()).and_then(|index| {
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index as u32);
        ai.p_next = std::ptr::from_mut(&mut flags).cast();
        // SAFETY: valid allocate info with the device-address flag.
        unsafe { dev.allocate_counted(&ai) }
            .map_err(|e| format!("vkAllocateMemory (detile scratch): {e}"))
    });
    let memory = match made {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: nothing is bound to the buffer.
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(e);
        }
    };
    // SAFETY: `memory` satisfies `req`.
    if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: neither is in use.
        unsafe {
            dev.destroy_buffer(buffer, None);
            dev.free_counted(memory);
        }
        return Err(format!("vkBindBufferMemory (detile scratch): {e}"));
    }
    let address = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the buffer has the address usage and device-address memory.
    Ok((buffer, unsafe { dev.get_buffer_device_address(&address) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_memory_takes_the_direct_path_where_there_is_one() {
        // Mode 3: nothing said. A discrete card keeps the buffer path, whatever the image can do.
        assert!(takes_scratch(3, false, true) && takes_scratch(3, false, false));
        assert!(!takes_scratch(3, true, true));
        assert!(takes_scratch(3, true, false), "no storage view: the scratch copy is not needless");
        for (unified, direct) in [(false, false), (false, true), (true, false), (true, true)] {
            assert!(takes_scratch(2, unified, direct), "asked for");
            assert!(!takes_scratch(1, unified, direct), "switched off");
        }
    }

    fn never() -> u64 {
        panic!("the timeline is asked only when the ring is full")
    }

    #[test]
    fn a_range_is_reused_only_after_its_value_passed() {
        let mut a = Arena::new(4096);
        let (first, at) = a.take(3000, never).unwrap();
        assert_eq!(at, 0);
        // Not submitted: nothing frees it, whatever the timeline says.
        assert_eq!(a.take(2000, || u64::MAX), None);
        a.ring.seal(first, 7);
        assert_eq!(a.take(2000, || 6), None);
        assert_eq!(a.take(2000, || 7).map(|x| x.1), Some(0));
    }

    #[test]
    fn an_older_open_range_keeps_younger_finished_ones_until_it_is_sealed() {
        let mut a = Arena::new(4096);
        let (open, _) = a.take(1024, never).unwrap();
        let (young, at) = a.take(1024, never).unwrap();
        assert_eq!(at, 1024);
        a.ring.seal(young, 1);
        assert_eq!(a.take(3000, || 100), None);
        // Given back unused.
        a.ring.seal(open, 0);
        assert!(a.take(3000, || 100).is_some());
    }

    #[test]
    fn a_range_the_size_of_the_ring_fits_an_idle_ring_wherever_its_head_is() {
        let mut a = Arena::new(4096);
        let (s, _) = a.take(100, never).unwrap();
        a.ring.seal(s, 1);
        assert_eq!(a.take(4096, || 1).map(|x| x.1), Some(0));
    }
}
