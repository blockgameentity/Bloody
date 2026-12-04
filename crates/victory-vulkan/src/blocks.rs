//! Where image memory comes from once many images share one allocation
//! (`PLAN.md` P4, §10).
//!
//! §10: a 256 MiB `VkDeviceMemory` per memory type, split between images in
//! 64 KiB size classes, an allocation of its own above 64 MiB or when the
//! caller says `prefersDedicated`, `bufferImageGranularity` respected, and
//! sizing by `vkGetDeviceImageMemoryRequirements` when the device offers
//! `maintenance4` (PLAN §2.1's P4 row). `VICTORY_IMAGE_BLOCKS=0` turns the
//! whole thing off and every image goes back to its own `vkAllocateMemory`
//! (PLAN §19), which [`crate::image`] decides and this module never sees.
//!
//! The placement itself is [`crate::suballoc`]'s arithmetic, so the rules are
//! testable with no device at all (`blocks_tests`). This module adds the
//! three things a block has that a bare reservation does not: the size
//! classes, a best-fit search over the blocks of one memory type, and the
//! `bufferImageGranularity` page two different tilings must not share.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use ash::vk;
use parking_lot::Mutex;

use crate::suballoc::Suballoc;

/// The size of one block: a `VkDeviceMemory` this many bytes, split between
/// the images of one memory type.
pub const BLOCK: u64 = 256 * 1024 * 1024;

/// The smallest size class, and the granularity of every class: a request
/// rounds up to a multiple of it.
pub const CLASS: u64 = 64 * 1024;

/// At or above this many bytes an image gets an allocation of its own: one
/// 64 MiB image in a 256 MiB block leaves three quarters of it for others,
/// which is not a block worth keeping.
pub const DEDICATED_ABOVE: u64 = 64 * 1024 * 1024;

/// The tiling of a range, which is what `bufferImageGranularity` separates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// A buffer, or a `LINEAR`-tiled image.
    Linear,
    /// An `OPTIMAL`-tiled image, which is every image
    /// [`crate::image::Description`] creates.
    Optimal,
}

impl Kind {
    /// Whether two resources of these tilings must not share a
    /// `bufferImageGranularity` page. Two of one tiling may: Vulkan's rule
    /// separates a linear range from an optimal-tiled one, and says nothing
    /// about a pair of either kind.
    pub fn conflicting(self, other: Kind) -> bool {
        self != other
    }
}

/// The bytes of the heap memory type `index` lives in, or zero for a type the
/// adapter does not report.
pub fn heap_bytes(properties: &vk::PhysicalDeviceMemoryProperties, index: u32) -> u64 {
    if index >= properties.memory_type_count {
        return 0;
    }
    let Some(ty) = properties.memory_types.get(index as usize) else {
        return 0;
    };
    properties
        .memory_heaps
        .get(ty.heap_index as usize)
        .map_or(0, |heap| heap.size)
}

/// Whether memory type `index` is a large BAR: device-local and CPU-visible,
/// inside a heap at least 90% of the largest device-local heap (`PLAN.md`
/// §2.1 rule 1).
pub fn is_large_bar(properties: &vk::PhysicalDeviceMemoryProperties, index: u32) -> bool {
    let Some(ty) = properties.memory_types.get(index as usize) else {
        return false;
    };
    let both = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    if !ty.property_flags.contains(both) {
        return false;
    }
    let largest = properties
        .memory_types
        .iter()
        .filter(|ty| ty.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
        .map(|ty| {
            properties
                .memory_heaps
                .get(ty.heap_index as usize)
                .map_or(0, |heap| heap.size)
        })
        .max()
        .unwrap_or(0);
    heap_bytes(properties, index) * 10 >= largest * 9
}

/// Whether a texture may be homed in memory type `index`.
///
/// A `DEVICE_LOCAL | HOST_VISIBLE` type that is *not* a large BAR is the
/// 256 MiB window of an old card (a GTX 1060's BAR1), which `PLAN.md` §2.1
/// rule 1 says is never where a title's memory goes. Every other type is
/// judged by the driver's own requirement bits, which is all a fallback card
/// can be judged by.
pub fn homes_images(properties: &vk::PhysicalDeviceMemoryProperties, index: u32) -> bool {
    let Some(ty) = properties.memory_types.get(index as usize) else {
        return false;
    };
    let host_visible = ty
        .property_flags
        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
    !host_visible || is_large_bar(properties, index)
}

/// One image's requirements, as the allocator needs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    /// `VkMemoryRequirements::size`, before size classes.
    pub size: u64,
    /// `VkMemoryRequirements::alignment`.
    pub alignment: u64,
    /// `VkPhysicalDeviceLimits::bufferImageGranularity`.
    pub granularity: u64,
    /// The tiling the image is created with.
    pub kind: Kind,
    /// The caller asked for an allocation of its own.
    pub prefers_dedicated: bool,
    /// `VkMemoryDedicatedRequirements::requiresDedicatedAllocation`, which a
    /// driver that says it means it.
    pub dedicated_allocation: bool,
}

impl Request {
    /// The size class a request of `size` bytes occupies: rounded up to
    /// [`CLASS`], and one whole class for a request that rounds to nothing
    /// (Vulkan has no zero-byte binding, and two images at one offset would
    /// alias).
    pub fn class(size: u64) -> u64 {
        // `div_ceil` then a saturating multiply: a `u64::MAX` request answers
        // `u64::MAX` rather than wrapping to a class of zero.
        size.max(1).div_ceil(CLASS).saturating_mul(CLASS)
    }

    /// Whether this request needs an allocation of its own (PLAN §10).
    pub fn dedicated(&self) -> bool {
        self.prefers_dedicated || self.dedicated_allocation || self.size > DEDICATED_ABOVE
    }
}

/// Which block a placement came from: its memory type and its ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Key {
    pub memory_type: u32,
    pub id: u64,
}

/// A range of a block, and the memory that block is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub key: Key,
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
}

/// One block: a reservation of one memory type, and what is placed in it.
pub(crate) struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    allocation: Suballoc,
    /// Offset of every live range, and its size class and tiling, in offset
    /// order: the range on either side of a hole is one query away, and
    /// those two are the only ones a new range can share a page with.
    placed: BTreeMap<u64, (u64, Kind)>,
}

impl Block {
    pub(crate) fn new(memory: vk::DeviceMemory, size: u64) -> Block {
        Block {
            memory,
            size,
            allocation: Suballoc::new(size),
            placed: BTreeMap::new(),
        }
    }

    /// Places `request`, answering its offset, or `None` when this block has
    /// no hole that is both big enough and clear of its neighbours.
    pub(crate) fn place(&mut self, request: &Request) -> Option<u64> {
        let size = Request::class(request.size);
        let alignment = request.alignment.max(1);
        let granularity = request.granularity.max(1);
        // The walk starts at the bottom of the block and restarts after every
        // range it may not share a page with, so no byte is looked at twice.
        let mut floor = 0;
        loop {
            let offset = self.allocation.allocate_from(floor, size, alignment)?;
            let Some(next) = self.clash(offset, size, granularity, request.kind) else {
                self.placed.insert(offset, (size, request.kind));
                return Some(offset);
            };
            // That offset is unusable: give it back before looking higher,
            // or the walk would treat its own attempt as occupied.
            self.allocation.free(offset, size);
            floor = next;
        }
    }

    /// Offset the walk must continue from when a range of `size` bytes at
    /// `offset` would share a `bufferImageGranularity` page with a live range
    /// of another tiling, or `None` when nothing around it conflicts.
    ///
    /// A page is `granularity` bytes aligned to it. Only the two ranges on
    /// either side of the hole can share one with a new range, because the
    /// free list never holds two adjacent spans. A granularity of one byte
    /// conflicts with nothing: no page then holds a byte of two ranges that
    /// do not overlap.
    fn clash(&self, offset: u64, size: u64, granularity: u64, kind: Kind) -> Option<u64> {
        let page = |at: u64| at / granularity * granularity;
        let first = page(offset);
        let last = page(offset + size.saturating_sub(1));
        let mut next: Option<u64> = None;
        for (other, other_size, other_kind) in self.neighbours(offset) {
            if !kind.conflicting(other_kind) {
                continue;
            }
            let (other_first, other_last) = (page(other), page(other + other_size.saturating_sub(1)));
            if other_first > last || other_last < first {
                continue;
            }
            // The first page the two are both in, and the one after it: the
            // next attempt cannot share that page with this range.
            let release = first.max(other_first) + granularity;
            next = Some(next.map_or(release, |n: u64| n.min(release)));
        }
        next
    }

    /// Gives the range at `offset` back, answering whether it was live: the
    /// pool's free, and what makes a hole reusable.
    pub(crate) fn free(&mut self, offset: u64, size: u64) -> bool {
        if !self.allocation.free(offset, size) {
            return false;
        }
        self.placed.remove(&offset);
        true
    }

    /// Whether nothing is placed in it, so the reservation can go back.
    pub(crate) fn is_empty(&self) -> bool {
        self.allocation.reserved() == 0
    }

    /// The live ranges before and after `offset`, with their sizes and
    /// tilings.
    fn neighbours(&self, offset: u64) -> Vec<(u64, u64, Kind)> {
        let mut out = Vec::new();
        if let Some((at, &(size, kind))) = self.placed.range(..offset).next_back() {
            out.push((*at, size, kind));
        }
        if let Some((at, &(size, kind))) = self.placed.range(offset..).next() {
            out.push((*at, size, kind));
        }
        out
    }
}

/// The blocks of the process, by memory type. One lock, as PLAN §10 asks:
/// images are created off the recording path and there is no second
/// allocator to keep in step with.
static POOL: LazyLock<Mutex<Pool>> = LazyLock::new(|| Mutex::new(Pool::default()));

#[derive(Default)]
struct Pool {
    blocks: BTreeMap<Key, Block>,
    next_id: u64,
}

impl Pool {
    /// Bytes of the reservations: what the driver sees as our image blocks.
    fn bytes(&self) -> u64 {
        self.blocks.values().map(|block| block.size).sum()
    }
}

/// What the image allocator holds: blocks, their bytes, and how many of
/// those bytes an image is using — the VRAM waste PLAN §10 asks to measure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub blocks: usize,
    pub bytes: u64,
    pub used: u64,
}

/// What the allocator holds right now.
pub fn stats() -> Stats {
    let pool = POOL.lock();
    Stats {
        blocks: pool.blocks.len(),
        bytes: pool.bytes(),
        used: pool
            .blocks
            .values()
            .map(|block| block.allocation.used())
            .sum(),
    }
}

/// The blocks of `memory_type` with a hole big enough for `want` bytes, the
/// block with the least room left first: PLAN §10's best fit, which fills a
/// block before opening another and so keeps the holes that are left whole.
pub(crate) fn best_fit(blocks: &BTreeMap<Key, Block>, memory_type: u32, want: u64) -> Vec<Key> {
    let mut order: Vec<(u64, Key)> = blocks
        .iter()
        .filter(|(key, block)| {
            key.memory_type == memory_type && block.allocation.largest_free() >= want
        })
        .map(|(key, block)| (block.allocation.largest_free(), *key))
        .collect();
    order.sort();
    order.into_iter().map(|(_, key)| key).collect()
}

/// Places `request` in a block of `memory_type`, making one when no existing
/// block has room, and answers the range and the memory it is in.
///
/// Best fit: of the blocks of this type that could hold the size class, the
/// one with the least room left is tried first. A block whose holes are all
/// blocked by `bufferImageGranularity` is passed over for the next — one
/// stubborn page does not fail the allocation while another block has room.
pub fn place(device: &ash::Device, memory_type: u32, request: &Request) -> Result<Placed, String> {
    let want = Request::class(request.size);
    let mut pool = POOL.lock();
    for key in best_fit(&pool.blocks, memory_type, want) {
        if let Some(block) = pool.blocks.get_mut(&key) {
            if let Some(offset) = block.place(request) {
                return Ok(Placed {
                    key,
                    memory: block.memory,
                    offset,
                    size: want,
                });
            }
        }
    }
    // No block of this type has room, or every hole is blocked: one
    // `VkDeviceMemory` of the block size, split from here on. A class above
    // the block size is its own block, which is why `Request::dedicated`
    // sends everything above 64 MiB elsewhere.
    let size = BLOCK.max(want);
    // SAFETY: the caller's device is live and `memory_type` is a type the
    // image's own requirements allowed.
    let memory = create(device, memory_type, size)?;
    let key = Key {
        memory_type,
        id: pool.next_id,
    };
    pool.next_id += 1;
    let mut block = Block::new(memory, size);
    let Some(offset) = block.place(request) else {
        // A block that cannot hold its own first request would be a leak.
        // SAFETY: the allocation was made just above and is bound to nothing.
        unsafe { device.free_memory(memory, None) };
        return Err(format!(
            "a {size} byte block cannot hold a {want} byte image at alignment {}",
            request.alignment
        ));
    };
    pool.blocks.insert(key, block);
    tracing::debug!(
        memory_type,
        bytes = pool.bytes(),
        blocks = pool.blocks.len(),
        "image block created (VICTORY_IMAGE_BLOCKS=0 allocates per image)"
    );
    Ok(Placed {
        key,
        memory,
        offset,
        size: want,
    })
}

/// Gives a placement back, and a block with no live range left with it: a
/// title that drops its last texture has to see the memory again.
pub fn release(device: &ash::Device, placed: Placed) {
    let mut pool = POOL.lock();
    let Some(block) = pool.blocks.get_mut(&placed.key) else {
        return;
    };
    if block.memory != placed.memory || !block.free(placed.offset, placed.size) {
        tracing::warn!(?placed, "an image block free was refused");
        return;
    }
    if !block.is_empty() {
        return;
    }
    if let Some(block) = pool.blocks.remove(&placed.key) {
        // SAFETY: no live range is left in it, so no image is bound to it.
        unsafe { device.free_memory(block.memory, None) };
        tracing::debug!(
            key = ?placed.key,
            bytes = pool.bytes(),
            blocks = pool.blocks.len(),
            "image block given back"
        );
    }
}

/// A block's `VkDeviceMemory`, at the driver's normal priority: a block is a
/// texture's memory, which the driver may demote before a render target's.
fn create(device: &ash::Device, memory_type: u32, size: u64) -> Result<vk::DeviceMemory, String> {
    let mut hint = crate::budget::Hint::new(crate::budget::level::NORMAL);
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(memory_type);
    let mut info = info;
    info.p_next = hint.link(std::ptr::null());
    // SAFETY: one allocation of a type the adapter reported, with a
    // descriptor and a hint that outlive the call.
    unsafe { device.allocate_memory(&info, None) }
        .map_err(|e| format!("vkAllocateMemory ({size} byte image block, type {memory_type}): {e}"))
}
