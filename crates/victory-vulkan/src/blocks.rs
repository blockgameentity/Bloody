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
//! The placement itself is [`crate::image_alloc`]'s arithmetic -- the size
//! classes, the best fit over a block and the joining of frees -- which is
//! pure and proved on a CPU alone (`image_alloc_tests`). This module adds
//! only what needs a device: the `VkDeviceMemory` behind a block and the
//! `bufferImageGranularity` page, because a buffer and a `LINEAR` image share
//! this pool's type even though §10 puts only images in these blocks.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use ash::vk;
use parking_lot::Mutex;

pub(crate) mod policy;
#[cfg(test)]
mod replay_tests;

use policy::Policy;
use crate::vram_ledger::Ledger as _;

/// One block's numbers: [`crate::image_alloc`] owns them, so the portable
/// allocator and this device side cannot disagree about what a block is.
pub use crate::image_alloc::{Arena, BLOCK, CLASS, DEDICATED_ABOVE, size_class};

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
        .filter(|ty| {
            ty.property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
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

/// Whether the adapter has unified memory (an APU such as the Steam Deck's
/// Van Gogh under RADV): a `DEVICE_LOCAL | HOST_VISIBLE` type exists and every
/// device-local type shares its heap with such a type (RADV lists a plain
/// `DEVICE_LOCAL` type on the same heap as the visible one when there is no
/// dedicated VRAM). Then "VRAM placement" copies RAM to RAM and should stay
/// off, and title memory should be imported or aliased rather than copied.
/// Detection only (`docs/design/steamdeck.md`); nothing consumes it yet.
pub fn is_uma(properties: &vk::PhysicalDeviceMemoryProperties) -> bool {
    let types = &properties.memory_types[..properties.memory_type_count as usize];
    let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let hv = vk::MemoryPropertyFlags::HOST_VISIBLE;
    let visible_heaps: Vec<u32> = types
        .iter()
        .filter(|t| t.property_flags.contains(dl | hv))
        .map(|t| t.heap_index)
        .collect();
    !visible_heaps.is_empty()
        && types
            .iter()
            .filter(|t| t.property_flags.contains(dl))
            .all(|t| visible_heaps.contains(&t.heap_index))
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
    allocation: Arena,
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
            allocation: Arena::new(size),
            placed: BTreeMap::new(),
        }
    }

    /// Places `request`, answering its offset, or `None` when this block has
    /// no hole that is both big enough and clear of its neighbours.
    pub(crate) fn place(&mut self, request: &Request) -> Option<u64> {
        let size = size_class(request.size, CLASS);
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
            let (other_first, other_last) =
                (page(other), page(other + other_size.saturating_sub(1)));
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
/// Serializes new block creation (`vkAllocateMemory`) without holding `POOL`
/// across the driver allocation, so `release()` and block hits never stall.
static POOL_WAIT: crate::waitstat::Stat = crate::waitstat::Stat::lock_named("block_pool");
static GATE_WAIT: crate::waitstat::Stat = crate::waitstat::Stat::lock_named("block_create_gate");
/// `vkAllocateMemory` of a whole new image block (`dur.block_alloc.*`).
static BLOCK_ALLOC: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("block_alloc");
static CREATE_GATES: [Mutex<()>; vk::MAX_MEMORY_TYPES as usize] =
    [const { Mutex::new(()) }; vk::MAX_MEMORY_TYPES as usize];

fn create_gate_for(memory_type: u32) -> &'static Mutex<()> {
    let idx = (memory_type as usize).min(CREATE_GATES.len() - 1);
    &CREATE_GATES[idx]
}

#[derive(Default)]
struct Pool {
    blocks: BTreeMap<Key, Block>,
    next_id: u64,
    /// Blocks given back: `next_id - freed` are held.
    freed: u64,
}

impl Pool {
    /// Bytes of the reservations: what the driver sees as our image blocks.
    fn bytes(&self) -> u64 {
        self.blocks.values().map(|block| block.size).sum()
    }

    /// Bytes of the reservations of one memory type.
    fn reserved(&self, memory_type: u32) -> u64 {
        self.blocks
            .iter()
            .filter(|(key, _)| key.memory_type == memory_type)
            .map(|(_, block)| block.size)
            .sum()
    }

    fn insert(&mut self, memory_type: u32, block: Block) -> Key {
        let key = Key {
            memory_type,
            id: self.next_id,
        };
        self.next_id += 1;
        self.blocks.insert(key, block);
        key
    }

    /// Gives a range back, answering its block when that was the last range in it, or `Err` when the
    /// range is not live.
    fn give_back(&mut self, placed: &Placed) -> Result<Option<Block>, ()> {
        let block = self.blocks.get_mut(&placed.key).ok_or(())?;
        if block.memory != placed.memory || !block.free(placed.offset, placed.size) {
            return Err(());
        }
        if !block.is_empty() {
            return Ok(None);
        }
        self.freed += 1;
        Ok(self.blocks.remove(&placed.key))
    }
}

/// What the image allocator holds: blocks, their bytes, and how many of
/// those bytes an image is using — the VRAM waste PLAN §10 asks to measure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub blocks: usize,
    pub bytes: u64,
    pub used: u64,
    /// Blocks smaller than [`BLOCK`] among `blocks` ([`policy`]).
    pub small: usize,
    /// Blocks made and given back since the start.
    pub made: u64,
    pub freed: u64,
}

/// What the allocator holds right now.
pub fn stats() -> Stats {
    let pool = POOL_WAIT.lock(&POOL);
    Stats {
        blocks: pool.blocks.len(),
        bytes: pool.bytes(),
        used: pool
            .blocks
            .values()
            .map(|block| block.allocation.used())
            .sum(),
        small: pool.blocks.values().filter(|block| block.size < BLOCK).count(),
        made: pool.next_id,
        freed: pool.freed,
    }
}

/// The blocks of `memory_type` with a hole big enough for `want` bytes, in the order `order` tries
/// them ([`policy::Order::Tightest`]: the least room left first, PLAN §10's best fit).
pub(crate) fn best_fit(
    blocks: &BTreeMap<Key, Block>,
    memory_type: u32,
    want: u64,
    order: policy::Order,
) -> Vec<Key> {
    let mut found: Vec<(u64, Key)> = blocks
        .iter()
        .filter(|(key, block)| {
            key.memory_type == memory_type && block.allocation.largest_free() >= want
        })
        .map(|(key, block)| order.rank(*key, block))
        .collect();
    found.sort_unstable();
    found.into_iter().map(|(_, key)| key).collect()
}

fn try_place_existing(
    pool: &mut Pool,
    memory_type: u32,
    want: u64,
    request: &Request,
    order: policy::Order,
) -> Option<Placed> {
    // Fast path: find and try the single best block with zero allocations.
    let (_, first) = pool
        .blocks
        .iter()
        .filter(|(key, block)| {
            key.memory_type == memory_type && block.allocation.largest_free() >= want
        })
        .map(|(key, block)| order.rank(*key, block))
        .min()?;
    if let Some(placed) = place_in(pool, first, want, request) {
        return Some(placed);
    }
    // Slow path: that block was blocked by `bufferImageGranularity`; try the other candidates.
    best_fit(&pool.blocks, memory_type, want, order)
        .into_iter()
        .filter(|key| *key != first)
        .find_map(|key| place_in(pool, key, want, request))
}

fn place_in(pool: &mut Pool, key: Key, want: u64, request: &Request) -> Option<Placed> {
    let block = pool.blocks.get_mut(&key)?;
    let offset = block.place(request)?;
    Some(Placed {
        key,
        memory: block.memory,
        offset,
        size: want,
    })
}

/// Places `request` in a block of `memory_type`, making one when no existing
/// block has room, and answers the range and the memory it is in.
///
/// Of the blocks of this type that could hold the size class, the one [`policy::Order`]
/// ranks first is tried first. A block whose holes are all
/// blocked by `bufferImageGranularity` is passed over for the next — one
/// stubborn page does not fail the allocation while another block has room.
pub fn place(device: &ash::Device, memory_type: u32, request: &Request) -> Result<Placed, String> {
    let want = size_class(request.size, CLASS);
    let policy: Policy = policy::current();
    {
        let mut pool = POOL_WAIT.lock(&POOL);
        if let Some(placed) = try_place_existing(&mut pool, memory_type, want, request, policy.order) {
            return Ok(placed);
        }
    }
    let creating = GATE_WAIT.lock(create_gate_for(memory_type));
    let size = {
        let mut pool = POOL_WAIT.lock(&POOL);
        if let Some(placed) = try_place_existing(&mut pool, memory_type, want, request, policy.order) {
            return Ok(placed);
        }
        policy.block_size(pool.reserved(memory_type), want)
    };
    // No block of this type has room, or every hole is blocked: allocate one
    // `VkDeviceMemory` outside `POOL` so existing frees/hits never wait on
    // `vkAllocateMemory`.
    // SAFETY: the caller's device is live and `memory_type` is a type the
    // image's own requirements allowed.
    let memory = {
        let _t = BLOCK_ALLOC.time();
        create(device, memory_type, size)?
    };
    let mut block = Block::new(memory, size);
    let Some(offset) = block.place(request) else {
        // Release the per-type gate before freeing the rejected driver allocation.
        drop(creating);
        // A block that cannot hold its own first request would be a leak.
        // SAFETY: the allocation was made just above and is bound to nothing.
        unsafe { device.free_counted(memory) };
        return Err(format!(
            "a {size} byte block cannot hold a {want} byte image at alignment {}",
            request.alignment
        ));
    };
    let mut pool = POOL_WAIT.lock(&POOL);
    let key = pool.insert(memory_type, block);
    tracing::debug!(
        memory_type,
        size,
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
    // `vkFreeMemory` of a 256 MiB block takes the driver milliseconds: it runs after `POOL` is
    // released, so a placement or another image's drop is not stuck behind it (`image_create`
    // p99 8 ms and max 3 s in `b13` while its p50 was 26 us).
    let emptied = {
        let mut pool = POOL_WAIT.lock(&POOL);
        if !pool.blocks.contains_key(&placed.key) {
            return;
        }
        let Ok(emptied) = pool.give_back(&placed) else {
            tracing::warn!(?placed, "an image block free was refused");
            return;
        };
        if emptied.is_some() {
            tracing::debug!(
                key = ?placed.key,
                bytes = pool.bytes(),
                blocks = pool.blocks.len(),
                "image block given back"
            );
        }
        emptied
    };
    if let Some(block) = emptied {
        // SAFETY: no live range is left in it, so no image is bound to it.
        unsafe { device.free_counted(block.memory) };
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
    unsafe { device.allocate_named(&info, "image_block") }
        .map_err(|e| format!("vkAllocateMemory ({size} byte image block, type {memory_type}): {e}"))
}

#[cfg(test)]
mod gate_tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn create_gates_are_independent_per_memory_type() {
        let g0 = create_gate_for(0);
        let g1 = create_gate_for(1);
        assert!(!std::ptr::eq(g0, g1));
        assert!(std::ptr::eq(g0, create_gate_for(0)));
        assert!(std::ptr::eq(
            create_gate_for(vk::MAX_MEMORY_TYPES as u32 + 4),
            create_gate_for(vk::MAX_MEMORY_TYPES as u32 - 1)
        ));
    }

    #[test]
    fn try_place_existing_picks_tightest_fit_and_skips_other_types() {
        let mut pool = Pool::default();
        let k_big = Key { memory_type: 1, id: 0 };
        let k_tight = Key { memory_type: 1, id: 1 };
        let k_other = Key { memory_type: 2, id: 2 };
        let mut big = Block::new(vk::DeviceMemory::from_raw(1), 8 * CLASS);
        let mut tight = Block::new(vk::DeviceMemory::from_raw(2), 4 * CLASS);
        let other = Block::new(vk::DeviceMemory::from_raw(3), 2 * CLASS);
        let req = Request {
            size: CLASS,
            alignment: 1,
            granularity: 1,
            kind: Kind::Optimal,
            dedicated_allocation: false,
            prefers_dedicated: false,
        };
        assert!(big.place(&req).is_some());
        assert!(tight.place(&req).is_some());
        pool.blocks.insert(k_big, big);
        pool.blocks.insert(k_tight, tight);
        pool.blocks.insert(k_other, other);

        let placed = try_place_existing(&mut pool, 1, CLASS, &req, policy::Order::Tightest).expect("placed");
        assert_eq!(placed.key, k_tight);
        let placed = try_place_existing(&mut pool, 1, CLASS, &req, policy::Order::Oldest).expect("placed");
        assert_eq!(placed.key, k_big, "the block made first");
    }
}
