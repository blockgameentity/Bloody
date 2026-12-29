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

pub(crate) mod large;
pub(crate) mod policy;
#[cfg(test)]
mod replay_tests;
mod memory_types;
mod slab;
#[cfg(test)]
mod slab_tests;
mod trim;

pub use large::{LARGE_IMAGE_MIN_BYTES, LargeStats, enabled as large_rt_blocks_enabled, large_stats, parse_large_rt_blocks};
pub use memory_types::{heap_bytes, homes_images, is_large_bar, is_uma, is_uma_for_device};
pub use policy::{BudgetProfile, GpuClass, configure_budget_profile, mem_slim_v3, parse_mem_slim_v3};
use policy::Policy;
pub use trim::{TrimStats, trim_empty, trim_stats};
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
    /// Bytes the image asked for; `size` is what the rounding made of it.
    pub need: u64,
}

/// One block: a reservation of one memory type, and what is placed in it.
pub(crate) struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    large: bool,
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
            large: false,
            allocation: Arena::new(size),
            placed: BTreeMap::new(),
        }
    }

    pub(crate) fn new_large(memory: vk::DeviceMemory, size: u64) -> Block {
        Block { large: true, ..Block::new(memory, size) }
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
static CREATE_GATES: [Mutex<()>; vk::MAX_MEMORY_TYPES] =
    [const { Mutex::new(()) }; vk::MAX_MEMORY_TYPES];

fn create_gate_for(memory_type: u32) -> &'static Mutex<()> {
    let idx = (memory_type as usize).min(CREATE_GATES.len() - 1);
    &CREATE_GATES[idx]
}

#[derive(Default)]
struct Pool {
    blocks: BTreeMap<Key, Block>,
    slabs: slab::Slabs,
    /// Bytes the live images asked for.
    needed: u64,
    next_id: u64,
    /// Blocks given back: `next_id - freed` are held.
    freed: u64,
    /// Cumulative bytes of all blocks returned to the driver (via `release` and `trim_empty`).
    freed_bytes: u64,
    blocks_trimmed: u64,
    blocks_trimmed_bytes: u64,
    slabs_trimmed: u64,
    slabs_trimmed_bytes: u64,
    large_made: u64,
    large_freed: u64,
    large_freed_bytes: u64,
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

    /// A place for `request` in what the pool holds already.
    fn find_with(&mut self, memory_type: u32, request: &Request, policy: &Policy, large_on: bool) -> Option<Placed> {
        let slot = policy.slot(request);
        if large::should_segregate(large_on, request, slot) {
            return None;
        }
        let ask = policy.ask(request);
        let placed = match slot.and_then(|slot| self.slabs.take(memory_type, slot, request.size)) {
            Some(placed) => placed,
            None => {
                let range = try_place_existing(self, memory_type, size_class(ask.size, CLASS), &ask, policy.order)?;
                self.hand_out(range, slot, request)?
            }
        };
        self.needed += placed.need;
        Some(placed)
    }

    #[cfg(test)]
    fn find(&mut self, memory_type: u32, request: &Request, policy: &Policy) -> Option<Placed> {
        self.find_with(memory_type, request, policy, false)
    }

    /// Adds `block`, in which `request` fits, and places it there.
    fn grow_with(&mut self, memory_type: u32, block: Block, request: &Request, policy: &Policy, is_large: bool) -> Option<Placed> {
        let ask = policy.ask(request);
        let key = self.insert(memory_type, block);
        if is_large {
            self.large_made += 1;
        }
        let range = place_in(self, key, size_class(ask.size, CLASS), &ask)?;
        let placed = self.hand_out(range, policy.slot(request), request)?;
        self.needed += placed.need;
        Some(placed)
    }

    #[cfg(test)]
    fn grow(&mut self, memory_type: u32, block: Block, request: &Request, policy: &Policy) -> Option<Placed> {
        self.grow_with(memory_type, block, request, policy, false)
    }

    /// Takes back a block just added in which nothing could be placed.
    fn forget_empty(&mut self, memory: vk::DeviceMemory) {
        self.blocks.retain(|_, block| block.memory != memory);
    }

    /// The image's part of a range a block gave: all of it, or the first slot of a new slab.
    fn hand_out(&mut self, range: Placed, slot: Option<u64>, request: &Request) -> Option<Placed> {
        let Some(slot) = slot else { return Some(range) };
        self.slabs.open(range, slot);
        self.slabs.take(range.key.memory_type, slot, request.size)
    }

    /// Gives a range back, answering its block when that was the last range in it, or `Err` when the
    /// range is not live.
    fn give_back(&mut self, placed: &Placed) -> Result<Option<Block>, ()> {
        let range = match self.slabs.give_back(placed)? {
            slab::Back::Kept => {
                self.needed -= placed.need;
                return Ok(None);
            }
            slab::Back::Emptied(range) => range,
            slab::Back::NotASlot => *placed,
        };
        let block = self.blocks.get_mut(&range.key).ok_or(())?;
        if block.memory != range.memory || !block.free(range.offset, range.size) {
            return Err(());
        }
        self.needed -= placed.need;
        if !block.is_empty() {
            return Ok(None);
        }
        self.freed += 1;
        let block = self.blocks.remove(&range.key);
        if let Some(ref b) = block {
            self.freed_bytes = self.freed_bytes.saturating_add(b.size);
            if b.large {
                self.large_freed += 1;
                self.large_freed_bytes = self.large_freed_bytes.saturating_add(b.size);
            }
        }
        Ok(block)
    }

    fn stats(&self) -> Stats {
        let bytes = self.bytes();
        let placed: u64 = self.blocks.values().map(|block| block.allocation.used()).sum();
        let slab_free = self.slabs.free_bytes();
        Stats {
            blocks: self.blocks.len(),
            bytes,
            used: placed - slab_free,
            needed: self.needed,
            slab_free,
            block_holes: bytes.saturating_sub(placed),
            slabs: self.slabs.count(),
            slab_images: self.slabs.live(),
            small: self.blocks.values().filter(|block| block.size < BLOCK).count(),
            made: self.next_id,
            freed: self.freed,
        }
    }
}

/// What the image allocator holds: blocks, their bytes, and how many of
/// those bytes an image is using — the VRAM waste PLAN §10 asks to measure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub blocks: usize,
    pub bytes: u64,
    pub used: u64,
    /// Bytes the live images asked the driver for: `used` less this is what rounding to a class costs.
    pub needed: u64,
    /// Free slot bytes inside open slabs (part of `bytes - used` slack).
    pub slab_free: u64,
    /// Unallocated hole bytes inside blocks (part of `bytes - used` slack).
    pub block_holes: u64,
    /// Slabs ([`slab`]) and the images in them.
    pub slabs: usize,
    pub slab_images: u64,
    /// Blocks smaller than [`BLOCK`] among `blocks` ([`policy`]).
    pub small: usize,
    /// Blocks made and given back since the start.
    pub made: u64,
    pub freed: u64,
}

/// What the allocator holds right now.
pub fn stats() -> Stats {
    POOL_WAIT.lock(&POOL).stats()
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
            key.memory_type == memory_type && !block.large && block.allocation.largest_free() >= want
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
            key.memory_type == memory_type && !block.large && block.allocation.largest_free() >= want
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
        need: request.size,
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
    let policy: Policy = policy::current();
    let large_on = large::enabled();
    let is_large = large::should_segregate(large_on, request, policy.slot(request));
    let want = size_class(policy.ask(request).size, CLASS);
    if !is_large {
        let mut pool = POOL_WAIT.lock(&POOL);
        if let Some(placed) = pool.find_with(memory_type, request, &policy, large_on) {
            return Ok(placed);
        }
    }
    let creating = GATE_WAIT.lock(create_gate_for(memory_type));
    let size = if is_large {
        want
    } else {
        let mut pool = POOL_WAIT.lock(&POOL);
        if let Some(placed) = pool.find_with(memory_type, request, &policy, large_on) {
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
    let mut pool = POOL_WAIT.lock(&POOL);
    let block = if is_large { Block::new_large(memory, size) } else { Block::new(memory, size) };
    let grown = pool.grow_with(memory_type, block, request, &policy, is_large);
    let Some(placed) = grown else {
        pool.forget_empty(memory);
        drop(pool);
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
    tracing::debug!(
        memory_type,
        size,
        bytes = pool.bytes(),
        blocks = pool.blocks.len(),
        "image block created (VICTORY_IMAGE_BLOCKS=0 allocates per image)"
    );
    Ok(placed)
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
#[path = "blocks/gate_tests.rs"]
mod gate_tests;
