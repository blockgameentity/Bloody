//! A block allocator for image memory, with no Vulkan handle in it
//! (`PLAN.md` §10, P4).
//!
//! §10 asks for images to stop taking one `vkAllocateMemory` each: a 256 MiB
//! block per memory type, images placed inside it in 64 KiB size classes, an
//! allocation of its own above 64 MiB or when the driver prefers one, blocks
//! opened only when nothing already held has room, holes joined when a range
//! goes back, and a fragmentation report that says what the placement costs.
//!
//! Everything that decides is here, over plain data. A [`Request`] is the
//! size, the alignment, the memory type index and the dedicated flag of an
//! image's memory requirements, and nothing else; no `vk::` type and no
//! device appears in this module, so the rules below are exact on a CPU alone
//! and `image_alloc_tests` proves them without a driver.
//!
//! `bufferImageGranularity` needs no page arithmetic here because only images
//! are placed in these blocks (§10's "images only in these blocks"): every
//! range has the same optimal tiling, and Vulkan separates a linear range
//! from an optimal-tiled one, not two optimal-tiled ones.
//!
//! The device side is [`crate::blocks`], which makes the `VkDeviceMemory` and
//! binds images into the range a [`Placement`] names. The seam is the three
//! constants (re-exported there, so the two cannot drift) and [`Pool`], which
//! a later change puts behind `blocks::place`; until then nothing here runs
//! against a device and no device behaviour moves.

mod pool;

use std::collections::BTreeMap;

pub use pool::{Block, Placement, Pool, Report};

/// The size of one block: one `VkDeviceMemory` of this many bytes, split
/// between the images of one memory type.
pub const BLOCK: u64 = 256 * 1024 * 1024;

/// The smallest size class, and the granularity of every class: a request
/// rounds up to a multiple of it.
pub const CLASS: u64 = 64 * 1024;

/// Above this many bytes an image gets an allocation of its own: one 64 MiB
/// image in a 256 MiB block leaves three quarters of it for others, which is
/// not a block worth keeping.
pub const DEDICATED_ABOVE: u64 = 64 * 1024 * 1024;

/// The three numbers §10 gives a default for. A block size other than
/// [`BLOCK`] is the one a small card or a test changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub block: u64,
    pub class: u64,
    pub dedicated_above: u64,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            block: BLOCK,
            class: CLASS,
            dedicated_above: DEDICATED_ABOVE,
        }
    }
}

impl Config {
    /// The defaults with another block size.
    pub fn with_block(block: u64) -> Config {
        Config {
            block,
            ..Config::default()
        }
    }
}

/// `offset` rounded up to `alignment`, or `None` when that would overflow.
///
/// An alignment of zero (a driver's "no requirement") is one byte, so callers
/// may pass a requirements field straight through.
pub fn align(offset: u64, alignment: u64) -> Option<u64> {
    let alignment = alignment.max(1);
    let remainder = offset % alignment;
    if remainder == 0 {
        return Some(offset);
    }
    offset.checked_add(alignment - remainder)
}

/// The size class a request of `size` bytes occupies: rounded up to `class`,
/// and one whole class for a request that rounds to nothing (Vulkan has no
/// zero-byte binding, and two images at one offset would alias).
///
/// A `u64::MAX` request answers `u64::MAX` rather than wrapping to a class of
/// zero, and a `class` of zero is one byte.
pub fn size_class(size: u64, class: u64) -> u64 {
    let class = class.max(1);
    size.max(1).div_ceil(class).saturating_mul(class)
}

/// One image's requirements, as plain data: `VkMemoryRequirements::size` and
/// `::alignment`, the memory type index the adapter allows the image, and
/// whether the driver (or the caller) asks for an allocation of its own.
///
/// The tiling is not a field: every range in these blocks is an optimal-tiled
/// image, which is what keeps `bufferImageGranularity` out of the arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub size: u64,
    pub alignment: u64,
    pub memory_type: u32,
    /// `prefersDedicatedAllocation || requiresDedicatedAllocation`, or the
    /// caller's own request.
    pub dedicated: bool,
}

impl Request {
    /// A request that shares a block.
    pub fn new(size: u64, alignment: u64, memory_type: u32) -> Request {
        Request {
            size,
            alignment,
            memory_type,
            dedicated: false,
        }
    }

    /// The same request, with the driver's or the caller's dedicated answer.
    pub fn dedicated(self) -> Request {
        Request {
            dedicated: true,
            ..self
        }
    }

    /// The class this request occupies under `config`.
    pub fn class(&self, config: Config) -> u64 {
        size_class(self.size, config.class)
    }
}

/// A byte range inside a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub size: u64,
}

impl Span {
    /// The first offset after the range.
    pub fn end(self) -> u64 {
        self.offset.saturating_add(self.size)
    }
}

/// One block's arithmetic: which offset a size goes to, and what goes back.
///
/// No lock and no device, hence no hidden state: the caller owns it ([`Pool`]
/// does), which is what makes every rule here testable on a CPU.
#[derive(Clone, Debug)]
pub struct Arena {
    capacity: u64,
    /// Non-overlapping, sorted by offset, never adjacent: a free joins its
    /// neighbours, so a walk sees each hole once and whole.
    free: Vec<Span>,
    /// Live ranges by offset, so a second free of one range is refused.
    live: BTreeMap<u64, u64>,
}

impl Arena {
    /// A reservation of `capacity` bytes, all of it free. A zero capacity is
    /// legal: every request then fails, which is what a refused block would
    /// look like.
    pub fn new(capacity: u64) -> Arena {
        let free = if capacity == 0 {
            Vec::new()
        } else {
            vec![Span {
                offset: 0,
                size: capacity,
            }]
        };
        Arena {
            capacity,
            free,
            live: BTreeMap::new(),
        }
    }

    /// The size of the reservation.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Places `size` bytes at an `alignment` byte boundary, answering the
    /// offset or `None` when no hole fits.
    ///
    /// Best fit: the hole that will be left with the least free space wins,
    /// and the lowest offset breaks a tie, so a block is used up from the
    /// bottom and its leftovers stay as large as they can be. The head an
    /// alignment leaves in front of a range stays free, so a later free can
    /// join it back.
    pub fn allocate(&mut self, size: u64, alignment: u64) -> Option<u64> {
        self.allocate_from(0, size, alignment)
    }

    /// [`Arena::allocate`] from `floor` upward: what a caller asks when a
    /// placement it already tried failed a rule of its own and it wants the
    /// next one. A hole that straddles `floor` is used from `floor`.
    pub fn allocate_from(&mut self, floor: u64, size: u64, alignment: u64) -> Option<u64> {
        let size = size.max(1);
        let alignment = alignment.max(1);
        let mut best: Option<(usize, u64, u64)> = None;
        for (index, span) in self.free.iter().enumerate() {
            let Some(start) = align(span.offset.max(floor), alignment) else {
                continue;
            };
            let Some(end) = start.checked_add(size) else {
                continue;
            };
            if end > span.end() {
                continue;
            }
            let waste = span.size - size;
            let smaller = match best {
                Some((_, _, least)) => waste < least,
                None => true,
            };
            if smaller {
                best = Some((index, start, waste));
            }
        }
        let (index, start, _) = best?;
        let span = self.free.remove(index);
        let end = start + size;
        let head = Span {
            offset: span.offset,
            size: start - span.offset,
        };
        let tail = Span {
            offset: end,
            size: span.end() - end,
        };
        let mut at = index;
        for piece in [head, tail] {
            if piece.size > 0 {
                self.free.insert(at, piece);
                at += 1;
            }
        }
        self.live.insert(start, size);
        Some(start)
    }

    /// Gives back the range an [`Arena::allocate`] answered, joining it with
    /// the free spans either side.
    ///
    /// Answers `false`, and changes nothing, when the range is not live: a
    /// double free, a range never handed out, or part of one instead of the
    /// whole.
    pub fn free(&mut self, offset: u64, size: u64) -> bool {
        let size = size.max(1);
        if self.live.get(&offset) != Some(&size) {
            return false;
        }
        self.live.remove(&offset);
        let at = self
            .free
            .binary_search_by_key(&offset, |span| span.offset)
            .unwrap_or_else(|at| at);
        self.free.insert(at, Span { offset, size });
        self.coalesce();
        true
    }

    /// Joins every pair of free spans that touch. The list is sorted and
    /// non-overlapping, so one pass is enough.
    fn coalesce(&mut self) {
        let mut merged: Vec<Span> = Vec::with_capacity(self.free.len());
        for span in self.free.drain(..) {
            match merged.last_mut() {
                Some(last) if span.offset <= last.end() => {
                    let end = last.end().max(span.end());
                    *last = Span {
                        offset: last.offset,
                        size: end - last.offset,
                    };
                }
                _ => merged.push(span),
            }
        }
        self.free = merged;
    }

    /// How many live ranges there are: zero means the block can go back.
    pub fn reserved(&self) -> usize {
        self.live.len()
    }

    /// Bytes handed out and not given back.
    pub fn used(&self) -> u64 {
        self.live.values().sum()
    }

    /// Bytes free.
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|span| span.size).sum()
    }

    /// The largest request the block could serve right now: what
    /// fragmentation costs, since total free may be large while no single
    /// span is.
    pub fn largest_free(&self) -> u64 {
        self.free.iter().map(|span| span.size).max().unwrap_or(0)
    }

    /// How many free spans there are: one is a block with nothing lost.
    pub fn holes(&self) -> usize {
        self.free.len()
    }

    /// The holes, in offset order.
    pub fn free_spans(&self) -> &[Span] {
        &self.free
    }
}
