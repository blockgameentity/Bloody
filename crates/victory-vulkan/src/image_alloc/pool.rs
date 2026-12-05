//! The pool: blocks of one memory type, a best fit over them, and the
//! fragmentation report (`PLAN.md` §10).
//!
//! A block is opened only when no block already held has a hole that both
//! fits the request's size class and lines up with its alignment, so the
//! number of `VkDeviceMemory` reservations follows the images' appetite and
//! not their count.

use std::collections::BTreeMap;

use super::{Arena, Config, Request, size_class};

/// One block as the report sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub id: u64,
    pub memory_type: u32,
    pub capacity: u64,
    pub used: u64,
    pub free: u64,
    /// The largest single request this block could serve.
    pub largest_free: u64,
    /// How many free spans it has: one is nothing lost.
    pub holes: usize,
}

/// Where one image's memory is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// A range of a block shared with other images.
    Shared {
        block: u64,
        memory_type: u32,
        offset: u64,
        size: u64,
    },
    /// An allocation of the image's own, named so a second free of it is
    /// refused like a second free of a range.
    Dedicated {
        reservation: u64,
        memory_type: u32,
        size: u64,
    },
}

impl Placement {
    /// The memory type index the range must be bound in.
    pub fn memory_type(&self) -> u32 {
        match self {
            Placement::Shared { memory_type, .. } | Placement::Dedicated { memory_type, .. } => {
                *memory_type
            }
        }
    }

    /// The bytes the placement holds.
    pub fn size(&self) -> u64 {
        match self {
            Placement::Shared { size, .. } | Placement::Dedicated { size, .. } => *size,
        }
    }

    /// The block it is in, or `None` for a dedicated allocation.
    pub fn block(&self) -> Option<u64> {
        match self {
            Placement::Shared { block, .. } => Some(*block),
            Placement::Dedicated { .. } => None,
        }
    }
}

/// What the pool holds, and what its placement costs: §10's "VRAM waste".
///
/// Every number is a sum over the blocks in creation order, so two runs of
/// the same requests report the same bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub blocks: Vec<Block>,
    /// Bytes of the reservations.
    pub bytes: u64,
    /// Bytes an image is using of them.
    pub used: u64,
    /// [`Report::bytes`] less [`Report::used`].
    pub free: u64,
    pub largest_free: u64,
    /// Free spans over all blocks.
    pub holes: usize,
    pub dedicated_count: usize,
    pub dedicated_bytes: u64,
    /// Free bytes outside the largest free span, per mille of all free
    /// bytes: 0 is one hole and nothing lost, 1000 would be free bytes that
    /// are not one usable range.
    pub fragmented_per_mille: u64,
}

impl Placement {
    /// The own allocation's identity, or `None` for a shared range.
    pub fn reservation(&self) -> Option<u64> {
        match self {
            Placement::Dedicated { reservation, .. } => Some(*reservation),
            Placement::Shared { .. } => None,
        }
    }
}

impl Report {
    /// Reservation bytes no image is using, dedicated allocations excluded.
    pub fn waste(&self) -> u64 {
        self.bytes.saturating_sub(self.used)
    }
}

/// One block and the block's own arithmetic.
#[derive(Clone, Debug)]
struct Held {
    id: u64,
    memory_type: u32,
    arena: Arena,
}

/// Every block of a process, by memory type, and how much is dedicated.
///
/// The caller owns the lock: a device side holds this in a
/// `parking_lot::Mutex` per memory type (`PLAN.md` §10), and the allocation
/// path is off the recording path, so one lock is enough.
#[derive(Clone, Debug)]
pub struct Pool {
    config: Config,
    blocks: Vec<Held>,
    next_id: u64,
    /// Every own allocation by identity: what makes its free answerable.
    dedicated: BTreeMap<u64, (u32, u64)>,
}

impl Pool {
    /// A pool with `config`'s numbers. A class of zero becomes one byte and a
    /// block smaller than a class grows to it, so no configuration can make
    /// the arithmetic below divide by zero or refuse its own first request.
    pub fn new(config: Config) -> Pool {
        let class = config.class.max(1);
        Pool {
            config: Config {
                block: config.block.max(class),
                class,
                dedicated_above: config.dedicated_above,
            },
            blocks: Vec::new(),
            next_id: 0,
            dedicated: BTreeMap::new(),
        }
    }

    /// The numbers in force, after [`Pool::new`]'s normalisation.
    pub fn config(&self) -> Config {
        self.config
    }

    /// Places one image, opening a block only when nothing already held has
    /// a hole that fits and lines up.
    ///
    /// Infallible by construction: a new block is sized `max(block, class,
    /// alignment)`, so its own first range always fits at offset zero.
    pub fn allocate(&mut self, request: &Request) -> Placement {
        if request.dedicated || request.size > self.config.dedicated_above {
            let size = request.size.max(1);
            let reservation = self.next_id;
            self.next_id += 1;
            self.dedicated
                .insert(reservation, (request.memory_type, size));
            return Placement::Dedicated {
                reservation,
                memory_type: request.memory_type,
                size,
            };
        }
        let want = size_class(request.size, self.config.class);
        let alignment = request.alignment.max(1);
        // Best fit over the blocks of this type: the one with the least room
        // left that could hold the class is tried first, so a block is filled
        // before another is opened and the holes that are left stay whole.
        let mut order: Vec<(u64, u64, usize)> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, held)| {
                held.memory_type == request.memory_type && held.arena.largest_free() >= want
            })
            .map(|(index, held)| (held.arena.largest_free(), held.id, index))
            .collect();
        order.sort();
        for (_, _, index) in order {
            if let Some(offset) = self.blocks[index].arena.allocate(want, alignment) {
                return Placement::Shared {
                    block: self.blocks[index].id,
                    memory_type: request.memory_type,
                    offset,
                    size: want,
                };
            }
        }
        let capacity = self.config.block.max(want).max(alignment);
        let mut arena = Arena::new(capacity);
        let offset = arena
            .allocate(want, alignment)
            .expect("a block sized for its own first class holds it at zero");
        let id = self.next_id;
        self.next_id += 1;
        let memory_type = request.memory_type;
        self.blocks.push(Held {
            id,
            memory_type,
            arena,
        });
        Placement::Shared {
            block: id,
            memory_type,
            offset,
            size: want,
        }
    }

    /// Gives a placement back, and a block with its last range with it: a
    /// title that drops its last texture has to see the memory again.
    ///
    /// Answers `false`, changing nothing, for a range that is not live or a
    /// block that is gone.
    pub fn free(&mut self, placement: Placement) -> bool {
        match placement {
            Placement::Dedicated {
                reservation, size, ..
            } => match self.dedicated.remove(&reservation) {
                Some((_, held)) if held == size => true,
                Some((memory_type, held)) => {
                    // Not this allocation's size: put it back untouched.
                    self.dedicated.insert(reservation, (memory_type, held));
                    false
                }
                None => false,
            },
            Placement::Shared {
                block,
                memory_type,
                offset,
                size,
            } => {
                let Some(index) = self
                    .blocks
                    .iter()
                    .position(|held| held.id == block && held.memory_type == memory_type)
                else {
                    return false;
                };
                if !self.blocks[index].arena.free(offset, size) {
                    return false;
                }
                if self.blocks[index].arena.reserved() == 0 {
                    self.blocks.remove(index);
                }
                true
            }
        }
    }

    /// What the pool holds right now, in creation order.
    pub fn report(&self) -> Report {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for held in &self.blocks {
            let arena = &held.arena;
            blocks.push(Block {
                id: held.id,
                memory_type: held.memory_type,
                capacity: arena.capacity(),
                used: arena.used(),
                free: arena.free_bytes(),
                largest_free: arena.largest_free(),
                holes: arena.holes(),
            });
        }
        let bytes: u64 = blocks.iter().map(|block| block.capacity).sum();
        let used: u64 = blocks.iter().map(|block| block.used).sum();
        let free = bytes - used;
        let largest_free = blocks
            .iter()
            .map(|block| block.largest_free)
            .max()
            .unwrap_or(0);
        Report {
            holes: blocks.iter().map(|block| block.holes).sum(),
            blocks,
            bytes,
            used,
            free,
            largest_free,
            dedicated_count: self.dedicated.len(),
            dedicated_bytes: self.dedicated.values().map(|(_, size)| *size).sum(),
            fragmented_per_mille: if free == 0 {
                0
            } else {
                (free - largest_free).saturating_mul(1000) / free
            },
        }
    }
}
