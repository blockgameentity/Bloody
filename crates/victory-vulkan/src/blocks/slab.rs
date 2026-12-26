//! Several small images in one 64 KiB class (`VICTORY_IMAGE_SLABS`, on by default; `=0` = whole classes).
//!
//! The pool gives every image whole 64 KiB classes, and the title streams tens of thousands of textures
//! of 64x64 to 256x256 texels: nine of ten need under 52 KiB, a 128x128 BC1 with its mips 12 KiB. At
//! ~50k live images the rounding is over 2 GiB (`image_block_rounding_bytes`), counted as used.
//!
//! A slab is one [`SLAB`] range of a block, placed there like any image, and split into equal slots of
//! one size. An image gets a slot whose offset keeps the alignment the driver asked for, and at least the
//! bytes it asked for; one that asks for 64 KiB alignment, or needs more than the largest slot, takes the old
//! path. A slot goes back when its image is destroyed (`Image::drop`, behind `remap::retire`'s wait for the
//! GPU), a slab when its last slot does. Nothing is moved.

use std::collections::{BTreeMap, BTreeSet};

use super::{CLASS, Key, Kind, Placed, Request, size_class};

/// Bytes of a slab: sixteen classes, so a slot size leaves at most 6 % of it over.
pub(super) const SLAB: u64 = 16 * CLASS;
/// Slot sizes are multiples of this, or of the image's alignment where that is larger.
const STEP: u64 = 4096;
const WORDS: usize = (SLAB / STEP / 64) as usize;

/// The slot size `request` takes, or `None` when it belongs in the block itself.
pub(super) fn slot_size(request: &Request) -> Option<u64> {
    let alignment = request.alignment.max(1);
    if request.kind != Kind::Optimal || !alignment.is_power_of_two() || request.dedicated() {
        return None;
    }
    // A multiple of the alignment: slot `n` starts at `n` times this from a 64 KiB boundary.
    let slot = size_class(request.size, STEP.max(alignment));
    (slot < CLASS).then_some(slot)
}

/// What a slab asks of a block, for images like `request`.
pub(super) fn request(request: &Request) -> Request {
    Request { size: SLAB, alignment: CLASS, ..*request }
}

struct Slab {
    /// The range of the block, as the block gave it.
    range: Placed,
    slot: u64,
    live: u32,
    taken: [u64; WORDS],
}

impl Slab {
    fn slots(&self) -> u32 {
        (SLAB / self.slot) as u32
    }

    fn take(&mut self) -> Option<u64> {
        let n = (0..self.slots()).find(|n| self.taken[*n as usize / 64] & (1 << (n % 64)) == 0)?;
        self.taken[n as usize / 64] |= 1 << (n % 64);
        self.live += 1;
        Some(self.range.offset + u64::from(n) * self.slot)
    }

    /// Whether `placed` was a live slot of this slab; it is free after.
    fn give_back(&mut self, placed: &Placed) -> bool {
        let at = placed.offset - self.range.offset;
        let n = at / self.slot;
        let bit = 1u64 << (n % 64);
        if placed.memory != self.range.memory
            || placed.size != self.slot
            || at % self.slot != 0
            || n >= u64::from(self.slots())
            || self.taken[n as usize / 64] & bit == 0
        {
            return false;
        }
        self.taken[n as usize / 64] &= !bit;
        self.live -= 1;
        true
    }
}

/// What became of a range given back.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Back {
    /// It lies in no slab: the block's own.
    NotASlot,
    /// The slab still holds images.
    Kept,
    /// That was the last image: the slab is forgotten and this is its range of the block.
    Emptied(Placed),
}

#[derive(Default)]
pub(super) struct Slabs {
    /// By block and offset in it.
    all: BTreeMap<(Key, u64), Slab>,
    /// Slabs with a free slot, by memory type and slot size, the fullest first.
    open: BTreeMap<(u32, u64), BTreeSet<(u32, Key, u64)>>,
    live: u64,
    live_bytes: u64,
}

impl Slabs {
    /// A slot of `slot` bytes for an image that needs `need`, in the fullest slab that has one.
    pub fn take(&mut self, memory_type: u32, slot: u64, need: u64) -> Option<Placed> {
        let open = self.open.get_mut(&(memory_type, slot))?;
        let (free, key, base) = open.pop_first()?;
        let slab = self.all.get_mut(&(key, base))?;
        let offset = slab.take()?;
        if free > 1 {
            open.insert((free - 1, key, base));
        }
        self.live += 1;
        self.live_bytes += slot;
        Some(Placed { offset, size: slot, need, ..slab.range })
    }

    /// Splits `range`, [`SLAB`] bytes a block just gave, into slots of `slot` bytes.
    pub fn open(&mut self, range: Placed, slot: u64) {
        let slab = Slab { range, slot, live: 0, taken: [0; WORDS] };
        self.open.entry((range.key.memory_type, slot)).or_default().insert((slab.slots(), range.key, range.offset));
        self.all.insert((range.key, range.offset), slab);
    }

    /// Gives a range back; `Err` when it lies in a slab and is no live slot of it (nothing changes).
    pub fn give_back(&mut self, placed: &Placed) -> Result<Back, ()> {
        let Some((&at, slab)) = self.all.range_mut(..=(placed.key, placed.offset)).next_back() else {
            return Ok(Back::NotASlot);
        };
        if at.0 != placed.key || placed.offset >= at.1 + SLAB {
            return Ok(Back::NotASlot);
        }
        let free = slab.slots() - slab.live;
        if !slab.give_back(placed) {
            return Err(());
        }
        self.live -= 1;
        self.live_bytes -= slab.slot;
        let (range, slot, empty) = (slab.range, slab.slot, slab.live == 0);
        let open = self.open.entry((at.0.memory_type, slot)).or_default();
        open.remove(&(free, at.0, at.1));
        if empty {
            self.all.remove(&at);
            return Ok(Back::Emptied(range));
        }
        open.insert((free + 1, at.0, at.1));
        Ok(Back::Kept)
    }

    pub fn count(&self) -> usize {
        self.all.len()
    }

    /// Images in slabs.
    pub fn live(&self) -> u64 {
        self.live
    }

    /// Bytes of the slabs no image holds.
    pub fn free_bytes(&self) -> u64 {
        self.all.len() as u64 * SLAB - self.live_bytes
    }
}
