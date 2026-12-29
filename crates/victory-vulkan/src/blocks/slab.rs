//! Several small images in one 64 KiB class (`VICTORY_IMAGE_SLABS`, on by default; `=0` = whole classes).
//!
//! The pool gives every image whole 64 KiB classes, and the title streams tens of thousands of textures
//! of 64x64 to 256x256 texels: nine of ten need under 52 KiB, a 128x128 BC1 with its mips 12 KiB. At
//! ~50k live images the rounding is over 2 GiB (`image_block_rounding_bytes`), counted as used.
//!
//! A slab is one range of a block, placed there like any image, and split into equal slots of one
//! size. An image gets a slot whose offset keeps the alignment the driver asked for, and at least
//! the bytes it asked for; one that asks for 64 KiB alignment, or needs more than the largest slot,
//! takes the old path. A slot goes back when its image is destroyed (`Image::drop`, behind
//! `remap::retire`'s wait for the GPU), a slab when its last slot does. Nothing is moved.
//!
//! With `VICTORY_IMAGE_SLABS_MEDIUM=1` (or `VICTORY_VRAM_TRIM=1`), optimal non-dedicated images in
//! `[64 KiB, 512 KiB)` whose driver alignment is below 64 KiB also use slabs sized to an exact
//! multiple of 64 KiB (0 % slab tail waste for 8 KiB / 16 KiB steps), cutting the remaining
//! `image_block_rounding_bytes` from 64 KiB-multiple rounding.

use std::collections::{BTreeMap, BTreeSet};

use super::{CLASS, Key, Kind, Placed, Request, size_class};

/// Bytes of a small-image slab: sixteen classes, so a slot size leaves at most 6 % of it over.
pub(super) const SLAB: u64 = 16 * CLASS;
/// Slot sizes under `CLASS` are multiples of this, or of the image's alignment where larger.
const STEP: u64 = 4096;
/// Upper bound (exclusive) for opt-in medium-image slabs (`VICTORY_IMAGE_SLABS_MEDIUM=1`).
pub(super) const MEDIUM_MAX: u64 = 512 << 10;
/// Upper bound (exclusive) for extended medium slabs under `VICTORY_VRAM_COMPACT_4K=1`.
pub(super) const EXTENDED_MAX: u64 = 1024 << 10;
/// Upper bound (exclusive) for fine extended slabs under `VICTORY_MEM_SLIM_V3=1`.
pub(super) const V3_EXTENDED_MAX: u64 = 2048 << 10;
/// Small-image step under `VICTORY_MEM_SLIM_V3=1` (halves rounding vs 4 KiB when alignment permits).
const SMALL_STEP_V3: u64 = 2048;
/// Step for medium images in `[CLASS, 256 KiB)`.
const MEDIUM_STEP_LO: u64 = 8 << 10;
/// Step for medium images in `[256 KiB, MEDIUM_MAX)`.
const MEDIUM_STEP_HI: u64 = 16 << 10;
/// Step for extended medium images in `[MEDIUM_MAX, EXTENDED_MAX)` (32 KiB -> 2-slot exact slabs).
const EXTENDED_STEP: u64 = 32 << 10;
/// Cap on a single medium slab's span (4 MiB = 64 classes).
const MEDIUM_SLAB_MAX: u64 = 64 * CLASS;
/// Cap on a single `mem_slim_v3` small-image slab span (2 MiB = 32 classes; lets odd 2 KiB slots stay 0% tail).
const V3_SMALL_SLAB_MAX: u64 = 2 * SLAB;
/// Minimum span of a compact small-image slab (`3 * CLASS = 192 KiB`).
const COMPACT_SMALL_MIN: u64 = 3 * CLASS;
/// Minimum span of a `mem_slim_v3` small-image slab (`2 * CLASS = 128 KiB`).
const V3_SMALL_MIN: u64 = 2 * CLASS;
const WORDS: usize = (SLAB / STEP / 64) as usize;

/// The slot size `request` takes in a small-image slab, or `None` when it belongs in the block.
#[cfg(test)]
pub(super) fn slot_size(request: &Request) -> Option<u64> {
    slot_size_v3(request, false, false, false)
}

/// The slot size `request` takes, optionally including medium images in `[CLASS, MEDIUM_MAX)`.
#[cfg(test)]
pub(super) fn slot_size_with(request: &Request, medium: bool) -> Option<u64> {
    slot_size_v3(request, medium, false, false)
}

/// The slot size `request` takes, optionally enabling medium (`[64, 512) KiB`) and extended
/// compact-4K (`[512, 1024) KiB`) slabs.
#[cfg(test)]
pub(super) fn slot_size_for(request: &Request, medium: bool, compact_4k: bool) -> Option<u64> {
    slot_size_v3(request, medium, compact_4k, false)
}

/// The slot size `request` takes, optionally enabling `medium`, `compact_4k`, and `mem_slim_v3`
/// (2 KiB small steps, halved medium steps, exact 2-slot slabs up to 2 MiB).
pub(super) fn slot_size_v3(
    request: &Request,
    medium: bool,
    compact_4k: bool,
    mem_slim_v3: bool,
) -> Option<u64> {
    let alignment = request.alignment.max(1);
    if request.kind != Kind::Optimal || !alignment.is_power_of_two() || request.dedicated() {
        return None;
    }
    if request.size < CLASS {
        // A multiple of the alignment: slot `n` starts at `n` times this from a 64 KiB boundary.
        let min_step = if mem_slim_v3 { SMALL_STEP_V3 } else { STEP };
        let slot = size_class(request.size, min_step.max(alignment));
        return (slot < CLASS).then_some(slot);
    }
    if (!medium && !compact_4k && !mem_slim_v3) || alignment >= CLASS {
        return None;
    }
    let max = if mem_slim_v3 {
        V3_EXTENDED_MAX
    } else if compact_4k {
        EXTENDED_MAX
    } else {
        MEDIUM_MAX
    };
    if request.size >= max {
        return None;
    }
    let base_step = if mem_slim_v3 {
        if request.size < (256 << 10) {
            STEP // 4 KiB (halved vs 8 KiB)
        } else if request.size < MEDIUM_MAX {
            MEDIUM_STEP_LO // 8 KiB (halved vs 16 KiB)
        } else if request.size < EXTENDED_MAX {
            MEDIUM_STEP_HI // 16 KiB (halved vs 32 KiB)
        } else {
            EXTENDED_STEP // 32 KiB (halved vs 64 KiB block class)
        }
    } else if request.size < (256 << 10) {
        MEDIUM_STEP_LO
    } else if request.size < MEDIUM_MAX {
        MEDIUM_STEP_HI
    } else {
        EXTENDED_STEP
    };
    let slot = size_class(request.size, base_step.max(alignment));
    // If rounding already lands on a 64 KiB class (or reaches max), the block itself matches it.
    (slot < max && !slot.is_multiple_of(CLASS)).then_some(slot)
}

/// Block span for a slab of `slot`-byte slots. Small slots keep the fixed [`SLAB`] (1 MiB).
/// Medium slots pick the smallest multiple of `slot` (4..=16 slots, <= [`MEDIUM_SLAB_MAX`]) that
/// aligns exactly to `CLASS` (0 % tail waste); if none matches, the lowest-waste span <= 6 %.
#[cfg(test)]
pub(super) fn slab_span_for(slot: u64) -> u64 {
    slab_span_for_v3(slot, false, false)
}

/// Block span for a slab of `slot`-byte slots (`compact_4k` mode, without `mem_slim_v3`).
#[cfg(test)]
pub(super) fn slab_span_for_mode(slot: u64, compact_4k: bool) -> u64 {
    slab_span_for_v3(slot, compact_4k, false)
}

/// Block span for a slab of `slot`-byte slots. Under `mem_slim_v3`, small slabs shrink down to
/// `128 KiB` (0 % tail waste, `<= 2 MiB` so odd `2 KiB` steps stay exact and `<= WORDS * 64`
/// slots) and medium/extended slabs pick the smallest exact `CLASS`-aligned span (`2..=16` slots).
pub(super) fn slab_span_for_v3(slot: u64, compact_4k: bool, mem_slim_v3: bool) -> u64 {
    if slot < CLASS {
        if !compact_4k && !mem_slim_v3 {
            return SLAB;
        }
        let (min_span, max_span) = if mem_slim_v3 {
            (V3_SMALL_MIN, V3_SMALL_SLAB_MAX)
        } else {
            (COMPACT_SMALL_MIN, SLAB)
        };
        // Smallest exact multiple of CLASS with at least 4 slots and fitting in `WORDS * 64` bits.
        for count in 4..=(WORDS * 64) as u64 {
            let Some(span) = count.checked_mul(slot) else { break };
            if span > max_span {
                break;
            }
            if span >= min_span && span.is_multiple_of(CLASS) {
                return span;
            }
        }
        return SLAB;
    }
    let min_count = if compact_4k || mem_slim_v3 { 2 } else { 4 };
    let mut best: Option<(u64, u64)> = None; // (waste, span)
    for count in min_count..=16u64 {
        let Some(used) = count.checked_mul(slot) else { break };
        let span = size_class(used, CLASS);
        if span > MEDIUM_SLAB_MAX || count > (WORDS * 64) as u64 {
            break;
        }
        let waste = span - used;
        if waste == 0 {
            return span;
        }
        let better = match best {
            None => true,
            Some((bw, bs)) => u128::from(waste) * u128::from(bs) < u128::from(bw) * u128::from(span),
        };
        if better {
            best = Some((waste, span));
        }
    }
    best.map_or_else(|| size_class(slot, CLASS), |(_, span)| span)
}

/// What a slab asks of a block, for images like `request` with slot size `slot`.
pub(super) fn request_for_slot_v3(
    request: &Request,
    slot: u64,
    compact_4k: bool,
    mem_slim_v3: bool,
) -> Request {
    Request {
        size: slab_span_for_v3(slot, compact_4k, mem_slim_v3),
        alignment: CLASS,
        ..*request
    }
}

struct Slab {
    /// The range of the block, as the block gave it (`range.size == span`).
    range: Placed,
    slot: u64,
    span: u64,
    live: u32,
    taken: [u64; WORDS],
}

impl Slab {
    fn slots(&self) -> u32 {
        (self.span / self.slot) as u32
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
            || !at.is_multiple_of(self.slot)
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

type OpenSlabs = BTreeMap<(u32, u64), BTreeSet<(u32, Key, u64)>>;

#[derive(Default)]
pub(super) struct Slabs {
    /// By block and offset in it.
    all: BTreeMap<(Key, u64), Slab>,
    /// Slabs with a free slot, by memory type and slot size, the fullest first.
    open: OpenSlabs,
    live: u64,
    live_bytes: u64,
    reserved_bytes: u64,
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

    /// Splits `range` (`range.size` bytes a block just gave) into slots of `slot` bytes.
    pub fn open(&mut self, range: Placed, slot: u64) {
        let span = range.size;
        let slab = Slab { range, slot, span, live: 0, taken: [0; WORDS] };
        self.open.entry((range.key.memory_type, slot)).or_default().insert((slab.slots(), range.key, range.offset));
        self.reserved_bytes += span;
        self.all.insert((range.key, range.offset), slab);
    }

    /// Gives a range back; `Err` when it lies in a slab and is no live slot of it (nothing changes).
    pub fn give_back(&mut self, placed: &Placed) -> Result<Back, ()> {
        let Some((&at, slab)) = self.all.range_mut(..=(placed.key, placed.offset)).next_back() else {
            return Ok(Back::NotASlot);
        };
        if at.0 != placed.key || placed.offset >= at.1 + slab.span {
            return Ok(Back::NotASlot);
        }
        let free = slab.slots() - slab.live;
        if !slab.give_back(placed) {
            return Err(());
        }
        self.live -= 1;
        self.live_bytes -= slab.slot;
        let (range, slot, span, empty) = (slab.range, slab.slot, slab.span, slab.live == 0);
        let open = self.open.entry((at.0.memory_type, slot)).or_default();
        open.remove(&(free, at.0, at.1));
        if open.is_empty() {
            self.open.remove(&(at.0.memory_type, slot));
        }
        if empty {
            self.all.remove(&at);
            self.reserved_bytes -= span;
            return Ok(Back::Emptied(range));
        }
        self.open
            .entry((at.0.memory_type, slot))
            .or_default()
            .insert((free + 1, at.0, at.1));
        Ok(Back::Kept)
    }

    /// Removes and returns the backing block range of any empty (`live == 0`) slab,
    /// and prunes empty open-slab buckets so neither zombie slabs nor empty maps linger.
    pub fn trim_empty(&mut self) -> Vec<Placed> {
        let empty: Vec<(Key, u64)> = self
            .all
            .iter()
            .filter(|(_, s)| s.live == 0)
            .map(|(k, _)| *k)
            .collect();
        let mut out = Vec::with_capacity(empty.len());
        for at in empty {
            if let Some(slab) = self.all.remove(&at) {
                self.reserved_bytes = self.reserved_bytes.saturating_sub(slab.span);
                let bucket = (at.0.memory_type, slab.slot);
                if let Some(open) = self.open.get_mut(&bucket) {
                    open.remove(&(slab.slots(), at.0, at.1));
                    if open.is_empty() {
                        self.open.remove(&bucket);
                    }
                }
                out.push(slab.range);
            }
        }
        self.open.retain(|_, set| !set.is_empty());
        out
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
        self.reserved_bytes - self.live_bytes
    }

    /// Bytes inside slab spans that fall past the last whole slot (internal slab tail waste).
    #[cfg(test)]
    pub fn tail_bytes(&self) -> u64 {
        self.all.values().map(|s| s.span - u64::from(s.slots()) * s.slot).sum()
    }
}
