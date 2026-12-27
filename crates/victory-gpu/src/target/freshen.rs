//! An image a program is about to read for the last time is brought up to its memory first (`list::bake`).
//!
//! A write into a texture's memory only marks its image ([`super::dirty`]); the next *bind* makes it again, and not while the writes are
//! younger than `VICTORY_DIRTY_QUIET_MS`. A texture read through a heap index has no next bind: its descriptor keeps its words, so nobody
//! looks at it again. The scene shows such a texture wrong until it is stamped anew; a bake keeps what it read for good.

use super::{This, made};
use crate::resource::ResourceDesc;

/// What [`freshen`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fresh {
    /// The image shows its memory, or is not made from memory.
    Same,
    /// It was older and is written again in place: its slots stand.
    Remade,
    /// It was older and is gone: whoever shows it has to be stamped again.
    Gone,
}

/// The image of `key` against its memory as it is now. `hash` also compares one with no mark on it, up to that many bytes, which are taken
/// off: a write nobody reported. The second answer: there was no mark.
pub(crate) fn freshen(key: usize, placed: bool, hash: &mut u64) -> (Fresh, bool) {
    freshen_with(key, hash, |start, desc| {
        if placed {
            return crate::pipeline::vulkan::remake_placed_now(start, desc);
        }
        super::mark_remake_pending(key);
        let running = super::take_remake_pending(key);
        let device = crate::record::shared();
        if running.is_some() && device.is_some_and(|r| super::remake_in_place(r.device(), key, start, desc, 0, 0, false)) {
            return true;
        }
        crate::hazard::retiring(key, crate::hazard::Reason::Stale);
        super::retire(key);
        false
    })
}

/// [`freshen`] with the step that makes the image again apart, for the tests.
pub(super) fn freshen_with(key: usize, hash: &mut u64, remake: impl FnOnce(u64, &ResourceDesc) -> bool) -> (Fresh, bool) {
    const SAME: (Fresh, bool) = (Fresh::Same, false);
    // What the GPU wrote or copied into an image is not in its memory.
    if made::copied::must_stay(key) {
        return SAME;
    }
    let Some((start, end)) = made::span_of_made(key) else { return SAME };
    let marked = super::is_dirty(key);
    if marked {
        // The title submits a program that reads it: it has finished writing.
        if !made::stale_now(key) {
            return SAME;
        }
    } else {
        let size = end - start;
        if size > *hash || made::is_filling(key) {
            return SAME;
        }
        *hash -= size;
        // Twice: a mark or a fill in between is the ordinary case.
        if !made::differs(key) || super::is_dirty(key) || made::is_filling(key) || !made::differs(key) {
            return SAME;
        }
    }
    let Some(desc) = super::DESCRIPTIONS.get(key).filter(|d| !d.gpu_writable()) else { return SAME };
    (if remake(start, &desc) { Fresh::Remade } else { Fresh::Gone }, !marked)
}

/// What the witness of the bakes says of the image of a texture (`list::bake_witness`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shown {
    pub image: u64,
    pub format: i32,
    pub size: (u32, u32),
    pub mips: u32,
    /// It was filled from title memory, not only written by the GPU.
    pub from_memory: bool,
    /// Slots of the sampled set that show it.
    pub slots: usize,
}

pub(crate) fn shown(key: usize) -> Option<Shown> {
    let from_memory = super::made_from_memory(key as This);
    super::TARGETS.with_ref(key, |t| {
        let d = t.image.description();
        Shown {
            image: t.image.raw(),
            format: t.image.format_bits(),
            size: (d.width, d.height),
            mips: d.mips,
            from_memory,
            slots: t.bound_slots.len(),
        }
    })
}

/// Whether sampled slot `slot` shows the image of `key`; `None` without an image.
pub(crate) fn shows(key: usize, slot: u32) -> Option<bool> {
    super::TARGETS.with_ref(key, |t| t.bound_slots.contains(&slot))
}

#[cfg(test)]
#[path = "freshen_tests.rs"]
mod tests;
