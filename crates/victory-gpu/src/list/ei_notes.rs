//! The page notes of an `ExecuteIndirect` call, one memo instead of two (`VICTORY_EI_NOTES`, default on, `=0` = the two calls as before).
//!
//! Every indirect call tells the tile machinery that its argument range, and its count word, are GPU-written
//! (`written::note_range`) and read as indirect arguments (`written::args::note`). Both keep a per-thread set of ranges they
//! saw, and both do nothing for a repeat of a range no tile covers: the second call of the same `(start, len)` costs, per range, two
//! hash probes, a third one in `written`'s per-generation set (cleared whenever the tile map changes, ~500 times a second in w217,
//! so it mostly misses) and two `owns` queries (an `ArcSwap` load and a map walk each). A kernel's argument slot sits at one
//! address every frame, so nearly every one of the ~3,900 calls a frame is such a repeat.
//!
//! Here: after both modules have run for a range once in this thread, and no tile covers it, the range goes in a thread set;
//! a repeat is then one probe and one `owns`. If a tile covers the range again the two calls run as they always did. That is exactly
//! the case split the two modules already make for a repeat (`written::note`: `seen` and `!owns` -> nothing; `args::note`:
//! `repeat && !owns` -> nothing), so the set adds no state of its own: it only skips what both would have found nothing to do.
//! A range is entered only while both are active (`tracking()` and `args::active()`), so a module that was off when it first met a
//! range never gets skipped later.

use std::cell::RefCell;
use std::sync::OnceLock;

use rustc_hash::FxHashSet;

/// `VICTORY_EI_NOTES=0` = the two calls every time.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EI_NOTES").is_none_or(|v| v != "0"))
}

thread_local! {
    static DONE: RefCell<FxHashSet<(u64, u64)>> = RefCell::new(FxHashSet::default());
}

/// Most ranges a thread remembers (a frame names a few thousand argument slots).
const MOST: usize = 1 << 15;

/// The argument range and the count word of one indirect call.
pub(crate) fn note(address: u64, bytes: u64, counter: Option<u64>) {
    note_one(address, bytes);
    if let Some(c) = counter {
        note_one(c, 4);
    }
}

fn both(start: u64, len: u64) {
    crate::phys::vram_tiles::written::note_range(start, len);
    crate::phys::vram_tiles::written::args::note(start, len);
}

fn note_one(start: u64, len: u64) {
    if !enabled() {
        both(start, len);
        return;
    }
    let active = crate::phys::vram_tiles::written::tracking() && crate::phys::vram_tiles::written::args::active();
    memoised(start, len, active, both, crate::phys::vram_tiles::owns);
}

/// The memo, with the two notes and the tile query passed in (tests and the bench drive it with their own).
pub(crate) fn memoised(start: u64, len: u64, active: bool, full: impl FnOnce(u64, u64), owns: impl Fn(u64, u64) -> bool) {
    if active && DONE.with(|d| d.borrow().contains(&(start, len))) && !owns(start, len) {
        return;
    }
    full(start, len);
    if active && !owns(start, len) {
        DONE.with(|d| {
            let mut d = d.borrow_mut();
            if d.len() >= MOST {
                d.clear();
            }
            d.insert((start, len));
        });
    }
}

#[cfg(test)]
pub(crate) fn forget_here() {
    DONE.with(|d| d.borrow_mut().clear());
}

#[cfg(test)]
#[path = "ei_notes_tests.rs"]
mod tests;
