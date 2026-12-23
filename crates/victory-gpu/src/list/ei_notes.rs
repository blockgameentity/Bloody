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

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use rustc_hash::FxHashSet;

static ENABLED: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_enabled() -> bool {
    let on = std::env::var_os("VICTORY_EI_NOTES").is_none_or(|v| v != "0");
    ENABLED.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `VICTORY_EI_NOTES=0` = the two calls every time.
#[inline]
fn enabled() -> bool {
    match ENABLED.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(),
    }
}

const FAST_SLOTS: usize = 128;

thread_local! {
    static DONE: RefCell<FxHashSet<(u64, u64)>> = RefCell::new(FxHashSet::default());
    /// Direct-mapped cache of `(start, len, tiles_gen)` confirmed in `DONE` with `!owns(start, len)`
    /// across an even (quiescent) `tiles_gen`. `start == 0` is the empty sentinel.
    static FAST_MISS: [Cell<(u64, u64, u64)>; FAST_SLOTS] = const { [const { Cell::new((0, 0, 0)) }; FAST_SLOTS] };
}

#[inline]
fn fast_slot(start: u64, len: u64) -> usize {
    let h = start.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ len.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> 57) as usize
}

/// Most ranges a thread remembers (a frame names a few thousand argument slots).
const MOST: usize = 1 << 15;

/// The argument range and the count word of one indirect call.
pub(crate) fn note(address: u64, bytes: u64, counter: Option<u64>) {
    if !enabled() {
        both(address, bytes);
        if let Some(c) = counter {
            both(c, 4);
        }
        return;
    }
    let active = crate::phys::vram_tiles::written::tracking() && crate::phys::vram_tiles::written::args::active();
    memoised_gen(address, bytes, active, both, crate::phys::vram_tiles::owns, crate::phys::vram_tiles::generation);
    if let Some(c) = counter {
        memoised_gen(c, 4, active, both, crate::phys::vram_tiles::owns, crate::phys::vram_tiles::generation);
    }
}

fn both(start: u64, len: u64) {
    crate::phys::vram_tiles::written::note_range(start, len);
    crate::phys::vram_tiles::written::args::note(start, len);
}

/// The memo, with the two notes and the tile query passed in (no generation cache: odd gen).
#[cfg(test)]
pub(crate) fn memoised(start: u64, len: u64, active: bool, full: impl FnOnce(u64, u64), owns: impl Fn(u64, u64) -> bool) {
    memoised_gen(start, len, active, full, owns, || 1);
}

/// The memo with a generation-keyed 128-entry TLS fast path: skips both `DONE` and `owns()` while
/// `tiles_gen` is even and unchanged.
pub(crate) fn memoised_gen(
    start: u64,
    len: u64,
    active: bool,
    full: impl FnOnce(u64, u64),
    owns: impl Fn(u64, u64) -> bool,
    tiles_gen: impl Fn() -> u64,
) {
    if active && start != 0 {
        let gen_before = tiles_gen();
        if gen_before & 1 == 0 {
            let slot = fast_slot(start, len);
            if FAST_MISS.with(|c| c[slot].get()) == (start, len, gen_before) {
                return;
            }
        }
        if DONE.with(|d| d.borrow().contains(&(start, len))) {
            let g_owns = if gen_before & 1 == 0 { gen_before } else { tiles_gen() };
            if !owns(start, len) {
                if g_owns & 1 == 0 && tiles_gen() == g_owns {
                    let slot = fast_slot(start, len);
                    FAST_MISS.with(|c| c[slot].set((start, len, g_owns)));
                }
                return;
            }
        }
        full(start, len);
        let g_after = tiles_gen();
        if !owns(start, len) {
            DONE.with(|d| {
                let mut d = d.borrow_mut();
                if d.len() >= MOST {
                    d.clear();
                }
                d.insert((start, len));
            });
            if g_after & 1 == 0 && tiles_gen() == g_after {
                let slot = fast_slot(start, len);
                FAST_MISS.with(|c| c[slot].set((start, len, g_after)));
            }
        }
        return;
    }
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
    FAST_MISS.with(|c| {
        for slot in c {
            slot.set((0, 0, 0));
        }
    });
}

#[cfg(test)]
#[path = "ei_notes_tests.rs"]
mod tests;
