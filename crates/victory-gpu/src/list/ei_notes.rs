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

#[path = "ei_notes_slim.rs"]
mod slim;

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

const FAST_SLOTS: usize = 1024;
const FAST_SHIFT: u32 = 64 - 10;

thread_local! {
    static DONE: RefCell<FxHashSet<(u64, u64)>> = RefCell::new(FxHashSet::default());
    /// Heap-boxed direct-mapped cache (8 bytes in `PT_TLS`, vs 3 KiB inline previously) of
    /// `(start, len, tiles_gen)` confirmed in `DONE` with `!owns(start, len)` across an even
    /// (quiescent) `tiles_gen`. `start == 0` is the empty sentinel.
    static FAST_MISS: RefCell<Option<Box<[(u64, u64, u64); FAST_SLOTS]>>> = const { RefCell::new(None) };
}

#[inline]
fn fast_slot(start: u64, len: u64) -> usize {
    let h = start.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ len.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> FAST_SHIFT) as usize
}

#[inline]
fn fast_get(slot: usize) -> (u64, u64, u64) {
    FAST_MISS.with(|c| {
        c.borrow().as_deref().map_or((0, 0, 0), |a| a[slot])
    })
}

#[inline]
fn fast_get_pair(s1: usize, s2: usize) -> ((u64, u64, u64), (u64, u64, u64)) {
    FAST_MISS.with(|c| {
        c.borrow()
            .as_deref()
            .map_or(((0, 0, 0), (0, 0, 0)), |a| (a[s1], a[s2]))
    })
}

#[inline]
fn fast_set(slot: usize, entry: (u64, u64, u64)) {
    FAST_MISS.with(|c| {
        let mut guard = c.borrow_mut();
        let a = guard.get_or_insert_with(|| Box::new([(0, 0, 0); FAST_SLOTS]));
        a[slot] = entry;
    });
}

/// Most ranges a thread remembers (a frame names a few thousand argument slots).
const MOST: usize = 1 << 15;

/// Key for `FAST_MISS` and `DONE`: 64 KiB page pair `(lo | 1<<63, hi)` when `VICTORY_EI_NOTES_PAGE!=0`
/// and `len <= args::RANGE_MOST` (since `written::note`, `hostview::written`, `args::note`, and
/// `vram_tiles::owns` are all 64 KiB page-granular below `RANGE_MOST`).
#[inline]
fn memo_key(start: u64, len: u64) -> (u64, u64) {
    if crate::phys::vram_tiles::written::args::page_keyed()
        && start >= 0x10000
        && len != 0
        && len <= crate::phys::vram_tiles::written::args::RANGE_MOST
    {
        let (lo, hi) = crate::phys::vram_tiles::written::args::pages_of(start, len);
        (lo | (1u64 << 63), hi)
    } else {
        (start, len)
    }
}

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
    if !active {
        both(address, bytes);
        if let Some(c) = counter {
            both(c, 4);
        }
        return;
    }
    if super::dispatch_lean::hooks_slim_v2::enabled() {
        slim::note(address, bytes, counter);
        return;
    }
    let ak = if address != 0 { memo_key(address, bytes) } else { (0, bytes) };
    let gen_before = crate::phys::vram_tiles::owns_generation();
    if counter.is_none() {
        if gen_before & 1 == 0 && address != 0 {
            let s_addr = fast_slot(ak.0, ak.1);
            let hit = FAST_MISS.with(|c| {
                c.borrow().as_deref().is_some_and(|a| a[s_addr] == (ak.0, ak.1, gen_before))
            });
            if hit {
                return;
            }
        }
        memoised_gen_key(
            address,
            bytes,
            ak,
            true,
            gen_before,
            both,
            crate::phys::vram_tiles::owns,
            crate::phys::vram_tiles::owns_generation,
        );
        return;
    }
    let ck = counter.map(|c| memo_key(c, 4));
    let (addr_hit, ctr_hit) = if gen_before & 1 == 0 && address != 0 {
        let s_addr = fast_slot(ak.0, ak.1);
        FAST_MISS.with(|c| {
            let guard = c.borrow();
            let Some(a) = guard.as_deref() else {
                return (false, false);
            };
            let ah = a[s_addr] == (ak.0, ak.1, gen_before);
            let ch = match (counter, ck) {
                (Some(ctr), Some(k)) if ctr != 0 => a[fast_slot(k.0, k.1)] == (k.0, k.1, gen_before),
                _ => false,
            };
            (ah, ch)
        })
    } else {
        (false, false)
    };
    if addr_hit && ctr_hit {
        return;
    }
    if !addr_hit {
        memoised_gen_key(
            address,
            bytes,
            ak,
            true,
            gen_before,
            both,
            crate::phys::vram_tiles::owns,
            crate::phys::vram_tiles::owns_generation,
        );
    }
    if !ctr_hit && let (Some(c), Some(k)) = (counter, ck) {
        memoised_gen_key(
            c,
            4,
            k,
            true,
            gen_before,
            both,
            crate::phys::vram_tiles::owns,
            crate::phys::vram_tiles::owns_generation,
        );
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

/// The memo with a generation-keyed 1024-entry heap-boxed TLS fast path: skips both `DONE` and
/// `owns()` while `tiles_gen` is even and unchanged.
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
        if gen_before & 1 == 0 && fast_get(fast_slot(start, len)) == (start, len, gen_before) {
            return;
        }
        memoised_gen_key(start, len, (start, len), active, gen_before, full, owns, tiles_gen);
        return;
    }
    memoised_gen_key(start, len, (start, len), active, 1, full, owns, tiles_gen);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn memoised_gen_key(
    start: u64,
    len: u64,
    key: (u64, u64),
    active: bool,
    gen_before: u64,
    full: impl FnOnce(u64, u64),
    owns: impl Fn(u64, u64) -> bool,
    tiles_gen: impl Fn() -> u64,
) -> bool {
    if active && start != 0 {
        if DONE.with(|d| d.borrow().contains(&key)) {
            let g_owns = if gen_before & 1 == 0 { gen_before } else { tiles_gen() };
            if !owns(start, len) {
                if g_owns & 1 == 0 && tiles_gen() == g_owns {
                    fast_set(fast_slot(key.0, key.1), (key.0, key.1, g_owns));
                    return g_owns == gen_before;
                }
                return false;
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
                d.insert(key);
            });
            if g_after & 1 == 0 && tiles_gen() == g_after {
                fast_set(fast_slot(key.0, key.1), (key.0, key.1, g_after));
                return g_after == gen_before;
            }
        }
        return false;
    }
    if active && DONE.with(|d| d.borrow().contains(&key)) && !owns(start, len) {
        return false;
    }
    full(start, len);
    if active && !owns(start, len) {
        DONE.with(|d| {
            let mut d = d.borrow_mut();
            if d.len() >= MOST {
                d.clear();
            }
            d.insert(key);
        });
    }
    false
}

#[cfg(test)]
pub(crate) fn slim_single_page_for_test(start: u64, len: u64) -> Option<u64> {
    slim::single_page(start, len)
}

#[cfg(test)]
pub(crate) fn slim_memoised_for_test(
    start: u64,
    len: u64,
    active: bool,
    page_keyed: bool,
    full: impl FnOnce(u64, u64),
    owns: impl Fn(u64, u64) -> bool,
    tiles_gen: impl Fn() -> u64,
) {
    slim::memoised_slim(start, len, active, page_keyed, full, owns, tiles_gen);
}

#[cfg(test)]
pub(crate) fn forget_here() {
    DONE.with(|d| d.borrow_mut().clear());
    FAST_MISS.with(|c| {
        if let Some(a) = c.borrow_mut().as_deref_mut() {
            a.fill((0, 0, 0));
        }
    });
    slim::forget_here();
}

#[cfg(test)]
#[path = "ei_notes_tests.rs"]
mod tests;
