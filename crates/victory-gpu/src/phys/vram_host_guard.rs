//! Closing title pages with guard markers instead of `mprotect(PROT_NONE)` (`VICTORY_VRAM_TILES_GUARD`, default on where the kernel
//! has them, Linux 6.15+; `=0` = `mprotect`).
//!
//! **Why.** `mprotect` takes the address-space lock for writing: it waits for every page fault and map in flight, and everyone after it waits
//! for it. Each page closed on its own also splits a mapping. `MADV_GUARD_INSTALL` puts a marker in the page table under the lock's *read*
//! side and leaves the mapping alone: any access faults, as on `PROT_NONE`, and the memfd's bytes stay. Measured on 7.3.9, 64 KiB ranges
//! against 12 threads that map and fault: 55.0 -> 7.3 us a call, worst 10.9 -> 0.55 ms, 4,141 -> 51 mappings.
//!
//! **What it covers.** Only `PROT_NONE` (tiles the GPU writes, chunks, shadows, a snapshot's re-arm). A read-only tile lets the CPU read, a
//! guard does not: those keep `mprotect(PROT_READ)`.
//!
//! **State.** A guard survives `mprotect`, so whoever opens a page must lift it (`devmem/marker.rs`). [`BOOK`] knows for each granule closed here whether the mapping
//! under the guard is still read-write (then lifting the guard opens it, no `mprotect` at all) or not, or not known ([`Under::Closed`]: both).
//! Callers never work on one granule at once (tile gate, chunk gate), as before.
//!
//! **Every opener lifts** (audited 2026-12-24). Title pages are opened by [`open`], `orphan::open_rw` (`backing::protect`, the devmem executor,
//! the seam write-through) and `orphan::open_page` (the fault hook); all three take the marker off beside the `mprotect`. They are made
//! `PROT_READ` by `vram_host::reprotect`, which lifts after it. A page closed here is noted for the hook (`orphan::note_range`) before the marker
//! goes in: a page nobody owns any more is opened at its next fault. A title `mprotect` of its own on a closed page leaves it closed: the
//! access still comes to the trap (with `PROT_NONE` it opened the page and read stale bytes). A remap drops the markers with the old mapping.
//!
//! **Fallback.** A kernel that refuses the marker on a mapping of our own ([`marker::supported`]) turns this off; one that refuses it for a
//! single range (`EINVAL`: a mapping that takes none) gets `mprotect(PROT_NONE)` for that range (`vram_tiles.guard.fallbacks`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::devmem::orphan::{self, marker};

/// The mapping's own protection under a page closed here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Under {
    /// Read-write: only the guard closes the page.
    Open,
    /// `PROT_READ`, `PROT_NONE`, or not known.
    Closed,
}

static BOOK: Mutex<Option<FxHashMap<u64, Under>>> = Mutex::new(None);
static INSTALLS: AtomicU64 = AtomicU64::new(0);
static LIFTS: AtomicU64 = AtomicU64::new(0);
static MPROTECT_SAVED: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static LIFTS_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Granules a marker may be on: entered before every install, left when a lift covers the granule. An opener outside this module may
/// leave one entered (one `madvise` too many), never a marker unentered.
static MARKED: Mutex<Option<FxHashSet<u64>>> = Mutex::new(None);

/// Not switched off, and supported by this kernel.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("VICTORY_VRAM_TILES_GUARD").map_or(true, |v| v.trim() != "0");
        let on = asked && marker::supported();
        if asked {
            tracing::info!(on, "vram_tiles: guard markers for closed pages");
        }
        on
    })
}

fn book<R>(f: impl FnOnce(&mut FxHashMap<u64, Under>) -> R) -> R {
    f(BOOK.lock().get_or_insert_default())
}

/// Closes pages: `rearm` = they were made `PROT_READ` before, else they are open (a page known to be closed stays that).
pub(super) fn close(ranges: &[(u64, u64)], rearm: bool) -> Result<(), String> {
    let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileProtect);
    let under = if rearm { Under::Closed } else { Under::Open };
    for &(a, l) in ranges {
        // Booked first: whoever opens a page after a failure here finds what to undo.
        book(|b| super::each_granule(&[(a, l)], |g| _ = b.entry(g).or_insert(under)));
        // And known to the fault hook, as every page we close (`orphan.rs`).
        orphan::note_range(a, l);
        INSTALLS.fetch_add(1, Relaxed);
        MARKED.lock().get_or_insert_default().extend(granules(a, l));
        if marker::install(a, l).is_err() {
            // Not a mapping that takes guards, or a hole in it: the old way, which reports a hole.
            FALLBACKS.fetch_add(1, Relaxed);
            note_closed(&[(a, l)]);
            crate::devmem::backing::protect(&[(a, l)], true)?;
        }
    }
    Ok(())
}

/// The mapping of these pages is no longer read-write (`mprotect` by the caller).
pub(super) fn note_closed(ranges: &[(u64, u64)]) {
    book(|b| super::each_granule(ranges, |g| _ = b.insert(g, Under::Closed)));
}

/// Records granules as `Under::Open` only if not already tracked (keeps `Under::Closed` closed).
pub(super) fn note_open_if_unknown(ranges: &[(u64, u64)]) {
    book(|b| super::each_granule(ranges, |g| _ = b.entry(g).or_insert(Under::Open)));
}

/// True if any granule overlapping `ranges` may currently hold a guard marker.
pub(super) fn has_guarded(ranges: &[(u64, u64)]) -> bool {
    let marked = MARKED.lock();
    let Some(set) = marked.as_ref().filter(|s| !s.is_empty()) else { return false };
    ranges.iter().any(|&(a, l)| granules(a, l).any(|g| set.contains(&g)))
}

fn granules(a: u64, l: u64) -> impl Iterator<Item = u64> {
    (a / victory_devmem::GRANULE..(a + l).div_ceil(victory_devmem::GRANULE)).map(|g| g * victory_devmem::GRANULE)
}

/// Takes the guards off; what the mapping allows then holds. A `madvise` only where [`close`] may have left a marker: every read-only
/// re-protect comes here, and most of those pages never had one (w243: 35,774 lifts for 2,311 installs).
pub(super) fn lift(ranges: &[(u64, u64)]) {
    let parts = take_marked(ranges);
    LIFTS.fetch_add(parts.len() as u64, Relaxed);
    LIFTS_SKIPPED.fetch_add(u64::from(parts.is_empty() && !ranges.is_empty()), Relaxed);
    parts.iter().for_each(|&(a, l)| marker::lift(a, l));
}

/// The parts of `ranges` on marked granules, adjacent ones joined; a granule covered whole is forgotten.
fn take_marked(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut marked = MARKED.lock();
    let Some(set) = marked.as_mut().filter(|s| !s.is_empty()) else { return out };
    each_whole(ranges, |g, whole| {
        if if whole { set.remove(&g) } else { set.contains(&g) } {
            match out.last_mut() {
                Some(r) if r.0 + r.1 == g => r.1 += victory_devmem::GRANULE,
                _ => out.push((g, victory_devmem::GRANULE)),
            }
        }
    });
    clip(&out, ranges)
}

/// Opens pages, however they were closed. `mprotect` first, so that a page lifted is a page open.
pub(super) fn open(ranges: &[(u64, u64)]) -> Result<(), String> {
    let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileProtect);
    let (mut closed, mut guarded): (Vec<(u64, u64)>, Vec<(u64, u64)>) = (Vec::new(), Vec::new());
    book(|b| {
        each_whole(ranges, |g, whole| {
            let to = if take(b, g, whole) == Some(Under::Open) { &mut guarded } else { &mut closed };
            match to.last_mut() {
                Some(r) if r.0 + r.1 == g => r.1 += victory_devmem::GRANULE,
                _ => to.push((g, victory_devmem::GRANULE)),
            }
        });
    });
    // Whole granules are booked, the caller may have asked for less.
    let closed = clip(&closed, ranges);
    MPROTECT_SAVED.fetch_add(ranges.len().saturating_sub(closed.len()) as u64, Relaxed);
    // `mprotect` and the marker off (`orphan::open_rw`), one range after the other whatever the ones before answered.
    let opened = closed.iter().map(|r| crate::devmem::backing::protect(std::slice::from_ref(r), false)).fold(Ok(()), Result::and);
    super::uffd::forget_marked(&closed);
    let open_clipped = clip(&guarded, ranges);
    lift(&open_clipped);
    super::uffd::clear_marked(&open_clipped);
    opened
}

/// Each granule of `ranges`, and whether its range covers all of it (a chunk's snapshot or a shadow may end inside one).
fn each_whole(ranges: &[(u64, u64)], mut f: impl FnMut(u64, bool)) {
    for &(a, l) in ranges {
        super::each_granule(&[(a, l)], |g| f(g, g >= a && g + victory_devmem::GRANULE <= a + l));
    }
}

/// Takes a granule out of the book. One opened in part is no longer known: its other part may be closed either way.
fn take(b: &mut FxHashMap<u64, Under>, g: u64, whole: bool) -> Option<Under> {
    if whole { b.remove(&g) } else { b.insert(g, Under::Closed) }
}

fn clip(closed: &[(u64, u64)], ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(closed.len());
    for &(a, l) in closed {
        for &(b, m) in ranges {
            let (lo, hi) = (a.max(b), (a + l).min(b + m));
            if lo < hi {
                out.push((lo, hi - lo));
            }
        }
    }
    out
}

/// The mapping there is not ours any more. A page whose protection was taken away stays booked as that: were the mapping still the old one, the
/// next close and open of it must not leave it `PROT_READ` (one `mprotect` too many otherwise).
pub(super) fn forget(ranges: &[(u64, u64)]) {
    book(|b| {
        each_whole(ranges, |g, whole| {
            if b.get(&g) != Some(&Under::Closed) {
                take(b, g, whole);
            }
        });
    });
}

pub(in crate::phys) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [("installs", &INSTALLS), ("lifts", &LIFTS), ("lifts_skipped", &LIFTS_SKIPPED), ("mprotect_saved", &MPROTECT_SAVED), ("fallbacks", &FALLBACKS)] {
        out.push((format!("vram_tiles.guard.{name}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "vram_host_guard_tests.rs"]
mod tests;
