//! Closing title pages with guard markers instead of `mprotect(PROT_NONE)` (`VICTORY_VRAM_TILES_GUARD=1`, off by default, Linux 6.15+).
//!
//! **Why.** `mprotect` takes the address-space lock for writing: it waits for every page fault and map in flight, and everyone after it waits
//! for it. Each page closed on its own also splits a mapping. `MADV_GUARD_INSTALL` puts a marker in the page table under the lock's *read*
//! side and leaves the mapping alone: any access faults, as on `PROT_NONE`, and the memfd's bytes stay. Measured on 7.3.9, 64 KiB ranges
//! against 12 threads that map and fault: 55.0 -> 7.3 us a call, worst 10.9 -> 0.55 ms, 4,141 -> 51 mappings.
//!
//! **What it covers.** Only `PROT_NONE` (tiles the GPU writes, chunks, shadows, a snapshot's re-arm). A read-only tile lets the CPU read, a
//! guard does not: those keep `mprotect(PROT_READ)`.
//!
//! **State.** A guard survives `mprotect`, so whoever opens a page must lift it. [`BOOK`] knows for each granule closed here whether the mapping
//! under the guard is still read-write (then lifting the guard opens it, no `mprotect` at all) or not, or not known ([`Under::Closed`]: both).
//! Callers never work on one granule at once (tile gate, chunk gate), as before.
//!
//! **Off by default** because two openers outside this module use a bare `mprotect`: `devmem::orphan::recover` (a stray page would fault for
//! ever; w241 counted no stray page) and `orphan::open_rw`. Both need `MADV_GUARD_REMOVE` beside it before this can be the default.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

const INSTALL: i32 = 102;
const REMOVE: i32 = 103;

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

/// Asked for and supported by this kernel.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("VICTORY_VRAM_TILES_GUARD").is_ok_and(|v| v.trim() == "1");
        let on = asked && supported();
        if asked {
            tracing::info!(on, "vram_tiles: guard markers for closed pages");
        }
        on
    })
}

/// Installs and removes a guard on a shared mapping of our own.
fn supported() -> bool {
    // SAFETY: a fresh anonymous shared mapping, unmapped below.
    unsafe {
        let p = libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_ANONYMOUS, -1, 0);
        if p == libc::MAP_FAILED {
            return false;
        }
        let ok = libc::madvise(p, 4096, INSTALL) == 0 && libc::madvise(p, 4096, REMOVE) == 0;
        libc::munmap(p, 4096);
        ok
    }
}

fn advise(a: u64, l: u64, advice: i32) -> Result<(), String> {
    loop {
        // SAFETY: title pages the caller closes or opens; a guard changes no byte of the shared backing.
        if unsafe { libc::madvise(a as *mut _, l as usize, advice) } == 0 {
            return Ok(());
        }
        let e = std::io::Error::last_os_error();
        if !matches!(e.raw_os_error(), Some(libc::EINTR | libc::EAGAIN)) {
            return Err(format!("madvise({advice}) {a:#x}+{l:#x}: {e}"));
        }
    }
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
        INSTALLS.fetch_add(1, Relaxed);
        if advise(a, l, INSTALL).is_err() {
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

/// Takes the guards off; what the mapping allows then holds.
pub(super) fn lift(ranges: &[(u64, u64)]) -> Result<(), String> {
    LIFTS.fetch_add(ranges.len() as u64, Relaxed);
    ranges.iter().try_for_each(|&(a, l)| advise(a, l, REMOVE))
}

/// Opens pages, however they were closed. `mprotect` first, so that a page lifted is a page open.
pub(super) fn open(ranges: &[(u64, u64)]) -> Result<(), String> {
    let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileProtect);
    let mut closed: Vec<(u64, u64)> = Vec::new();
    book(|b| {
        each_whole(ranges, |g, whole| {
            if take(b, g, whole) == Some(Under::Open) {
                return;
            }
            match closed.last_mut() {
                Some(r) if r.0 + r.1 == g => r.1 += victory_devmem::GRANULE,
                _ => closed.push((g, victory_devmem::GRANULE)),
            }
        });
    });
    // Whole granules are booked, the caller may have asked for less.
    let closed = clip(&closed, ranges);
    MPROTECT_SAVED.fetch_add(ranges.len().saturating_sub(closed.len()) as u64, Relaxed);
    let opened = if closed.is_empty() { Ok(()) } else { crate::devmem::backing::protect(&closed, false) };
    // A hole in one range must not leave the others guarded.
    let lifted = ranges.iter().map(|r| lift(std::slice::from_ref(r))).fold(Ok(()), Result::and);
    opened.and(lifted)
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

/// The mapping there is not ours any more.
pub(super) fn forget(ranges: &[(u64, u64)]) {
    book(|b| each_whole(ranges, |g, whole| _ = take(b, g, whole)));
}

pub(in crate::phys) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [("installs", &INSTALLS), ("lifts", &LIFTS), ("mprotect_saved", &MPROTECT_SAVED), ("fallbacks", &FALLBACKS)] {
        out.push((format!("vram_tiles.guard.{name}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "vram_host_guard_tests.rs"]
mod tests;
