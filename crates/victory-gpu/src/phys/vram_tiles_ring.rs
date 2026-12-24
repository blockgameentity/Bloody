//! The pre-skinning output ring stays host memory (`VICTORY_SKIN_RING_HOST`, default on; `=0` = old).
//!
//! **The defect (RW tiles, `VICTORY_VRAM_TILES_GPU_WRITTEN=1`)**, the same one `vram_tiles_args.rs` fixes for indirect arguments: a command
//! names the host import or the VRAM tile of a page at the moment it is *recorded*, and the promoter publishes whenever it likes. A skinning
//! dispatch recorded while its ring page is host writes the host import; the page is promoted (the tile is a copy of the bytes from before
//! the dispatch ran); the mesh draw recorded after reads the tile and gets the ring's previous content: vertices of another frame or another
//! character. The promoter copies without waiting for any GPU work, and a recorded, unsubmitted list cannot be waited for at all.
//!
//! **The fix.** The buffers a ped skinning kernel writes (`skin_alloc::keep_ring_host`) are kept off tiles and off VRAM shadows from the
//! first dispatch on: a tile already there is read back and demoted, the promoter skips the pages. Writer and reader then name one copy.
//! Cost: the mesh programs read skinned positions over PCIe, as under `GPU_WRITTEN=0`. Inactive there (every written page is host) and with
//! tiles off.
//!
//! **Not covered.** The first dispatch per buffer: a draw of an earlier list recorded against the tile. One frame. A range is never
//! released: title memory reused after the ring is freed stays host. Hooked from `vram_shadow::note_dispatch`, which runs while tiles
//! report writes.
//!
//! Counters `vram_tiles.ring_host.{ranges,notes,demoted,skips,overflow}`.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::RwLock;
use victory_devmem::GRANULE;

/// Ring buffers are a handful of large allocations.
const MOST: usize = 64;
/// The most bytes one view keeps: a view of a whole heap is no ring.
const RANGE_MOST: u64 = 256 << 20;

/// Page-rounded `[lo, hi)`, disjoint and never touching.
static RANGES: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());
static ANY: AtomicBool = AtomicBool::new(false);
static NOTES: AtomicU64 = AtomicU64::new(0);
static DEMOTED: AtomicU64 = AtomicU64::new(0);
static SKIPS: AtomicU64 = AtomicU64::new(0);
static OVERFLOW: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_SKIN_RING_HOST` (default on; `=0` = old).
pub(crate) fn switch() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = switch_on(std::env::var_os("VICTORY_SKIN_RING_HOST").as_deref());
            STATE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

fn switch_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// Whether ring pages have to be kept: tiles on, GPU-written pages allowed to be tiles, switch on.
pub(crate) fn active() -> bool {
    #[cfg(test)]
    if super::TEST_TRACKING.load(Relaxed) {
        return true;
    }
    switch() && super::super::enabled() && super::allowed()
}

/// A skinning dispatch writes `[start, start + len)`. Returns the live tiles sent home.
pub(crate) fn note(start: u64, len: u64) -> u64 {
    if len == 0 || start < 0x10000 || !active() {
        return 0;
    }
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len.min(RANGE_MOST)).div_ceil(GRANULE).saturating_mul(GRANULE);
    NOTES.fetch_add(1, Relaxed);
    let known = RANGES.read().iter().any(|&(a, b)| a <= lo && hi <= b);
    if !known && !add(lo, hi) {
        OVERFLOW.fetch_add(1, Relaxed);
        return 0;
    }
    // A repeat is free unless a promotion that was in flight at the first note landed since.
    if known && !super::super::owns(lo, hi - lo) {
        return 0;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    // The range is published before the demotion: `batch`'s `any_on_host` check under `REG` then refuses an in-flight promotion.
    let demoted = super::super::sync::demote_written_range(lo, hi - lo);
    DEMOTED.fetch_add(demoted, Relaxed);
    if !known {
        tracing::info!(start = format_args!("{lo:#x}"), len = hi - lo, demoted, "vram_tiles: skinning output kept on the host");
    }
    demoted
}

/// Enters `[lo, hi)`, merged with what it overlaps or touches; `false` when the list is full.
fn add(mut lo: u64, mut hi: u64) -> bool {
    let mut ranges = RANGES.write();
    let touches = |&(a, b): &(u64, u64), lo: u64, hi: u64| a <= hi && lo <= b;
    if ranges.len() >= MOST && !ranges.iter().any(|r| touches(r, lo, hi)) {
        return false;
    }
    while let Some(i) = ranges.iter().position(|r| touches(r, lo, hi)) {
        let (a, b) = ranges.swap_remove(i);
        (lo, hi) = (lo.min(a), hi.max(b));
    }
    ranges.push((lo, hi));
    ANY.store(true, Release);
    true
}

/// Whether nothing was ever kept (the callers' cheap exit).
#[inline]
pub(crate) fn empty() -> bool {
    !ANY.load(Acquire)
}

/// Whether `[start, start + len)` meets a kept page.
pub(crate) fn overlaps(start: u64, len: u64) -> bool {
    !empty() && RANGES.read().iter().any(|&(a, b)| start < b && a < start.saturating_add(len))
}

/// Whether the page at `va` is kept on the host.
#[inline]
pub(super) fn contains(va: u64) -> bool {
    !empty() && overlaps(va, 1)
}

/// [`contains`] for any alias of a page.
#[inline]
pub(super) fn any(vas: &[u64]) -> bool {
    !empty() && vas.iter().any(|&va| overlaps(va, 1))
}

/// A skip the promoter counted.
pub(super) fn skipped() {
    SKIPS.fetch_add(1, Relaxed);
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("ranges", RANGES.read().len() as u64),
        ("notes", NOTES.load(Relaxed)),
        ("demoted", DEMOTED.load(Relaxed)),
        ("skips", SKIPS.load(Relaxed)),
        ("overflow", OVERFLOW.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.ring_host.{n}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_ring_tests.rs"]
mod tests;
