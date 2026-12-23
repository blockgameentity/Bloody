//! `REG` answers without `REG`: the lock-free mirror of the tile keys and exclusions (`victory_devmem::vram_tiles::LiveFilters`) and the
//! callers that ask it instead of locking.
//!
//! **Why (w238).** `on_backing_written` took `REG` 138,550 times to learn, nearly always, that the written bytes belong to no tile (0.7 us of
//! work), and waited 13.39 s for it: behind demotions (2.79 s), exclusions (2.69 s), the promoter (2.51 s), faults (1.88 s). The exclusions held
//! it 98 us a scope with no syscall inside, because every release after a change rebuilt the remap index from the whole book.
//!
//! * `VICTORY_VRAM_PAGE_FILTER` (default on, `=0` = the rebuilt index): the remap fast path reads the filters, and a release rebuilds nothing.
//! * `VICTORY_BACKING_WRITE_FAST` (default on, `=0` = always lock): a backing write whose pages hold no tile returns at once. Safe
//!   against a promotion in flight: the tile is counted before its bytes are read from the backing, which already holds the written ones.
//! * `VICTORY_EXCLUDE_FAST` (default on, `=0` = always lock): an exclusion of pages that are all excluded already, with no tile over them,
//!   changes nothing and returns. No skip epoch is bumped: the promoter's cached answers stay right.
//!
//! The last two need the first.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::LiveFilters;

/// The mirror of `super::super::REG` (`RegLock::global` attaches it).
static FILTERS: LiveFilters = LiveFilters::new();

static WRITES_SKIPPED: AtomicU64 = AtomicU64::new(0);
static WRITES_LOCKED: AtomicU64 = AtomicU64::new(0);
static EXCLUDES_SKIPPED: AtomicU64 = AtomicU64::new(0);
static EXCLUDES_LOCKED: AtomicU64 = AtomicU64::new(0);

/// A default-on switch, read once.
pub(in crate::phys::vram_tiles) fn on(cell: &AtomicU8, var: &str) -> bool {
    match cell.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let v = std::env::var(var).map_or(true, |v| v.trim() != "0");
            cell.store(if v { 2 } else { 1 }, Relaxed);
            v
        }
    }
}

/// The filters, unless `VICTORY_VRAM_PAGE_FILTER=0`.
#[inline]
pub(in crate::phys::vram_tiles) fn filters() -> Option<&'static LiveFilters> {
    static ON: AtomicU8 = AtomicU8::new(0);
    on(&ON, "VICTORY_VRAM_PAGE_FILTER").then_some(&FILTERS)
}

/// Whether the bytes `[offset, offset + len)` of `backing` surely belong to no tile of `f`.
fn writes_no_tile(f: &LiveFilters, backing: u64, offset: u64, len: u64) -> bool {
    len == 0 || !f.may_hold_tiles(backing, offset / GRANULE, (offset.saturating_add(len - 1) / GRANULE).saturating_add(1))
}

/// `on_backing_written` has nothing to do for these bytes, which the backing already holds.
#[inline]
pub(in crate::phys::vram_tiles) fn skip_backing_write(backing: u64, offset: u64, len: u64) -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    let skip = on(&ON, "VICTORY_BACKING_WRITE_FAST") && filters().is_some_and(|f| writes_no_tile(f, backing, offset, len));
    if skip { &WRITES_SKIPPED } else { &WRITES_LOCKED }.fetch_add(1, Relaxed);
    skip
}

/// Excluding the pages `[lo, hi)` would change nothing: all of them are excluded and none shows a tile.
#[inline]
pub(in crate::phys::vram_tiles) fn skip_exclude(lo: u64, hi: u64) -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    let skip = lo < hi
        && on(&ON, "VICTORY_EXCLUDE_FAST")
        && filters().is_some_and(|f| f.all_excluded(lo, hi))
        // A tile of an excluded page is on its way home: its demotion may still need this caller to wait for it.
        && !super::super::PUBLISHED.load().owns_any(lo, hi - lo);
    if skip { &EXCLUDES_SKIPPED } else { &EXCLUDES_LOCKED }.fetch_add(1, Relaxed);
    skip
}

pub(super) fn push_stats(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("filter.on", u64::from(filters().is_some())),
        ("backing_write.skipped", WRITES_SKIPPED.load(Relaxed)),
        ("backing_write.locked", WRITES_LOCKED.load(Relaxed)),
        ("exclude.skipped", EXCLUDES_SKIPPED.load(Relaxed)),
        ("exclude.locked", EXCLUDES_LOCKED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_filter_tests.rs"]
mod tests;
