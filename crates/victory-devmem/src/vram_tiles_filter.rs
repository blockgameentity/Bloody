//! Lock-free answers to "is there a tile of this backing range?" and "is this VA range excluded?", kept by the registry as it changes.
//!
//! **Why.** The remap fast path used to answer both from sorted snapshots rebuilt whenever a tile or an exclusion changed. The rebuild
//! walked every tile key and every excluded page *under the registry lock*, so each promotion, demotion and exclusion paid for the size
//! of the book: w238 held the lock 98 us per exclusion scope (20,576 of them, no `mprotect` inside), and the threads that only had
//! to learn that a backing write hits no tile waited 13.39 s for the lock. Here a change costs one counter or one bit.
//!
//! * [`LiveFilters::may_hold_tiles`]: counters by `(backing, page)`, hashed. It may say "maybe" for a page with no tile (another page
//!   shares the counter), never "no" for a page that has one.
//! * [`LiveFilters::all_excluded`] / [`LiveFilters::may_exclude`]: one bit per 64 KiB page below 2^40, exact. Pages above it are only
//!   counted: `may_exclude` is "maybe" while there is one, `all_excluded` is always "no".
//!
//! **Order.** A tile is counted before its bytes are read from the backing ([`LiveFilters::add_tile`] ends in a `SeqCst` fence) and
//! `may_hold_tiles` begins with one. So of a writer that stored bytes and then asked, and a promotion that counted its tile and then read
//! the bytes, at least one sees the other: either the writer finds the tile, or the tile was filled with the writer's bytes.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, SeqCst}, fence};

use super::{PageKey, TileRegistry, push_span};
use crate::GRANULE;

const COUNT_LOG2: u32 = 18;
const COUNTS: usize = 1 << COUNT_LOG2;
/// 2^40 bytes of address space in 64 KiB pages.
pub(super) const VA_PAGES: u64 = 1 << 24;
pub(super) const VA_WORDS: usize = (VA_PAGES / 64) as usize;

/// Made for a `static`: 3 MiB of zeroes the host only backs where they are touched.
pub struct LiveFilters {
    tiles: [AtomicU32; COUNTS],
    excluded: [AtomicU64; VA_WORDS],
    /// Excluded pages at or above 2^40.
    far: AtomicU64,
}

impl Default for LiveFilters {
    #[allow(clippy::large_unopt_stack_frames)] // constructed only for static storage
    fn default() -> Self {
        Self::new()
    }
}

/// Consecutive pages of a backing use consecutive counters, so two pages of one backing only meet 16 GiB apart.
#[inline]
fn slot(backing: u64, page: u64) -> usize {
    let base = backing.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - COUNT_LOG2);
    (base.wrapping_add(page) & (COUNTS as u64 - 1)) as usize
}

/// The words `[lo, hi)` (byte addresses below 2^40) touches, each with the mask of its pages in the range.
pub(super) fn words(lo: u64, hi: u64) -> impl Iterator<Item = (usize, u64)> {
    let (first, end) = (lo / GRANULE, hi.div_ceil(GRANULE));
    (first / 64..end.div_ceil(64)).map(move |w| {
        let from = first.saturating_sub(w * 64).min(63);
        let to = (end - w * 64).min(64);
        (w as usize, (u64::MAX << from) & (u64::MAX >> (64 - to)))
    })
}

impl LiveFilters {
    #[allow(clippy::large_unopt_stack_frames)] // const fn initializer for static storage
    pub const fn new() -> Self {
        Self { tiles: [const { AtomicU32::new(0) }; COUNTS], excluded: [const { AtomicU64::new(0) }; VA_WORDS], far: AtomicU64::new(0) }
    }

    pub(super) fn add_tile(&self, (backing, page): PageKey) {
        self.tiles[slot(backing, page)].fetch_add(1, SeqCst);
        fence(SeqCst);
    }

    pub(super) fn remove_tile(&self, (backing, page): PageKey) {
        self.tiles[slot(backing, page)].fetch_sub(1, SeqCst);
    }

    pub(super) fn set_excluded(&self, va: u64) {
        let page = va / GRANULE;
        if page < VA_PAGES {
            self.excluded[(page / 64) as usize].fetch_or(1 << (page % 64), SeqCst);
        } else {
            self.far.fetch_add(1, SeqCst);
        }
    }

    pub(super) fn clear_excluded(&self, va: u64) {
        let page = va / GRANULE;
        if page < VA_PAGES {
            self.excluded[(page / 64) as usize].fetch_and(!(1 << (page % 64)), SeqCst);
        } else {
            self.far.fetch_sub(1, SeqCst);
        }
    }

    /// Whether a page of `[first, end)` of `backing` may be a tile; `false` is certain.
    #[inline]
    pub fn may_hold_tiles(&self, backing: u64, first: u64, end: u64) -> bool {
        fence(SeqCst);
        if end.saturating_sub(first) >= COUNTS as u64 {
            return true;
        }
        (first..end).any(|page| self.tiles[slot(backing, page)].load(Acquire) != 0)
    }

    /// Whether a page of `[lo, hi)` may be excluded; `false` is certain.
    #[inline]
    pub fn may_exclude(&self, lo: u64, hi: u64) -> bool {
        const TOP: u64 = VA_PAGES * GRANULE;
        if hi > TOP && self.far.load(Acquire) != 0 {
            return true;
        }
        let hi = hi.min(TOP);
        lo < hi && words(lo, hi).any(|(w, mask)| self.excluded[w].load(Acquire) & mask != 0)
    }

    /// Whether every page `[lo, hi)` touches is excluded; `true` is certain.
    #[inline]
    pub fn all_excluded(&self, lo: u64, hi: u64) -> bool {
        lo < hi && hi <= VA_PAGES * GRANULE && words(lo, hi).all(|(w, mask)| self.excluded[w].load(Acquire) & mask == mask)
    }

    /// Tiles counted now (tests, counters).
    pub fn tiles(&self) -> u64 {
        self.tiles.iter().map(|c| u64::from(c.load(Relaxed))).sum()
    }
}

impl<T> TileRegistry<T> {
    /// Keeps `filters` in step with this (still empty) registry from now on.
    pub fn attach_filters(&mut self, filters: &'static LiveFilters) {
        debug_assert!(self.tiles.is_empty() && self.excluded_vas.is_empty());
        self.filters = Some(filters);
    }

    /// Returns and clears `(tiles_dirty, excluded_dirty)` since the last sync of `RemapIndex`.
    pub fn take_remap_dirty(&mut self) -> (bool, bool) {
        let out = (self.tiles_dirty, self.excluded_dirty);
        self.tiles_dirty = false;
        self.excluded_dirty = false;
        out
    }

    /// Sorted, merged `(backing, start_page, end_page_excl)` runs covering all live tiles.
    /// Adjacent/nearby pages within 64 granules are merged so the index stays tiny.
    pub fn backing_ranges(&self) -> Vec<(u64, u64, u64)> {
        const GAP: u64 = 64;
        let mut out: Vec<(u64, u64, u64)> = Vec::new();
        for &(backing, page) in self.tiles.keys() {
            match out.last_mut() {
                Some((b, _, hi)) if *b == backing && page <= hi.saturating_add(GAP) => {
                    *hi = (*hi).max(page.saturating_add(1));
                }
                _ => out.push((backing, page, page.saturating_add(1))),
            }
        }
        out
    }

    /// Sorted, disjoint, merged `[lo, hi)` byte spans of all excluded VA pages.
    pub fn excluded_spans(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for &va in &self.excluded_vas {
            push_span(&mut out, va);
        }
        out
    }
}

#[cfg(test)]
#[path = "vram_tiles_filter_tests.rs"]
mod tests;
