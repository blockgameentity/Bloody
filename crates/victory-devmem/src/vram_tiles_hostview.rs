//! Which live tiles the GPU may also read through their **host** copy (`VICTORY_MIXED_HOST_VIEW`): one bit per 64 KiB page below 2^40.
//!
//! A descriptor has one base address, so a view half in tiles and half in host memory needs one copy of all its bytes. When every tile
//! under it is a clean copy of its host page, the host has them all and no tile has to go home. The registry only keeps the *grants*; the
//! caller decides what is clean.
//!
//! * **A tile is granted whole.** Every alias of a granted tile carries the bit: `grant` sets it on all of them, and `add_alias` gives it to a
//!   new one. So whoever is about to write through *any* alias finds it with one lock-free look at that alias ([`HostViews::any`]).
//! * **A grant dies with its tile.** Inserting a tile clears the bits of its pages before the map that shows it is published, so in a
//!   published map a set bit is about *this* tile. A bit left over a page that is no tile any more says nothing (its host page is the only
//!   copy) and is left alone on purpose: a writer that raced the demotion still finds it, takes the registry lock and so waits for the
//!   map without the tile, instead of resolving its address from the old one.
//! * **Order against a writer.** The granter sets the bits, fences, then looks at the writer's marks; the writer marks, fences, then looks at
//!   the bits. At least one of them sees the other.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, SeqCst}};

use super::filter::{VA_PAGES, VA_WORDS, words};
use super::{PageKey, TileEntry, TileMap, TileRegistry};
use crate::GRANULE;

const TOP: u64 = VA_PAGES * GRANULE;

/// Made for a `static`: 2 MiB of zeroes the host only backs where they are touched.
pub struct HostViews {
    words: [AtomicU64; VA_WORDS],
}

impl Default for HostViews {
    #[allow(clippy::large_unopt_stack_frames)] // constructed only for static storage
    fn default() -> Self {
        Self::new()
    }
}

impl HostViews {
    #[allow(clippy::large_unopt_stack_frames)] // const fn initializer for static storage
    pub const fn new() -> Self {
        Self { words: [const { AtomicU64::new(0) }; VA_WORDS] }
    }

    fn set(&self, va: u64) {
        let page = va / GRANULE;
        debug_assert!(page < VA_PAGES);
        self.words[(page / 64) as usize].fetch_or(1 << (page % 64), SeqCst);
    }

    fn clear(&self, va: u64) {
        let page = va / GRANULE;
        if page < VA_PAGES && self.has(va) {
            self.words[(page / 64) as usize].fetch_and(!(1 << (page % 64)), SeqCst);
        }
    }

    /// Whether the page of `va` carries a grant. Never above 2^40.
    #[inline]
    pub fn has(&self, va: u64) -> bool {
        let page = va / GRANULE;
        page < VA_PAGES && self.words[(page / 64) as usize].load(Acquire) & (1 << (page % 64)) != 0
    }

    /// Whether a page `[lo, hi)` touches carries a grant (perhaps of a tile that is gone); `false` is certain.
    #[inline]
    pub fn any(&self, lo: u64, hi: u64) -> bool {
        let hi = hi.min(TOP);
        lo < hi && words(lo, hi).any(|(w, mask)| self.words[w].load(Acquire) & mask != 0)
    }

    /// The first byte at or after `lo`, before `hi`, whose page is a tile of `map` (ready or pending) without a grant; `hi` when none is.
    pub fn first_refused(&self, map: &TileMap, lo: u64, hi: u64) -> u64 {
        let mut at = hi;
        for spans in [&map.spans, &map.pending_spans] {
            let from = spans.partition_point(|&(_, end)| end <= lo);
            for &(s, e) in spans[from..].iter().take_while(|&&(s, _)| s < at) {
                let mut va = s.max(lo);
                let end = e.min(at);
                while va < end && self.has(va) {
                    va = (va & !(GRANULE - 1)) + GRANULE;
                }
                if va < end {
                    at = va;
                    break;
                }
            }
        }
        at
    }
}

impl<T> TileRegistry<T> {
    /// Keeps `views` in step with this (still empty) registry from now on.
    pub fn attach_host_views(&mut self, views: &'static HostViews) {
        debug_assert!(self.tiles.is_empty());
        self.host_views = Some(views);
    }

    /// Whether the tile `key` is granted (its bit is on every alias).
    pub fn host_viewed(&self, key: PageKey) -> bool {
        let Some(v) = self.host_views else { return false };
        self.tiles.get(&key).is_some_and(|e| e.aliases.iter().any(|&va| v.has(va)))
    }

    /// The granted tiles with a page in `[lo, hi)`, each once.
    pub fn host_viewed_in(&self, lo: u64, hi: u64) -> Vec<PageKey> {
        let Some(v) = self.host_views else { return Vec::new() };
        let lo = lo & !(GRANULE - 1);
        let keys: BTreeSet<PageKey> = self.va_to_page.range(lo..hi.max(lo)).filter(|&(&va, _)| v.has(va)).map(|(_, &key)| key).collect();
        keys.into_iter().collect()
    }

    /// The tiles with a page in `[lo, hi)`, each once.
    pub fn tiles_in(&self, lo: u64, hi: u64) -> BTreeSet<PageKey> {
        let lo = lo & !(GRANULE - 1);
        self.va_to_page.range(lo..hi.max(lo)).map(|(_, &key)| key).collect()
    }

    /// Sets the grant of `keys` on all their aliases: whether any of them was not granted. `None` (and nothing set) when one is no tile, or
    /// has an alias the bitmap does not reach.
    pub fn grant_host_view(&mut self, keys: &BTreeSet<PageKey>) -> Option<bool> {
        let v = self.host_views?;
        let entry = |k: &PageKey| self.tiles.get(k).filter(|e| !e.aliases.is_empty() && e.aliases.iter().all(|&va| va < TOP));
        if !keys.iter().all(|k| entry(k).is_some()) {
            return None;
        }
        let mut new = false;
        for va in keys.iter().filter_map(entry).flat_map(|e: &TileEntry<T>| &e.aliases) {
            if !v.has(*va) {
                v.set(*va);
                new = true;
            }
        }
        Some(new)
    }

    /// Takes the grant of `keys` back (the granter saw a writer's mark).
    pub fn revoke_host_view(&mut self, keys: &BTreeSet<PageKey>) {
        let Some(v) = self.host_views else { return };
        for va in keys.iter().filter_map(|k| self.tiles.get(k)).flat_map(|e| &e.aliases) {
            v.clear(*va);
        }
    }

    /// Before `va` becomes an alias of `key`: puts the grant of a granted tile on it, so a writer through `va` finds it from now on. Whether
    /// the tile is granted: the caller then looks for a writer that marked `va` before.
    pub fn share_host_view(&self, key: PageKey, va: u64) -> bool {
        let granted = self.host_viewed(key);
        if granted && va < TOP && let Some(v) = self.host_views {
            v.set(va);
        }
        granted
    }

    /// `va` was just made a page of `key`: it carries what the tile's other aliases carry.
    pub(super) fn host_view_of_new_alias(&self, key: PageKey, va: u64) {
        let Some(v) = self.host_views else { return };
        let granted = self.tiles.get(&key).is_some_and(|e| e.aliases.iter().any(|&a| a != va && v.has(a)));
        if granted && va < TOP { v.set(va) } else { v.clear(va) }
    }

    /// `va` shows a tile made just now: whatever its bit said was about another one.
    pub(super) fn host_view_of_new_tile(&self, va: u64) {
        if let Some(v) = self.host_views {
            v.clear(va);
        }
    }
}

#[cfg(test)]
#[path = "vram_tiles_hostview_tests.rs"]
mod tests;
