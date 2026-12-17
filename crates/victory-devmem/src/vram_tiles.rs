//! Pure `(backing, page_idx)` 64 KiB tile registry for `VICTORY_VRAM_TILES=1`.
//!
//! Unlike 256 MiB backing-keyed chunks, every 64 KiB physical page is tracked independently and
//! bound into the sparse window at *all* of its live virtual alias pages (`va_page`). Every
//! view contiguous in title VA becomes contiguous in GPU BDA (`window_base + (va - origin)`)
//! with zero seams and zero memory duplication across aliases.

use std::collections::{BTreeMap, BTreeSet};

use crate::GRANULE;

/// One physical 64 KiB page: `(backing_id, page_idx)` where `page_idx = backing_offset / GRANULE`.
pub type PageKey = (u64, u64);

/// Book entry for a live 64 KiB VRAM tile.
pub struct TileEntry<T> {
    pub tile: T,
    /// All live virtual page bases (`va & !(GRANULE - 1)`) showing this physical page.
    pub aliases: BTreeSet<u64>,
    pub last_use: u64,
}

/// Immutable, lock-free snapshot of active protected virtual spans and window geometry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TileMap {
    /// Sorted, disjoint, merged intervals `[lo, hi)` of active tile-backed virtual pages.
    pub spans: Vec<(u64, u64)>,
    pub window_base: u64,
    pub window_origin: u64,
    pub window_size: u64,
}

impl TileMap {
    pub fn build(
        va_pages: impl Iterator<Item = u64>,
        window_base: u64,
        window_origin: u64,
        window_size: u64,
    ) -> Self {
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for va in va_pages {
            let end = va.saturating_add(GRANULE);
            match spans.last_mut() {
                Some((_, last_end)) if *last_end == va => *last_end = end,
                _ => spans.push((va, end)),
            }
        }
        Self { spans, window_base, window_origin, window_size }
    }

    /// If `va` starts inside a live tile span covered by the sparse window, returns the
    /// remaining contiguous byte span `(lo..hi)` from `va` to the end of the coalesced run.
    pub fn span_at(&self, va: u64) -> Option<(u64, u64)> {
        let idx = self.spans.partition_point(|&(lo, _)| lo <= va);
        let &(lo, hi) = idx.checked_sub(1).and_then(|i| self.spans.get(i))?;
        if va < hi { Some((lo, hi)) } else { None }
    }

    /// Window BDA for `va` when `va` falls inside a live tile span and the sparse window.
    pub fn device_address(&self, va: u64) -> Option<u64> {
        let _ = self.span_at(va)?;
        let off = va.checked_sub(self.window_origin)?;
        (off < self.window_size).then(|| self.window_base.wrapping_add(off))
    }

    /// Contiguous readable span length from `va` to the end of the tile run (clamped to window).
    pub fn device_room(&self, va: u64) -> Option<u64> {
        let (_, hi) = self.span_at(va)?;
        let win_end = self.window_origin.saturating_add(self.window_size);
        let end = hi.min(win_end);
        (va >= self.window_origin && va < end).then_some(end - va)
    }

    /// Whether `[start, end)` overlaps any protected tile page.
    pub fn owns_any(&self, start: u64, len: u64) -> bool {
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        if len == 0 {
            return false;
        }
        let idx = self.spans.partition_point(|&(_, hi)| hi <= start);
        self.spans.get(idx).is_some_and(|&(lo, _)| lo < end)
    }

    /// Clamps readable probe `[start, end)` so it never crosses into a protected tile page.
    pub fn readable_end(&self, start: u64, end: u64) -> u64 {
        if start >= end {
            return end;
        }
        let idx = self.spans.partition_point(|&(_, hi)| hi <= start);
        match self.spans.get(idx) {
            Some(&(lo, _)) if lo < end => lo.max(start),
            _ => end,
        }
    }
}

/// Mutable registry of promoted 64 KiB `(backing, page_idx)` VRAM tiles and their VA aliases.
pub struct TileRegistry<T> {
    tiles: BTreeMap<PageKey, TileEntry<T>>,
    va_to_page: BTreeMap<u64, PageKey>,
    host_pages: BTreeSet<PageKey>,
    freed_vas: BTreeSet<u64>,
    lost_vas: BTreeSet<u64>,
    pub tick: u64,
    pub placed_tiles: u64,
    pub cpu_demotions: u32,
}

impl<T> Default for TileRegistry<T> {
    fn default() -> Self {
        Self {
            tiles: BTreeMap::new(),
            va_to_page: BTreeMap::new(),
            host_pages: BTreeSet::new(),
            freed_vas: BTreeSet::new(),
            lost_vas: BTreeSet::new(),
            tick: 0,
            placed_tiles: 0,
            cpu_demotions: 0,
        }
    }
}

impl<T> TileRegistry<T> {
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    pub fn protected_granules(&self) -> usize {
        self.va_to_page.len()
    }

    pub fn is_host(&self, key: PageKey) -> bool {
        self.host_pages.contains(&key)
    }

    pub fn mark_host(&mut self, key: PageKey) {
        self.host_pages.insert(key);
    }

    pub fn was_freed(&self, addr: u64) -> bool {
        let va_page = addr & !(GRANULE - 1);
        self.freed_vas.contains(&va_page)
    }

    pub fn is_lost(&self, addr: u64) -> bool {
        let va_page = addr & !(GRANULE - 1);
        self.lost_vas.contains(&va_page)
    }

    pub fn owner(&self, addr: u64) -> Option<PageKey> {
        let va_page = addr & !(GRANULE - 1);
        self.va_to_page.get(&va_page).copied()
    }

    pub fn get(&self, key: PageKey) -> Option<&TileEntry<T>> {
        self.tiles.get(&key)
    }

    pub fn get_mut(&mut self, key: PageKey) -> Option<&mut TileEntry<T>> {
        self.tiles.get_mut(&key)
    }

    /// Inserts a newly promoted tile for `key` and binds all initial `alias_vas` (64 KiB page bases).
    pub fn insert_tile(&mut self, key: PageKey, tile: T, alias_vas: &[u64]) -> Vec<u64> {
        let mut aliases = BTreeSet::new();
        for &raw_va in alias_vas {
            let va_page = raw_va & !(GRANULE - 1);
            aliases.insert(va_page);
            self.freed_vas.remove(&va_page);
            self.lost_vas.remove(&va_page);
            self.va_to_page.insert(va_page, key);
        }
        let added: Vec<u64> = aliases.iter().copied().collect();
        let tick = self.tick;
        self.tiles.insert(key, TileEntry { tile, aliases, last_use: tick });
        self.placed_tiles = self.tiles.len() as u64;
        added
    }

    /// Adds a virtual alias page to an existing live tile, returning `true` if newly added.
    pub fn add_alias(&mut self, key: PageKey, va_page: u64) -> bool {
        let va_page = va_page & !(GRANULE - 1);
        let Some(entry) = self.tiles.get_mut(&key) else {
            return false;
        };
        if !entry.aliases.insert(va_page) {
            return false;
        }
        self.freed_vas.remove(&va_page);
        self.lost_vas.remove(&va_page);
        self.va_to_page.insert(va_page, key);
        true
    }

    /// Drops virtual aliases inside `[start, end)` when the title remaps/unmaps virtual memory.
    /// The underlying physical tile stays alive so a subsequent remap of the same backing page reuses it.
    pub fn drop_views_in(&mut self, start: u64, end: u64) -> Vec<u64> {
        let lo = start & !(GRANULE - 1);
        let hi = end.saturating_add(GRANULE - 1) & !(GRANULE - 1);
        if lo >= hi {
            return Vec::new();
        }
        let gone: Vec<(u64, PageKey)> = self
            .va_to_page
            .range(lo..hi)
            .map(|(&va, &key)| (va, key))
            .collect();
        let mut out = Vec::with_capacity(gone.len());
        for (va, key) in gone {
            self.va_to_page.remove(&va);
            if let Some(entry) = self.tiles.get_mut(&key) {
                entry.aliases.remove(&va);
            }
            self.freed_vas.insert(va);
            out.push(va);
        }
        out
    }

    /// Demotes `key` out of the live tile registry, returning its entry and all live alias VAs.
    pub fn demote_page(
        &mut self,
        key: PageKey,
        mark_host: bool,
        lost: bool,
    ) -> Option<(TileEntry<T>, Vec<u64>)> {
        let entry = self.tiles.remove(&key)?;
        let aliases: Vec<u64> = entry.aliases.iter().copied().collect();
        for &va in &aliases {
            if self.va_to_page.get(&va) == Some(&key) {
                self.va_to_page.remove(&va);
            }
            if lost {
                self.lost_vas.insert(va);
            } else {
                self.freed_vas.insert(va);
            }
        }
        if mark_host {
            self.host_pages.insert(key);
            self.cpu_demotions = self.cpu_demotions.saturating_add(1);
        }
        self.placed_tiles = self.tiles.len() as u64;
        Some((entry, aliases))
    }

    /// Returns all keys in `backing` overlapping byte range `[offset, offset + len)`.
    pub fn overlapping(&self, backing: u64, offset: u64, len: u64) -> Vec<(PageKey, u64, u64)> {
        if len == 0 {
            return Vec::new();
        }
        let start_page = offset / GRANULE;
        let end_byte = offset.saturating_add(len);
        let end_page = end_byte.saturating_sub(1) / GRANULE;
        let mut hits = Vec::new();
        for (&key, _) in self.tiles.range((backing, start_page)..=(backing, end_page)) {
            let page_start = key.1 * GRANULE;
            let page_end = page_start + GRANULE;
            let lo = offset.max(page_start);
            let hi = end_byte.min(page_end);
            if lo < hi {
                hits.push((key, lo - page_start, hi - lo));
            }
        }
        hits
    }

    /// Collects keys whose backing `is_dead` predicate holds.
    pub fn dead(&self, is_dead: &dyn Fn(&T) -> bool) -> Vec<PageKey> {
        self.tiles
            .iter()
            .filter_map(|(&k, e)| is_dead(&e.tile).then_some(k))
            .collect()
    }

    /// Coldest live tile key (lowest `last_use`).
    pub fn coldest(&self) -> Option<PageKey> {
        self.tiles
            .iter()
            .min_by_key(|(_, e)| e.last_use)
            .map(|(&k, _)| k)
    }

    pub fn keys_and_tiles(&self) -> Vec<(PageKey, &T)> {
        self.tiles.iter().map(|(&k, e)| (k, &e.tile)).collect()
    }

    pub fn snapshot_map(&self, window_base: u64, window_origin: u64, window_size: u64) -> TileMap {
        TileMap::build(
            self.va_to_page.keys().copied(),
            window_base,
            window_origin,
            window_size,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = GRANULE;

    #[test]
    fn alias_coherent_promotion_coalesces_contiguous_vas_and_survives_single_fault() {
        let mut reg = TileRegistry::default();
        // Scattered physical pages (backing=1, page 9 and page 2) mapped at contiguous VAs.
        let va0 = 0x1000_0000;
        let va1 = va0 + P;
        let alias = 0x2000_0000; // Alias of page 9 at another virtual address.
        reg.insert_tile((1, 9), "tile_A", &[va0, alias]);
        reg.insert_tile((1, 2), "tile_B", &[va1]);

        let map = reg.snapshot_map(0x5e_0000_0000, 0, 512 << 30);
        // Contiguous VA pages va0..va1 coalesce into one 128 KiB span!
        assert_eq!(map.device_address(va0), Some(0x5e_0000_0000 + va0));
        assert_eq!(map.device_room(va0), Some(2 * P));
        assert_eq!(map.device_address(alias + 0x100), Some(0x5e_0000_0000 + alias + 0x100));
        assert!(map.owns_any(va0 + 0x1000, 16));
        assert_eq!(map.readable_end(va0 - P, va0 + P), va0);

        // CPU faults on `alias` -> demotes (1, 9), removing both `va0` and `alias`, leaving `va1`.
        let (entry, aliases) = reg.demote_page((1, 9), true, false).unwrap();
        assert_eq!(entry.tile, "tile_A");
        assert_eq!(aliases, vec![va0, alias]);
        assert!(reg.is_host((1, 9)));
        assert_eq!(reg.owner(va0), None);
        assert_eq!(reg.owner(alias), None);
        assert_eq!(reg.owner(va1), Some((1, 2)));
        assert!(reg.was_freed(va0) && reg.was_freed(alias));
    }

    #[test]
    fn drop_views_in_keeps_physical_tile_alive_for_later_remap() {
        let mut reg = TileRegistry::default();
        reg.insert_tile((7, 3), "tile_3", &[0x4000_0000]);
        let dropped = reg.drop_views_in(0x4000_0000, 0x4001_0000);
        assert_eq!(dropped, vec![0x4000_0000]);
        assert_eq!(reg.len(), 1, "physical tile stays alive");
        assert_eq!(reg.owner(0x4000_0000), None);
        assert!(reg.add_alias((7, 3), 0x5000_0000));
        assert_eq!(reg.owner(0x5000_0000), Some((7, 3)));
    }

    #[test]
    fn overlapping_finds_partial_writes_inside_single_tile() {
        let mut reg = TileRegistry::default();
        reg.insert_tile((5, 2), "tile_2", &[0x1000_0000]);
        let hits = reg.overlapping(5, 2 * P + 0x2000, 0x8000);
        assert_eq!(hits, vec![((5, 2), 0x2000, 0x8000)]);
    }
}
