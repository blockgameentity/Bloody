//! Which live tiles to look at: the dead ones, the coldest ones, all of them (the registry in `vram_tiles.rs`).

use super::{PageKey, TileRegistry};

impl<T> TileRegistry<T> {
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

    /// Up to `count` coldest live tiles satisfying `can_evict`.
    pub fn coldest_n(&self, count: usize, can_evict: &dyn Fn(&T) -> bool) -> Vec<PageKey> {
        if count == 0 {
            return Vec::new();
        }
        let mut cands: Vec<(u64, PageKey)> = self
            .tiles
            .iter()
            .filter(|(_, e)| can_evict(&e.tile))
            .map(|(&k, e)| (e.last_use, k))
            .collect();
        if cands.len() > count {
            cands.select_nth_unstable(count);
            cands.truncate(count);
        }
        cands.sort_unstable();
        cands.into_iter().map(|(_, k)| k).collect()
    }

    pub fn keys_and_tiles(&self) -> Vec<(PageKey, &T)> {
        self.tiles.iter().map(|(&k, e)| (k, &e.tile)).collect()
    }
}
