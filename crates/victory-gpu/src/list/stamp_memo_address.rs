//! Keep tile addresses in the local memo only under the published map that proved them.
//! VICTORY_STAMP_MEMO_TILE=1 opts in. A shared copy has gens=MAX and no tile proof.
use super::{C, MEMO, Memo, count, shared};
use crate::phys::vram_tiles;

#[derive(Clone, Copy)]
pub(super) struct Tile {
    generation: u64,
    mirrors: u64,
}

impl Tile {
    #[cfg(test)]
    pub(super) fn for_test() -> Self {
        Self { generation: 42, mirrors: 3 }
    }

    #[inline]
    pub(super) fn begin() -> Option<Self> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_STAMP_MEMO_TILE").is_some_and(|v| v == "1"))
            || !vram_tiles::enabled()
        {
            return None;
        }
        let generation = vram_tiles::generation();
        (generation & 1 == 0).then(|| Self { generation, mirrors: crate::resource::tables_generation().0 })
    }

    fn matches(self, generation: u64, mirrors: u64) -> bool {
        generation & 1 == 0 && self.generation == generation && self.mirrors == mirrors
    }

    #[inline]
    pub(super) fn current(self) -> bool {
        self.matches(vram_tiles::generation(), crate::resource::tables_generation().0)
    }
}

// A previously uncut view can shrink when moved, then grow again on a later move.
pub(super) fn moved(m: &Memo, dev: u64, size: u32, gens: u64) -> Memo {
    let full = if m.full == 0 { m.size } else { m.full };
    Memo { dev, size, full, gens, tile: None, ..*m }
}

/// Resolve against the generation sampled before the lookup. A tile must cover
/// the entire requested extent, with the same address and no intervening publish.
pub(super) fn settle(s: usize, w: usize, m: &Memo, g: u64, dev: u64, size: u32, tile: Option<Tile>) {
    let was_fixed = m.gens != u64::MAX;
    let same = dev == m.dev && size == m.size;
    let missing = dev == 0 || dev == m.target;
    if !was_fixed && tile.is_none() && m.tile.is_none() {
        return;
    }
    let window = !missing && (!same || tile.is_some()) && vram_tiles::is_window_bda(dev);
    if !was_fixed && tile.is_some() {
        count(if missing { C::UnfixedMissing } else if window { C::UnfixedTile } else { C::UnfixedOther });
    }
    let full = if m.full == 0 { m.size } else { m.full };
    let proof = tile.filter(|t| {
        window && size == full
            && vram_tiles::device_address_for(m.target, u64::from(full)) == Some(dev)
            && t.current()
    });
    if proof.is_some() {
        count(C::TileProved);
    } else if !was_fixed && m.tile.is_none() {
        return;
    }
    let fixed = was_fixed && !window && (same || (!missing
        && crate::resource::covered_device_address(m.target, u64::from(size.max(1))) == Some(dev)));
    let mut now = moved(m, dev, size, if fixed { g } else { u64::MAX });
    now.tile = proof;
    MEMO.with(|t| {
        if let Some(t) = t.borrow_mut().as_mut()
            && t[s][w].words == m.words
        {
            t[s][w] = now;
        }
    });
    if was_fixed && !same && shared::enabled() {
        shared::put(&now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::EMPTY;

    #[test]
    fn tile_proof_expires_on_publish_or_mirror_change() {
        let t = Tile::for_test();
        assert!(t.matches(42, 3));
        assert!(!t.matches(43, 3));
        assert!(!t.matches(44, 3));
        assert!(!t.matches(42, 4));
        assert!(!Tile { generation: 43, mirrors: 3 }.matches(43, 3));
    }

    #[test]
    fn move_clears_tile_proof_and_preserves_cache_line_budget() {
        let t = Tile::for_test();
        let m = Memo { tile: Some(t), ..EMPTY };
        assert!(moved(&m, 123, 32, 7).tile.is_none());
        assert_eq!(std::mem::size_of::<Memo>(), 128);
    }
}
