//! Keep tile addresses in the local memo only under the published map that proved them.
//! VICTORY_STAMP_MEMO_TILE: default on (`=0` = old: re-resolve every tile-window hit). A shared copy has gens=MAX
//! and no tile proof.
use super::{C, MEMO, Memo, count, shared};
use crate::phys::vram_tiles;

#[derive(Clone, Copy)]
pub(super) struct Tile {
    generation: u64,
    mirrors: u64,
}

impl Tile {
    #[inline]
    pub(super) fn parts(self) -> (u64, u64) {
        (self.generation, self.mirrors)
    }

    #[inline]
    pub(super) fn from_parts(generation: u64, mirrors: u64) -> Self {
        Self { generation, mirrors }
    }

    #[cfg(test)]
    pub(super) fn for_test() -> Self {
        Self { generation: 42, mirrors: 3 }
    }

    #[inline]
    pub(super) fn begin() -> Option<Self> {
        static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let on = match ON.load(std::sync::atomic::Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => init_tile_on(&ON),
        };
        if !on || !vram_tiles::enabled() {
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
    // A tile may have gone home. Only restore host reuse after checking the
    // original extent, including any tail that a shorter import had cut.
    let recover = !was_fixed && tile.is_some() && !window && !missing && size == full
        && crate::resource::covered_device_address(m.target, u64::from(full.max(1))) == Some(dev)
        && tile.is_some_and(Tile::current);
    if proof.is_some() {
        count(C::TileProved);
    } else if recover {
        count(C::HostRecovered);
    } else if !was_fixed && m.tile.is_none() {
        return;
    }
    let fixed = recover || (was_fixed && !window && (same || (!missing
        && crate::resource::covered_device_address(m.target, u64::from(size.max(1))) == Some(dev))));
    let mut now = moved(m, dev, size, if fixed { g } else { u64::MAX });
    now.tile = proof;
    if super::blood::enabled() {
        super::blood::update_at(w, &now);
    } else {
        MEMO.with(|t| {
            if let Some(t) = t.borrow_mut().as_mut()
                && t[s][w].words == m.words
            {
                t[s][w] = now;
            }
        });
    }
    if was_fixed && !same && shared::enabled() {
        shared::put(&now);
    }
}

#[cold]
fn init_tile_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_MEMO_TILE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

#[cold]
fn init_revalidate_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_MEMO_TILE_REVALIDATE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// `VICTORY_STAMP_MEMO_TILE_REVALIDATE` (default on, `=0` = old): an expired tile proof whose view still lies whole in
/// the same tile run is renewed from the tile map alone. A tile-map publish (~12 a frame) expires every proof, and
/// each expired hit asked the whole resolve chain again (`readdress_unfixed`, `unfixed_tile` 1.94 M in w219).
/// Same trust as the proof: a full-extent view (`size == full`), the same device address from the tile map, the
/// mirror/import tables unchanged since the proof, an even tile generation before and after the lookup.
pub(super) fn revalidate(s: usize, w: usize, m: &Memo) -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let Some(old) = m.tile else { return false };
    let on = match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_revalidate_on(&ON),
    };
    if !on {
        return false;
    }
    let full = if m.full == 0 { m.size } else { m.full };
    if m.size != full || m.dev == 0 || m.target < 0x10000 {
        return false;
    }
    let Some(now) = Tile::begin() else { return false };
    if now.mirrors != old.mirrors || vram_tiles::device_address_for(m.target, u64::from(full)) != Some(m.dev) || !now.current() {
        return false;
    }
    if super::blood::enabled() {
        super::blood::update_tile(w, m.words, now);
    } else {
        MEMO.with(|t| {
            if let Some(t) = t.borrow_mut().as_mut()
                && t[s][w].words == m.words
            {
                t[s][w].tile = Some(now);
            }
        });
    }
    count(C::TileRevalidated);
    true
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
    fn only_a_matching_full_import_restores_host_reuse() {
        use crate::resource::{hold_import, retire_imports};
        let _serial = crate::test_serial::lock();
        super::super::clear();
        let base = 0x6d00_0000_0000;
        let dev = 0xd000_0000_0000;
        hold_import(base, 4096, 8, dev);
        let m = Memo { target: base, words: [3, 5], size: 64, ..EMPTY };
        super::super::l1_put(0, m);
        let tile = Tile { generation: vram_tiles::generation(), mirrors: crate::resource::tables_generation().0 };
        let cached = || {
            if super::super::blood::enabled() {
                super::super::blood::lookup(m.words).unwrap().1
            } else {
                MEMO.with(|t| t.borrow().as_ref().unwrap()[0][0])
            }
        };
        for (addr, len) in [(dev, 32), (dev + 1, 64), (0, 64), (base, 64)] {
            settle(0, 0, &m, 12, addr, len, Some(tile));
            assert_eq!(cached().gens, u64::MAX);
        }
        settle(0, 0, &m, 12, dev, 64, Some(Tile { generation: tile.generation + 2, ..tile }));
        assert_eq!(cached().gens, u64::MAX);
        settle(0, 0, &m, 12, dev, 64, Some(tile));
        assert_eq!((cached().dev, cached().gens), (dev, 12));
        assert!(cached().tile.is_none());
        retire_imports(base, base + 4096);
        super::super::clear();
    }

    #[test]
    fn move_clears_tile_proof_and_preserves_cache_line_budget() {
        let t = Tile::for_test();
        let m = Memo { tile: Some(t), ..EMPTY };
        assert!(moved(&m, 123, 32, 7).tile.is_none());
        assert_eq!(std::mem::size_of::<Memo>(), 128);
    }
}
