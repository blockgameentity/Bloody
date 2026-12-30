//! Host-bound pages of the tile window (`VICTORY_VRAM_TILES_HOSTBIND`): a 64 KiB page of a title
//! view that stays in host memory (its memfd page, imported and bound into the sparse window at its
//! title address) while its neighbours are VRAM tiles, so a view that starts or ends inside a page the
//! CPU keeps writing is still one device-contiguous range.
//!
//! The registry only books *where* such a page is bound; the memory object lives with the caller.
//! Rules the callers rely on (reference-model tests below):
//! - one authoritative copy: a physical page is a VRAM tile **or** host-bound, never both (a
//!   host-bound page is never protected, so the CPU writes it directly and the GPU sees the same bytes);
//! - a host-bound VA is excluded from promotion (`is_va_excluded`), so no tile appears on any alias
//!   of its page while it is bound;
//! - the span map counts it for device reach (`device_room`, `device_address`) but not as a tile
//!   (`owns_*`, `prot_none_spans`): the CPU path never treats it as protected.

use std::sync::Arc;

use super::{PageKey, TileMap, TileRegistry, empty_spans, push_span};
use crate::GRANULE;

impl TileMap {
    /// This map with `host_spans` (sorted, merged, disjoint from `spans`) joining its device reach.
    pub fn with_host(mut self, host_spans: Vec<(u64, u64)>) -> Self {
        if host_spans.is_empty() {
            self.reach_spans = empty_spans();
            self.host_spans = empty_spans();
            self.reach_eytz = None;
        } else {
            self.reach_spans = union_arc(&self.spans, &host_spans);
            self.reach_eytz = super::build_eytz(&self.reach_spans);
            self.host_spans = Arc::new(host_spans);
        }
        self
    }

    /// Whether `va` lies in a host-bound page.
    pub fn is_host_bound(&self, va: u64) -> bool {
        let i = self.host_spans.partition_point(|&(_, hi)| hi <= va);
        self.host_spans.get(i).is_some_and(|&(lo, _)| lo <= va)
    }
}

pub(super) fn union_arc(a: &[(u64, u64)], b: &[(u64, u64)]) -> Arc<Vec<(u64, u64)>> {
    Arc::new(union(a, b))
}

/// Merged union of two sorted, merged interval lists.
fn union(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let imbalanced = (a.len() >= b.len().saturating_mul(4) && a.len() >= 32)
        || (b.len() >= a.len().saturating_mul(4) && b.len() >= 32);
    if imbalanced && victory_blood::devmem_v2::enabled() {
        let mut out = vec![(0u64, 0u64); a.len() + b.len()];
        if let Some(n) = victory_blood::devmem_v2::spans_union(a, b, &mut out) {
            out.truncate(n);
            return out;
        }
    }
    if victory_blood::devmem_ops::enabled() {
        let mut out = vec![(0u64, 0u64); a.len() + b.len()];
        if let Some(n) = victory_blood::devmem_ops::spans_union(a, b, &mut out) {
            out.truncate(n);
            return out;
        }
    }
    union_rust(a, b)
}

fn union_rust(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let next = if j >= b.len() || (i < a.len() && a[i].0 <= b[j].0) { i += 1; a[i - 1] } else { j += 1; b[j - 1] };
        match out.last_mut() {
            Some(last) if next.0 <= last.1 => last.1 = last.1.max(next.1),
            _ => out.push(next),
        }
    }
    out
}

impl<T> TileRegistry<T> {
    /// Books `va_page` as bound to the host memory of physical page `key`. Refused (`false`) when a
    /// tile of `key` exists (two copies), another tile owns the VA, or the VA is already host-bound.
    pub fn bind_host_va(&mut self, va_page: u64, key: PageKey) -> bool {
        let va = va_page & !(GRANULE - 1);
        if self.tiles.contains_key(&key) || self.va_to_page.contains_key(&va) || self.host_bound.contains_key(&va) {
            return false;
        }
        self.light_ok.set(false);
        self.host_bound.insert(va, key);
        if self.excluded_vas.insert(va) && let Some(f) = self.filters {
            f.set_excluded(va);
        }
        self.excluded_dirty = true;
        self.freed_vas.remove(&va);
        self.lost_vas.remove(&va);
        true
    }

    /// The physical page a host-bound VA shows.
    pub fn host_bound_key(&self, va: u64) -> Option<PageKey> {
        self.host_bound.get(&(va & !(GRANULE - 1))).copied()
    }

    pub fn host_bound_len(&self) -> usize {
        self.host_bound.len()
    }

    /// Whether some host-bound page shows physical page `key` (a tile of it must not be made).
    pub fn host_bound_holds(&self, key: PageKey) -> bool {
        !self.host_bound.is_empty() && self.host_bound.values().any(|&k| k == key)
    }

    /// Un-books the host-bound pages with a base in `[lo, hi)` (a remap or unmap of their VA),
    /// returning them and lifting the promotion exclusion they set.
    pub fn take_host_bound_in(&mut self, lo: u64, hi: u64) -> Vec<(u64, PageKey)> {
        if self.host_bound.is_empty() || lo >= hi {
            return Vec::new();
        }
        let gone: Vec<(u64, PageKey)> = self.host_bound.range(lo..hi).map(|(&va, &key)| (va, key)).collect();
        if !gone.is_empty() {
            self.light_ok.set(false);
        }
        for &(va, _) in &gone {
            self.host_bound.remove(&va);
            if self.excluded_vas.remove(&va) && let Some(f) = self.filters {
                f.clear_excluded(va);
            }
            self.excluded_dirty = true;
            self.freed_vas.insert(va);
        }
        gone
    }

    /// Sorted, merged spans of the host-bound pages.
    pub fn host_spans(&self) -> Vec<(u64, u64)> {
        let mut spans = Vec::new();
        for &va in self.host_bound.keys() { push_span(&mut spans, va); }
        spans
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    const P: u64 = GRANULE;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn map(reg: &TileRegistry<u32>) -> TileMap {
        reg.snapshot_map(1 << 40, 0, 512 << 30)
    }

    #[test]
    fn a_host_bound_page_joins_the_reach_of_its_neighbours_but_is_not_a_tile() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.insert_tile((1, 0), 0, &[0x100 * P], true);
        reg.insert_tile((1, 2), 0, &[0x102 * P], true);
        let m = map(&reg);
        assert_eq!(m.device_room(0x100 * P), Some(P), "a gap page ends the run");
        assert!(reg.bind_host_va(0x101 * P, (1, 1)));
        let m = map(&reg);
        assert_eq!(m.device_room(0x100 * P), Some(3 * P));
        assert_eq!(m.device_address(0x101 * P + 5), Some((1 << 40) + 0x101 * P + 5));
        assert!(m.is_host_bound(0x101 * P) && !m.is_host_bound(0x100 * P));
        assert!(!m.owns_any(0x101 * P, P), "not a tile: never protected, never snapshotted");
        assert!(!m.owns_prot_none(0x101 * P, P));
        assert_eq!(m.readable_end(0x101 * P, 0x102 * P), 0x102 * P);
        assert_eq!(m.gap_for(0x101 * P, 0x100 * P, 0x103 * P), Some((0x101 * P, 0x102 * P)));
    }

    #[test]
    fn the_light_snapshot_keeps_the_reach_and_a_bind_forces_a_full_one() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.insert_tile((1, 0), 0, &[0x100 * P], true);
        reg.bind_host_va(0x101 * P, (1, 1));
        let full = map(&reg);
        reg.set_prot_none((1, 0), false);
        let light = reg.snapshot_map_light(&full).expect("only a flip");
        assert_eq!(light.device_room(0x100 * P), Some(2 * P));
        assert_eq!(light, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
        reg.bind_host_va(0x103 * P, (1, 3));
        assert!(reg.snapshot_map_light(&full).is_none(), "a structural change");
    }

    #[test]
    fn one_copy_a_tile_or_a_host_binding_never_both() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.insert_tile((1, 5), 0, &[0x200 * P], false);
        assert!(!reg.bind_host_va(0x300 * P, (1, 5)), "key already a tile on another alias");
        assert!(!reg.bind_host_va(0x200 * P, (1, 6)), "VA owned by a tile");
        assert!(reg.bind_host_va(0x300 * P, (1, 6)));
        assert!(!reg.bind_host_va(0x300 * P, (1, 6)), "already bound");
        assert!(reg.is_va_excluded(0x300 * P), "promotion must skip it");
        assert!(reg.host_bound_holds((1, 6)) && !reg.host_bound_holds((1, 7)));
        let gone = reg.take_host_bound_in(0x2ff * P, 0x301 * P);
        assert_eq!(gone, [(0x300 * P, (1, 6))]);
        assert!(!reg.is_va_excluded(0x300 * P) && reg.host_bound_len() == 0);
        assert!(!reg.bind_host_va(0x300 * P, (1, 5)), "tile of (1,5) still lives");
    }

    /// Reference model: pages are `Tile` (VRAM copy authoritative), `Bound` (host memory through the
    /// window) or `Host`; random promote / bind / remap / demote sequences keep the registry's map
    /// equal to the model's, and no physical page is ever both a tile and host-bound.
    #[test]
    fn a_random_ownership_walk_matches_a_page_model() {
        let mut rng = Rng(0x05ee_d0fa_11ce);
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        let mut tiles: BTreeMap<u64, u64> = BTreeMap::new(); // va page index -> backing page
        let mut live: BTreeSet<u64> = BTreeSet::new(); // backing pages with a tile (a drop keeps the tile)
        let mut bound: BTreeMap<u64, u64> = BTreeMap::new();
        for step in 0..6000 {
            let va_i = rng.next() % 48;
            let key = (1, rng.next() % 24);
            let va = (0x1000 + va_i) * P;
            match rng.next() % 5 {
                0 => {
                    let ok = !bound.contains_key(&va_i) && !tiles.contains_key(&va_i)
                        && !live.contains(&key.1) && !bound.values().any(|&k| k == key.1);
                    if ok && !reg.is_va_excluded(va) {
                        reg.insert_tile(key, 0, &[va], rng.next() & 1 == 0);
                        tiles.insert(va_i, key.1);
                        live.insert(key.1);
                    }
                }
                1 => {
                    let model_ok = !tiles.contains_key(&va_i) && !bound.contains_key(&va_i) && !live.contains(&key.1);
                    assert_eq!(reg.bind_host_va(va, key), model_ok, "step {step}");
                    if model_ok { bound.insert(va_i, key.1); }
                }
                2 => {
                    let (lo, hi) = (va_i.min(va_i + rng.next() % 6), va_i + 1 + rng.next() % 6);
                    let got: BTreeSet<u64> = reg.take_host_bound_in((0x1000 + lo) * P, (0x1000 + hi) * P).into_iter().map(|(v, _)| v / P - 0x1000).collect();
                    let want: BTreeSet<u64> = bound.range(lo..hi).map(|(&v, _)| v).collect();
                    assert_eq!(got, want, "step {step}");
                    for v in want { bound.remove(&v); }
                    let dropped: Vec<u64> = reg.drop_views_in((0x1000 + lo) * P, (0x1000 + hi) * P);
                    for v in dropped { tiles.remove(&(v / P - 0x1000)); }
                }
                3 => {
                    if let Some(&k) = tiles.get(&va_i) {
                        reg.demote_page((1, k), false, false);
                        tiles.retain(|_, &mut v| v != k);
                        live.remove(&k);
                    }
                }
                _ => {
                    reg.set_prot_none(key, rng.next() & 1 == 0);
                }
            }
            if step % 7 == 0 {
                let m = map(&reg);
                for i in 0..48u64 {
                    let v = (0x1000 + i) * P;
                    assert_eq!(m.device_room(v).is_some(), tiles.contains_key(&i) || bound.contains_key(&i), "step {step} page {i}");
                    assert_eq!(m.is_host_bound(v), bound.contains_key(&i));
                    assert_eq!(m.owns_ready(v, P), tiles.contains_key(&i));
                }
                assert!(live.iter().all(|k| !bound.values().any(|b| b == k)), "a page is a tile and host-bound");
            }
        }
    }

    #[test]
    fn union_matches_rust_reference_across_overlaps_and_tails() {
        let a: Vec<(u64, u64)> = (0..32u64).map(|i| (i * 4 * P, (i * 4 + 2) * P)).collect();
        let b: Vec<(u64, u64)> = (0..12u64).map(|i| (i * 8 * P + P, i * 8 * P + 5 * P)).collect();
        assert_eq!(union(&a, &b), union_rust(&a, &b));
        assert_eq!(union(&b, &a), union_rust(&b, &a));
        assert_eq!(union(&[], &b), union_rust(&[], &b));
        assert_eq!(union(&a, &[]), union_rust(&a, &[]));
    }
}
