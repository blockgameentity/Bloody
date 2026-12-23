//! The published set of shadow ranges: sorted, byte-disjoint, read without a lock (`ArcSwap` in
//! `vram_shadow.rs`). Every question a recorder, the promoter or the fault service asks of the
//! shadows is answered here, from one immutable snapshot.

use super::plan::{Cover, Plan};

/// A shadow in a snapshot: its geometry and the id its owner is found by.
pub(super) type Item = (Plan, u64);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Snapshot {
    items: Vec<Item>,
}

/// The new range overlaps the shadow with this id.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Overlap(pub u64);

impl Snapshot {
    pub(super) fn len(&self) -> usize {
        self.items.len()
    }

    /// This snapshot with `plan` added; refused when a byte of it is already a shadow's.
    pub(super) fn with(&self, plan: Plan, id: u64) -> Result<Snapshot, Overlap> {
        if let Some(&(_, other)) = self.overlapping(plan.start, plan.len()).first() {
            return Err(Overlap(other));
        }
        let mut items = self.items.clone();
        let at = items.partition_point(|(p, _)| p.start < plan.start);
        items.insert(at, (plan, id));
        Ok(Snapshot { items })
    }

    pub(super) fn without(&self, id: u64) -> Snapshot {
        Snapshot { items: self.items.iter().copied().filter(|&(_, i)| i != id).collect() }
    }

    /// The shadow whose bytes include `address`.
    pub(super) fn at(&self, address: u64) -> Option<Item> {
        let i = self.items.partition_point(|(p, _)| p.end <= address);
        self.items.get(i).copied().filter(|(p, _)| p.start <= address)
    }

    /// The shadow whose *trapped* pages include `address` (a fault there is the CPU touching its bytes).
    pub(super) fn trapping(&self, address: u64) -> Option<Item> {
        self.at(address).filter(|(p, _)| p.traps(address))
    }

    /// The shadows with a byte in `[start, start + len)`.
    pub(super) fn overlapping(&self, start: u64, len: u64) -> Vec<Item> {
        let end = start.saturating_add(len.max(1));
        let first = self.items.partition_point(|(p, _)| p.end <= start);
        self.items[first..].iter().take_while(|(p, _)| p.start < end).copied().collect()
    }

    /// How `[start, start + len)` lies against the shadows: `Inside` one of them, `Outside` all, or
    /// `Straddles` (partly in one, or in several).
    pub(super) fn cover(&self, start: u64, len: u64) -> (Cover, Option<Item>) {
        let hits = self.overlapping(start, len);
        match hits.as_slice() {
            [] => (Cover::Outside, None),
            [one] => (one.0.cover(start, len), Some(*one)),
            [first, ..] => (Cover::Straddles, Some(*first)),
        }
    }

    /// Whether any shadow's trapped pages meet `[start, start + len)`.
    pub(super) fn traps_any(&self, start: u64, len: u64) -> bool {
        self.overlapping(start, len).iter().any(|(p, _)| {
            let end = start.saturating_add(len.max(1));
            p.lo < p.hi && p.lo < end && start < p.hi
        })
    }

    /// Whether a shadow's bytes touch the `granule`-byte granule number `index`.
    pub(super) fn owns_granule(&self, index: u64, granule: u64) -> bool {
        let (lo, hi) = (index * granule, (index + 1) * granule);
        let i = self.items.partition_point(|(p, _)| p.end <= lo);
        self.items.get(i).is_some_and(|(p, _)| p.start < hi)
    }

    /// `end` cut to the first trapped page at or after `address` (`address` itself when it is in
    /// one): a host import over a trapped page would fail or pin pages whose bytes are stale.
    pub(super) fn readable_end(&self, address: u64, end: u64) -> u64 {
        if let Some((p, _)) = self.trapping(address) {
            let _ = p;
            return address;
        }
        let first = self.items.partition_point(|(p, _)| p.hi <= address);
        // A small shadow has no trapped page (`lo == hi`): a host import over its stale bytes is harmless.
        match self.items[first..].iter().filter(|(p, _)| p.lo < p.hi).map(|(p, _)| p.lo).find(|&lo| lo >= address) {
            Some(lo) => end.min(lo),
            None => end,
        }
    }

    /// Sorted disjoint `(lo, hi)` trapped page spans for the Blood Eytzinger cap snapshot.
    pub(super) fn trapped_spans(&self) -> Vec<(u64, u64)> {
        self.items.iter().filter(|(p, _)| p.lo < p.hi).map(|(p, _)| (p.lo, p.hi)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 64 << 10;

    fn plan(start: u64, len: u64) -> Plan {
        Plan::of(start, len, 4096, 1 << 30, 1).unwrap()
    }

    fn snap() -> Snapshot {
        Snapshot::default()
            .with(plan(0x10_0500, 0x4_0000), 1)
            .unwrap()
            .with(plan(0x30_0000, 0x2000), 2)
            .unwrap()
    }

    #[test]
    fn lookups_are_byte_exact_and_ordered() {
        let s = snap();
        assert_eq!(s.at(0x10_04ff), None);
        assert_eq!(s.at(0x10_0500).map(|i| i.1), Some(1));
        assert_eq!(s.at(0x14_04ff).map(|i| i.1), Some(1));
        assert_eq!(s.at(0x14_0500), None);
        assert_eq!(s.at(0x30_1fff).map(|i| i.1), Some(2));
        assert_eq!(s.at(0x30_2000), None);
        // Edge bytes are a shadow's, but not trapped.
        assert!(s.at(0x10_0600).is_some() && s.trapping(0x10_0600).is_none());
        assert_eq!(s.trapping(0x10_1000).map(|i| i.1), Some(1));
    }

    #[test]
    fn an_overlapping_range_is_refused_and_an_adjacent_one_is_not() {
        let s = snap();
        assert_eq!(s.with(plan(0x14_0000, 0x2000), 3), Err(Overlap(1)));
        assert_eq!(s.with(plan(0x2f_0000, 0x1_1000), 3), Err(Overlap(2)));
        let t = s.with(plan(0x14_0500, 0x3000), 3).unwrap();
        assert_eq!(t.len(), 3);
        assert!(t.items.windows(2).all(|w| w[0].0.end <= w[1].0.start));
    }

    #[test]
    fn cover_names_inside_outside_and_straddling_views() {
        let s = snap();
        assert_eq!(s.cover(0x10_0500, 0x4_0000).0, Cover::Inside);
        assert_eq!(s.cover(0x10_04ff, 2).0, Cover::Straddles);
        assert_eq!(s.cover(0x20_0000, 0x1000).0, Cover::Outside);
        // A view over two shadows is a straddle whatever its edges are.
        assert_eq!(s.cover(0x10_0500, 0x30_0000).0, Cover::Straddles);
        assert_eq!(s.cover(0x14_0500, 1).0, Cover::Outside);
        assert_eq!(s.without(1).cover(0x10_0500, 16).0, Cover::Outside);
    }

    #[test]
    fn promotion_sees_every_granule_a_shadow_touches() {
        let s = snap();
        // 0x10_0500..0x14_0500 touches granules 0x10_0000/G = 16 .. 0x14_0500/G = 20.
        assert!(!s.owns_granule(15, G));
        assert!((16..=20).all(|g| s.owns_granule(g, G)));
        assert!(!s.owns_granule(21, G));
        assert!(s.owns_granule(0x30_0000 / G, G));
    }

    #[test]
    fn a_host_import_is_cut_before_the_first_trapped_page() {
        let s = snap();
        assert_eq!(s.readable_end(0x0f_0000, 0x20_0000), 0x10_1000);
        assert_eq!(s.readable_end(0x10_0000, 0x20_0000), 0x10_1000, "the edge page itself is readable");
        assert_eq!(s.readable_end(0x10_2000, 0x20_0000), 0x10_2000, "inside a trapped page: nothing");
        assert_eq!(s.readable_end(0x14_0000, 0x20_0000), 0x20_0000, "the tail edge page is readable, nothing trapped after");
        assert_eq!(s.readable_end(0x14_0000, 0x31_0000), 0x30_0000, "next shadow's first whole page");
        assert!(s.traps_any(0x10_0000, 0x2000) && !s.traps_any(0x10_0000, 0x1000));
    }
}

#[cfg(test)]
mod small_tests {
    use super::*;

    #[test]
    fn a_small_shadow_traps_nothing_and_does_not_cut_imports() {
        let small = Plan::small(0x10_0500, 3072, 1024, 32 << 10).unwrap();
        let big = Plan::of(0x30_0500, 0x4000, 4096, 1 << 30, 1).unwrap();
        let s = Snapshot::default().with(small, 1).unwrap().with(big, 2).unwrap();
        assert!(s.trapping(0x10_0600).is_none() && s.at(0x10_0600).is_some());
        assert!(!s.traps_any(0x10_0000, 0x1_0000));
        // The import over the small shadow runs on to the next trapped page, not to the small one's start.
        assert_eq!(s.readable_end(0x0f_0000, 0x40_0000), 0x30_1000);
        assert_eq!(s.readable_end(0x10_0000, 0x40_0000), 0x30_1000);
        assert_eq!(s.cover(0x10_0500, 3072).0, Cover::Inside);
        assert_eq!(s.cover(0x10_0400, 0x100).0, Cover::Outside);
        assert_eq!(s.cover(0x10_0400, 0x500).0, Cover::Straddles);
        assert!(s.owns_granule(0x10_0000 / (64 << 10), 64 << 10));
    }
}
