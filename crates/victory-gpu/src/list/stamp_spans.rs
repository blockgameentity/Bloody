//! Multi-tile sparse-window span index for [`super::stamp_index`].
//!
//! `stamp_index` indexes every stamped slot by its start address `target`. When a multi-tile
//! buffer view `[target, target + size)` is stamped with a `vram_tiles` sparse-window device
//! address and an interior 64 KiB tile `[va, va + 64 KiB)` is later demoted, `target` lies
//! outside `[va, va + 64 KiB)`. Tracking multi-tile sparse-window spans by deduplicated
//! `(lo_tile, hi_tile)` page pairs lets any interior tile retire reopen every spanning slot in
//! O(log P + K) while adding zero work to plain mode or single-tile views.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

const TILE_SHIFT: u32 = 16;
/// Safety cap on indexed tiles per descriptor span (256 MiB = 4,096 64 KiB tiles).
const MAX_TILES_PER_SPAN: u64 = 4096;

type SpanKey = (u64, u64);

#[derive(Default)]
struct State {
    by_slot: FxHashMap<u64, SpanKey>,
    by_span: FxHashMap<SpanKey, SmallVec<[u64; 2]>>,
    by_page: BTreeMap<u64, SmallVec<[SpanKey; 2]>>,
}

impl State {
    fn unlink_span_pages(&mut self, span: SpanKey) {
        use std::collections::btree_map::Entry;
        for p in span.0..=span.1 {
            if let Entry::Occupied(mut e) = self.by_page.entry(p) {
                let list = e.get_mut();
                if let Some(i) = list.iter().position(|&k| k == span) {
                    list.swap_remove(i);
                }
                if list.is_empty() {
                    e.remove();
                }
            }
        }
    }

    fn remove_slot(&mut self, slot: u64) {
        let Some(old) = self.by_slot.remove(&slot) else { return };
        if let Some(slots) = self.by_span.get_mut(&old) {
            if let Some(i) = slots.iter().position(|&s| s == slot) {
                slots.swap_remove(i);
            }
            if slots.is_empty() {
                self.by_span.remove(&old);
                self.unlink_span_pages(old);
            }
        }
    }

    fn insert(&mut self, slot: u64, span: SpanKey) {
        if self.by_slot.get(&slot) == Some(&span) {
            return;
        }
        self.remove_slot(slot);
        self.by_slot.insert(slot, span);
        let entry = self.by_span.entry(span).or_default();
        let fresh = entry.is_empty();
        entry.push(slot);
        if fresh {
            for p in span.0..=span.1 {
                self.by_page.entry(p).or_default().push(span);
            }
        }
    }

    fn take_range(&mut self, start: u64, end: u64) -> Vec<u64> {
        if end <= start || self.by_page.is_empty() {
            return Vec::new();
        }
        let p_lo = start >> TILE_SHIFT;
        let p_hi = (end - 1) >> TILE_SHIFT;
        let mut spans: FxHashSet<SpanKey> = FxHashSet::default();
        for (_, list) in self.by_page.range(p_lo..=p_hi) {
            for &span in list {
                spans.insert(span);
            }
        }
        let mut out = Vec::new();
        for span in spans {
            self.unlink_span_pages(span);
            if let Some(slots) = self.by_span.remove(&span) {
                for s in slots {
                    if self.by_slot.get(&s) == Some(&span) {
                        self.by_slot.remove(&s);
                        out.push(s);
                    }
                }
            }
        }
        out
    }

    fn forget_slots(&mut self, start: u64, end: u64) {
        let gone: Vec<u64> = self.by_slot.keys().copied().filter(|s| (start..end).contains(s)).collect();
        for s in gone {
            self.remove_slot(s);
        }
    }
}

static SPANS: Mutex<Option<State>> = Mutex::new(None);
static COUNT: AtomicUsize = AtomicUsize::new(0);

/// Returns `Some((lo_tile, hi_tile))` if `[target, target + len)` crosses at least one 64 KiB boundary.
#[inline]
pub(super) fn multi_tile_span(target: u64, len: u64) -> Option<SpanKey> {
    if target == 0 || len <= 1 {
        return None;
    }
    let lo = target >> TILE_SHIFT;
    let hi = target.saturating_add(len - 1) >> TILE_SHIFT;
    (hi > lo).then(|| (lo, hi.min(lo.saturating_add(MAX_TILES_PER_SPAN - 1))))
}

/// Records `slot` as spanning `span` (multi-tile sparse-window descriptor).
pub(super) fn note(slot: u64, span: SpanKey) {
    let mut guard = SPANS.lock();
    let st = guard.get_or_insert_with(State::default);
    st.insert(slot, span);
    COUNT.store(st.by_slot.len(), Ordering::Release);
}

/// Removes `slot` from the multi-tile span index if present.
pub(super) fn remove(slot: u64) {
    if COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = SPANS.lock();
    let Some(st) = guard.as_mut() else { return };
    st.remove_slot(slot);
    COUNT.store(st.by_slot.len(), Ordering::Release);
}

/// Removes and returns every multi-tile sparse slot whose span overlaps `[start, end)`.
pub(super) fn take_range(start: u64, end: u64) -> Vec<u64> {
    if end <= start || COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut guard = SPANS.lock();
    let Some(st) = guard.as_mut() else { return Vec::new() };
    let out = st.take_range(start, end);
    COUNT.store(st.by_slot.len(), Ordering::Release);
    out
}

/// Forgets every slot in `[start, end)` (a released descriptor heap).
pub(super) fn forget_slots(start: u64, end: u64) {
    if end <= start || COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = SPANS.lock();
    let Some(st) = guard.as_mut() else { return };
    st.forget_slots(start, end);
    COUNT.store(st.by_slot.len(), Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interior_tile_retire_reopens_all_spanning_slots_and_cleans_up() {
        let mut st = State::default();
        let base = 0x7e_6500_0000u64;
        let span = multi_tile_span(base, 4 << 16).unwrap();
        assert_eq!(span, (base >> 16, (base >> 16) + 3));

        st.insert(0x1000, span);
        st.insert(0x1020, span);
        // Single-tile view is not multi-tile.
        assert!(multi_tile_span(base + 0x100, 0x1000).is_none());

        // Retiring an unrelated tile leaves the span intact.
        assert!(st.take_range(base + (8 << 16), base + (9 << 16)).is_empty());
        assert_eq!(st.by_slot.len(), 2);

        // Retiring interior tile #2 reopens both slots and removes the span from all pages.
        let mut hit = st.take_range(base + (2 << 16), base + (3 << 16));
        hit.sort_unstable();
        assert_eq!(hit, vec![0x1000, 0x1020]);
        assert!(st.by_slot.is_empty());
        assert!(st.by_span.is_empty());
        assert!(st.by_page.is_empty());
    }

    #[test]
    fn replacing_and_forgetting_slots_keeps_maps_consistent() {
        let mut st = State::default();
        let a = multi_tile_span(0x10_0000, 3 << 16).unwrap();
        let b = multi_tile_span(0x20_0000, 2 << 16).unwrap();
        st.insert(0x2000, a);
        st.insert(0x2000, b);
        assert!(st.take_range(0x11_0000, 0x12_0000).is_empty());
        st.forget_slots(0x2000, 0x2040);
        assert!(st.by_slot.is_empty());
        assert!(st.by_span.is_empty());
        assert!(st.by_page.is_empty());
    }
}
