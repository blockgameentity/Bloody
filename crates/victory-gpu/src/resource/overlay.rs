//! Entering or cutting a window of [`super::IMPORTS`] over ranges already there.
//!
//! A value is `(buffer, device address of the range's start, offset of the
//! start in the buffer)`. `rangemap` keeps a cut range's value as it was: right
//! for the part before the cut, but the part after it starts later and so names
//! bytes `cut - start` too early (a chunk window or a device-local placement
//! over the head of an import shifted every address of its tail). The tail is
//! entered again here with its own start, and its held memory is keyed there.
//! Every range whose device address changes is answered, for
//! `heap_roots::on_import_retired` (stamped slots go stale with it).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use victory_vulkan::mirror::Held;

pub(super) type Map = rangemap::RangeMap<u64, (u64, u64, u64)>;
pub(super) type HeldMap = HashMap<u64, Arc<Held>>;

/// The part past `hi` of the range holding `hi`, with its value moved to `hi`.
fn suffix_at(all: &Map, hi: u64) -> Option<(Range<u64>, (u64, u64, u64))> {
    let (r, &(buffer, device, into)) = all.get_key_value(&hi)?;
    (r.start < hi).then(|| {
        let delta = hi - r.start;
        (hi..r.end, (buffer, device + delta, into + delta))
    })
}

/// The parts of `lo..hi` already mapped whose device address changes when
/// `lo..hi` maps to `device` at `lo` (`None`: removed, all of them change).
fn moved(all: &Map, lo: u64, hi: u64, device: Option<u64>) -> Vec<(u64, u64)> {
    all.overlapping(&(lo..hi))
        .filter_map(|(r, &(_, old, _))| {
            let (a, b) = (r.start.max(lo), r.end.min(hi));
            let same = device.is_some_and(|d| old + (a - r.start) == d + (a - lo));
            (!same).then_some((a, b))
        })
        .collect()
}

/// Maps `lo..hi` to `value`. With `held`, memory held for a range the window
/// swallows the head of is keyed at the window's end when a tail is left, and
/// answered (to be retired) when nothing is; a tail past a range that starts
/// before the window shares the memory. Answers the ranges that moved and the
/// memory nothing names any more.
pub(super) fn insert(
    all: &mut Map,
    held: Option<&mut HeldMap>,
    lo: u64,
    hi: u64,
    value: (u64, u64, u64),
) -> (Vec<(u64, u64)>, Vec<Arc<Held>>) {
    if hi <= lo {
        return (Vec::new(), Vec::new());
    }
    let moved = moved(all, lo, hi, Some(value.1));
    let suffix = suffix_at(all, hi);
    let mut orphans = Vec::new();
    if let Some(held) = held {
        let starts: Vec<(u64, u64)> = all.overlapping(&(lo..hi)).map(|(r, _)| (r.start, r.end)).collect();
        for (start, end) in starts {
            if start >= lo {
                if let Some(h) = held.remove(&start) {
                    if end > hi {
                        held.insert(hi, h);
                    } else {
                        orphans.push(h);
                    }
                }
            } else if end > hi
                && let Some(h) = held.get(&start).cloned()
            {
                held.insert(hi, h);
            }
        }
    }
    all.insert(lo..hi, value);
    if let Some((r, v)) = suffix {
        all.insert(r, v);
    }
    (moved, orphans)
}

/// Unmaps `lo..hi`, keeping the tail of a range it cuts right. Answers the
/// ranges that went.
pub(super) fn remove(all: &mut Map, lo: u64, hi: u64) -> Vec<(u64, u64)> {
    if hi <= lo {
        return Vec::new();
    }
    let moved = moved(all, lo, hi, None);
    let suffix = suffix_at(all, hi);
    all.remove(lo..hi);
    if let Some((r, v)) = suffix {
        all.insert(r, v);
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(all: &Map, at: u64) -> Option<u64> {
        all.get_key_value(&at).map(|(r, &(_, d, _))| d + (at - r.start))
    }

    #[test]
    fn a_window_over_the_head_of_a_range_keeps_its_tail_addresses() {
        let mut all = Map::new();
        all.insert(0x1000..0x9000, (1, 0x10_0000, 0x500));
        let (moved, orphans) = insert(&mut all, None, 0, 0x4000, (2, 0x90_0000, 0));
        assert_eq!(moved, vec![(0x1000, 0x4000)]);
        assert!(orphans.is_empty());
        assert_eq!(dev(&all, 0x2000), Some(0x90_2000), "inside the window: the window's");
        assert_eq!(dev(&all, 0x6000), Some(0x10_5000), "the tail still names its own bytes");
        let (r, &(_, _, into)) = all.get_key_value(&0x6000).unwrap();
        assert_eq!((r.start, into), (0x4000, 0x500 + 0x3000));
    }

    #[test]
    fn moved_ranges_are_those_whose_device_address_changes() {
        let mut all = Map::new();
        all.insert(0x1000..0x9000, (1, 0x10_0000, 0));
        // The same addresses again: nothing moved.
        let (moved, _) = insert(&mut all, None, 0x2000, 0x3000, (1, 0x10_1000, 0x1000));
        assert!(moved.is_empty(), "{moved:x?}");
        let (moved, _) = insert(&mut all, None, 0x2000, 0x3000, (3, 0x70_0000, 0));
        assert_eq!(moved, vec![(0x2000, 0x3000)]);
        assert_eq!(dev(&all, 0x1800), Some(0x10_0800), "prefix unchanged");
        assert_eq!(dev(&all, 0x8000), Some(0x10_7000), "suffix unchanged");
        assert_eq!(remove(&mut all, 0x5000, 0x6000), vec![(0x5000, 0x6000)]);
        assert_eq!(dev(&all, 0x5800), None);
        assert_eq!(dev(&all, 0x6800), Some(0x10_5800), "a removal keeps the tail right too");
    }
}
