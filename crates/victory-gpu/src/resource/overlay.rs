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

pub(super) type Map = rangemap::RangeMap<u64, (u64, u64, u64)>;
/// The key bookkeeping of [`insert`], for any owner type (the tests use plain values: a `Held` needs a device).
pub(super) type Keyed<H> = HashMap<u64, H>;

/// The part past `hi` of the range holding `hi`, with its value moved to `hi`.
fn suffix_at(all: &Map, hi: u64) -> Option<(Range<u64>, (u64, u64, u64))> {
    let (r, &(buffer, device, into)) = all.get_key_value(&hi)?;
    (r.start < hi).then(|| {
        let delta = hi - r.start;
        (hi..r.end, (buffer, device + delta, into + delta))
    })
}

/// The parts of `lo..hi` whose device address changes when `lo..hi` maps to
/// `device` at `lo` (`None`: removed, every mapped part changes), adjacent
/// parts of one kind merged: `(start, end, gap)`. A part mapped to nothing
/// before (`gap`) changes too when it is mapped now: a slot stamped while
/// nothing covered its buffer holds the title's own pointer
/// (`device_address_of`'s answer then), which the pointer guard refuses once
/// the bytes have a device address.
fn moved(all: &Map, lo: u64, hi: u64, device: Option<u64>) -> Vec<Moved> {
    let mut out: Vec<Moved> = Vec::new();
    let mut push = |a: u64, b: u64, gap: bool| match out.last_mut() {
        Some(last) if last.1 == a && last.2 == gap => last.1 = b,
        _ => out.push((a, b, gap)),
    };
    let mut at = lo;
    for (r, &(_, old, _)) in all.overlapping(&(lo..hi)) {
        let (a, b) = (r.start.max(lo), r.end.min(hi));
        if device.is_some() && at < a {
            push(at, a, true);
        }
        if !device.is_some_and(|d| old + (a - r.start) == d + (a - lo)) {
            push(a, b, false);
        }
        at = b;
    }
    if device.is_some() && at < hi {
        push(at, hi, true);
    }
    out
}

/// The parts of `lo..hi` none of `ranges` (sorted, as `overlapping` gives
/// them) covers.
pub(super) fn uncovered(ranges: impl Iterator<Item = Range<u64>>, lo: u64, hi: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut at = lo;
    for r in ranges {
        if r.start > at {
            out.push((at, r.start.min(hi)));
        }
        at = at.max(r.end);
    }
    if at < hi {
        out.push((at, hi));
    }
    out
}

/// A range whose device address changed: `(start, end, gap)`, `gap` = no
/// import covered it before.
pub(super) type Moved = (u64, u64, bool);

/// Tells the stamp index about each of `moved` (outside every table lock).
pub(super) fn report(moved: Vec<Moved>) {
    for (lo, hi, gap) in moved {
        if gap {
            crate::list::heap_roots::on_import_covered(lo, hi);
        } else {
            crate::list::heap_roots::on_import_retired(lo, hi);
        }
    }
}

/// Maps `lo..hi` to `value`. With `held`, memory held for a range the window
/// swallows the head of is keyed at the window's end when a tail is left, and
/// answered (to be retired) when nothing is; a tail past a range that starts
/// before the window shares the memory. Answers the ranges that moved and the
/// memory nothing names any more.
pub(super) fn insert<H: Clone>(
    all: &mut Map,
    held: Option<&mut Keyed<H>>,
    lo: u64,
    hi: u64,
    value: (u64, u64, u64),
) -> (Vec<Moved>, Vec<H>) {
    if hi <= lo {
        return (Vec::new(), Vec::new());
    }
    super::title_stamp::changing(lo..hi);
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

/// A retire of the window `lo..hi` only (`VICTORY_IMPORT_PARTIAL_RETIRE`): [`remove`], and the memory held for a range it
/// cuts keeps a key at every part left (the head under its own start, the tail under `hi`). Answers the ranges that went
/// and the memory no part names any more with the length of the range it held (to be retired).
pub(super) fn cut<H: Clone>(all: &mut Map, held: &mut Keyed<H>, lo: u64, hi: u64) -> (Vec<Moved>, Vec<(H, u64)>) {
    if hi <= lo {
        return (Vec::new(), Vec::new());
    }
    let starts: Vec<(u64, u64)> = all.overlapping(&(lo..hi)).map(|(r, _)| (r.start, r.end)).collect();
    let mut orphans = Vec::new();
    for (start, end) in starts {
        if start >= lo {
            if let Some(h) = held.remove(&start) {
                if end > hi {
                    held.insert(hi, h);
                } else {
                    orphans.push((h, end - start));
                }
            }
        } else if end > hi
            && let Some(h) = held.get(&start).cloned()
        {
            held.insert(hi, h);
        }
    }
    (remove(all, lo, hi), orphans)
}

/// Unmaps `lo..hi`, keeping the tail of a range it cuts right. Answers the
/// ranges that went.
pub(super) fn remove(all: &mut Map, lo: u64, hi: u64) -> Vec<Moved> {
    if hi <= lo {
        return Vec::new();
    }
    super::title_stamp::changing(lo..hi);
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
        let (moved, orphans) = insert::<()>(&mut all, None, 0, 0x4000, (2, 0x90_0000, 0));
        assert_eq!(moved, vec![(0, 0x1000, true), (0x1000, 0x4000, false)], "the unmapped head, then the swallowed part");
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
        let (moved, _) = insert::<()>(&mut all, None, 0x2000, 0x3000, (1, 0x10_1000, 0x1000));
        assert!(moved.is_empty(), "{moved:x?}");
        let (moved, _) = insert::<()>(&mut all, None, 0x2000, 0x3000, (3, 0x70_0000, 0));
        assert_eq!(moved, vec![(0x2000, 0x3000, false)]);
        assert_eq!(dev(&all, 0x1800), Some(0x10_0800), "prefix unchanged");
        assert_eq!(dev(&all, 0x8000), Some(0x10_7000), "suffix unchanged");
        assert_eq!(remove(&mut all, 0x5000, 0x6000), vec![(0x5000, 0x6000, false)]);
        assert_eq!(dev(&all, 0x5800), None);
        assert_eq!(dev(&all, 0x6800), Some(0x10_5800), "a removal keeps the tail right too");
    }

    /// A window over bytes nothing mapped changes their device address from
    /// the title's pointer to the window's: the gaps are answered, the parts
    /// already at the same address are not; a removal answers only mapped parts.
    #[test]
    fn a_window_over_unmapped_bytes_answers_the_gaps() {
        let mut all = Map::new();
        all.insert(0x3000..0x5000, (1, 0x10_3000, 0));
        let (moved, _) = insert::<()>(&mut all, None, 0x1000, 0x8000, (1, 0x10_1000, 0));
        assert_eq!(moved, vec![(0x1000, 0x3000, true), (0x5000, 0x8000, true)], "{moved:x?}");
        let (moved, _) = insert::<()>(&mut all, None, 0x9000, 0xa000, (4, 0x40_0000, 0));
        assert_eq!(moved, vec![(0x9000, 0xa000, true)], "nothing mapped there before");
        assert_eq!(remove(&mut all, 0x7000, 0xc000), vec![(0x7000, 0x8000, false), (0x9000, 0xa000, false)]);
        assert!(remove(&mut all, 0xb000, 0xc000).is_empty(), "nothing mapped, nothing moved");
    }

    #[test]
    fn uncovered_answers_the_gaps_of_a_new_import() {
        assert_eq!(uncovered(std::iter::empty(), 0x1000, 0x3000), vec![(0x1000, 0x3000)]);
        // Overlaps as `register_import` sees them: they may start before and end past it.
        let r = [0x0800..0x1800, 0x2000..0x2800, 0x2c00..0x4000];
        assert_eq!(uncovered(r.into_iter(), 0x1000, 0x3000), vec![(0x1800, 0x2000), (0x2800, 0x2c00)]);
        assert!(uncovered([0..0x9000].into_iter(), 0x1000, 0x3000).is_empty());
    }
}
