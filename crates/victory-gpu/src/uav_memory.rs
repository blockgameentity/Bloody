//! Every byte of buffer memory a UAV descriptor the title ever made names
//! (`VICTORY_DISPATCH_BARRIERS=precise`, [`crate::dispatch_hint`]).
//!
//! A dispatch that reaches a UAV through the resource heap (or a table slot the root scan does
//! not read) has a write set the CPU cannot resolve per dispatch. But such a UAV is a descriptor
//! the title made with `CreateUnorderedAccessView` (a resource) or the placed variant (an address
//! + the resource description), so it can only write memory one of those named. An indirect
//! dispatch whose record lies in none of that memory cannot have its record written by such a
//! dispatch. Ranges are taken when the descriptor is made and only grow (a released buffer's
//! range stays: conservative), merged into disjoint intervals; past [`MOST`] intervals the set
//! says "covered" for everything.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use crate::descriptor::View;

/// Intervals kept before the set gives up and covers everything.
const MOST: usize = 1 << 16;

#[derive(Default)]
struct Set {
    /// `start -> end`, disjoint and not touching.
    map: BTreeMap<u64, u64>,
    saturated: bool,
}

impl Set {
    fn add(&mut self, start: u64, len: u64) {
        if len == 0 || self.saturated {
            return;
        }
        let mut s = start;
        let mut e = start.saturating_add(len);
        // The interval at or before `s`, if it reaches `s`.
        if let Some((&ps, &pe)) = self.map.range(..=s).next_back()
            && pe >= s
        {
            if pe >= e {
                return;
            }
            s = ps;
        }
        let swallowed: Vec<u64> = self.map.range(s..=e).map(|(&k, _)| k).collect();
        for k in swallowed {
            if let Some(ke) = self.map.remove(&k) {
                e = e.max(ke);
            }
        }
        self.map.insert(s, e);
        if self.map.len() > MOST {
            self.saturated = true;
            self.map.clear();
        }
    }

    fn overlaps(&self, start: u64, len: u64) -> bool {
        if self.saturated {
            return true;
        }
        let end = start.saturating_add(len.max(1));
        self.map.range(..end).next_back().is_some_and(|(_, &e)| e > start)
    }
}

static SET: Mutex<Set> = Mutex::new(Set { map: BTreeMap::new(), saturated: false });
static NOTED: AtomicU64 = AtomicU64::new(0);
static TEXTURES: AtomicU64 = AtomicU64::new(0);

/// The buffer range a UAV view names, `None` for a texture (it cannot hold a record).
fn range_of(view: &View) -> Vec<(u64, u64)> {
    match view {
        View::Unordered(res, counter, _) => [*res, *counter]
            .into_iter()
            .filter(|&r| r != 0)
            .filter_map(|r| crate::resource::buffer_bytes(r as _).map(|(d, s)| (d as u64, s)))
            .collect(),
        View::Placed(true, res, desc) if res[0] == 1 && desc[1] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            // `D3D12_RESOURCE_DESC`: dimension, padding, alignment (2 words), width (words 4, 5).
            let total = u64::from(res[4]) | u64::from(res[5]) << 32;
            // The whole resource (a shader may run past the view's window under our bounds).
            if base >= 0x10000 { vec![(base, total.max(1))] } else { Vec::new() }
        }
        _ => Vec::new(),
    }
}

/// A descriptor was made: remember the buffer memory a UAV names (only in `precise` mode).
pub(crate) fn note(view: &View) {
    if !crate::dispatch_hint::enabled() {
        return;
    }
    if !matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
        return;
    }
    let ranges = range_of(view);
    if ranges.is_empty() {
        TEXTURES.fetch_add(1, Relaxed);
        return;
    }
    NOTED.fetch_add(1, Relaxed);
    let mut set = SET.lock();
    for (s, l) in ranges {
        set.add(s, l);
    }
}

/// Whether some UAV descriptor names memory overlapping `[start, start + len)`.
pub(crate) fn covers(start: u64, len: u64) -> bool {
    SET.lock().overlaps(start, len)
}

/// `(intervals, saturated, buffer UAVs noted, texture UAVs ignored)`.
pub(crate) fn stats() -> (usize, bool, u64, u64) {
    let s = SET.lock();
    (s.map.len(), s.saturated, NOTED.load(Relaxed), TEXTURES.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_merge_and_answer_overlap() {
        let mut s = Set::default();
        s.add(0x1000, 0x100);
        s.add(0x3000, 0x100);
        s.add(0x1100, 0x100); // touches the first: one interval
        assert_eq!(s.map.len(), 2);
        assert!(s.overlaps(0x11ff, 1));
        assert!(!s.overlaps(0x1200, 0x100), "the gap");
        assert!(!s.overlaps(0xf00, 0x100), "ends where the first starts");
        assert!(s.overlaps(0xf00, 0x101));
        s.add(0x1000, 0x3000); // swallows both
        assert_eq!(s.map.len(), 1);
        assert!(s.overlaps(0x3050, 12));
        assert!(!s.overlaps(0x4100, 12));
        s.add(0x1400, 4); // inside: nothing changes
        assert_eq!(s.map.len(), 1);
    }

    #[test]
    fn a_full_set_covers_everything() {
        let mut s = Set::default();
        for i in 0..=MOST as u64 {
            s.add(i * 0x100, 8);
        }
        assert!(s.saturated);
        assert!(s.overlaps(0xdead_0000_0000, 12));
    }
}
