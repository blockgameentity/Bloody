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
static NOTED: crate::sharded::Sharded = crate::sharded::Sharded::new();
static TEXTURES: crate::sharded::Sharded = crate::sharded::Sharded::new();

/// The buffer range a UAV view names, `None` for a texture (it cannot hold a record).
fn range_of(view: &View) -> smallvec::SmallVec<[(u64, u64); 2]> {
    use smallvec::smallvec;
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
            if base >= 0x10000 { smallvec![(base, total.max(1))] } else { smallvec![] }
        }
        _ => smallvec![],
    }
}

/// A descriptor was made: remember the buffer memory a UAV names (only in `precise` mode).
#[inline]
pub(crate) fn note(view: &View) {
    if !crate::dispatch_hint::enabled() {
        return;
    }
    if !matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
        return;
    }
    let ranges = range_of(view);
    if ranges.is_empty() {
        TEXTURES.add(1);
        return;
    }
    NOTED.add(1);
    for (s, l) in ranges {
        // The set only grows, so a range this thread added once is in it for good: a title makes
        // the same UAV descriptors again every frame, and each was a lock of the one global set.
        if memo_on() && memo::added(s, l) {
            continue;
        }
        SET.lock().add(s, l);
        if memo_on() {
            memo::add(s, l);
        }
    }
}

/// Whether some UAV descriptor names memory overlapping `[start, start + len)`.
pub(crate) fn covers(start: u64, len: u64) -> bool {
    // A "yes" stays a yes (the set only grows), so it is remembered per thread; a "no" asks again.
    if memo_on() && memo::covered(start, len) {
        return true;
    }
    let yes = SET.lock().overlaps(start, len);
    if yes && memo_on() {
        memo::cover(start, len);
    }
    yes
}

/// `VICTORY_UAV_MEMO=0`: every descriptor and every dispatch asks the global set (the old way).
#[inline]
fn memo_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_UAV_MEMO").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

mod memo {
    use std::cell::RefCell;

    const WAYS: usize = 512;

    /// Direct-mapped `(start, len)` rows; `(0, 0)` is empty (a range has a start >= 64 KiB).
    type Rows = [(u64, u64); WAYS];

    thread_local! {
        static ADDED: RefCell<Rows> = const { RefCell::new([(0, 0); WAYS]) };
        static COVERED: RefCell<Rows> = const { RefCell::new([(0, 0); WAYS]) };
    }

    fn row(start: u64, len: u64) -> usize {
        ((start >> 4 ^ len.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize) & (WAYS - 1)
    }

    fn has(rows: &'static std::thread::LocalKey<RefCell<Rows>>, start: u64, len: u64) -> bool {
        (start, len) != (0, 0) && rows.try_with(|r| r.borrow()[row(start, len)] == (start, len)).unwrap_or(false)
    }

    fn put(rows: &'static std::thread::LocalKey<RefCell<Rows>>, start: u64, len: u64) {
        let _ = rows.try_with(|r| r.borrow_mut()[row(start, len)] = (start, len));
    }

    pub(super) fn added(s: u64, l: u64) -> bool { has(&ADDED, s, l) }
    pub(super) fn add(s: u64, l: u64) { put(&ADDED, s, l) }
    pub(super) fn covered(s: u64, l: u64) -> bool { has(&COVERED, s, l) }
    pub(super) fn cover(s: u64, l: u64) { put(&COVERED, s, l) }
}

/// `(intervals, saturated, buffer UAVs noted, texture UAVs ignored)`.
pub(crate) fn stats() -> (usize, bool, u64, u64) {
    let s = SET.lock();
    (s.map.len(), s.saturated, NOTED.get(), TEXTURES.get())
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

#[cfg(test)]
mod memo_tests {
    use super::*;

    /// The thread's memo answers what the global set answers: a range added once stays covered
    /// (also for an overlapping ask), an empty or foreign one is not, whatever the memo holds.
    #[test]
    fn the_memo_never_says_what_the_set_does_not() {
        let _serial = crate::test_serial::lock();
        let base = 0x7a00_0000_0000u64;
        assert!(!covers(base, 12));
        SET.lock().add(base, 0x1000);
        assert!(covers(base + 8, 12));
        assert!(covers(base + 8, 12), "from the memo");
        assert!(!covers(base + 0x2000, 12), "a no is asked again");
        SET.lock().add(base + 0x2000, 0x10);
        assert!(covers(base + 0x2000, 12), "and turns into a yes once the set grows");
        assert!(!covers(0, 0) || SET.lock().overlaps(0, 0));
        // `note` of a descriptor twice leaves one interval.
        memo::add(base + 0x9000, 0x40);
        assert!(memo::added(base + 0x9000, 0x40));
        assert!(!memo::added(base + 0x9000, 0x41));
        assert!(!memo::added(0, 0));
    }
}
