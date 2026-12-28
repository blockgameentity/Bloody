//! When each part of the title's address space last had an import retired, moved or replaced, so that a retire expires
//! the memo records over its own range and no others (`VICTORY_STAMP_RETIRE_SCOPED`, default on, `=0` = every record).
//!
//! `stamp_memo.host_revalidated` was 7.36 M in w240 (~4,200 a frame) for ~19 retires a frame: the retire bumped one
//! number, so every fixed record of every thread had its address looked up again in the shared tables.
//!
//! A direct-mapped table of [`AREAS`] areas of 1 MiB holds the generation ([`super::gens_now`]) of the last change in
//! each. A record made at `gens` still holds when no area it lies in changed after `gens`. Two areas that share an entry
//! only cost a needless look. There is nothing to overflow: a range over more areas than the table has marks them all.
//!
//! Order. A writer (after the tables changed): entries = [`IN_FLUX`], generation + 1, entries = that generation. A reader:
//! generation, then the entries. A reader that saw the new generation also sees `IN_FLUX` or the new entry, so a record
//! found unmoved may be renewed at the generation read; one that did not see it keeps a generation older than the entry
//! about to be written.
//!
//! What the ranges do not name: a tile promotion binds every alias of its pages, and the retire that follows names only
//! the addresses that were asked for. So the caller also asks the tile map (`vram_tiles::owns`), and an address in the
//! tile window is never kept by this (tiles that go home bump the generation alone, `note_import_retired`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::Mutex;

const AREA_SHIFT: u32 = 20;
/// 16 GiB of addresses in a row before two areas share an entry; 128 KiB of table.
const AREAS: usize = 1 << 14;
const IN_FLUX: u64 = u64::MAX;
/// A view over more areas than this is looked up as before.
const VIEW_AREAS: u64 = 4;

static CHANGED: [AtomicU64; AREAS] = [const { AtomicU64::new(0) }; AREAS];
/// One writer at a time: two over one area would undo each other's `IN_FLUX`. A leaf lock over statics only.
static WRITER: Mutex<()> = Mutex::new(());

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(in crate::list) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_STAMP_RETIRE_SCOPED").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Raw pointer to the fixed 16,384-entry `AtomicU64` table (Acquire loads only).
#[inline]
pub(in crate::list) fn changed_ptr() -> *const u64 {
    CHANGED.as_ptr().cast::<u64>()
}

/// The entry of an area. Heaps lie at round distances from each other: each 16 GiB is shifted, or their starts share entries.
#[inline]
fn entry(area: u64) -> &'static AtomicU64 {
    let shifted = area.wrapping_add((area >> AREAS.trailing_zeros()).wrapping_mul(0x9e5));
    &CHANGED[shifted as usize & (AREAS - 1)]
}

/// The table entries of `start..end` (all of them for a range as long as the table).
fn entries(start: u64, end: u64) -> impl Iterator<Item = &'static AtomicU64> {
    let (first, last) = (start >> AREA_SHIFT, end.max(start + 1).saturating_sub(1) >> AREA_SHIFT);
    let n = (last - first + 1).min(AREAS as u64);
    let all = n == AREAS as u64;
    (0..n).map(move |i| if all { &CHANGED[i as usize] } else { entry(first + i) })
}

/// The address tables changed in `ranges`, and hold the new answer already: records over them are looked up again.
/// One generation for all of them.
pub(crate) fn note_ranges(ranges: &[(u64, u64)]) {
    let _writer = WRITER.lock();
    for e in ranges.iter().flat_map(|&(s, e)| entries(s, e)) {
        e.store(IN_FLUX, Relaxed);
    }
    super::note_import_retired();
    let now = super::gens_now();
    for e in ranges.iter().flat_map(|&(s, e)| entries(s, e)) {
        e.store(now, Release);
    }
}

/// Whether nothing in `start..start + len` changed after generation `since` (`false`: it may have). The caller read
/// the generation it renews the record with before this.
#[inline]
pub(crate) fn unchanged_since(start: u64, len: u64, since: u64) -> bool {
    let first = start >> AREA_SHIFT;
    let last = start.saturating_add(len.max(1) - 1) >> AREA_SHIFT;
    if first == last {
        return entry(first).load(Acquire) <= since;
    }
    last - first < VIEW_AREAS && (first..=last).all(|a| entry(a).load(Acquire) <= since)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::stamp_memo::gens_now;

    #[test]
    fn a_change_expires_its_own_areas_and_no_others() {
        let _serial = crate::test_serial::lock();
        let base = 0x7a00_0000_0000u64;
        let mib = 1u64 << AREA_SHIFT;
        let since = gens_now();
        note_ranges(&[(base + 2 * mib + 5, base + 2 * mib + 6), (base + 9 * mib, base + 11 * mib)]);
        for (area, kept) in [(1, true), (2, false), (3, true), (8, true), (9, false), (10, false), (11, true)] {
            assert_eq!(unchanged_since(base + area * mib + 77, 64, since), kept, "area {area}");
        }
        // A view that reaches into a changed area, one that ends right before it, and one of no length.
        assert!(!unchanged_since(base + 2 * mib - 8, 16, since));
        assert!(unchanged_since(base + 2 * mib - 16, 16, since));
        assert!(!unchanged_since(base + 9 * mib, 0, since));
        // Renewed at the generation of now, it holds again; a long view is never answered here.
        assert!(unchanged_since(base + 2 * mib, 64, gens_now()));
        assert!(!unchanged_since(base + 20 * mib, VIEW_AREAS * mib + 1, gens_now()));
    }

    #[test]
    fn a_range_longer_than_the_table_expires_everything() {
        let _serial = crate::test_serial::lock();
        let since = gens_now();
        note_ranges(&[(0x10_0000, 0x10_0000 + (AREAS as u64 * 3 << AREA_SHIFT))]);
        assert!(CHANGED.iter().all(|e| e.load(Relaxed) > since && e.load(Relaxed) != IN_FLUX));
        // An empty range marks the area it starts in.
        let since = gens_now();
        note_ranges(&[(5 << AREA_SHIFT, 5 << AREA_SHIFT)]);
        assert!(!unchanged_since(5 << AREA_SHIFT, 1, since));
    }

    /// A writer moves a word and tells its area; readers keep `(value, generation)` and renew it only when the area is
    /// unchanged. Once the writer stops, no reader may still hold an old value as good.
    #[test]
    fn a_renewed_record_never_outlives_a_change() {
        let _serial = crate::test_serial::lock();
        let base = 0x7b00_0000_0000u64;
        let word = AtomicU64::new(0);
        let (word, stop) = (&word, &std::sync::atomic::AtomicBool::new(false));
        std::thread::scope(|s| {
            let readers: Vec<_> = (0..3)
                .map(|_| {
                    s.spawn(move || {
                        let (mut held, mut at) = (word.load(Acquire), 0u64);
                        let mut last = false;
                        loop {
                            let g = gens_now();
                            if unchanged_since(base, 64, at) {
                                at = g;
                            } else {
                                at = g;
                                held = word.load(Acquire);
                            }
                            if last {
                                return held;
                            }
                            last = stop.load(Acquire);
                        }
                    })
                })
                .collect();
            // Another writer in a neighbouring area moves the generation all the time.
            let other = s.spawn(move || {
                while !stop.load(Relaxed) {
                    note_ranges(&[(base + (4 << AREA_SHIFT), base + (5 << AREA_SHIFT))]);
                }
            });
            for v in 1..=200_000u64 {
                word.store(v, Release);
                note_ranges(&[(base, base + 4096)]);
            }
            stop.store(true, Release);
            other.join().unwrap();
            for r in readers {
                assert_eq!(r.join().unwrap(), 200_000);
            }
        });
    }
}
