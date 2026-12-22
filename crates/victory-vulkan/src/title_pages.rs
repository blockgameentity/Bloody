//! The host half of `VICTORY_TITLE_ADDR`: a flat table from title address to device address
//! (`victory_shader::emit::TITLE_*`), which a shader reads for a stamped address carrying `TITLE_ADDR_TAG`.
//!
//! Why: a stamp that writes the title address is a pure function of the record, so a copy of a stamped
//! record never needs the CPU again, whatever imports move. What moves is this table.
//!
//! One `u32` per 64 KiB granule of the window, the granule's device address shifted right by 12 (0 = none).
//! The host writes it in place, in memory the shader reads (device-local, host-visible): an entry is one
//! aligned word, so a reader gets the old value or the new one, never a mix.
//!
//! **In-flight rule** (`docs/status/table-stamp-structural-2026-12-22.md`): the table does not keep anything
//! alive. A translated address is checked against the pointer guard's ranges like any device address, and it
//! is the guard's listing that holds import memory until the GPU is done with it. So a stale entry is as safe
//! as a stale device stamp: it names a listed (live) range or it is refused.
//!
//! Only whole granules are mapped: an entry for a part would translate the rest of the granule into whatever
//! lies beside the mapping. A view that does not fit is stamped with a device address as before.

use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_ENTRY_SHIFT, TITLE_PAGE_BITS, TITLE_SPAN_BITS, TITLE_WINDOW_BASE};

/// Bytes one entry maps.
pub const GRANULE: u64 = 1 << TITLE_PAGE_BITS;
/// Entries of the table.
pub const ENTRIES: usize = 1 << (TITLE_SPAN_BITS - TITLE_PAGE_BITS);
/// Bytes of the table.
pub const BYTES: u64 = 4 * ENTRIES as u64;
const WINDOW_END: u64 = TITLE_WINDOW_BASE + (1 << TITLE_SPAN_BITS);

/// The table over its mapping.
pub struct TitleTable {
    words: &'static [AtomicU32],
    /// Its device address.
    address: u64,
}

static INSTALLED: OnceLock<TitleTable> = OnceLock::new();

/// Makes `table` the run's table (the first call wins).
pub fn install(table: TitleTable) {
    let _ = INSTALLED.set(table);
}

/// The run's table, when the switch made one.
pub fn installed() -> Option<&'static TitleTable> {
    INSTALLED.get()
}

/// The granule index of title address `at` (granule-aligned, inside the window).
fn index(at: u64) -> usize {
    ((at - TITLE_WINDOW_BASE) >> TITLE_PAGE_BITS) as usize
}

/// The entry of a granule whose first byte is at `device`, or `None` when a `u32` cannot say it.
fn entry(device: u64) -> Option<u32> {
    if device == 0 || device & ((1 << TITLE_ENTRY_SHIFT) - 1) != 0 {
        return None;
    }
    u32::try_from(device >> TITLE_ENTRY_SHIFT).ok()
}

/// The first byte of every granule of the window that `range` touches.
fn touched(range: &Range<u64>) -> impl Iterator<Item = u64> + use<> {
    let start = range.start.max(TITLE_WINDOW_BASE) & !(GRANULE - 1);
    let end = range.end.min(WINDOW_END);
    (start..end.max(start)).step_by(GRANULE as usize)
}

impl TitleTable {
    /// A table of [`ENTRIES`] zeroed words at device address `address`.
    pub fn new(words: &'static [AtomicU32], address: u64) -> TitleTable {
        assert_eq!(words.len(), ENTRIES);
        TitleTable { words, address }
    }

    pub fn address(&self) -> u64 {
        self.address
    }

    /// Maps the granules of the view `title .. title + len`, which lies in the title range `span` whose first
    /// byte is at device address `device`, and answers the word to stamp. `None` (nothing to tag): a granule
    /// of the view is not wholly inside `span`, or the window, or its address does not fit an entry.
    pub fn publish(&self, span: &Range<u64>, device: u64, title: u64, len: u64) -> Option<u64> {
        let end = title.checked_add(len.max(1))?;
        let first = title & !(GRANULE - 1);
        let last = end.checked_add(GRANULE - 1)? & !(GRANULE - 1);
        if first < TITLE_WINDOW_BASE || last > WINDOW_END || first < span.start || last > span.end {
            return None;
        }
        // Every granule of the view is checked before one is written.
        let at_first = device.checked_add(first - span.start)?;
        entry(at_first)?;
        entry(at_first.checked_add(last - first - GRANULE)?)?;
        for at in (first..last).step_by(GRANULE as usize) {
            let value = entry(at_first + (at - first))?;
            let word = &self.words[index(at)];
            if word.load(Ordering::Relaxed) != value {
                word.store(value, Ordering::Release);
            }
        }
        Some(TITLE_ADDR_TAG | (title - TITLE_WINDOW_BASE))
    }

    /// What the shader makes of a stamped address: itself untagged, else the entry's (0 = unmapped).
    pub fn translate(&self, stamped: u64) -> u64 {
        if stamped & TITLE_ADDR_TAG == 0 {
            return stamped;
        }
        let offset = stamped & !TITLE_ADDR_TAG;
        if offset >> TITLE_SPAN_BITS != 0 {
            return 0;
        }
        match self.words[(offset >> TITLE_PAGE_BITS) as usize].load(Ordering::Acquire) {
            0 => 0,
            e => (u64::from(e) << TITLE_ENTRY_SHIFT) + (offset & (GRANULE - 1)),
        }
    }

    /// The entries of the granules `range` touches, as `(granule's first byte, value)`, the empty ones left out.
    pub fn entries(&self, range: &Range<u64>) -> Vec<(u64, u32)> {
        touched(range)
            .filter_map(|at| {
                let value = self.words[index(at)].load(Ordering::Relaxed);
                (value != 0).then_some((at, value))
            })
            .collect()
    }

    /// Gives the granule at `at` the device address `now` (0 for `None`), if its entry is still `was`: one
    /// published since stays.
    pub fn replace(&self, at: u64, was: u32, now: Option<u64>) {
        let new = now.and_then(entry).unwrap_or(0);
        if new != was {
            let _ = self.words[index(at)].compare_exchange(was, new, Ordering::Release, Ordering::Relaxed);
        }
    }

    /// The nonzero entries as `(byte offset in the table, value)`: what a test puts in the shader's memory.
    pub fn set_words(&self) -> Vec<(u64, u32)> {
        self.words
            .iter()
            .enumerate()
            .filter_map(|(i, w)| {
                let v = w.load(Ordering::Relaxed);
                (v != 0).then_some((4 * i as u64, v))
            })
            .collect()
    }
}

#[cfg(test)]
pub(crate) fn test_table() -> TitleTable {
    table_for_test(0x7900_0000)
}

/// A table over leaked memory, for tests: at device address `address` as far as it says.
pub fn table_for_test(address: u64) -> TitleTable {
    let words: Vec<AtomicU32> = (0..ENTRIES).map(|_| AtomicU32::new(0)).collect();
    TitleTable::new(words.leak(), address)
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: u64 = TITLE_WINDOW_BASE + 0x1_0000_0000;

    fn tag(title: u64) -> u64 {
        TITLE_ADDR_TAG | (title - TITLE_WINDOW_BASE)
    }

    #[test]
    fn a_view_is_published_only_when_its_granules_are_whole() {
        let t = test_table();
        // The mapping starts and ends mid-granule.
        let span = AT + 0x1000..AT + 4 * GRANULE + 0x1000;
        let device = 0x5_0000_1000;
        assert_eq!(t.publish(&span, device, AT + 0x2000, 16), None, "the first granule is partial");
        assert_eq!(t.publish(&span, device, AT + 4 * GRANULE, 16), None, "the last is partial");
        assert_eq!(t.publish(&span, device, AT + GRANULE, 4 * GRANULE), None, "reaches the last");
        assert!(t.set_words().is_empty(), "nothing is written for a refused view");
        let view = AT + GRANULE + 0x100;
        let word = t.publish(&span, device, view, 2 * GRANULE).expect("whole granules");
        assert_eq!(word, tag(view));
        for at in [view, view + GRANULE, view + 2 * GRANULE - 1] {
            assert_eq!(t.translate(tag(at)), device + (at - span.start));
        }
        assert_eq!(t.translate(tag(AT)), 0);
        assert_eq!(t.translate(0x1234), 0x1234, "an untagged address is itself");
        assert_eq!(t.translate(TITLE_ADDR_TAG | (1 << TITLE_SPAN_BITS)), 0, "past the window");
    }

    #[test]
    fn what_an_entry_cannot_say_is_not_published() {
        let t = test_table();
        let span = AT..AT + 2 * GRANULE;
        assert_eq!(t.publish(&span, 0x5_0000_0100, AT, 16), None, "not 4 KiB aligned");
        assert_eq!(t.publish(&span, 1 << 44, AT, 16), None, "past 2^44");
        assert_eq!(t.publish(&(0x10_0000..0x20_0000), 0x5_0000_0000, 0x10_0000, 16), None, "below the window");
    }

    #[test]
    fn an_entry_is_replaced_only_while_it_is_the_one_remembered() {
        let t = test_table();
        let span = AT..AT + 2 * GRANULE;
        t.publish(&span, 0x5_0000_0000, AT, 16).expect("published");
        let was = t.entries(&(AT + 5..AT + 6));
        assert_eq!(was.len(), 1);
        t.replace(AT, was[0].1, Some(0x9_0000_0000));
        assert_eq!(t.translate(tag(AT + 8)), 0x9_0000_0008);
        t.replace(AT, was[0].1, None);
        assert_eq!(t.translate(tag(AT + 8)), 0x9_0000_0008, "published since: stays");
        t.replace(AT, t.entries(&span)[0].1, None);
        assert!(t.entries(&span).is_empty());
    }
}
