//! A range index for the book's `extra` list (`VICTORY_TAINT_FAST`, default on, `=0` = the linear lists).
//!
//! `extra` is diagnostic: what the old rules would have tainted. A frame fills it to its cap
//! (4096 entries, mostly the same buffers again and again) and every indirect call used to scan
//! all of it, under the one global book lock, to count a would-skip. Here the same answer comes from
//! the *unique* `(start, end)` ranges in insertion order, behind page filters at four sizes (4 KiB,
//! 2 MiB, 1 GiB, 512 GiB): a range sits in the first filter that covers it in under 64 pages. A query
//! that shares no page with any entry costs a few bit reads; one that might is answered by an exact
//! scan of the unique entries, which returns the first overlapping one -- the same entry the old scan
//! found, since duplicates of a `(start, end)` overlap exactly when their first copy does.

use rustc_hash::FxHashSet;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// Queries the page filters answered "no overlap" / queries that needed an exact scan of the entries.
pub(super) static FILTERED: AtomicU64 = AtomicU64::new(0);
pub(super) static SCANNED: AtomicU64 = AtomicU64::new(0);

/// Page sizes of the filters, as shifts.
const SHIFTS: [u32; 4] = [12, 21, 30, 39];
/// Bits of each filter, log2.
const BITS: [u32; 4] = [20, 16, 12, 12];
/// A range (or query) over this many pages or more skips the filter of its level.
const MAX_PAGES: u64 = 64;

/// Whether the indexed lists are on (`VICTORY_TAINT_FAST=0` is the old linear scans).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_TAINT_FAST").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

pub(super) struct Entry {
    /// Where the entry stood in the old list (its first copy).
    pub seq: u32,
    pub start: u64,
    pub end: u64,
    pub producer: String,
}

#[derive(Default)]
pub(super) struct Index {
    entries: Vec<Entry>,
    seen: FxHashSet<(u64, u64)>,
    filters: [Vec<u64>; 4],
    /// Entries held by each filter.
    held: [u32; 4],
    /// Positions in `entries` of ranges too big for every filter (scanned by every query).
    huge: Vec<u32>,
}

fn slot(page: u64, bits_log2: u32) -> (usize, u64) {
    let h = page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits_log2);
    ((h >> 6) as usize, 1u64 << (h & 63))
}

fn pages(start: u64, end: u64, shift: u32) -> (u64, u64) {
    (start >> shift, end.saturating_sub(1).max(start) >> shift)
}

fn overlaps(e: &Entry, start: u64, end: u64) -> bool {
    start < e.end && e.start < end
}

impl Index {
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn clear(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        self.entries.clear();
        self.seen.clear();
        self.huge.clear();
        for (f, n) in self.filters.iter_mut().zip(&mut self.held) {
            if *n != 0 {
                f.fill(0);
                *n = 0;
            }
        }
    }

    /// Adds `[start, end)` unless an entry with the same bounds is there already.
    pub(super) fn insert(&mut self, start: u64, end: u64, seq: u32, producer: &str) {
        if !self.seen.insert((start, end)) {
            return;
        }
        match (0..SHIFTS.len()).find(|&l| {
            let p = pages(start, end, SHIFTS[l]);
            p.1 - p.0 < MAX_PAGES
        }) {
            Some(l) => {
                if self.filters[l].is_empty() {
                    self.filters[l] = vec![0; 1 << (BITS[l] - 6)];
                }
                let p = pages(start, end, SHIFTS[l]);
                for page in p.0..=p.1 {
                    let (w, m) = slot(page, BITS[l]);
                    self.filters[l][w] |= m;
                }
                self.held[l] += 1;
            }
            None => self.huge.push(self.entries.len() as u32),
        }
        self.entries.push(Entry { seq, start, end, producer: producer.to_owned() });
    }

    /// Whether the filters cannot rule out an overlap with `[start, end)`.
    fn maybe(&self, start: u64, end: u64) -> bool {
        (0..SHIFTS.len()).any(|l| {
            if self.held[l] == 0 {
                return false;
            }
            let p = pages(start, end, SHIFTS[l]);
            // A query too wide for a filter cannot be ruled out by it.
            p.1 - p.0 >= MAX_PAGES
                || (p.0..=p.1).any(|page| {
                    let (w, m) = slot(page, BITS[l]);
                    self.filters[l][w] & m != 0
                })
        })
    }

    /// The first entry (in insertion order) any of `spans` (`start`, `len`) overlaps.
    pub(super) fn first_overlap(&self, spans: &[(u64, u64)]) -> Option<&Entry> {
        if self.entries.is_empty() {
            return None;
        }
        let end_of = |s: u64, l: u64| s.saturating_add(l.max(1));
        let hit = |e: &Entry| spans.iter().any(|&(s, l)| overlaps(e, s, end_of(s, l)));
        if spans.iter().any(|&(s, l)| self.maybe(s, end_of(s, l))) {
            SCANNED.fetch_add(1, Relaxed);
            self.entries.iter().find(|e| hit(e))
        } else {
            FILTERED.fetch_add(1, Relaxed);
            self.huge.iter().map(|&i| &self.entries[i as usize]).find(|e| hit(e))
        }
    }
}
