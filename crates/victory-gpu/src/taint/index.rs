//! A range index for the book's `extra` list (`VICTORY_TAINT_FAST`, default on, `=0` = the linear lists).
//!
//! `extra` is diagnostic: what the old rules would have tainted. A frame fills it to its cap
//! (4096 entries, mostly the same buffers again and again) and every indirect call used to scan
//! all of it, under the one global book lock, to count a would-skip. Here the same answer comes from
//! the *unique* `(start, end)` ranges in insertion order, stored as parallel SoA `starts`/`ends`
//! arrays (16 B/entry touched on scan vs 48 B AoS) behind page filters at four sizes (4 KiB, 2 MiB,
//! 1 GiB, 512 GiB): a range sits in the first filter that covers it in under 64 pages.
//!
//! Scans run through the patched Blood compiler's zero-trap AVX2 `u64x4` kernels
//! (`victory_blood::taint_scan`), with a lazy merged-interval `EytzRanges` negative filter
//! (`victory_blood::range_scan::EytzRanges::overlaps_one`) built once a large list starts missing.
//! `VICTORY_BLOOD_TAINT_SCAN=0` falls back to safe Rust SoA scanning.

use rustc_hash::FxHashSet;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use victory_blood::range_scan::EytzRanges;
use victory_blood::taint_fast;
use victory_blood::taint_fast_v2;
use victory_blood::taint_scan;

/// Queries the page filters answered "no overlap" / queries that needed an exact scan of the entries.
pub(super) static FILTERED: AtomicU64 = AtomicU64::new(0);
pub(super) static SCANNED: AtomicU64 = AtomicU64::new(0);

/// Page sizes of the filters, as shifts.
const SHIFTS: [u32; 4] = [12, 21, 30, 39];
/// Bits of each filter, log2.
const BITS: [u32; 4] = [20, 16, 12, 12];
/// A range (or query) over this many pages or more skips the filter of its level.
const MAX_PAGES: u64 = 64;
/// Minimum entry count before building a merged `EytzRanges` negative filter.
const EYTZ_MIN_LEN: usize = 256;
/// Full-scan misses after the last insert before lazily building the `EytzRanges` filter.
const EYTZ_MISS_TRIGGER: u32 = 8;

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

/// Whether the Blood AVX2 `u64x4` taint scan kernels are on (`VICTORY_BLOOD_TAINT_SCAN=0` = Rust SoA).
#[inline]
pub(crate) fn blood_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_BLOOD_TAINT_SCAN").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[inline]
fn end_of(start: u64, len: u64) -> u64 {
    start.saturating_add(len.max(1))
}

#[inline]
fn rust_overlap_1(starts: &[u64], ends: &[u64], s0: u64, e0: u64) -> Option<usize> {
    if s0 >= e0 {
        return None;
    }
    let n = starts.len().min(ends.len());
    (0..n).find(|&i| s0 < ends[i] && starts[i] < e0)
}

#[inline]
fn rust_overlap_spans(starts: &[u64], ends: &[u64], spans: &[(u64, u64)]) -> Option<usize> {
    let n = starts.len().min(ends.len());
    (0..n).find(|&i| {
        let (st, en) = (starts[i], ends[i]);
        spans.iter().any(|&(s, e)| s < e && s < en && st < e)
    })
}

/// Lazily constructed merged-interval Blood `EytzRanges` negative filter.
pub(super) struct EytzFilter {
    eytz: EytzRanges,
    dirty: bool,
    misses: u32,
}

impl Default for EytzFilter {
    fn default() -> Self {
        Self { eytz: EytzRanges::default(), dirty: true, misses: 0 }
    }
}

impl EytzFilter {
    #[inline]
    pub(super) fn mark_dirty(&mut self) {
        self.dirty = true;
        self.misses = 0;
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.eytz = EytzRanges::default();
        self.dirty = true;
        self.misses = 0;
    }

    #[inline]
    fn active(&self) -> Option<&EytzRanges> {
        (!self.dirty && !self.eytz.is_empty()).then_some(&self.eytz)
    }

    #[cold]
    fn rebuild(&mut self, starts: &[u64], ends: &[u64]) {
        let mut sorted: Vec<(u64, u64)> = starts.iter().copied().zip(ends.iter().copied()).collect();
        sorted.sort_unstable_by_key(|s| s.0);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(sorted.len());
        for (lo, hi) in sorted {
            if lo >= hi {
                continue;
            }
            if let Some(last) = merged.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
                continue;
            }
            merged.push((lo, hi));
        }
        self.eytz = EytzRanges::from_sorted_spans(&merged);
        self.dirty = false;
        self.misses = 0;
    }

    #[inline]
    fn note_miss(&mut self, starts: &[u64], ends: &[u64]) {
        if self.dirty && starts.len() >= EYTZ_MIN_LEN {
            self.misses = self.misses.saturating_add(1);
            if self.misses >= EYTZ_MISS_TRIGGER {
                self.rebuild(starts, ends);
            }
        }
    }
}

/// First index in SoA `(starts, ends)` overlapping any `(start, len)` in `spans`.
#[inline]
pub(super) fn first_overlap_soa(
    starts: &[u64],
    ends: &[u64],
    bbox: (u64, u64),
    filter: &mut EytzFilter,
    spans: &[(u64, u64)],
) -> Option<usize> {
    if starts.is_empty() || spans.is_empty() {
        return None;
    }
    let use_blood = blood_enabled();
    let use_v2 = use_blood && taint_fast_v2::enabled() && bbox.0 < bbox.1;
    let hit = match spans {
        &[(s0, l0)] => {
            let e0 = end_of(s0, l0);
            if use_v2 {
                if s0 >= e0 || e0 <= bbox.0 || s0 >= bbox.1 {
                    return None;
                }
                if let Some(ey) = filter.active()
                    && !ey.overlaps_one(s0, e0)
                {
                    return None;
                }
                taint_fast_v2::overlap_bbox_1(starts, ends, bbox.0, bbox.1, s0, e0)
            } else if use_blood {
                if let Some(ey) = filter.active()
                    && !ey.overlaps_one(s0, e0)
                {
                    return None;
                }
                taint_scan::overlap_1_auto(starts, ends, s0, e0)
            } else {
                rust_overlap_1(starts, ends, s0, e0)
            }
        }
        &[(s0, l0), (s1, l1)] => {
            let (e0, e1) = (end_of(s0, l0), end_of(s1, l1));
            if use_v2 {
                let in0 = s0 < e0 && e0 > bbox.0 && s0 < bbox.1;
                let in1 = s1 < e1 && e1 > bbox.0 && s1 < bbox.1;
                if !in0 && !in1 {
                    return None;
                }
                if let Some(ey) = filter.active()
                    && !(in0 && ey.overlaps_one(s0, e0))
                    && !(in1 && ey.overlaps_one(s1, e1))
                {
                    return None;
                }
                taint_fast_v2::overlap_bbox_2(starts, ends, bbox.0, bbox.1, s0, e0, s1, e1)
            } else if use_blood {
                if let Some(ey) = filter.active()
                    && !ey.overlaps_one(s0, e0)
                    && !ey.overlaps_one(s1, e1)
                {
                    return None;
                }
                taint_scan::overlap_2_auto(starts, ends, s0, e0, s1, e1)
            } else {
                let a = rust_overlap_1(starts, ends, s0, e0);
                let b = rust_overlap_1(starts, ends, s1, e1);
                match (a, b) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (x, y) => x.or(y),
                }
            }
        }
        _ => {
            let resolved: SmallVec<[(u64, u64); 8]> =
                spans.iter().map(|&(s, l)| (s, end_of(s, l))).collect();
            if use_blood {
                if let Some(ey) = filter.active()
                    && !resolved.iter().any(|&(s, e)| ey.overlaps_one(s, e))
                {
                    return None;
                }
                taint_scan::overlap_spans(starts, ends, &resolved)
            } else {
                rust_overlap_spans(starts, ends, &resolved)
            }
        }
    };
    if hit.is_none() && use_blood {
        filter.note_miss(starts, ends);
    }
    hit
}

/// SoA list of tainted `(start, end, producer)` ranges for [`super::book::Book::ranges`].
/// Keeps scan data contiguous at 16 B/entry instead of 40 B AoS.
pub(super) struct RangeList {
    pub starts: Vec<u64>,
    pub ends: Vec<u64>,
    pub producers: Vec<String>,
    bbox_min: u64,
    bbox_max: u64,
    eytz: EytzFilter,
}

impl Default for RangeList {
    fn default() -> Self {
        Self {
            starts: Vec::new(),
            ends: Vec::new(),
            producers: Vec::new(),
            bbox_min: u64::MAX,
            bbox_max: 0,
            eytz: EytzFilter::default(),
        }
    }
}

impl RangeList {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.starts.clear();
        self.ends.clear();
        self.producers.clear();
        self.bbox_min = u64::MAX;
        self.bbox_max = 0;
        self.eytz.clear();
    }

    /// Appends unique `[start, end)` ranges from `ranges`, capped at `cap`.
    pub(super) fn push(&mut self, producer: &str, ranges: &[(u64, u64)], cap: usize) {
        let use_fast = taint_fast::enabled();
        for &(start, len) in ranges {
            let end = end_of(start, len);
            if self.starts.len() >= cap {
                continue;
            }
            let dup = if use_fast {
                taint_fast::pair_find(&self.starts, &self.ends, start, end).is_some()
            } else {
                self.starts.iter().zip(&self.ends).any(|(&s, &e)| s == start && e == end)
            };
            if dup {
                continue;
            }
            self.starts.push(start);
            self.ends.push(end);
            self.producers.push(producer.to_owned());
            self.bbox_min = self.bbox_min.min(start);
            self.bbox_max = self.bbox_max.max(end);
            self.eytz.mark_dirty();
        }
    }

    /// Subtracts `ranges` from every overlapping entry (splitting when needed). Returns changed count.
    pub(super) fn subtract(&mut self, ranges: &[(u64, u64)]) -> u64 {
        let mut changed = 0;
        let use_v2 = blood_enabled() && taint_fast_v2::enabled();
        for &(start, len) in ranges {
            let end = end_of(start, len);
            if use_v2
                && self.bbox_min < self.bbox_max
                && taint_fast_v2::overlap_bbox_1(
                    &self.starts,
                    &self.ends,
                    self.bbox_min,
                    self.bbox_max,
                    start,
                    end,
                )
                .is_none()
            {
                continue;
            }
            let old_len = self.starts.len();
            let mut out_s = Vec::with_capacity(old_len);
            let mut out_e = Vec::with_capacity(old_len);
            let mut out_p = Vec::with_capacity(old_len);
            for ((s, e), p) in self
                .starts
                .drain(..)
                .zip(self.ends.drain(..))
                .zip(self.producers.drain(..))
            {
                if end <= s || e <= start {
                    out_s.push(s);
                    out_e.push(e);
                    out_p.push(p);
                    continue;
                }
                changed += 1;
                if s < start {
                    out_s.push(s);
                    out_e.push(start);
                    out_p.push(p.clone());
                }
                if end < e {
                    out_s.push(end);
                    out_e.push(e);
                    out_p.push(p);
                }
            }
            self.starts = out_s;
            self.ends = out_e;
            self.producers = out_p;
        }
        if changed != 0 {
            self.bbox_min = self.starts.iter().copied().min().unwrap_or(u64::MAX);
            self.bbox_max = self.ends.iter().copied().max().unwrap_or(0);
            self.eytz.mark_dirty();
        }
        changed
    }

    #[inline]
    pub(super) fn first_overlap(&mut self, spans: &[(u64, u64)]) -> Option<usize> {
        first_overlap_soa(&self.starts, &self.ends, (self.bbox_min, self.bbox_max), &mut self.eytz, spans)
    }
}

/// Match returned by [`Index::first_overlap`].
pub(super) struct Found {
    pub idx: usize,
    pub seq: u32,
    pub start: u64,
    pub end: u64,
}

pub(super) struct Index {
    starts: Vec<u64>,
    ends: Vec<u64>,
    seqs: Vec<u32>,
    producers: Vec<String>,
    seen: FxHashSet<(u64, u64)>,
    filters: [Vec<u64>; 4],
    /// Entries held by each filter.
    held: [u32; 4],
    /// Positions in SoA arrays of ranges too big for every filter (scanned by every query).
    huge: Vec<u32>,
    bbox_min: u64,
    bbox_max: u64,
    eytz: EytzFilter,
}

impl Default for Index {
    fn default() -> Self {
        Self {
            starts: Vec::new(),
            ends: Vec::new(),
            seqs: Vec::new(),
            producers: Vec::new(),
            seen: FxHashSet::default(),
            filters: Default::default(),
            held: [0; 4],
            huge: Vec::new(),
            bbox_min: u64::MAX,
            bbox_max: 0,
            eytz: EytzFilter::default(),
        }
    }
}

fn slot(page: u64, bits_log2: u32) -> (usize, u64) {
    let h = page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits_log2);
    ((h >> 6) as usize, 1u64 << (h & 63))
}

fn pages(start: u64, end: u64, shift: u32) -> (u64, u64) {
    (start >> shift, end.saturating_sub(1).max(start) >> shift)
}

impl Index {
    pub(super) fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    pub(super) fn producer(&self, idx: usize) -> &str {
        &self.producers[idx]
    }

    pub(super) fn clear(&mut self) {
        if self.starts.is_empty() {
            return;
        }
        self.starts.clear();
        self.ends.clear();
        self.seqs.clear();
        self.producers.clear();
        self.seen.clear();
        self.huge.clear();
        self.bbox_min = u64::MAX;
        self.bbox_max = 0;
        self.eytz.clear();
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
            None => self.huge.push(self.starts.len() as u32),
        }
        self.starts.push(start);
        self.ends.push(end);
        self.seqs.push(seq);
        self.producers.push(producer.to_owned());
        self.bbox_min = self.bbox_min.min(start);
        self.bbox_max = self.bbox_max.max(end);
        self.eytz.mark_dirty();
    }

    /// Whether the filters cannot rule out an overlap with `[start, end)`.
    fn maybe(&self, start: u64, end: u64) -> bool {
        let use_fast = taint_fast::enabled();
        (0..SHIFTS.len()).any(|l| {
            if self.held[l] == 0 {
                return false;
            }
            let p = pages(start, end, SHIFTS[l]);
            let span = p.1 - p.0;
            // A query too wide for a filter cannot be ruled out by it.
            if span >= MAX_PAGES {
                return true;
            }
            // Blood `page_level_maybe` beats Rust from 16 pages up; Rust wins below 16.
            if use_fast && span >= 16 {
                return taint_fast::page_level_maybe(&self.filters[l], p.0, p.1, BITS[l]);
            }
            (p.0..=p.1).any(|page| {
                let (w, m) = slot(page, BITS[l]);
                self.filters[l][w] & m != 0
            })
        })
    }

    /// The first entry (in insertion order) any of `spans` (`start`, `len`) overlaps.
    pub(super) fn first_overlap(&mut self, spans: &[(u64, u64)]) -> Option<Found> {
        if self.starts.is_empty() {
            return None;
        }
        let idx = if spans.iter().any(|&(s, l)| self.maybe(s, end_of(s, l))) {
            SCANNED.fetch_add(1, Relaxed);
            first_overlap_soa(&self.starts, &self.ends, (self.bbox_min, self.bbox_max), &mut self.eytz, spans)
        } else {
            FILTERED.fetch_add(1, Relaxed);
            if self.huge.is_empty() {
                return None;
            }
            self.huge.iter().copied().map(|i| i as usize).find(|&i| {
                let (st, en) = (self.starts[i], self.ends[i]);
                spans.iter().any(|&(s, l)| s < en && st < end_of(s, l))
            })
        };
        idx.map(|idx| Found {
            idx,
            seq: self.seqs[idx],
            start: self.starts[idx],
            end: self.ends[idx],
        })
    }
}
