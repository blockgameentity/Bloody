//! `VICTORY_PTR_PAGEDIR=1` host half: the pointer guard's page directory.
//!
//! The guard (`sanitize`) admits an access only when its bytes lie wholly inside one
//! merged import. Its table scan (two hot ranges, then a binary search over up to 256
//! entries) costs ~6 dependent loads per access. The directory answers the same
//! question for almost every access with **one** load: two bits per 64 KiB page of
//! device address space below 2^40 (`u32` word `address >> 20`, 4 MiB in all):
//!
//! * [`PAGE_NONE`]: no import touches the page: the shader refuses (the console's zero
//!   read, a dropped store) without the scan;
//! * [`PAGE_FULL`]: the page lies inside one merged import: an access wholly inside the
//!   page is admitted without the scan;
//! * [`PAGE_PARTIAL`]: an import edge is inside the page: the exact scan decides, as
//!   today. So does an access that straddles two pages, and one at or past 2^40 unless
//!   the header says [`PAGEDIR_COMPLETE`] (no import reaches there: refused).
//!
//! The directory is never looser than the table: a page is FULL only when its whole
//! 64 KiB is inside the union of the imports, and merged imports are separated by gaps,
//! so the access is inside one of them. It is built from *every* live import (the table
//! keeps the 256 widest), so it admits accesses into imports the table dropped: those
//! are real imports, never a fault.
//!
//! Ordering: the words are updated in place in `sanitize::write_table` (each publish,
//! before the table flips), only the words whose pages' coverage changed. A word is one
//! aligned `u32` store, so a reader sees its old or its new state, never a mix; a state
//! is self-contained (unlike a `(base, span)` pair), so there is nothing to tear. A
//! retired import's pages go NONE at the same publish its table entry goes away.
//!
//! The directory sits in host-visible upload memory (like the table); the header word at
//! `PAGEDIR_HEADER_AT` (address | flags) is written once at open and again only when
//! [`PAGEDIR_COMPLETE`] changes. Older GPUs: needs only `bufferDeviceAddress` (Pascal has
//! it); no descriptor heap, no sparse binding.

use parking_lot::Mutex;
use victory_shader::emit::{
    PAGE_FULL, PAGE_NONE, PAGE_PARTIAL, PAGEDIR_COMPLETE, PAGEDIR_HEADER_AT, PAGEDIR_PAGE_BITS,
    PAGEDIR_PAGES_PER_WORD, PAGEDIR_PRESENT, PAGEDIR_SPAN_BITS, PAGEDIR_STATE_BITS, PAGEDIR_WORDS,
};

/// Bytes of the directory buffer.
pub const BYTES: usize = PAGEDIR_WORDS * 4;

/// The top of the directory's coverage.
const SPAN: u64 = 1 << PAGEDIR_SPAN_BITS;

/// Whether the switch is on (`VICTORY_PTR_PAGEDIR=1`, off by default).
pub fn requested() -> bool {
    std::env::var_os("VICTORY_PTR_PAGEDIR").is_some_and(|v| v == "1")
}

/// `(base, end)` half-open extents of `imports` (`(base, span)`), sorted, with
/// overlapping *and* touching ones merged (`sanitize::ImportTable::of`'s rule), never
/// truncated.
pub fn merged(imports: impl IntoIterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut given: Vec<(u64, u64)> = imports
        .into_iter()
        .filter(|&(_, span)| span != 0)
        .filter_map(|(base, span)| Some((base, base.checked_add(span)?)))
        .collect();
    given.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(given.len());
    for (base, end) in given {
        match out.last_mut() {
            Some(last) if base <= last.1 => last.1 = last.1.max(end),
            _ => out.push((base, end)),
        }
    }
    out
}

/// Whether `ranges` (merged, sorted) cover `addr`.
fn covered(ranges: &[(u64, u64)], addr: u64) -> bool {
    let at = ranges.partition_point(|r| r.1 <= addr);
    ranges.get(at).is_some_and(|r| r.0 <= addr)
}

/// The state of directory page `page` under `ranges` (merged, sorted).
pub fn page_state(ranges: &[(u64, u64)], page: u64) -> u32 {
    let lo = page << PAGEDIR_PAGE_BITS;
    let hi = lo + (1 << PAGEDIR_PAGE_BITS);
    // The first extent ending past the page's first byte.
    let at = ranges.partition_point(|r| r.1 <= lo);
    match ranges.get(at) {
        Some(&(base, end)) if base <= lo && end >= hi => PAGE_FULL,
        Some(&(base, _)) if base < hi => PAGE_PARTIAL,
        _ => PAGE_NONE,
    }
}

/// Directory word `w` under `ranges`.
pub fn word(ranges: &[(u64, u64)], w: usize) -> u32 {
    let first = w as u64 * u64::from(PAGEDIR_PAGES_PER_WORD);
    (0..PAGEDIR_PAGES_PER_WORD).fold(0u32, |acc, k| {
        acc | page_state(ranges, first + u64::from(k)) << (k * PAGEDIR_STATE_BITS)
    })
}

/// Whether no extent reaches at or past the directory's coverage (2^40).
pub fn complete(ranges: &[(u64, u64)]) -> bool {
    ranges.last().is_none_or(|r| r.1 <= SPAN)
}

/// The whole directory under `ranges` (tests, and a reference for [`changed_words`]).
pub fn build(ranges: &[(u64, u64)]) -> Vec<u32> {
    let mut out = vec![0u32; PAGEDIR_WORDS];
    for &(base, end) in ranges {
        for w in words_of(base, end) {
            out[w] = word(ranges, w);
        }
    }
    out
}

/// The directory words whose pages overlap `base .. end`, clipped to the coverage.
fn words_of(base: u64, end: u64) -> std::ops::Range<usize> {
    let (base, end) = (base.min(SPAN), end.min(SPAN));
    if base >= end {
        return 0..0;
    }
    let shift = PAGEDIR_PAGE_BITS + PAGEDIR_PAGES_PER_WORD.trailing_zeros();
    (base >> shift) as usize..(((end - 1) >> shift) + 1) as usize
}

/// The words that can differ between the directory of `old` and of `new` (both merged,
/// sorted): those over an address whose coverage changed. A page's state depends only
/// on which of its bytes are covered, so no other word moves.
pub fn changed_words(old: &[(u64, u64)], new: &[(u64, u64)]) -> Vec<std::ops::Range<usize>> {
    let mut cuts: Vec<u64> = old.iter().chain(new).flat_map(|r| [r.0, r.1]).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    for pair in cuts.windows(2) {
        let (x, y) = (pair[0], pair[1]);
        if covered(old, x) == covered(new, x) {
            continue;
        }
        let ws = words_of(x, y);
        if ws.is_empty() {
            continue;
        }
        match out.last_mut() {
            Some(last) if ws.start <= last.end => last.end = last.end.max(ws.end),
            _ => out.push(ws),
        }
    }
    out
}

/// The header word for a directory at `address` under `ranges`.
pub fn header_word(address: u64, ranges: &[(u64, u64)]) -> u64 {
    address | PAGEDIR_PRESENT | if complete(ranges) { PAGEDIR_COMPLETE } else { 0 }
}

/// What the shader's directory test decides for `span` bytes at `addr` (the emitted
/// `ptr_pagedir_admits`, spelled in Rust: `victory-spirv-emit`'s tests run the SPIR-V
/// against it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Admitted by the directory alone.
    Admit,
    /// Refused by the directory alone.
    Refuse,
    /// The exact table scan decides.
    Scan,
}

/// The shader's decision given the directory `words` and the header word `hw`.
pub fn decide(words: &[u32], hw: u64, addr: u64, span: u64) -> Decision {
    if hw & PAGEDIR_PRESENT == 0 {
        return Decision::Scan;
    }
    // Past the coverage (a wrapping access is too): refused only when nothing is there.
    if addr >> PAGEDIR_SPAN_BITS != 0 {
        return if hw & PAGEDIR_COMPLETE != 0 { Decision::Refuse } else { Decision::Scan };
    }
    // Wholly inside one page (below 2^40 a <= 64 KiB access cannot wrap).
    let page_bytes = 1u64 << PAGEDIR_PAGE_BITS;
    if span == 0 || span > page_bytes || (addr & (page_bytes - 1)) > page_bytes - span {
        return Decision::Scan;
    }
    let page = addr >> PAGEDIR_PAGE_BITS;
    let w = words[(page / u64::from(PAGEDIR_PAGES_PER_WORD)) as usize];
    match (w >> ((page as u32 & (PAGEDIR_PAGES_PER_WORD - 1)) * PAGEDIR_STATE_BITS)) & 3 {
        PAGE_FULL => Decision::Admit,
        PAGE_NONE => Decision::Refuse,
        _ => Decision::Scan,
    }
}

/// The directory's mapping and the extents its words describe.
pub struct PageDir {
    mapped: usize,
    address: u64,
    header: usize,
    ranges: Vec<(u64, u64)>,
    header_word: u64,
}

impl PageDir {
    /// Wraps a mapping of [`BYTES`] at `mapped` (device address `address`) and the guard
    /// header's mapping at `header`. Zeroes the directory; publishes nothing yet.
    ///
    /// # Safety
    /// `mapped` must be a live, writable, 4-byte-aligned mapping of [`BYTES`] bytes and
    /// `header` the guard header's live mapping; both outlive the directory.
    pub unsafe fn new(mapped: usize, address: u64, header: usize) -> PageDir {
        // SAFETY: the caller's mapping covers BYTES.
        unsafe { std::ptr::write_bytes(mapped as *mut u8, 0, BYTES) };
        PageDir { mapped, address, header, ranges: Vec::new(), header_word: 0 }
    }

    /// Brings the words up to `imports` (only the changed ones), then the header word.
    /// Answers how many words were written.
    pub fn update(&mut self, imports: impl IntoIterator<Item = (u64, u64)>) -> usize {
        let new = merged(imports);
        let mut written = 0;
        for span in changed_words(&self.ranges, &new) {
            for w in span {
                // SAFETY: `w < PAGEDIR_WORDS` (`words_of` clips to the coverage); one
                // aligned u32 store, so a reader sees the old or the new word.
                unsafe { std::ptr::write_volatile((self.mapped + 4 * w) as *mut u32, word(&new, w).to_le()) };
                written += 1;
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let hw = header_word(self.address, &new);
        if hw != self.header_word {
            // SAFETY: inside the guard header (`PAGEDIR_HEADER_AT + 8 <= 256`), 8-aligned.
            unsafe { std::ptr::write_volatile((self.header + PAGEDIR_HEADER_AT as usize) as *mut u64, hw.to_le()) };
            self.header_word = hw;
        }
        self.ranges = new;
        written
    }
}

static PAGEDIR: Mutex<Option<PageDir>> = Mutex::new(None);

/// Allocates the directory, fills it from the live imports and names it in the guard
/// header (`header` = `sanitize_publish::Publisher::header_ptr`). No-op unless
/// [`requested`]; a failure leaves the header word 0 (every access takes the scan).
pub fn open(device: &crate::device::Device, header: usize) -> Result<(), String> {
    if !requested() || PAGEDIR.lock().is_some() {
        return Ok(());
    }
    // SAFETY: as the table heap in `sanitize::open`: never freed (forgotten below).
    let heap = unsafe { device.heap(crate::resource::Class::Upload, BYTES as u64)? };
    let (Some(address), Some(at)) = (heap.address(), heap.pointer()) else {
        return Err("the page directory heap is not addressable or not mapped".into());
    };
    if address & 0xff != 0 {
        return Err(format!("the page directory at {address:#x} is not 256-byte aligned"));
    }
    std::mem::forget(heap);
    // SAFETY: a fresh mapping of BYTES that is never freed; the header outlives it.
    let mut dir = unsafe { PageDir::new(at.as_ptr() as usize, address, header) };
    let written = dir.update(crate::sanitize::imports());
    tracing::info!(
        address = format_args!("{address:#x}"),
        bytes = BYTES,
        written,
        extents = dir.ranges.len(),
        complete = complete(&dir.ranges),
        "VICTORY_PTR_PAGEDIR: the guard's page directory is published"
    );
    *PAGEDIR.lock() = Some(dir);
    Ok(())
}

/// Updates the directory to `imports` (`sanitize::write_table`, every publish).
pub fn publish(imports: impl IntoIterator<Item = (u64, u64)>) {
    if let Some(dir) = PAGEDIR.lock().as_mut() {
        let was = complete(&dir.ranges);
        dir.update(imports);
        let now = complete(&dir.ranges);
        if was && !now {
            tracing::warn!(
                "VICTORY_PTR_PAGEDIR: an import reaches past 2^{PAGEDIR_SPAN_BITS}; accesses there take the table scan"
            );
        }
    }
}

#[cfg(test)]
#[path = "ptr_pagedir_tests.rs"]
mod tests;
