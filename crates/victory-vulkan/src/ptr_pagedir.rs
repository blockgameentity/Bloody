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
//! Placement (`ptr_pagedir_stage`): on a discrete GPU the words the shaders read are in plain
//! device-local memory, updated by copies of only the changed words at the head of each title
//! submission (mirror in system RAM -> VRAM, between two barriers); on UMA (Steam Deck), with
//! `VICTORY_PTR_PAGEDIR_PLACE=host`, or when the device-local buffer cannot be made, they are the
//! mapped `Class::Upload` buffer itself (`DEVICE_LOCAL | HOST_VISIBLE`: on this driver the ReBAR
//! type, so VRAM as well, charged to BAR1). The header word at `PAGEDIR_HEADER_AT` (address |
//! flags) is written once at open and again only when [`PAGEDIR_COMPLETE`] changes. Older GPUs:
//! needs only `bufferDeviceAddress` (Pascal has it); no descriptor heap, no sparse binding, no ReBAR.

use parking_lot::Mutex;

use crate::ptr_pagedir_stage::{Commands, Pending, Placement, record_copies};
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
    let mut out = Vec::new();
    merged_into(imports, &mut out);
    out
}

/// [`merged`] writing into a caller-provided buffer (reused across publishes).
fn merged_into(imports: impl IntoIterator<Item = (u64, u64)>, out: &mut Vec<(u64, u64)>) {
    out.clear();
    out.extend(
        imports
            .into_iter()
            .filter(|&(_, span)| span != 0)
            .filter_map(|(base, span)| Some((base, base.checked_add(span)?))),
    );
    out.sort_unstable();
    let mut write = 0usize;
    for read in 0..out.len() {
        let (base, end) = out[read];
        if write > 0 && base <= out[write - 1].1 {
            out[write - 1].1 = out[write - 1].1.max(end);
        } else {
            out[write] = (base, end);
            write += 1;
        }
    }
    out.truncate(write);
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

/// Directory word `w` under `ranges`, advancing `cursor` across consecutive sorted words
/// so each page is O(1) amortized instead of binary-searching 16 times per word.
fn word_with_cursor(ranges: &[(u64, u64)], w: usize, cursor: &mut usize) -> u32 {
    let mut lo = (w as u64 * u64::from(PAGEDIR_PAGES_PER_WORD)) << PAGEDIR_PAGE_BITS;
    let mut at = *cursor;
    let mut acc = 0u32;
    for k in 0..PAGEDIR_PAGES_PER_WORD {
        let hi = lo + (1 << PAGEDIR_PAGE_BITS);
        while at < ranges.len() && ranges[at].1 <= lo {
            at += 1;
        }
        let state = match ranges.get(at) {
            Some(&(base, end)) if base <= lo && end >= hi => PAGE_FULL,
            Some(&(base, _)) if base < hi => PAGE_PARTIAL,
            _ => PAGE_NONE,
        };
        acc |= state << (k * PAGEDIR_STATE_BITS);
        lo = hi;
    }
    *cursor = at;
    acc
}

/// Directory word `w` under `ranges`.
pub fn word(ranges: &[(u64, u64)], w: usize) -> u32 {
    let word_lo = (w as u64 * u64::from(PAGEDIR_PAGES_PER_WORD)) << PAGEDIR_PAGE_BITS;
    let mut cursor = ranges.partition_point(|r| r.1 <= word_lo);
    word_with_cursor(ranges, w, &mut cursor)
}

/// Whether no extent reaches at or past the directory's coverage (2^40).
pub fn complete(ranges: &[(u64, u64)]) -> bool {
    ranges.last().is_none_or(|r| r.1 <= SPAN)
}

/// The whole directory under `ranges` (tests, and a reference for [`changed_words`]).
pub fn build(ranges: &[(u64, u64)]) -> Vec<u32> {
    let mut out = vec![0u32; PAGEDIR_WORDS];
    let mut cursor = 0usize;
    let mut next_w = 0usize;
    for &(base, end) in ranges {
        let ws = words_of(base, end);
        for (w, slot) in out.iter_mut().enumerate().take(ws.end).skip(ws.start.max(next_w)) {
            *slot = word_with_cursor(ranges, w, &mut cursor);
        }
        next_w = next_w.max(ws.end);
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

/// Streams merged, sorted, disjoint word ranges covering every byte whose coverage differs
/// between `old` and `new` (both merged, sorted). O(old.len() + new.len()), zero allocations.
fn for_each_diff_word_range(
    old: &[(u64, u64)],
    new: &[(u64, u64)],
    mut f: impl FnMut(std::ops::Range<usize>),
) {
    let (mut i, mut j) = (0usize, 0usize);
    let mut in_old = false;
    let mut in_new = false;
    let mut diff_start: Option<u64> = None;
    let mut pending: Option<std::ops::Range<usize>> = None;
    loop {
        let next_old = old.get(i).map(|r| if in_old { r.1 } else { r.0 });
        let next_new = new.get(j).map(|r| if in_new { r.1 } else { r.0 });
        let x = match (next_old, next_new) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => break,
        };
        if next_old == Some(x) {
            if in_old {
                i += 1;
            }
            in_old = !in_old;
        }
        if next_new == Some(x) {
            if in_new {
                j += 1;
            }
            in_new = !in_new;
        }
        let differs = in_old != in_new;
        match (diff_start, differs) {
            (None, true) => diff_start = Some(x),
            (Some(s), false) => {
                diff_start = None;
                let ws = words_of(s, x);
                if !ws.is_empty() {
                    match pending.as_mut() {
                        Some(last) if ws.start <= last.end => last.end = last.end.max(ws.end),
                        Some(last) => {
                            let done = std::mem::replace(last, ws);
                            f(done);
                        }
                        None => pending = Some(ws),
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(last) = pending {
        f(last);
    }
}

/// The words that can differ between the directory of `old` and of `new` (both merged,
/// sorted): those over an address whose coverage changed. A page's state depends only
/// on which of its bytes are covered, so no other word moves.
pub fn changed_words(old: &[(u64, u64)], new: &[(u64, u64)]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    for_each_diff_word_range(old, new, |ws| out.push(ws));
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

/// The staged form's buffers and the ranges each queue still has to copy
/// ([`crate::ptr_pagedir_stage`]).
struct Stage {
    mirror: ash::vk::Buffer,
    device: ash::vk::Buffer,
    pending: Pending,
}

/// The directory's mapping and the extents its words describe.
pub struct PageDir {
    /// The words the host writes: the directory itself ([`Placement::Host`]) or the mirror the
    /// staged copies read ([`Placement::Staged`]).
    mapped: usize,
    /// The device address the shaders read (the header word's address).
    address: u64,
    header: usize,
    ranges: Vec<(u64, u64)>,
    scratch: Vec<(u64, u64)>,
    header_word: u64,
    stage: Option<Stage>,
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
        PageDir {
            mapped,
            address,
            header,
            ranges: Vec::new(),
            scratch: Vec::new(),
            header_word: 0,
            stage: None,
        }
    }

    /// Brings the words up to `imports` (only the changed ones), then the header word.
    /// Answers how many words were written. In the staged form the changed words are queued
    /// for every title queue's next submission.
    pub fn update(&mut self, imports: impl IntoIterator<Item = (u64, u64)>) -> usize {
        let mut new = std::mem::take(&mut self.scratch);
        merged_into(imports, &mut new);
        if new == self.ranges && self.header_word == header_word(self.address, &new) {
            self.scratch = new;
            return 0;
        }
        let mut written = 0usize;
        let mut old_cursor = 0usize;
        let mut new_cursor = 0usize;
        let old = &self.ranges;
        let mapped = self.mapped;
        let mut stage_opt = self.stage.as_mut();
        for_each_diff_word_range(old, &new, |span| {
            let span_end = span.end;
            let mut run_start: Option<usize> = None;
            for w in span {
                let old_val = if old.is_empty() {
                    0
                } else {
                    word_with_cursor(old, w, &mut old_cursor)
                };
                let new_val = word_with_cursor(&new, w, &mut new_cursor);
                if new_val != old_val {
                    // SAFETY: `w < PAGEDIR_WORDS` (`words_of` clips to the coverage); one
                    // aligned u32 store, so a reader sees the old or the new word.
                    unsafe { std::ptr::write_volatile((mapped + 4 * w) as *mut u32, new_val.to_le()) };
                    written += 1;
                    if run_start.is_none() {
                        run_start = Some(w);
                    }
                } else if let Some(s) = run_start.take()
                    && let Some(st) = stage_opt.as_mut()
                {
                    st.pending.add(s..w);
                }
            }
            if let Some(s) = run_start
                && let Some(st) = stage_opt.as_mut()
            {
                st.pending.add(s..span_end);
            }
        });
        let hw = header_word(self.address, &new);
        if written > 0 || hw != self.header_word {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        if hw != self.header_word {
            // SAFETY: inside the guard header (`PAGEDIR_HEADER_AT + 8 <= 256`), 8-aligned.
            unsafe { std::ptr::write_volatile((self.header + PAGEDIR_HEADER_AT as usize) as *mut u64, hw.to_le()) };
            self.header_word = hw;
        }
        self.scratch = std::mem::replace(&mut self.ranges, new);
        written
    }
}

static PAGEDIR: Mutex<Option<PageDir>> = Mutex::new(None);

/// Whether the directory is open (a lock-free test for [`publish`]'s common case).
static OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the directory is staged (a lock-free test for [`prologue`]'s common case).
static STAGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Allocates the directory, fills it from the live imports and names it in the guard
/// header (`header` = `sanitize_publish::Publisher::header_ptr`). No-op unless
/// [`requested`]; a failure leaves the header word 0 (every access takes the scan).
pub fn open(device: &crate::device::Device, header: usize) -> Result<(), String> {
    if !requested() || PAGEDIR.lock().is_some() {
        return Ok(());
    }
    // SAFETY: the device is live.
    let props = unsafe { device.instance().get_physical_device_memory_properties(device.physical()) };
    let mut placement = crate::ptr_pagedir_stage::placement(crate::blocks::is_uma(&props));
    let mut dir = None;
    if placement == Placement::Staged {
        match open_staged(device, header) {
            Ok(d) => dir = Some(d),
            Err(e) => {
                tracing::warn!(%e, "VICTORY_PTR_PAGEDIR: no device-local directory; the shaders read the upload buffer");
                placement = Placement::Host;
            }
        }
    }
    let mut dir = match dir {
        Some(d) => d,
        None => open_host(device, header)?,
    };
    let written = dir.update(crate::sanitize::imports());
    tracing::info!(
        address = format_args!("{:#x}", dir.address),
        ?placement,
        bytes = BYTES,
        written,
        extents = dir.ranges.len(),
        complete = complete(&dir.ranges),
        "VICTORY_PTR_PAGEDIR: the guard's page directory is published"
    );
    STAGED.store(dir.stage.is_some(), std::sync::atomic::Ordering::Release);
    *PAGEDIR.lock() = Some(dir);
    OPEN.store(true, std::sync::atomic::Ordering::Release);
    Ok(())
}

/// The in-place form: the shaders read the mapped upload buffer.
fn open_host(device: &crate::device::Device, header: usize) -> Result<PageDir, String> {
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
    Ok(unsafe { PageDir::new(at.as_ptr() as usize, address, header) })
}

/// The staged form: a device-local directory and a mapped system-RAM mirror, the whole
/// directory queued for every queue (the device buffer is not read before its queue copied it).
fn open_staged(device: &crate::device::Device, header: usize) -> Result<PageDir, String> {
    // SAFETY: both live for the device's life (forgotten below).
    let local = unsafe { device.heap(crate::resource::Class::Device, BYTES as u64)? };
    let (Some(address), Some(dst)) = (local.address(), local.buffer()) else {
        return Err("the device-local directory has no device address or buffer".into());
    };
    // System RAM, coherent, never the BAR type (`staging::memory::pick`), shared by both queues.
    let families = device.compute_sharing_families();
    let mirror = crate::staging::memory::HostBuffer::with_families(device, BYTES as u64, families.as_ref().map(|f| &f[..]))?;
    let src = mirror.buffer();
    // SAFETY: the whole mapping, written only under `PAGEDIR`'s lock from now on.
    let Some(at) = (unsafe { mirror.bytes_mut(0, BYTES as u64) }).map(|b| b.as_mut_ptr()) else {
        return Err("the directory's mirror is not mapped".into());
    };
    if address & 0xff != 0 {
        return Err(format!("the page directory at {address:#x} is not 256-byte aligned"));
    }
    std::mem::forget(local);
    std::mem::forget(mirror);
    // SAFETY: a fresh mapping of BYTES that is never freed; the header outlives it.
    let mut dir = unsafe { PageDir::new(at as usize, address, header) };
    let mut pending = Pending::default();
    pending.add(0..PAGEDIR_WORDS);
    dir.stage = Some(Stage { mirror: src, device: dst, pending });
    Ok(dir)
}

/// Updates the directory to `imports` (`sanitize::write_table`, every publish).
pub fn publish(imports: impl IntoIterator<Item = (u64, u64)>) {
    if !OPEN.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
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

/// The head of a title submission's first command buffer (`victory-gpu`'s
/// `Recorder::execute_streams_with_waits`, slot 0, before its streams): the staged form copies
/// the words this queue has not copied yet. Nothing in the in-place form or without a directory.
pub fn prologue(commands: &crate::command::CommandBuffer<'_>, compute: bool) {
    if !STAGED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let queue = usize::from(compute);
    let (ranges, mirror, device) = {
        let mut held = PAGEDIR.lock();
        let Some(stage) = held.as_mut().and_then(|d| d.stage.as_mut()) else { return };
        if stage.pending.is_empty(queue) {
            return;
        }
        (stage.pending.take(queue), stage.mirror, stage.device)
    };
    let bytes = record_copies(&mut Commands { commands, mirror, device }, &ranges);
    crate::stats::pagedir_copied(bytes);
}

#[cfg(test)]
#[path = "ptr_pagedir_tests.rs"]
mod tests;
