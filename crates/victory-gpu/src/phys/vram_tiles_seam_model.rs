//! The byte-level rules of a seam page (`vram_tiles_seam.rs`), without memory or a device.
//!
//! A *seam page* is a 64 KiB tile shared between a GPU view and a CPU-written neighbour (the page that
//! holds the unaligned start or end of a view). Both sides write it, in different bytes. The host
//! file (`memfd`) is what the CPU sees, the VRAM tile is what the GPU sees; neither is a copy of the
//! other once both have written.
//!
//! **The invariant.** While the CPU may write the page, a `shadow` holds the host bytes as they were
//! when VRAM last agreed with them. A byte whose host value differs from the shadow is a *CPU delta*:
//! the CPU wrote it after that point, so it is newer than VRAM. Every other byte is current in VRAM
//! (the GPU may have changed it since; the host copy is stale there). So
//!
//! - flush (before a submission, and at rearm): upload exactly the delta bytes, nothing around them
//!   (an in-flight submission may be writing the bytes between two deltas);
//! - readback (a CPU read of GPU bytes, a demotion): write VRAM into the host file *except* the delta
//!   bytes, whose host value wins; the shadow becomes the VRAM bytes, so the deltas stay deltas.
//!
//! Two writers never share a byte (the title orders those with fences), so "the host value differs
//! from the shadow" names the CPU's own writes exactly.

/// `(start, end)` byte ranges of `mem` that differ from `shadow`, exact (no merging across equal bytes:
/// an equal byte may have been changed in VRAM by the GPU, writing it back would undo that).
pub(super) fn delta_ranges(shadow: &[u8], mem: &[u8]) -> Vec<(usize, usize)> {
    debug_assert_eq!(shadow.len(), mem.len());
    if victory_blood::devmem_ops::enabled() && shadow.len() == mem.len() && !shadow.is_empty() {
        thread_local! {
            static SCRATCH: std::cell::RefCell<(Vec<u64>, Vec<u64>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        let max_runs = shadow.len() / 2 + 1;
        let res = SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.0.len() < max_runs {
                let cap = max_runs.max(32_769);
                sc.0.resize(cap, 0);
                sc.1.resize(cap, 0);
            }
            let (s, e) = &mut *sc;
            let n = victory_blood::devmem_ops::seam_delta_ranges(shadow, mem, s, e)?;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push((s[i] as usize, e[i] as usize));
            }
            Some(out)
        });
        if let Some(out) = res {
            return out;
        }
    }
    delta_ranges_rust(shadow, mem)
}

/// Scalar Rust reference for [`delta_ranges`] (`VICTORY_BLOOD_DEVMEM_OPS=0`).
pub(super) fn delta_ranges_rust(shadow: &[u8], mem: &[u8]) -> Vec<(usize, usize)> {
    debug_assert_eq!(shadow.len(), mem.len());
    let mut out = Vec::new();
    let mut i = 0;
    let n = shadow.len().min(mem.len());
    while i < n {
        // Whole words first: most of a clean page is equal.
        if i + 8 <= n && shadow[i..i + 8] == mem[i..i + 8] {
            i += 8;
            continue;
        }
        if shadow[i] == mem[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && shadow[i] != mem[i] {
            i += 1;
        }
        out.push((start, i));
    }
    out
}

/// Exact delta bytes packed into one contiguous buffer per tile (one allocation instead of one per range).
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub(super) struct FlatDeltas {
    pub(super) bytes: Vec<u8>,
    /// `(in_tile_off, buf_start, buf_end)` per contiguous changed range.
    pub(super) ranges: Vec<(u64, usize, usize)>,
}

impl FlatDeltas {
    pub(super) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    pub(super) fn total_bytes(&self) -> u64 {
        self.bytes.len() as u64
    }

    pub(super) fn as_items(&self) -> Vec<(u64, &[u8])> {
        self.ranges.iter().map(|&(off, a, b)| (off, &self.bytes[a..b])).collect()
    }
}

/// Rolling per-page trapped-write fault counter (`VICTORY_VRAM_TILES_SEAM_WT_BUDGET`).
pub(super) const BUDGET_WINDOW_FRAMES: u64 = 30;

#[derive(Default)]
pub(super) struct SeamBudget {
    /// `key -> (window_start_frame, count)`
    pages: std::collections::BTreeMap<(u64, u64), (u64, u32)>,
}

impl SeamBudget {
    pub(super) const fn new() -> Self {
        Self { pages: std::collections::BTreeMap::new() }
    }

    /// Records one trapped CPU write fault for `key` at `frame`. Returns `true` when the page exceeds `limit`
    /// inside [`BUDGET_WINDOW_FRAMES`] (`limit == 0` disables the budget).
    pub(super) fn record_trapped_write(&mut self, key: (u64, u64), frame: u64, limit: u32) -> bool {
        if limit == 0 {
            return false;
        }
        if self.pages.len() > 8192 {
            self.pages.retain(|_, (start, _)| frame.saturating_sub(*start) < BUDGET_WINDOW_FRAMES);
        }
        let e = self.pages.entry(key).or_insert((frame, 0));
        if frame.saturating_sub(e.0) >= BUDGET_WINDOW_FRAMES {
            *e = (frame, 1);
        } else {
            e.1 = e.1.saturating_add(1);
        }
        if e.1 > limit {
            self.pages.remove(&key);
            return true;
        }
        false
    }

    pub(super) fn forget(&mut self, key: (u64, u64)) {
        self.pages.remove(&key);
    }
}

/// What the host file holds for a seam page while it is CPU-writable.
#[derive(Default)]
pub(super) struct SeamPage {
    shadow: Option<Box<[u8]>>,
    /// Kept `PROT_READ|PROT_WRITE` across submissions while `!gpu_writable` (`VICTORY_VRAM_TILES_SEAM_FAST`).
    open: bool,
    /// Consecutive flushes with zero deltas while `open`.
    idle_flushes: u32,
}

impl SeamPage {
    pub(super) fn is_dirty(&self) -> bool {
        self.shadow.is_some()
    }

    pub(super) fn is_open(&self) -> bool {
        self.open
    }

    pub(super) fn set_open(&mut self, open: bool) {
        self.open = open;
    }

    pub(super) fn reset_idle(&mut self) {
        self.idle_flushes = 0;
    }

    /// Increments the consecutive zero-delta flush count and returns the new value.
    pub(super) fn note_idle(&mut self) -> u32 {
        self.idle_flushes = self.idle_flushes.saturating_add(1);
        self.idle_flushes
    }

    /// The CPU is about to write a page whose host bytes `mem` agree with VRAM (a snapshot or an upload
    /// just made them so). A page that is already dirty keeps its shadow. `true` = newly dirty.
    pub(super) fn begin_write(&mut self, mem: &[u8]) -> bool {
        if self.shadow.is_some() {
            return false;
        }
        self.shadow = Some(mem.into());
        true
    }

    /// The CPU deltas of `mem`: what a flush uploads.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn deltas(&self, mem: &[u8]) -> Vec<(usize, usize)> {
        self.shadow.as_deref().map_or_else(Vec::new, |s| delta_ranges(s, mem))
    }

    /// Exact CPU deltas of `mem` packed into a single contiguous byte buffer.
    pub(super) fn capture_deltas(&self, mem: &[u8]) -> FlatDeltas {
        let Some(shadow) = self.shadow.as_deref() else {
            return FlatDeltas::default();
        };
        let raw = delta_ranges(shadow, mem);
        if raw.is_empty() {
            return FlatDeltas::default();
        }
        let total: usize = raw.iter().map(|&(a, b)| b - a).sum();
        let mut bytes = Vec::with_capacity(total);
        let mut ranges = Vec::with_capacity(raw.len());
        for (a, b) in raw {
            let start = bytes.len();
            bytes.extend_from_slice(&mem[a..b]);
            ranges.push((a as u64, start, bytes.len()));
        }
        FlatDeltas { bytes, ranges }
    }

    /// The deltas reached VRAM and the page was closed: clean until the CPU writes again.
    pub(super) fn synced(&mut self) {
        self.shadow = None;
        self.open = false;
        self.idle_flushes = 0;
    }

    /// The deltas reached VRAM while the page stays `PROT_READ|PROT_WRITE`: update `shadow` with the
    /// **exact bytes uploaded** (never re-read `mem`, so any concurrent CPU write stays a delta for the next flush).
    pub(super) fn apply_synced(&mut self, deltas: &FlatDeltas) {
        if let Some(s) = self.shadow.as_deref_mut() {
            for &(off, a, b) in &deltas.ranges {
                let dst = off as usize;
                let src = &deltas.bytes[a..b];
                s[dst..dst + src.len()].copy_from_slice(src);
            }
        }
        self.idle_flushes = 0;
        self.open = true;
    }

    /// VRAM bytes `vram` are about to be written into the host file whose bytes are `mem`: `None` when
    /// there is no delta (write `vram` as is), else the bytes to write, deltas kept. A page with no delta
    /// left is clean.
    pub(super) fn merge_readback(&mut self, vram: &[u8], mem: &[u8]) -> Option<Vec<u8>> {
        let shadow = self.shadow.as_deref()?;
        let deltas = delta_ranges(shadow, mem);
        if deltas.is_empty() {
            self.shadow = None;
            self.open = false;
            self.idle_flushes = 0;
            return None;
        }
        let mut out = vram.to_vec();
        for (a, b) in deltas {
            out[a..b].copy_from_slice(&mem[a..b]);
        }
        self.shadow = Some(vram.into());
        Some(out)
    }

    /// A DMA write of the host bytes `[off, off + mem.len())` was uploaded whole: those bytes agree with VRAM now.
    pub(super) fn resync(&mut self, off: usize, mem: &[u8]) {
        if let Some(s) = self.shadow.as_deref_mut() {
            s[off..off + mem.len()].copy_from_slice(mem);
        }
    }
}

#[cfg(test)]
#[path = "vram_tiles_seam_model_tests.rs"]
mod tests;
