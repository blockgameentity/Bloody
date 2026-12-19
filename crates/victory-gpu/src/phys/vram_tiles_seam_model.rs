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

/// What the host file holds for a seam page while it is CPU-writable.
#[derive(Default)]
pub(super) struct SeamPage {
    shadow: Option<Box<[u8]>>,
}

impl SeamPage {
    pub(super) fn is_dirty(&self) -> bool {
        self.shadow.is_some()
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
    pub(super) fn deltas(&self, mem: &[u8]) -> Vec<(usize, usize)> {
        self.shadow.as_deref().map_or_else(Vec::new, |s| delta_ranges(s, mem))
    }

    /// The deltas reached VRAM: the page is clean until the CPU writes again.
    pub(super) fn synced(&mut self) {
        self.shadow = None;
    }

    /// VRAM bytes `vram` are about to be written into the host file whose bytes are `mem`: `None` when
    /// there is no delta (write `vram` as is), else the bytes to write, deltas kept. A page with no delta
    /// left is clean.
    pub(super) fn merge_readback(&mut self, vram: &[u8], mem: &[u8]) -> Option<Vec<u8>> {
        let shadow = self.shadow.as_deref()?;
        let deltas = delta_ranges(shadow, mem);
        if deltas.is_empty() {
            self.shadow = None;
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
