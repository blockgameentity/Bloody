//! `VICTORY_REPLAY_DEVICE_LOCAL=1`: the captured title memory in VRAM the CPU
//! cannot map (`DEVICE_LOCAL`, not `HOST_VISIBLE`, so no BAR1 is charged)
//! instead of imported host pages, so a shader's buffer reads go to VRAM, not
//! over PCIe. A run imports the title's own pages; this switch measures what
//! that costs.
//!
//! Regions are packed into few 256 MiB heaps, each region at its own 64 KiB
//! aligned offset so its device addresses stay contiguous, and entered in the
//! import table under their host addresses as before, so every lookup
//! (`device_span`, `device_address_of`, relocation, the guard table) answers
//! the heap. The host copy stays (it is what relocation rewrites); after
//! relocation each region is uploaded through staging copies. The replay's
//! host views (restores, argument checks, digests) read a range back before
//! they hand it out and write back what they handed out before the next stream
//! (`Hosts::flush`).

use victory_vulkan::device_heap::DeviceHeap;

/// Heaps are made this large unless a region needs more.
const HEAP: u64 = 256 << 20;
/// Region alignment inside a heap.
const ALIGN: u64 = 64 << 10;

pub(super) fn enabled() -> bool {
    std::env::var_os("VICTORY_REPLAY_DEVICE_LOCAL").is_some_and(|v| v == "1")
}

/// Where each region went: `(heap index, offset in the heap)`, by region.
#[derive(Default)]
pub(crate) struct DeviceLocal {
    pub heaps: Vec<DeviceHeap>,
    used: Vec<u64>,
    sizes: Vec<u64>,
    pub at: Vec<(usize, u64)>,
    /// Host views handed out since the last flush: `(region, offset, len)`.
    dirty: Vec<(usize, u64, u64)>,
}

/// Packs `len` bytes into the heaps: an existing heap with room, else `None`
/// (make one). Answers `(heap, offset)`; pure, for the tests.
pub(super) fn pack(used: &mut [u64], sizes: &[u64], len: u64) -> Option<(usize, u64)> {
    for (i, u) in used.iter_mut().enumerate() {
        let off = u.div_ceil(ALIGN) * ALIGN;
        if off + len <= sizes[i] {
            *u = off + len;
            return Some((i, off));
        }
    }
    None
}

fn device() -> Result<&'static victory_vulkan::device::Device, String> {
    crate::record::shared().map(|s| s.device()).ok_or_else(|| "no Vulkan device".to_string())
}

impl DeviceLocal {
    /// Places a region of `len` bytes whose host copy is at `host`: makes a heap
    /// when none has room, enters the range in the import table, and answers
    /// `(buffer, offset in it, device address)`.
    pub(super) fn place(&mut self, device: &victory_vulkan::device::Device, host: u64, len: u64) -> Result<(u64, u64, u64), String> {
        let (heap, off) = match pack(&mut self.used, &self.sizes, len) {
            Some(p) => p,
            None => {
                let h = DeviceHeap::new(device, len.max(HEAP)).map_err(|e| format!("device-local replay memory: {e}"))?;
                self.sizes.push(h.placement().2);
                self.heaps.push(h);
                self.used.push(len);
                (self.heaps.len() - 1, 0)
            }
        };
        let (buffer, base, _) = self.heaps[heap].placement();
        crate::resource::hold_import_at(host, len, buffer, base + off, off);
        self.at.push((heap, off));
        Ok((buffer, off, base + off))
    }

    /// Uploads each region's (relocated) host bytes into its heap; answers the bytes.
    pub(super) fn fill(&self, mapped: &[(*mut u8, usize)]) -> Result<u64, String> {
        let device = device()?;
        let mut bytes = 0;
        for (i, &(src, len)) in mapped.iter().enumerate() {
            let (heap, off) = self.at[i];
            // SAFETY: `src` is this replay's own mapping of `len` bytes, not written meanwhile.
            let host = unsafe { std::slice::from_raw_parts(src, len) };
            self.heaps[heap].upload(device, off, host)?;
            bytes += len as u64;
        }
        Ok(bytes)
    }

    /// Reads `out.len()` bytes at `offset` of region `region` from VRAM into
    /// `out` and remembers the range for [`flush`](Self::flush).
    pub(crate) fn pull(&mut self, region: usize, offset: u64, out: &mut [u8]) {
        let (heap, off) = self.at[region];
        if let Err(e) = device().and_then(|d| self.heaps[heap].read(d, off + offset, out)) {
            tracing::warn!(region, offset, len = out.len(), "device-local replay memory: read back failed: {e}");
        }
        self.dirty.push((region, offset, out.len() as u64));
    }

    /// Writes every range handed out since the last flush back to VRAM, from
    /// the host copies at `hosts` (`(.., .., .., host pointer)` by region).
    pub(crate) fn flush(&mut self, hosts: &[(u64, u64, u64, usize)]) {
        let Ok(device) = device() else { return };
        for (region, offset, len) in merge(std::mem::take(&mut self.dirty)) {
            let (heap, off) = self.at[region];
            // SAFETY: the range was handed out of region `region`'s mapping, so it is inside it.
            let host = unsafe { std::slice::from_raw_parts((hosts[region].3 + offset as usize) as *const u8, len as usize) };
            if let Err(e) = self.heaps[heap].upload(device, off + offset, host) {
                tracing::warn!(region, offset, len, "device-local replay memory: write back failed: {e}");
            }
        }
    }
}

/// Sorts and joins overlapping or touching ranges of the same region.
pub(super) fn merge(mut v: Vec<(usize, u64, u64)>) -> Vec<(usize, u64, u64)> {
    v.sort_unstable();
    let mut out: Vec<(usize, u64, u64)> = Vec::with_capacity(v.len());
    for (r, o, l) in v {
        match out.last_mut() {
            Some(last) if last.0 == r && o <= last.1 + last.2 => last.2 = last.2.max(o + l - last.1),
            _ => out.push((r, o, l)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_pack_aligned_and_never_cross_a_heap() {
        let _serial = crate::test_serial::lock();
        let sizes = [HEAP, HEAP];
        let mut used = vec![0, 0];
        assert_eq!(pack(&mut used, &sizes, 100), Some((0, 0)));
        assert_eq!(pack(&mut used, &sizes, 100), Some((0, ALIGN)));
        assert_eq!(pack(&mut used, &sizes, HEAP - 2 * ALIGN), Some((0, 2 * ALIGN)));
        assert_eq!(pack(&mut used, &sizes, ALIGN), Some((1, 0)));
        let mut full = vec![HEAP];
        assert_eq!(pack(&mut full, &[HEAP], 1), None);
    }

    /// Many regions of mixed sizes: none overlaps another in its heap or leaves it, and a
    /// captured pointer anywhere in a region relocates to the same byte of that region's placement.
    #[test]
    fn packed_regions_relocate_pointers_into_their_own_bytes() {
        let _serial = crate::test_serial::lock();
        let base = |h: usize| 0x10_0000_0000u64 + h as u64 * 0x1_0000_0000;
        let (mut used, mut sizes, mut placed, mut all) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut captured = 0x2_0000_0000u64;
        for _ in 0..3000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let len = match seed % 10 { 0 => (seed >> 8) % (300 << 20) + 1, 1..=3 => (seed >> 8) % (4 << 20) + 1, _ => (seed >> 8) % 70_000 + 8 };
            let (h, off) = pack(&mut used, &sizes, len).unwrap_or_else(|| {
                sizes.push(len.max(HEAP));
                used.push(len);
                (sizes.len() - 1, 0)
            });
            assert_eq!(off % ALIGN, 0);
            assert!(off + len <= sizes[h], "region leaves its heap");
            placed.push((h, off, len));
            all.push((captured, len, base(h) + off));
            captured += len.div_ceil(4096) * 4096 + 4096 * (seed % 3);
        }
        let mut by_heap = placed.clone();
        by_heap.sort_unstable();
        for w in by_heap.windows(2) {
            assert!(w[0].0 != w[1].0 || w[0].1 + w[0].2 <= w[1].1, "regions overlap in a heap: {w:?}");
        }
        let moves = crate::framereplay::reloc::moved(all.clone());
        crate::framereplay::handoff::check_disjoint(&moves).unwrap();
        for &(old, len, new) in all.iter().step_by(7) {
            for at in [0, len / 2, len - 1] {
                let mut word = (old + at).to_le_bytes().to_vec();
                assert_eq!(crate::framereplay::reloc::words(&mut word, &moves), 1);
                assert_eq!(u64::from_le_bytes(word.try_into().unwrap()), new + at);
            }
        }
        assert!(sizes.len() < 3000 / 10, "regions are packed, not one heap each: {} heaps", sizes.len());
    }

    #[test]
    fn handed_out_ranges_merge_per_region() {
        let _serial = crate::test_serial::lock();
        let v = vec![(1, 100, 10), (0, 0, 8), (1, 105, 20), (1, 125, 5), (1, 200, 4), (0, 4, 2)];
        assert_eq!(merge(v), vec![(0, 0, 8), (1, 100, 30), (1, 200, 4)]);
    }
}
