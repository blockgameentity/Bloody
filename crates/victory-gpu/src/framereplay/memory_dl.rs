//! `VICTORY_REPLAY_DEVICE_LOCAL=1`: the captured title memory in device-local
//! memory (resizable BAR: `DEVICE_LOCAL | HOST_VISIBLE`) instead of imported
//! host pages, so a shader's buffer reads go to VRAM, not over PCIe. A run
//! imports the title's own pages, which is what this switch measures the cost of.
//!
//! Regions are suballocated from few large heaps (a heap is one memory object,
//! and BAR1 is charged per object), each region at its own aligned offset so its
//! device addresses stay contiguous. The regions are entered in the import table
//! under their host addresses as before, so every lookup (`device_span`,
//! `device_address_of`, the guard table) answers the heap; after relocation the
//! bytes are copied in and the host pointers the replay reads and restores
//! through are moved to the heap, and the host copy's pages are given back.

use victory_vulkan::mirror::Mirror;

/// Heaps are made this large unless a region needs more.
const HEAP: u64 = 256 << 20;
/// Region alignment inside a heap.
const ALIGN: u64 = 64 << 10;

pub(super) fn enabled() -> bool {
    std::env::var_os("VICTORY_REPLAY_DEVICE_LOCAL").is_some_and(|v| v == "1")
}

/// Where each region went: `(heap index, offset in the heap)`.
#[derive(Default)]
pub(super) struct DeviceLocal {
    pub heaps: Vec<Mirror>,
    used: Vec<u64>,
    pub at: Vec<(usize, u64)>,
}

/// Packs `len` bytes into the heaps: an existing heap with room, else a new one.
/// Answers `(heap, offset)`; pure, for the tests.
pub(super) fn pack(used: &mut Vec<u64>, sizes: &[u64], len: u64) -> Option<(usize, u64)> {
    for (i, u) in used.iter_mut().enumerate() {
        let off = u.div_ceil(ALIGN) * ALIGN;
        if off + len <= sizes[i] {
            *u = off + len;
            return Some((i, off));
        }
    }
    None
}

impl DeviceLocal {
    /// Places a region of `len` bytes whose host copy is at `host`: makes a heap
    /// when none has room, enters the range in the import table, and answers
    /// `(buffer, offset in it, device address)`.
    pub(super) fn place(&mut self, device: &victory_vulkan::device::Device, host: u64, len: u64) -> Result<(u64, u64, u64), String> {
        let sizes: Vec<u64> = self.heaps.iter().map(|h| h.placement().size).collect();
        let (heap, off) = match pack(&mut self.used, &sizes, len) {
            Some(p) => p,
            None => {
                let m = Mirror::new(device, len.max(HEAP)).map_err(|e| format!("device-local replay memory: {e}"))?;
                self.heaps.push(m);
                self.used.push(len);
                (self.heaps.len() - 1, 0)
            }
        };
        let p = self.heaps[heap].placement();
        let device_address = p.device_address + off;
        crate::resource::hold_import_at(host, len, p.buffer, device_address, off);
        self.at.push((heap, off));
        Ok((p.buffer, off, device_address))
    }

    /// Copies each region's relocated host bytes into its heap, points the
    /// replay's host views at the heap and gives the host pages back.
    pub(super) fn fill(&self, mapped: &[(*mut u8, usize)], hosts: &mut [(u64, u64, u64, usize)]) -> u64 {
        let mut bytes = 0;
        for (i, &(src, len)) in mapped.iter().enumerate() {
            let (heap, off) = self.at[i];
            let dst = self.heaps[heap].placement().pointer + off as usize;
            // SAFETY: `src` is this replay's own mapping of `len` bytes; `dst` is
            // `len` bytes at `off` of a mapped heap `place` sized for it.
            unsafe { std::ptr::copy_nonoverlapping(src, dst as *mut u8, len) };
            hosts[i].3 = dst;
            #[cfg(target_os = "linux")]
            // SAFETY: the pages are ours; nothing reads them through `src` any more.
            unsafe {
                libc::madvise(src.cast(), len, libc::MADV_DONTNEED);
            }
            bytes += len as u64;
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_pack_aligned_and_never_cross_a_heap() {
        let sizes = [HEAP, HEAP];
        let mut used = vec![0, 0];
        assert_eq!(pack(&mut used, &sizes, 100), Some((0, 0)));
        assert_eq!(pack(&mut used, &sizes, 100), Some((0, ALIGN)));
        assert_eq!(pack(&mut used, &sizes, HEAP - 2 * ALIGN), Some((0, 2 * ALIGN)));
        assert_eq!(pack(&mut used, &sizes, ALIGN), Some((1, 0)));
        let mut full = vec![HEAP];
        assert_eq!(pack(&mut full, &[HEAP], 1), None);
    }
}
