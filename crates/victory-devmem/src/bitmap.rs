//! The GPU-side write bitmap contract (census of bindless UAVs).
//!
//! A guarded store or atomic sets bit `(device_addr >> 16) & (BITS - 1)` with
//! one relaxed `OpAtomicOr` (emitter: `victory-spirv-emit` `devmem_mark.rs`,
//! `VICTORY_DEVMEM_BITMAP=1`). The bitmap's device address is the `u64` at byte
//! [`HEADER_BITMAP_AT`] of the pointer-guard header (0 = none: no mark). The host
//! keeps two bitmaps and flips the header's pointer once a second, reads the one
//! the GPU just left, and decodes it against its own import windows with
//! [`decode`]. Hashing by `addr >> 16` modulo [`BITS`] is exact while no two
//! imported granules share a residue: [`decode`] reports the collisions, which
//! the host treats as "ambiguous, do not place".
//!
//! If the guard is replaced (sparse window: constant offset; descriptor heap),
//! keep this contract and call the same mark with the final device address, or
//! change [`index`] and [`decode`] together: they are the only two places that
//! know the mapping.

/// log2 of the bit count: 2^22 bits = 512 KiB per bitmap, 256 GiB of granules before wrap.
pub const BITS_LOG2: u32 = 22;
pub const BITS: u64 = 1 << BITS_LOG2;
pub const WORDS: usize = (BITS / 32) as usize;
pub const BYTES: usize = WORDS * 4;
/// Byte offset of the bitmap's `u64` device address in the guard header.
pub const HEADER_BITMAP_AT: u32 = 16;
pub const GRANULE_SHIFT: u32 = 16;

/// The bit a device address marks (what the shader computes).
pub fn index(device_addr: u64) -> u32 {
    ((device_addr >> GRANULE_SHIFT) & (BITS - 1)) as u32
}

/// Reference of the shader's mark, for tests and for a CPU-side emulator.
pub fn mark(words: &mut [u32], device_addr: u64) {
    let i = index(device_addr);
    words[(i >> 5) as usize] |= 1 << (i & 31);
}

/// One import window: title VA, device address of its first byte, length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub va: u64,
    pub device: u64,
    pub len: u64,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Decoded {
    /// Title VA ranges (granule aligned in device space) whose bit was set.
    pub written: Vec<(u64, u64)>,
    /// Granules of the windows whose bit is shared with another window's granule.
    pub ambiguous: u64,
    pub set_bits: u64,
    /// Set bits no window explains (stores to memory outside the imports, or after a retire).
    pub orphan_bits: u64,
}

/// Which granules of `windows` were marked in `words`.
pub fn decode(words: &[u32], windows: &[Window]) -> Decoded {
    let mut out = Decoded::default();
    out.set_bits = words.iter().map(|w| u64::from(w.count_ones())).sum();
    let mut owners: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut explained = 0u64;
    let mut seen = std::collections::HashSet::new();
    for w in windows {
        let first = w.device >> GRANULE_SHIFT;
        let last = (w.device + w.len.max(1) - 1) >> GRANULE_SHIFT;
        for g in first..=last {
            *owners.entry(index(g << GRANULE_SHIFT)).or_insert(0) += 1;
        }
    }
    for w in windows {
        let first = w.device >> GRANULE_SHIFT;
        let last = (w.device + w.len.max(1) - 1) >> GRANULE_SHIFT;
        for g in first..=last {
            let i = index(g << GRANULE_SHIFT);
            let set = words[(i >> 5) as usize] >> (i & 31) & 1 == 1;
            if owners[&i] > 1 {
                out.ambiguous += 1;
                continue;
            }
            if set {
                if seen.insert(i) {
                    explained += 1;
                }
                // the window's byte range inside this device granule
                let dev_lo = (g << GRANULE_SHIFT).max(w.device);
                let dev_hi = ((g + 1) << GRANULE_SHIFT).min(w.device + w.len);
                let va = w.va + (dev_lo - w.device);
                out.written.push((va, dev_hi - dev_lo));
            }
        }
    }
    out.orphan_bits = out.set_bits.saturating_sub(explained);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_then_decode_finds_the_window_bytes() {
        let mut w = vec![0u32; WORDS];
        let win = Window { va: 0x2_0000_0000, device: 0x7f00_0010_0000, len: 5 << 16 };
        mark(&mut w, win.device + (2 << 16) + 123);
        mark(&mut w, win.device + (2 << 16) + 9000); // same granule twice
        let d = decode(&w, &[win]);
        assert_eq!(d.written, vec![(win.va + (2 << 16), 1 << 16)]);
        assert_eq!((d.set_bits, d.orphan_bits, d.ambiguous), (1, 0, 0));
    }

    #[test]
    fn unaligned_window_edges_are_cut() {
        let mut w = vec![0u32; WORDS];
        let win = Window { va: 0x1000_0000, device: 0x5000_8000, len: 0x10000 }; // starts mid-granule
        mark(&mut w, win.device); // granule 0x5000
        mark(&mut w, win.device + 0xffff); // granule 0x5001
        let d = decode(&w, &[win]);
        assert_eq!(d.written, vec![(0x1000_0000, 0x8000), (0x1000_8000, 0x8000)]);
    }

    #[test]
    fn collisions_are_reported_not_guessed() {
        let mut w = vec![0u32; WORDS];
        let a = Window { va: 0x1000_0000, device: 0x4000_0000, len: 1 << 16 };
        let b = Window { va: 0x9000_0000, device: 0x4000_0000 + (BITS << 16), len: 1 << 16 };
        mark(&mut w, a.device);
        let d = decode(&w, &[a, b]);
        assert_eq!(d.ambiguous, 2);
        assert!(d.written.is_empty());
    }

    #[test]
    fn bits_nobody_owns_are_orphans() {
        let mut w = vec![0u32; WORDS];
        mark(&mut w, 0xdead_0000_0000);
        let d = decode(&w, &[Window { va: 0, device: 0x1000_0000, len: 1 << 16 }]);
        assert_eq!((d.orphan_bits, d.set_bits), (1, 1));
    }

    #[test]
    fn index_wraps_at_bits() {
        assert_eq!(index(0), index(BITS << GRANULE_SHIFT));
        assert_eq!(index(1 << 16), 1);
    }
}
