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

/// Whether the Blood AVX2 `u32x8` bitmap scanner is enabled (`VICTORY_BLOOD_BITMAP_SCAN=0` disables).
pub fn blood_scan_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_BLOOD_BITMAP_SCAN").is_none_or(|v| v != "0"))
}

/// Which granules of `windows` were marked in `words`.
/// Uses the 100%-safe Blood AVX2 `u32x8` nonzero-word scanner by default; set
/// `VICTORY_BLOOD_BITMAP_SCAN=0` to force the original Rust `HashMap`/`HashSet` path.
pub fn decode(words: &[u32], windows: &[Window]) -> Decoded {
    if blood_scan_enabled()
        && let Some(d) = decode_blood(words, windows)
    {
        return d;
    }
    decode_rust(words, windows)
}

/// Original Rust `HashMap`/`HashSet` reference implementation (also used when
/// `VICTORY_BLOOD_BITMAP_SCAN=0` or as fallback on oversized/wrapping inputs).
pub fn decode_rust(words: &[u32], windows: &[Window]) -> Decoded {
    let mut out = Decoded {
        set_bits: words.iter().map(|w| u64::from(w.count_ones())).sum(),
        ..Decoded::default()
    };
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

/// Fast path backed by `victory_blood::bitmap_scan::scan_nz_words` (`u32x8` AVX2 nonzero-word
/// skip + `popcount`/`tzcnt`, zero `HashMap`/`HashSet`). Returns `None` to fall back cleanly.
fn decode_blood(words: &[u32], windows: &[Window]) -> Option<Decoded> {
    if words.len() > u32::MAX as usize {
        return None;
    }
    let mut ranges: Vec<(u32, u32, u64, usize)> = Vec::with_capacity(windows.len() * 2);
    for (wi, w) in windows.iter().enumerate() {
        let first = w.device >> GRANULE_SHIFT;
        let last = (w.device + w.len.max(1) - 1) >> GRANULE_SHIFT;
        if last - first >= BITS {
            return None;
        }
        let r0 = index(first << GRANULE_SHIFT);
        let r1 = index(last << GRANULE_SHIFT);
        if r0 <= r1 {
            if (r1 as usize >> 5) >= words.len() {
                return None;
            }
            ranges.push((r0, r1, first, wi));
        } else {
            let hi = (BITS - 1) as u32;
            if (hi as usize >> 5) >= words.len() {
                return None;
            }
            let first_wrap = first + (BITS - u64::from(r0));
            ranges.push((r0, hi, first, wi));
            ranges.push((0, r1, first_wrap, wi));
        }
    }

    thread_local! {
        static NZ_SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    NZ_SCRATCH.with(|cell| {
        let mut nz = cell.borrow_mut();
        if nz.len() < words.len() {
            nz.resize(words.len(), 0);
        }
        let (set_bits, emitted) = if victory_blood::devmem_v2::enabled() {
            victory_blood::devmem_v2::bitmap_nz_words(words, &mut nz)?
        } else {
            victory_blood::bitmap_scan::scan_nz_words(words, &mut nz)?
        };
        let mut out = Decoded { set_bits, ..Default::default() };
        if ranges.is_empty() || emitted == 0 {
            if !ranges.is_empty() {
                ranges.sort_unstable_by_key(|r| (r.0, r.1));
                let cols = merged_collisions(&ranges);
                out.ambiguous = count_ambiguous(&ranges, &cols);
            }
            out.orphan_bits = set_bits;
            return Some(out);
        }
        ranges.sort_unstable_by_key(|r| (r.0, r.1));
        let cols = merged_collisions(&ranges);
        out.ambiguous = count_ambiguous(&ranges, &cols);

        let mut explained = 0u64;
        let mut ri = 0usize;
        let mut ci = 0usize;
        for &wi_u32 in &nz[..emitted] {
            let w_lo = wi_u32 << 5;
            let w_hi = w_lo | 31;
            while ri < ranges.len() && ranges[ri].1 < w_lo {
                ri += 1;
            }
            if ri >= ranges.len() {
                break;
            }
            if ranges[ri].0 > w_hi {
                continue;
            }
            let mut word = words[wi_u32 as usize];
            while word != 0 {
                let b = w_lo | word.trailing_zeros();
                word &= word - 1;
                while ri < ranges.len() && ranges[ri].1 < b {
                    ri += 1;
                }
                if ri >= ranges.len() {
                    break;
                }
                let r = ranges[ri];
                if b < r.0 {
                    continue;
                }
                while ci < cols.len() && cols[ci].1 < b {
                    ci += 1;
                }
                if ci < cols.len() && b >= cols[ci].0 {
                    continue;
                }
                let w = &windows[r.3];
                let g = r.2 + u64::from(b - r.0);
                explained += 1;
                let dev_lo = (g << GRANULE_SHIFT).max(w.device);
                let dev_hi = ((g + 1) << GRANULE_SHIFT).min(w.device + w.len);
                let va = w.va + (dev_lo - w.device);
                out.written.push((va, dev_hi - dev_lo));
            }
        }
        out.orphan_bits = out.set_bits.saturating_sub(explained);
        Some(out)
    })
}

/// Computes sorted, disjoint, merged `[lo, hi]` residue intervals owned by >= 2 window granules.
fn merged_collisions(sorted_ranges: &[(u32, u32, u64, usize)]) -> Vec<(u32, u32)> {
    let mut raw: Vec<(u32, u32)> = Vec::new();
    for i in 0..sorted_ranges.len() {
        let hi_i = sorted_ranges[i].1;
        for sr in &sorted_ranges[i + 1..] {
            let lo_j = sr.0;
            if lo_j > hi_i {
                break;
            }
            let hi = hi_i.min(sr.1);
            raw.push((lo_j, hi));
        }
    }
    if raw.is_empty() {
        return raw;
    }
    raw.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
    for (lo, hi) in raw {
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(hi);
            continue;
        }
        merged.push((lo, hi));
    }
    merged
}

/// Counts total window-granule hits falling in any merged collision interval.
fn count_ambiguous(sorted_ranges: &[(u32, u32, u64, usize)], cols: &[(u32, u32)]) -> u64 {
    if cols.is_empty() {
        return 0;
    }
    let mut total = 0u64;
    let mut ci_start = 0usize;
    for &(r0, r1, _, _) in sorted_ranges {
        while ci_start < cols.len() && cols[ci_start].1 < r0 {
            ci_start += 1;
        }
        let mut ci = ci_start;
        while ci < cols.len() && cols[ci].0 <= r1 {
            let lo = r0.max(cols[ci].0);
            let hi = r1.min(cols[ci].1);
            total += u64::from(hi - lo) + 1;
            ci += 1;
        }
    }
    total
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

    #[test]
    fn blood_and_rust_decode_match_on_collisions_wraps_and_orphans() {
        let mut w = vec![0u32; WORDS];
        // Normal window, wrapping window, 3-way colliding window, and orphan bits.
        let win_a = Window { va: 0x1_0000_0000, device: 0x1000_4000, len: 0x5_0000 };
        let win_b = Window {
            va: 0x2_0000_0000,
            device: ((BITS - 2) << GRANULE_SHIFT) + 0x2000,
            len: 5 << GRANULE_SHIFT,
        };
        let win_c = Window {
            va: 0x3_0000_0000,
            device: 0x1000_0000 + (BITS << GRANULE_SHIFT) + (2 << GRANULE_SHIFT),
            len: 2 << GRANULE_SHIFT,
        };
        let win_d = Window {
            va: 0x4_0000_0000,
            device: 0x1000_0000 + ((2 * BITS) << GRANULE_SHIFT) + (3 << GRANULE_SHIFT),
            len: 1 << GRANULE_SHIFT,
        };
        let windows = [win_a, win_b, win_c, win_d];
        for g in 0..8u64 {
            mark(&mut w, win_a.device + (g << GRANULE_SHIFT));
        }
        mark(&mut w, win_b.device);
        mark(&mut w, win_b.device + (4 << GRANULE_SHIFT));
        mark(&mut w, 0xdead_0000_0000);
        mark(&mut w, 0xbeef_0000_0000);

        let mut rust_d = decode_rust(&w, &windows);
        let mut blood_d = decode_blood(&w, &windows).expect("blood decode must handle valid inputs");
        rust_d.written.sort_unstable();
        blood_d.written.sort_unstable();
        assert_eq!(rust_d, blood_d);
    }

    #[test]
    fn blood_decode_handles_empty_words_and_tail_length() {
        let mut w = vec![0u32; 37]; // not a multiple of 32
        let win = Window { va: 0x1000_0000, device: 0, len: 64 << GRANULE_SHIFT };
        mark(&mut w, 0);
        mark(&mut w, 35 << GRANULE_SHIFT);
        let r = decode_rust(&w, &[win]);
        let b = decode_blood(&w, &[win]).unwrap();
        assert_eq!(r, b);

        let empty = vec![0u32; WORDS];
        let r0 = decode_rust(&empty, &[win]);
        let b0 = decode_blood(&empty, &[win]).unwrap();
        assert_eq!(r0, b0);
    }
}
