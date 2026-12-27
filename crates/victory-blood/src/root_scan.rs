//! Safe wrapper of `blood/kernels/root_scan.blood`: which of 16 import ranges hold an address, four at a time.

unsafe extern "C" {
    fn victory_blood_root_scan_16(table: *const u64, table_len: usize, addr: u64) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_root_resolve_batch(
        table: *const u64,
        table_len: usize,
        addrs: *const u64,
        addrs_len: usize,
        out_dev: *mut u64,
        out_dev_len: usize,
        out_idx: *mut u32,
        out_idx_len: usize,
        valid: u32,
    ) -> u64;
}

/// Ranges a table holds.
pub const RANGES: usize = 16;

/// Whether this processor has what the Blood library is built for here (x86-64-v3).
pub fn supported() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
}

/// 16 starts, 16 exclusive ends, 16 wrapping `device - start`. All zero = holds nothing.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Table {
    words: [u64; 3 * RANGES],
}

impl Table {
    pub const EMPTY: Self = Self { words: [0; 3 * RANGES] };

    /// Entry `at` becomes `start..end`, which lies at `device`. A range that ends at or past 2^63 is not
    /// representable (the kernel reads signs) and becomes empty: a miss, never a wrong answer.
    #[inline]
    pub fn set(&mut self, at: usize, start: u64, end: u64, device: u64) {
        let (start, end) = if end >> 63 == 0 { (start, end) } else { (0, 0) };
        self.words[at] = start;
        self.words[RANGES + at] = end;
        self.words[2 * RANGES + at] = device.wrapping_sub(start);
    }

    /// The 48 words, for a matched kernel in another language.
    #[inline]
    pub fn words(&self) -> &[u64; 3 * RANGES] {
        &self.words
    }

    /// Bit `i` set = entry `i` holds `addr` (`start <= addr < end`).
    #[inline]
    pub fn holding(&self, addr: u64) -> u32 {
        // SAFETY: a live slice with its length; `u64` and Blood's `i64` have one layout.
        unsafe { victory_blood_root_scan_16(self.words.as_ptr(), self.words.len(), addr) }
    }

    /// Resolves `addrs` in order until one lies in no entry of `valid`; the count resolved. Each of those has its
    /// device address in `out_dev` and the lowest entry holding it in `out_idx`; the rest of both is untouched.
    ///
    /// # Panics
    /// If an output is shorter than `addrs`.
    #[inline]
    pub fn resolve(&self, valid: u32, addrs: &[u64], out_dev: &mut [u64], out_idx: &mut [u32]) -> usize {
        assert!(out_dev.len() >= addrs.len() && out_idx.len() >= addrs.len());
        // SAFETY: live slices with their lengths, the two outputs exclusive and apart from the inputs.
        unsafe {
            victory_blood_root_resolve_batch(
                self.words.as_ptr(),
                self.words.len(),
                addrs.as_ptr(),
                addrs.len(),
                out_dev.as_mut_ptr(),
                out_dev.len(),
                out_idx.as_mut_ptr(),
                out_idx.len(),
                valid,
            ) as usize
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, one entry at a time.
    fn slow(ranges: &[(u64, u64); RANGES], addr: u64) -> u32 {
        (0..RANGES).filter(|&i| ranges[i].0 <= addr && addr < ranges[i].1).fold(0, |m, i| m | 1 << i)
    }

    fn next(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    #[test]
    fn a_table_answers_as_the_definition_at_every_edge() {
        let mut x = 0x9e37_79b9_7f4a_7c15;
        for round in 0..2000u64 {
            let mut table = Table::EMPTY;
            let mut ranges = [(0, 0); RANGES];
            for (i, r) in ranges.iter_mut().enumerate().take((round % 17) as usize) {
                // Some touch or overlap, some are above 4 GiB with equal low halves.
                let start = (next(&mut x) % 40) * 0x1_0000 + ((next(&mut x) % 3) << 32);
                *r = (start, start + (next(&mut x) % 4) * 0x1_0000);
                table.set(i, r.0, r.1, start.wrapping_add(0xd100_0000_0000));
            }
            let mut addrs: Vec<u64> = vec![0, 1, u64::MAX, 1 << 63, (1 << 63) - 1, 0xf511_de00];
            for r in ranges {
                addrs.extend([r.0, r.0.wrapping_sub(1), r.1, r.1.wrapping_sub(1), r.0 | 1 << 63, r.0 + (1 << 32)]);
            }
            let valid = next(&mut x) as u32 & 0xffff;
            for &a in &addrs {
                let want = slow(&ranges, a);
                assert_eq!(table.holding(a), want, "{a:#x} {ranges:x?}");
                let (mut dev, mut idx) = ([7u64], [7u32]);
                let n = table.resolve(valid, &[a], &mut dev, &mut idx);
                assert_eq!(n == 1, want & valid != 0);
                if n == 1 {
                    assert_eq!((dev[0], idx[0]), (a + 0xd100_0000_0000, (want & valid).trailing_zeros()));
                } else {
                    assert_eq!((dev[0], idx[0]), (7, 7), "a miss writes nothing");
                }
            }
        }
    }

    #[test]
    fn a_batch_ends_at_its_first_miss() {
        let mut table = Table::EMPTY;
        for i in 0..RANGES as u64 {
            table.set(i as usize, 0x1000 * (i + 1), 0x1000 * (i + 2), 0x10 * i);
        }
        let mut addrs: Vec<u64> = (0..33).map(|i| 0x1000 + (i * 0x777) % 0x10000).collect();
        for miss in 0..=addrs.len() {
            let kept = addrs.get(miss).copied();
            if let Some(a) = addrs.get_mut(miss) {
                *a = 0x11000;
            }
            let (mut dev, mut idx) = ([u64::MAX; 33], [u32::MAX; 33]);
            assert_eq!(table.resolve(0xffff, &addrs, &mut dev, &mut idx), miss);
            for i in 0..33 {
                let entry = (addrs[i] >> 12) - 1;
                let want = if i < miss { (0x10 * entry + (addrs[i] & 0xfff), entry as u32) } else { (u64::MAX, u32::MAX) };
                assert_eq!((dev[i], idx[i]), want);
            }
            if let Some(a) = kept {
                addrs[miss] = a;
            }
        }
        assert_eq!(table.resolve(0xffff, &[], &mut [], &mut []), 0);
    }

    #[test]
    fn a_range_past_the_signed_half_is_a_miss() {
        let mut table = Table::EMPTY;
        table.set(3, 0x1000, u64::MAX, 0);
        assert_eq!(table.holding(0x2000), 0);
    }
}
