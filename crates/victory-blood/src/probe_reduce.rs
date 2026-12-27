//! Safe wrapper of `blood/kernels/probe_reduce.blood`: where a signature with wildcards stands in an image.

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_sig_scan(
        data: *const u8,
        data_len: usize,
        bytes: *const u8,
        bytes_len: usize,
        mask: *const u8,
        mask_len: usize,
        len: u64,
        a: u64,
        b: u64,
        from: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u64;
}

pub use crate::root_scan::supported;

/// Matches one call of the kernel can answer; more take another call.
const BATCH: usize = 64;

/// A signature laid out for the kernel, without the wildcards at its two ends.
#[derive(Clone, Debug)]
pub struct Needle {
    /// The bytes and their mask (0xff = must match), zeros behind them up to a multiple of 32.
    bytes: Vec<u8>,
    mask: Vec<u8>,
    len: usize,
    /// Wildcards cut off the front: a match stands this many bytes before where the kernel finds it.
    lead: usize,
}

impl Needle {
    /// `None` for a pattern of wildcards alone, which stands everywhere.
    pub fn new(pattern: &[Option<u8>]) -> Option<Needle> {
        let lead = pattern.iter().position(Option::is_some)?;
        let end = pattern.iter().rposition(Option::is_some)? + 1;
        let core = &pattern[lead..end];
        let room = core.len().next_multiple_of(32);
        let (mut bytes, mut mask) = (vec![0; room], vec![0; room]);
        for (at, byte) in core.iter().enumerate() {
            if let Some(byte) = byte {
                (bytes[at], mask[at]) = (*byte, 0xff);
            }
        }
        Some(Needle { bytes, mask, len: core.len(), lead })
    }

    /// The two fixed bytes that are rarest in a sample of `data`, by their place. Twice the same for a needle with one.
    pub fn anchors(&self, data: &[u8]) -> (usize, usize) {
        /// Up to 64 pieces of 1 KiB, spread over the image as its sections differ; 1/64 of a small one.
        const PIECES: usize = 64;
        let piece_len = (data.len() / (64 * PIECES)).clamp(16, 1024);
        let mut seen = [0u32; 256];
        let step = (data.len() / PIECES).max(piece_len);
        for piece in data.chunks(step) {
            for byte in piece.iter().take(piece_len) {
                seen[usize::from(*byte)] += 1;
            }
        }
        let mut fixed: Vec<usize> = (0..self.len).filter(|&at| self.mask[at] != 0).collect();
        fixed.sort_by_key(|&at| seen[usize::from(self.bytes[at])]);
        let first = fixed[0];
        // Two places of one byte say less than two different bytes, unless there is only one.
        let second = fixed[1..].iter().find(|&&at| self.bytes[at] != self.bytes[first]).or(fixed.get(1));
        (first, second.copied().unwrap_or(first))
    }

    /// Every offset of `data` the signature stands at, rising, by Blood. Wildcards at its end may lie past the
    /// end of `data`, those at its front may not lie before it.
    ///
    /// # Panics
    /// Where the processor is not [`supported`].
    pub fn find_all(&self, data: &[u8]) -> Vec<usize> {
        self.find_all_by(data, self.anchors(data))
    }

    /// [`Needle::find_all`] by the [`Needle::anchors`] of a larger range that `data` is a part of.
    ///
    /// # Panics
    /// Where the processor is not [`supported`].
    pub fn find_all_by(&self, data: &[u8], anchors: (usize, usize)) -> Vec<usize> {
        assert!(supported(), "the Blood library needs AVX2");
        self.find_with(data, anchors, |from, out| {
            // SAFETY: live slices with their lengths, `out` exclusive; the kernel checks the rest itself.
            unsafe {
                victory_blood_sig_scan(
                    data.as_ptr(),
                    data.len(),
                    self.bytes.as_ptr(),
                    self.bytes.len(),
                    self.mask.as_ptr(),
                    self.mask.len(),
                    self.len as u64,
                    anchors.0 as u64,
                    anchors.1 as u64,
                    from as u64,
                    out.as_mut_ptr(),
                    out.len(),
                ) as usize
            }
        })
    }

    /// The same walk in Rust without a line of `unsafe` in the loop, to measure Blood against. Same anchors, same groups.
    pub fn find_all_rust(&self, data: &[u8]) -> Vec<usize> {
        assert!(supported(), "this walk needs AVX2");
        let anchors = self.anchors(data);
        self.find_with(data, anchors, |from, out| {
            // SAFETY: AVX2 is there.
            unsafe { matched::scan(data, &self.bytes, &self.mask, self.len, anchors, from, out) }
        })
    }

    fn find_with(&self, data: &[u8], anchors: (usize, usize), mut scan: impl FnMut(usize, &mut [u64]) -> usize) -> Vec<usize> {
        debug_assert!(anchors.0 < self.len && anchors.1 < self.len);
        let mut found = Vec::new();
        let mut out = [0u64; BATCH];
        // The wildcards in front have to lie in `data` too.
        let mut from = self.lead;
        while from < data.len() {
            let n = scan(from, &mut out);
            found.extend(out[..n].iter().map(|&at| at as usize - self.lead));
            if n < BATCH {
                break;
            }
            from = out[BATCH - 1] as usize + 1;
        }
        found
    }
}

mod matched {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8,
    };
    use std::simd::Simd;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(bytes: &[u8; 128], at: usize) -> __m256i {
        Simd::<u8, 32>::from_slice(&bytes[at..at + 32]).into()
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn verify(data: &[u8], bytes: &[u8], mask: &[u8]) -> bool {
        let mut at = 0;
        while at < bytes.len() {
            if let Some(d) = data.get(at..at + 32) {
                let got = Simd::<u8, 32>::from_slice(d) & Simd::from_slice(&mask[at..at + 32]);
                if got != Simd::from_slice(&bytes[at..at + 32]) {
                    return false;
                }
                at += 32;
            } else {
                // Past the end of `data` only the padding is left: the caller has checked the length.
                return data[at..].iter().zip(&mask[at..]).zip(&bytes[at..]).all(|((d, m), b)| d & m == *b);
            }
        }
        true
    }

    #[target_feature(enable = "avx2")]
    pub fn scan(
        data: &[u8],
        bytes: &[u8],
        mask: &[u8],
        len: usize,
        (a, b): (usize, usize),
        from: usize,
        out: &mut [u64],
    ) -> usize {
        if data.len() < from + len {
            return 0;
        }
        let n = data.len() - len - from + 1;
        let (da, db) = (&data[from + a..][..n], &data[from + b..][..n]);
        let (va, vb) = (_mm256_set1_epi8(bytes[a] as i8), _mm256_set1_epi8(bytes[b] as i8));
        let (b0, m0) = (Simd::<u8, 32>::from_slice(&bytes[..32]), Simd::<u8, 32>::from_slice(&mask[..32]));
        let mut found = 0;
        let (blocks_a, tail) = da.as_chunks::<128>();
        let (blocks_b, _) = db.as_chunks::<128>();
        let hits = |wa: &[u8; 128], wb: &[u8; 128]| {
            [0, 32, 64, 96].map(|at| _mm256_and_si256(_mm256_cmpeq_epi8(load(wa, at), va), _mm256_cmpeq_epi8(load(wb, at), vb)))
        };
        let mut block = 0;
        // The common case by itself, as in the kernel.
        while let Some(skip) = blocks_a[block..].iter().zip(&blocks_b[block..]).position(|(wa, wb)| {
            let h = hits(wa, wb);
            _mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(h[0], h[1]), _mm256_or_si256(h[2], h[3]))) != 0
        }) {
            block += skip;
            let bits = hits(&blocks_a[block], &blocks_b[block]).map(|h| u64::from(_mm256_movemask_epi8(h) as u32));
            for (group, mut left) in [bits[0] | bits[1] << 32, bits[2] | bits[3] << 32].into_iter().enumerate() {
                while left != 0 {
                    let at = from + block * 128 + group * 64 + left.trailing_zeros() as usize;
                    let maybe = data.get(at..at + 32).is_none_or(|d| Simd::from_slice(d) & m0 == b0);
                    if maybe && verify(&data[at..], bytes, mask) {
                        out[found] = at as u64;
                        found += 1;
                        if found == out.len() {
                            return found;
                        }
                    }
                    left &= left - 1;
                }
            }
            block += 1;
        }
        let done = from + n - tail.len();
        for (at, byte) in tail.iter().enumerate() {
            if *byte == bytes[a] && verify(&data[done + at..], bytes, mask) {
                out[found] = (done + at) as u64;
                found += 1;
                if found == out.len() {
                    return found;
                }
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a signature means, byte by byte.
    fn naive(pattern: &[Option<u8>], data: &[u8]) -> Vec<usize> {
        (0..data.len())
            .filter(|&at| {
                pattern.iter().enumerate().all(|(i, p)| p.is_none_or(|p| data.get(at + i) == Some(&p)))
            })
            .collect()
    }

    fn rng(state: &mut u64) -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 20) as usize
    }

    #[test]
    /// Few letters, so that matches, near misses, groups and full answers are all common; every length at every edge.
    fn both_walks_find_what_a_byte_by_byte_look_finds() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut matches = 0;
        for round in 0..6000 {
            let letters = 1 + rng(&mut s) % 5;
            let data: Vec<u8> = (0..rng(&mut s) % 700).map(|_| (rng(&mut s) % letters) as u8).collect();
            let len = 1 + rng(&mut s) % if round % 3 == 0 { 100 } else { 9 };
            let mut pattern: Vec<Option<u8>> = (0..len).map(|_| Some((rng(&mut s) % letters) as u8)).collect();
            if data.len() > len && round % 2 == 0 {
                let at = rng(&mut s) % (data.len() - len + 1);
                pattern = data[at..at + len].iter().map(|b| Some(*b)).collect();
            }
            for p in &mut pattern {
                if rng(&mut s) % 3 == 0 {
                    *p = None;
                }
            }
            let Some(needle) = Needle::new(&pattern) else { continue };
            let want = naive(&pattern, &data);
            matches += want.len();
            assert_eq!(needle.find_all(&data), want, "Blood, {pattern:?} in {data:?}");
            assert_eq!(needle.find_all_rust(&data), want, "Rust, {pattern:?} in {data:?}");
        }
        assert!(matches > 100_000, "{matches}");
    }

    #[test]
    fn a_pattern_of_wildcards_is_no_needle() {
        assert!(Needle::new(&[None; 5]).is_none());
        assert!(Needle::new(&[]).is_none());
    }

    #[test]
    fn the_anchors_are_the_rarest_bytes() {
        let mut data = vec![0u8; 200_000];
        data[..1000].fill(7);
        data[..10].fill(9);
        let needle = Needle::new(&[Some(0), None, Some(7), Some(0), Some(9)]).expect("a needle");
        assert_eq!(needle.anchors(&data), (4, 2));
        assert_eq!(Needle::new(&[None, Some(3)]).expect("a needle").anchors(&data), (0, 0));
    }
}
