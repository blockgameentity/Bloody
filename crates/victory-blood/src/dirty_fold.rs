//! Safe wrapper of `blood/kernels/dirty_fold.blood`: written pages to granules, granule starts to ranges.

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dirty_fold(
        va: u64,
        first: u64,
        views: *const u64,
        views_len: usize,
        hits: *const u64,
        hits_len: usize,
        words: *mut u64,
        words_len: usize,
        out: *mut u64,
        out_len: usize,
    ) -> u64;
    fn victory_blood_granule_merge(starts: *const u64, starts_len: usize, out: *mut u64, out_len: usize) -> u64;
}

/// The granules `hits` (`[view, start, end]`) touch, ascending, into `out`; the count. `words` must be zero, a bit a
/// granule from `first` on. `None` when a granule lies outside `words` or `out` is too short.
#[inline]
pub fn fold(va: u64, first: u64, views: &[[u64; 2]], hits: &[[u64; 3]], words: &mut [u64], out: &mut [u64]) -> Option<usize> {
    let (views, hits) = (views.as_flattened(), hits.as_flattened());
    // SAFETY: live slices with their lengths, the two outputs exclusive and apart from the inputs.
    let n = unsafe {
        victory_blood_dirty_fold(
            va,
            first,
            views.as_ptr(),
            views.len(),
            hits.as_ptr(),
            hits.len(),
            words.as_mut_ptr(),
            words.len(),
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// Whether this processor has what the Blood library is built for here (x86-64-v3: AVX2 + BMI1/2 + LZCNT).
pub fn supported() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
}

/// Sorted granule starts as `[start, len]` ranges into `out` (at least as long); the count.
#[inline]
pub fn merge(starts: &[u64], out: &mut [[u64; 2]]) -> Option<usize> {
    let out = out.as_flattened_mut();
    // SAFETY: as above.
    let n = unsafe { victory_blood_granule_merge(starts.as_ptr(), starts.len(), out.as_mut_ptr(), out.len()) };
    (n != u64::MAX).then_some(n as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 64 << 10;

    #[test]
    fn fold_empty_unsorted_multiword_and_bounds() {
        assert!(supported());
        let va = 0x1_2340_0000u64;
        let first = va / G;
        let views = [[va, 256 * G], [0x9_0000_0000, 256 * G]];
        let mut words = vec![0u64; 4];
        let mut out = vec![0u64; 256];
        // Empty hits.
        assert_eq!(fold(va, first, &views, &[], &mut words, &mut out), Some(0));
        // Unsorted across views, multi-word span (touches memset path), out-of-range view, clamped hit, empty hit.
        let hits = [
            [1, 0x9_0000_0000 + 2 * G, 0x9_0000_0000 + 200 * G], // granules 2..200 (spans words 0..3 -> memset!)
            [0, va + 250 * G, va + 300 * G],                     // clamped to 250..256
            [0, va, va + 4096],                                  // granule 0
            [0, va + G, va + G],                                 // empty
            [9, va, va + G],                                     // bad view
        ];
        let n = fold(va, first, &views, &hits, &mut words, &mut out).unwrap();
        let mut want = vec![first];
        want.extend(first + 2..first + 200);
        want.extend(first + 250..first + 256);
        assert_eq!(&out[..n], &want[..]);
        // Output too short returns None.
        words.fill(0);
        let mut short = vec![0u64; 4];
        assert_eq!(fold(va, first, &views, &hits, &mut words, &mut short), None);
        // Word array too short returns None.
        let mut tiny_words = vec![0u64; 1];
        assert_eq!(fold(va, first, &views, &hits, &mut tiny_words, &mut out), None);
    }

    #[test]
    fn fold_remainder_hits_len_not_multiple_of_3() {
        // Test empty and single-element via raw FFI (hits_len = 0, 1, 2).
        let va = 0x1_0000_0000u64;
        let views = [va, 4 * G];
        let hits = [0u64, va, va + G];
        let mut words = [0u64; 1];
        let mut out = [0u64; 4];
        for hlen in 0..3 {
            // SAFETY: live slices, lengths capped by array lengths.
            let n = unsafe {
                victory_blood_dirty_fold(
                    va,
                    va / G,
                    views.as_ptr(),
                    views.len(),
                    hits.as_ptr(),
                    hlen,
                    words.as_mut_ptr(),
                    words.len(),
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            assert_eq!(n, 0);
        }
    }

    #[test]
    fn merge_edge_cases_and_simd_boundaries() {
        let mut out = vec![[0u64; 2]; 32];
        assert_eq!(merge(&[], &mut out), Some(0));
        // Short output returns None.
        assert_eq!(merge(&[G, 2 * G], &mut out[..1]), None);
        // Exact lengths 1..=12 with runs and duplicates, matching scalar merge.
        for len in 1..=12usize {
            let mut s = Vec::new();
            for i in 0..len {
                s.push(i as u64 * G);
            }
            let n = merge(&s, &mut out).unwrap();
            assert_eq!(&out[..n], &[[0, len as u64 * G]]);
        }
        // Duplicates right before a 4-granule run, plus scattered tail.
        let s = [0, 0, G, 2 * G, 3 * G, 4 * G, 10 * G, 10 * G, 11 * G, 20 * G];
        let n = merge(&s, &mut out).unwrap();
        assert_eq!(&out[..n], &[[0, 5 * G], [10 * G, 2 * G], [20 * G, G]]);
        // Exact cap (cap == 2 * n) with all disjoint granules.
        let disjoint = [0, 2 * G, 4 * G, 6 * G, 8 * G, 10 * G];
        let mut exact = vec![[0u64; 2]; disjoint.len()];
        let n = merge(&disjoint, &mut exact).unwrap();
        assert_eq!(n, disjoint.len());
        assert_eq!(exact[5], [10 * G, G]);
    }
}
