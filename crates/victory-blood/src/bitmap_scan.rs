//! Safe Rust wrapper around `blood/kernels/bitmap_scan.blood` (AVX2 `u32x8` bitmap scan).

unsafe extern "C" {
    fn victory_blood_bitmap_scan_u32x8(
        words: *const u32,
        words_len: usize,
        out_idx: *mut u32,
        out_idx_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    fn victory_blood_bitmap_popcount_u32x8(words: *const u32, words_len: usize) -> u64;
    fn victory_blood_bitmap_nz_words_u32x8(
        words: *const u32,
        words_len: usize,
        out_words: *mut u32,
        out_words_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
}

/// Scans `words` using Blood AVX2 `u32x8` nonzero-word skipping and writes set bit indices
/// `(word_idx << 5) | bit` into `out_idx`. Returns `Some((popcount, emitted))` on completion,
/// or `None` on overflow / invalid buffer.
pub fn scan_indices(words: &[u32], out_idx: &mut [u32]) -> Option<(u64, usize)> {
    let mut meta = [0u64; 2];
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood.
    let rc = unsafe {
        victory_blood_bitmap_scan_u32x8(
            words.as_ptr(),
            words.len(),
            out_idx.as_mut_ptr(),
            out_idx.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    (rc == 0).then_some((meta[0], meta[1] as usize))
}

/// Computes total set-bit count of `words` via Blood AVX2 `u32x8`.
pub fn popcount(words: &[u32]) -> u64 {
    // SAFETY: live slice with matching length; kernel is 100%-safe signal-safe Blood.
    unsafe { victory_blood_bitmap_popcount_u32x8(words.as_ptr(), words.len()) }
}

/// Scans `words` using Blood AVX2 `u32x8` nonzero-word skipping and writes nonzero word indices
/// into `out_words`. Returns `Some((popcount, emitted))` on completion, or `None` on overflow.
pub fn scan_nz_words(words: &[u32], out_words: &mut [u32]) -> Option<(u64, usize)> {
    let mut meta = [0u64; 2];
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood.
    let rc = unsafe {
        victory_blood_bitmap_nz_words_u32x8(
            words.as_ptr(),
            words.len(),
            out_words.as_mut_ptr(),
            out_words.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    (rc == 0).then_some((meta[0], meta[1] as usize))
}
