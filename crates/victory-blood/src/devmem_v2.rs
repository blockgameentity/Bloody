//! Safe Rust wrappers for `blood/kernels/devmem_v2.blood` (W11-06).
//!
//! Zero-trap, 100%-safe AVX2 Blood kernels using Patch #14 `u32x8.movemask`
//! (`vmovmskps`), `u8x32.movemask` (`vpmovmskb`), and `u64x4`.
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_DEVMEM_V2=0|off|false` disables.

use std::sync::OnceLock;

unsafe extern "C" {
    fn victory_blood_devmem_v2_anchor() -> u64;
    fn victory_blood_dm2_bitmap_nz_words(
        words: *const u32,
        words_len: usize,
        out_words: *mut u32,
        out_words_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    fn victory_blood_dm2_bitmap_scan_bits(
        words: *const u32,
        words_len: usize,
        out_idx: *mut u32,
        out_idx_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    fn victory_blood_dm2_bitmap_popcount(words: *const u32, words_len: usize) -> u64;
    fn victory_blood_dm2_readable_end_in_one(
        ranges: *const u64,
        ranges_len: usize,
        va: u64,
        end: u64,
    ) -> u64;
    fn victory_blood_dm2_readable_end_in_batch(
        ranges: *const u64,
        ranges_len: usize,
        vas: *const u64,
        vas_len: usize,
        ends: *const u64,
        ends_len: usize,
        out_ends: *mut u64,
        out_ends_len: usize,
    ) -> u32;
    fn victory_blood_dm2_cap_spans_one(
        spans: *const u64,
        spans_len: usize,
        start: u64,
        end: u64,
    ) -> u64;
    fn victory_blood_dm2_cap_spans_batch(
        spans: *const u64,
        spans_len: usize,
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        out_ends: *mut u64,
        out_ends_len: usize,
    ) -> u32;
    fn victory_blood_dm2_gap_in_spans(
        spans: *const u64,
        spans_len: usize,
        address: u64,
        lo: u64,
        hi: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u32;
    fn victory_blood_dm2_spans_union(
        a: *const u64,
        a_len: usize,
        b: *const u64,
        b_len: usize,
        out: *mut u64,
        out_len: usize,
    ) -> u64;
    fn victory_blood_dm2_zero_blocks(
        vram: *const u8,
        vram_len: usize,
        block: u64,
        out_is_zero: *mut u8,
        out_is_zero_len: usize,
    ) -> u64;
    fn victory_blood_dm2_seam_delta_ranges(
        shadow: *const u8,
        shadow_len: usize,
        mem: *const u8,
        mem_len: usize,
        out_starts: *mut u64,
        out_starts_len: usize,
        out_ends: *mut u64,
        out_ends_len: usize,
    ) -> u64;
    fn victory_blood_dm2_pack_state_transitions(
        prev_state: *const u8,
        prev_state_len: usize,
        next_state: *const u8,
        next_state_len: usize,
        out_idx: *mut u32,
        out_idx_len: usize,
    ) -> u64;
    fn victory_blood_dm2_granule_pages_coalesce(
        vas: *const u64,
        vas_len: usize,
        out_spans: *mut u64,
        out_spans_len: usize,
    ) -> u64;
}

const _: () = {
    assert!(std::mem::size_of::<(u64, u64)>() == 16);
    assert!(std::mem::offset_of!((u64, u64), 0) == 0);
    assert!(std::mem::offset_of!((u64, u64), 1) == 8);
};

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `devmem_v2.blood`.
#[inline]
pub fn supported() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Parses `VICTORY_BLOOD_DEVMEM_V2`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `devmem_v2` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_DEVMEM_V2").ok().as_deref());
        if on {
            let _ = anchor();
        }
        on
    })
}

/// Anchor symbol proving `devmem_v2.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_devmem_v2_anchor() }
}

/// Nonzero-word bitmap scanner using Patch #14 `u32x8.movemask` (`vmovmskps`).
/// Returns `Some((total_popcount, emitted_count))` on complete scan, else `None`.
#[inline]
pub fn bitmap_nz_words(words: &[u32], out_words: &mut [u32]) -> Option<(u64, usize)> {
    let mut meta = [0u64; 2];
    // SAFETY: live disjoint slices with their lengths; `meta` is stack-local.
    let status = unsafe {
        victory_blood_dm2_bitmap_nz_words(
            words.as_ptr(),
            words.len(),
            out_words.as_mut_ptr(),
            out_words.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    (status == 0).then_some((meta[0], meta[1] as usize))
}

/// Set-bit bitmap scanner using Patch #14 `u32x8.movemask` (`vmovmskps`).
/// Returns `Some((total_popcount, emitted_count))` on complete scan, else `None`.
#[inline]
pub fn bitmap_scan_bits(words: &[u32], out_idx: &mut [u32]) -> Option<(u64, usize)> {
    let mut meta = [0u64; 2];
    // SAFETY: live disjoint slices with their lengths; `meta` is stack-local.
    let status = unsafe {
        victory_blood_dm2_bitmap_scan_bits(
            words.as_ptr(),
            words.len(),
            out_idx.as_mut_ptr(),
            out_idx.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    (status == 0).then_some((meta[0], meta[1] as usize))
}

/// Zero-skipping AVX2 bitmap popcount using Patch #14 `u32x8.movemask` (`vmovmskps`).
#[inline]
pub fn bitmap_popcount(words: &[u32]) -> u64 {
    // SAFETY: live slice with its length.
    unsafe { victory_blood_dm2_bitmap_popcount(words.as_ptr(), words.len()) }
}

/// Single-query `readable_end_in` over sorted `(start, len)` pairs.
#[inline]
pub fn readable_end_in_one(ranges: &[(u64, u64)], va: u64, end: u64) -> u64 {
    // SAFETY: `(u64, u64)` has verified layout identical to `[u64; 2]`.
    unsafe {
        victory_blood_dm2_readable_end_in_one(
            ranges.as_ptr().cast::<u64>(),
            ranges.len() * 2,
            va,
            end,
        )
    }
}

/// 4-way interleaved batch `readable_end_in` over sorted `(start, len)` pairs.
#[inline]
pub fn readable_end_in_batch(
    ranges: &[(u64, u64)],
    vas: &[u64],
    ends: &[u64],
    out_ends: &mut [u64],
) -> bool {
    // SAFETY: live disjoint slices with verified `(u64, u64)` layout.
    unsafe {
        victory_blood_dm2_readable_end_in_batch(
            ranges.as_ptr().cast::<u64>(),
            ranges.len() * 2,
            vas.as_ptr(),
            vas.len(),
            ends.as_ptr(),
            ends.len(),
            out_ends.as_mut_ptr(),
            out_ends.len(),
        ) == 1
    }
}

/// Single-query `PROT_NONE` span cap over sorted disjoint `[lo, hi)` spans.
#[inline]
pub fn cap_spans_one(spans: &[(u64, u64)], start: u64, end: u64) -> u64 {
    // SAFETY: `(u64, u64)` has verified layout identical to `[u64; 2]`.
    unsafe {
        victory_blood_dm2_cap_spans_one(
            spans.as_ptr().cast::<u64>(),
            spans.len() * 2,
            start,
            end,
        )
    }
}

/// 4-way interleaved batch `PROT_NONE` span cap over sorted disjoint `[lo, hi)` spans.
#[inline]
pub fn cap_spans_batch(
    spans: &[(u64, u64)],
    starts: &[u64],
    ends: &[u64],
    out_ends: &mut [u64],
) -> bool {
    // SAFETY: live disjoint slices with verified `(u64, u64)` layout.
    unsafe {
        victory_blood_dm2_cap_spans_batch(
            spans.as_ptr().cast::<u64>(),
            spans.len() * 2,
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            out_ends.as_mut_ptr(),
            out_ends.len(),
        ) == 1
    }
}

/// Fast-edge + branchless binary search gap lookup over sorted disjoint `[lo, hi)` spans.
#[inline]
pub fn gap_in_spans(spans: &[(u64, u64)], address: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    let mut out = [0u64; 2];
    // SAFETY: live slice with verified `(u64, u64)` layout; `out` is stack-local.
    let found = unsafe {
        victory_blood_dm2_gap_in_spans(
            spans.as_ptr().cast::<u64>(),
            spans.len() * 2,
            address,
            lo,
            hi,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (found == 1).then_some((out[0], out[1]))
}

/// Galloping binary-search + 2x-unrolled AVX2 `u64x4` merged union of two sorted, merged
/// disjoint `[lo, hi)` interval lists into `out` (`out.len() >= a.len() + b.len()`).
#[inline]
pub fn spans_union(a: &[(u64, u64)], b: &[(u64, u64)], out: &mut [(u64, u64)]) -> Option<usize> {
    // SAFETY: live disjoint slices with verified `(u64, u64)` layout.
    let n = unsafe {
        victory_blood_dm2_spans_union(
            a.as_ptr().cast::<u64>(),
            a.len() * 2,
            b.as_ptr().cast::<u64>(),
            b.len() * 2,
            out.as_mut_ptr().cast::<u64>(),
            out.len() * 2,
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// All-zero block scan using 4x-unrolled `u8x32.movemask` (`vpmovmskb`).
#[inline]
pub fn zero_blocks(vram: &[u8], block: usize, out_is_zero: &mut [u8]) -> Option<usize> {
    // SAFETY: live disjoint slices with their lengths.
    let n = unsafe {
        victory_blood_dm2_zero_blocks(
            vram.as_ptr(),
            vram.len(),
            block as u64,
            out_is_zero.as_mut_ptr(),
            out_is_zero.len(),
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// Exact `(start, end)` byte diff ranges using 64 B/iter `u8x32.movemask` (`vpmovmskb`).
#[inline]
pub fn seam_delta_ranges(
    shadow: &[u8],
    mem: &[u8],
    out_starts: &mut [u64],
    out_ends: &mut [u64],
) -> Option<usize> {
    // SAFETY: live disjoint slices with their lengths.
    let n = unsafe {
        victory_blood_dm2_seam_delta_ranges(
            shadow.as_ptr(),
            shadow.len(),
            mem.as_ptr(),
            mem.len(),
            out_starts.as_mut_ptr(),
            out_starts.len(),
            out_ends.as_mut_ptr(),
            out_ends.len(),
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// Bulk page state diff collector using 64 B/iter `u8x32.movemask` (`vpmovmskb`).
/// Emits indices where `prev_state[i] != next_state[i]`.
#[inline]
pub fn pack_state_transitions(
    prev_state: &[u8],
    next_state: &[u8],
    out_idx: &mut [u32],
) -> Option<usize> {
    // SAFETY: live disjoint slices with their lengths.
    let n = unsafe {
        victory_blood_dm2_pack_state_transitions(
            prev_state.as_ptr(),
            prev_state.len(),
            next_state.as_ptr(),
            next_state.len(),
            out_idx.as_mut_ptr(),
            out_idx.len(),
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// Coalesces sorted 64 KiB-aligned page addresses (duplicates allowed) into `[lo, hi)` spans.
#[inline]
pub fn granule_pages_coalesce(vas: &[u64], out_spans: &mut [(u64, u64)]) -> Option<usize> {
    // SAFETY: live disjoint slices with verified `(u64, u64)` layout.
    let n = unsafe {
        victory_blood_dm2_granule_pages_coalesce(
            vas.as_ptr(),
            vas.len(),
            out_spans.as_mut_ptr().cast::<u64>(),
            out_spans.len() * 2,
        )
    };
    (n != u64::MAX).then_some(n as usize)
}
