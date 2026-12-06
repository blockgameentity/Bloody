//! O4: AVX2 non-temporal streaming stores (`_mm256_stream_si256` + `_mm_sfence`)
//! for bulk `>= 64 KiB` streaming writes (staging ring & DirectStorage),
//! avoiding L1/L2/L3 cache pollution of simulation and render working sets.
//!
//! Default ON; `VICTORY_NT_STORES=0` opts out to plain `copy_from_slice`.

use std::sync::OnceLock;

/// Minimum transfer size (64 KiB) to use non-temporal streaming stores.
pub const NT_THRESHOLD: usize = 64 * 1024;

/// Whether O4 non-temporal streaming stores are enabled (default ON;
/// `VICTORY_NT_STORES=0` opts out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_NT_STORES").is_some_and(|v| v == "0"))
}

/// Copies `src` into `dst` (panics if lengths differ), using AVX2 non-temporal
/// streaming stores when `dst.len() >= 64 KiB` and AVX2 is available.
pub fn copy_non_temporal(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "copy_non_temporal length mismatch");
    if dst.len() < NT_THRESHOLD || !enabled() {
        dst.copy_from_slice(src);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime; `dst` and `src` are disjoint
            // Rust slices of identical length.
            unsafe { copy_avx2_nt(dst.as_mut_ptr(), src.as_ptr(), dst.len()) };
            return;
        }
    }
    dst.copy_from_slice(src);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2_nt(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    use std::arch::x86_64::{__m256i, _mm_sfence, _mm256_loadu_si256, _mm256_stream_si256};

    // Align `dst` to a 32-byte boundary for `_mm256_stream_si256`.
    let mis = (dst as usize) & 31;
    if mis != 0 {
        let head = (32 - mis).min(len);
        // SAFETY: `head <= len`, disjoint buffers.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        dst = unsafe { dst.add(head) };
        src = unsafe { src.add(head) };
        len -= head;
    }

    while len >= 128 {
        // SAFETY: `dst` is 32-byte aligned, `len >= 128`.
        unsafe {
            let v0 = _mm256_loadu_si256(src.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.add(32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(src.add(64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(src.add(96).cast::<__m256i>());
            _mm256_stream_si256(dst.cast::<__m256i>(), v0);
            _mm256_stream_si256(dst.add(32).cast::<__m256i>(), v1);
            _mm256_stream_si256(dst.add(64).cast::<__m256i>(), v2);
            _mm256_stream_si256(dst.add(96).cast::<__m256i>(), v3);
            dst = dst.add(128);
            src = src.add(128);
        }
        len -= 128;
    }

    while len >= 32 {
        // SAFETY: `dst` is 32-byte aligned, `len >= 32`.
        unsafe {
            let v = _mm256_loadu_si256(src.cast::<__m256i>());
            _mm256_stream_si256(dst.cast::<__m256i>(), v);
            dst = dst.add(32);
            src = src.add(32);
        }
        len -= 32;
    }

    if len > 0 {
        // SAFETY: remaining tail `< 32` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
    // Ensure non-temporal writes are globally visible before any GPU submit.
    _mm_sfence();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_temporal_copy_is_byte_exact_across_alignments() {
        for &len in &[128usize, 65_536, 131_077] {
            let src: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(31) ^ 0x5A) as u8).collect();
            let mut dst = vec![0u8; len + 17];
            // Test deliberately unaligned destination slice (+13 bytes).
            copy_non_temporal(&mut dst[13..13 + len], &src);
            assert_eq!(&dst[13..13 + len], src.as_slice(), "len={len}");
        }
    }
}
