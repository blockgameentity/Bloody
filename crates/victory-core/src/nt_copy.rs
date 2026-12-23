//! O4: AVX2 non-temporal streaming stores (`_mm256_stream_si256` + `_mm_sfence`)
//! for bulk `>= 64 KiB` streaming writes (staging ring & DirectStorage),
//! avoiding L1/L2/L3 cache pollution of simulation and render working sets,
//! plus AVX2 `MOVNTDQA` streaming loads (`_mm256_stream_load_si256`) for fast
//! sequential reads from uncached Write-Combining (WC) guest memory.
//!
//! Default ON; `VICTORY_NT_STORES=0` opts out to plain `copy_from_slice`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Minimum transfer size (64 KiB) to use non-temporal streaming stores.
pub const NT_THRESHOLD: usize = 64 * 1024;

/// Minimum transfer size (64 B) to use `MOVNTDQA` streaming loads from WC memory.
pub const WC_LOAD_THRESHOLD: usize = 64;

/// Whether O4 non-temporal streaming stores are enabled (default ON;
/// `VICTORY_NT_STORES=0` opts out).
#[inline]
pub fn enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => enabled_init(&STATE),
    }
}

#[cold]
fn enabled_init(state: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_NT_STORES").is_some_and(|v| v == "0");
    state.store(if on { 2 } else { 1 }, Relaxed);
    on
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

/// Copies `src` (expected to live in Write-Combining / uncached memory) into
/// cached `dst` (panics if lengths differ), using `x86_64` AVX2 `MOVNTDQA`
/// (`_mm256_stream_load_si256`) 32-byte burst loads when available, with a
/// portable scalar fallback on non-`x86_64` targets or CPUs without AVX2.
pub fn copy_from_wc(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "copy_from_wc length mismatch");
    if src.is_empty() {
        return;
    }
    // SAFETY: `dst` and `src` are disjoint valid Rust slices of length `src.len()`.
    unsafe { copy_from_wc_raw(dst.as_mut_ptr(), src.as_ptr(), src.len()) };
}

/// Streams `src` (WC / uncached memory) into a freshly allocated cached `Vec<u8>`
/// without zero-initializing the output buffer first.
pub fn copy_from_wc_to_vec(src: &[u8]) -> Vec<u8> {
    let len = src.len();
    let mut out = Vec::with_capacity(len);
    if len > 0 {
        // SAFETY: `out` has capacity `len`, `src` is valid for `len` bytes and
        // disjoint from the newly allocated heap buffer, and `copy_from_wc_raw`
        // initializes every byte in `0..len`.
        unsafe {
            copy_from_wc_raw(out.as_mut_ptr(), src.as_ptr(), len);
            out.set_len(len);
        }
    }
    out
}

/// Raw pointer entry point for [`copy_from_wc`].
///
/// # Safety
/// `src` must be valid for reads of `len` bytes, `dst` must be valid for writes
/// of `len` bytes, and the two ranges must not overlap.
pub unsafe fn copy_from_wc_raw(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if len >= WC_LOAD_THRESHOLD && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime; caller guarantees valid disjoint spans.
            unsafe { copy_avx2_wc(dst, src, len) };
            return;
        }
    }
    // SAFETY: caller guarantees valid disjoint spans.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2_wc(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256, _mm256_stream_load_si256};

    // Align `src` to a 32-byte boundary (required by `VMOVNTDQA` to avoid `#GP`).
    let mis = (src as usize) & 31;
    if mis != 0 {
        let head = (32 - mis).min(len);
        // SAFETY: `head <= len`, disjoint buffers.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        src = unsafe { src.add(head) };
        dst = unsafe { dst.add(head) };
        len -= head;
    }

    while len >= 128 {
        // SAFETY: `src` is 32-byte aligned, `len >= 128`.
        unsafe {
            let v0 = _mm256_stream_load_si256(src.cast::<__m256i>());
            let v1 = _mm256_stream_load_si256(src.add(32).cast::<__m256i>());
            let v2 = _mm256_stream_load_si256(src.add(64).cast::<__m256i>());
            let v3 = _mm256_stream_load_si256(src.add(96).cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(dst.add(64).cast::<__m256i>(), v2);
            _mm256_storeu_si256(dst.add(96).cast::<__m256i>(), v3);
            src = src.add(128);
            dst = dst.add(128);
        }
        len -= 128;
    }

    while len >= 32 {
        // SAFETY: `src` is 32-byte aligned, `len >= 32`.
        unsafe {
            let v = _mm256_stream_load_si256(src.cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v);
            src = src.add(32);
            dst = dst.add(32);
        }
        len -= 32;
    }

    if len > 0 {
        // SAFETY: remaining tail `< 32` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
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

    #[test]
    fn wc_streaming_load_copy_is_byte_exact_across_alignments_and_lengths() {
        let backing: Vec<u8> = (0..131_200usize)
            .map(|i| (i.wrapping_mul(73) ^ (i >> 5) ^ 0xA5) as u8)
            .collect();
        let lengths = [
            0usize, 1, 7, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 255, 256, 4099, 65_537,
            131_072,
        ];
        for &src_off in &[0usize, 1, 7, 15, 16, 31, 32] {
            for &dst_off in &[0usize, 3, 13, 31, 32] {
                for &len in &lengths {
                    let src = &backing[src_off..src_off + len];
                    let mut dst_buf = vec![0xCCu8; dst_off + len + 19];
                    copy_from_wc(&mut dst_buf[dst_off..dst_off + len], src);
                    assert_eq!(
                        &dst_buf[dst_off..dst_off + len],
                        src,
                        "src_off={src_off} dst_off={dst_off} len={len}"
                    );
                    assert!(dst_buf[..dst_off].iter().all(|&b| b == 0xCC));
                    assert!(dst_buf[dst_off + len..].iter().all(|&b| b == 0xCC));
                }
            }
        }
        // Also verify `copy_from_wc_to_vec` for empty, small, unaligned, and large inputs.
        for &(off, len) in &[(0, 0), (5, 17), (19, 128), (3, 65_541)] {
            let src = &backing[off..off + len];
            assert_eq!(copy_from_wc_to_vec(src), src);
        }
    }
}
