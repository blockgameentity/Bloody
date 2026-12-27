//! Safe Rust wrapper around `blood/kernels/rgba_scan.blood` (AVX2 RGBA8 pixel summary scanner).

/// Aggregated RGBA8 pixel statistics returned by [`summarize_rgba8`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rgba8Summary {
    pub sum: [u64; 4],
    pub non_zero_px: u64,
    pub alpha_px: u64,
    pub min: [u8; 4],
    pub max: [u8; 4],
    pub min_luma: f32,
    pub max_luma: f32,
}

unsafe extern "C" {
    fn victory_blood_rgba8_summary(
        rgba: *const u8,
        rgba_len: usize,
        out_u64: *mut u64,
        out_u64_len: usize,
        out_u8: *mut u8,
        out_u8_len: usize,
        out_f32: *mut f32,
        out_f32_len: usize,
    ) -> u32;
}

/// Whether this CPU supports AVX2 (required by the Blood `u8x32`/`u32x8`/`f32x8` kernel).
pub fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Summarizes `rgba` (`rgba.len() / 4` RGBA8 pixels) using the 100%-safe Blood AVX2 kernel.
///
/// Caller must ensure [`supported()`] is true (otherwise behavior is undefined on CPUs without AVX2).
pub fn summarize_rgba8(rgba: &[u8]) -> Rgba8Summary {
    let mut out_u64 = [0u64; 6];
    let mut out_u8 = [0u8; 8];
    let mut out_f32 = [0f32; 2];
    // SAFETY: live slices with matching lengths; kernel is 100%-safe signal-safe Blood with
    // trusted_abi and upfront output-length validation.
    let rc = unsafe {
        victory_blood_rgba8_summary(
            rgba.as_ptr(),
            rgba.len(),
            out_u64.as_mut_ptr(),
            out_u64.len(),
            out_u8.as_mut_ptr(),
            out_u8.len(),
            out_f32.as_mut_ptr(),
            out_f32.len(),
        )
    };
    debug_assert_eq!(rc, 0);
    Rgba8Summary {
        sum: [out_u64[0], out_u64[1], out_u64[2], out_u64[3]],
        non_zero_px: out_u64[4],
        alpha_px: out_u64[5],
        min: [out_u8[0], out_u8[1], out_u8[2], out_u8[3]],
        max: [out_u8[4], out_u8[5], out_u8[6], out_u8[7]],
        min_luma: out_f32[0],
        max_luma: out_f32[1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_rgba8(rgba: &[u8]) -> Rgba8Summary {
        let mut chunks = rgba.chunks_exact(4);
        let Some(first) = chunks.next() else {
            return Rgba8Summary::default();
        };
        let luma_of = |px: &[u8]| -> f32 {
            (0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2]))
                / 255.0
        };
        let mut min = [first[0], first[1], first[2], first[3]];
        let mut max = min;
        let first_luma = luma_of(first);
        let mut min_luma = first_luma;
        let mut max_luma = first_luma;
        let mut non_zero_px = u64::from((first[0] | first[1] | first[2]) != 0);
        let mut sum = [first[0], first[1], first[2], first[3]].map(u64::from);
        let mut alpha_px = u64::from(first[3] != 0);
        for px in chunks {
            for c in 0..4 {
                min[c] = min[c].min(px[c]);
                max[c] = max[c].max(px[c]);
                sum[c] += u64::from(px[c]);
            }
            alpha_px += u64::from(px[3] != 0);
            if (px[0] | px[1] | px[2]) != 0 {
                non_zero_px += 1;
            }
            let l = luma_of(px);
            min_luma = min_luma.min(l);
            max_luma = max_luma.max(l);
        }
        Rgba8Summary {
            sum,
            non_zero_px,
            alpha_px,
            min,
            max,
            min_luma,
            max_luma,
        }
    }

    fn make_random_rgba(px: usize, seed: u64) -> Vec<u8> {
        let mut out = vec![0u8; px * 4];
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15u64;
        for chunk in out.chunks_exact_mut(4) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            chunk.copy_from_slice(&(x as u32).to_le_bytes());
        }
        out
    }

    fn assert_eq_summary(got: Rgba8Summary, want: Rgba8Summary, label: &str) {
        assert_eq!(got.sum, want.sum, "sum mismatch: {label}");
        assert_eq!(got.non_zero_px, want.non_zero_px, "non_zero_px mismatch: {label}");
        assert_eq!(got.alpha_px, want.alpha_px, "alpha_px mismatch: {label}");
        assert_eq!(got.min, want.min, "min mismatch: {label}");
        assert_eq!(got.max, want.max, "max mismatch: {label}");
        assert_eq!(
            got.min_luma.to_bits(),
            want.min_luma.to_bits(),
            "min_luma bits mismatch: {label} (got={}, want={})",
            got.min_luma,
            want.min_luma
        );
        assert_eq!(
            got.max_luma.to_bits(),
            want.max_luma.to_bits(),
            "max_luma bits mismatch: {label} (got={}, want={})",
            got.max_luma,
            want.max_luma
        );
    }

    #[test]
    fn parity_edges_and_tails() {
        if !supported() {
            return;
        }
        // Empty and sub-pixel buffers (0..3 bytes).
        for n in 0..4 {
            let buf = vec![123u8; n];
            assert_eq_summary(summarize_rgba8(&buf), reference_rgba8(&buf), &format!("bytes={n}"));
        }
        // Every pixel count 1..=33, with and without trailing partial bytes (1..3).
        for px in 1..=33 {
            let mut buf = make_random_rgba(px, px as u64 * 17 + 3);
            assert_eq_summary(summarize_rgba8(&buf), reference_rgba8(&buf), &format!("px={px}"));
            buf.extend_from_slice(&[0xff, 0xaa]);
            assert_eq_summary(
                summarize_rgba8(&buf),
                reference_rgba8(&buf),
                &format!("px={px}+2B"),
            );
        }
        // All zero & all 0xff & opaque black.
        for (label, val) in [
            ("all_zero_17", [0u8, 0, 0, 0]),
            ("all_ff_17", [255, 255, 255, 255]),
            ("opaque_black_17", [0, 0, 0, 255]),
            ("alpha_zero_white_17", [255, 255, 255, 0]),
        ] {
            let buf: Vec<u8> = val.into_iter().cycle().take(17 * 4).collect();
            assert_eq_summary(summarize_rgba8(&buf), reference_rgba8(&buf), label);
        }
    }

    #[test]
    fn parity_batch_boundary_and_edge_luma() {
        if !supported() {
            return;
        }
        // Cross the 512 KiB (131,072 px) u32x8 batch flush boundary.
        for px in [131_071usize, 131_072, 131_073, 131_080, 262_145] {
            let buf = make_random_rgba(px, px as u64 ^ 0xdead_beef);
            assert_eq_summary(summarize_rgba8(&buf), reference_rgba8(&buf), &format!("px={px}"));
        }
        // Single-channel extremes and near-tie luma values across SIMD and tail positions.
        let singles = [
            [0u8, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [255, 0, 0, 128],
            [0, 255, 0, 128],
            [0, 0, 255, 128],
            [254, 255, 255, 255],
            [255, 254, 255, 255],
            [255, 255, 254, 255],
            [255, 255, 255, 255],
        ];
        let mut buf = Vec::new();
        for p in singles {
            buf.extend_from_slice(&p);
        }
        assert_eq_summary(summarize_rgba8(&buf), reference_rgba8(&buf), "edge_luma");
    }
}
