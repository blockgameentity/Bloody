//! Safe Rust wrappers for `blood/kernels/rgba_scan_v2.blood` (W13-05).
//!
//! Zero-trap, 100%-safe Blood AVX2 + Patch #16 (`vpsadbw`/`vpavgb`) + Patch #13 (`vpmovmskb`)
//! and Patch #14 (`vmovmskps`) RGBA8 texture inspection & summary scanner kernels.
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_RGBA_SCAN_V2=0|off|false` disables.

use std::sync::OnceLock;

pub use crate::rgba_scan::Rgba8Summary;

/// Bitmask flags returned by [`classify_rgba8`].
pub const CLASS_RGB_ALL_ZERO: u32 = 1;
pub const CLASS_ALL_SAME: u32 = 2;
pub const CLASS_ALPHA_ALL_ZERO: u32 = 4;
pub const CLASS_ALPHA_ALL_255: u32 = 8;
pub const CLASS_ALL_BYTES_ZERO: u32 = 16;

/// Result of [`diff_sad_and_bounds`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rgba8DiffSadBounds {
    pub diff_px: u64,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
    pub sad_total: u64,
    pub max_diff: [u8; 4],
}

/// Result of [`scan_vs_color`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rgba8ColorScan {
    pub non_common_px: u32,
    pub bbox: Option<[u32; 4]>,
    pub channel_min: [u8; 4],
    pub channel_max: [u8; 4],
}

unsafe extern "C" {
    fn victory_blood_rgba_scan_v2_anchor() -> u64;
    fn victory_blood_rs2_summarize_rgba8(
        rgba: *const u8,
        rgba_len: usize,
        out_u64: *mut u64,
        out_u64_len: usize,
        out_u8: *mut u8,
        out_u8_len: usize,
        out_f32: *mut f32,
        out_f32_len: usize,
    ) -> u32;
    fn victory_blood_rs2_sad_rgba8(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
    ) -> u64;
    fn victory_blood_rs2_sad_channels_rgba8(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
        out_u64: *mut u64,
        out_u64_len: usize,
    ) -> u32;
    fn victory_blood_rs2_avg_u8_blend(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_rs2_downsample_2x2_avg(
        src: *const u8,
        src_len: usize,
        width: u32,
        height: u32,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_rs2_classify_rgba8(rgba: *const u8, rgba_len: usize) -> u32;
    fn victory_blood_rs2_diff_sad_and_bounds(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
        width: u32,
        height: u32,
        out_u64: *mut u64,
        out_u64_len: usize,
    ) -> u32;
    fn victory_blood_rs2_scan_vs_color(
        rgba: *const u8,
        rgba_len: usize,
        width: u32,
        height: u32,
        common: u32,
        out_u32: *mut u32,
        out_u32_len: usize,
    ) -> u32;
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `rgba_scan_v2.blood`.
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

/// Parses `VICTORY_BLOOD_RGBA_SCAN_V2`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `rgba_scan_v2` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_RGBA_SCAN_V2").ok().as_deref());
        if on {
            let _ = anchor();
        }
        on
    })
}

/// Anchor symbol proving `rgba_scan_v2.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no side effects.
    unsafe { victory_blood_rgba_scan_v2_anchor() }
}

/// Summarizes `rgba` (`rgba.len() / 4` RGBA8 pixels) using lazy run-length skipping
/// (`vptest`/`vpsadbw`) and Patch #14 `vmovmskps` nonzero/alpha masks.
#[inline]
pub fn summarize_rgba8(rgba: &[u8]) -> Rgba8Summary {
    let mut out_u64 = [0u64; 6];
    let mut out_u8 = [0u8; 8];
    let mut out_f32 = [0f32; 2];
    // SAFETY: live slices with matching lengths; kernel validates output lengths upfront.
    let rc = unsafe {
        victory_blood_rs2_summarize_rgba8(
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

/// Total L1 byte distance `sum |a[i] - b[i]|` over `min(a.len(), b.len())` bytes via `vpsadbw`.
#[inline]
pub fn sad_rgba8(a: &[u8], b: &[u8]) -> u64 {
    let n = a.len().min(b.len());
    // SAFETY: live slices truncated to `n`.
    unsafe { victory_blood_rs2_sad_rgba8(a.as_ptr(), n, b.as_ptr(), n) }
}

/// Per-channel L1 absolute differences `[sad_r, sad_g, sad_b, sad_a]` over `min(a.len(), b.len()) & !3` bytes.
#[inline]
pub fn sad_channels_rgba8(a: &[u8], b: &[u8]) -> [u64; 4] {
    let n = a.len().min(b.len());
    let mut out = [0u64; 4];
    // SAFETY: live slices with matching lengths.
    let rc = unsafe {
        victory_blood_rs2_sad_channels_rgba8(
            a.as_ptr(),
            n,
            b.as_ptr(),
            n,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    debug_assert_eq!(rc, 0);
    out
}

/// Unsigned rounding midpoint `((a[i] + b[i] + 1) >> 1)` via Patch #16 `vpavgb`.
#[inline]
pub fn avg_u8_blend(a: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
    let n = a.len().min(b.len()).min(dst.len());
    // SAFETY: live disjoint output slice truncated to `n`.
    unsafe {
        victory_blood_rs2_avg_u8_blend(a.as_ptr(), n, b.as_ptr(), n, dst.as_mut_ptr(), n) as usize
    }
}

/// 2x2 RGBA8 box downsample using `vpavgb` (`avg_u8(avg_u8(p00, p10), avg_u8(p01, p11))`).
/// Returns output pixel count written (`(width / 2) * (height / 2)`), or `0` if buffers are short.
#[inline]
pub fn downsample_2x2_avg(src: &[u8], width: u32, height: u32, dst: &mut [u8]) -> usize {
    // SAFETY: live disjoint slices; kernel validates `src`/`dst` lengths against `(width, height)`.
    unsafe {
        victory_blood_rs2_downsample_2x2_avg(
            src.as_ptr(),
            src.len(),
            width,
            height,
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}

/// Fast early-exit RGBA8 texture classifier returning `CLASS_*` bitmask flags.
#[inline]
pub fn classify_rgba8(rgba: &[u8]) -> u32 {
    // SAFETY: live slice.
    unsafe { victory_blood_rs2_classify_rgba8(rgba.as_ptr(), rgba.len()) }
}

/// Single-pass RGBA8 diff counter, tight dirty bounding box, per-channel max diff, and L1 SAD.
/// Returns `None` if either slice is shorter than `width * height * 4`.
#[inline]
pub fn diff_sad_and_bounds(
    a: &[u8],
    b: &[u8],
    width: u32,
    height: u32,
) -> Option<Rgba8DiffSadBounds> {
    let mut out = [0u64; 7];
    // SAFETY: live slices with exact lengths; kernel validates dimensions against lengths.
    let rc = unsafe {
        victory_blood_rs2_diff_sad_and_bounds(
            a.as_ptr(),
            a.len(),
            b.as_ptr(),
            b.len(),
            width,
            height,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    if rc != 0 {
        return None;
    }
    let packed = out[6] as u32;
    Some(Rgba8DiffSadBounds {
        diff_px: out[0],
        min_x: out[1] as u32,
        min_y: out[2] as u32,
        max_x: out[3] as u32,
        max_y: out[4] as u32,
        sad_total: out[5],
        max_diff: packed.to_le_bytes(),
    })
}

/// Scans RGBA8 pixels relative to `common` (matching `victory_harness::picture_stats::PixelStats::scan`).
/// Returns `None` if `rgba` is shorter than `width * height * 4`.
#[inline]
pub fn scan_vs_color(
    rgba: &[u8],
    width: u32,
    height: u32,
    common: [u8; 4],
) -> Option<Rgba8ColorScan> {
    let mut out = [0u32; 7];
    let c = u32::from_le_bytes(common);
    // SAFETY: live slice; kernel validates dimensions against length.
    let rc = unsafe {
        victory_blood_rs2_scan_vs_color(
            rgba.as_ptr(),
            rgba.len(),
            width,
            height,
            c,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    if rc != 0 {
        return None;
    }
    let non_common_px = out[0];
    Some(Rgba8ColorScan {
        non_common_px,
        bbox: (non_common_px > 0).then_some([out[1], out[2], out[3], out[4]]),
        channel_min: out[5].to_le_bytes(),
        channel_max: out[6].to_le_bytes(),
    })
}
