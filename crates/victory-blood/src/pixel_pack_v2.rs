//! Safe Rust wrappers for `blood/kernels/pixel_pack_v2.blood` (W12-03).
//!
//! Zero-trap, 100%-safe Blood AVX2 + Patch #15 (`vpackuswb`/`vpackusdw`/`vpblendvb`/`vblendvps`)
//! kernels for pixel packing, HDR/F16/F32 conversion, alpha blend, and framebuffer diff scans.
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_PIXEL_PACK_V2=0|off|false` disables.

use std::sync::OnceLock;

/// Result of [`rgba8_diff_count_and_bounds`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rgba8DiffBounds {
    pub diff_px: u32,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
    pub max_diff: [u8; 4],
}

/// Float anomaly counts returned by [`f16_to_rgba8_srgb_with_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloatAnomalies {
    pub nan_px: u64,
    pub inf_px: u64,
    pub neg_px: u64,
}

unsafe extern "C" {
    fn victory_blood_pixel_pack_v2_anchor() -> u64;
    fn victory_blood_ppv2_f32_to_rgba8_pack(
        src: *const f32,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_ppv2_rgba8_to_f32_unpack(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_ppv2_f16_to_rgba8_linear(
        src: *const u16,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_ppv2_f16_to_rgba8_srgb(
        src: *const u16,
        src_len: usize,
        lut: *const u8,
        lut_len: usize,
        dst: *mut u8,
        dst_len: usize,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u64;
    fn victory_blood_ppv2_f32_to_f16_pack(
        src: *const f32,
        src_len: usize,
        dst: *mut u16,
        dst_len: usize,
        sanitize: u32,
    ) -> u64;
    fn victory_blood_ppv2_rgba16_to_rgba8_pack(
        src: *const u16,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_ppv2_hdr10_a2b10g10r10_pack(
        src: *const f32,
        src_len: usize,
        dst: *mut u32,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_ppv2_rgba8_diff_count_and_bounds(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
        width: u32,
        height: u32,
        out_u32: *mut u32,
        out_u32_len: usize,
    ) -> u32;
    fn victory_blood_ppv2_rgba8_blend_over(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `pixel_pack_v2.blood`.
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

/// Parses `VICTORY_BLOOD_PIXEL_PACK_V2`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `pixel_pack_v2` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_PIXEL_PACK_V2").ok().as_deref());
        if on {
            let _ = anchor();
        }
        on
    })
}

/// Anchor symbol proving `pixel_pack_v2.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no side effects.
    unsafe { victory_blood_pixel_pack_v2_anchor() }
}

/// Converts `min(src.len(), dst.len())` `f32` channels to clamped 8-bit UNORM
/// (`((v * 255.0).clamp(0.0, 255.0) + 0.5) as u8`, `NaN -> 0`, `+Inf -> 255`).
#[inline]
pub fn f32_to_rgba8_pack(src: &[f32], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: live disjoint slices truncated to `n`; kernel validates lengths upfront.
    unsafe { victory_blood_ppv2_f32_to_rgba8_pack(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize }
}

/// Converts `min(src.len(), dst.len())` 8-bit UNORM bytes to `f32` (`b as f32 / 255.0`).
#[inline]
pub fn rgba8_to_f32_unpack(src: &[u8], dst: &mut [f32]) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: live disjoint slices truncated to `n`.
    unsafe { victory_blood_ppv2_rgba8_to_f32_unpack(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize }
}

/// Converts `min(src.len(), dst.len())` IEEE binary16 values (`u16` bits) to linear UNORM8
/// (`if v.is_finite() { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 }`).
#[inline]
pub fn f16_to_rgba8_linear(src: &[u16], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: live disjoint slices truncated to `n`.
    unsafe {
        victory_blood_ppv2_f16_to_rgba8_linear(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize
    }
}

/// Converts RGBA16F (`src` = `4 * px` `u16` bits) to RGBA8 using a 4096-entry sRGB LUT on RGB
/// and linear quantization on A (matching `readback::float_rgba`).
/// Returns `(pixels_written, FloatAnomalies)`.
#[inline]
pub fn f16_to_rgba8_srgb_with_stats(
    src: &[u16],
    lut: &[u8; 4096],
    dst: &mut [u8],
) -> (usize, FloatAnomalies) {
    let n = (src.len().min(dst.len())) & !3usize;
    let mut stats = [0u64; 3];
    // SAFETY: live disjoint slices truncated to `n`; `lut` has 4096 bytes; `stats` has 3 `u64`s.
    let px = unsafe {
        victory_blood_ppv2_f16_to_rgba8_srgb(
            src.as_ptr(),
            n,
            lut.as_ptr(),
            lut.len(),
            dst.as_mut_ptr(),
            n,
            stats.as_mut_ptr(),
            stats.len(),
        ) as usize
    };
    (
        px,
        FloatAnomalies {
            nan_px: stats[0],
            inf_px: stats[1],
            neg_px: stats[2],
        },
    )
}

/// Converts RGBA16F (`src` = `4 * px` `u16` bits) to RGBA8 using a 4096-entry sRGB LUT on RGB
/// and linear quantization on A without tracking anomaly counts.
#[inline]
pub fn f16_to_rgba8_srgb(src: &[u16], lut: &[u8; 4096], dst: &mut [u8]) -> usize {
    let n = (src.len().min(dst.len())) & !3usize;
    // SAFETY: live disjoint slices; empty `out_stats` disables stats tracking in Blood.
    unsafe {
        victory_blood_ppv2_f16_to_rgba8_srgb(
            src.as_ptr(),
            n,
            lut.as_ptr(),
            lut.len(),
            dst.as_mut_ptr(),
            n,
            std::ptr::null_mut(),
            0,
        ) as usize
    }
}

/// Converts `min(src.len(), dst.len())` `f32` values to IEEE binary16 (`u16` bits).
/// When `sanitize` is `true`, non-finite lanes are zeroed and finite values clamped to `[0, 65504]`.
#[inline]
pub fn f32_to_f16_pack(src: &[f32], dst: &mut [u16], sanitize: bool) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: live disjoint slices truncated to `n`.
    unsafe {
        victory_blood_ppv2_f32_to_f16_pack(
            src.as_ptr(),
            n,
            dst.as_mut_ptr(),
            n,
            u32::from(sanitize),
        ) as usize
    }
}

/// Converts `min(src.len(), dst.len())` `R16G16B16A16_UNORM` channels (`u16`) to UNORM8 (`u8`)
/// using exact rounding `((v * 255 + 32895) >> 16)`.
#[inline]
pub fn rgba16_to_rgba8_pack(src: &[u16], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: live disjoint slices truncated to `n`.
    unsafe {
        victory_blood_ppv2_rgba16_to_rgba8_pack(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize
    }
}

/// Packs `min(src.len() / 4, dst.len())` RGBA32F pixels into `A2B10G10R10_UNORM_PACK32`.
/// Non-finite channels encode as `0`; finite channels clamp to `[0.0, 1.0]`.
#[inline]
pub fn hdr10_a2b10g10r10_pack(src: &[f32], dst: &mut [u32]) -> usize {
    let n = (src.len() / 4).min(dst.len());
    // SAFETY: live disjoint slices; `src` holds `n * 4` floats, `dst` holds `n` words.
    unsafe {
        victory_blood_ppv2_hdr10_a2b10g10r10_pack(
            src.as_ptr(),
            n * 4,
            dst.as_mut_ptr(),
            n,
        ) as usize
    }
}

/// Compares two RGBA8 framebuffers of size `width * height` pixels and returns the differing
/// pixel count, tight dirty bounding box, and per-channel max absolute difference.
/// Returns `None` if either slice is shorter than `width * height * 4`.
#[inline]
pub fn rgba8_diff_count_and_bounds(
    a: &[u8],
    b: &[u8],
    width: u32,
    height: u32,
) -> Option<Rgba8DiffBounds> {
    let mut out = [0u32; 9];
    // SAFETY: live slices with exact lengths; Blood checks `width * height * 4` against `a`/`b`.
    let rc = unsafe {
        victory_blood_ppv2_rgba8_diff_count_and_bounds(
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
    Some(Rgba8DiffBounds {
        diff_px: out[0],
        min_x: out[1],
        min_y: out[2],
        max_x: out[3],
        max_y: out[4],
        max_diff: [out[5] as u8, out[6] as u8, out[7] as u8, out[8] as u8],
    })
}

/// Straight-alpha Porter-Duff source-over composite of `src` RGBA8 over `dst` RGBA8 in place.
/// Returns number of pixels composited.
#[inline]
pub fn rgba8_blend_over(src: &[u8], dst: &mut [u8]) -> usize {
    let n = (src.len().min(dst.len())) & !3usize;
    // SAFETY: live disjoint slices truncated to `n`.
    unsafe { victory_blood_ppv2_rgba8_blend_over(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize }
}
