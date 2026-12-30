//! Safe Rust wrappers for `blood/kernels/bcn_decode_v2.blood` (W11-03).
//!
//! Zero-trap, 100%-safe Blood AVX2 + Patch #14 `vpshufb` LUT kernels for
//! BC1/BC2/BC3/BC4/BC5/BC7 decoding and pixel format conversions.
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_BCN_V2=0|off|false` disables.

use std::sync::OnceLock;
use victory_formats::bcn::Texels;

unsafe extern "C" {
    fn victory_blood_bcn_v2_anchor() -> u64;
    fn victory_blood_pcv2_bgra_rgba_swizzle_inplace(buf: *mut u8, len: usize) -> u64;
    fn victory_blood_pcv2_bgra_to_rgba_opaque_inplace(buf: *mut u8, len: usize) -> u64;
    fn victory_blood_pcv2_set_alpha_opaque_inplace(buf: *mut u8, len: usize) -> u64;
    fn victory_blood_pcv2_rgba8_premul_alpha_inplace(buf: *mut u8, len: usize) -> u64;
    fn victory_blood_pcv2_b4g4r4a4_to_rgba8(
        src: *const u16,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_pcv2_r5g6b5_to_rgba8(
        src: *const u16,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_pcv2_b5g5r5a1_to_rgba8(
        src: *const u16,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_pcv2_r10g10b10a2_to_rgba8(
        src: *const u32,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_pcv2_r9g9b9e5_to_rgba32f(
        src: *const u32,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_pcv2_yuy2_to_rgba8(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_bcn_v2_bc1_decode_rgba8(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v2_bc1_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v2_bc2_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v2_bc3_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v2_bc4_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
        signed: u32,
    ) -> u64;
    fn victory_blood_bcn_v2_bc5_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
        signed: u32,
    ) -> u64;
    fn victory_blood_bcn_v2_bc7_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `bcn_decode_v2.blood`.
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

/// Parses `VICTORY_BLOOD_BCN_V2`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `bcn_decode_v2` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_BCN_V2").ok().as_deref());
        if on {
            let _ = anchor();
        }
        on
    })
}

/// Anchor symbol proving `bcn_decode_v2.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_bcn_v2_anchor() }
}

/// In-place BGRA8 <-> RGBA8 swizzle via `vpshufb`. Returns bytes processed (`buf.len() & !3`).
#[inline]
pub fn bgra_rgba_swizzle_inplace(buf: &mut [u8]) -> usize {
    // SAFETY: `buf` is live and exclusive; kernel checks bounds and never traps.
    unsafe { victory_blood_pcv2_bgra_rgba_swizzle_inplace(buf.as_mut_ptr(), buf.len()) as usize }
}

/// In-place BGRA8 -> RGBA8 swizzle with alpha forced to 255 via `vpshufb` + `vpor`.
#[inline]
pub fn bgra_to_rgba_opaque_inplace(buf: &mut [u8]) -> usize {
    // SAFETY: `buf` is live and exclusive; kernel checks bounds and never traps.
    unsafe { victory_blood_pcv2_bgra_to_rgba_opaque_inplace(buf.as_mut_ptr(), buf.len()) as usize }
}

/// In-place sets alpha byte (3, 7, 11, ...) to 255.
#[inline]
pub fn set_alpha_opaque_inplace(buf: &mut [u8]) -> usize {
    // SAFETY: `buf` is live and exclusive; kernel checks bounds and never traps.
    unsafe { victory_blood_pcv2_set_alpha_opaque_inplace(buf.as_mut_ptr(), buf.len()) as usize }
}

/// In-place RGBA8 alpha premultiply (`(rgb * a + 127) / 255`, preserving `a`).
#[inline]
pub fn rgba8_premul_alpha_inplace(buf: &mut [u8]) -> usize {
    // SAFETY: `buf` is live and exclusive; kernel checks bounds and never traps.
    unsafe { victory_blood_pcv2_rgba8_premul_alpha_inplace(buf.as_mut_ptr(), buf.len()) as usize }
}

/// Converts `B4G4R4A4_UNORM` pixels (`u16`) to RGBA8 bytes.
#[inline]
pub fn b4g4r4a4_to_rgba8(src: &[u16], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len() / 4);
    // SAFETY: live disjoint slices truncated to `n`; `dst` holds `n * 4` bytes.
    unsafe { victory_blood_pcv2_b4g4r4a4_to_rgba8(src.as_ptr(), n, dst.as_mut_ptr(), n * 4) as usize }
}

/// Converts `R5G6B5_UNORM_PACK16` pixels (`u16`) to RGBA8 bytes (`a = 255`).
#[inline]
pub fn r5g6b5_to_rgba8(src: &[u16], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len() / 4);
    // SAFETY: live disjoint slices truncated to `n`; `dst` holds `n * 4` bytes.
    unsafe { victory_blood_pcv2_r5g6b5_to_rgba8(src.as_ptr(), n, dst.as_mut_ptr(), n * 4) as usize }
}

/// Converts `B5G5R5A1_UNORM_PACK16` pixels (`u16`) to RGBA8 bytes.
#[inline]
pub fn b5g5r5a1_to_rgba8(src: &[u16], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len() / 4);
    // SAFETY: live disjoint slices truncated to `n`; `dst` holds `n * 4` bytes.
    unsafe { victory_blood_pcv2_b5g5r5a1_to_rgba8(src.as_ptr(), n, dst.as_mut_ptr(), n * 4) as usize }
}

/// Converts `R10G10B10A2_UNORM` pixels (`u32`) to RGBA8 bytes matching `readback::rgb10a2_rgba`.
#[inline]
pub fn r10g10b10a2_to_rgba8(src: &[u32], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len() / 4);
    // SAFETY: live disjoint slices truncated to `n`; `dst` holds `n * 4` bytes.
    unsafe {
        victory_blood_pcv2_r10g10b10a2_to_rgba8(src.as_ptr(), n, dst.as_mut_ptr(), n * 4) as usize
    }
}

/// Converts `R9G9B9E5_SHAREDEXP` pixels (`u32`) to RGBA32F (`a = 1.0`).
#[inline]
pub fn r9g9b9e5_to_rgba32f(src: &[u32], dst: &mut [f32]) -> usize {
    let n = src.len().min(dst.len() / 4);
    // SAFETY: live disjoint slices truncated to `n`; `dst` holds `n * 4` floats.
    unsafe {
        victory_blood_pcv2_r9g9b9e5_to_rgba32f(src.as_ptr(), n, dst.as_mut_ptr(), n * 4) as usize
    }
}

/// Converts packed YUY2 (4:2:2 `[Y0, U, Y1, V]`) to RGBA8 (`a = 255`, BT.601 studio range).
/// Returns number of pixels written (`(src.len() / 4) * 2`).
#[inline]
pub fn yuy2_to_rgba8(src: &[u8], dst: &mut [u8]) -> usize {
    let pairs = (src.len() / 4).min(dst.len() / 8);
    // SAFETY: live disjoint slices truncated to `pairs`.
    unsafe {
        victory_blood_pcv2_yuy2_to_rgba8(src.as_ptr(), pairs * 4, dst.as_mut_ptr(), pairs * 8)
            as usize
    }
}

/// Decodes `blocks` 8-byte BC1 blocks to RGBA8 bytes (`64` bytes/block) via `vpshufb`.
#[inline]
pub fn decode_bc1_rgba8(src: &[u8], dst: &mut [u8]) -> usize {
    let blocks = (src.len() / 8).min(dst.len() / 64);
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v2_bc1_decode_rgba8(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 8-byte BC1 blocks to `Texels` via `vpshufb` palette LUT.
#[inline]
pub fn decode_bc1_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v2_bc1_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC2 blocks to `Texels` via `vpshufb` LUTs.
#[inline]
pub fn decode_bc2_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v2_bc2_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC3 blocks to `Texels` via `vpshufb` color + alpha LUTs.
#[inline]
pub fn decode_bc3_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v2_bc3_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 8-byte BC4 blocks to `Texels` via `vpshufb` 8-entry LUT.
#[inline]
pub fn decode_bc4_blocks(src: &[u8], out: &mut [Texels], signed: bool) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v2_bc4_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
            u32::from(signed),
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC5 blocks to `Texels` via dual `vpshufb` 8-entry LUTs.
#[inline]
pub fn decode_bc5_blocks(src: &[u8], out: &mut [Texels], signed: bool) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v2_bc5_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
            u32::from(signed),
        ) as usize
    }
}

/// Decodes `src.len() / 16` BC7 blocks to RGBA8 bytes (`64` bytes/block) via `vpshufb`.
#[inline]
pub fn decode_bc7_blocks(src: &[u8], dst: &mut [u8]) -> usize {
    // SAFETY: live disjoint slices; kernel is 100%-safe signal-safe Blood with zero traps.
    unsafe {
        victory_blood_bcn_v2_bc7_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}
