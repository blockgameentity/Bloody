//! Safe Rust wrappers for `blood/kernels/bcn_decode_v3.blood` (W13-03).
//!
//! Zero-trap, 100%-safe Blood AVX2 + Patch #16 (`vpavgb`/`vpmaddubsw`/`vpmaddwd`),
//! Patch #15 (`vpackuswb`/`vpackusdw`/`vpblendvb`), and Patch #14 (`vpshufb`)
//! batch decoders, YUY2 BT.601 converter, and 2x2 RGBA8 mipmap downsample kernels.
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_BCN_V3=0|off|false` disables.

use std::sync::OnceLock;
use victory_formats::bcn::Texels;

unsafe extern "C" {
    fn victory_blood_bcn_v3_anchor() -> u64;
    fn victory_blood_bcn_v3_bc1_decode_rgba8(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v3_bc1_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v3_bc2_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v3_bc3_decode_rgba8(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v3_bc3_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
    ) -> u64;
    fn victory_blood_bcn_v3_bc4_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
        signed: u32,
    ) -> u64;
    fn victory_blood_bcn_v3_bc5_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        blocks: u64,
        signed: u32,
    ) -> u64;
    fn victory_blood_bcn_v3_bc7_decode_blocks(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_pcv3_yuy2_to_rgba8(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_pcv3_mip_downsample_2x2_rgba8(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        src_w: u64,
        src_h: u64,
    ) -> u64;
    fn victory_blood_pcv3_mip_downsample_2x2_rgba8_fast(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        src_w: u64,
        src_h: u64,
    ) -> u64;
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `bcn_decode_v3.blood`.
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

/// Parses `VICTORY_BLOOD_BCN_V3`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `bcn_decode_v3` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_BCN_V3").ok().as_deref());
        if on {
            let _ = anchor();
        }
        on
    })
}

/// Anchor symbol proving `bcn_decode_v3.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_bcn_v3_anchor() }
}

/// Decodes 8-byte BC1 blocks to RGBA8 bytes (`64` bytes/block) via Patch #16 `pmaddubsw`/`pavgb`.
#[inline]
pub fn decode_bc1_rgba8(src: &[u8], dst: &mut [u8]) -> usize {
    let blocks = (src.len() / 8).min(dst.len() / 64);
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v3_bc1_decode_rgba8(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 8-byte BC1 blocks to `Texels`.
#[inline]
pub fn decode_bc1_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v3_bc1_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC2 blocks to `Texels`.
#[inline]
pub fn decode_bc2_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v3_bc2_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes 16-byte BC3 blocks directly to RGBA8 bytes (`64` bytes/block).
#[inline]
pub fn decode_bc3_rgba8(src: &[u8], dst: &mut [u8]) -> usize {
    let blocks = (src.len() / 16).min(dst.len() / 64);
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v3_bc3_decode_rgba8(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC3 blocks to `Texels`.
#[inline]
pub fn decode_bc3_blocks(src: &[u8], out: &mut [Texels]) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v3_bc3_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
        ) as usize
    }
}

/// Decodes `out.len()` 8-byte BC4 blocks to `Texels`.
#[inline]
pub fn decode_bc4_blocks(src: &[u8], out: &mut [Texels], signed: bool) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v3_bc4_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
            u32::from(signed),
        ) as usize
    }
}

/// Decodes `out.len()` 16-byte BC5 blocks to `Texels`.
#[inline]
pub fn decode_bc5_blocks(src: &[u8], out: &mut [Texels], signed: bool) -> usize {
    let blocks = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    // SAFETY: live disjoint slices; Blood validates lengths upfront with zero traps.
    unsafe {
        victory_blood_bcn_v3_bc5_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            blocks as u64,
            u32::from(signed),
        ) as usize
    }
}

/// Decodes `src.len() / 16` BC7 blocks to RGBA8 bytes (`64` bytes/block) via Patch #16 `vpmaddubsw`.
#[inline]
pub fn decode_bc7_blocks(src: &[u8], dst: &mut [u8]) -> usize {
    // SAFETY: live disjoint slices; kernel is 100%-safe signal-safe Blood with zero traps.
    unsafe {
        victory_blood_bcn_v3_bc7_decode_blocks(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}

/// Converts packed YUY2 (4:2:2 `[Y0, U, Y1, V]`) to RGBA8 (`a = 255`, BT.601 studio range)
/// via `vpmaddwd` + `vpackusdw` + `vpackuswb` + `vpshufb`.
#[inline]
pub fn yuy2_to_rgba8(src: &[u8], dst: &mut [u8]) -> usize {
    let pairs = (src.len() / 4).min(dst.len() / 8);
    // SAFETY: live disjoint slices truncated to `pairs`.
    unsafe {
        victory_blood_pcv3_yuy2_to_rgba8(src.as_ptr(), pairs * 4, dst.as_mut_ptr(), pairs * 8)
            as usize
    }
}

/// Exact rounded 2x2 RGBA8 mipmap box downsample (`((p00 + p01 + p10 + p11 + 2) >> 2)`).
/// Returns number of output pixels written (`(src_w / 2) * (src_h / 2)`).
#[inline]
pub fn mip_downsample_2x2_rgba8(src: &[u8], dst: &mut [u8], src_w: usize, src_h: usize) -> usize {
    // SAFETY: live disjoint slices; Blood validates dimensions and byte lengths upfront.
    unsafe {
        victory_blood_pcv3_mip_downsample_2x2_rgba8(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            src_w as u64,
            src_h as u64,
        ) as usize
    }
}

/// Hardware-style 2x2 RGBA8 mipmap downsample using pure `vpavgb` (`avg(avg(p00, p10), avg(p01, p11))`).
/// Max diff <= 1 LSB vs exact rounded box filter.
#[inline]
pub fn mip_downsample_2x2_rgba8_fast(
    src: &[u8],
    dst: &mut [u8],
    src_w: usize,
    src_h: usize,
) -> usize {
    // SAFETY: live disjoint slices; Blood validates dimensions and byte lengths upfront.
    unsafe {
        victory_blood_pcv3_mip_downsample_2x2_rgba8_fast(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            src_w as u64,
            src_h as u64,
        ) as usize
    }
}
