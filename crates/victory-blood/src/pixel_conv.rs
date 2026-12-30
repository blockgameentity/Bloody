//! 100%-safe Blood AVX2 batch pixel format conversions (`blood/kernels/pixel_conv.blood`).

unsafe extern "C" {
    fn victory_blood_pixel_conv_anchor() -> u64;
    fn victory_blood_rgba8_to_f32(src: *const u8, src_len: usize, dst: *mut f32, dst_len: usize) -> u64;
    fn victory_blood_f32_to_rgba8(src: *const f32, src_len: usize, dst: *mut u8, dst_len: usize) -> u64;
    fn victory_blood_srgb8_to_linear_f32(src: *const u8, src_len: usize, dst: *mut f32, dst_len: usize) -> u64;
    fn victory_blood_f16_to_f32(src: *const u16, src_len: usize, dst: *mut f32, dst_len: usize) -> u64;
    fn victory_blood_f32_to_f16(src: *const f32, src_len: usize, dst: *mut u16, dst_len: usize) -> u64;
    fn victory_blood_r11g11b10f_to_rgba32f(src: *const u32, src_len: usize, dst: *mut f32, dst_len: usize) -> u64;
    fn victory_blood_r10g10b10a2_to_rgba32f(src: *const u32, src_len: usize, dst: *mut f32, dst_len: usize) -> u64;
    fn victory_blood_r9g9b9e5_to_rgba32f(src: *const u32, src_len: usize, dst: *mut f32, dst_len: usize) -> u64;
}

/// Ensures the `@c_fn` symbols stay linked in the archive.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol address XOR with no side effects.
    unsafe { victory_blood_pixel_conv_anchor() }
}

/// Converts `min(src.len(), dst.len())` 8-bit UNORM channels to `f32` (`b as f32 / 255.0`).
#[inline]
pub fn rgba8_to_f32(src: &[u8], dst: &mut [f32]) -> usize {
    if crate::pixel_pack_v2::enabled() {
        return crate::pixel_pack_v2::rgba8_to_f32_unpack(src, dst);
    }
    let n = src.len().min(dst.len());
    // SAFETY: pointers and lengths match live slices truncated to `n`; `dst` is exclusive.
    unsafe { victory_blood_rgba8_to_f32(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize }
}

/// Converts `min(src.len(), dst.len())` `f32` channels to clamped 8-bit UNORM bytes
/// (`((v * 255.0).clamp(0.0, 255.0) + 0.5) as u8`, NaN -> `0`).
#[inline]
pub fn f32_to_rgba8(src: &[f32], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: pointers and lengths match live slices truncated to `n`; `dst` is exclusive.
    unsafe { victory_blood_f32_to_rgba8(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize }
}

/// Decodes `min(src.len(), dst.len())` sRGB8 bytes to linear `f32`.
#[inline]
pub fn srgb8_to_linear_f32(src: &[u8], dst: &mut [f32]) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: pointers and lengths match live slices truncated to `n`; `dst` is exclusive.
    unsafe { victory_blood_srgb8_to_linear_f32(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize }
}

/// Converts `min(src.len(), dst.len())` IEEE binary16 values (`u16` bits) to `f32`.
#[inline]
pub fn f16_to_f32(src: &[u16], dst: &mut [f32]) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: pointers and lengths match live slices truncated to `n`; `dst` is exclusive.
    unsafe { victory_blood_f16_to_f32(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize }
}

/// Converts `min(src.len(), dst.len())` `f32` values to IEEE binary16 (`u16` bits), round-to-nearest-even.
#[inline]
pub fn f32_to_f16(src: &[f32], dst: &mut [u16]) -> usize {
    let n = src.len().min(dst.len());
    // SAFETY: pointers and lengths match live slices truncated to `n`; `dst` is exclusive.
    unsafe { victory_blood_f32_to_f16(src.as_ptr(), n, dst.as_mut_ptr(), n) as usize }
}

/// Converts `min(src.len(), dst.len() / 4)` packed `R11G11B10_FLOAT` pixels to RGBA32F (`a = 1.0`).
#[inline]
pub fn r11g11b10f_to_rgba32f(src: &[u32], dst: &mut [f32]) -> usize {
    let n = src.len().min(dst.len() / 4);
    // SAFETY: pointers and lengths match live slices (`dst` holds `n * 4` floats); `dst` is exclusive.
    unsafe { victory_blood_r11g11b10f_to_rgba32f(src.as_ptr(), n, dst.as_mut_ptr(), n * 4) as usize }
}

/// Converts `min(src.len(), dst.len() / 4)` packed `R10G10B10A2_UNORM` pixels to RGBA32F.
#[inline]
pub fn r10g10b10a2_to_rgba32f(src: &[u32], dst: &mut [f32]) -> usize {
    let n = src.len().min(dst.len() / 4);
    // SAFETY: pointers and lengths match live slices (`dst` holds `n * 4` floats); `dst` is exclusive.
    unsafe { victory_blood_r10g10b10a2_to_rgba32f(src.as_ptr(), n, dst.as_mut_ptr(), n * 4) as usize }
}

/// Converts `min(src.len(), dst.len() / 4)` packed `R9G9B9E5_SHAREDEXP` pixels to RGBA32F (`a = 1.0`).
#[inline]
pub fn r9g9b9e5_to_rgba32f(src: &[u32], dst: &mut [f32]) -> usize {
    let n = src.len().min(dst.len() / 4);
    // SAFETY: pointers and lengths match live slices (`dst` holds `n * 4` floats); `dst` is exclusive.
    unsafe { victory_blood_r9g9b9e5_to_rgba32f(src.as_ptr(), n, dst.as_mut_ptr(), n * 4) as usize }
}
