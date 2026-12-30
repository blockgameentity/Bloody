//! Safe Rust wrappers for `blood/kernels/audio_dsp_v2.blood` (W12-02: Patch #14/#15 AVX2 audio DSP).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; escape hatch:
//! `VICTORY_BLOOD_AUDIO_DSP_V2=0|off|false`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

unsafe extern "C" {
    fn victory_blood_audio_dsp_v2_anchor() -> u64;
    fn victory_blood_adv2_f32_to_u8_pcm(
        src: *const f32,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_adv2_f32_to_u16_pcm(
        src: *const f32,
        src_len: usize,
        dst: *mut u16,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_adv2_f32_to_i16_pcm(
        src: *const f32,
        src_len: usize,
        dst: *mut i16,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_adv2_f32_sanitize_blendv(
        src: *const f32,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
    ) -> u32;
    fn victory_blood_adv2_f32_soft_clip(
        src: *const f32,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        threshold: f32,
        ceiling: f32,
    ) -> u64;
    fn victory_blood_adv2_f32_mix_gain_accum(
        src: *const f32,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
        gain: f32,
    ) -> u64;
    fn victory_blood_adv2_f32_peak_silence(
        src: *const f32,
        src_len: usize,
        out_peak: *mut f32,
        out_peak_len: usize,
    ) -> u32;
    fn victory_blood_adv2_pcm_i16_pack_peak_le(
        src: *const i16,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> i32;
    fn victory_blood_adv2_pcm_i16_bswap(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_adv2_u8_gate_blendv(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
        mask: *const u8,
        mask_len: usize,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_adv2_pcm_i16_to_f32_deinterleave(
        src: *const i16,
        src_len: usize,
        left: *mut f32,
        left_len: usize,
        right: *mut f32,
        right_len: usize,
    ) -> u64;
    fn victory_blood_adv2_f32_downmix_51_to_stereo(
        src: *const f32,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
    ) -> u64;
}

/// Ensures the linker retains `audio_dsp_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_audio_dsp_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `audio_dsp_v2.blood`.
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

/// Parses `VICTORY_BLOOD_AUDIO_DSP_V2`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether Blood `audio_dsp_v2` kernels should be used (default ON on AVX2+BMI1+BMI2).
/// Disable with `VICTORY_BLOOD_AUDIO_DSP_V2=0|off|false`.
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(slot: &AtomicU8) -> bool {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_AUDIO_DSP_V2").ok().as_deref());
        if on {
            let _ = anchor();
        }
        slot.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(&ON),
    }
}

/// Converts `f32` samples in `[-1.0, 1.0]` to unsigned 8-bit PCM (`0..=255`, non-finite -> `128`).
#[inline]
pub fn f32_to_u8_pcm(src: &[f32], dst: &mut [u8]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_f32_to_u8_pcm(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len())
            as usize
    }
}

/// Converts `f32` samples in `[-1.0, 1.0]` to unsigned 16-bit PCM (`0..=65535`, non-finite -> `32768`).
#[inline]
pub fn f32_to_u16_pcm(src: &[f32], dst: &mut [u16]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_f32_to_u16_pcm(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len())
            as usize
    }
}

/// Converts `f32` samples to signed 16-bit PCM (`round(v * 32768)`, halves away from zero,
/// clamped to `[-32768, 32767]`, NaN -> `0`).
#[inline]
pub fn f32_to_i16_pcm(src: &[f32], dst: &mut [i16]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_f32_to_i16_pcm(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len())
            as usize
    }
}

/// Replaces NaN and ±Inf with `0.0` (preserving `-0.0`).
/// Returns `Some(has_nonzero_finite)` on matching lengths, `None` on mismatch.
#[inline]
pub fn f32_sanitize_blendv(src: &[f32], dst: &mut [f32]) -> Option<bool> {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    let rc = unsafe {
        victory_blood_adv2_f32_sanitize_blendv(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len())
    };
    match rc {
        1 => Some(false),
        3 => Some(true),
        _ => None,
    }
}

/// Branchless rational soft-clip/limiter: non-finite -> `0.0`, `|x| <= threshold` unchanged,
/// `|x| > threshold` smoothly compressed below `ceiling`. Returns samples processed.
#[inline]
pub fn f32_soft_clip(src: &[f32], dst: &mut [f32], threshold: f32, ceiling: f32) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_f32_soft_clip(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            threshold,
            ceiling,
        ) as usize
    }
}

/// Multi-channel gain-mix-accumulate: `dst[i] += sanitize(src[i]) * gain`.
#[inline]
pub fn f32_mix_gain_accum(src: &[f32], dst: &mut [f32], gain: f32) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_f32_mix_gain_accum(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            gain,
        ) as usize
    }
}

/// Returns `(peak_abs_finite, has_nonzero_finite)` across `src`.
#[inline]
pub fn f32_peak_silence(src: &[f32]) -> (f32, bool) {
    let mut peak = 0.0_f32;
    // SAFETY: `src` and single-element `peak` are live disjoint slices.
    let active = unsafe {
        victory_blood_adv2_f32_peak_silence(src.as_ptr(), src.len(), &mut peak, 1) != 0
    };
    (peak, active)
}

/// Packs `i16` samples into little-endian bytes in `dst` and returns max `sample.saturating_abs()`
/// in `0..=32767`.
#[inline]
pub fn pcm_i16_pack_peak_le(src: &[i16], dst: &mut [u8]) -> i16 {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_pcm_i16_pack_peak_le(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as i16
    }
}

/// Byte-swaps packed 16-bit PCM samples (`[lo, hi] <-> [hi, lo]`). Returns bytes written.
#[inline]
pub fn pcm_i16_bswap(src: &[u8], dst: &mut [u8]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_pcm_i16_bswap(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len())
            as usize
    }
}

/// Byte-wise lane select via `vpblendvb`: `dst[i] = if mask[i] & 0x80 != 0 { b[i] } else { a[i] }`.
#[inline]
pub fn u8_gate_blendv(a: &[u8], b: &[u8], mask: &[u8], dst: &mut [u8]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_u8_gate_blendv(
            a.as_ptr(),
            a.len(),
            b.as_ptr(),
            b.len(),
            mask.as_ptr(),
            mask.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}

/// Deinterleaves stereo `i16` into normalized `f32` `left` and `right` (`* 1/32768.0`).
#[inline]
pub fn pcm_i16_to_f32_deinterleave(src: &[i16], left: &mut [f32], right: &mut [f32]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_pcm_i16_to_f32_deinterleave(
            src.as_ptr(),
            src.len(),
            left.as_mut_ptr(),
            left.len(),
            right.as_mut_ptr(),
            right.len(),
        ) as usize
    }
}

/// Energy-preserving 5.1 -> Stereo downmix with non-finite sanitization. Returns frames written.
#[inline]
pub fn f32_downmix_51_to_stereo(src: &[f32], dst: &mut [f32]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel validates bounds with zero traps.
    unsafe {
        victory_blood_adv2_f32_downmix_51_to_stereo(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}
