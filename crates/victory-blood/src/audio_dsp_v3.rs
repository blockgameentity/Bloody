//! Safe Rust wrappers for `blood/kernels/audio_dsp_v3.blood` (W13-04: Patch #14/#15/#16 AVX2).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; escape hatch:
//! `VICTORY_BLOOD_AUDIO_DSP_V3=0|off|false`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

unsafe extern "C" {
    fn victory_blood_audio_dsp_v3_anchor() -> u64;
    fn victory_blood_adv3_i16_fir_maddwd(
        src: *const i16,
        src_len: usize,
        coeffs: *const i16,
        coeffs_len: usize,
        dst: *mut i16,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_adv3_i16_rms_energy_maddwd(src: *const i16, src_len: usize) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_adv3_i16_stereo_mix_maddwd(
        src: *const i16,
        src_len: usize,
        dst: *mut i16,
        dst_len: usize,
        gl0: i16,
        gr0: i16,
        gl1: i16,
        gr1: i16,
    ) -> u64;
    fn victory_blood_adv3_f32_fir_fma(
        src: *const f32,
        src_len: usize,
        coeffs: *const f32,
        coeffs_len: usize,
        dst: *mut f32,
        dst_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_adv3_f32_xaudio_mix_2x2(
        src: *const f32,
        src_len: usize,
        into: *mut f32,
        into_len: usize,
        m0: f32,
        m1: f32,
        m2: f32,
        m3: f32,
    ) -> u64;
    fn victory_blood_adv3_f32_xaudio_mix_1x2(
        src: *const f32,
        src_len: usize,
        into: *mut f32,
        into_len: usize,
        m0: f32,
        m1: f32,
    ) -> u64;
    fn victory_blood_adv3_f32_apply_chan_vol(
        buf: *mut f32,
        buf_len: usize,
        vol: f32,
        chan_vols: *const f32,
        chan_vols_len: usize,
    ) -> u64;
    fn victory_blood_adv3_f32_spatial_accum(
        src: *const f32,
        src_len: usize,
        gains: *const f32,
        gains_len: usize,
        dst: *mut f32,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_adv3_f32_downmix_71_to_stereo(
        src: *const f32,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_adv3_f32_deinterleave_bytes(
        src: *const f32,
        src_len: usize,
        left_bytes: *mut u8,
        left_bytes_len: usize,
        right_bytes: *mut u8,
        right_bytes_len: usize,
    ) -> u64;
}

/// Ensures the linker retains `audio_dsp_v3` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_audio_dsp_v3_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `audio_dsp_v3.blood`.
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

/// Parses `VICTORY_BLOOD_AUDIO_DSP_V3`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether Blood `audio_dsp_v3` kernels should be used (default ON on AVX2+BMI1+BMI2).
/// Disable with `VICTORY_BLOOD_AUDIO_DSP_V3=0|off|false`.
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(slot: &AtomicU8) -> bool {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_AUDIO_DSP_V3").ok().as_deref());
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

/// Q15 FIR filter over signed `i16` samples using `vpmaddwd`.
/// Returns number of samples written to `dst`.
#[inline]
pub fn i16_fir_maddwd(src: &[i16], coeffs: &[i16], dst: &mut [i16]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_i16_fir_maddwd(
            src.as_ptr(),
            src.len(),
            coeffs.as_ptr(),
            coeffs.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}

/// Exact overflow-free sum of squares `sum((s as i64)^2)` over `src` via `vpmaddwd`.
#[inline]
pub fn i16_rms_energy_maddwd(src: &[i16]) -> u64 {
    // SAFETY: live slice with its length; kernel checks bounds without traps.
    unsafe { victory_blood_adv3_i16_rms_energy_maddwd(src.as_ptr(), src.len()) }
}

/// Stereo `i16` interleaved matrix mix with Q15 gains `(gl0, gr0, gl1, gr1)` via
/// `vpmaddwd` + `vpackusdw` + `vpshufb`. Returns number of stereo frames written.
#[inline]
pub fn i16_stereo_mix_maddwd(
    src: &[i16],
    dst: &mut [i16],
    gl0: i16,
    gr0: i16,
    gl1: i16,
    gr1: i16,
) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_i16_stereo_mix_maddwd(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            gl0,
            gr0,
            gl1,
            gr1,
        ) as usize
    }
}

/// Multi-tap `f32` FIR filter using `f32x8.fma` and `vblendvps` non-finite sanitization.
/// Returns number of samples written to `dst`.
#[inline]
pub fn f32_fir_fma(src: &[f32], coeffs: &[f32], dst: &mut [f32]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_f32_fir_fma(
            src.as_ptr(),
            src.len(),
            coeffs.as_ptr(),
            coeffs.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}

/// XAudio2 stereo-to-stereo (`2 -> 2`) matrix mix-accumulate. Returns frames mixed.
#[inline]
pub fn f32_xaudio_mix_2x2(
    src: &[f32],
    into: &mut [f32],
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_f32_xaudio_mix_2x2(
            src.as_ptr(),
            src.len(),
            into.as_mut_ptr(),
            into.len(),
            m0,
            m1,
            m2,
            m3,
        ) as usize
    }
}

/// XAudio2 mono-to-stereo (`1 -> 2`) matrix mix-accumulate. Returns frames mixed.
#[inline]
pub fn f32_xaudio_mix_1x2(src: &[f32], into: &mut [f32], m0: f32, m1: f32) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_f32_xaudio_mix_1x2(
            src.as_ptr(),
            src.len(),
            into.as_mut_ptr(),
            into.len(),
            m0,
            m1,
        ) as usize
    }
}

/// Applies voice volume and per-channel volumes in place: `buf[f*ch + c] *= vol * chan_vols[c]`.
#[inline]
pub fn f32_apply_chan_vol(buf: &mut [f32], vol: f32, chan_vols: &[f32]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_f32_apply_chan_vol(
            buf.as_mut_ptr(),
            buf.len(),
            vol,
            chan_vols.as_ptr(),
            chan_vols.len(),
        ) as usize
    }
}

/// Spatial audio mono-to-interleaved sanitize + gain accumulate. Returns frames accumulated.
#[inline]
pub fn f32_spatial_accum(src: &[f32], gains: &[f32], dst: &mut [f32]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_f32_spatial_accum(
            src.as_ptr(),
            src.len(),
            gains.as_ptr(),
            gains.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}

/// Energy-preserving 7.1 -> Stereo downmix with non-finite sanitization. Returns frames written.
#[inline]
pub fn f32_downmix_71_to_stereo(src: &[f32], dst: &mut [f32]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_f32_downmix_71_to_stereo(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        ) as usize
    }
}

/// Stereo `f32` deinterleave directly into unaligned byte slices. Returns frames written.
#[inline]
pub fn f32_deinterleave_bytes(src: &[f32], left_bytes: &mut [u8], right_bytes: &mut [u8]) -> usize {
    // SAFETY: live disjoint slices with their lengths; kernel checks bounds without traps.
    unsafe {
        victory_blood_adv3_f32_deinterleave_bytes(
            src.as_ptr(),
            src.len(),
            left_bytes.as_mut_ptr(),
            left_bytes.len(),
            right_bytes.as_mut_ptr(),
            right_bytes.len(),
        ) as usize
    }
}
