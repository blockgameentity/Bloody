//! Safe Rust wrappers for `blood/kernels/stream_dsp.blood` (zero-trap AVX2 audio DSP kernels).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; escape hatch:
//! `VICTORY_BLOOD_STREAM_DSP=0|off|false`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const FFT_N: usize = 2048;
pub const FFT_B: usize = 1024;
const TW_LEN: usize = FFT_N - 1;

unsafe extern "C" {
    fn victory_blood_stream_dsp_anchor() -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dsp_fft2048(
        re: *mut f32,
        re_len: usize,
        im: *mut f32,
        im_len: usize,
        tw_re: *const f32,
        tw_re_len: usize,
        tw_im: *const f32,
        tw_im_len: usize,
        rev_a: *const u16,
        rev_a_len: usize,
        rev_b: *const u16,
        rev_b_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dsp_cmac(
        x_re: *const f32,
        x_re_len: usize,
        x_im: *const f32,
        x_im_len: usize,
        h_re: *const f32,
        h_re_len: usize,
        h_im: *const f32,
        h_im_len: usize,
        head: u64,
        parts: u64,
        yr: *mut f32,
        yr_len: usize,
        yi: *mut f32,
        yi_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dsp_convolve_step(
        input: *const f32,
        input_len: usize,
        output: *mut f32,
        output_len: usize,
        x_re: *mut f32,
        x_re_len: usize,
        x_im: *mut f32,
        x_im_len: usize,
        h_re: *const f32,
        h_re_len: usize,
        h_im: *const f32,
        h_im_len: usize,
        tw_re: *const f32,
        tw_re_len: usize,
        tw_im_fwd: *const f32,
        tw_im_fwd_len: usize,
        tw_im_inv: *const f32,
        tw_im_inv_len: usize,
        rev_a: *const u16,
        rev_a_len: usize,
        rev_b: *const u16,
        rev_b_len: usize,
        re: *mut f32,
        re_len: usize,
        im: *mut f32,
        im_len: usize,
        head: u64,
        parts: u64,
        quiet_after: u64,
        scale: f32,
    ) -> u32;
    fn victory_blood_audio_sanitize_f32(
        src: *const f32,
        src_len: usize,
        dst: *mut f32,
        dst_len: usize,
    ) -> u32;
    fn victory_blood_audio_deinterleave_f32(
        src: *const f32,
        src_len: usize,
        left: *mut f32,
        left_len: usize,
        right: *mut f32,
        right_len: usize,
    ) -> u32;
    fn victory_blood_audio_crossfeed_f32(
        stereo: *mut f32,
        stereo_len: usize,
        bleed: f32,
        norm: f32,
    ) -> u32;
    fn victory_blood_audio_resample_stereo_f32(
        src: *const f32,
        src_len: usize,
        src_rate: u32,
        dst_rate: u32,
        out: *mut f32,
        out_len: usize,
    ) -> u32;
}

/// Ensures the linker retains `stream_dsp` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure constant/address XOR with no memory access.
    unsafe { victory_blood_stream_dsp_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `stream_dsp.blood`.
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

/// Returns `true` when Blood `stream_dsp` kernels should be used (default ON on AVX2+BMI1+BMI2).
/// Disable with `VICTORY_BLOOD_STREAM_DSP=0|off|false`.
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(slot: &AtomicU8) -> bool {
        let env_off = std::env::var("VICTORY_BLOOD_STREAM_DSP")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
        let on = !env_off && supported();
        slot.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(&ON),
    }
}

/// Pre-packed contiguous stage twiddle tables and branch-free bit-reversal swap pairs
/// matching `victory_hle::modules::dsp::convolve::Fft` bit-for-bit.
pub struct Fft2048Tables {
    pub tw_re: Vec<f32>,
    pub tw_im_fwd: Vec<f32>,
    pub tw_im_inv: Vec<f32>,
    pub rev_a: Vec<u16>,
    pub rev_b: Vec<u16>,
}

impl Fft2048Tables {
    /// Returns the shared process-wide 2048-point FFT tables.
    pub fn global() -> &'static Self {
        static TABLES: OnceLock<Fft2048Tables> = OnceLock::new();
        TABLES.get_or_init(Self::build)
    }

    fn build() -> Self {
        let bits = FFT_N.trailing_zeros();
        let mut rev_a = Vec::new();
        let mut rev_b = Vec::new();
        for i in 0..FFT_N {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if i < j {
                rev_a.push(i as u16);
                rev_b.push(j as u16);
            }
        }
        // Base table generated identically to `victory_hle::modules::dsp::convolve::fft()`.
        let (base_cos, base_sin): (Vec<f32>, Vec<f32>) = (0..FFT_N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / FFT_N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        let mut tw_re = Vec::with_capacity(TW_LEN);
        let mut tw_im_fwd = Vec::with_capacity(TW_LEN);
        let mut tw_im_inv = Vec::with_capacity(TW_LEN);
        let mut len = 2usize;
        while len <= FFT_N {
            let half = len / 2;
            let step = FFT_N / len;
            for k in 0..half {
                tw_re.push(base_cos[k * step]);
                let s = base_sin[k * step];
                tw_im_fwd.push(s);
                tw_im_inv.push(-s);
            }
            len *= 2;
        }
        debug_assert_eq!(tw_re.len(), TW_LEN);
        Self {
            tw_re,
            tw_im_fwd,
            tw_im_inv,
            rev_a,
            rev_b,
        }
    }
}

/// Outcome of [`convolve_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolveOutcome {
    /// Non-silent input convolved into `output`.
    Active,
    /// Silent input and entire ring quiet (`output` zeroed).
    Quiet,
    /// Silent input with decaying reverb tail convolved into `output`.
    Tail,
}

/// In-place 2048-point radix-2 complex FFT via zero-trap AVX2 Blood.
#[inline]
pub fn fft2048(re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], inverse: bool) -> bool {
    if !supported() {
        return false;
    }
    let t = Fft2048Tables::global();
    let tw_im = if inverse { &t.tw_im_inv } else { &t.tw_im_fwd };
    // SAFETY: all slices are live with exact lengths; `re` and `im` are exclusive.
    unsafe {
        victory_blood_dsp_fft2048(
            re.as_mut_ptr(),
            re.len(),
            im.as_mut_ptr(),
            im.len(),
            t.tw_re.as_ptr(),
            t.tw_re.len(),
            tw_im.as_ptr(),
            tw_im.len(),
            t.rev_a.as_ptr(),
            t.rev_a.len(),
            t.rev_b.as_ptr(),
            t.rev_b.len(),
        ) == 1
    }
}

/// Partitioned frequency-domain complex MAC across `parts` blocks of 1024 bins.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn cmac(
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
    head: usize,
    parts: usize,
    yr: &mut [f32],
    yi: &mut [f32],
) -> bool {
    if !supported() {
        return false;
    }
    // SAFETY: all slices are live with exact lengths; `yr` and `yi` are exclusive.
    unsafe {
        victory_blood_dsp_cmac(
            x_re.as_ptr(),
            x_re.len(),
            x_im.as_ptr(),
            x_im.len(),
            h_re.as_ptr(),
            h_re.len(),
            h_im.as_ptr(),
            h_im.len(),
            head as u64,
            parts as u64,
            yr.as_mut_ptr(),
            yr.len(),
            yi.as_mut_ptr(),
            yi.len(),
        ) == 1
    }
}

/// Single-call fused mono 1024-sample partitioned FFT convolution step.
/// Returns `None` if unsupported or any slice length is invalid.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn convolve_step(
    input: &[f32],
    output: &mut [f32],
    x_re: &mut [f32],
    x_im: &mut [f32],
    h_re: &[f32],
    h_im: &[f32],
    re: &mut [f32; FFT_N],
    im: &mut [f32; FFT_N],
    head: usize,
    parts: usize,
    quiet_after: usize,
    scale: f32,
) -> Option<ConvolveOutcome> {
    if !supported() {
        return None;
    }
    let t = Fft2048Tables::global();
    // SAFETY: all slices are live with exact lengths; mutable buffers are exclusive.
    let rc = unsafe {
        victory_blood_dsp_convolve_step(
            input.as_ptr(),
            input.len(),
            output.as_mut_ptr(),
            output.len(),
            x_re.as_mut_ptr(),
            x_re.len(),
            x_im.as_mut_ptr(),
            x_im.len(),
            h_re.as_ptr(),
            h_re.len(),
            h_im.as_ptr(),
            h_im.len(),
            t.tw_re.as_ptr(),
            t.tw_re.len(),
            t.tw_im_fwd.as_ptr(),
            t.tw_im_fwd.len(),
            t.tw_im_inv.as_ptr(),
            t.tw_im_inv.len(),
            t.rev_a.as_ptr(),
            t.rev_a.len(),
            t.rev_b.as_ptr(),
            t.rev_b.len(),
            re.as_mut_ptr(),
            re.len(),
            im.as_mut_ptr(),
            im.len(),
            head as u64,
            parts as u64,
            quiet_after as u64,
            scale,
        )
    };
    match rc {
        1 => Some(ConvolveOutcome::Active),
        2 => Some(ConvolveOutcome::Quiet),
        3 => Some(ConvolveOutcome::Tail),
        _ => None,
    }
}

/// Replaces NaN and ±Inf with `0.0` (preserving `-0.0`).
#[inline]
pub fn sanitize_f32(src: &[f32], dst: &mut [f32]) -> bool {
    if !supported() || src.len() != dst.len() {
        return false;
    }
    // SAFETY: `src` and `dst` are live slices of equal length; `dst` is exclusive.
    unsafe { victory_blood_audio_sanitize_f32(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len()) == 1 }
}

/// Deinterleaves stereo `src` (`[L0, R0, L1, R1, ...]`) into `left` and `right`.
#[inline]
pub fn deinterleave_f32(src: &[f32], left: &mut [f32], right: &mut [f32]) -> bool {
    if !supported() || left.len() != right.len() || src.len() != left.len() * 2 {
        return false;
    }
    // SAFETY: all slices are live with exact lengths; `left` and `right` are exclusive.
    unsafe {
        victory_blood_audio_deinterleave_f32(
            src.as_ptr(),
            src.len(),
            left.as_mut_ptr(),
            left.len(),
            right.as_mut_ptr(),
            right.len(),
        ) == 1
    }
}

/// Applies headphone crossfeed in place over interleaved stereo `f32`.
#[inline]
pub fn crossfeed_f32(stereo: &mut [f32], bleed: f32, norm: f32) -> bool {
    if !supported() || !stereo.len().is_multiple_of(2) {
        return false;
    }
    // SAFETY: `stereo` is a live exclusive slice of even length.
    unsafe { victory_blood_audio_crossfeed_f32(stereo.as_mut_ptr(), stereo.len(), bleed, norm) == 1 }
}

/// Linear stereo resampler with NaN/Inf sanitization.
#[inline]
pub fn resample_stereo_f32(src: &[f32], src_rate: u32, dst_rate: u32, out: &mut [f32]) -> bool {
    if !supported() || src_rate == 0 || dst_rate == 0 || !src.len().is_multiple_of(2) || !out.len().is_multiple_of(2) {
        return false;
    }
    // SAFETY: `src` and `out` are live slices of even length; `out` is exclusive.
    unsafe {
        victory_blood_audio_resample_stereo_f32(
            src.as_ptr(),
            src.len(),
            src_rate,
            dst_rate,
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    }
}

#[cfg(test)]
#[path = "stream_dsp_tests.rs"]
mod tests;
