//! Safe wrapper of `blood/kernels/xma_imdct.blood`: the arithmetic of the XMA2 decoder, bit for bit.

use std::f64::consts::PI;
use std::sync::OnceLock;
use victory_formats::xma::Kernels;

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_xma_imdct(
        input: *const f32,
        input_len: usize,
        out: *mut f32,
        out_len: usize,
        rot: *const f64,
        rot_len: usize,
        tw: *const f64,
        tw_len: usize,
        a: *mut f64,
        a_len: usize,
        b: *mut f64,
        b_len: usize,
        scale: f32,
    ) -> u32;
    fn victory_blood_xma_window(block: *mut f32, block_len: usize, window: *const f32, window_len: usize) -> u32;
    fn victory_blood_xma_pcm1(l: *const f32, l_len: usize, out: *mut i16, out_len: usize) -> u32;
    fn victory_blood_xma_pcm2(
        l: *const f32,
        l_len: usize,
        r: *const f32,
        r_len: usize,
        out: *mut i16,
        out_len: usize,
    ) -> u32;
}

/// The Blood kernels where this processor has what the library is built for (x86-64-v3), else `None`.
pub fn kernels() -> Option<&'static Kernels> {
    static BLOOD: Kernels = Kernels { imdct, window, pcm };
    (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2"))
        .then_some(&BLOOD)
}

/// The rotations of one size, worked out as `victory_formats::xma` does.
pub struct Tables {
    /// Before the transform (real, imaginary), then after it.
    pub rot: Vec<f64>,
    /// The stage of half length `l` at `l`; real, then imaginary.
    pub tw: Vec<f64>,
}

impl Tables {
    fn new(n: usize) -> Self {
        let m = n / 2;
        let mut rot = vec![0.0; 4 * m];
        let mut tw = vec![0.0; 2 * m];
        for k in 0..m {
            (rot[m + k], rot[k]) = (-PI * k as f64 / n as f64).sin_cos();
            (rot[3 * m + k], rot[2 * m + k]) = (-PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
        }
        let mut l = 1;
        while l < m {
            let (ws, wc) = (-2.0 * PI / (2 * l) as f64).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..l {
                (tw[l + k], tw[m + l + k]) = (cr, ci);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            l *= 2;
        }
        Self { rot, tw }
    }

    /// The tables of 128, 256 or 512 samples.
    pub fn of(n: usize) -> Option<&'static Self> {
        static TABLES: OnceLock<[Tables; 3]> = OnceLock::new();
        let at = [128, 256, 512].iter().position(|&size| size == n)?;
        Some(&TABLES.get_or_init(|| [128, 256, 512].map(Tables::new))[at])
    }
}

fn imdct(input: &[f32], out: &mut [f32], scale: f32) {
    match (input.len(), Tables::of(input.len())) {
        (128, Some(t)) => imdct_n::<128>(input, out, t, scale),
        (256, Some(t)) => imdct_n::<256>(input, out, t, scale),
        (512, Some(t)) => imdct_n::<512>(input, out, t, scale),
        _ => (victory_formats::xma::RUST.imdct)(input, out, scale),
    }
}

fn imdct_n<const N: usize>(input: &[f32], out: &mut [f32], t: &Tables, scale: f32) {
    let (mut a, mut b) = ([0f64; N], [0f64; N]);
    // SAFETY: live slices with their lengths, the three written ones exclusive; `kernels` asked for the features.
    let done = unsafe {
        victory_blood_xma_imdct(
            input.as_ptr(),
            input.len(),
            out.as_mut_ptr(),
            out.len(),
            t.rot.as_ptr(),
            t.rot.len(),
            t.tw.as_ptr(),
            t.tw.len(),
            a.as_mut_ptr(),
            N,
            b.as_mut_ptr(),
            N,
            scale,
        )
    };
    assert_eq!(done, 1, "an inverse MDCT of {N} coefficients to {} samples", out.len());
}

fn window(block: &mut [f32], window: &[f32]) {
    // SAFETY: as above.
    let done = unsafe { victory_blood_xma_window(block.as_mut_ptr(), block.len(), window.as_ptr(), window.len()) };
    assert_eq!(done, 1, "a window of {} over {} samples", window.len(), block.len());
}

fn pcm(left: &[f32], right: Option<&[f32]>, out: &mut Vec<i16>) {
    let at = out.len();
    out.resize(at + left.len() * (1 + usize::from(right.is_some())), 0);
    let to = &mut out[at..];
    // SAFETY: as above.
    let done = unsafe {
        match right {
            None => victory_blood_xma_pcm1(left.as_ptr(), left.len(), to.as_mut_ptr(), to.len()),
            Some(r) => {
                victory_blood_xma_pcm2(left.as_ptr(), left.len(), r.as_ptr(), r.len(), to.as_mut_ptr(), to.len())
            }
        }
    };
    assert_eq!(done, 1, "PCM of {} samples", left.len());
}

#[cfg(test)]
#[path = "xma_tests.rs"]
mod tests;
