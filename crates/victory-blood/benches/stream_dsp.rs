//! 3-way benchmark for `stream_dsp` kernels: Live Rust (exact scalar code from `victory-hle`)
//! vs Matched Safe Rust (same AVX2 `portable_simd` algorithm, no unsafe) vs Blood (`stream_dsp.blood`).
//!
//! Run pinned on core 0:
//! `taskset -c 0 scripts/shell cargo bench --locked -p victory-blood --bench stream_dsp`
#![feature(portable_simd)]

use std::hint::black_box;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
use std::simd::{Select, Simd, f32x8, u32x8};
use std::time::Instant;
use victory_blood::stream_dsp::{self, ConvolveOutcome, FFT_B, FFT_N, Fft2048Tables};

const TURNS: usize = 300;
const ABS_MASK: u32 = 0x7fff_ffff;
const INF_BITS: u32 = 0x7f80_0000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale)
            .collect()
    }
}

struct LiveFft {
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u16>,
}

impl LiveFft {
    fn new() -> Self {
        let bits = FFT_N.trailing_zeros();
        let rev = (0..FFT_N)
            .map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16)
            .collect();
        let (cos, sin) = (0..FFT_N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / FFT_N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        Self { cos, sin, rev }
    }

    fn run(&self, re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], inverse: bool) {
        for (i, &rev) in self.rev.iter().enumerate() {
            let j = rev as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= FFT_N {
            let half = len / 2;
            let step = FFT_N / len;
            for start in (0..FFT_N).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            len *= 2;
        }
    }
}

#[inline(always)]
fn sanitize_live(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[allow(clippy::too_many_arguments)]
fn live_convolve(
    fft: &LiveFft,
    input: &[f32],
    output: &mut [f32],
    x_re: &mut [f32],
    x_im: &mut [f32],
    h_re: &[f32],
    h_im: &[f32],
    head: usize,
    parts: usize,
    scale: f32,
) {
    let slot = head * FFT_B;
    let mut re = [0f32; FFT_N];
    let mut im = [0f32; FFT_N];
    for (r, &v) in re.iter_mut().zip(input) {
        *r = sanitize_live(v);
    }
    fft.run(&mut re, &mut im, false);
    x_re[slot..slot + FFT_B].copy_from_slice(&re[..FFT_B]);
    x_im[slot..slot + FFT_B].copy_from_slice(&im[..FFT_B]);
    let mut yr = [0f32; FFT_N];
    let mut yi = [0f32; FFT_N];
    for k in 0..parts {
        let x = ((head + parts - k) % parts) * FFT_B;
        let h = k * FFT_B;
        let (xr, xi) = (&x_re[x..x + FFT_B], &x_im[x..x + FFT_B]);
        let (hr, hi) = (&h_re[h..h + FFT_B], &h_im[h..h + FFT_B]);
        for bin in 0..FFT_B {
            yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
            yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
        }
    }
    for bin in 1..FFT_B {
        yr[FFT_N - bin] = yr[bin];
        yi[FFT_N - bin] = -yi[bin];
    }
    yi[0] = 0.0;
    fft.run(&mut yr, &mut yi, true);
    for (o, &v) in output.iter_mut().zip(&yr[FFT_B..]) {
        *o = v * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matched_fft_avx2(t: &Fft2048Tables, re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], inverse: bool) {
    matched_fft(t, re, im, inverse);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn matched_convolve_avx2(
    t: &Fft2048Tables,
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
    scale: f32,
) {
    matched_convolve(t, input, output, x_re, x_im, h_re, h_im, re, im, head, parts, scale);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matched_sanitize_avx2(src: &[f32], dst: &mut [f32]) {
    matched_sanitize(src, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matched_deinterleave_avx2(src: &[f32], left: &mut [f32], right: &mut [f32]) {
    matched_deinterleave(src, left, right);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matched_crossfeed_avx2(stereo: &mut [f32], bleed: f32, norm: f32) {
    matched_crossfeed(stereo, bleed, norm);
}

#[inline(always)]
fn matched_fft_248(re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], tw_re: &[f32], tw_im: &[f32]) {
    let w2r = f32x8::splat(tw_re[0]);
    let w2i = f32x8::splat(tw_im[0]);
    let (r40, r41, i40, i41) = (tw_re[1], tw_re[2], tw_im[1], tw_im[2]);
    let w4r = f32x8::from_array([r40, r41, r40, r41, r40, r41, r40, r41]);
    let w4i = f32x8::from_array([i40, i41, i40, i41, i40, i41, i40, i41]);
    let (r80, r81, r82, r83) = (tw_re[3], tw_re[4], tw_re[5], tw_re[6]);
    let (i80, i81, i82, i83) = (tw_im[3], tw_im[4], tw_im[5], tw_im[6]);
    let w8r = f32x8::from_array([r80, r81, r82, r83, r80, r81, r82, r83]);
    let w8i = f32x8::from_array([i80, i81, i82, i83, i80, i81, i82, i83]);
    for s in (0..FFT_N).step_by(16) {
        let r0 = f32x8::from_slice(&re[s..]).to_array();
        let r1 = f32x8::from_slice(&re[s + 8..]).to_array();
        let i0 = f32x8::from_slice(&im[s..]).to_array();
        let i1 = f32x8::from_slice(&im[s + 8..]).to_array();
        let ar2 = f32x8::from_array([r0[0], r0[2], r0[4], r0[6], r1[0], r1[2], r1[4], r1[6]]);
        let ai2 = f32x8::from_array([i0[0], i0[2], i0[4], i0[6], i1[0], i1[2], i1[4], i1[6]]);
        let br2 = f32x8::from_array([r0[1], r0[3], r0[5], r0[7], r1[1], r1[3], r1[5], r1[7]]);
        let bi2 = f32x8::from_array([i0[1], i0[3], i0[5], i0[7], i1[1], i1[3], i1[5], i1[7]]);
        let tr2 = br2 * w2r - bi2 * w2i;
        let ti2 = br2 * w2i + bi2 * w2r;
        let (e2r, e2i) = ((ar2 + tr2).to_array(), (ai2 + ti2).to_array());
        let (o2r, o2i) = ((ar2 - tr2).to_array(), (ai2 - ti2).to_array());
        let ar4 = f32x8::from_array([e2r[0], o2r[0], e2r[2], o2r[2], e2r[4], o2r[4], e2r[6], o2r[6]]);
        let ai4 = f32x8::from_array([e2i[0], o2i[0], e2i[2], o2i[2], e2i[4], o2i[4], e2i[6], o2i[6]]);
        let br4 = f32x8::from_array([e2r[1], o2r[1], e2r[3], o2r[3], e2r[5], o2r[5], e2r[7], o2r[7]]);
        let bi4 = f32x8::from_array([e2i[1], o2i[1], e2i[3], o2i[3], e2i[5], o2i[5], e2i[7], o2i[7]]);
        let tr4 = br4 * w4r - bi4 * w4i;
        let ti4 = br4 * w4i + bi4 * w4r;
        let (p4r, p4i) = ((ar4 + tr4).to_array(), (ai4 + ti4).to_array());
        let (q4r, q4i) = ((ar4 - tr4).to_array(), (ai4 - ti4).to_array());
        let ar8 = f32x8::from_array([p4r[0], p4r[1], q4r[0], q4r[1], p4r[4], p4r[5], q4r[4], q4r[5]]);
        let ai8 = f32x8::from_array([p4i[0], p4i[1], q4i[0], q4i[1], p4i[4], p4i[5], q4i[4], q4i[5]]);
        let br8 = f32x8::from_array([p4r[2], p4r[3], q4r[2], q4r[3], p4r[6], p4r[7], q4r[6], q4r[7]]);
        let bi8 = f32x8::from_array([p4i[2], p4i[3], q4i[2], q4i[3], p4i[6], p4i[7], q4i[6], q4i[7]]);
        let tr8 = br8 * w8r - bi8 * w8i;
        let ti8 = br8 * w8i + bi8 * w8r;
        let (p8r, p8i) = ((ar8 + tr8).to_array(), (ai8 + ti8).to_array());
        let (q8r, q8i) = ((ar8 - tr8).to_array(), (ai8 - ti8).to_array());
        f32x8::from_array([p8r[0], p8r[1], p8r[2], p8r[3], q8r[0], q8r[1], q8r[2], q8r[3]]).copy_to_slice(&mut re[s..s + 8]);
        f32x8::from_array([p8r[4], p8r[5], p8r[6], p8r[7], q8r[4], q8r[5], q8r[6], q8r[7]]).copy_to_slice(&mut re[s + 8..s + 16]);
        f32x8::from_array([p8i[0], p8i[1], p8i[2], p8i[3], q8i[0], q8i[1], q8i[2], q8i[3]]).copy_to_slice(&mut im[s..s + 8]);
        f32x8::from_array([p8i[4], p8i[5], p8i[6], p8i[7], q8i[4], q8i[5], q8i[6], q8i[7]]).copy_to_slice(&mut im[s + 8..s + 16]);
    }
}

#[inline(always)]
fn matched_fft(t: &Fft2048Tables, re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], inverse: bool) {
    let tw_im = if inverse { &t.tw_im_inv } else { &t.tw_im_fwd };
    for (&i, &j) in t.rev_a.iter().zip(&t.rev_b) {
        re.swap(i as usize, j as usize);
        im.swap(i as usize, j as usize);
    }
    matched_fft_248(re, im, &t.tw_re, tw_im);
    let mut half = 8usize;
    while half <= FFT_B {
        let len = half * 2;
        let tw_off = half - 1;
        for start in (0..FFT_N).step_by(len) {
            for k in (0..half).step_by(8) {
                let (a, b) = (start + k, start + k + half);
                let wr = f32x8::from_slice(&t.tw_re[tw_off + k..]);
                let wi = f32x8::from_slice(&tw_im[tw_off + k..]);
                let ra = f32x8::from_slice(&re[a..]);
                let ia = f32x8::from_slice(&im[a..]);
                let rb = f32x8::from_slice(&re[b..]);
                let ib = f32x8::from_slice(&im[b..]);
                let br = rb * wr - ib * wi;
                let bi = rb * wi + ib * wr;
                (ra + br).copy_to_slice(&mut re[a..a + 8]);
                (ia + bi).copy_to_slice(&mut im[a..a + 8]);
                (ra - br).copy_to_slice(&mut re[b..b + 8]);
                (ia - bi).copy_to_slice(&mut im[b..b + 8]);
            }
        }
        half *= 2;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn matched_convolve(
    t: &Fft2048Tables,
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
    scale: f32,
) {
    let abs_m = u32x8::splat(ABS_MASK);
    let inf_b = u32x8::splat(INF_BITS);
    let zero = f32x8::splat(0.0);
    for i in (0..FFT_B).step_by(8) {
        let v = f32x8::from_slice(&input[i..]);
        let bits = v.to_bits();
        let fin = (bits & abs_m).simd_lt(inf_b);
        fin.select(v, zero).copy_to_slice(&mut re[i..i + 8]);
    }
    re[FFT_B..].fill(0.0);
    im.fill(0.0);
    matched_fft(t, re, im, false);
    let slot = head * FFT_B;
    x_re[slot..slot + FFT_B].copy_from_slice(&re[..FFT_B]);
    x_im[slot..slot + FFT_B].copy_from_slice(&im[..FFT_B]);
    re.fill(0.0);
    im.fill(0.0);
    let mut ring = head;
    for k in 0..parts {
        let x = ring * FFT_B;
        let h = k * FFT_B;
        for b in (0..FFT_B).step_by(16) {
            let xr0 = f32x8::from_slice(&x_re[x + b..]);
            let xi0 = f32x8::from_slice(&x_im[x + b..]);
            let hr0 = f32x8::from_slice(&h_re[h + b..]);
            let hi0 = f32x8::from_slice(&h_im[h + b..]);
            let yr0 = f32x8::from_slice(&re[b..]);
            let yi0 = f32x8::from_slice(&im[b..]);
            (yr0 + (xr0 * hr0 - xi0 * hi0)).copy_to_slice(&mut re[b..b + 8]);
            (yi0 + (xr0 * hi0 + xi0 * hr0)).copy_to_slice(&mut im[b..b + 8]);
            let xr1 = f32x8::from_slice(&x_re[x + b + 8..]);
            let xi1 = f32x8::from_slice(&x_im[x + b + 8..]);
            let hr1 = f32x8::from_slice(&h_re[h + b + 8..]);
            let hi1 = f32x8::from_slice(&h_im[h + b + 8..]);
            let yr1 = f32x8::from_slice(&re[b + 8..]);
            let yi1 = f32x8::from_slice(&im[b + 8..]);
            (yr1 + (xr1 * hr1 - xi1 * hi1)).copy_to_slice(&mut re[b + 8..b + 16]);
            (yi1 + (xr1 * hi1 + xi1 * hr1)).copy_to_slice(&mut im[b + 8..b + 16]);
        }
        ring = if ring == 0 { parts - 1 } else { ring - 1 };
    }
    im[0] = 0.0;
    for b in 1..FFT_B {
        re[FFT_N - b] = re[b];
        im[FFT_N - b] = -im[b];
    }
    matched_fft(t, re, im, true);
    let vs = f32x8::splat(scale);
    for i in (0..FFT_B).step_by(8) {
        (f32x8::from_slice(&re[FFT_B + i..]) * vs).copy_to_slice(&mut output[i..i + 8]);
    }
}

#[inline(always)]
fn matched_sanitize(src: &[f32], dst: &mut [f32]) {
    let abs_m = u32x8::splat(ABS_MASK);
    let inf_b = u32x8::splat(INF_BITS);
    let zero = f32x8::splat(0.0);
    let mut i = 0;
    while i + 8 <= src.len() {
        let v = f32x8::from_slice(&src[i..]);
        let fin = (v.to_bits() & abs_m).simd_lt(inf_b);
        fin.select(v, zero).copy_to_slice(&mut dst[i..i + 8]);
        i += 8;
    }
    while i < src.len() {
        dst[i] = sanitize_live(src[i]);
        i += 1;
    }
}

#[inline(always)]
fn matched_deinterleave(src: &[f32], left: &mut [f32], right: &mut [f32]) {
    let frames = left.len();
    let mut f = 0;
    while f + 8 <= frames {
        let a = f32x8::from_slice(&src[f * 2..]).to_array();
        let b = f32x8::from_slice(&src[f * 2 + 8..]).to_array();
        Simd::from_array([a[0], a[2], a[4], a[6], b[0], b[2], b[4], b[6]]).copy_to_slice(&mut left[f..f + 8]);
        Simd::from_array([a[1], a[3], a[5], a[7], b[1], b[3], b[5], b[7]]).copy_to_slice(&mut right[f..f + 8]);
        f += 8;
    }
    while f < frames {
        left[f] = src[f * 2];
        right[f] = src[f * 2 + 1];
        f += 1;
    }
}

#[inline(always)]
fn matched_crossfeed(stereo: &mut [f32], bleed: f32, norm: f32) {
    let vb = f32x8::splat(bleed);
    let vn = f32x8::splat(norm);
    let mut i = 0;
    while i + 8 <= stereo.len() {
        let v = f32x8::from_slice(&stereo[i..]);
        let a = v.to_array();
        let sw = f32x8::from_array([a[1], a[0], a[3], a[2], a[5], a[4], a[7], a[6]]);
        ((v + vb * sw) * vn).copy_to_slice(&mut stereo[i..i + 8]);
        i += 8;
    }
    while i + 1 < stereo.len() {
        let (l, r) = (stereo[i], stereo[i + 1]);
        stereo[i] = (l + bleed * r) * norm;
        stereo[i + 1] = (r + bleed * l) * norm;
        i += 2;
    }
}

fn race(name: &str, calls: usize, mut f: impl FnMut(usize)) {
    let mut t: [Vec<f64>; 3] = Default::default();
    for turn in 0..TURNS {
        for i in 0..3 {
            let s = (i + turn) % 3;
            let start = Instant::now();
            f(s);
            t[s].push(start.elapsed().as_nanos() as f64 / calls as f64);
        }
    }
    let stats = t.map(|mut v| {
        v.sort_by(f64::total_cmp);
        (v[0], v[v.len() / 2])
    });
    let fmt = |s: (f64, f64)| format!("{:.1} ({:.1})", s.0, s.1);
    println!(
        "{name:<22} {:>18} {:>18} {:>18} {:>8.2}x {:>8.2}x",
        fmt(stats[0]),
        fmt(stats[1]),
        fmt(stats[2]),
        stats[0].1 / stats[2].1,
        stats[1].1 / stats[2].1,
    );
}

fn main() {
    assert!(stream_dsp::supported(), "requires AVX2+BMI1+BMI2");
    println!(
        "stream_dsp 3-way (ns, min (median) of {TURNS} turns; target avx2: {})",
        cfg!(target_feature = "avx2")
    );
    println!(
        "{:<22} {:>18} {:>18} {:>18} {:>9} {:>9}",
        "kernel", "live Rust", "matched Rust", "Blood", "vs live", "vs match"
    );
    let mut rng = Rng(0x5eed_1234_abcd_9876);
    let live_fft = LiveFft::new();
    let tbl = Fft2048Tables::global();

    // 1. FFT-2048 forward
    let re_in = rng.floats(FFT_N, 4.0);
    let im_in = rng.floats(FFT_N, 4.0);
    let mut re_o = [(); 3].map(|()| [0f32; FFT_N]);
    let mut im_o = [(); 3].map(|()| [0f32; FFT_N]);
    race("fft2048 fwd", 16, |s| {
        for _ in 0..16 {
            re_o[s].copy_from_slice(&re_in);
            im_o[s].copy_from_slice(&im_in);
            match s {
                0 => live_fft.run(&mut re_o[0], &mut im_o[0], false),
                1 => {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `stream_dsp::supported()` verified AVX2.
                    unsafe { matched_fft_avx2(tbl, &mut re_o[1], &mut im_o[1], false) }
                    #[cfg(not(target_arch = "x86_64"))]
                    matched_fft(tbl, &mut re_o[1], &mut im_o[1], false);
                }
                _ => assert!(stream_dsp::fft2048(&mut re_o[2], &mut im_o[2], false)),
            }
            black_box(&re_o[s]);
            black_box(&im_o[s]);
        }
    });
    assert!(re_o[0].iter().zip(&re_o[2]).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(re_o[0].iter().zip(&re_o[1]).all(|(a, b)| a.to_bits() == b.to_bits()));

    // 2. Full convolve_step across realistic reverb partition counts
    let scale = 2.0_f32 / FFT_N as f32;
    let input = rng.floats(FFT_B, 2.0);
    for parts in [8usize, 32, 96] {
        let h_re = rng.floats(parts * FFT_B, 1.0);
        let h_im = rng.floats(parts * FFT_B, 1.0);
        let x_init_r = rng.floats(parts * FFT_B, 1.0);
        let x_init_i = rng.floats(parts * FFT_B, 1.0);
        let mut x_re = [(); 3].map(|()| x_init_r.clone());
        let mut x_im = [(); 3].map(|()| x_init_i.clone());
        let mut outs = [(); 3].map(|()| vec![0f32; FFT_B]);
        let mut re_s = [0f32; FFT_N];
        let mut im_s = [0f32; FFT_N];
        let mut re_b = [0f32; FFT_N];
        let mut im_b = [0f32; FFT_N];
        let head = parts / 2;
        race(&format!("convolve p={parts}"), 4, |s| {
            for _ in 0..4 {
                match s {
                    0 => live_convolve(&live_fft, &input, &mut outs[0], &mut x_re[0], &mut x_im[0], &h_re, &h_im, head, parts, scale),
                    1 => {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: `stream_dsp::supported()` verified AVX2.
                        unsafe { matched_convolve_avx2(tbl, &input, &mut outs[1], &mut x_re[1], &mut x_im[1], &h_re, &h_im, &mut re_s, &mut im_s, head, parts, scale) }
                        #[cfg(not(target_arch = "x86_64"))]
                        matched_convolve(tbl, &input, &mut outs[1], &mut x_re[1], &mut x_im[1], &h_re, &h_im, &mut re_s, &mut im_s, head, parts, scale);
                    }
                    _ => assert_eq!(
                        stream_dsp::convolve_step(&input, &mut outs[2], &mut x_re[2], &mut x_im[2], &h_re, &h_im, &mut re_b, &mut im_b, head, parts, 0, scale),
                        Some(ConvolveOutcome::Active)
                    ),
                }
                black_box(&outs[s]);
            }
        });
        assert!(outs[0].iter().zip(&outs[2]).all(|(a, b)| a.to_bits() == b.to_bits()), "convolve p={parts} Blood mismatch");
        assert!(outs[0].iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits()), "convolve p={parts} matched mismatch");
    }

    // 3. Audio helpers (typical 10 ms / 48 kHz = 480 stereo frames = 960 floats; Opus = 960 stereo frames)
    let src960 = rng.floats(960, 2.0);
    let mut dst960 = [(); 3].map(|()| vec![0f32; 960]);
    race("sanitize 960f", 64, |s| {
        for _ in 0..64 {
            match s {
                0 => {
                    for (d, &v) in dst960[0].iter_mut().zip(&src960) {
                        *d = sanitize_live(v);
                    }
                }
                1 => {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `stream_dsp::supported()` verified AVX2.
                    unsafe { matched_sanitize_avx2(&src960, &mut dst960[1]) }
                    #[cfg(not(target_arch = "x86_64"))]
                    matched_sanitize(&src960, &mut dst960[1]);
                }
                _ => assert!(stream_dsp::sanitize_f32(&src960, &mut dst960[2])),
            }
            black_box(&dst960[s]);
        }
    });
    assert!(dst960[0].iter().zip(&dst960[2]).all(|(a, b)| a.to_bits() == b.to_bits()));

    let st1920 = rng.floats(1920, 2.0);
    let mut l_o = [(); 3].map(|()| vec![0f32; 960]);
    let mut r_o = [(); 3].map(|()| vec![0f32; 960]);
    race("deinterleave 960fr", 64, |s| {
        for _ in 0..64 {
            match s {
                0 => {
                    for (i, f) in st1920.as_chunks::<2>().0.iter().enumerate() {
                        l_o[0][i] = f[0];
                        r_o[0][i] = f[1];
                    }
                }
                1 => {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `stream_dsp::supported()` verified AVX2.
                    unsafe { matched_deinterleave_avx2(&st1920, &mut l_o[1], &mut r_o[1]) }
                    #[cfg(not(target_arch = "x86_64"))]
                    matched_deinterleave(&st1920, &mut l_o[1], &mut r_o[1]);
                }
                _ => assert!(stream_dsp::deinterleave_f32(&st1920, &mut l_o[2], &mut r_o[2])),
            }
            black_box(&l_o[s]);
            black_box(&r_o[s]);
        }
    });
    assert!(l_o[0].iter().zip(&l_o[2]).all(|(a, b)| a.to_bits() == b.to_bits()));

    let bleed = 0.28_f32;
    let norm = 1.0_f32 / (1.0_f32 + bleed);
    let mut cf = [(); 3].map(|()| src960.clone());
    race("crossfeed 480fr", 64, |s| {
        for _ in 0..64 {
            cf[s].copy_from_slice(&src960);
            match s {
                0 => {
                    for f in cf[0].as_chunks_mut::<2>().0 {
                        let (l, r) = (f[0], f[1]);
                        f[0] = (l + bleed * r) * norm;
                        f[1] = (r + bleed * l) * norm;
                    }
                }
                1 => {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `stream_dsp::supported()` verified AVX2.
                    unsafe { matched_crossfeed_avx2(&mut cf[1], bleed, norm) }
                    #[cfg(not(target_arch = "x86_64"))]
                    matched_crossfeed(&mut cf[1], bleed, norm);
                }
                _ => assert!(stream_dsp::crossfeed_f32(&mut cf[2], bleed, norm)),
            }
            black_box(&cf[s]);
        }
    });
    assert!(cf[0].iter().zip(&cf[2]).all(|(a, b)| a.to_bits() == b.to_bits()));

    // 4. Stereo linear resample (44.1 kHz -> 48 kHz, 441 frames -> 480 frames)
    let rs_src = rng.floats(441 * 2, 2.0);
    let (sr, dr) = (44_100u32, 48_000u32);
    let dst_frames = (441u64 * u64::from(dr)).div_ceil(u64::from(sr)) as usize;
    let mut rs_out = [(); 3].map(|()| vec![0f32; dst_frames * 2]);
    let step = f64::from(sr) / f64::from(dr);
    race("resample 44.1->48k", 32, |s| {
        for _ in 0..32 {
            match s {
                0 | 1 => {
                    for df in 0..dst_frames {
                        let pos = df as f64 * step;
                        let i0 = (pos as usize).min(440);
                        let i1 = (i0 + 1).min(440);
                        let frac = (pos - i0 as f64) as f32;
                        for c in 0..2 {
                            let a = sanitize_live(rs_src[i0 * 2 + c]);
                            let b = sanitize_live(rs_src[i1 * 2 + c]);
                            rs_out[s][df * 2 + c] = a + (b - a) * frac;
                        }
                    }
                }
                _ => assert!(stream_dsp::resample_stereo_f32(&rs_src, sr, dr, &mut rs_out[2])),
            }
            black_box(&rs_out[s]);
        }
    });
    assert!(rs_out[0].iter().zip(&rs_out[2]).all(|(a, b)| a.to_bits() == b.to_bits()));
}
