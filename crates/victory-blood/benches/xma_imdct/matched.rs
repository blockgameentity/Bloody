//! The algorithm of `blood/kernels/xma_imdct.blood` in safe Rust with `portable_simd`: the same passes, constants for
//! the sizes, and AVX2 for these functions alone, as the Blood library has it.

use std::arch::x86_64::_mm256_cvttps_epi32;
use std::simd::prelude::*;
use std::simd::{ToBytes, simd_swizzle};
use victory_blood::xma::Tables;
use victory_formats::xma::{Kernels, RUST};

type D = Simd<f64, 4>;
type F = Simd<f32, 8>;

/// Only for a processor with AVX2.
pub static MATCHED: Kernels = Kernels { imdct, window, pcm };

fn imdct(input: &[f32], out: &mut [f32], scale: f32) {
    let Some(t) = Tables::of(input.len()) else { return (RUST.imdct)(input, out, scale) };
    // SAFETY: `main` asked for AVX2.
    unsafe {
        match input.len() {
            128 => imdct_m::<64, 128, 256>(sized(input), sized_mut(out), sized(&t.rot), sized(&t.tw), scale),
            256 => imdct_m::<128, 256, 512>(sized(input), sized_mut(out), sized(&t.rot), sized(&t.tw), scale),
            _ => imdct_m::<256, 512, 1024>(sized(input), sized_mut(out), sized(&t.rot), sized(&t.tw), scale),
        }
    }
}

fn window(block: &mut [f32], window: &[f32]) {
    // SAFETY: as above.
    unsafe {
        match window.len() {
            128 => window_n::<128>(sized_mut(block), sized(window)),
            256 => window_n::<256>(sized_mut(block), sized(window)),
            _ => window_n::<512>(sized_mut(block), sized(window)),
        }
    }
}

fn pcm(l: &[f32], r: Option<&[f32]>, out: &mut Vec<i16>) {
    let at = out.len();
    out.resize(at + l.len() * (1 + usize::from(r.is_some())), 0);
    // SAFETY: as above.
    unsafe {
        match r {
            None => pcm1(l, &mut out[at..]),
            Some(r) => pcm2(l, r, &mut out[at..]),
        }
    }
}

fn sized<T, const N: usize>(v: &[T]) -> &[T; N] {
    v.try_into().unwrap()
}

fn sized_mut<T, const N: usize>(v: &mut [T]) -> &mut [T; N] {
    v.try_into().unwrap()
}

#[inline(always)]
fn at(x: &[f64], i: usize) -> D {
    D::from_slice(&x[i..i + 4])
}

#[inline(always)]
fn put(v: D, y: &mut [f64], i: usize) {
    v.copy_to_slice(&mut y[i..i + 4]);
}

#[inline(always)]
fn mul(ar: D, ai: D, br: D, bi: D) -> (D, D) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

#[inline(always)]
fn weave(e: D, o: D) -> F {
    simd_swizzle!(e.cast::<f32>(), o.cast::<f32>(), [0, 7, 1, 6, 2, 5, 3, 4])
}

/// The two butterflies of a stage and the two of the next.
#[inline(always)]
fn four(x: &[f64], m: usize, i: usize, w1: (D, D), w2: (D, D), w3: (D, D)) -> [(D, D); 4] {
    let q = m / 4;
    let (ar, ai) = (at(x, i), at(x, m + i));
    let (cr, ci) = (at(x, i + q), at(x, m + i + q));
    let (tr, ti) = mul(at(x, i + 2 * q), at(x, m + i + 2 * q), w1.0, w1.1);
    let (ur, ui) = mul(at(x, i + 3 * q), at(x, m + i + 3 * q), w1.0, w1.1);
    let (p0r, p0i, p1r, p1i) = (ar + tr, ai + ti, ar - tr, ai - ti);
    let (vr, vi) = mul(cr + ur, ci + ui, w2.0, w2.1);
    let (zr, zi) = mul(cr - ur, ci - ui, w3.0, w3.1);
    [(p0r + vr, p0i + vi), (p1r + zr, p1i + zi), (p0r - vr, p0i - vi), (p1r - zr, p1i - zi)]
}

#[inline(always)]
fn columns(v: [D; 4], y: &mut [f64], i: usize) {
    let (a, b) = (simd_swizzle!(v[0], v[1], [0, 4, 2, 6]), simd_swizzle!(v[0], v[1], [1, 5, 3, 7]));
    let (c, d) = (simd_swizzle!(v[2], v[3], [0, 4, 2, 6]), simd_swizzle!(v[2], v[3], [1, 5, 3, 7]));
    put(simd_swizzle!(a, c, [0, 1, 4, 5]), y, i);
    put(simd_swizzle!(b, d, [0, 1, 4, 5]), y, i + 4);
    put(simd_swizzle!(a, c, [2, 3, 6, 7]), y, i + 8);
    put(simd_swizzle!(b, d, [2, 3, 6, 7]), y, i + 12);
}

#[inline(always)]
fn radix4<const M: usize, const N: usize, const L: usize>(x: &[f64; N], y: &mut [f64; N], tw: &[f64; N]) {
    for j in (0..M / 4).step_by(L) {
        for k in (0..L).step_by(4) {
            let w = |s: usize| (at(tw, s * L + k), at(tw, M + s * L + k));
            for (s, (re, im)) in four(x, M, j + k, w(1), w(2), w(3)).into_iter().enumerate() {
                put(re, y, 4 * j + k + s * L);
                put(im, y, M + 4 * j + k + s * L);
            }
        }
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn imdct_m<const M: usize, const N: usize, const R: usize>(
    input: &[f32; N],
    out: &mut [f32; N],
    rot: &[f64; R],
    tw: &[f64; N],
    scale: f32,
) {
    let (mut a, mut b) = ([0f64; N], [0f64; N]);
    for k in (0..M / 2).step_by(4) {
        let h = M - 4 - k;
        let lo = F::from_slice(&input[2 * k..2 * k + 8]);
        let hi = F::from_slice(&input[2 * h..2 * h + 8]);
        for (k, lo, hi) in [(k, lo, hi), (h, hi, lo)] {
            let even = simd_swizzle!(lo, [0, 2, 4, 6]).cast::<f64>();
            let odd = simd_swizzle!(hi, [7, 5, 3, 1]).cast::<f64>();
            let (re, im) = mul(even, odd, at(rot, k), at(rot, M + k));
            put(re, &mut a, k);
            put(im, &mut a, M + k);
        }
    }
    let w = |s: usize| (D::splat(tw[s]), D::splat(tw[M + s]));
    for j in (0..M / 4).step_by(4) {
        let v = four(&a, M, j, w(1), w(2), w(3));
        columns(v.map(|v| v.0), &mut b, 4 * j);
        columns(v.map(|v| v.1), &mut b, M + 4 * j);
    }
    radix4::<M, N, 4>(&b, &mut a, tw);
    radix4::<M, N, 16>(&a, &mut b, tw);
    let x = match M {
        64 => &b,
        128 => {
            for k in (0..M / 2).step_by(4) {
                let l = M / 2;
                let (ar, ai) = (at(&b, k), at(&b, M + k));
                let (tr, ti) = mul(at(&b, l + k), at(&b, M + l + k), at(tw, l + k), at(tw, M + l + k));
                put(ar + tr, &mut a, k);
                put(ai + ti, &mut a, M + k);
                put(ar - tr, &mut a, l + k);
                put(ai - ti, &mut a, M + l + k);
            }
            &a
        }
        _ => {
            radix4::<M, N, 64>(&b, &mut a, tw);
            &a
        }
    };
    let scale = F::splat(scale);
    for k in (0..M / 2).step_by(4) {
        let h = M - 4 - k;
        let (wr, wi) = mul(at(x, k), at(x, M + k), at(rot, 2 * M + k), at(rot, 3 * M + k));
        let (wr2, wi2) = mul(at(x, h), at(x, M + h), at(rot, 2 * M + h), at(rot, 3 * M + h));
        (weave(-wi, wr2) * scale).copy_to_slice(&mut out[2 * k..2 * k + 8]);
        (weave(-wi2, wr) * scale).copy_to_slice(&mut out[2 * h..2 * h + 8]);
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn window_n<const N: usize>(block: &mut [f32; N], window: &[f32; N]) {
    for k in (0..N / 2).step_by(8) {
        let h = N - 8 - k;
        let s0 = F::from_slice(&block[k..k + 8]);
        let s1 = F::from_slice(&block[h..h + 8]).reverse();
        let wi = F::from_slice(&window[k..k + 8]);
        let wj = F::from_slice(&window[h..h + 8]).reverse();
        (s0 * wj - s1 * wi).copy_to_slice(&mut block[k..k + 8]);
        (s0 * wi + s1 * wj).reverse().copy_to_slice(&mut block[h..h + 8]);
    }
}

/// `_mm256_cvttps_epi32` and not `cast`, which `portable_simd` does one lane at a time. A NaN becomes `i32::MIN`, whose low
/// half is the 0 it should be.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rounded(v: &[f32; 8]) -> Simd<i32, 8> {
    let x = F::from_array(*v) * F::splat(32768.0);
    let (lo, hi) = (F::splat(-32768.0), F::splat(32767.0));
    let x = x.simd_lt(lo).select(lo, x);
    let x = x.simd_gt(hi).select(hi, x);
    let half = F::splat(0.49999997);
    _mm256_cvttps_epi32((x + x.simd_lt(F::splat(0.0)).select(-half, half)).into()).into()
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn pcm1(l: &[f32], out: &mut [i16]) {
    for (l, out) in l.as_chunks::<8>().0.iter().zip(out.as_chunks_mut::<8>().0) {
        *out = rounded(l).cast::<i16>().to_array();
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn pcm2(l: &[f32], r: &[f32], out: &mut [i16]) {
    let pairs = l.as_chunks::<8>().0.iter().zip(r.as_chunks::<8>().0);
    for ((l, r), out) in pairs.zip(out.as_chunks_mut::<16>().0) {
        let w = (rounded(l) & Simd::splat(0xffff)) | (rounded(r) << Simd::splat(16));
        *out = Simd::<i16, 16>::from_ne_bytes(w.to_ne_bytes()).to_array();
    }
}
