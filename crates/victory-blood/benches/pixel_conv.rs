//! Batch pixel format conversion benchmark: live `victory_formats::pixel` loop vs
//! matched safe Rust (AVX2/FMA/F16C) vs 100%-safe Blood AVX2 (`blood/kernels/pixel_conv.blood`).
//!
//! Pinned to a P-core, alternating rounds across 4K, 64K, and 2M pixels.
#![feature(portable_simd)]

use std::arch::x86_64::{
    _mm_loadl_epi64, _mm_loadu_si128, _mm_storeu_si128, _mm256_add_ps, _mm256_cvtepi32_ps,
    _mm256_cvtepu8_epi32, _mm256_cvtph_ps, _mm256_cvtps_ph, _mm256_cvttps_epi32, _mm256_fmadd_ps,
    _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_packus_epi16,
    _mm256_packus_epi32, _mm256_permutevar8x32_epi32, _mm256_set1_ps, _mm256_setr_epi32,
    _mm256_setzero_ps, _mm256_storeu_si256,
};
use std::hint::black_box;
use std::simd::StdFloat;
use std::simd::prelude::*;
use std::time::Instant;
use victory_blood::pixel_conv;
use victory_formats::pixel;

const INV255: f32 = 1.0 / 255.0;
const INV1023: f32 = 1.0 / 1023.0;
const INV3: f32 = 1.0 / 3.0;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }
}

fn pin_p_core() {
    #[cfg(target_os = "linux")]
    // SAFETY: valid CPU set pinned to logical CPU 0 (P-core on i7-14700K).
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[inline(never)]
fn ref_f16_to_f32(half: u16) -> f32 {
    let sign = u32::from(half >> 15) << 31;
    let exp = u32::from((half >> 10) & 0x1F);
    let mant = u32::from(half & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x3FF) << 13))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline(never)]
fn ref_f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return if mant == 0 { sign | 0x7C00 } else { sign | 0x7E00 | ((mant >> 13) as u16) };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let sig = mant | 0x80_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let mut h = sig >> shift;
        let rem = sig & rem_mask;
        if rem > half_lsb || (rem == half_lsb && (h & 1) != 0) {
            h += 1;
        }
        return sign | (h as u16);
    }
    let mut h = ((unbiased + 15) as u32) << 10 | (mant >> 13);
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
        if h >= 0x7C00 {
            return sign | 0x7C00;
        }
    }
    sign | (h as u16)
}

#[inline(always)]
#[target_feature(enable = "avx2,fma")]
fn div_exact_x8(fi: f32x8, inv: f32x8, neg_denom: f32x8) -> f32x8 {
    let q = fi * inv;
    let r = q.mul_add(neg_denom, fi);
    r.mul_add(inv, q)
}

// --- Live Rust baselines ---
#[inline(never)]
fn live_rgba8_to_f32(src: &[u8], dst: &mut [f32]) {
    for (o, &b) in dst.iter_mut().zip(src.iter()) {
        *o = pixel::unorm8(b);
    }
}
#[inline(never)]
fn live_f32_to_rgba8(src: &[f32], dst: &mut [u8]) {
    for (o, &v) in dst.iter_mut().zip(src.iter()) {
        *o = ((v * 255.0).clamp(0.0, 255.0) + 0.5) as u8;
    }
}
#[inline(never)]
fn live_srgb8_to_f32(src: &[u8], dst: &mut [f32]) {
    for (o, &b) in dst.iter_mut().zip(src.iter()) {
        *o = pixel::srgb8_decode(b);
    }
}
#[inline(never)]
fn live_f16_to_f32(src: &[u16], dst: &mut [f32]) {
    for (o, &h) in dst.iter_mut().zip(src.iter()) {
        *o = ref_f16_to_f32(h);
    }
}
#[inline(never)]
fn live_f32_to_f16(src: &[f32], dst: &mut [u16]) {
    for (o, &v) in dst.iter_mut().zip(src.iter()) {
        *o = ref_f32_to_f16(v);
    }
}
#[inline(never)]
fn live_r11g11b10f_to_rgba32f(src: &[u32], dst: &mut [f32]) {
    for (&p, out) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
        let [r, g, b] = pixel::r11g11b10(p);
        out[0] = r;
        out[1] = g;
        out[2] = b;
        out[3] = 1.0;
    }
}
#[inline(never)]
fn live_r10g10b10a2_to_rgba32f(src: &[u32], dst: &mut [f32]) {
    for (&p, out) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
        out[0] = (p & 0x3ff) as f32 / 1023.0;
        out[1] = ((p >> 10) & 0x3ff) as f32 / 1023.0;
        out[2] = ((p >> 20) & 0x3ff) as f32 / 1023.0;
        out[3] = (p >> 30) as f32 / 3.0;
    }
}
#[inline(never)]
fn live_r9g9b9e5_to_rgba32f(src: &[u32], dst: &mut [f32]) {
    for (&p, out) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
        let [r, g, b] = pixel::r9g9b9e5(p);
        out[0] = r;
        out[1] = g;
        out[2] = b;
        out[3] = 1.0;
    }
}

// --- Matched best-in-class Rust AVX2/FMA/F16C baselines (same batch widths as Blood) ---
#[target_feature(enable = "avx2,fma")]
fn fast_rgba8_to_f32(src: &[u8], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let inv = _mm256_set1_ps(INV255);
    let neg = _mm256_set1_ps(-255.0);
    let (s_chunks, s_rem) = src.as_chunks::<32>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        for k in 0..4 {
            // SAFETY: `s[k*8..]` has 8 bytes.
            let b = unsafe { _mm_loadl_epi64(s.as_ptr().add(k * 8).cast()) };
            let fi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
            let q = _mm256_mul_ps(fi, inv);
            let r = _mm256_fmadd_ps(q, neg, fi);
            let exact: f32x8 = _mm256_fmadd_ps(r, inv, q).into();
            exact.copy_to_slice(&mut d[k * 8..k * 8 + 8]);
        }
    }
    for (o, &b) in d_rem.iter_mut().zip(s_rem.iter()) {
        *o = pixel::unorm8(b);
    }
}

#[target_feature(enable = "avx2")]
fn fast_f32_to_rgba8(src: &[f32], dst: &mut [u8]) {
    let n = src.len().min(dst.len());
    let scale = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let zero = _mm256_setzero_ps();
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut i = 0;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n <= min(src.len(), dst.len())`.
        unsafe {
            let p = src.as_ptr().add(i);
            let c0 = _mm256_add_ps(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p), scale), zero), scale), half);
            let c1 = _mm256_add_ps(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(8)), scale), zero), scale), half);
            let c2 = _mm256_add_ps(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(16)), scale), zero), scale), half);
            let c3 = _mm256_add_ps(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(24)), scale), zero), scale), half);
            let q0 = _mm256_cvttps_epi32(c0);
            let q1 = _mm256_cvttps_epi32(c1);
            let q2 = _mm256_cvttps_epi32(c2);
            let q3 = _mm256_cvttps_epi32(c3);
            let out = _mm256_permutevar8x32_epi32(
                _mm256_packus_epi16(_mm256_packus_epi32(q0, q1), _mm256_packus_epi32(q2, q3)),
                perm,
            );
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), out);
        }
        i += 32;
    }
    while i < n {
        dst[i] = ((src[i] * 255.0).clamp(0.0, 255.0) + 0.5) as u8;
        i += 1;
    }
}

#[inline(never)]
fn fast_srgb8_to_f32(src: &[u8], dst: &mut [f32], lut: &[f32; 256]) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let (s_chunks, s_rem) = src.as_chunks::<32>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        for k in 0..4 {
            let o = k * 8;
            let v = f32x8::from_array([
                lut[s[o] as usize], lut[s[o + 1] as usize],
                lut[s[o + 2] as usize], lut[s[o + 3] as usize],
                lut[s[o + 4] as usize], lut[s[o + 5] as usize],
                lut[s[o + 6] as usize], lut[s[o + 7] as usize],
            ]);
            v.copy_to_slice(&mut d[o..o + 8]);
        }
    }
    for (o, &b) in d_rem.iter_mut().zip(s_rem.iter()) {
        *o = lut[b as usize];
    }
}

#[target_feature(enable = "avx2,f16c")]
fn fast_f16_to_f32(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let (s_chunks, s_rem) = src.as_chunks::<16>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        // SAFETY: `s` has 16 `u16` (32 bytes).
        let h0 = unsafe { _mm_loadu_si128(s.as_ptr().cast()) };
        let h1 = unsafe { _mm_loadu_si128(s.as_ptr().add(8).cast()) };
        f32x8::from(_mm256_cvtph_ps(h0)).copy_to_slice(&mut d[0..8]);
        f32x8::from(_mm256_cvtph_ps(h1)).copy_to_slice(&mut d[8..16]);
    }
    for (o, &h) in d_rem.iter_mut().zip(s_rem.iter()) {
        *o = ref_f16_to_f32(h);
    }
}

#[target_feature(enable = "avx2,f16c")]
fn fast_f32_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let (s_chunks, s_rem) = src.as_chunks::<16>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let f0 = f32x8::from_slice(&s[0..8]);
        let f1 = f32x8::from_slice(&s[8..16]);
        let h0 = _mm256_cvtps_ph::<0>(f0.into());
        let h1 = _mm256_cvtps_ph::<0>(f1.into());
        // SAFETY: `d` has 16 `u16` (32 bytes).
        unsafe {
            _mm_storeu_si128(d.as_mut_ptr().cast(), h0);
            _mm_storeu_si128(d.as_mut_ptr().add(8).cast(), h1);
        }
    }
    for (o, &v) in d_rem.iter_mut().zip(s_rem.iter()) {
        *o = ref_f32_to_f16(v);
    }
}

#[inline(always)]
fn uf11_h(bits: u32) -> u16 {
    let b = bits & 0x7ff;
    if b >= 0x7c0 { 0x7c00 } else { (b << 4) as u16 }
}
#[inline(always)]
fn uf10_h(bits: u32) -> u16 {
    let b = bits & 0x3ff;
    if b >= 0x3e0 { 0x7c00 } else { (b << 5) as u16 }
}

#[target_feature(enable = "avx2,f16c")]
fn fast_r11g11b10f_to_rgba32f(src: &[u32], dst: &mut [f32]) {
    let n = src.len().min(dst.len() / 4);
    let (src, dst) = (&src[..n], &mut dst[..n * 4]);
    let (s_chunks, s_rem) = src.as_chunks::<8>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        for k in 0..4 {
            let (p0, p1) = (s[k * 2], s[k * 2 + 1]);
            let halfs: [u16; 8] = [
                uf11_h(p0), uf11_h(p0 >> 11), uf10_h(p0 >> 22), 0x3c00,
                uf11_h(p1), uf11_h(p1 >> 11), uf10_h(p1 >> 22), 0x3c00,
            ];
            // SAFETY: `halfs` is 16 bytes on stack.
            let h = unsafe { _mm_loadu_si128(halfs.as_ptr().cast()) };
            f32x8::from(_mm256_cvtph_ps(h)).copy_to_slice(&mut d[k * 8..k * 8 + 8]);
        }
    }
    for (&p, out) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        let [r, g, b] = pixel::r11g11b10(p);
        out[0] = r;
        out[1] = g;
        out[2] = b;
        out[3] = 1.0;
    }
}

#[target_feature(enable = "avx2,fma")]
fn fast_r10g10b10a2_to_rgba32f(src: &[u32], dst: &mut [f32]) {
    let n = src.len().min(dst.len() / 4);
    let (src, dst) = (&src[..n], &mut dst[..n * 4]);
    let inv1023 = f32x8::splat(INV1023);
    let neg1023 = f32x8::splat(-1023.0);
    let inv3 = f32x8::splat(INV3);
    let amask: Mask<i32, 8> = Mask::from_array([false, false, false, true, false, false, false, true]);
    let (s_chunks, s_rem) = src.as_chunks::<8>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        for k in 0..4 {
            let (p0, p1) = (s[k * 2], s[k * 2 + 1]);
            let raw = u32x8::from_array([
                p0 & 0x3ff, (p0 >> 10) & 0x3ff, (p0 >> 20) & 0x3ff, p0 >> 30,
                p1 & 0x3ff, (p1 >> 10) & 0x3ff, (p1 >> 20) & 0x3ff, p1 >> 30,
            ])
            .cast::<f32>();
            let rgb = div_exact_x8(raw, inv1023, neg1023);
            amask.select(raw * inv3, rgb).copy_to_slice(&mut d[k * 8..k * 8 + 8]);
        }
    }
    for (&p, out) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        out[0] = (p & 0x3ff) as f32 / 1023.0;
        out[1] = ((p >> 10) & 0x3ff) as f32 / 1023.0;
        out[2] = ((p >> 20) & 0x3ff) as f32 / 1023.0;
        out[3] = (p >> 30) as f32 / 3.0;
    }
}

#[target_feature(enable = "avx2")]
fn fast_r9g9b9e5_to_rgba32f(src: &[u32], dst: &mut [f32]) {
    let n = src.len().min(dst.len() / 4);
    let (src, dst) = (&src[..n], &mut dst[..n * 4]);
    let (s_chunks, s_rem) = src.as_chunks::<8>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        for k in 0..4 {
            let (p0, p1) = (s[k * 2], s[k * 2 + 1]);
            let s0 = f32::from_bits(((p0 >> 27) + 103) << 23);
            let s1 = f32::from_bits(((p1 >> 27) + 103) << 23);
            let m = u32x8::from_array([
                p0 & 0x1ff, (p0 >> 9) & 0x1ff, (p0 >> 18) & 0x1ff, 1,
                p1 & 0x1ff, (p1 >> 9) & 0x1ff, (p1 >> 18) & 0x1ff, 1,
            ])
            .cast::<f32>();
            let sc = f32x8::from_array([s0, s0, s0, 1.0, s1, s1, s1, 1.0]);
            (m * sc).copy_to_slice(&mut d[k * 8..k * 8 + 8]);
        }
    }
    for (&p, out) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        let [r, g, b] = pixel::r9g9b9e5(p);
        out[0] = r;
        out[1] = g;
        out[2] = b;
        out[3] = 1.0;
    }
}

fn bench_3<T>(
    name: &str,
    pixels: usize,
    iters: usize,
    out: &mut [T],
    mut live: impl FnMut(&mut [T]),
    mut fast: impl FnMut(&mut [T]),
    mut blood: impl FnMut(&mut [T]),
) {
    let rounds = 11;
    let mut tl = Vec::with_capacity(rounds);
    let mut tf = Vec::with_capacity(rounds);
    let mut tb = Vec::with_capacity(rounds);

    // Warmup
    live(out);
    fast(out);
    blood(out);

    for r in 0..rounds {
        let order = r % 3;
        let run_one = |f: &mut dyn FnMut(&mut [T]), buf: &mut [T]| -> f64 {
            let t0 = Instant::now();
            for _ in 0..iters {
                f(buf);
            }
            t0.elapsed().as_nanos() as f64 / (iters as f64 * pixels as f64)
        };
        match order {
            0 => { tl.push(run_one(&mut live, out)); tf.push(run_one(&mut fast, out)); tb.push(run_one(&mut blood, out)); }
            1 => { tf.push(run_one(&mut fast, out)); tb.push(run_one(&mut blood, out)); tl.push(run_one(&mut live, out)); }
            _ => { tb.push(run_one(&mut blood, out)); tl.push(run_one(&mut live, out)); tf.push(run_one(&mut fast, out)); }
        }
    }
    tl.sort_by(f64::total_cmp);
    tf.sort_by(f64::total_cmp);
    tb.sort_by(f64::total_cmp);
    let (ml, mf, mb) = (tl[rounds / 2], tf[rounds / 2], tb[rounds / 2]);
    println!(
        "{name:<24} {pixels:>8} px | live={ml:7.3} ns | fast={mf:7.3} ns | blood={mb:7.3} ns | vs_live={:5.2}x | vs_fast={:5.2}x",
        ml / mb,
        mf / mb,
    );
}

fn main() {
    pin_p_core();
    let _ = black_box(pixel_conv::anchor());
    let srgb_lut: [f32; 256] = std::array::from_fn(|i| pixel::srgb8_decode(i as u8));
    let mut rng = Rng(0x243f_6a88_85a3_08d3);

    for &(pixels, iters) in &[(4096usize, 4000usize), (65_536, 300), (2_097_152, 8)] {
        let ch = pixels * 4;
        let u8_in: Vec<u8> = (0..ch).map(|_| rng.next_u32() as u8).collect();
        let f32_in: Vec<f32> = (0..ch).map(|_| (rng.next_u32() as f32) / (u32::MAX as f32)).collect();
        let u16_in: Vec<u16> = (0..ch).map(|_| rng.next_u32() as u16).collect();
        let u32_in: Vec<u32> = (0..pixels).map(|_| rng.next_u32()).collect();

        let mut f32_out = vec![0.0f32; ch];
        let mut u8_out = vec![0u8; ch];
        let mut u16_out = vec![0u16; ch];

        println!("--- {pixels} pixels ---");
        bench_3(
            "rgba8_to_f32",
            pixels,
            iters,
            &mut f32_out,
            |o| { live_rgba8_to_f32(black_box(&u8_in), black_box(o)); },
            |o| { unsafe { fast_rgba8_to_f32(black_box(&u8_in), black_box(o)); } },
            |o| { black_box(pixel_conv::rgba8_to_f32(black_box(&u8_in), black_box(o))); },
        );
        bench_3(
            "f32_to_rgba8",
            pixels,
            iters,
            &mut u8_out,
            |o| { live_f32_to_rgba8(black_box(&f32_in), black_box(o)); },
            |o| { unsafe { fast_f32_to_rgba8(black_box(&f32_in), black_box(o)); } },
            |o| { black_box(pixel_conv::f32_to_rgba8(black_box(&f32_in), black_box(o))); },
        );
        bench_3(
            "srgb8_to_linear_f32",
            pixels,
            iters,
            &mut f32_out,
            |o| { live_srgb8_to_f32(black_box(&u8_in), black_box(o)); },
            |o| { fast_srgb8_to_f32(black_box(&u8_in), black_box(o), &srgb_lut); },
            |o| { black_box(pixel_conv::srgb8_to_linear_f32(black_box(&u8_in), black_box(o))); },
        );
        bench_3(
            "f16_to_f32",
            pixels,
            iters,
            &mut f32_out,
            |o| { live_f16_to_f32(black_box(&u16_in), black_box(o)); },
            |o| { unsafe { fast_f16_to_f32(black_box(&u16_in), black_box(o)); } },
            |o| { black_box(pixel_conv::f16_to_f32(black_box(&u16_in), black_box(o))); },
        );
        bench_3(
            "f32_to_f16",
            pixels,
            iters,
            &mut u16_out,
            |o| { live_f32_to_f16(black_box(&f32_in), black_box(o)); },
            |o| { unsafe { fast_f32_to_f16(black_box(&f32_in), black_box(o)); } },
            |o| { black_box(pixel_conv::f32_to_f16(black_box(&f32_in), black_box(o))); },
        );
        bench_3(
            "r11g11b10f_to_rgba32f",
            pixels,
            iters,
            &mut f32_out,
            |o| { live_r11g11b10f_to_rgba32f(black_box(&u32_in), black_box(o)); },
            |o| { unsafe { fast_r11g11b10f_to_rgba32f(black_box(&u32_in), black_box(o)); } },
            |o| { black_box(pixel_conv::r11g11b10f_to_rgba32f(black_box(&u32_in), black_box(o))); },
        );
        bench_3(
            "r10g10b10a2_to_rgba32f",
            pixels,
            iters,
            &mut f32_out,
            |o| { live_r10g10b10a2_to_rgba32f(black_box(&u32_in), black_box(o)); },
            |o| { unsafe { fast_r10g10b10a2_to_rgba32f(black_box(&u32_in), black_box(o)); } },
            |o| { black_box(pixel_conv::r10g10b10a2_to_rgba32f(black_box(&u32_in), black_box(o))); },
        );
        bench_3(
            "r9g9b9e5_to_rgba32f",
            pixels,
            iters,
            &mut f32_out,
            |o| { live_r9g9b9e5_to_rgba32f(black_box(&u32_in), black_box(o)); },
            |o| { unsafe { fast_r9g9b9e5_to_rgba32f(black_box(&u32_in), black_box(o)); } },
            |o| { black_box(pixel_conv::r9g9b9e5_to_rgba32f(black_box(&u32_in), black_box(o))); },
        );
    }
}
