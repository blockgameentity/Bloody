//! Batch BC1/BC2/BC3/BC4/BC5 block decoder benchmark: live Rust (`victory_formats::bcn::decode_block`)
//! vs matched safe Rust (`portable_simd`, same branchless magic-mul/select algorithm under AVX2)
//! vs zero-trap 100%-safe Blood AVX2 (`blood/kernels/bcn_decode.blood`).
//!
//! Run pinned to a P-core:
//!   CARGO_BUILD_JOBS=2 scripts/shell cargo bench -j 2 -p victory-blood --bench bcn_decode
#![feature(portable_simd)]

use std::hint::black_box;
use std::simd::StdFloat;
use std::simd::prelude::*;
use std::time::Instant;
use victory_blood::bcn_decode;
use victory_formats::bcn::{BcFormat, Texels, decode_block};

const TURNS: usize = 31;

#[inline(always)]
fn pin_to_core0() {
    #[cfg(target_os = "linux")]
    // SAFETY: valid cpu_set_t for current thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn live_decode_batch(fmt: BcFormat, src: &[u8], out: &mut [Texels]) {
    let stride = fmt.block_bytes();
    let code = fmt as u32;
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = decode_block(code, &src[i * stride..(i + 1) * stride]).unwrap();
    }
}

#[inline(always)]
fn unorm_f32x8(x: f32x8) -> f32x8 {
    let rcp = f32x8::splat(f32::from_bits(0x3b808081));
    let err = f32x8::splat(f32::from_bits(0xaf7efeff));
    x.mul_add(rcp, x * err)
}

#[inline(always)]
fn snorm_f32x8(x: f32x8) -> f32x8 {
    let rcp = f32x8::splat(f32::from_bits(0x3c010204));
    let err = f32x8::splat(f32::from_bits(0x2e010204));
    x.mul_add(rcp, x * err)
}

// ---------- Matched safe Rust (portable_simd, exact same branchless algorithm) ----------

#[inline(always)]
fn rust_color_palette(c0: u32, c1: u32, allow_3: bool) -> (f32x8, f32x8, f32x8, f32x8) {
    let ep = u32x8::from_array([c0, c0, c0, 0, c1, c1, c1, 0]);
    let rsh = u32x8::from_array([11, 5, 0, 0, 11, 5, 0, 0]);
    let msk = u32x8::from_array([31, 63, 31, 0, 31, 63, 31, 0]);
    let q = (ep >> rsh) & msk;
    let shl = u32x8::from_array([3, 2, 3, 0, 3, 2, 3, 0]);
    let shr = u32x8::from_array([2, 4, 2, 0, 2, 4, 2, 0]);
    let amask = mask32x8::from_array([false, false, false, true, false, false, false, true]);
    let p01_i = amask.select(u32x8::splat(255), (q << shl) | (q >> shr));
    let a = p01_i.to_array();
    let e0 = u32x8::from_array([a[0], a[1], a[2], 255, a[0], a[1], a[2], 255]);
    let e1 = u32x8::from_array([a[4], a[5], a[6], 255, a[4], a[5], a[6], 255]);
    let w0 = u32x8::from_array([2, 2, 2, 0, 1, 1, 1, 0]);
    let w1 = u32x8::from_array([1, 1, 1, 0, 2, 2, 2, 0]);
    let p23_4_rgb = ((e0 * w0 + e1 * w1) * u32x8::splat(21846)) >> u32x8::splat(16);
    let p23_4 = amask.select(u32x8::splat(255), p23_4_rgb);
    let p23_i = if allow_3 {
        let lo_mask = mask32x8::from_array([true, true, true, true, false, false, false, false]);
        let p23_3 = lo_mask.select(
            amask.select(u32x8::splat(255), (e0 + e1) >> u32x8::splat(1)),
            u32x8::splat(0),
        );
        mask32x8::splat(c0 > c1).select(p23_4, p23_3)
    } else {
        p23_4
    };
    let a01 = unorm_f32x8(p01_i.cast::<f32>()).to_array();
    let a23 = unorm_f32x8(p23_i.cast::<f32>()).to_array();
    (
        f32x8::from_array([a01[0], a01[1], a01[2], a01[3], a01[0], a01[1], a01[2], a01[3]]),
        f32x8::from_array([a01[4], a01[5], a01[6], a01[7], a01[4], a01[5], a01[6], a01[7]]),
        f32x8::from_array([a23[0], a23[1], a23[2], a23[3], a23[0], a23[1], a23[2], a23[3]]),
        f32x8::from_array([a23[4], a23[5], a23[6], a23[7], a23[4], a23[5], a23[6], a23[7]]),
    )
}

#[inline(always)]
fn rust_select_pair(p0: f32x8, p1: f32x8, p2: f32x8, p3: f32x8, sv: u32x8) -> f32x8 {
    let m0 = u32x8::from_array([1, 1, 1, 1, 4, 4, 4, 4]);
    let m1 = u32x8::from_array([2, 2, 2, 2, 8, 8, 8, 8]);
    let z = u32x8::splat(0);
    let z0 = (sv & m0).simd_eq(z);
    let z1 = (sv & m1).simd_eq(z);
    let lo = z0.select(p0, p1);
    let hi = z0.select(p2, p3);
    z1.select(lo, hi)
}

#[inline(always)]
fn rust_bc4_palette_unorm(a0: u32, a1: u32) -> f32x8 {
    let va0 = u32x8::splat(a0);
    let va1 = u32x8::splat(a1);
    let num8 = va0 * u32x8::from_array([7, 0, 6, 5, 4, 3, 2, 1])
        + va1 * u32x8::from_array([0, 7, 1, 2, 3, 4, 5, 6])
        + u32x8::from_array([0, 0, 3, 3, 3, 3, 3, 3]);
    let p8 = (num8 * u32x8::splat(9363)) >> u32x8::splat(16);
    let num6 = va0 * u32x8::from_array([5, 0, 4, 3, 2, 1, 0, 0])
        + va1 * u32x8::from_array([0, 5, 1, 2, 3, 4, 0, 0])
        + u32x8::from_array([0, 0, 2, 2, 2, 2, 0, 0]);
    let p6_raw = (num6 * u32x8::splat(13108)) >> u32x8::splat(16);
    let end_mask = mask32x8::from_array([false, false, false, false, false, false, true, true]);
    let p6 = end_mask.select(u32x8::from_array([0, 0, 0, 0, 0, 0, 0, 255]), p6_raw);
    let pal = mask32x8::splat(a0 > a1).select(p8, p6);
    unorm_f32x8(pal.cast::<f32>())
}

#[inline(always)]
fn rust_bc4_palette_snorm(a0: i32, a1: i32) -> f32x8 {
    let va0 = i32x8::splat(a0);
    let va1 = i32x8::splat(a1);
    let zero = i32x8::splat(0);
    let num8 = va0 * i32x8::from_array([7, 0, 6, 5, 4, 3, 2, 1])
        + va1 * i32x8::from_array([0, 7, 1, 2, 3, 4, 5, 6])
        + i32x8::from_array([0, 0, 3, 3, 3, 3, 3, 3]);
    let neg8 = num8.simd_lt(zero);
    let mag8 = neg8.select(-num8, num8);
    let q8 = (mag8 * i32x8::splat(9363)) >> i32x8::splat(16);
    let p8 = neg8.select(-q8, q8);

    let num6 = va0 * i32x8::from_array([5, 0, 4, 3, 2, 1, 0, 0])
        + va1 * i32x8::from_array([0, 5, 1, 2, 3, 4, 0, 0])
        + i32x8::from_array([0, 0, 2, 2, 2, 2, 0, 0]);
    let neg6 = num6.simd_lt(zero);
    let mag6 = neg6.select(-num6, num6);
    let q6 = (mag6 * i32x8::splat(13108)) >> i32x8::splat(16);
    let p6_raw = neg6.select(-q6, q6);
    let end_mask = mask32x8::from_array([false, false, false, false, false, false, true, true]);
    let p6 = end_mask.select(i32x8::from_array([0, 0, 0, 0, 0, 0, -127, 127]), p6_raw);

    let pal = mask32x8::splat(a0 > a1).select(p8, p6).simd_max(i32x8::splat(-127));
    snorm_f32x8(pal.cast::<f32>())
}

#[inline(always)]
fn rust_bc4_eval_16(pal: f32x8, bits48: u64) -> ([f32; 8], [f32; 8]) {
    let pa = pal.to_array();
    let [p0, p1, p2, p3, p4, p5, p6, p7] = pa.map(f32x8::splat);
    let m0 = u32x8::from_array([1, 8, 64, 512, 4096, 32768, 262144, 2097152]);
    let m1 = u32x8::from_array([2, 16, 128, 1024, 8192, 65536, 524288, 4194304]);
    let m2 = u32x8::from_array([4, 32, 256, 2048, 16384, 131072, 1048576, 8388608]);
    let z = u32x8::splat(0);
    let lookup = |sel24: u32| {
        let sv = u32x8::splat(sel24);
        let z0 = (sv & m0).simd_eq(z);
        let z1 = (sv & m1).simd_eq(z);
        let z2 = (sv & m2).simd_eq(z);
        let lo = z1.select(z0.select(p0, p1), z0.select(p2, p3));
        let hi = z1.select(z0.select(p4, p5), z0.select(p6, p7));
        z2.select(lo, hi).to_array()
    };
    (
        lookup((bits48 & 0xff_ffff) as u32),
        lookup(((bits48 >> 24) & 0xff_ffff) as u32),
    )
}

#[target_feature(enable = "avx2,fma")]
fn rust_bc1_avx2(src: &[u8], out: &mut [Texels]) {
    let n = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    for (i, &blk) in src.as_chunks::<8>().0.iter().take(n).enumerate() {
        let w = u64::from_le_bytes(blk);
        let (p0, p1, p2, p3) = rust_color_palette((w & 0xffff) as u32, ((w >> 16) & 0xffff) as u32, true);
        let sv = u32x8::splat((w >> 32) as u32);
        let d = i << 6;
        for k in 0..8 {
            rust_select_pair(p0, p1, p2, p3, sv >> u32x8::splat((k * 4) as u32))
                .copy_to_slice(&mut dst[d + k * 8..d + k * 8 + 8]);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn rust_bc2_avx2(src: &[u8], out: &mut [Texels]) {
    let n = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    let amask = mask32x8::from_array([false, false, false, true, false, false, false, true]);
    let nsh = u32x8::from_array([0, 4, 8, 12, 16, 20, 24, 28]);
    for (i, blk) in src.as_chunks::<16>().0.iter().take(n).enumerate() {
        let abits = u64::from_le_bytes(blk[..8].try_into().unwrap());
        let w = u64::from_le_bytes(blk[8..].try_into().unwrap());
        let (p0, p1, p2, p3) = rust_color_palette((w & 0xffff) as u32, ((w >> 16) & 0xffff) as u32, false);
        let alo = unorm_f32x8((((u32x8::splat(abits as u32) >> nsh) & u32x8::splat(15)) * u32x8::splat(17)).cast::<f32>());
        let ahi = unorm_f32x8((((u32x8::splat((abits >> 32) as u32) >> nsh) & u32x8::splat(15)) * u32x8::splat(17)).cast::<f32>());
        let [aa, ab] = [alo.to_array(), ahi.to_array()];
        let sv = u32x8::splat((w >> 32) as u32);
        let d = i << 6;
        for k in 0..4 {
            amask.select(
                f32x8::from_array([0.0, 0.0, 0.0, aa[k * 2], 0.0, 0.0, 0.0, aa[k * 2 + 1]]),
                rust_select_pair(p0, p1, p2, p3, sv >> u32x8::splat((k * 4) as u32)),
            ).copy_to_slice(&mut dst[d + k * 8..d + k * 8 + 8]);
        }
        for k in 0..4 {
            amask.select(
                f32x8::from_array([0.0, 0.0, 0.0, ab[k * 2], 0.0, 0.0, 0.0, ab[k * 2 + 1]]),
                rust_select_pair(p0, p1, p2, p3, sv >> u32x8::splat(((k + 4) * 4) as u32)),
            ).copy_to_slice(&mut dst[d + (k + 4) * 8..d + (k + 4) * 8 + 8]);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn rust_bc3_avx2(src: &[u8], out: &mut [Texels]) {
    let n = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    let amask = mask32x8::from_array([false, false, false, true, false, false, false, true]);
    for (i, blk) in src.as_chunks::<16>().0.iter().take(n).enumerate() {
        let aw = u64::from_le_bytes(blk[..8].try_into().unwrap());
        let cw = u64::from_le_bytes(blk[8..].try_into().unwrap());
        let (aa, ab) = rust_bc4_eval_16(
            rust_bc4_palette_unorm((aw & 0xff) as u32, ((aw >> 8) & 0xff) as u32),
            aw >> 16,
        );
        let (p0, p1, p2, p3) = rust_color_palette((cw & 0xffff) as u32, ((cw >> 16) & 0xffff) as u32, false);
        let sv = u32x8::splat((cw >> 32) as u32);
        let d = i << 6;
        for k in 0..4 {
            amask.select(
                f32x8::from_array([0.0, 0.0, 0.0, aa[k * 2], 0.0, 0.0, 0.0, aa[k * 2 + 1]]),
                rust_select_pair(p0, p1, p2, p3, sv >> u32x8::splat((k * 4) as u32)),
            ).copy_to_slice(&mut dst[d + k * 8..d + k * 8 + 8]);
        }
        for k in 0..4 {
            amask.select(
                f32x8::from_array([0.0, 0.0, 0.0, ab[k * 2], 0.0, 0.0, 0.0, ab[k * 2 + 1]]),
                rust_select_pair(p0, p1, p2, p3, sv >> u32x8::splat(((k + 4) * 4) as u32)),
            ).copy_to_slice(&mut dst[d + (k + 4) * 8..d + (k + 4) * 8 + 8]);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn rust_bc4_avx2(src: &[u8], out: &mut [Texels], signed: bool) {
    let n = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    for (i, &blk) in src.as_chunks::<8>().0.iter().take(n).enumerate() {
        let w = u64::from_le_bytes(blk);
        let pal = if signed {
            rust_bc4_palette_snorm(blk[0] as i8 as i32, blk[1] as i8 as i32)
        } else {
            rust_bc4_palette_unorm(u32::from(blk[0]), u32::from(blk[1]))
        };
        let (rlo, rhi) = rust_bc4_eval_16(pal, w >> 16);
        let d = i << 6;
        for k in 0..4 {
            f32x8::from_array([rlo[k * 2], 0.0, 0.0, 1.0, rlo[k * 2 + 1], 0.0, 0.0, 1.0])
                .copy_to_slice(&mut dst[d + k * 8..d + k * 8 + 8]);
        }
        for k in 0..4 {
            f32x8::from_array([rhi[k * 2], 0.0, 0.0, 1.0, rhi[k * 2 + 1], 0.0, 0.0, 1.0])
                .copy_to_slice(&mut dst[d + (k + 4) * 8..d + (k + 4) * 8 + 8]);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn rust_bc5_avx2(src: &[u8], out: &mut [Texels], signed: bool) {
    let n = out.len();
    let dst = out.as_flattened_mut().as_flattened_mut();
    for (i, blk) in src.as_chunks::<16>().0.iter().take(n).enumerate() {
        let rw = u64::from_le_bytes(blk[..8].try_into().unwrap());
        let gw = u64::from_le_bytes(blk[8..].try_into().unwrap());
        let (rpal, gpal) = if signed {
            (
                rust_bc4_palette_snorm(blk[0] as i8 as i32, blk[1] as i8 as i32),
                rust_bc4_palette_snorm(blk[8] as i8 as i32, blk[9] as i8 as i32),
            )
        } else {
            (
                rust_bc4_palette_unorm(u32::from(blk[0]), u32::from(blk[1])),
                rust_bc4_palette_unorm(u32::from(blk[8]), u32::from(blk[9])),
            )
        };
        let (rlo, rhi) = rust_bc4_eval_16(rpal, rw >> 16);
        let (glo, ghi) = rust_bc4_eval_16(gpal, gw >> 16);
        let d = i << 6;
        for k in 0..4 {
            f32x8::from_array([rlo[k * 2], glo[k * 2], 0.0, 1.0, rlo[k * 2 + 1], glo[k * 2 + 1], 0.0, 1.0])
                .copy_to_slice(&mut dst[d + k * 8..d + k * 8 + 8]);
        }
        for k in 0..4 {
            f32x8::from_array([rhi[k * 2], ghi[k * 2], 0.0, 1.0, rhi[k * 2 + 1], ghi[k * 2 + 1], 0.0, 1.0])
                .copy_to_slice(&mut dst[d + (k + 4) * 8..d + (k + 4) * 8 + 8]);
        }
    }
}

fn digest(out: &[Texels]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for blk in out {
        for tex in blk {
            for &ch in tex {
                h = h.rotate_left(7) ^ u64::from(ch.to_bits());
            }
        }
    }
    h
}

fn stat(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[0], v[v.len() / 2])
}

fn run_case(name: &str, fmt: BcFormat, n: usize, src: &[u8]) {
    let mut out = vec![[[0.0f32; 4]; 16]; n];
    let mut t: [Vec<f64>; 3] = Default::default();
    let mut hashes = [0u64; 3];
    for turn in 0..TURNS {
        let order = [turn % 3, (turn + 1) % 3, (turn + 2) % 3];
        for which in order {
            let t0 = Instant::now();
            match which {
                0 => live_decode_batch(fmt, black_box(src), black_box(&mut out)),
                1 => {
                    // SAFETY: x86-64 host checked in main().
                    unsafe {
                        match fmt {
                            BcFormat::Bc1Unorm => rust_bc1_avx2(black_box(src), black_box(&mut out)),
                            BcFormat::Bc2Unorm => rust_bc2_avx2(black_box(src), black_box(&mut out)),
                            BcFormat::Bc3Unorm => rust_bc3_avx2(black_box(src), black_box(&mut out)),
                            BcFormat::Bc4Unorm => rust_bc4_avx2(black_box(src), black_box(&mut out), false),
                            BcFormat::Bc4Snorm => rust_bc4_avx2(black_box(src), black_box(&mut out), true),
                            BcFormat::Bc5Unorm => rust_bc5_avx2(black_box(src), black_box(&mut out), false),
                            BcFormat::Bc5Snorm => rust_bc5_avx2(black_box(src), black_box(&mut out), true),
                            _ => unreachable!(),
                        }
                    }
                }
                _ => {
                    let got = match fmt {
                        BcFormat::Bc1Unorm => bcn_decode::decode_bc1_blocks(black_box(src), black_box(&mut out)),
                        BcFormat::Bc2Unorm => bcn_decode::decode_bc2_blocks(black_box(src), black_box(&mut out)),
                        BcFormat::Bc3Unorm => bcn_decode::decode_bc3_blocks(black_box(src), black_box(&mut out)),
                        BcFormat::Bc4Unorm => bcn_decode::decode_bc4_blocks(black_box(src), black_box(&mut out), false),
                        BcFormat::Bc4Snorm => bcn_decode::decode_bc4_blocks(black_box(src), black_box(&mut out), true),
                        BcFormat::Bc5Unorm => bcn_decode::decode_bc5_blocks(black_box(src), black_box(&mut out), false),
                        BcFormat::Bc5Snorm => bcn_decode::decode_bc5_blocks(black_box(src), black_box(&mut out), true),
                        _ => unreachable!(),
                    };
                    debug_assert_eq!(got, n);
                }
            }
            let ns_per_blk = t0.elapsed().as_nanos() as f64 / n as f64;
            t[which].push(ns_per_blk);
            if turn == 0 {
                hashes[which] = digest(&out);
            }
        }
    }
    assert!(hashes[0] == hashes[1] && hashes[0] == hashes[2], "{name} mismatch: {hashes:x?}");
    let s = t.map(stat);
    let cell = |x: (f64, f64)| format!("{:.2} ({:.2})", x.0, x.1);
    println!(
        "{name:<14} {n:>6} {:>14} {:>14} {:>14} {:>8.2}x {:>8.2}x",
        cell(s[0]),
        cell(s[1]),
        cell(s[2]),
        s[0].1 / s[2].1,
        s[1].1 / s[2].1
    );
}

fn main() {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    pin_to_core0();
    let max_n = 65_536usize;
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut raw8 = vec![0u8; max_n * 8];
    for c in raw8.as_chunks_mut::<8>().0 {
        *c = next(&mut seed).to_le_bytes();
    }
    let mut raw16 = vec![0u8; max_n * 16];
    for c in raw16.as_chunks_mut::<8>().0 {
        *c = next(&mut seed).to_le_bytes();
    }
    println!("ns/block, min (median) of {TURNS} alternating turns, pinned to core 0 (target avx2={})", cfg!(target_feature = "avx2"));
    println!("{:<14} {:>6} {:>14} {:>14} {:>14} {:>9} {:>9}", "format", "blocks", "live Rust", "safe Rust", "Blood AVX2", "vs live", "vs safe");
    for (name, fmt) in [
        ("BC1_UNORM", BcFormat::Bc1Unorm),
        ("BC2_UNORM", BcFormat::Bc2Unorm),
        ("BC3_UNORM", BcFormat::Bc3Unorm),
        ("BC4_UNORM", BcFormat::Bc4Unorm),
        ("BC4_SNORM", BcFormat::Bc4Snorm),
        ("BC5_UNORM", BcFormat::Bc5Unorm),
        ("BC5_SNORM", BcFormat::Bc5Snorm),
    ] {
        let src = if fmt.block_bytes() == 8 { &raw8 } else { &raw16 };
        for n in [256, 4096, 65536] {
            run_case(name, fmt, n, &src[..n * fmt.block_bytes()]);
        }
    }
}
