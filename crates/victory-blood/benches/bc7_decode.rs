//! Batch BC7 decompression benchmark: live `victory_formats::bcn::decode_block` vs
//! matched safe Rust (`u16x16` and exact 1:1 `u32x8` AVX2 port) vs Blood.
//!
//! Run pinned to an allowed core:
//!   CARGO_BUILD_JOBS=2 scripts/shell cargo bench -j 2 -p victory-blood --bench bc7_decode
#![feature(portable_simd)]

use std::hint::black_box;
use std::simd::{Select, Simd};
use std::time::Instant;
use victory_blood::bc7_decode;
use victory_formats::bcn::decode_block as live_decode_block;

const PART2: [u32; 64] = [
    0xfcccc, 0xf8888, 0xfeeee, 0xfecc8, 0xfc880, 0xffeec, 0xffec8, 0xfec80,
    0xfc800, 0xfffec, 0xffe80, 0xfe800, 0xfffe8, 0xfff00, 0xffff0, 0xff000,
    0xff710, 0x2008e, 0x87100, 0x208ce, 0x2008c, 0x87310, 0x83100, 0xf8cce,
    0x2088c, 0x83110, 0x26666, 0x2366c, 0x817e8, 0x80ff0, 0x2718e, 0x2399c,
    0xfaaaa, 0xff0f0, 0x65a5a, 0x833cc, 0x23c3c, 0x855aa, 0xf9696, 0xfa55a,
    0x273ce, 0x813c8, 0x2324c, 0x23bdc, 0x26996, 0xfc33c, 0xf9966, 0x60660,
    0x60272, 0x204e4, 0x64e40, 0x82720, 0xfc936, 0xf936c, 0x239c6, 0x2639c,
    0xf9336, 0xf9cc6, 0xf817e, 0xfe718, 0xfccf0, 0x20fcc, 0x27744, 0xfee22,
];

const PART3: [u64; 64] = [
    0x0f03aa685050, 0x08036a5a5040, 0x0f085a5a4200, 0x0f035450a0a8,
    0x0f08a5a50000, 0x0f03a0a05050, 0x0f035555a0a0, 0x0f085a5a5050,
    0x0f08aa550000, 0x0f08aa555500, 0x0f06aaaa5500, 0x0f0690909090,
    0x0f0694949494, 0x0f05a4a4a4a4, 0x0f03a9a59450, 0x08032a0a4250,
    0x0f03a5945040, 0x08030a425054, 0x0f08a5a5a500, 0x0f0355a0a0a0,
    0x0f03a8a85454, 0x08036a6a4040, 0x0f06a4a45000, 0x0a081a1a0500,
    0x05030050a4a4, 0x0f08aaa59090, 0x080614696914, 0x0a0669691400,
    0x0f08a08585a0, 0x0f05aa821414, 0x0f0a50a4a450, 0x0f086a5a0200,
    0x0f08a9a58000, 0x0f035090a0a8, 0x0f03a8a09050, 0x0a0524242424,
    0x0a0600aa5500, 0x0a0824924924, 0x090824499224, 0x0f0a50a50a50,
    0x0f06500aa550, 0x0f03aaaa4444, 0x0f0866660000, 0x0f05a5a0a5a0,
    0x0f0350a050a0, 0x0f0669286928, 0x0f0644aaaa44, 0x0f0866666600,
    0x0f03aa444444, 0x0f0354a854a8, 0x0f0595809580, 0x0f0596969600,
    0x0f05a85454a8, 0x0f0880959580, 0x0f05aa141414, 0x0f0a96960000,
    0x0f05aaaa1414, 0x0f0aa05050a0, 0x0f08a0a5a5a0, 0x0f0d96000000,
    0x0f0340804080, 0x0f0ca9a8a9a8, 0x0f03aaaaaa44, 0x08032a4a5254,
];

#[inline(always)]
fn exp5(v: u32) -> u32 {
    let x = v & 31;
    (x << 3) | (x >> 2)
}
#[inline(always)]
fn exp6(v: u32) -> u32 {
    let x = v & 63;
    (x << 2) | (x >> 4)
}
#[inline(always)]
fn exp7(v: u32) -> u32 {
    let x = v & 127;
    (x << 1) | (x >> 6)
}
#[inline(always)]
fn insert_zero_at(v: u64, split: u64) -> u64 {
    let lo_mask = (1u64 << split) - 1;
    (v & lo_mask) | ((v & !lo_mask) << 1)
}
#[inline(always)]
fn align_p2_w2(plane: u64, a1: u64) -> u64 {
    let s0 = (plane & 1) | ((plane >> 1) << 2);
    insert_zero_at(s0, (a1 << 1) + 1)
}
#[inline(always)]
fn align_p2_w3(plane: u64, a1: u64) -> u64 {
    let s0 = (plane & 3) | ((plane >> 2) << 3);
    insert_zero_at(s0, a1 * 3 + 2)
}
#[inline(always)]
fn align_p3_w2(plane: u64, a1: u64, a2: u64) -> u64 {
    let s0 = (plane & 1) | ((plane >> 1) << 2);
    let s1 = insert_zero_at(s0, (a1 << 1) + 1);
    insert_zero_at(s1, (a2 << 1) + 1)
}
#[inline(always)]
fn align_p3_w3(plane: u64, a1: u64, a2: u64) -> u64 {
    let s0 = (plane & 3) | ((plane >> 2) << 3);
    let s1 = insert_zero_at(s0, a1 * 3 + 2);
    insert_zero_at(s1, a2 * 3 + 2)
}

#[inline(always)]
fn w2_vec(idx: u32) -> Simd<u32, 8> {
    let sh = Simd::from_array([0, 2, 4, 6, 8, 10, 12, 14]);
    let k = (Simd::splat(idx) >> sh) & Simd::splat(3);
    k * Simd::splat(21) + (k >> Simd::splat(1))
}
#[inline(always)]
fn w3_vec(idx: u32) -> Simd<u32, 8> {
    let sh = Simd::from_array([0, 3, 6, 9, 12, 15, 18, 21]);
    let k = (Simd::splat(idx) >> sh) & Simd::splat(7);
    k * Simd::splat(9) + (k >> Simd::splat(2))
}
#[inline(always)]
fn w6_vec(idx: u32) -> Simd<u32, 8> {
    let sh = Simd::from_array([0, 4, 8, 12, 16, 20, 24, 28]);
    let k = (Simd::splat(idx) >> sh) & Simd::splat(15);
    (k << Simd::splat(2)) | (k >> Simd::splat(2))
}
#[inline(always)]
fn pair_n(c0: u32, c1: u32) -> Simd<u32, 8> {
    Simd::splat(((c0 << 6) + 32) | (((c1 << 6) + 32) << 16))
}
#[inline(always)]
fn pair_d(n0: u32, f0: u32, n1: u32, f1: u32) -> Simd<u32, 8> {
    Simd::splat((f0 + 256 - n0) | ((f1 + 256 - n1) << 16))
}
#[inline(always)]
fn store_u32x8(v: Simd<u32, 8>, dst: &mut [u8]) {
    let arr = v.to_array();
    let out = &mut dst[..32];
    for (chunk, &w) in out.chunks_exact_mut(4).zip(arr.iter()) {
        chunk.copy_from_slice(&w.to_le_bytes());
    }
}
#[inline(always)]
fn lerp8_rgba(n_rb: Simd<u32, 8>, d_rb: Simd<u32, 8>, n_ga: Simd<u32, 8>, d_ga: Simd<u32, 8>, w: Simd<u32, 8>) -> Simd<u32, 8> {
    let w256 = (w << Simd::splat(8)) | (w << Simd::splat(24));
    let rb = ((n_rb + w * d_rb) - w256) >> Simd::splat(6);
    let ga = ((n_ga + w * d_ga) - w256) >> Simd::splat(6);
    (rb & Simd::splat(0x00ff_00ff)) | ((ga & Simd::splat(0x00ff_00ff)) << Simd::splat(8))
}
#[inline(always)]
fn lerp8_dual(ep0: [u32; 4], ep1: [u32; 4], wc: Simd<u32, 8>, wa: Simd<u32, 8>, rot: u32) -> Simd<u32, 8> {
    let wci = Simd::splat(64) - wc;
    let wai = Simd::splat(64) - wa;
    let s6 = Simd::splat(6);
    let m_pair = Simd::splat(0x00ff_00ff);
    let m_byte = Simd::splat(0xff);
    let wc256 = (wc << Simd::splat(8)) | (wc << Simd::splat(24));
    let rb = (((pair_n(ep0[0], ep0[2]) + wc * pair_d(ep0[0], ep1[0], ep0[2], ep1[2])) - wc256) >> s6) & m_pair;
    let rnd1 = Simd::splat(32);
    let g = ((wci * Simd::splat(ep0[1]) + wc * Simd::splat(ep1[1]) + rnd1) >> s6) & m_byte;
    let a = ((wai * Simd::splat(ep0[3]) + wa * Simd::splat(ep1[3]) + rnd1) >> s6) & m_byte;
    let r = rb & m_byte;
    let b = rb >> Simd::splat(16);
    match rot {
        0 => (r | (g << Simd::splat(8))) | ((b << Simd::splat(16)) | (a << Simd::splat(24))),
        1 => (a | (g << Simd::splat(8))) | ((b << Simd::splat(16)) | (r << Simd::splat(24))),
        2 => (r | (a << Simd::splat(8))) | ((b << Simd::splat(16)) | (g << Simd::splat(24))),
        _ => (r | (g << Simd::splat(8))) | ((a << Simd::splat(16)) | (b << Simd::splat(24))),
    }
}
#[inline(always)]
fn p2_mask(sub: u32, shift: u32) -> std::simd::Mask<i32, 8> {
    let sh = Simd::from_array([0, 1, 2, 3, 4, 5, 6, 7]);
    ((Simd::splat(sub >> shift) >> sh) & Simd::splat(1)).simd_ne(Simd::splat(0))
}
#[inline(always)]
fn p3_mask(sub: u32, shift: u32, target: u32) -> std::simd::Mask<i32, 8> {
    let sh = Simd::from_array([0, 2, 4, 6, 8, 10, 12, 14]);
    ((Simd::splat(sub >> shift) >> sh) & Simd::splat(3)).simd_eq(Simd::splat(target))
}
use std::simd::cmp::SimdPartialEq;

#[inline(always)]
fn emit_2sub(ep: [[u32; 4]; 4], sub16: u32, w_lo: Simd<u32, 8>, w_hi: Simd<u32, 8>) -> (Simd<u32, 8>, Simd<u32, 8>) {
    let (n_rb0, d_rb0) = (pair_n(ep[0][0], ep[0][2]), pair_d(ep[0][0], ep[1][0], ep[0][2], ep[1][2]));
    let (n_ga0, d_ga0) = (pair_n(ep[0][1], ep[0][3]), pair_d(ep[0][1], ep[1][1], ep[0][3], ep[1][3]));
    let (n_rb1, d_rb1) = (pair_n(ep[2][0], ep[2][2]), pair_d(ep[2][0], ep[3][0], ep[2][2], ep[3][2]));
    let (n_ga1, d_ga1) = (pair_n(ep[2][1], ep[2][3]), pair_d(ep[2][1], ep[3][1], ep[2][3], ep[3][3]));
    let (m0, m1) = (p2_mask(sub16, 0), p2_mask(sub16, 8));
    (
        lerp8_rgba(m0.select(n_rb1, n_rb0), m0.select(d_rb1, d_rb0), m0.select(n_ga1, n_ga0), m0.select(d_ga1, d_ga0), w_lo),
        lerp8_rgba(m1.select(n_rb1, n_rb0), m1.select(d_rb1, d_rb0), m1.select(n_ga1, n_ga0), m1.select(d_ga1, d_ga0), w_hi),
    )
}
#[inline(always)]
fn emit_3sub(ep: [[u32; 3]; 6], sub32: u32, w_lo: Simd<u32, 8>, w_hi: Simd<u32, 8>) -> (Simd<u32, 8>, Simd<u32, 8>) {
    let (n_rb0, d_rb0) = (pair_n(ep[0][0], ep[0][2]), pair_d(ep[0][0], ep[1][0], ep[0][2], ep[1][2]));
    let (n_ga0, d_ga0) = (pair_n(ep[0][1], 255), pair_d(ep[0][1], ep[1][1], 255, 255));
    let (n_rb1, d_rb1) = (pair_n(ep[2][0], ep[2][2]), pair_d(ep[2][0], ep[3][0], ep[2][2], ep[3][2]));
    let (n_ga1, d_ga1) = (pair_n(ep[2][1], 255), pair_d(ep[2][1], ep[3][1], 255, 255));
    let (n_rb2, d_rb2) = (pair_n(ep[4][0], ep[4][2]), pair_d(ep[4][0], ep[5][0], ep[4][2], ep[5][2]));
    let (n_ga2, d_ga2) = (pair_n(ep[4][1], 255), pair_d(ep[4][1], ep[5][1], 255, 255));
    let (m0_1, m0_2) = (p3_mask(sub32, 0, 1), p3_mask(sub32, 0, 2));
    let (m1_1, m1_2) = (p3_mask(sub32, 16, 1), p3_mask(sub32, 16, 2));
    (
        lerp8_rgba(
            m0_2.select(n_rb2, m0_1.select(n_rb1, n_rb0)),
            m0_2.select(d_rb2, m0_1.select(d_rb1, d_rb0)),
            m0_2.select(n_ga2, m0_1.select(n_ga1, n_ga0)),
            m0_2.select(d_ga2, m0_1.select(d_ga1, d_ga0)),
            w_lo,
        ),
        lerp8_rgba(
            m1_2.select(n_rb2, m1_1.select(n_rb1, n_rb0)),
            m1_2.select(d_rb2, m1_1.select(d_rb1, d_rb0)),
            m1_2.select(n_ga2, m1_1.select(n_ga1, n_ga0)),
            m1_2.select(d_ga2, m1_1.select(d_ga1, d_ga0)),
            w_hi,
        ),
    )
}

/// Exact 1:1 safe Rust port of `blood/kernels/bc7_decode.blood` (`u32x8` + 1-`vpmulld` bias trick).
#[inline(always)]
fn rust_u32x8_decode_blocks(src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() >> 4;
    if n == 0 || (dst.len() >> 6) < n {
        return 0;
    }
    for b in 0..n {
        let s = &src[b * 16..(b + 1) * 16];
        let lo = u64::from_le_bytes(s[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(s[8..16].try_into().unwrap());
        let first = lo & 0xff;
        if first == 0 {
            return b;
        }
        let (out_lo, out_hi) = match first.trailing_zeros() {
            6 => {
                let p0 = ((lo >> 63) & 1) as u32;
                let p1 = (hi & 1) as u32;
                let ch = |sh: u32, p: u32| (((lo >> sh) & 127) as u32) << 1 | p;
                let (r0, r1, g0, g1) = (ch(7, p0), ch(14, p1), ch(21, p0), ch(28, p1));
                let (b0, b1, a0, a1) = (ch(35, p0), ch(42, p1), ch(49, p0), ch(56, p1));
                let (n_rb, d_rb) = (pair_n(r0, b0), pair_d(r0, r1, b0, b1));
                let (n_ga, d_ga) = (pair_n(g0, a0), pair_d(g0, g1, a0, a1));
                let idx = hi >> 1;
                (lerp8_rgba(n_rb, d_rb, n_ga, d_ga, w6_vec(idx as u32)), lerp8_rgba(n_rb, d_rb, n_ga, d_ga, w6_vec((idx >> 32) as u32)))
            }
            1 => {
                let pk = PART2[((lo >> 2) & 63) as usize];
                let (sub16, a1) = (pk & 0xffff, (pk >> 16) as u64);
                let (p0, p1) = (((hi >> 16) & 1) as u32, ((hi >> 17) & 1) as u32);
                let g = |v: u64, p: u32| exp7(((v & 63) as u32) << 1 | p);
                let ep = [
                    [g(lo >> 8, p0), g(lo >> 32, p0), g(lo >> 56, p0), 255],
                    [g(lo >> 14, p0), g(lo >> 38, p0), g((lo >> 62) | (hi << 2), p0), 255],
                    [g(lo >> 20, p1), g(lo >> 44, p1), g(hi >> 4, p1), 255],
                    [g(lo >> 26, p1), g(lo >> 50, p1), g(hi >> 10, p1), 255],
                ];
                let idx = align_p2_w3(hi >> 18, a1);
                emit_2sub(ep, sub16, w3_vec(idx as u32), w3_vec((idx >> 24) as u32))
            }
            3 => {
                let pk = PART2[((lo >> 4) & 63) as usize];
                let (sub16, a1) = (pk & 0xffff, (pk >> 16) as u64);
                let pb = ((hi >> 30) & 15) as u32;
                let g = |v: u64, p: u32| (((v & 127) as u32) << 1) | p;
                let ep = [
                    [g(lo >> 10, pb & 1), g(lo >> 38, pb & 1), g(hi >> 2, pb & 1), 255],
                    [g(lo >> 17, (pb >> 1) & 1), g(lo >> 45, (pb >> 1) & 1), g(hi >> 9, (pb >> 1) & 1), 255],
                    [g(lo >> 24, (pb >> 2) & 1), g(lo >> 52, (pb >> 2) & 1), g(hi >> 16, (pb >> 2) & 1), 255],
                    [g(lo >> 31, (pb >> 3) & 1), g((lo >> 59) | (hi << 5), (pb >> 3) & 1), g(hi >> 23, (pb >> 3) & 1), 255],
                ];
                let idx = align_p2_w2(hi >> 34, a1);
                emit_2sub(ep, sub16, w2_vec(idx as u32), w2_vec((idx >> 16) as u32))
            }
            7 => {
                let pk = PART2[((lo >> 8) & 63) as usize];
                let (sub16, a1) = (pk & 0xffff, (pk >> 16) as u64);
                let pb = ((hi >> 30) & 15) as u32;
                let g = |v: u64, p: u32| exp6(((v & 31) as u32) << 1 | p);
                let ep = [
                    [g(lo >> 14, pb & 1), g(lo >> 34, pb & 1), g(lo >> 54, pb & 1), g(hi >> 10, pb & 1)],
                    [g(lo >> 19, (pb >> 1) & 1), g(lo >> 39, (pb >> 1) & 1), g(lo >> 59, (pb >> 1) & 1), g(hi >> 15, (pb >> 1) & 1)],
                    [g(lo >> 24, (pb >> 2) & 1), g(lo >> 44, (pb >> 2) & 1), g(hi, (pb >> 2) & 1), g(hi >> 20, (pb >> 2) & 1)],
                    [g(lo >> 29, (pb >> 3) & 1), g(lo >> 49, (pb >> 3) & 1), g(hi >> 5, (pb >> 3) & 1), g(hi >> 25, (pb >> 3) & 1)],
                ];
                let idx = align_p2_w2(hi >> 34, a1);
                emit_2sub(ep, sub16, w2_vec(idx as u32), w2_vec((idx >> 16) as u32))
            }
            5 => {
                let rot = ((lo >> 6) & 3) as u32;
                let ep0 = [exp7((lo >> 8) as u32), exp7((lo >> 22) as u32), exp7((lo >> 36) as u32), ((lo >> 50) & 255) as u32];
                let ep1 = [exp7((lo >> 15) as u32), exp7((lo >> 29) as u32), exp7((lo >> 43) as u32), (((lo >> 58) | (hi << 6)) & 255) as u32];
                let (pr, sr) = (hi >> 2, hi >> 33);
                let pri = (pr & 1) | ((pr >> 1) << 2);
                let sec = (sr & 1) | ((sr >> 1) << 2);
                (lerp8_dual(ep0, ep1, w2_vec(pri as u32), w2_vec(sec as u32), rot), lerp8_dual(ep0, ep1, w2_vec((pri >> 16) as u32), w2_vec((sec >> 16) as u32), rot))
            }
            4 => {
                let rot = ((lo >> 5) & 3) as u32;
                let sel = ((lo >> 7) & 1) as u32;
                let ep0 = [exp5((lo >> 8) as u32), exp5((lo >> 18) as u32), exp5((lo >> 28) as u32), exp6((lo >> 38) as u32)];
                let ep1 = [exp5((lo >> 13) as u32), exp5((lo >> 23) as u32), exp5((lo >> 33) as u32), exp6((lo >> 44) as u32)];
                let (sr, pr) = ((lo >> 50) | (hi << 14), hi >> 33);
                let sec = (sr & 3) | ((sr >> 2) << 3);
                let pri = (pr & 1) | ((pr >> 1) << 2);
                let (wp0, wp1) = (w2_vec(pri as u32), w2_vec((pri >> 16) as u32));
                let (ws0, ws1) = (w3_vec(sec as u32), w3_vec((sec >> 24) as u32));
                if sel == 0 {
                    (lerp8_dual(ep0, ep1, wp0, ws0, rot), lerp8_dual(ep0, ep1, wp1, ws1, rot))
                } else {
                    (lerp8_dual(ep0, ep1, ws0, wp0, rot), lerp8_dual(ep0, ep1, ws1, wp1, rot))
                }
            }
            2 => {
                let pk = PART3[((lo >> 3) & 63) as usize];
                let (sub32, a1, a2) = (pk as u32, (pk >> 32) & 15, (pk >> 40) & 15);
                let mut ep = std::array::from_fn(|i| {
                    let s = i as u32 * 5;
                    [exp5((lo >> (9 + s)) as u32), exp5((lo >> (39 + s)) as u32), exp5((hi >> (5 + s)) as u32)]
                });
                ep[5][1] = exp5(hi as u32);
                let idx = align_p3_w2(hi >> 35, a1, a2);
                emit_3sub(ep, sub32, w2_vec(idx as u32), w2_vec((idx >> 16) as u32))
            }
            _ => {
                let pk = PART3[((lo >> 1) & 15) as usize];
                let (sub32, a1, a2) = (pk as u32, (pk >> 32) & 15, (pk >> 40) & 15);
                let pb = ((hi >> 13) & 63) as u32;
                let g = |v: u64, p: u32| exp5(((v & 15) as u32) << 1 | p);
                let ep = [
                    [g(lo >> 5, pb & 1), g(lo >> 29, pb & 1), g(lo >> 53, pb & 1)],
                    [g(lo >> 9, (pb >> 1) & 1), g(lo >> 33, (pb >> 1) & 1), g(lo >> 57, (pb >> 1) & 1)],
                    [g(lo >> 13, (pb >> 2) & 1), g(lo >> 37, (pb >> 2) & 1), g((lo >> 61) | (hi << 3), (pb >> 2) & 1)],
                    [g(lo >> 17, (pb >> 3) & 1), g(lo >> 41, (pb >> 3) & 1), g(hi >> 1, (pb >> 3) & 1)],
                    [g(lo >> 21, (pb >> 4) & 1), g(lo >> 45, (pb >> 4) & 1), g(hi >> 5, (pb >> 4) & 1)],
                    [g(lo >> 25, (pb >> 5) & 1), g(lo >> 49, (pb >> 5) & 1), g(hi >> 9, (pb >> 5) & 1)],
                ];
                let idx = align_p3_w3(hi >> 19, a1, a2);
                emit_3sub(ep, sub32, w3_vec(idx as u32), w3_vec((idx >> 24) as u32))
            }
        };
        let d = &mut dst[b * 64..(b + 1) * 64];
        store_u32x8(out_lo, &mut d[..32]);
        store_u32x8(out_hi, &mut d[32..64]);
    }
    n
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rust_u32x8_avx2_decode_blocks(src: &[u8], dst: &mut [u8]) -> usize {
    rust_u32x8_decode_blocks(src, dst)
}

fn live_decode_blocks(src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() >> 4;
    if n == 0 || (dst.len() >> 6) < n {
        return 0;
    }
    for b in 0..n {
        let Ok(texels) = live_decode_block(98, &src[b * 16..(b + 1) * 16]) else {
            return b;
        };
        let d = &mut dst[b * 64..(b + 1) * 64];
        for (i, t) in texels.iter().enumerate() {
            for c in 0..4 {
                d[i * 4 + c] = (t[c].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    n
}

fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

fn make_blocks(n: usize, mode_opt: Option<u8>, seed: u64) -> Vec<u8> {
    let mut rng = seed;
    let mut src = vec![0u8; n * 16];
    for i in 0..n {
        let mode = mode_opt.unwrap_or_else(|| (xorshift64(&mut rng) & 7) as u8);
        let mut lo = xorshift64(&mut rng);
        let hi = xorshift64(&mut rng);
        let mask = if mode == 7 { 0xffu64 } else { (1u64 << (mode + 1)) - 1 };
        lo = (lo & !mask) | (1u64 << mode);
        src[i * 16..i * 16 + 8].copy_from_slice(&lo.to_le_bytes());
        src[i * 16 + 8..(i + 1) * 16].copy_from_slice(&hi.to_le_bytes());
    }
    src
}

fn stat(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[0], v[v.len() / 2])
}

fn main() {
    assert!(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi1") && std::arch::is_x86_feature_detected!("bmi2"));
    println!("BC7 decode ns/block — median (min) across alternating rounds (target-cpu avx2: {})", cfg!(target_feature = "avx2"));
    println!("{:<12} {:>15} {:>15} {:>15} {:>15} {:>8} {:>8} {:>8}", "case", "live Rust", "u32x8 Rust", "u32x8 AVX2", "Blood", "vs live", "vs rust", "vs avx2");
    for &n in &[256usize, 4096, 65536] {
        let rounds = if n <= 4096 { 41usize } else { 15usize };
        let (mut dl, mut dr, mut da, mut db) = (vec![0u8; n * 64], vec![0u8; n * 64], vec![0u8; n * 64], vec![0u8; n * 64]);
        let cases: Vec<(String, Option<u8>)> = (0u8..8)
            .map(|m| (format!("n={n} m{m}"), Some(m)))
            .chain(std::iter::once((format!("n={n} mix"), None)))
            .collect();
        for (label, mode_opt) in cases {
            let src = make_blocks(n, mode_opt, 0x9e37_79b9_7f4a_7c15 ^ (n as u64));
            assert_eq!(live_decode_blocks(&src, &mut dl), n);
            assert_eq!(rust_u32x8_decode_blocks(&src, &mut dr), n);
            // SAFETY: avx2/bmi1/bmi2 asserted above.
            assert_eq!(unsafe { rust_u32x8_avx2_decode_blocks(&src, &mut da) }, n);
            assert_eq!(bc7_decode::decode_blocks(&src, &mut db), n);
            assert_eq!(dl, dr, "u32x8 Rust mismatch on {label}");
            assert_eq!(dl, da, "u32x8 AVX2 mismatch on {label}");
            assert_eq!(dl, db, "Blood mismatch on {label}");

            let (mut tl, mut tr, mut ta, mut tb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for r in 0..rounds {
                for s in 0..4 {
                    let w = (r + s) % 4;
                    let t0 = Instant::now();
                    let k = match w {
                        0 => live_decode_blocks(black_box(&src), black_box(&mut dl)),
                        1 => rust_u32x8_decode_blocks(black_box(&src), black_box(&mut dr)),
                        // SAFETY: avx2/bmi1/bmi2 asserted above.
                        2 => unsafe { rust_u32x8_avx2_decode_blocks(black_box(&src), black_box(&mut da)) },
                        _ => bc7_decode::decode_blocks(black_box(&src), black_box(&mut db)),
                    };
                    let dt = t0.elapsed().as_nanos() as f64 / n as f64;
                    black_box(k);
                    match w {
                        0 => tl.push(dt),
                        1 => tr.push(dt),
                        2 => ta.push(dt),
                        _ => tb.push(dt),
                    }
                }
            }
            let (sl, sr, sa, sb) = (stat(tl), stat(tr), stat(ta), stat(tb));
            println!(
                "{:<12} {:>6.1} ({:>6.1}) {:>6.1} ({:>6.1}) {:>6.1} ({:>6.1}) {:>6.1} ({:>6.1}) {:>7.2}x {:>7.2}x {:>7.2}x",
                label, sl.1, sl.0, sr.1, sr.0, sa.1, sa.0, sb.1, sb.0, sl.1 / sb.1, sr.1 / sb.1, sa.1 / sb.1
            );
        }
    }
}
