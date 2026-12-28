#![feature(portable_simd)]
//! Pinned-core, alternating-round benchmark: live Rust vs matched safe Rust vs Blood (`hooks_fast`).

use std::hint::black_box;
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::{u32x8, u64x4};
use std::time::Instant;

use victory_blood::hooks_fast as hf;

const HF_K0: u64 = 0x9e37_79b9_7f4a_7c15;
const HF_K1: u64 = 0xbf58_476d_1ce4_e5b9;
const HF_K2: u64 = 0x94d0_49bb_1331_11eb;
const HF_K3: u64 = 0x517c_c1b7_2722_0a95;
const HF_K4: u64 = 0x243f_6a88_85a3_08d3;

const ROUNDS: usize = 9;

fn bench_3(name: &str, iters: u64, mut f_live: impl FnMut() -> u64, mut f_match: impl FnMut() -> u64, mut f_blood: impl FnMut() -> u64) {
    // Warm up and verify parity of side-effect/return check values.
    let a = f_live();
    let b = f_match();
    let c = f_blood();
    assert_eq!(b, c, "{name}: matched ({b:#x}) != blood ({c:#x})");
    let _ = a;

    let mut t_live = Vec::with_capacity(ROUNDS);
    let mut t_match = Vec::with_capacity(ROUNDS);
    let mut t_blood = Vec::with_capacity(ROUNDS);

    for r in 0..ROUNDS {
        let order = r % 3;
        for step in 0..3 {
            match (order + step) % 3 {
                0 => {
                    let s = Instant::now();
                    let mut acc = 0u64;
                    for _ in 0..iters {
                        acc ^= black_box(f_live());
                    }
                    black_box(acc);
                    t_live.push(s.elapsed().as_nanos() as f64 / iters as f64);
                }
                1 => {
                    let s = Instant::now();
                    let mut acc = 0u64;
                    for _ in 0..iters {
                        acc ^= black_box(f_match());
                    }
                    black_box(acc);
                    t_match.push(s.elapsed().as_nanos() as f64 / iters as f64);
                }
                _ => {
                    let s = Instant::now();
                    let mut acc = 0u64;
                    for _ in 0..iters {
                        acc ^= black_box(f_blood());
                    }
                    black_box(acc);
                    t_blood.push(s.elapsed().as_nanos() as f64 / iters as f64);
                }
            }
        }
    }
    t_live.sort_by(f64::total_cmp);
    t_match.sort_by(f64::total_cmp);
    t_blood.sort_by(f64::total_cmp);
    let ml = t_live[ROUNDS / 2];
    let mm = t_match[ROUNDS / 2];
    let mb = t_blood[ROUNDS / 2];
    println!(
        "{name:<24} live={ml:6.2} ns | match={mm:6.2} ns | blood={mb:6.2} ns | blood/live={:5.2}x | blood/match={:5.2}x",
        ml / mb,
        mm / mb
    );
}

#[inline(always)]
fn mix64(x: u64) -> u64 {
    let h = (x ^ (x >> 30)).wrapping_mul(HF_K1);
    let h = (h ^ (h >> 27)).wrapping_mul(HF_K2);
    h ^ (h >> 31)
}

#[inline(always)]
fn hash_shape_vecs(unordered: u32, r0: u32x8, r1: u32x8, d0: u32x8, d1: u32x8) -> u64 {
    let k0 = u32x8::from_array([
        0x9e37_79b1, 0x85eb_ca77, 0xc2b2_ae3d, 0x27d4_eb2f,
        0x1656_67b1, 0x9fb2_1c65, 0x2545_f491, 0x6c8e_9cf5,
    ]);
    let k1 = u32x8::from_array([
        0x7f4a_7c15, 0x94d0_49bb, 0xd6e8_feb9, 0xa076_1d65,
        0xe703_7ed1, 0x8ebc_6af1, 0x5899_65cd, 0x1d8e_4e27,
    ]);
    let rot = |v: u32x8, s: u32| (v << u32x8::splat(s)) | (v >> u32x8::splat(32 - s));
    let fvec = u32x8::splat(unordered);
    let p0 = rot((r0 ^ k0 ^ fvec) * k1, 13);
    let p1 = rot((r1 ^ k1) * k0, 11);
    let p2 = rot((d0 ^ k0) * k0, 7);
    let p3 = rot((d1 ^ k1) * k1, 17);
    let acc = (p0 ^ rot(p1, 5)) + (p2 ^ rot(p3, 19));
    let w = acc.to_array();
    let x0 = (u64::from(w[0]) | (u64::from(w[1]) << 32)) ^ u64::from(unordered);
    let x1 = u64::from(w[2]) | (u64::from(w[3]) << 32);
    let x2 = u64::from(w[4]) | (u64::from(w[5]) << 32);
    let x3 = u64::from(w[6]) | (u64::from(w[7]) << 32);
    mix64((x0 ^ x2).wrapping_mul(HF_K1).wrapping_add((x1 ^ x3).wrapping_mul(HF_K2)))
}

// 1. Live vs matched `placed_norm_pack`
fn live_placed_norm_pack(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> (u64, u64) {
    resource[1] = 0;
    resource[13] = 0;
    let (start, used) = if unordered {
        (2usize, match desc[1] { 1 => 7, 2 => 1, 3 => 3, 4 => 2, 5 => 4, 6 => 1, 7 => 2, 8 => 3, _ => 8 })
    } else {
        desc[3] = 0;
        (4usize, match desc[1] { 1 => 5, 2 => 3, 3 => 5, 4 => 4, 5 => 6, 6 => 1, 7 => 2, 8 => 3, 9 => 3, 10 => 5, 11 => 2, _ => 6 })
    };
    let tail = (start + used).min(10);
    desc[tail..10].fill(0);
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    let addr = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    let h = live_shape_hash(unordered, &resource, &rest);
    (addr, h)
}

fn matched_placed_norm_pack(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16], out_rest: &mut [u32; 14]) -> (u64, u64) {
    resource[1] = 0;
    resource[13] = 0;
    let dim = desc[1];
    if !unordered {
        desc[3] = 0;
    }
    let start = if unordered { 2u32 } else { 4u32 };
    let used = if unordered {
        match dim { 1 => 7, 2 => 1, 3 => 3, 4 => 2, 5 => 4, 6 => 1, 7 => 2, 8 => 3, _ => 8 }
    } else {
        match dim { 1 => 5, 2 => 3, 3 => 5, 4 => 4, 5 => 6, 6 => 1, 7 => 2, 8 => 3, 9 => 3, 10 => 5, 11 => 2, _ => 6 }
    };
    let tail = (start + used).min(10);
    for i in 2..10 {
        if i as u32 >= tail {
            desc[i] = 0;
        }
    }
    out_rest[..10].copy_from_slice(&desc[..10]);
    out_rest[10..].copy_from_slice(&desc[12..]);
    let r0 = u32x8::from_slice(&resource[0..8]);
    let r1 = u32x8::from_slice(&resource[6..14]);
    let d0 = u32x8::from_slice(&out_rest[0..8]);
    let d1 = u32x8::from_slice(&out_rest[6..14]);
    let h = hash_shape_vecs(u32::from(unordered), r0, r1, d0, d1);
    (u64::from(desc[10]) | (u64::from(desc[11]) << 32), h)
}

// 2. Shape hash & eq
fn live_shape_hash(flag: bool, res: &[u32; 14], rest: &[u32; 14]) -> u64 {
    let mut h = u64::from(flag).wrapping_mul(HF_K0);
    let mut i = 0;
    while i < 14 {
        let a = u64::from(res[i]) | (u64::from(res[i + 1]) << 32);
        let b = u64::from(rest[i]) | (u64::from(rest[i + 1]) << 32);
        h = (h ^ a).rotate_left(5).wrapping_mul(HF_K3);
        h = (h ^ b).rotate_left(5).wrapping_mul(HF_K3);
        i += 2;
    }
    h
}

fn matched_shape_hash(flag: bool, res: &[u32; 14], rest: &[u32; 14]) -> u64 {
    hash_shape_vecs(
        u32::from(flag),
        u32x8::from_slice(&res[0..8]),
        u32x8::from_slice(&res[6..14]),
        u32x8::from_slice(&rest[0..8]),
        u32x8::from_slice(&rest[6..14]),
    )
}

fn matched_shape_eq(af: bool, ares: &[u32; 14], arest: &[u32; 14], bf: bool, bres: &[u32; 14], brest: &[u32; 14]) -> bool {
    if af != bf { return false; }
    let d = (u32x8::from_slice(&ares[0..8]) ^ u32x8::from_slice(&bres[0..8]))
        | (u32x8::from_slice(&ares[6..14]) ^ u32x8::from_slice(&bres[6..14]))
        | (u32x8::from_slice(&arest[0..8]) ^ u32x8::from_slice(&brest[0..8]))
        | (u32x8::from_slice(&arest[6..14]) ^ u32x8::from_slice(&brest[6..14]));
    d == u32x8::splat(0)
}

// 3. Entry hash
fn live_entry_hash(kind: u32, res: u64, counter: u64, desc: Option<&[u32; 10]>) -> u64 {
    let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(HF_K0).rotate_left(29);
    let mut h = mix(mix(HF_K4, u64::from(kind)), res);
    if kind == 3 { h = mix(h, counter); }
    match desc {
        Some(d) => {
            h = mix(h, 1);
            let mut i = 0;
            while i < 10 {
                h = mix(h, u64::from(d[i]) | (u64::from(d[i + 1]) << 32));
                i += 2;
            }
            h
        }
        None => mix(h, 0),
    }
}

fn matched_entry_hash(kind: u32, res: u64, counter: u64, desc: Option<&[u32; 10]>) -> u64 {
    let h = ((HF_K4 ^ u64::from(kind)).wrapping_mul(HF_K0))
        ^ res.wrapping_mul(HF_K1)
        ^ counter.rotate_left(17).wrapping_mul(HF_K2);
    let Some(d) = desc else { return mix64(h); };
    let v0 = u32x8::from_slice(&d[0..8]);
    let k0 = u32x8::from_array([
        0x9e37_79b1, 0x85eb_ca77, 0xc2b2_ae3d, 0x27d4_eb2f,
        0x1656_67b1, 0x9fb2_1c65, 0x2545_f491, 0x6c8e_9cf5,
    ]);
    let t = (v0 ^ k0) * k0;
    let p = (t << u32x8::splat(13)) | (t >> u32x8::splat(19));
    let w = p.to_array();
    let a = u64::from(w[0]) | (u64::from(w[1]) << 32);
    let b = u64::from(w[2]) | (u64::from(w[3]) << 32);
    let c = u64::from(w[4]) | (u64::from(w[5]) << 32);
    let e = u64::from(w[6]) | (u64::from(w[7]) << 32);
    let tail = u64::from(d[8]) | (u64::from(d[9]) << 32);
    mix64(h ^ ((a ^ c).wrapping_mul(HF_K1).wrapping_add((b ^ e).wrapping_mul(HF_K2))) ^ tail.wrapping_mul(HF_K3))
}

// 4. kept_shape_find
fn matched_kept_find(entries: &[u64], count: usize, q: &[u64; 8]) -> Option<usize> {
    let q0 = u64x4::from_slice(&q[0..4]);
    let q1 = u64x4::from_slice(&q[4..8]);
    let z = u64x4::splat(0);
    for i in 0..count.min(4) {
        let base = i * 8;
        let e0 = u64x4::from_slice(&entries[base..base + 4]);
        let e1 = u64x4::from_slice(&entries[base + 4..base + 8]);
        if ((e0 ^ q0) | (e1 ^ q1)) == z {
            return Some(i);
        }
    }
    None
}

// 5. dynamic_meta_diff
fn matched_meta_diff(before: &[u64; 20], after: &[u64; 20]) -> u32 {
    let m0 = (u64x4::from_slice(&before[0..4]).simd_ne(u64x4::from_slice(&after[0..4]))).to_bitmask() as u32;
    let m1 = (u64x4::from_slice(&before[4..8]).simd_ne(u64x4::from_slice(&after[4..8]))).to_bitmask() as u32;
    let m2 = (u64x4::from_slice(&before[8..12]).simd_ne(u64x4::from_slice(&after[8..12]))).to_bitmask() as u32;
    let m3 = (u64x4::from_slice(&before[12..16]).simd_ne(u64x4::from_slice(&after[12..16]))).to_bitmask() as u32;
    let m4 = (u64x4::from_slice(&before[16..20]).simd_ne(u64x4::from_slice(&after[16..20]))).to_bitmask() as u32;
    let diff = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12) | (m4 << 16);
    if diff == 0 { return 0; }
    let mut out = 0u32;
    if diff & 1 != 0 {
        out |= 1;
        if (before[0] == 13) != (after[0] == 13) { out |= 8; }
    }
    if diff & 2 != 0 { out |= 6; }
    if diff & 4 != 0 { out |= 4; }
    if diff & ((1 << 3) | (1 << 4)) != 0 { out |= 14; }
    if diff & ((1 << 5) | (1 << 6)) != 0 { out |= 2; }
    if diff & (0xf << 7) != 0 { out |= 4; }
    if diff & (1 << 11) != 0 { out |= 12; }
    if diff & 0x1f000 != 0 { out |= 8; }
    if diff & (1 << 17) != 0 {
        let f = before[17] ^ after[17];
        if f & 0x0f != 0 { out |= 8; }
        if f & 0x10 != 0 { out |= 16; }
    }
    if diff & ((1 << 18) | (1 << 19)) != 0 { out |= 16; }
    out
}

fn live_meta_diff(b: &[u64; 20], a: &[u64; 20]) -> u32 {
    let mut m = 0u32;
    if b[0] != a[0] {
        m |= 1;
        if (b[0] == 13) != (a[0] == 13) { m |= 8; }
    }
    if b[1] != a[1] { m |= 6; }
    if b[2] != a[2] { m |= 4; }
    if b[12] != a[12] || b[13] != a[13] || b[14] != a[14] || b[15] != a[15] || b[16] != a[16] || ((b[17] ^ a[17]) & 0x0f) != 0 { m |= 8; }
    if b[18] != a[18] || b[19] != a[19] || ((b[17] ^ a[17]) & 0x10) != 0 { m |= 16; }
    if b[3] != a[3] || b[4] != a[4] { m |= 14; }
    if b[5] != a[5] || b[6] != a[6] { m |= 2; }
    if b[7] != a[7] || b[8] != a[8] || b[9] != a[9] || b[10] != a[10] { m |= 4; }
    if b[11] != a[11] { m |= 12; }
    m
}

// 6. root_collect_pairs
fn live_collect_pairs(roots: &[u64; 128], mut mask: u64, out: &mut [u64; 128]) -> usize {
    let mut n = 0;
    while mask != 0 {
        let s = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if roots[s * 2] == 1 {
            out[n * 2] = s as u64;
            out[n * 2 + 1] = roots[s * 2 + 1];
            n += 1;
        }
    }
    n
}

// 7. root_pack_constants
fn matched_pack_constants(ids: &[u32], lens: &[u32], words: &[u32], os: &mut [u32], ov: &mut [u64]) -> usize {
    let mut cursor = 64u32;
    let mut woff = 0usize;
    let mut out_n = 0usize;
    for (&id, &raw_len) in ids.iter().zip(lens) {
        let len = raw_len.min(64);
        let pairs = len.div_ceil(2);
        if pairs == 0 || cursor + pairs > 128 {
            woff += raw_len as usize;
            continue;
        }
        os[out_n] = id;
        ov[out_n] = u64::from(cursor);
        out_n += 1;
        let full = (len / 2) as usize;
        for p in 0..full {
            let base = woff + p * 2;
            os[out_n] = cursor + p as u32;
            ov[out_n] = u64::from(words[base]) | (u64::from(words[base + 1]) << 32);
            out_n += 1;
        }
        if len & 1 != 0 {
            os[out_n] = cursor + full as u32;
            ov[out_n] = u64::from(words[woff + full * 2]);
            out_n += 1;
        }
        cursor += pairs;
        woff += raw_len as usize;
    }
    out_n
}

// 8. indirect_span_overlap & merge
fn live_span_overlap(starts: &[u64], ends: &[u64], qs: u64, qe: u64) -> Option<usize> {
    (0..starts.len()).find(|&i| qs < ends[i] && starts[i] < qe)
}

fn matched_span_overlap(starts: &[u64], ends: &[u64], qs: u64, qe: u64) -> Option<usize> {
    if qs >= qe { return None; }
    let n = starts.len().min(ends.len());
    let vqs = u64x4::splat(qs);
    let vqe = u64x4::splat(qe);
    let mut i = 0;
    while i + 4 <= n {
        let vs = u64x4::from_slice(&starts[i..i + 4]);
        let ve = u64x4::from_slice(&ends[i..i + 4]);
        let hit = (vqs.simd_lt(ve)) & (vs.simd_lt(vqe));
        let m = hit.to_bitmask();
        if m != 0 { return Some(i + m.trailing_zeros() as usize); }
        i += 4;
    }
    (i..n).find(|&j| qs < ends[j] && starts[j] < qe)
}

fn matched_span_merge(is: &[u64], ie: &[u64], os: &mut [u64], oe: &mut [u64]) -> usize {
    let n = is.len().min(ie.len());
    let cap = os.len().min(oe.len());
    let mut out = 0;
    let mut have = false;
    let (mut clo, mut chi) = (0u64, 0u64);
    for i in 0..n {
        let (lo, hi) = (is[i], ie[i]);
        if lo < hi {
            if !have { clo = lo; chi = hi; have = true; }
            else if lo <= chi { chi = chi.max(hi); }
            else {
                if out >= cap { return out; }
                os[out] = clo; oe[out] = chi; out += 1;
                clo = lo; chi = hi;
            }
        }
    }
    if have && out < cap { os[out] = clo; oe[out] = chi; out += 1; }
    out
}

fn main() {
    use std::simd::cmp::SimdPartialOrd;
    let _ = <u64x4 as SimdPartialOrd>::simd_lt;
    assert!(hf::supported(), "CPU must support AVX2+BMI1/2");
    println!("hooks_fast anchor={:#x}", hf::anchor());

    let res_src = [1u32, 0xdead, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0xbeef];
    let desc_src = [28u32, 4, 0, 0xaaaa, 1, 2, 3, 4, 0x5555, 0x6666, 0x1234_5678, 0x12, 13, 14, 15, 16];
    let mut r_tmp = res_src;
    let mut d_tmp = desc_src;
    let mut rest_m = [0u32; 14];
    let mut rest_b = [0u32; 14];
    bench_3(
        "placed_norm_pack",
        200_000,
        || { let (a, h) = live_placed_norm_pack(false, black_box(res_src), black_box(desc_src)); a ^ h },
        || { let (a, h) = matched_placed_norm_pack(false, black_box(res_src), black_box(desc_src), &mut rest_m); a ^ h },
        || { r_tmp = black_box(res_src); d_tmp = black_box(desc_src); let (a, h) = hf::placed_norm_pack(false, &mut r_tmp, &mut d_tmp, &mut rest_b); a ^ h },
    );

    let rest_ref = rest_b;
    bench_3(
        "shape_hash",
        500_000,
        || live_shape_hash(false, black_box(&res_src), black_box(&rest_ref)),
        || matched_shape_hash(false, black_box(&res_src), black_box(&rest_ref)),
        || hf::shape_hash(false, black_box(&res_src), black_box(&rest_ref)),
    );

    let mut res_b = res_src;
    res_b[13] = 999;
    bench_3(
        "shape_eq(hit)",
        500_000,
        || u64::from(black_box((false, res_src, rest_ref)) == black_box((false, res_src, rest_ref))),
        || u64::from(matched_shape_eq(false, black_box(&res_src), black_box(&rest_ref), false, black_box(&res_src), black_box(&rest_ref))),
        || u64::from(hf::shape_eq(false, black_box(&res_src), black_box(&rest_ref), false, black_box(&res_src), black_box(&rest_ref))),
    );
    bench_3(
        "shape_eq(miss_tail)",
        500_000,
        || u64::from(black_box((false, res_src, rest_ref)) == black_box((false, res_b, rest_ref))),
        || u64::from(matched_shape_eq(false, black_box(&res_src), black_box(&rest_ref), false, black_box(&res_b), black_box(&rest_ref))),
        || u64::from(hf::shape_eq(false, black_box(&res_src), black_box(&rest_ref), false, black_box(&res_b), black_box(&rest_ref))),
    );

    let srv_desc = [28u32, 4, 0, 1, 2, 3, 4, 5, 6, 7];
    bench_3(
        "view_entry_hash",
        500_000,
        || live_entry_hash(3, 0x7fff_1000, 0x7fff_2000, Some(black_box(&srv_desc))),
        || matched_entry_hash(3, 0x7fff_1000, 0x7fff_2000, Some(black_box(&srv_desc))),
        || hf::view_entry_hash(3, 0x7fff_1000, 0x7fff_2000, Some(black_box(&srv_desc))),
    );

    let mut kept = [0u64; 32];
    for i in 0..4 { kept[i * 8] = i as u64 + 10; kept[i * 8 + 7] = 0x1000 + i as u64 * 8; }
    let mut query = [0u64; 8];
    query.copy_from_slice(&kept[24..32]);
    let kept = black_box(kept);
    let query = black_box(query);
    bench_3(
        "kept_shape_find(idx3)",
        500_000,
        || {
            let k = black_box(&kept);
            let q = black_box(&query);
            (0..4).find(|&i| k[i * 8..i * 8 + 8] == q[..]).unwrap_or(99) as u64
        },
        || matched_kept_find(black_box(&kept), 4, black_box(&query)).unwrap_or(99) as u64,
        || hf::kept_shape_find(black_box(&kept), 4, black_box(&query)).unwrap_or(99) as u64,
    );

    let mut mb = [1u64; 20];
    let mut ma = mb;
    mb[0] = 4; ma[0] = 4;
    ma[15] = 99;
    bench_3(
        "dynamic_meta_diff(0)",
        500_000,
        || u64::from(live_meta_diff(black_box(&mb), black_box(&mb))),
        || u64::from(matched_meta_diff(black_box(&mb), black_box(&mb))),
        || u64::from(hf::dynamic_meta_diff(black_box(&mb), black_box(&mb))),
    );
    bench_3(
        "dynamic_meta_diff(1)",
        500_000,
        || u64::from(live_meta_diff(black_box(&mb), black_box(&ma))),
        || u64::from(matched_meta_diff(black_box(&mb), black_box(&ma))),
        || u64::from(hf::dynamic_meta_diff(black_box(&mb), black_box(&ma))),
    );

    let mut roots = [0u64; 128];
    let mut mask = 0u64;
    for s in [0usize, 1, 3, 5, 7, 11, 14, 19, 25, 31, 42, 57] {
        roots[s * 2] = 1;
        roots[s * 2 + 1] = 0x1000_0000 + (s as u64) * 0x100;
        mask |= 1u64 << s;
    }
    let mut out_l = [0u64; 128];
    let mut out_m = [0u64; 128];
    let mut out_b = [0u64; 128];
    bench_3(
        "root_collect_pairs(12)",
        500_000,
        || live_collect_pairs(black_box(&roots), black_box(mask), &mut out_l) as u64,
        || live_collect_pairs(black_box(&roots), black_box(mask), &mut out_m) as u64,
        || unsafe { hf::root_collect_pairs_raw(black_box(roots.as_ptr()), black_box(mask), out_b.as_mut_ptr(), 64, true) as u64 },
    );

    let c_ids = [2u32, 7, 12];
    let c_lens = [16u32, 7, 4];
    let c_words: Vec<u32> = (0..27u32).map(|i| i.wrapping_mul(0x9e37_79b1)).collect();
    let (mut os_l, mut ov_l) = ([0u32; 64], [0u64; 64]);
    let (mut os_m, mut ov_m) = ([0u32; 64], [0u64; 64]);
    let (mut os_b, mut ov_b) = ([0u32; 64], [0u64; 64]);
    bench_3(
        "root_pack_constants",
        300_000,
        || matched_pack_constants(black_box(&c_ids), black_box(&c_lens), black_box(&c_words), &mut os_l, &mut ov_l) as u64,
        || matched_pack_constants(black_box(&c_ids), black_box(&c_lens), black_box(&c_words), &mut os_m, &mut ov_m) as u64,
        || hf::root_pack_constants(black_box(&c_ids), black_box(&c_lens), black_box(&c_words), &mut os_b, &mut ov_b) as u64,
    );

    let s_starts: Vec<u64> = (0..256u64).map(|i| i * 0x1000).collect();
    let s_ends: Vec<u64> = s_starts.iter().map(|s| s + 0x400).collect();
    bench_3(
        "span_overlap(256,miss)",
        100_000,
        || live_span_overlap(black_box(&s_starts), black_box(&s_ends), 0x800_0000, 0x800_1000).unwrap_or(999) as u64,
        || matched_span_overlap(black_box(&s_starts), black_box(&s_ends), 0x800_0000, 0x800_1000).unwrap_or(999) as u64,
        || hf::indirect_span_overlap(black_box(&s_starts), black_box(&s_ends), 0x800_0000, 0x800_1000).unwrap_or(999) as u64,
    );

    let m_starts: Vec<u64> = (0..128u64).map(|i| i * 0x300).collect();
    let m_ends: Vec<u64> = m_starts.iter().enumerate().map(|(i, s)| s + if i % 3 == 0 { 0x500 } else { 0x200 }).collect();
    let (mut mos_l, mut moe_l) = (vec![0u64; 128], vec![0u64; 128]);
    let (mut mos_m, mut moe_m) = (vec![0u64; 128], vec![0u64; 128]);
    let (mut mos_b, mut moe_b) = (vec![0u64; 128], vec![0u64; 128]);
    bench_3(
        "span_merge(128)",
        100_000,
        || matched_span_merge(black_box(&m_starts), black_box(&m_ends), &mut mos_l, &mut moe_l) as u64,
        || matched_span_merge(black_box(&m_starts), black_box(&m_ends), &mut mos_m, &mut moe_m) as u64,
        || hf::indirect_span_merge(black_box(&m_starts), black_box(&m_ends), &mut mos_b, &mut moe_b) as u64,
    );
}
