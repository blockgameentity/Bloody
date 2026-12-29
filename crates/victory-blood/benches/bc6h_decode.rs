//! Head-to-head benchmark: Blood zero-trap BC6H decoder vs live `victory_formats::bcn::decode_block`
//! vs matched 100%-safe Rust (same `u64` bitfields, anchor-normalized indices, packed weights,
//! fast IEEE f16->f32).
//!
//! Pinned to a P-core, alternating rounds, sizes 256, 4096, 65536 blocks.
//!
//! Run: `CARGO_BUILD_JOBS=2 scripts/shell cargo bench -j 2 -p victory-blood --bench bc6h_decode`

use std::hint::black_box;
use std::time::Instant;
use victory_blood::bc6h_decode;
use victory_formats::bcn::{BcFormat, decode_block};

const SUBSET_MASK: [u32; 32] = [
    0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80,
    0xc800, 0xffec, 0xfe80, 0xe800, 0xffe8, 0xff00, 0xfff0, 0xf000,
    0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce,
    0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c,
];

const ANCHOR_MASK: [u64; 32] = [
    0x7fffffffffff, 0x7fffffffffff, 0x7fffffffffff, 0x7fffffffffff,
    0x7fffffffffff, 0x7fffffffffff, 0x7fffffffffff, 0x7fffffffffff,
    0x7fffffffffff, 0x7fffffffffff, 0x7fffffffffff, 0x7fffffffffff,
    0x7fffffffffff, 0x7fffffffffff, 0x7fffffffffff, 0x7fffffffffff,
    0x7fffffffffff, 0x0000000000ff, 0x000003ffffff, 0x0000000000ff,
    0x0000000000ff, 0x000003ffffff, 0x000003ffffff, 0x7fffffffffff,
    0x0000000000ff, 0x000003ffffff, 0x0000000000ff, 0x0000000000ff,
    0x000003ffffff, 0x000003ffffff, 0x0000000000ff, 0x0000000000ff,
];

const WEIGHT3_PACKED: u64 = 0x40_37_2e_25_1b_12_09_00;
const WEIGHT4_LO: u64 = 0x1e_1a_15_11_0d_09_04_00;
const WEIGHT4_HI: u64 = 0x40_3c_37_33_2f_2b_26_22;

#[inline(always)]
fn sext(v: u32, bits: u32) -> i32 {
    let sh = 32 - bits;
    ((v << sh) as i32) >> sh
}

#[inline(always)]
fn unq_uf(comp: i32, prec: u32) -> i32 {
    if prec >= 15 {
        return comp;
    }
    let maxv = (1i32 << prec) - 1;
    let v = ((comp << 15) + 0x4000) >> (prec - 1);
    let v2 = if comp == maxv { 0xffff } else { v };
    if comp == 0 { 0 } else { v2 }
}

#[inline(always)]
fn unq_sf(comp: i32, prec: u32) -> i32 {
    if prec >= 16 {
        return comp;
    }
    let neg = comp < 0;
    let a = if neg { -comp } else { comp };
    let maxv = (1i32 << (prec - 1)) - 1;
    let v = ((a << 15) + 0x4000) >> (prec - 1);
    let v2 = if a >= maxv { 0x7fff } else { v };
    let u = if a == 0 { 0 } else { v2 };
    if neg { -u } else { u }
}

#[inline(always)]
fn w3(idx: u64) -> i32 {
    ((WEIGHT3_PACKED >> ((idx & 7) << 3)) & 0xff) as i32
}

#[inline(always)]
fn w4(idx: u64) -> i32 {
    let k = idx & 15;
    let word = if k < 8 { WEIGHT4_LO } else { WEIGHT4_HI };
    ((word >> ((k & 7) << 3)) & 0xff) as i32
}

#[inline(always)]
fn finish_half_uf(val: i32) -> u16 {
    ((val * 31) >> 6) as u16
}

#[inline(always)]
fn finish_half_sf(val: i32) -> u16 {
    let neg = val < 0;
    let a = if neg { -val } else { val };
    let s = (a * 31) >> 5;
    if neg && s != 0 {
        ((s as u16) & 0x7fff) | 0x8000
    } else {
        s as u16
    }
}

/// Fast branchless IEEE binary16 -> binary32 (exact for all non-NaN half floats,
/// including +/-0, subnormals, normals, and +/-Inf).
#[inline(always)]
fn f16_bits_to_f32(half: u16) -> f32 {
    let h = u32::from(half);
    let sign = (h & 0x8000) << 16;
    let abs = h & 0x7fff;
    // Normal & Inf path: shift exponent/mantissa into f32 position.
    let norm = ((abs + 0x1c000) << 13) | if abs >= 0x7c00 { 0x7f80_0000 } else { 0 };
    if abs >= 0x0400 {
        f32::from_bits(sign | norm)
    } else if abs == 0 {
        f32::from_bits(sign)
    } else {
        // Subnormal: normalize via leading_zeros (single lzcnt instruction).
        let shift = abs.leading_zeros() - 21;
        let mant = (abs << shift) & 0x3ff;
        let exp = 113 - shift;
        f32::from_bits(sign | (exp << 23) | (mant << 13))
    }
}

#[inline(always)]
fn norm_idx3(hi: u64, d: usize) -> u64 {
    let raw = hi >> 18;
    let s = (raw & 3) | ((raw & !3) << 1);
    let am = ANCHOR_MASK[d & 31];
    (s & am) | ((s & !am) << 1)
}

#[inline(always)]
fn norm_idx4(hi: u64) -> u64 {
    let raw = hi >> 1;
    (raw & 7) | ((raw & !7) << 1)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_2sub<const SIGNED: bool>(
    out: &mut [f32; 64],
    a: [[i32; 3]; 2],
    b: [[i32; 3]; 2],
    hi: u64,
    d: usize,
) {
    let idx = norm_idx3(hi, d);
    let smask = SUBSET_MASK[d & 31];
    let b0 = [(a[0][0] << 6) + 32, (a[0][1] << 6) + 32, (a[0][2] << 6) + 32];
    let d0 = [a[1][0] - a[0][0], a[1][1] - a[0][1], a[1][2] - a[0][2]];
    let b1 = [(b[0][0] << 6) + 32, (b[0][1] << 6) + 32, (b[0][2] << 6) + 32];
    let d1 = [b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]];
    for t in 0..16 {
        let sub = ((smask >> t) & 1) != 0;
        let (base, delta) = if sub { (b1, d1) } else { (b0, d0) };
        let w = w3(idx >> (t * 3));
        let o = t * 4;
        for c in 0..3 {
            let v = (base[c] + delta[c] * w) >> 6;
            let h = if SIGNED { finish_half_sf(v) } else { finish_half_uf(v) };
            out[o + c] = f16_bits_to_f32(h);
        }
        out[o + 3] = 1.0;
    }
}

#[inline(always)]
fn emit_1sub<const SIGNED: bool>(out: &mut [f32; 64], a: [[i32; 3]; 2], hi: u64) {
    let idx = norm_idx4(hi);
    let base = [(a[0][0] << 6) + 32, (a[0][1] << 6) + 32, (a[0][2] << 6) + 32];
    let delta = [a[1][0] - a[0][0], a[1][1] - a[0][1], a[1][2] - a[0][2]];
    for t in 0..16 {
        let w = w4(idx >> (t * 4));
        let o = t * 4;
        for c in 0..3 {
            let v = (base[c] + delta[c] * w) >> 6;
            let h = if SIGNED { finish_half_sf(v) } else { finish_half_uf(v) };
            out[o + c] = f16_bits_to_f32(h);
        }
        out[o + 3] = 1.0;
    }
}

#[inline(always)] #[allow(clippy::too_many_arguments)] // BC6H unpacked endpoint fields
fn finish_2sub_tx<const SIGNED: bool>(
    out: &mut [f32; 64],
    rw: u32, gw: u32, bw: u32,
    rx: u32, gx: u32, bx: u32,
    ry: u32, gy: u32, by: u32,
    rz: u32, gz: u32, bz: u32,
    hi: u64, d: usize, prec: u32, dr: u32, dg: u32, db: u32,
) {
    let mask = (1u32 << prec) - 1;
    let r1 = rw.wrapping_add(sext(rx, dr) as u32) & mask;
    let g1 = gw.wrapping_add(sext(gx, dg) as u32) & mask;
    let b1 = bw.wrapping_add(sext(bx, db) as u32) & mask;
    let r2 = rw.wrapping_add(sext(ry, dr) as u32) & mask;
    let g2 = gw.wrapping_add(sext(gy, dg) as u32) & mask;
    let b2 = bw.wrapping_add(sext(by, db) as u32) & mask;
    let r3 = rw.wrapping_add(sext(rz, dr) as u32) & mask;
    let g3 = gw.wrapping_add(sext(gz, dg) as u32) & mask;
    let b3 = bw.wrapping_add(sext(bz, db) as u32) & mask;
    let u = |x: u32| {
        if SIGNED { unq_sf(sext(x, prec), prec) } else { unq_uf(x as i32, prec) }
    };
    emit_2sub::<SIGNED>(out, [[u(rw), u(gw), u(bw)], [u(r1), u(g1), u(b1)]], [[u(r2), u(g2), u(b2)], [u(r3), u(g3), u(b3)]], hi, d);
}

#[inline(always)] #[allow(clippy::too_many_arguments)] // BC6H unpacked endpoint fields
fn finish_1sub_tx<const SIGNED: bool>(
    out: &mut [f32; 64],
    rw: u32, gw: u32, bw: u32,
    rx: u32, gx: u32, bx: u32,
    hi: u64, prec: u32, dbits: u32,
) {
    let mask = if prec == 16 { 0xffff } else { (1u32 << prec) - 1 };
    let r1 = rw.wrapping_add(sext(rx, dbits) as u32) & mask;
    let g1 = gw.wrapping_add(sext(gx, dbits) as u32) & mask;
    let b1 = bw.wrapping_add(sext(bx, dbits) as u32) & mask;
    let u = |x: u32| {
        if SIGNED { unq_sf(sext(x, prec), prec) } else { unq_uf(x as i32, prec) }
    };
    emit_1sub::<SIGNED>(out, [[u(rw), u(gw), u(bw)], [u(r1), u(g1), u(b1)]], hi);
}

#[inline(always)]
fn decode_one_fast<const SIGNED: bool>(lo: u64, hi: u64, out: &mut [f32; 64]) -> bool {
    let low2 = lo & 3;
    if low2 == 0 {
        let rw = ((lo >> 5) & 0x3ff) as u32;
        let gw = ((lo >> 15) & 0x3ff) as u32;
        let bw = ((lo >> 25) & 0x3ff) as u32;
        let rx = ((lo >> 35) & 0x1f) as u32;
        let gx = ((lo >> 45) & 0x1f) as u32;
        let bx = ((lo >> 55) & 0x1f) as u32;
        let ry = ((hi >> 1) & 0x1f) as u32;
        let gy = ((((lo >> 2) & 1) << 4) | ((lo >> 41) & 0xf)) as u32;
        let by = ((((lo >> 3) & 1) << 4) | (((lo >> 61) | (hi << 3)) & 0xf)) as u32;
        let rz = ((hi >> 7) & 0x1f) as u32;
        let gz = ((((lo >> 40) & 1) << 4) | ((lo >> 51) & 0xf)) as u32;
        let bz = ((((lo >> 4) & 1) << 4) | ((lo >> 50) & 1) | (((lo >> 60) & 1) << 1) | (((hi >> 6) & 1) << 2) | (((hi >> 12) & 1) << 3)) as u32;
        finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 10, 5, 5, 5);
        return true;
    }
    if low2 == 1 {
        let rw = ((lo >> 5) & 0x7f) as u32;
        let gw = ((lo >> 15) & 0x7f) as u32;
        let bw = ((lo >> 25) & 0x7f) as u32;
        let rx = ((lo >> 35) & 0x3f) as u32;
        let gx = ((lo >> 45) & 0x3f) as u32;
        let bx = ((lo >> 55) & 0x3f) as u32;
        let ry = ((hi >> 1) & 0x3f) as u32;
        let gy = ((((lo >> 2) & 1) << 5) | (((lo >> 24) & 1) << 4) | ((lo >> 41) & 0xf)) as u32;
        let by = ((((lo >> 14) & 1) << 4) | (((lo >> 22) & 1) << 5) | (((lo >> 61) | (hi << 3)) & 0xf)) as u32;
        let rz = ((hi >> 7) & 0x3f) as u32;
        let gz = ((((lo >> 3) & 3) << 4) | ((lo >> 51) & 0xf)) as u32;
        let bzr = (lo >> 33) & 3;
        let bz = (((lo >> 12) & 3) | (((lo >> 23) & 1) << 2) | (((lo >> 32) & 1) << 3) | ((bzr & 1) << 5) | ((bzr & 2) << 3)) as u32;
        finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 7, 6, 6, 6);
        return true;
    }
    match lo & 0x1f {
        0x02 => {
            let rw = (((lo >> 5) & 0x3ff) | (((lo >> 40) & 1) << 10)) as u32;
            let gw = (((lo >> 15) & 0x3ff) | (((lo >> 49) & 1) << 10)) as u32;
            let bw = (((lo >> 25) & 0x3ff) | (((lo >> 59) & 1) << 10)) as u32;
            let rx = ((lo >> 35) & 0x1f) as u32;
            let gx = ((lo >> 45) & 0xf) as u32;
            let bx = ((lo >> 55) & 0xf) as u32;
            let ry = ((hi >> 1) & 0x1f) as u32;
            let gy = ((lo >> 41) & 0xf) as u32;
            let by = (((lo >> 61) | (hi << 3)) & 0xf) as u32;
            let rz = ((hi >> 7) & 0x1f) as u32;
            let gz = ((lo >> 51) & 0xf) as u32;
            let bz = (((lo >> 50) & 1) | (((lo >> 60) & 1) << 1) | (((hi >> 6) & 1) << 2) | (((hi >> 12) & 1) << 3)) as u32;
            finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 11, 5, 4, 4);
        }
        0x06 => {
            let rw = (((lo >> 5) & 0x3ff) | (((lo >> 39) & 1) << 10)) as u32;
            let gw = (((lo >> 15) & 0x3ff) | (((lo >> 50) & 1) << 10)) as u32;
            let bw = (((lo >> 25) & 0x3ff) | (((lo >> 59) & 1) << 10)) as u32;
            let rx = ((lo >> 35) & 0xf) as u32;
            let gx = ((lo >> 45) & 0x1f) as u32;
            let bx = ((lo >> 55) & 0xf) as u32;
            let ry = ((hi >> 1) & 0xf) as u32;
            let gy = (((lo >> 41) & 0xf) | (((hi >> 11) & 1) << 4)) as u32;
            let by = (((lo >> 61) | (hi << 3)) & 0xf) as u32;
            let rz = ((hi >> 7) & 0xf) as u32;
            let gz = ((((lo >> 40) & 1) << 4) | ((lo >> 51) & 0xf)) as u32;
            let bz = ((((lo >> 60) & 1) << 1) | ((hi >> 5) & 1) | (((hi >> 6) & 1) << 2) | (((hi >> 12) & 1) << 3)) as u32;
            finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 11, 4, 5, 4);
        }
        0x0a => {
            let rw = (((lo >> 5) & 0x3ff) | (((lo >> 39) & 1) << 10)) as u32;
            let gw = (((lo >> 15) & 0x3ff) | (((lo >> 49) & 1) << 10)) as u32;
            let bw = (((lo >> 25) & 0x3ff) | (((lo >> 60) & 1) << 10)) as u32;
            let rx = ((lo >> 35) & 0xf) as u32;
            let gx = ((lo >> 45) & 0xf) as u32;
            let bx = ((lo >> 55) & 0x1f) as u32;
            let ry = ((hi >> 1) & 0xf) as u32;
            let gy = ((lo >> 41) & 0xf) as u32;
            let by = ((((lo >> 40) & 1) << 4) | (((lo >> 61) | (hi << 3)) & 0xf)) as u32;
            let rz = ((hi >> 7) & 0xf) as u32;
            let gz = ((lo >> 51) & 0xf) as u32;
            let bzr = (hi >> 11) & 3;
            let bz = (((lo >> 50) & 1) | (((hi >> 5) & 3) << 1) | ((bzr & 1) << 4) | ((bzr & 2) << 2)) as u32;
            finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 11, 4, 4, 5);
        }
        0x0e => {
            let rw = ((lo >> 5) & 0x1ff) as u32;
            let gw = ((lo >> 15) & 0x1ff) as u32;
            let bw = ((lo >> 25) & 0x1ff) as u32;
            let rx = ((lo >> 35) & 0x1f) as u32;
            let gx = ((lo >> 45) & 0x1f) as u32;
            let bx = ((lo >> 55) & 0x1f) as u32;
            let ry = ((hi >> 1) & 0x1f) as u32;
            let gy = ((((lo >> 24) & 1) << 4) | ((lo >> 41) & 0xf)) as u32;
            let by = ((((lo >> 14) & 1) << 4) | (((lo >> 61) | (hi << 3)) & 0xf)) as u32;
            let rz = ((hi >> 7) & 0x1f) as u32;
            let gz = ((((lo >> 40) & 1) << 4) | ((lo >> 51) & 0xf)) as u32;
            let bz = ((((lo >> 34) & 1) << 4) | ((lo >> 50) & 1) | (((lo >> 60) & 1) << 1) | (((hi >> 6) & 1) << 2) | (((hi >> 12) & 1) << 3)) as u32;
            finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 9, 5, 5, 5);
        }
        0x12 => {
            let rw = ((lo >> 5) & 0xff) as u32;
            let gw = ((lo >> 15) & 0xff) as u32;
            let bw = ((lo >> 25) & 0xff) as u32;
            let rx = ((lo >> 35) & 0x3f) as u32;
            let gx = ((lo >> 45) & 0x1f) as u32;
            let bx = ((lo >> 55) & 0x1f) as u32;
            let ry = ((hi >> 1) & 0x3f) as u32;
            let gy = ((((lo >> 24) & 1) << 4) | ((lo >> 41) & 0xf)) as u32;
            let by = ((((lo >> 14) & 1) << 4) | (((lo >> 61) | (hi << 3)) & 0xf)) as u32;
            let rz = ((hi >> 7) & 0x3f) as u32;
            let gz = ((((lo >> 13) & 1) << 4) | ((lo >> 51) & 0xf)) as u32;
            let bz = ((((lo >> 23) & 1) << 2) | (((lo >> 33) & 3) << 3) | ((lo >> 50) & 1) | (((lo >> 60) & 1) << 1)) as u32;
            finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 8, 6, 5, 5);
        }
        0x16 => {
            let rw = ((lo >> 5) & 0xff) as u32;
            let gw = ((lo >> 15) & 0xff) as u32;
            let bw = ((lo >> 25) & 0xff) as u32;
            let rx = ((lo >> 35) & 0x1f) as u32;
            let gx = ((lo >> 45) & 0x3f) as u32;
            let bx = ((lo >> 55) & 0x1f) as u32;
            let ry = ((hi >> 1) & 0x1f) as u32;
            let gy = ((((lo >> 23) & 1) << 5) | (((lo >> 24) & 1) << 4) | ((lo >> 41) & 0xf)) as u32;
            let by = ((((lo >> 14) & 1) << 4) | (((lo >> 61) | (hi << 3)) & 0xf)) as u32;
            let rz = ((hi >> 7) & 0x1f) as u32;
            let gz = ((((lo >> 33) & 1) << 5) | (((lo >> 40) & 1) << 4) | ((lo >> 51) & 0xf)) as u32;
            let bz = (((lo >> 13) & 1) | (((lo >> 34) & 1) << 4) | (((lo >> 60) & 1) << 1) | (((hi >> 6) & 1) << 2) | (((hi >> 12) & 1) << 3)) as u32;
            finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 8, 5, 6, 5);
        }
        0x1a => {
            let rw = ((lo >> 5) & 0xff) as u32;
            let gw = ((lo >> 15) & 0xff) as u32;
            let bw = ((lo >> 25) & 0xff) as u32;
            let rx = ((lo >> 35) & 0x1f) as u32;
            let gx = ((lo >> 45) & 0x1f) as u32;
            let bx = ((lo >> 55) & 0x3f) as u32;
            let ry = ((hi >> 1) & 0x1f) as u32;
            let gy = ((((lo >> 24) & 1) << 4) | ((lo >> 41) & 0xf)) as u32;
            let by = ((((lo >> 14) & 1) << 4) | (((lo >> 23) & 1) << 5) | (((lo >> 61) | (hi << 3)) & 0xf)) as u32;
            let rz = ((hi >> 7) & 0x1f) as u32;
            let gz = ((((lo >> 40) & 1) << 4) | ((lo >> 51) & 0xf)) as u32;
            let bzr = (lo >> 33) & 3;
            let bz = ((((lo >> 13) & 1) << 1) | ((bzr & 1) << 5) | ((bzr & 2) << 3) | ((lo >> 50) & 1) | (((hi >> 6) & 1) << 2) | (((hi >> 12) & 1) << 3)) as u32;
            finish_2sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, ry, gy, by, rz, gz, bz, hi, ((hi >> 13) & 0x1f) as usize, 8, 5, 5, 6);
        }
        0x1e => {
            let rw = ((lo >> 5) & 0x3f) as u32;
            let gw = ((lo >> 15) & 0x3f) as u32;
            let bw = ((lo >> 25) & 0x3f) as u32;
            let rx = ((lo >> 35) & 0x3f) as u32;
            let gx = ((lo >> 45) & 0x3f) as u32;
            let bx = ((lo >> 55) & 0x3f) as u32;
            let ry = ((hi >> 1) & 0x3f) as u32;
            let gy = ((((lo >> 21) & 1) << 5) | (((lo >> 24) & 1) << 4) | ((lo >> 41) & 0xf)) as u32;
            let by = ((((lo >> 14) & 1) << 4) | (((lo >> 22) & 1) << 5) | (((lo >> 61) | (hi << 3)) & 0xf)) as u32;
            let rz = ((hi >> 7) & 0x3f) as u32;
            let gz = ((((lo >> 11) & 1) << 4) | (((lo >> 31) & 1) << 5) | ((lo >> 51) & 0xf)) as u32;
            let bzr = (lo >> 33) & 3;
            let bz = (((lo >> 12) & 3) | (((lo >> 23) & 1) << 2) | (((lo >> 32) & 1) << 3) | ((bzr & 1) << 5) | ((bzr & 2) << 3)) as u32;
            let u = |x: u32| {
                if SIGNED { unq_sf(sext(x, 6), 6) } else { unq_uf(x as i32, 6) }
            };
            emit_2sub::<SIGNED>(out, [[u(rw), u(gw), u(bw)], [u(rx), u(gx), u(bx)]], [[u(ry), u(gy), u(by)], [u(rz), u(gz), u(bz)]], hi, ((hi >> 13) & 0x1f) as usize);
        }
        0x03 => {
            let rw = ((lo >> 5) & 0x3ff) as u32;
            let gw = ((lo >> 15) & 0x3ff) as u32;
            let bw = ((lo >> 25) & 0x3ff) as u32;
            let rx = ((lo >> 35) & 0x3ff) as u32;
            let gx = ((lo >> 45) & 0x3ff) as u32;
            let bx = (((lo >> 55) | (hi << 9)) & 0x3ff) as u32;
            let u = |x: u32| {
                if SIGNED { unq_sf(sext(x, 10), 10) } else { unq_uf(x as i32, 10) }
            };
            emit_1sub::<SIGNED>(out, [[u(rw), u(gw), u(bw)], [u(rx), u(gx), u(bx)]], hi);
        }
        0x07 => {
            let rw = (((lo >> 5) & 0x3ff) | (((lo >> 44) & 1) << 10)) as u32;
            let gw = (((lo >> 15) & 0x3ff) | (((lo >> 54) & 1) << 10)) as u32;
            let bw = (((lo >> 25) & 0x3ff) | ((hi & 1) << 10)) as u32;
            let rx = ((lo >> 35) & 0x1ff) as u32;
            let gx = ((lo >> 45) & 0x1ff) as u32;
            let bx = ((lo >> 55) & 0x1ff) as u32;
            finish_1sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, hi, 11, 9);
        }
        0x0b => {
            let rwr = (lo >> 43) & 3;
            let gwr = (lo >> 53) & 3;
            let bwr = ((lo >> 63) | (hi << 1)) & 3;
            let rw = (((lo >> 5) & 0x3ff) | ((rwr & 1) << 11) | ((rwr & 2) << 9)) as u32;
            let gw = (((lo >> 15) & 0x3ff) | ((gwr & 1) << 11) | ((gwr & 2) << 9)) as u32;
            let bw = (((lo >> 25) & 0x3ff) | ((bwr & 1) << 11) | ((bwr & 2) << 9)) as u32;
            let rx = ((lo >> 35) & 0xff) as u32;
            let gx = ((lo >> 45) & 0xff) as u32;
            let bx = ((lo >> 55) & 0xff) as u32;
            finish_1sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, hi, 12, 8);
        }
        0x0f => {
            let rwr = (lo >> 39) & 0x3f;
            let gwr = (lo >> 49) & 0x3f;
            let bwr = ((lo >> 59) | (hi << 5)) & 0x3f;
            let rev6 = |x: u64| {
                ((x & 1) << 5) | ((x & 2) << 3) | ((x & 4) << 1)
                    | ((x & 8) >> 1) | ((x & 0x10) >> 3) | ((x & 0x20) >> 5)
            };
            let rw = (((lo >> 5) & 0x3ff) | (rev6(rwr) << 10)) as u32;
            let gw = (((lo >> 15) & 0x3ff) | (rev6(gwr) << 10)) as u32;
            let bw = (((lo >> 25) & 0x3ff) | (rev6(bwr) << 10)) as u32;
            let rx = ((lo >> 35) & 0xf) as u32;
            let gx = ((lo >> 45) & 0xf) as u32;
            let bx = ((lo >> 55) & 0xf) as u32;
            finish_1sub_tx::<SIGNED>(out, rw, gw, bw, rx, gx, bx, hi, 16, 4);
        }
        _ => return false,
    }
    true
}

#[inline(never)]
fn live_rust_decode(blocks: &[u8], out: &mut [f32], fmt: BcFormat) {
    let n = blocks.len() / 16;
    let code = fmt as u32;
    for i in 0..n {
        let texels = decode_block(code, &blocks[i * 16..(i + 1) * 16]).expect("valid block");
        let dst = &mut out[i * 64..(i + 1) * 64];
        for t in 0..16 {
            dst[t * 4..t * 4 + 4].copy_from_slice(&texels[t]);
        }
    }
}

#[inline(never)]
fn fast_safe_rust_decode(blocks: &[u8], out: &mut [f32], signed: bool) {
    let n = blocks.len() / 16;
    assert!(out.len() >= n * 64);
    if signed {
        for i in 0..n {
            let b = &blocks[i * 16..(i + 1) * 16];
            let lo = u64::from_le_bytes(b[0..8].try_into().unwrap());
            let hi = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let dst: &mut [f32; 64] = (&mut out[i * 64..(i + 1) * 64]).try_into().unwrap();
            assert!(decode_one_fast::<true>(lo, hi, dst));
        }
    } else {
        for i in 0..n {
            let b = &blocks[i * 16..(i + 1) * 16];
            let lo = u64::from_le_bytes(b[0..8].try_into().unwrap());
            let hi = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let dst: &mut [f32; 64] = (&mut out[i * 64..(i + 1) * 64]).try_into().unwrap();
            assert!(decode_one_fast::<false>(lo, hi, dst));
        }
    }
}

fn pin_p_core(cpu: usize) {
    let _ = cpu;
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        if rc != 0 {
            eprintln!("warning: sched_setaffinity({cpu}) failed");
        }
    }
}

fn make_blocks(count: usize, seed: &mut u64) -> Vec<u8> {
    const HDRS: [u8; 14] = [0x00, 0x01, 0x02, 0x06, 0x0a, 0x0e, 0x12, 0x16, 0x1a, 0x1e, 0x03, 0x07, 0x0b, 0x0f];
    let mut out = vec![0u8; count * 16];
    for i in 0..count {
        let mut blk = [0u8; 16];
        for b in &mut blk {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *b = *seed as u8;
        }
        let m = (i * 7 + ((*seed as usize) & 3)) % 14;
        let mask = if m < 2 { 0x03 } else { 0x1f };
        blk[0] = (blk[0] & !mask) | HDRS[m];
        out[i * 16..(i + 1) * 16].copy_from_slice(&blk);
    }
    out
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    pin_p_core(2);
    const ROUNDS: usize = 11;
    let sizes = [256usize, 4096, 65536];
    let mut seed = 0xfeed_face_cafe_1234u64;

    println!("pinned to P-core 2 | target_feature avx2={} f16c={}", cfg!(target_feature = "avx2"), cfg!(target_feature = "f16c"));
    println!("{:>6} {:>4} | {:>10} {:>10} {:>10} | {:>8} {:>8} | {:>10}",
        "blocks", "fmt", "live_us", "fastR_us", "blood_us", "B/live", "B/fastR", "B_Mtex/s");

    for fmt in [BcFormat::Bc6hUf16, BcFormat::Bc6hSf16] {
        let signed = fmt.is_signed();
        let tag = if signed { "SF16" } else { "UF16" };
        for &n in &sizes {
            let blocks = make_blocks(n, &mut seed);
            let mut out_live = vec![0f32; n * 64];
            let mut out_fast = vec![0f32; n * 64];
            let mut out_blood = vec![0f32; n * 64];

            live_rust_decode(&blocks, &mut out_live, fmt);
            fast_safe_rust_decode(&blocks, &mut out_fast, signed);
            bc6h_decode::decode_blocks(&blocks, &mut out_blood, n, signed).unwrap();

            for i in 0..n * 64 {
                assert_eq!(out_fast[i].to_bits(), out_live[i].to_bits(), "fastR mismatch at {tag} n={n} i={i}");
                assert_eq!(out_blood[i].to_bits(), out_live[i].to_bits(), "blood mismatch at {tag} n={n} i={i}");
            }

            let iters = (65536 / n).max(4);
            let mut times = [Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS)];
            for r in 0..ROUNDS {
                for step in 0..3 {
                    let arm = (r + step) % 3;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        match arm {
                            0 => live_rust_decode(black_box(&blocks), black_box(&mut out_live), fmt),
                            1 => fast_safe_rust_decode(black_box(&blocks), black_box(&mut out_fast), signed),
                            _ => {
                                let _ = black_box(bc6h_decode::decode_blocks(black_box(&blocks), black_box(&mut out_blood), n, signed));
                            }
                        }
                    }
                    let us = t0.elapsed().as_nanos() as f64 / 1e3 / iters as f64;
                    times[arm].push(us);
                }
            }
            let [live_us, fast_us, blood_us] = times.map(median);
            let mtex_s = (n as f64 * 16.0) / blood_us;
            println!(
                "{n:>6} {tag:>4} | {live_us:>10.2} {fast_us:>10.2} {blood_us:>10.2} | {:>7.2}x {:>7.2}x | {mtex_s:>10.1}",
                live_us / blood_us,
                fast_us / blood_us,
            );
        }
    }
}
