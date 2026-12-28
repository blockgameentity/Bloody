//! `blood/kernels/bcpack_blocks.blood` in safe Rust, line for line: the fair opponent for `bcpack_blocks`.

use std::arch::x86_64::{_mm_shuffle_epi8};
use std::simd::{ToBytes, prelude::*};
use victory_blood::bcpack_blocks::{BlockScratch, BlockTables};

#[inline(always)]
fn spread4(v: u32) -> u32 {
    let x = v & 15;
    (x & 1) | ((x & 2) << 1) | ((x & 4) << 2) | ((x & 8) << 3)
}

#[inline(always)]
fn interleave(a: u8, b: u8) -> usize {
    (spread4(u32::from(a)) | (spread4(u32::from(b)) << 1)) as usize
}

#[inline(always)]
fn refs1(s0: u8, s1: u8) -> (usize, usize) {
    let d = u32::from(s0);
    let delta = ((d >> 1) ^ 0u32.wrapping_sub(d & 1)) & 255;
    let ix = u32::from(s1);
    (((ix.wrapping_add(delta)) & 255) as usize, ix as usize)
}

#[inline(always)]
pub(super) fn refs2(s0: u8, s1: u8, s2: u8, s3: u8) -> (usize, usize) {
    let d = interleave(s0, s1) as u32;
    let ix = interleave(s2, s3) as u32;
    let delta = ((d >> 1) ^ 0u32.wrapping_sub(d & 1)) & 255;
    (((ix.wrapping_add(delta)) & 255) as usize, ix as usize)
}

#[inline(always)]
fn zz8(v: u8) -> u8 {
    let x = u32::from(v);
    ((x >> 1) ^ 0u32.wrapping_sub(x & 1)) as u8
}

#[inline(always)]
pub(super) fn zz16(v: u8) -> u16 {
    let x = u32::from(v);
    ((x >> 1) ^ 0u32.wrapping_sub(x & 1)) as u16
}

#[inline(always)]
pub(super) fn zz16_u32(v: u32) -> u16 {
    ((v >> 1) ^ 0u32.wrapping_sub(v & 1)) as u16
}

#[inline(always)]
fn pack_2b_8(v: u64) -> u64 {
    let a = (v & 0x0003_0003_0003_0003) | ((v >> 6) & 0x000c_000c_000c_000c);
    a.wrapping_mul(0x0001_0010_0100_1000) >> 48
}

#[inline(always)]
fn pack_3b_8(v: u64) -> u64 {
    let a = (v & 0x0007_0007_0007_0007) | ((v & 0x0700_0700_0700_0700) >> 5);
    let b = (a | (a >> 10)) & 0x0000_0fff_0000_0fff;
    (b & 0xfff) | ((b >> 20) & 0x00fff000)
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn bc1_word(ep: u64, ix: u8x16) -> u64 {
    let map = u8x16::from_array([0, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    let mapped = u8x16::from(_mm_shuffle_epi8(map.into(), ix.into()));
    let w = u64x2::from_ne_bytes(mapped.to_ne_bytes()).to_array();
    let bits = pack_2b_8(w[0]) | (pack_2b_8(w[1]) << 16);
    let c0 = ((ep & 31) << 11) | (((ep >> 8) & 63) << 5) | ((ep >> 16) & 31);
    let c1 = (((ep >> 24) & 31) << 11) | (((ep >> 32) & 63) << 5) | ((ep >> 40) & 31);
    c0 | (c1 << 16) | (bits << 32)
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn bc4_word(e0: u64, e1: u64, ix: u8x16) -> u64 {
    let map = u8x16::from_array([0, 2, 3, 4, 5, 6, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    let mapped = u8x16::from(_mm_shuffle_epi8(map.into(), ix.into()));
    let w = u64x2::from_ne_bytes(mapped.to_ne_bytes()).to_array();
    let bits = pack_3b_8(w[0]) | (pack_3b_8(w[1]) << 24);
    ((e0 ^ 0x80) & 255) | (((e1 ^ 0x80) & 255) << 8) | (bits << 16)
}

#[inline(always)]
fn load_pairs8(lut: &[u16; 64], r: &[u8]) -> u8x16 {
    let lo = u64::from(lut[(r[0] & 63) as usize])
        | (u64::from(lut[(r[1] & 63) as usize]) << 16)
        | (u64::from(lut[(r[2] & 63) as usize]) << 32)
        | (u64::from(lut[(r[3] & 63) as usize]) << 48);
    let hi = u64::from(lut[(r[4] & 63) as usize])
        | (u64::from(lut[(r[5] & 63) as usize]) << 16)
        | (u64::from(lut[(r[6] & 63) as usize]) << 32)
        | (u64::from(lut[(r[7] & 63) as usize]) << 48);
    u8x16::from_ne_bytes(u64x2::from_array([lo, hi]).to_ne_bytes())
}

#[inline(always)]
pub(super) fn pack_ix2(ix: u16x16) -> u64 {
    let w = u64x4::from_ne_bytes((ix >> u16x16::splat(14)).to_ne_bytes()).to_array();
    let m = 0x0001_0004_0010_0040u64;
    (w[0].wrapping_mul(m) >> 48)
        | ((w[1].wrapping_mul(m) >> 48) << 8)
        | ((w[2].wrapping_mul(m) >> 48) << 16)
        | ((w[3].wrapping_mul(m) >> 48) << 24)
}

#[inline(always)]
pub(super) fn pack_ix3(ix: u16x16) -> u64 {
    let w = u64x4::from_ne_bytes((ix >> u16x16::splat(13)).to_ne_bytes()).to_array();
    let m = 0x0001_0008_0040_0200u64;
    (w[0].wrapping_mul(m) >> 48)
        | ((w[1].wrapping_mul(m) >> 48) << 12)
        | ((w[2].wrapping_mul(m) >> 48) << 24)
        | ((w[3].wrapping_mul(m) >> 48) << 36)
}

#[inline(always)]
pub(super) fn pack_ix4(ix: u16x16) -> u64 {
    let w = u64x4::from_ne_bytes((ix >> u16x16::splat(12)).to_ne_bytes()).to_array();
    let m = 0x0001_0010_0100_1000u64;
    (w[0].wrapping_mul(m) >> 48)
        | ((w[1].wrapping_mul(m) >> 48) << 16)
        | ((w[2].wrapping_mul(m) >> 48) << 32)
        | ((w[3].wrapping_mul(m) >> 48) << 48)
}

#[inline(always)]
pub(super) fn drop_bit(r: u64, lo_mask: u64) -> u64 {
    (r & lo_mask) | ((r >> 1) & !lo_mask)
}

#[inline(always)] #[allow(clippy::too_many_arguments)] // nibble LUT gather helper
pub(super) fn load_nibbles(no: &[u32; 256], ne: &[u32; 256], rec: &[u8], o0: usize, o1: usize, o2: usize, o3: usize, sh: u16) -> u16x16 {
    let v = u32x8::from_array([
        no[rec[o0] as usize], no[rec[o0 + 1] as usize],
        no[rec[o1] as usize], no[rec[o1 + 1] as usize],
        no[rec[o2] as usize], no[rec[o2 + 1] as usize],
        ne[rec[o3] as usize], ne[rec[o3 + 1] as usize],
    ]);
    u16x16::from_ne_bytes(v.to_ne_bytes()) << u16x16::splat(sh)
}

pub fn unpack_records(bc: u8, rec: &[u8], stride: usize, dst: &mut [u8], bt: &BlockTables, s: &mut BlockScratch) {
    assert!(victory_blood::bcpack::supported());
    unsafe {
        match bc {
            1 => run_bc1(bt, rec, stride, dst, s),
            3 => run_bc3(bt, rec, stride, dst, s),
            4 => run_bc4(bt, rec, stride, dst, s),
            5 => run_bc5(bt, rec, stride, dst, s),
            6 => super::matched_bc67::run_bc6(bt, rec, stride, dst, s),
            _ => super::matched_bc67::run_bc7(bt, rec, stride, dst, s),
        }
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn run_bc1(bt: &BlockTables, rec: &[u8], stride: usize, dst: &mut [u8], s: &mut BlockScratch) {
    let mask = 0x0000_1f3f_1f1f_3f1fu64;
    for (i, block) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let r = &rec[i * stride..i * stride + 12];
        let (ep_r, ix_r) = refs1(r[0], r[1]);
        let es = i.wrapping_sub(ep_r) & 255;
        let is = i.wrapping_sub(ix_r) & 255;
        let ep_rf = if ep_r == 0 { 0 } else if ep_r <= i { s.ep64[es] } else { bt.bc1_ep[es] };
        let ix_rf = if ix_r == 0 {
            u8x16::splat(0)
        } else if ix_r <= i {
            u8x16::from_slice(&s.ix8[is * 16..])
        } else {
            u8x16::from_slice(&bt.bc1_ix[is * 16..])
        };
        let res_ep = u64::from_le_bytes([zz8(r[2]), zz8(r[3]), zz8(r[4]), zz8(r[5]), zz8(r[6]), zz8(r[7]), 0, 0]);
        let ep = (res_ep & mask).wrapping_add(ep_rf & mask) & mask;
        let q0 = bt.lut_q1[r[8] as usize];
        let q1 = bt.lut_q1[r[9] as usize];
        let q2 = bt.lut_q1[r[10] as usize];
        let q3 = bt.lut_q1[r[11] as usize];
        let res_ix = u8x16::from_ne_bytes(u64x2::from_array([q0 | (q1 << 16), q2 | (q3 << 16)]).to_ne_bytes());
        let ix = (res_ix + ix_rf) & u8x16::splat(3);
        let hs = i & 255;
        s.ep64[hs] = ep;
        ix.copy_to_slice(&mut s.ix8[hs * 16..hs * 16 + 16]);
        block.copy_from_slice(&bc1_word(ep, ix).to_le_bytes());
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn run_bc4(bt: &BlockTables, rec: &[u8], stride: usize, dst: &mut [u8], s: &mut BlockScratch) {
    for (i, block) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let r = &rec[i * stride..i * stride + 12];
        let (ep_r, ix_r) = refs1(r[0], r[1]);
        let es = i.wrapping_sub(ep_r) & 255;
        let is = i.wrapping_sub(ix_r) & 255;
        let ep_rf = if ep_r == 0 { 0 } else if ep_r <= i { u64::from(s.ep16[es]) } else { u64::from(bt.bc4_ep[es]) };
        let ix_rf = if ix_r == 0 {
            u8x16::splat(0)
        } else if ix_r <= i {
            u8x16::from_slice(&s.ix8[is * 16..])
        } else {
            u8x16::from_slice(&bt.bc4_ix[is * 16..])
        };
        let e0 = (u64::from(zz8(r[2])) + (ep_rf & 255)) & 255;
        let e1 = (u64::from(zz8(r[3])) + ((ep_rf >> 8) & 255)) & 255;
        let ix = (load_pairs8(&bt.lut_p4, &r[4..12]) + ix_rf) & u8x16::splat(7);
        let hs = i & 255;
        s.ep16[hs] = (e0 | (e1 << 8)) as u16;
        ix.copy_to_slice(&mut s.ix8[hs * 16..hs * 16 + 16]);
        block.copy_from_slice(&bc4_word(e0, e1, ix).to_le_bytes());
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn run_bc3(bt: &BlockTables, rec: &[u8], stride: usize, dst: &mut [u8], s: &mut BlockScratch) {
    let mask = 0x0000_1f3f_1f1f_3f1fu64;
    for (i, block) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let r = &rec[i * stride..i * stride + 24];
        let (ep_r, ix_r) = refs2(r[0], r[1], r[2], r[3]);
        let es = i.wrapping_sub(ep_r) & 255;
        let is = i.wrapping_sub(ix_r) & 255;
        let ep_rf = if ep_r == 0 { 0 } else if ep_r <= i { s.ep64[es] } else { bt.bc3_ep[es] };
        let (ix_a_rf, ix_c_rf) = if ix_r == 0 {
            (u8x16::splat(0), u8x16::splat(0))
        } else if ix_r <= i {
            (u8x16::from_slice(&s.ix8[is * 32..]), u8x16::from_slice(&s.ix8[is * 32 + 16..]))
        } else {
            (u8x16::from_slice(&bt.bc3_ix[is * 32..]), u8x16::from_slice(&bt.bc3_ix[is * 32 + 16..]))
        };
        let res_c = u64::from_le_bytes([zz8(r[14]), zz8(r[16]), zz8(r[18]), zz8(r[15]), zz8(r[17]), zz8(r[19]), 0, 0]);
        let cep = (res_c & mask).wrapping_add(ep_rf & mask) & mask;
        let a0 = (u64::from(zz8(r[4])) + ((ep_rf >> 48) & 255)) & 255;
        let a1 = (u64::from(zz8(r[5])) + ((ep_rf >> 56) & 255)) & 255;
        let ix_a = (load_pairs8(&bt.lut_p3a, &r[6..14]) + ix_a_rf) & u8x16::splat(7);
        let q0 = bt.lut_q3c[r[20] as usize];
        let q1 = bt.lut_q3c[r[21] as usize];
        let q2 = bt.lut_q3c[r[22] as usize];
        let q3 = bt.lut_q3c[r[23] as usize];
        let ix_c = (u8x16::from_ne_bytes(u64x2::from_array([q0 | (q1 << 16), q2 | (q3 << 16)]).to_ne_bytes()) + ix_c_rf) & u8x16::splat(3);
        let hs = i & 255;
        s.ep64[hs] = cep | (a0 << 48) | (a1 << 56);
        ix_a.copy_to_slice(&mut s.ix8[hs * 32..hs * 32 + 16]);
        ix_c.copy_to_slice(&mut s.ix8[hs * 32 + 16..hs * 32 + 32]);
        block[..8].copy_from_slice(&bc4_word(a0, a1, ix_a).to_le_bytes());
        block[8..].copy_from_slice(&bc1_word(cep, ix_c).to_le_bytes());
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn run_bc5(bt: &BlockTables, rec: &[u8], stride: usize, dst: &mut [u8], s: &mut BlockScratch) {
    for (i, block) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let r = &rec[i * stride..i * stride + 24];
        let (ep_r, ix_r) = refs2(r[0], r[1], r[2], r[3]);
        let es = i.wrapping_sub(ep_r) & 255;
        let is = i.wrapping_sub(ix_r) & 255;
        let ep_rf = if ep_r == 0 { 0 } else if ep_r <= i { u64::from(s.ep32[es]) } else { u64::from(bt.bc5_ep[es]) };
        let (ix0_rf, ix1_rf) = if ix_r == 0 {
            (u8x16::splat(0), u8x16::splat(0))
        } else if ix_r <= i {
            (u8x16::from_slice(&s.ix8[is * 32..]), u8x16::from_slice(&s.ix8[is * 32 + 16..]))
        } else {
            (u8x16::from_slice(&bt.bc5_ix[is * 32..]), u8x16::from_slice(&bt.bc5_ix[is * 32 + 16..]))
        };
        let e0 = (u64::from(zz8(r[4])) + (ep_rf & 255)) & 255;
        let e1 = (u64::from(zz8(r[5])) + ((ep_rf >> 8) & 255)) & 255;
        let e2 = (u64::from(zz8(r[6])) + ((ep_rf >> 16) & 255)) & 255;
        let e3 = (u64::from(zz8(r[7])) + ((ep_rf >> 24) & 255)) & 255;
        let ix0 = (load_pairs8(&bt.lut_p5, &r[8..16]) + ix0_rf) & u8x16::splat(7);
        let ix1 = (load_pairs8(&bt.lut_p5, &r[16..24]) + ix1_rf) & u8x16::splat(7);
        let hs = i & 255;
        s.ep32[hs] = (e0 | (e1 << 8) | (e2 << 16) | (e3 << 24)) as u32;
        ix0.copy_to_slice(&mut s.ix8[hs * 32..hs * 32 + 16]);
        ix1.copy_to_slice(&mut s.ix8[hs * 32 + 16..hs * 32 + 32]);
        block[..8].copy_from_slice(&bc4_word(e0, e1, ix0).to_le_bytes());
        block[8..].copy_from_slice(&bc4_word(e2, e3, ix1).to_le_bytes());
    }
}

