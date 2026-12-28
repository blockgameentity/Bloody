//! BC6H and BC7 matched safe-Rust assemblers (split out of `matched_blocks.rs` for the line cap).

use std::simd::prelude::*;
use victory_blood::bcpack_blocks::{BlockScratch, BlockTables};

use super::matched_blocks::{drop_bit, load_nibbles, pack_ix2, pack_ix3, pack_ix4, refs2, zz16, zz16_u32};

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn bc6_pack_hdr(mode: u64, e: [u16; 16], s0: u16, s1: u16, s2: u16, s3: u16, part: u64) -> (u64, u64) {
    let r0 = u64::from((e[0] ^ 0x8000) >> s0); let g0 = u64::from((e[1] ^ 0x8000) >> s0); let b0 = u64::from((e[2] ^ 0x8000) >> s0);
    let r1 = u64::from((e[3] ^ 0x8000) >> s1); let g1 = u64::from((e[4] ^ 0x8000) >> s2); let b1 = u64::from((e[5] ^ 0x8000) >> s3);
    let r2 = u64::from((e[6] ^ 0x8000) >> s1); let g2 = u64::from((e[7] ^ 0x8000) >> s2); let b2 = u64::from((e[8] ^ 0x8000) >> s3);
    let r3 = u64::from((e[9] ^ 0x8000) >> s1); let g3 = u64::from((e[10] ^ 0x8000) >> s2); let b3 = u64::from((e[11] ^ 0x8000) >> s3);
    match mode {
        1 => (
            (((g2 >> 4) & 1) << 2) | (((b2 >> 4) & 1) << 3) | (((b3 >> 4) & 1) << 4)
            | ((r0 & 1023) << 5) | ((g0 & 1023) << 15) | ((b0 & 1023) << 25)
            | ((r1 & 31) << 35) | (((g3 >> 4) & 1) << 40) | ((g2 & 15) << 41)
            | ((g1 & 31) << 45) | ((b3 & 1) << 50) | ((g3 & 15) << 51)
            | ((b1 & 31) << 55) | (((b3 >> 1) & 1) << 60) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 31) << 1) | (((b3 >> 2) & 1) << 6) | ((r3 & 31) << 7) | (((b3 >> 3) & 1) << 12) | ((part & 31) << 13),
        ),
        2 => (
            1 | (((g2 >> 5) & 1) << 2) | (((g3 >> 4) & 1) << 3) | (((g3 >> 5) & 1) << 4)
            | ((r0 & 127) << 5) | ((b3 & 1) << 12) | (((b3 >> 1) & 1) << 13) | (((b2 >> 4) & 1) << 14)
            | ((g0 & 127) << 15) | (((b2 >> 5) & 1) << 22) | (((b3 >> 2) & 1) << 23) | (((g2 >> 4) & 1) << 24)
            | ((b0 & 127) << 25) | (((b3 >> 3) & 1) << 32) | (((b3 >> 5) & 1) << 33) | (((b3 >> 4) & 1) << 34)
            | ((r1 & 63) << 35) | ((g2 & 15) << 41) | ((g1 & 63) << 45) | ((g3 & 15) << 51)
            | ((b1 & 63) << 55) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 63) << 1) | ((r3 & 63) << 7) | ((part & 31) << 13),
        ),
        3 => (
            2 | ((r0 & 1023) << 5) | ((g0 & 1023) << 15) | ((b0 & 1023) << 25)
            | ((r1 & 31) << 35) | (((r0 >> 10) & 1) << 40) | ((g2 & 15) << 41)
            | ((g1 & 15) << 45) | (((g0 >> 10) & 1) << 49) | ((b3 & 1) << 50)
            | ((g3 & 15) << 51) | ((b1 & 15) << 55) | (((b0 >> 10) & 1) << 59)
            | (((b3 >> 1) & 1) << 60) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 31) << 1) | (((b3 >> 2) & 1) << 6) | ((r3 & 31) << 7) | (((b3 >> 3) & 1) << 12) | ((part & 31) << 13),
        ),
        4 => (
            6 | ((r0 & 1023) << 5) | ((g0 & 1023) << 15) | ((b0 & 1023) << 25)
            | ((r1 & 15) << 35) | (((r0 >> 10) & 1) << 39) | (((g3 >> 4) & 1) << 40)
            | ((g2 & 15) << 41) | ((g1 & 31) << 45) | (((g0 >> 10) & 1) << 50)
            | ((g3 & 15) << 51) | ((b1 & 15) << 55) | (((b0 >> 10) & 1) << 59)
            | (((b3 >> 1) & 1) << 60) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 15) << 1) | ((b3 & 1) << 5) | (((b3 >> 2) & 1) << 6) | ((r3 & 15) << 7) | (((g2 >> 4) & 1) << 11) | (((b3 >> 3) & 1) << 12) | ((part & 31) << 13),
        ),
        5 => (
            10 | ((r0 & 1023) << 5) | ((g0 & 1023) << 15) | ((b0 & 1023) << 25)
            | ((r1 & 15) << 35) | (((r0 >> 10) & 1) << 39) | (((b2 >> 4) & 1) << 40)
            | ((g2 & 15) << 41) | ((g1 & 15) << 45) | (((g0 >> 10) & 1) << 49)
            | ((b3 & 1) << 50) | ((g3 & 15) << 51) | ((b1 & 31) << 55)
            | (((b0 >> 10) & 1) << 60) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 15) << 1) | (((b3 >> 1) & 1) << 5) | (((b3 >> 2) & 1) << 6) | ((r3 & 15) << 7) | (((b3 >> 4) & 1) << 11) | (((b3 >> 3) & 1) << 12) | ((part & 31) << 13),
        ),
        6 => (
            14 | ((r0 & 511) << 5) | (((b2 >> 4) & 1) << 14)
            | ((g0 & 511) << 15) | (((g2 >> 4) & 1) << 24)
            | ((b0 & 511) << 25) | (((b3 >> 4) & 1) << 34)
            | ((r1 & 31) << 35) | (((g3 >> 4) & 1) << 40) | ((g2 & 15) << 41)
            | ((g1 & 31) << 45) | ((b3 & 1) << 50) | ((g3 & 15) << 51)
            | ((b1 & 31) << 55) | (((b3 >> 1) & 1) << 60) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 31) << 1) | (((b3 >> 2) & 1) << 6) | ((r3 & 31) << 7) | (((b3 >> 3) & 1) << 12) | ((part & 31) << 13),
        ),
        7 => (
            18 | ((r0 & 255) << 5) | (((g3 >> 4) & 1) << 13) | (((b2 >> 4) & 1) << 14)
            | ((g0 & 255) << 15) | (((b3 >> 2) & 1) << 23) | (((g2 >> 4) & 1) << 24)
            | ((b0 & 255) << 25) | (((b3 >> 3) & 1) << 33) | (((b3 >> 4) & 1) << 34)
            | ((r1 & 63) << 35) | ((g2 & 15) << 41) | ((g1 & 31) << 45) | ((b3 & 1) << 50)
            | ((g3 & 15) << 51) | ((b1 & 31) << 55) | (((b3 >> 1) & 1) << 60) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 63) << 1) | ((r3 & 63) << 7) | ((part & 31) << 13),
        ),
        8 => (
            22 | ((r0 & 255) << 5) | ((b3 & 1) << 13) | (((b2 >> 4) & 1) << 14)
            | ((g0 & 255) << 15) | (((g2 >> 5) & 1) << 23) | (((g2 >> 4) & 1) << 24)
            | ((b0 & 255) << 25) | (((g3 >> 5) & 1) << 33) | (((b3 >> 4) & 1) << 34)
            | ((r1 & 31) << 35) | (((g3 >> 4) & 1) << 40) | ((g2 & 15) << 41)
            | ((g1 & 63) << 45) | ((g3 & 15) << 51) | ((b1 & 31) << 55)
            | (((b3 >> 1) & 1) << 60) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 31) << 1) | (((b3 >> 2) & 1) << 6) | ((r3 & 31) << 7) | (((b3 >> 3) & 1) << 12) | ((part & 31) << 13),
        ),
        9 => (
            26 | ((r0 & 255) << 5) | (((b3 >> 1) & 1) << 13) | (((b2 >> 4) & 1) << 14)
            | ((g0 & 255) << 15) | (((b2 >> 5) & 1) << 23) | (((g2 >> 4) & 1) << 24)
            | ((b0 & 255) << 25) | (((b3 >> 5) & 1) << 33) | (((b3 >> 4) & 1) << 34)
            | ((r1 & 31) << 35) | (((g3 >> 4) & 1) << 40) | ((g2 & 15) << 41)
            | ((g1 & 31) << 45) | ((b3 & 1) << 50) | ((g3 & 15) << 51)
            | ((b1 & 63) << 55) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 31) << 1) | (((b3 >> 2) & 1) << 6) | ((r3 & 31) << 7) | (((b3 >> 3) & 1) << 12) | ((part & 31) << 13),
        ),
        10 => (
            30 | ((r0 & 63) << 5) | (((g3 >> 4) & 1) << 11) | ((b3 & 1) << 12) | (((b3 >> 1) & 1) << 13) | (((b2 >> 4) & 1) << 14)
            | ((g0 & 63) << 15) | (((g2 >> 5) & 1) << 21) | (((b2 >> 5) & 1) << 22) | (((b3 >> 2) & 1) << 23) | (((g2 >> 4) & 1) << 24)
            | ((b0 & 63) << 25) | (((g3 >> 5) & 1) << 31) | (((b3 >> 3) & 1) << 32) | (((b3 >> 5) & 1) << 33) | (((b3 >> 4) & 1) << 34)
            | ((r1 & 63) << 35) | ((g2 & 15) << 41) | ((g1 & 63) << 45) | ((g3 & 15) << 51)
            | ((b1 & 63) << 55) | ((b2 & 15) << 61),
            ((b2 & 15) >> 3) | ((r2 & 63) << 1) | ((r3 & 63) << 7) | ((part & 31) << 13),
        ),
        11 => (
            3 | ((r0 & 1023) << 5) | ((g0 & 1023) << 15) | ((b0 & 1023) << 25)
            | ((r1 & 1023) << 35) | ((g1 & 1023) << 45) | ((b1 & 1023) << 55),
            (b1 & 1023) >> 9,
        ),
        12 => (
            7 | ((r0 & 1023) << 5) | ((g0 & 1023) << 15) | ((b0 & 1023) << 25)
            | ((r1 & 511) << 35) | (((r0 >> 10) & 1) << 44)
            | ((g1 & 511) << 45) | (((g0 >> 10) & 1) << 54)
            | ((b1 & 511) << 55),
            (b0 >> 10) & 1,
        ),
        13 => (
            11 | ((r0 & 1023) << 5) | ((g0 & 1023) << 15) | ((b0 & 1023) << 25)
            | ((r1 & 255) << 35) | (((r0 >> 10) & 3) << 43)
            | ((g1 & 255) << 45) | (((g0 >> 10) & 3) << 53)
            | ((b1 & 255) << 55) | (((b0 >> 10) & 1) << 63),
            (b0 >> 11) & 1,
        ),
        _ => (
            15 | ((r0 & 1023) << 5) | ((g0 & 1023) << 15) | ((b0 & 1023) << 25)
            | ((r1 & 15) << 35) | (((r0 >> 10) & 63) << 39)
            | ((g1 & 15) << 45) | (((g0 >> 10) & 63) << 49)
            | ((b1 & 15) << 55) | (((b0 >> 10) & 31) << 59),
            (b0 >> 15) & 1,
        ),
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
pub(super) fn run_bc6(bt: &BlockTables, rec: &[u8], stride: usize, dst: &mut [u8], s: &mut BlockScratch) {
    const SH: [(u16, u16, u16, u16); 15] = [
        (0, 0, 0, 0),
        (6, 11, 11, 11), (9, 10, 10, 10), (5, 11, 12, 12), (5, 12, 11, 12), (5, 12, 12, 11),
        (7, 11, 11, 11), (8, 10, 11, 11), (8, 11, 10, 11), (8, 11, 11, 10), (10, 10, 10, 10),
        (6, 6, 6, 6), (5, 7, 7, 7), (4, 8, 8, 8), (0, 12, 12, 12),
    ];
    for (i, block) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let r = &rec[i * stride..i * stride + 32];
        let mode = u64::from(r[30].wrapping_add(1));
        assert!((1..=14).contains(&mode));
        let (ep_r, ix_r) = refs2(r[0], r[1], r[2], r[3]);
        let es = i.wrapping_sub(ep_r) & 255;
        let is = i.wrapping_sub(ix_r) & 255;
        let ep_rf = if ep_r == 0 {
            u16x16::splat(0)
        } else if ep_r <= i {
            u16x16::from_slice(&s.ep16[es * 16..])
        } else {
            u16x16::from_slice(&bt.bc6_ep[es * 16..])
        };
        let ix_rf = if ix_r == 0 {
            u16x16::splat(0)
        } else if ix_r <= i {
            u16x16::from_slice(&s.ix16[is * 16..])
        } else {
            u16x16::from_slice(&bt.bc6_ix[is * 16..])
        };
        let (s0, s1, s2, s3) = SH[mode as usize];
        let w = |a: u8, b: u8| zz16_u32(u32::from(bt.lut_w[a as usize]) | (u32::from(bt.lut_w[b as usize]) << 1));
        let two = mode < 11;
        let res_ep = u16x16::from_array([
            w(r[4], r[5]) << s0, w(r[6], r[7]) << s0, w(r[8], r[9]) << s0,
            w(r[10], r[11]) << s1, w(r[12], r[13]) << s2, w(r[14], r[15]) << s3,
            if two { zz16(r[16]) << s1 } else { 0 }, if two { zz16(r[18]) << s2 } else { 0 }, if two { zz16(r[20]) << s3 } else { 0 },
            if two { zz16(r[17]) << s1 } else { 0 }, if two { zz16(r[19]) << s2 } else { 0 }, if two { zz16(r[21]) << s3 } else { 0 },
            0, 0, 0, 0,
        ]);
        let (m0, m1, m2, m3) = (0xffffu16 << s0, 0xffffu16 << s1, 0xffffu16 << s2, 0xffffu16 << s3);
        let mask_ep = u16x16::from_array([m0, m0, m0, m1, m2, m3, m1, m2, m3, m1, m2, m3, 0, 0, 0, 0]);
        let mut ep_v = (ep_rf + res_ep) & mask_ep;
        let mut e = ep_v.to_array();
        if !two {
            e[6] = (e[0] >> s0) << s1;
            e[7] = (e[1] >> s0) << s2;
            e[8] = (e[2] >> s0) << s3;
            e[9] = e[3]; e[10] = e[4]; e[11] = e[5];
            ep_v = u16x16::from_array(e);
        }
        let ix_sh = if two { 13 } else { 12 };
        let ix_mask = if two { 0xe000 } else { 0xf000 };
        let ix_v = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 22, 24, 26, 28, ix_sh) + ix_rf) & u16x16::splat(ix_mask);
        let hs = i & 255;
        ep_v.copy_to_slice(&mut s.ep16[hs * 16..hs * 16 + 16]);
        ix_v.copy_to_slice(&mut s.ix16[hs * 16..hs * 16 + 16]);
        let part = u64::from(r[31] & 31);
        let (lo, hi) = bc6_pack_hdr(mode, e, s0, s1, s2, s3, part);
        let flipped = ix_v ^ u16x16::splat(0x8000);
        let hi = if two {
            hi | (drop_bit(drop_bit(pack_ix3(flipped), bt.a2_3[part as usize]), 3) << 18)
        } else {
            hi | (drop_bit(pack_ix4(flipped), 7) << 1)
        };
        block[..8].copy_from_slice(&lo.to_le_bytes());
        block[8..].copy_from_slice(&hi.to_le_bytes());
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
pub(super) fn run_bc7(bt: &BlockTables, rec: &[u8], stride: usize, dst: &mut [u8], s: &mut BlockScratch) {
    for (i, block) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let r = &rec[i * stride..i * stride + 32];
        let code = (usize::from(r[31] & 15) << 5) | usize::from(r[30] & 31);
        let ctrl = u64::from(bt.ctrl7[code]);
        assert!(ctrl != 0);
        let mode = ctrl & 7;
        let part = (ctrl >> 8) & 63;
        let (ep_r, ix_r) = refs2(r[0], r[1], r[2], r[3]);
        let es = i.wrapping_sub(ep_r) & 255;
        let is = i.wrapping_sub(ix_r) & 255;
        let hs = i & 255;
        let (rf_01, rf_2) = if ep_r == 0 {
            (u16x16::splat(0), u16x16::splat(0))
        } else {
            let src_ep = if ep_r <= i { &s.ep16[es * 24..] } else { &bt.bc7_ep[es * 24..] };
            let r2 = if mode == 0 || mode == 2 {
                u16x16::from_array([src_ep[16], src_ep[17], src_ep[18], src_ep[19], src_ep[20], src_ep[21], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            } else {
                u16x16::splat(0)
            };
            (u16x16::from_slice(src_ep), r2)
        };
        let (ix_rf0, ix_rf1) = if ix_r == 0 {
            (u16x16::splat(0), u16x16::splat(0))
        } else {
            let src_ix = if ix_r <= i { &s.ix16[is * 32..] } else { &bt.bc7_ix[is * 32..] };
            (u16x16::from_slice(src_ix), if mode == 4 || mode == 5 { u16x16::from_slice(&src_ix[16..]) } else { u16x16::splat(0) })
        };
        let ho = hs * 24;
        let iho = hs * 32;
        let (lo, hi) = match mode {
            6 => {
                let res = u16x16::from_array([zz16(r[4])<<8, zz16(r[5])<<8, zz16(r[6])<<9, zz16(r[7])<<9, zz16(r[8])<<9, zz16(r[9])<<9, zz16(r[10])<<9, zz16(r[11])<<9, 0,0,0,0,0,0,0,0]);
                let msk = u16x16::from_array([0xff00, 0xff00, 0xfe00, 0xfe00, 0xfe00, 0xfe00, 0xfe00, 0xfe00, 0,0,0,0,0,0,0,0]);
                let ep01 = (rf_01 + res) & msk;
                let e = ep01.to_array();
                ep01.copy_to_slice(&mut s.ep16[ho..ho + 16]);
                s.ep16[ho + 8..ho + 16].copy_from_slice(&e[..8]);
                s.ep16[ho + 16..ho + 24].copy_from_slice(&e[..8]);
                let ix0 = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 22, 24, 26, 28, 12) + ix_rf0) & u16x16::splat(0xf000);
                ix0.copy_to_slice(&mut s.ix16[iho..iho + 16]);
                u16x16::splat(0).copy_to_slice(&mut s.ix16[iho + 16..iho + 32]);
                let lo = 64 | (u64::from(e[0]>>9)<<7) | (u64::from(e[1]>>9)<<14) | (u64::from(e[2]>>9)<<21) | (u64::from(e[3]>>9)<<28) | (u64::from(e[4]>>9)<<35) | (u64::from(e[5]>>9)<<42) | (u64::from(e[6]>>9)<<49) | (u64::from(e[7]>>9)<<56) | (u64::from((e[0]>>8)&1)<<63);
                (lo, u64::from((e[1]>>8)&1) | (drop_bit(pack_ix4(ix0), 7) << 1))
            }
            1 => {
                let res = u16x16::from_array([zz16(r[4])<<9, zz16(r[5])<<9, zz16(r[6])<<10, zz16(r[7])<<10, zz16(r[8])<<10, zz16(r[9])<<10, 0,0, zz16(r[12])<<9, zz16(r[13])<<9, zz16(r[14])<<10, zz16(r[15])<<10, zz16(r[16])<<10, zz16(r[17])<<10, 0,0]);
                let msk = u16x16::from_array([0xfe00, 0xfe00, 0xfc00, 0xfc00, 0xfc00, 0xfc00, 0,0, 0xfe00, 0xfe00, 0xfc00, 0xfc00, 0xfc00, 0xfc00, 0,0]);
                let ep01 = (rf_01 + res) & msk;
                let e = ep01.to_array();
                ep01.copy_to_slice(&mut s.ep16[ho..ho + 16]);
                s.ep16[ho + 16..ho + 22].copy_from_slice(&e[..6]);
                s.ep16[ho + 22] = 0; s.ep16[ho + 23] = 0;
                let ix0 = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 22, 24, 26, 28, 13) + ix_rf0) & u16x16::splat(0xe000);
                ix0.copy_to_slice(&mut s.ix16[iho..iho + 16]);
                u16x16::splat(0).copy_to_slice(&mut s.ix16[iho + 16..iho + 32]);
                let b1 = u64::from(e[5]>>10);
                let lo = 2 | (part<<2) | (u64::from(e[0]>>10)<<8) | (u64::from(e[1]>>10)<<14) | (u64::from(e[8]>>10)<<20) | (u64::from(e[9]>>10)<<26) | (u64::from(e[2]>>10)<<32) | (u64::from(e[3]>>10)<<38) | (u64::from(e[10]>>10)<<44) | (u64::from(e[11]>>10)<<50) | (u64::from(e[4]>>10)<<56) | (b1<<62);
                let hi = (b1>>2) | (u64::from(e[12]>>10)<<4) | (u64::from(e[13]>>10)<<10) | (u64::from((e[0]>>9)&1)<<16) | (u64::from((e[8]>>9)&1)<<17) | (drop_bit(drop_bit(pack_ix3(ix0), bt.a2_3[part as usize]), 3) << 18);
                (lo, hi)
            }
            3 => {
                let res = u16x16::from_array([zz16(r[4])<<8, zz16(r[5])<<8, zz16(r[6])<<9, zz16(r[7])<<9, zz16(r[8])<<9, zz16(r[9])<<9, 0,0, zz16(r[12])<<8, zz16(r[13])<<8, zz16(r[14])<<9, zz16(r[15])<<9, zz16(r[16])<<9, zz16(r[17])<<9, 0,0]);
                let msk = u16x16::from_array([0xff00, 0xff00, 0xfe00, 0xfe00, 0xfe00, 0xfe00, 0,0, 0xff00, 0xff00, 0xfe00, 0xfe00, 0xfe00, 0xfe00, 0,0]);
                let ep01 = (rf_01 + res) & msk;
                let e = ep01.to_array();
                ep01.copy_to_slice(&mut s.ep16[ho..ho + 16]);
                s.ep16[ho + 16..ho + 22].copy_from_slice(&e[..6]);
                s.ep16[ho + 22] = 0; s.ep16[ho + 23] = 0;
                let ix0 = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 22, 24, 26, 28, 14) + ix_rf0) & u16x16::splat(0xc000);
                ix0.copy_to_slice(&mut s.ix16[iho..iho + 16]);
                u16x16::splat(0).copy_to_slice(&mut s.ix16[iho + 16..iho + 32]);
                let g3 = u64::from(e[11]>>9);
                let lo = 8 | (part<<4) | (u64::from(e[0]>>9)<<10) | (u64::from(e[1]>>9)<<17) | (u64::from(e[8]>>9)<<24) | (u64::from(e[9]>>9)<<31) | (u64::from(e[2]>>9)<<38) | (u64::from(e[3]>>9)<<45) | (u64::from(e[10]>>9)<<52) | (g3<<59);
                let hi = (g3>>5) | (u64::from(e[4]>>9)<<2) | (u64::from(e[5]>>9)<<9) | (u64::from(e[12]>>9)<<16) | (u64::from(e[13]>>9)<<23) | (u64::from((e[0]>>8)&1)<<30) | (u64::from((e[1]>>8)&1)<<31) | (u64::from((e[8]>>8)&1)<<32) | (u64::from((e[9]>>8)&1)<<33) | (drop_bit(drop_bit(pack_ix2(ix0), bt.a2_2[part as usize]), 1) << 34);
                (lo, hi)
            }
            7 => {
                let res = u16x16::from_array([zz16(r[4])<<10, zz16(r[5])<<10, zz16(r[6])<<11, zz16(r[7])<<11, zz16(r[8])<<11, zz16(r[9])<<11, zz16(r[10])<<11, zz16(r[11])<<11, zz16(r[12])<<10, zz16(r[13])<<10, zz16(r[14])<<11, zz16(r[15])<<11, zz16(r[16])<<11, zz16(r[17])<<11, zz16(r[18])<<11, zz16(r[19])<<11]);
                let msk = u16x16::from_array([0xfc00, 0xfc00, 0xf800, 0xf800, 0xf800, 0xf800, 0xf800, 0xf800, 0xfc00, 0xfc00, 0xf800, 0xf800, 0xf800, 0xf800, 0xf800, 0xf800]);
                let ep01 = (rf_01 + res) & msk;
                let e = ep01.to_array();
                ep01.copy_to_slice(&mut s.ep16[ho..ho + 16]);
                s.ep16[ho + 16..ho + 24].copy_from_slice(&e[..8]);
                let ix0 = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 22, 24, 26, 28, 14) + ix_rf0) & u16x16::splat(0xc000);
                ix0.copy_to_slice(&mut s.ix16[iho..iho + 16]);
                u16x16::splat(0).copy_to_slice(&mut s.ix16[iho + 16..iho + 32]);
                let lo = 128 | (part<<8) | (u64::from(e[0]>>11)<<14) | (u64::from(e[1]>>11)<<19) | (u64::from(e[8]>>11)<<24) | (u64::from(e[9]>>11)<<29) | (u64::from(e[2]>>11)<<34) | (u64::from(e[3]>>11)<<39) | (u64::from(e[10]>>11)<<44) | (u64::from(e[11]>>11)<<49) | (u64::from(e[4]>>11)<<54) | (u64::from(e[5]>>11)<<59);
                let hi = u64::from(e[12]>>11) | (u64::from(e[13]>>11)<<5) | (u64::from(e[6]>>11)<<10) | (u64::from(e[7]>>11)<<15) | (u64::from(e[14]>>11)<<20) | (u64::from(e[15]>>11)<<25) | (u64::from((e[0]>>10)&1)<<30) | (u64::from((e[1]>>10)&1)<<31) | (u64::from((e[8]>>10)&1)<<32) | (u64::from((e[9]>>10)&1)<<33) | (drop_bit(drop_bit(pack_ix2(ix0), bt.a2_2[part as usize]), 1) << 34);
                (lo, hi)
            }
            4 | 5 => {
                let rot = ((ctrl >> 3) & 3) as usize;
                let (c0, c1, c2, c3) = (if rot == 1 { 3 } else { 0 }, if rot == 2 { 3 } else { 1 }, if rot == 3 { 3 } else { 2 }, if rot == 0 { 3 } else { rot - 1 });
                let (base_sh, hi_sh) = if mode == 4 { (11u16, 10u16) } else { (9u16, 8u16) };
                let (sh0, sh1, sh2, sh3) = (if rot == 1 { hi_sh } else { base_sh }, if rot == 2 { hi_sh } else { base_sh }, if rot == 3 { hi_sh } else { base_sh }, if rot == 0 { hi_sh } else { base_sh });
                let res = u16x16::from_array([zz16(r[4])<<sh0, zz16(r[5])<<sh0, zz16(r[6])<<sh1, zz16(r[7])<<sh1, zz16(r[8])<<sh2, zz16(r[9])<<sh2, zz16(r[10])<<sh3, zz16(r[11])<<sh3, 0,0,0,0,0,0,0,0]);
                let msk = u16x16::from_array([0xffff<<sh0, 0xffff<<sh0, 0xffff<<sh1, 0xffff<<sh1, 0xffff<<sh2, 0xffff<<sh2, 0xffff<<sh3, 0xffff<<sh3, 0,0,0,0,0,0,0,0]);
                let ep01 = (rf_01 + res) & msk;
                let e = ep01.to_array();
                ep01.copy_to_slice(&mut s.ep16[ho..ho + 16]);
                s.ep16[ho + 8..ho + 16].copy_from_slice(&e[..8]);
                s.ep16[ho + 16..ho + 24].copy_from_slice(&e[..8]);
                let ix0_sh = if mode == 4 { 13 } else { 14 };
                let ix0_msk = if mode == 4 { 0xe000 } else { 0xc000 };
                let ix0 = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 22, 24, 26, 28, ix0_sh) + ix_rf0) & u16x16::splat(ix0_msk);
                let ix1 = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 12, 14, 16, 20, 14) + ix_rf1) & u16x16::splat(0xc000);
                ix0.copy_to_slice(&mut s.ix16[iho..iho + 16]);
                ix1.copy_to_slice(&mut s.ix16[iho + 16..iho + 32]);
                if mode == 4 {
                    let idx1 = drop_bit(pack_ix2(ix1), 1);
                    let idx0 = drop_bit(pack_ix3(ix0), 3);
                    let lo = 16 | ((rot as u64)<<5) | (((ctrl>>5)&1)<<7) | (u64::from(e[c0*2]>>11)<<8) | (u64::from(e[c0*2+1]>>11)<<13) | (u64::from(e[c1*2]>>11)<<18) | (u64::from(e[c1*2+1]>>11)<<23) | (u64::from(e[c2*2]>>11)<<28) | (u64::from(e[c2*2+1]>>11)<<33) | (u64::from(e[c3*2]>>10)<<38) | (u64::from(e[c3*2+1]>>10)<<44) | (idx1<<50);
                    (lo, (idx1>>14) | (idx0<<17))
                } else {
                    let idx0 = drop_bit(pack_ix2(ix0), 1);
                    let idx1 = drop_bit(pack_ix2(ix1), 1);
                    let a1 = u64::from(e[c3*2+1]>>8);
                    let lo = 32 | ((rot as u64)<<6) | (u64::from(e[c0*2]>>9)<<8) | (u64::from(e[c0*2+1]>>9)<<15) | (u64::from(e[c1*2]>>9)<<22) | (u64::from(e[c1*2+1]>>9)<<29) | (u64::from(e[c2*2]>>9)<<36) | (u64::from(e[c2*2+1]>>9)<<43) | (u64::from(e[c3*2]>>8)<<50) | (a1<<58);
                    (lo, (a1>>6) | (idx0<<2) | (idx1<<33))
                }
            }
            0 => {
                let res01 = u16x16::from_array([zz16(r[4])<<11, zz16(r[5])<<11, zz16(r[6])<<12, zz16(r[7])<<12, zz16(r[8])<<12, zz16(r[9])<<12, 0,0, zz16(r[12])<<11, zz16(r[13])<<11, zz16(r[14])<<12, zz16(r[15])<<12, zz16(r[16])<<12, zz16(r[17])<<12, 0,0]);
                let res2 = u16x16::from_array([zz16(r[20])<<11, zz16(r[21])<<11, zz16(r[10])<<12, zz16(r[11])<<12, zz16(r[18])<<12, zz16(r[19])<<12, 0,0, 0,0,0,0,0,0,0,0]);
                let m01 = u16x16::from_array([0xf800, 0xf800, 0xf000, 0xf000, 0xf000, 0xf000, 0,0, 0xf800, 0xf800, 0xf000, 0xf000, 0xf000, 0xf000, 0,0]);
                let ep01 = (rf_01 + res01) & m01;
                let ep2 = (rf_2 + res2) & m01;
                let (e, f) = (ep01.to_array(), ep2.to_array());
                ep01.copy_to_slice(&mut s.ep16[ho..ho + 16]);
                s.ep16[ho + 16..ho + 22].copy_from_slice(&f[..6]);
                s.ep16[ho + 22] = 0; s.ep16[ho + 23] = 0;
                let ix0 = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 22, 24, 26, 28, 13) + ix_rf0) & u16x16::splat(0xe000);
                ix0.copy_to_slice(&mut s.ix16[iho..iho + 16]);
                u16x16::splat(0).copy_to_slice(&mut s.ix16[iho + 16..iho + 32]);
                let b2 = u64::from(e[12]>>12);
                let lo = 1 | (part<<1) | (u64::from(e[0]>>12)<<5) | (u64::from(e[1]>>12)<<9) | (u64::from(e[8]>>12)<<13) | (u64::from(e[9]>>12)<<17) | (u64::from(f[0]>>12)<<21) | (u64::from(f[1]>>12)<<25) | (u64::from(e[2]>>12)<<29) | (u64::from(e[3]>>12)<<33) | (u64::from(e[10]>>12)<<37) | (u64::from(e[11]>>12)<<41) | (u64::from(f[2]>>12)<<45) | (u64::from(f[3]>>12)<<49) | (u64::from(e[4]>>12)<<53) | (u64::from(e[5]>>12)<<57) | (b2<<61);
                let p2 = (part * 2) as usize;
                let idx45 = drop_bit(drop_bit(drop_bit(pack_ix3(ix0), bt.a3_3[p2]), bt.a3_3[p2 + 1]), 3);
                let hi = (b2>>3) | (u64::from(e[13]>>12)<<1) | (u64::from(f[4]>>12)<<5) | (u64::from(f[5]>>12)<<9) | (u64::from((e[0]>>11)&1)<<13) | (u64::from((e[1]>>11)&1)<<14) | (u64::from((e[8]>>11)&1)<<15) | (u64::from((e[9]>>11)&1)<<16) | (u64::from((f[0]>>11)&1)<<17) | (u64::from((f[1]>>11)&1)<<18) | (idx45<<19);
                (lo, hi)
            }
            _ => {
                let res01 = u16x16::from_array([zz16(r[4])<<11, zz16(r[5])<<11, zz16(r[6])<<11, zz16(r[7])<<11, zz16(r[8])<<11, zz16(r[9])<<11, 0,0, zz16(r[12])<<11, zz16(r[13])<<11, zz16(r[14])<<11, zz16(r[15])<<11, zz16(r[16])<<11, zz16(r[17])<<11, 0,0]);
                let res2 = u16x16::from_array([zz16(r[20])<<11, zz16(r[21])<<11, zz16(r[10])<<11, zz16(r[11])<<11, zz16(r[18])<<11, zz16(r[19])<<11, 0,0, 0,0,0,0,0,0,0,0]);
                let m01 = u16x16::from_array([0xf800, 0xf800, 0xf800, 0xf800, 0xf800, 0xf800, 0,0, 0xf800, 0xf800, 0xf800, 0xf800, 0xf800, 0xf800, 0,0]);
                let ep01 = (rf_01 + res01) & m01;
                let ep2 = (rf_2 + res2) & m01;
                let (e, f) = (ep01.to_array(), ep2.to_array());
                ep01.copy_to_slice(&mut s.ep16[ho..ho + 16]);
                s.ep16[ho + 16..ho + 22].copy_from_slice(&f[..6]);
                s.ep16[ho + 22] = 0; s.ep16[ho + 23] = 0;
                let ix0 = (load_nibbles(&bt.lut_no, &bt.lut_ne, r, 22, 24, 26, 28, 14) + ix_rf0) & u16x16::splat(0xc000);
                ix0.copy_to_slice(&mut s.ix16[iho..iho + 16]);
                u16x16::splat(0).copy_to_slice(&mut s.ix16[iho + 16..iho + 32]);
                let lo = 4 | (part<<3) | (u64::from(e[0]>>11)<<9) | (u64::from(e[1]>>11)<<14) | (u64::from(e[8]>>11)<<19) | (u64::from(e[9]>>11)<<24) | (u64::from(f[0]>>11)<<29) | (u64::from(f[1]>>11)<<34) | (u64::from(e[2]>>11)<<39) | (u64::from(e[3]>>11)<<44) | (u64::from(e[10]>>11)<<49) | (u64::from(e[11]>>11)<<54) | (u64::from(f[2]>>11)<<59);
                let p2 = (part * 2) as usize;
                let idx29 = drop_bit(drop_bit(drop_bit(pack_ix2(ix0), bt.a3_2[p2]), bt.a3_2[p2 + 1]), 1);
                let hi = u64::from(f[3]>>11) | (u64::from(e[4]>>11)<<5) | (u64::from(e[5]>>11)<<10) | (u64::from(e[12]>>11)<<15) | (u64::from(e[13]>>11)<<20) | (u64::from(f[4]>>11)<<25) | (u64::from(f[5]>>11)<<30) | (idx29<<35);
                (lo, hi)
            }
        };
        block[..8].copy_from_slice(&lo.to_le_bytes());
        block[8..].copy_from_slice(&hi.to_le_bytes());
    }
}
