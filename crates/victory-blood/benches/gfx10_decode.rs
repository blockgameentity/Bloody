//! RDNA2/GFX10 instruction stream decode benchmark:
//! - live Rust CFG `decode` (copied from `victory-shader/src/gfx10/mod.rs`)
//! - live Rust linear `instruction()` sweep into `Vec<Instruction>`
//! - matched safe Rust flat `DecodedInst` stream decoder (same LUTs + hot/tail loop)
//! - Blood flat `DecodedInst` stream decoder (`victory_blood::gfx10_decode::decode_stream`)
//!
//! Run pinned to a core:
//!   CARGO_BUILD_JOBS=2 scripts/shell cargo bench -p victory-blood --bench gfx10_decode -j 2

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;
use victory_blood::gfx10_decode::{DecodeStatus, DecodedInst, decode_stream};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum Encoding {
    Sop2, Sopk, Sop1, Sopc, Sopp, Smem, Vop2, Vop1, Vopc, Vop3, Vop3p, Vintrp, Ds, Mubuf, Mtbuf,
    Mimg, Exp, Flat, Global, Scratch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Instruction {
    offset: usize,
    encoding: Encoding,
    opcode: u16,
    words: Vec<u32>,
}

const VOP2_MK_AK_OPS: &[u16] = &[0x20, 0x21, 0x2C, 0x2D, 0x37, 0x38];
const SOPK_IMM32_OP: u16 = 0x15;

#[inline]
fn live_instruction(code: &[u8], offset: usize) -> Option<Instruction> {
    let word = |i: usize| -> Option<u32> {
        let b = code.get(offset + 4 * i..offset + 4 * i + 4)?;
        Some(u32::from_le_bytes(b.try_into().ok()?))
    };
    let w = word(0)?;
    let (encoding, opcode, len) = if w >> 31 == 0 {
        let src0 = w & 0x1FF;
        let extra = usize::from(matches!(src0, 0xFF | 0xF9 | 0xFA | 0xE9 | 0xEA));
        match w >> 25 {
            0x3F => (Encoding::Vop1, (w >> 9) & 0xFF, 1 + extra),
            0x3E => (Encoding::Vopc, (w >> 17) & 0xFF, 1 + extra),
            op => {
                let mk_ak = VOP2_MK_AK_OPS.contains(&(op as u16));
                (Encoding::Vop2, op, 1 + extra.max(usize::from(mk_ak)))
            }
        }
    } else if w >> 30 == 0b10 {
        let literal = |srcs: &[u32]| 1 + usize::from(srcs.contains(&0xFF));
        match w >> 23 {
            0x17D => (Encoding::Sop1, (w >> 8) & 0xFF, literal(&[w & 0xFF])),
            0x17E => (Encoding::Sopc, (w >> 16) & 0x7F, literal(&[w & 0xFF, (w >> 8) & 0xFF])),
            0x17F => (Encoding::Sopp, (w >> 16) & 0x7F, 1),
            _ if w >> 28 == 0b1011 => {
                let op = (w >> 23) & 0x1F;
                (Encoding::Sopk, op, 1 + usize::from(op as u16 == SOPK_IMM32_OP))
            }
            _ => (Encoding::Sop2, (w >> 23) & 0x7F, literal(&[w & 0xFF, (w >> 8) & 0xFF])),
        }
    } else {
        let vop3 = |w1: u32| 2 + usize::from([w1, w1 >> 9, w1 >> 18].iter().any(|s| s & 0x1FF == 0xFF));
        match w >> 26 {
            0x32 => (Encoding::Vintrp, (w >> 16) & 0x3, 1),
            0x33 => (Encoding::Vop3p, (w >> 16) & 0x7F, vop3(word(1)?)),
            0x35 => (Encoding::Vop3, (w >> 16) & 0x3FF, vop3(word(1)?)),
            0x36 => (Encoding::Ds, (w >> 18) & 0xFF, 2),
            0x37 => {
                let encoding = match (w >> 14) & 3 {
                    0 => Encoding::Flat,
                    1 => Encoding::Scratch,
                    2 => Encoding::Global,
                    _ => return None,
                };
                (encoding, (w >> 18) & 0x7F, 2)
            }
            0x38 => (Encoding::Mubuf, (w >> 18) & 0x7F | (w >> 25 & 1) << 7, 2),
            0x3A => (Encoding::Mtbuf, (w >> 16) & 0x7 | (word(1)? >> 21 & 1) << 3, 2),
            0x3C => (Encoding::Mimg, (w >> 18) & 0x7F | (w & 1) << 7, 2 + (w as usize >> 1 & 3)),
            0x3D => (Encoding::Smem, (w >> 18) & 0xFF, 2),
            0x3E => (Encoding::Exp, 0, 2),
            _ => return None,
        }
    };
    let mut words = Vec::with_capacity(len);
    for i in 0..len {
        words.push(word(i)?);
    }
    Some(Instruction { offset, encoding, opcode: opcode as u16, words })
}

fn live_cfg_decode(code: &[u8]) -> Vec<Instruction> {
    let mut found = BTreeMap::new();
    let mut pending = vec![0usize];
    while let Some(mut offset) = pending.pop() {
        while !found.contains_key(&offset) {
            let Some(inst) = live_instruction(code, offset) else { return Vec::new() };
            let next = offset + 4 * inst.words.len();
            let stop = inst.encoding == Encoding::Sopp && matches!(inst.opcode, 0x01 | 0x1B | 0x1E | 0x1F);
            found.insert(offset, inst);
            if stop {
                break;
            }
            offset = next;
        }
    }
    found.into_values().collect()
}

fn live_linear_decode(code: &[u8]) -> Vec<Instruction> {
    let mut out = Vec::with_capacity(code.len() / 6);
    let mut offset = 0usize;
    while offset < code.len() {
        let Some(inst) = live_instruction(code, offset) else { break };
        offset += 4 * inst.words.len();
        out.push(inst);
    }
    out
}

// ---- Matched safe Rust flat decoder (same LUTs + hot/tail loop as Blood) ----

const VALU_EXTRA_MASK: u32 = 0x0043_0003;
const VOP2_MK_AK_MASK: u64 = 0x0180_3003_0000_0000;
const SOPP_STOP_MASK: u32 = 0xC800_0002;
const SOPP_CBRANCH_MASK: u32 = 0x0780_03F0;
const TOP6_ENC_LUT: u64 = 0xFB0A_F9F8_C74F_56FF;
const FLAT_SEG_LUT: u32 = 0xFF12_1311;

#[inline(always)]
fn valu_extra_word(src0: u32) -> u32 {
    let d = src0.wrapping_sub(0xE9);
    if d < 23 { (VALU_EXTRA_MASK >> d) & 1 } else { 0 }
}

#[inline(always)]
fn decode_one_rust(w0: u32, w1: u32, w2: u32) -> DecodedInst {
    let enc: u32;
    let len: u32;
    let mut flags: u32 = 0;
    let op: u32;
    let mut dst: u32 = 0;
    let src0: u32;
    let mut src1: u32 = 0;
    let mut src2: u32 = 0;
    let mut lit: u32 = 0;

    if (w0 >> 31) == 0 {
        let s0 = w0 & 0x1FF;
        let extra = valu_extra_word(s0);
        let top7 = w0 >> 25;
        if top7 == 0x3F {
            enc = 7;
            op = (w0 >> 9) & 0xFF;
            len = 1 + extra;
            dst = (w0 >> 17) & 0xFF;
            src0 = s0;
            if extra != 0 { flags = 1; lit = w1; }
        } else if top7 == 0x3E {
            enc = 8;
            op = (w0 >> 17) & 0xFF;
            len = 1 + extra;
            src0 = s0;
            src1 = 256 + ((w0 >> 9) & 0xFF);
            if extra != 0 { flags = 1; lit = w1; }
        } else {
            enc = 6;
            op = top7;
            let ex = extra | ((VOP2_MK_AK_MASK >> (top7 & 63)) & 1) as u32;
            len = 1 + ex;
            dst = (w0 >> 17) & 0xFF;
            src0 = s0;
            src1 = 256 + ((w0 >> 9) & 0xFF);
            if ex != 0 { flags = 1; lit = w1; }
        }
    } else if (w0 >> 30) == 2 {
        let top9 = w0 >> 23;
        if top9 == 0x17D {
            enc = 2;
            op = (w0 >> 8) & 0xFF;
            let s0 = w0 & 0xFF;
            let is_lit = u32::from(s0 == 0xFF);
            len = 1 + is_lit;
            dst = (w0 >> 16) & 0x7F;
            src0 = s0;
            if is_lit != 0 { flags = 1; lit = w1; }
            if op == 0x20 { flags |= 6; }
        } else if top9 == 0x17E {
            enc = 3;
            op = (w0 >> 16) & 0x7F;
            let s0 = w0 & 0xFF;
            let s1 = (w0 >> 8) & 0xFF;
            let is_lit = u32::from(s0 == 0xFF || s1 == 0xFF);
            len = 1 + is_lit;
            src0 = s0;
            src1 = s1;
            if is_lit != 0 { flags = 1; lit = w1; }
        } else if top9 == 0x17F {
            enc = 4;
            op = (w0 >> 16) & 0x7F;
            len = 1;
            src0 = w0 & 0xFFFF;
            if op < 32 {
                let bit = 1u32 << op;
                if (bit & SOPP_STOP_MASK) != 0 { flags = 2; }
                else if op == 2 { flags = 4; }
                else if (bit & SOPP_CBRANCH_MASK) != 0 { flags = 8; }
            }
        } else if (w0 >> 28) == 0b1011 {
            enc = 1;
            op = (w0 >> 23) & 0x1F;
            let imm32 = u32::from(op == 0x15);
            len = 1 + imm32;
            dst = (w0 >> 16) & 0x7F;
            src0 = w0 & 0xFFFF;
            if imm32 != 0 { flags = 1; lit = w1; }
            if op == 0x16 { flags = 8; }
        } else {
            enc = 0;
            op = (w0 >> 23) & 0x7F;
            let s0 = w0 & 0xFF;
            let s1 = (w0 >> 8) & 0xFF;
            let is_lit = u32::from(s0 == 0xFF || s1 == 0xFF);
            len = 1 + is_lit;
            dst = (w0 >> 16) & 0x7F;
            src0 = s0;
            src1 = s1;
            if is_lit != 0 { flags = 1; lit = w1; }
        }
    } else {
        let lv = ((TOP6_ENC_LUT >> (((w0 >> 26) & 0xF) * 4)) & 0xF) as u32;
        if lv == 0xF {
            return DecodedInst { r0: 2u32 << 26, r1: 0, r2: 0, lit: 0 };
        }
        let base_enc = lv + 5;
        if base_enc == 11 {
            enc = 11; op = (w0 >> 16) & 3; len = 1; dst = (w0 >> 18) & 0xFF;
            src0 = w0 & 0xFF; src1 = (w0 >> 8) & 0xFF;
        } else if base_enc == 9 || base_enc == 10 {
            enc = base_enc;
            let (s0, s1, s2) = (w1 & 0x1FF, (w1 >> 9) & 0x1FF, (w1 >> 18) & 0x1FF);
            let has_lit = u32::from(s0 == 0xFF || s1 == 0xFF || s2 == 0xFF);
            len = 2 + has_lit;
            op = if enc == 9 { (w0 >> 16) & 0x3FF } else { (w0 >> 16) & 0x7F };
            dst = w0 & 0xFF; src0 = s0; src1 = s1; src2 = s2;
            if has_lit != 0 { flags = 1; lit = w2; } else { lit = w1; }
        } else if base_enc == 17 {
            let fenc = (FLAT_SEG_LUT >> (((w0 >> 14) & 3) * 8)) & 0xFF;
            if fenc == 0xFF {
                return DecodedInst { r0: 3u32 << 26, r1: 0, r2: 0, lit: 0 };
            }
            enc = fenc; op = (w0 >> 18) & 0x7F; len = 2; dst = w1 >> 24;
            src0 = w1 & 0xFF; src1 = (w1 >> 8) & 0xFF; lit = w1;
        } else if base_enc == 12 {
            enc = 12; op = (w0 >> 18) & 0xFF; len = 2; dst = w1 >> 24;
            src0 = w1 & 0xFF; src1 = (w1 >> 8) & 0xFF; lit = w1;
        } else if base_enc == 13 {
            enc = 13; op = ((w0 >> 18) & 0x7F) | (((w0 >> 25) & 1) << 7); len = 2;
            dst = (w1 >> 8) & 0xFF; src0 = w1 & 0xFF; src1 = (w1 >> 16) & 0x1F; lit = w1;
        } else if base_enc == 14 {
            enc = 14; op = ((w0 >> 16) & 0x7) | (((w1 >> 21) & 1) << 3); len = 2;
            dst = (w1 >> 8) & 0xFF; src0 = w1 & 0xFF; src1 = (w1 >> 16) & 0x1F; lit = w1;
        } else if base_enc == 15 {
            enc = 15; op = ((w0 >> 18) & 0x7F) | ((w0 & 1) << 7); len = 2 + ((w0 >> 1) & 3);
            dst = (w1 >> 8) & 0xFF; src0 = w1 & 0xFF; src1 = (w1 >> 16) & 0x1F; lit = w1;
        } else if base_enc == 5 {
            enc = 5; op = (w0 >> 18) & 0xFF; len = 2; dst = (w0 >> 6) & 0x7F;
            src0 = (w0 & 0x3F) << 1; src1 = (w1 >> 25) & 0x7F; lit = w1;
        } else {
            enc = 16; op = 0; len = 2; dst = (w0 >> 4) & 0x3F;
            src0 = w1 & 0xFFFF; src1 = w1 >> 16; lit = w1;
        }
    }
    let r0 = enc | (len << 8) | (flags << 12) | (op << 16);
    DecodedInst { r0, r1: dst | (src0 << 16), r2: src1 | (src2 << 16), lit }
}

fn rust_decode_stream(
    words: &[u32],
    out_recs: &mut [DecodedInst],
    out_offs: &mut [u32],
) -> (usize, DecodeStatus) {
    let n = words.len();
    let cap = out_recs.len().min(out_offs.len());
    let (mut i, mut count) = (0usize, 0usize);
    if n >= 5 {
        let hot_limit = n - 4;
        while i < hot_limit && count < cap {
            let rec = decode_one_rust(words[i], words[i + 1], words[i + 2]);
            let err = rec.r0 >> 26;
            if err != 0 {
                return (count, if err == 2 { DecodeStatus::UnknownEncoding } else { DecodeStatus::ReservedFlatSegment });
            }
            out_recs[count] = rec;
            out_offs[count] = i as u32;
            i += ((rec.r0 >> 8) & 0xF) as usize;
            count += 1;
        }
    }
    while i < n && count < cap {
        let rec = decode_one_rust(
            words[i],
            words.get(i + 1).copied().unwrap_or(0),
            words.get(i + 2).copied().unwrap_or(0),
        );
        let err = rec.r0 >> 26;
        if err != 0 {
            return (count, if err == 2 { DecodeStatus::UnknownEncoding } else { DecodeStatus::ReservedFlatSegment });
        }
        let len = ((rec.r0 >> 8) & 0xF) as usize;
        if i + len > n {
            return (count, DecodeStatus::Truncated);
        }
        out_recs[count] = rec;
        out_offs[count] = i as u32;
        i += len;
        count += 1;
    }
    (count, if i < n { DecodeStatus::Full } else { DecodeStatus::Ok })
}

fn build_stream(inst_count: usize, seed: u64, clustered: bool) -> (Vec<u32>, Vec<u8>) {
    let mut x = seed;
    let mut rng = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x as u32
    };
    let mut words = Vec::with_capacity(inst_count * 2);
    let (mut run_left, mut run_kind) = (0usize, 0u32);
    for idx in 0..inst_count {
        if idx + 1 == inst_count {
            words.push(0xBF81_0000);
            break;
        }
        let r = if clustered {
            if run_left == 0 {
                let p = rng() % 100;
                if p < 55 { run_kind = 0; run_left = 4 + (rng() % 12) as usize; }
                else if p < 80 { run_kind = 1; run_left = 2 + (rng() % 6) as usize; }
                else { run_kind = 2; run_left = 2 + (rng() % 4) as usize; }
            }
            run_left -= 1;
            match run_kind {
                0 => match rng() % 100 {
                    0..=45 => rng() % 22,
                    46..=55 => 22 + (rng() % 8),
                    56..=70 => 30 + (rng() % 12),
                    71..=76 => 42 + (rng() % 5),
                    _ => 47 + (rng() % 21),
                },
                1 => 68 + (rng() % 25),
                _ => 93 + (rng() % 7),
            }
        } else {
            rng() % 100
        };
        let (reg0, reg1, dst) = (rng() & 0x7F, rng() & 0xFF, rng() & 0xFF);
        match r {
            0..=21 => words.push(((rng() % 0x1F) << 25) | (dst << 17) | (reg1 << 9) | (0x100 | (rng() & 0x7F))),
            22..=25 => { words.push((0x03 << 25) | (dst << 17) | (reg1 << 9) | 0xFF); words.push(rng()); }
            26..=27 => { words.push((0x20 << 25) | (dst << 17) | (reg1 << 9) | reg0); words.push(rng()); }
            28..=29 => { words.push((0x08 << 25) | (dst << 17) | (reg1 << 9) | 0xF9); words.push(rng()); }
            30..=39 => words.push((0x3F << 25) | (dst << 17) | ((rng() & 0x3F) << 9) | (0x100 | (rng() & 0x7F))),
            40..=41 => { words.push((0x3F << 25) | (dst << 17) | (0x01 << 9) | 0xFF); words.push(rng()); }
            42..=46 => words.push((0x3E << 25) | ((rng() & 0xFF) << 17) | (reg1 << 9) | (0x100 | (rng() & 0x7F))),
            47..=60 => {
                words.push((0x35 << 26) | ((rng() & 0x2FF) << 16) | dst);
                words.push((0x100 << 18) | (0x101 << 9) | 0x102);
            }
            61..=64 => {
                words.push((0x35 << 26) | (0x14B << 16) | dst);
                words.push((0xFF << 18) | (0x101 << 9) | 0x102);
                words.push(rng());
            }
            65..=67 => {
                words.push((0x33 << 26) | ((rng() & 0x3F) << 16) | dst);
                words.push((0x100 << 18) | (0x101 << 9) | 0x102);
            }
            68..=73 => words.push((0x02 << 30) | ((rng() % 0x30) << 23) | (reg0 << 16) | (reg0 << 8) | reg0),
            74..=75 => { words.push((0x02 << 30) | (reg0 << 16) | (0xFF << 8) | reg0); words.push(rng()); }
            76..=81 => words.push((0x17D << 23) | (reg0 << 16) | (0x03 << 8) | (rng() & 0x7F)),
            82..=83 => { words.push((0x17D << 23) | (reg0 << 16) | (0x03 << 8) | 0xFF); words.push(rng()); }
            84..=85 => words.push((0xB << 28) | (reg0 << 16) | (rng() & 0xFFFF)),
            86 => { words.push((0xB << 28) | (0x15 << 23) | (reg0 << 16)); words.push(rng()); }
            87..=89 => words.push((0x17E << 23) | ((rng() & 0x13) << 16) | (reg0 << 8) | (rng() & 0x7F)),
            90..=92 => words.push((0x17F << 23) | (0x0C << 16) | (rng() & 0xFFFF)),
            93..=94 => { words.push((0x3D << 26) | ((rng() & 0x0F) << 18) | (reg0 << 6) | (rng() & 0x3F)); words.push(rng()); }
            95..=96 => { words.push((0x38 << 26) | ((rng() & 0x3F) << 18) | (rng() & 0xFFF)); words.push(rng()); }
            97..=98 => {
                let extra = rng() & 3;
                words.push((0x3C << 26) | ((rng() & 0x3F) << 18) | (extra << 1));
                for _ in 0..(1 + extra) { words.push(rng()); }
            }
            _ => { words.push((0x36 << 26) | ((rng() & 0x7F) << 18) | (rng() & 0xFFFF)); words.push(rng()); }
        }
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    (words, bytes)
}

fn stat(mut t: Vec<f64>) -> (f64, f64) {
    t.sort_by(f64::total_cmp);
    (t[0], t[t.len() / 2])
}

fn main() {
    println!("RDNA2/GFX10 stream decoder bench (target-cpu avx2: {})", cfg!(target_feature = "avx2"));
    println!("ns/inst, fastest (median) of alternating rounds");
    println!(
        "{:<12} {:>7} {:>14} {:>14} {:>14} {:>14} {:>9} {:>9}",
        "stream", "dwords", "live CFG", "live linear", "Rust flat", "Blood flat", "vs live", "vs flat"
    );
    for clustered in [false, true] {
        let kind = if clustered { "clust" } else { "rand" };
        for (label, count, turns) in [("1k", 1_000, 251), ("10k", 10_000, 81), ("50k", 50_000, 25)] {
            let (words, bytes) = build_stream(count, 0xCAFE_BABE_1234_5678 ^ count as u64, clustered);
            let mut br = vec![DecodedInst::default(); count + 4];
            let mut bo = vec![0u32; count + 4];
            let mut rr = br.clone();
            let mut ro = bo.clone();

            let lc = live_cfg_decode(&bytes);
            let ll = live_linear_decode(&bytes);
            let (rc, rs) = rust_decode_stream(&words, &mut rr, &mut ro);
            let (bc, bs) = decode_stream(&words, &mut br, &mut bo);
            assert_eq!(lc.len(), count);
            assert_eq!(ll.len(), count);
            assert_eq!((rc, rs), (count, DecodeStatus::Ok));
            assert_eq!((bc, bs), (count, DecodeStatus::Ok));
            assert_eq!(&br[..bc], &rr[..rc]);
            assert_eq!(&bo[..bc], &ro[..rc]);

            let mut t: [Vec<f64>; 4] = Default::default();
            for _ in 0..turns {
                for (which, times) in t.iter_mut().enumerate() {
                    let begun = Instant::now();
                    match which {
                        0 => { black_box(live_cfg_decode(black_box(&bytes)).len()); }
                        1 => { black_box(live_linear_decode(black_box(&bytes)).len()); }
                        2 => {
                            let r = rust_decode_stream(black_box(&words), black_box(&mut rr), black_box(&mut ro));
                            black_box((r.0, rr[0], ro[0]));
                        }
                        _ => {
                            let r = decode_stream(black_box(&words), black_box(&mut br), black_box(&mut bo));
                            black_box((r.0, br[0], bo[0]));
                        }
                    }
                    times.push(begun.elapsed().as_nanos() as f64 / count as f64);
                }
            }
            let s = t.map(stat);
            let cell = |s: (f64, f64)| format!("{:.2} ({:.2})", s.0, s.1);
            println!(
                "{:<12} {:>7} {:>14} {:>14} {:>14} {:>14} {:>8.2}x {:>8.2}x",
                format!("{label} {kind}"), words.len(), cell(s[0]), cell(s[1]), cell(s[2]), cell(s[3]),
                s[0].1 / s[3].1, s[2].1 / s[3].1,
            );
        }
    }
}
