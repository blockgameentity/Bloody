//! Differential RDNA2-vs-SPIR-V opcode fuzzer (Batch 8: `compare` + `sdwa`).
//!
//! Covers all `v_cmp_*_f32`, `v_cmp_class_f32` (all 10 IEEE class bits),
//! `v_cmp_*_{f16,u16,i16}`, `v_cmp_*_{u64,i64}`, `v_cmpx_*`, and SDWA
//! (`src_sel`, `sext`, `dst_sel`, `dst_unused`, `clamp`/`abs`/`neg`).
//! DPP and cross-lane ops live in `tests_diff8_lane.rs`.

use victory_isa_ref::{Op as RefOp, Operands, Source, run_one};
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val, f16_to_f32};
use super::tests_valu::{Mods, V0, V1, V2, mov, vop3, vop3m};

pub(super) const DST: u32 = 3;

fn vopc(op: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![0x7C00_0000 | (op << 17) | ((vsrc1 - 256) << 9) | src0]
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
    fn next64(&mut self) -> u64 {
        u64::from(self.next()) | (u64::from(self.next()) << 32)
    }
}

pub(super) fn build_program(parts: &[Vec<u32>]) -> NativeProgram {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

pub(super) fn run_reg(parts: &[Vec<u32>], reg: Reg) -> u32 {
    let (module, registers) =
        crate::driver::translate_with_registers(&build_program(parts)).expect("it translates");
    let outcome = sim::run(&module);
    let Some(id) = registers.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id) else {
        return 0;
    };
    match outcome.vars.get(&id) {
        Some(Val::Int(v)) => *v,
        Some(Val::Float(v)) => v.to_bits(),
        Some(Val::Bool(b)) => u32::from(*b),
        other => panic!("{reg:?} holds {other:?}"),
    }
}

const F32_EDGES: [u32; 12] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x0000_0001, // +subnormal
    0x8000_0001, // -subnormal
    0x3f80_0000, // +1
    0xbf80_0000, // -1
    0x7f7f_ffff, // +FLT_MAX
    0xff7f_ffff, // -FLT_MAX
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // qNaN
    0x7f80_0001, // sNaN
];

fn oracle_cmp(op: RefOp, a: u32, b: u32) -> u32 {
    let out = run_one(op, &Operands::with(&[Source::of(a), Source::of(b)]));
    u32::from((out.vcc & 1) != 0 || (out.exec & 1) != 0 && matches!(op, RefOp::VCmpxFF32 | RefOp::VCmpxLtF32 | RefOp::VCmpxEqF32 | RefOp::VCmpxLeF32 | RefOp::VCmpxGtF32 | RefOp::VCmpxLgF32 | RefOp::VCmpxGeF32 | RefOp::VCmpxOF32 | RefOp::VCmpxUF32 | RefOp::VCmpxNgeF32 | RefOp::VCmpxNlgF32 | RefOp::VCmpxNgtF32 | RefOp::VCmpxNleF32 | RefOp::VCmpxNeqF32 | RefOp::VCmpxNltF32 | RefOp::VCmpxTF32 | RefOp::VCmpxFU64 | RefOp::VCmpxLtU64 | RefOp::VCmpxEqU64 | RefOp::VCmpxLeU64 | RefOp::VCmpxGtU64 | RefOp::VCmpxLgU64 | RefOp::VCmpxGeU64 | RefOp::VCmpxTU64))
}

#[test]
fn fuzz_compare_f32_and_cmpx() {
    let ops = [
        (0x00u32, RefOp::VCmpFF32, false),
        (0x01, RefOp::VCmpLtF32, false),
        (0x02, RefOp::VCmpEqF32, false),
        (0x03, RefOp::VCmpLeF32, false),
        (0x04, RefOp::VCmpGtF32, false),
        (0x05, RefOp::VCmpLgF32, false),
        (0x06, RefOp::VCmpGeF32, false),
        (0x07, RefOp::VCmpOF32, false),
        (0x08, RefOp::VCmpUF32, false),
        (0x09, RefOp::VCmpNgeF32, false),
        (0x0a, RefOp::VCmpNlgF32, false),
        (0x0b, RefOp::VCmpNgtF32, false),
        (0x0c, RefOp::VCmpNleF32, false),
        (0x0d, RefOp::VCmpNeqF32, false),
        (0x0e, RefOp::VCmpNltF32, false),
        (0x0f, RefOp::VCmpTF32, false),
        (0x13, RefOp::VCmpxLeF32, true),
        (0x14, RefOp::VCmpxGtF32, true),
        (0x15, RefOp::VCmpxLgF32, true),
        (0x1a, RefOp::VCmpxNlgF32, true),
        (0x1c, RefOp::VCmpxNleF32, true),
        (0x1f, RefOp::VCmpxTF32, true),
    ];
    let mut rng = Rng(0x8811_2233_4455_6677);
    for (enc, rop, is_exec) in ops {
        let dst = Reg::S(if is_exec { 126 } else { 106 });
        for i in 0..24 {
            let a = if i < F32_EDGES.len() { F32_EDGES[i] } else { rng.next() };
            let b = F32_EDGES[(i * 7 + 3) % F32_EDGES.len()];
            let got = run_reg(&[mov(0, a), mov(1, b), vopc(enc, V0, V1)], dst);
            let want = if is_exec {
                u32::from(run_one(rop, &Operands::with(&[Source::of(a), Source::of(b)])).exec & 1 != 0)
            } else {
                oracle_cmp(rop, a, b)
            };
            assert_eq!(got, want, "f32 cmp {rop:?} ({a:#x}, {b:#x})");
        }
    }
}

#[test]
fn fuzz_compare_class_f32() {
    // (sample, exact RDNA2 bit index 0..=9)
    let samples = [
        (0x7f80_0001u32, 0u32), // sNaN
        (0xff80_0001, 0),        // -sNaN (bit 0 regardless of sign)
        (0x7fc0_0000, 1),        // qNaN
        (0xffc0_0001, 1),        // -qNaN (bit 1 regardless of sign)
        (0xff80_0000, 2),        // -Inf
        (0xbf80_0000, 3),        // -Normal
        (0x8000_0001, 4),        // -Subnormal
        (0x8000_0000, 5),        // -0
        (0x0000_0000, 6),        // +0
        (0x0000_0001, 7),        // +Subnormal
        (0x3f80_0000, 8),        // +Normal
        (0x7f80_0000, 9),        // +Inf
    ];
    for &(bits, expected_bit) in &samples {
        for bit in 0..10u32 {
            let mask = 1u32 << bit;
            let got = run_reg(&[mov(0, bits), mov(1, mask), vopc(0x088, V0, V1)], Reg::S(106));
            assert_eq!(got, u32::from(bit == expected_bit), "class bits={bits:#010x} bit={bit}");
        }
        // Check `v_cmpx_class_f32` (0x098) with multi-bit mask (isnan=0x3, isinf=0x204).
        let multi = 0x204u32;
        let want = u32::from(expected_bit == 2 || expected_bit == 9);
        let got_x = run_reg(&[mov(0, bits), mov(1, multi), vopc(0x098, V0, V1)], Reg::S(126));
        assert_eq!(got_x, want, "cmpx_class bits={bits:#010x}");
    }
}

#[test]
fn fuzz_compare_f16_u16_i16() {
    let f16_vals: [u32; 10] = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e00,
    ];
    #[allow(clippy::type_complexity)] let f16_ops: [(u32, fn(f32, f32) -> bool); 8] = [
        (0x0c8, |_, _| false),
        (0x0c9, |a, b| a < b),
        (0x0ca, |a, b| a == b),
        (0x0cb, |a, b| a <= b),
        (0x0cc, |a, b| a > b),
        (0x0cd, |a, b| !a.is_nan() && !b.is_nan() && a != b),
        (0x0ce, |a, b| a >= b),
        (0x0ef, |_, _| true),
    ];
    for &(op, pred) in &f16_ops {
        for &a in &f16_vals {
            for &b in &f16_vals {
                let got = run_reg(&[mov(0, a | 0xdead_0000), mov(1, b | 0xbeef_0000), vopc(op, V0, V1)], Reg::S(106));
                let want = u32::from(pred(f16_to_f32(a), f16_to_f32(b)));
                assert_eq!(got, want, "f16 cmp op={op:#x} a={a:#x} b={b:#x}");
            }
        }
    }
    let edges16: [u32; 6] = [0, 1, 0x7fff, 0x8000, 0x8001, 0xffff];
    for &(op, signed, pred) in &[
        (0x089u32, true, (|a: u32, b: u32| (a as i16) < (b as i16)) as fn(u32, u32) -> bool),
        (0x08a, true, |a, b| (a as i16) == (b as i16)),
        (0x08b, true, |a, b| (a as i16) <= (b as i16)),
        (0x08c, true, |a, b| (a as i16) > (b as i16)),
        (0x08d, true, |a, b| (a as i16) != (b as i16)),
        (0x08e, true, |a, b| (a as i16) >= (b as i16)),
        (0x0a9, false, |a, b| (a as u16) < (b as u16)),
        (0x0aa, false, |a, b| (a as u16) == (b as u16)),
        (0x0ab, false, |a, b| (a as u16) <= (b as u16)),
        (0x0ac, false, |a, b| (a as u16) > (b as u16)),
        (0x0ad, false, |a, b| (a as u16) != (b as u16)),
        (0x0ae, false, |a, b| (a as u16) >= (b as u16)),
        (0x099, true, |a, b| (a as i16) < (b as i16)), // v_cmpx_lt_i16
        (0x0bc, false, |a, b| (a as u16) > (b as u16)), // v_cmpx_gt_u16
    ] {
        let is_exec = (op & 0x10) != 0;
        let dst = Reg::S(if is_exec { 126 } else { 106 });
        for &a in &edges16 {
            for &b in &edges16 {
                let got = run_reg(&[mov(0, a | 0x1234_0000), mov(1, b | 0x8000_0000), vopc(op, V0, V1)], dst);
                assert_eq!(got, u32::from(pred(a, b)), "16-bit cmp op={op:#x} signed={signed} {a:#x},{b:#x}");
            }
        }
    }
    // Also exercise `v_cmp_{f,t,lg}_{i32,u32}` via VOP3 / VOPC.
    assert_eq!(run_reg(&[mov(0, 7), mov(1, 9), vopc(0x080, V0, V1)], Reg::S(106)), 0);
    assert_eq!(run_reg(&[mov(0, 7), mov(1, 9), vopc(0x087, V0, V1)], Reg::S(106)), 1);
    assert_eq!(run_reg(&[mov(0, 7), mov(1, 9), vop3(0x085, 106, [V0, V1, 0])], Reg::S(106)), 1);
}

#[test]
fn fuzz_compare_i64_and_u64() {
    let edges64: [u64; 10] = [
        0,
        1,
        0xffff_ffff,
        0x1_0000_0000,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        0xffff_ffff_0000_0000,
        0xffff_ffff_ffff_fffe,
        0xffff_ffff_ffff_ffff,
    ];
    let mut rng = Rng(0x1357_2468_9999_1111);
    let u64_ops = [
        (0x0e0u32, RefOp::VCmpFU64, false),
        (0x0e1, RefOp::VCmpLtU64, false),
        (0x0e2, RefOp::VCmpEqU64, false),
        (0x0e3, RefOp::VCmpLeU64, false),
        (0x0e4, RefOp::VCmpGtU64, false),
        (0x0e5, RefOp::VCmpLgU64, false),
        (0x0e6, RefOp::VCmpGeU64, false),
        (0x0e7, RefOp::VCmpTU64, false),
        (0x0f1, RefOp::VCmpxLtU64, true),
        (0x0f4, RefOp::VCmpxGtU64, true),
    ];
    for (enc, rop, is_exec) in u64_ops {
        let dst = Reg::S(if is_exec { 126 } else { 106 });
        for i in 0..16 {
            let a = if i < edges64.len() { edges64[i] } else { rng.next64() };
            let b = edges64[(i * 3 + 5) % edges64.len()];
            let got = run_reg(
                &[mov(0, a as u32), mov(1, (a >> 32) as u32), mov(2, b as u32), mov(3, (b >> 32) as u32), vopc(enc, V0, V2)],
                dst,
            );
            let out = run_one(rop, &Operands::with(&[Source::pair(a), Source::pair(b)]));
            let want = u32::from(if is_exec { out.exec & 1 != 0 } else { out.vcc & 1 != 0 });
            assert_eq!(got, want, "u64 cmp {rop:?} ({a:#x}, {b:#x})");
        }
    }
    #[allow(clippy::type_complexity)] let i64_ops: [(u32, fn(i64, i64) -> bool); 10] = [
        (0x0a0, |_, _| false),
        (0x0a1, |a, b| a < b),
        (0x0a2, |a, b| a == b),
        (0x0a3, |a, b| a <= b),
        (0x0a4, |a, b| a > b),
        (0x0a5, |a, b| a != b),
        (0x0a6, |a, b| a >= b),
        (0x0a7, |_, _| true),
        (0x0b1, |a, b| a < b),  // v_cmpx_lt_i64
        (0x0b4, |a, b| a > b),  // v_cmpx_gt_i64
    ];
    for &(enc, pred) in &i64_ops {
        let is_exec = (enc & 0x10) != 0;
        let dst = Reg::S(if is_exec { 126 } else { 106 });
        for &a in &edges64 {
            for &b in &edges64[..6] {
                let got = run_reg(
                    &[mov(0, a as u32), mov(1, (a >> 32) as u32), mov(2, b as u32), mov(3, (b >> 32) as u32), vopc(enc, V0, V2)],
                    dst,
                );
                assert_eq!(got, u32::from(pred(a as i64, b as i64)), "i64 cmp {enc:#x} ({a:#x}, {b:#x})");
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn vop2_sdwa(
    op: u32, vdst: u32, vsrc0: u32, vsrc1: u32,
    dst_sel: u32, dst_unused: u32, src0_sel: u32, src0_sext: bool,
    src1_sel: u32, src1_sext: bool, clamp: bool, neg: u32, abs: u32,
) -> Vec<u32> {
    vec![
        (op << 25) | (vdst << 17) | ((vsrc1 - 256) << 9) | 0xF9,
        (vsrc0 - 256)
            | (dst_sel << 8)
            | (dst_unused << 11)
            | (u32::from(clamp) << 13)
            | (src0_sel << 16)
            | (u32::from(src0_sext) << 19)
            | ((neg & 1) << 20)
            | ((abs & 1) << 21)
            | (src1_sel << 24)
            | (u32::from(src1_sext) << 27)
            | (((neg >> 1) & 1) << 28)
            | (((abs >> 1) & 1) << 29),
    ]
}

fn sdwa_extract(raw: u32, sel: u32, sext: bool) -> u32 {
    let v = match sel {
        0..=3 => (raw >> (sel * 8)) & 0xff,
        4 => raw & 0xffff,
        5 => raw >> 16,
        _ => return raw,
    };
    if !sext {
        return v;
    }
    let bits = if sel <= 3 { 8 } else { 16 };
    ((v as i32) << (32 - bits) >> (32 - bits)) as u32
}

fn sdwa_place(prev: u32, val: u32, dst_sel: u32, unused: u32) -> u32 {
    let (shift, bits) = match dst_sel {
        0..=3 => (dst_sel * 8, 8u32),
        4 => (0, 16),
        5 => (16, 16),
        _ => return val,
    };
    let mask = (1u32 << bits) - 1;
    let kept = val & mask;
    match unused {
        0 => kept << shift,
        1 => (((kept as i32) << (32 - bits) >> (32 - bits)) as u32) << shift,
        _ => (prev & !(mask << shift)) | (kept << shift),
    }
}

#[test]
fn fuzz_sdwa_selectors_and_modifiers() {
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    for dst_sel in [0u32, 1, 2, 3, 4, 5, 6] {
        for unused in [0u32, 1, 2] {
            for src0_sel in [0u32, 1, 2, 3, 4, 5, 6] {
                for src0_sext in [false, true] {
                    let a = rng.next() ^ 0x8080_8080;
                    let b = rng.next();
                    let prev = 0xaabb_ccdd;
                    let src1_sel = (src0_sel + 3) % 7;
                    let src1_sext = !src0_sext;
                    let want = sdwa_place(
                        prev,
                        sdwa_extract(a, src0_sel, src0_sext)
                            .wrapping_add(sdwa_extract(b, src1_sel, src1_sext)),
                        dst_sel,
                        unused,
                    );
                    let got = run_reg(
                        &[
                            mov(0, a),
                            mov(1, b),
                            mov(DST, prev),
                            vop2_sdwa(0x25, DST, V0, V1, dst_sel, unused, src0_sel, src0_sext, src1_sel, src1_sext, false, 0, 0),
                        ],
                        Reg::V(DST as u8),
                    );
                    assert_eq!(got, want, "sdwa d={dst_sel} u={unused} s0={src0_sel}/{src0_sext}");
                }
            }
        }
    }
    // `abs` + `neg` order (`-abs(x)`), plus `clamp` on `v_add_f32` (`0x03`):
    // test with `src0 = -2.5` (0xc0200000 -> -|-2.5| = -2.5) and `src1 = 3.0` (`-2.5 + 3.0 = 0.5`).
    let neg_abs = run_reg(
        &[
            mov(0, (-2.5f32).to_bits()),
            mov(1, 3.0f32.to_bits()),
            vop2_sdwa(0x03, DST, V0, V1, 6, 0, 6, false, 6, false, true, 1, 1),
        ],
        Reg::V(DST as u8),
    );
    assert_eq!(neg_abs, 0.5f32.to_bits(), "SDWA abs+neg must yield -|x| before add");
    // Same `abs + neg` check on VOP3 (`v_add_f32` = 0x103): `|-2.5|` negated is `-2.5`, not `+2.5`.
    let vop3_neg_abs = run_reg(
        &[
            mov(0, (-2.5f32).to_bits()),
            mov(1, 3.0f32.to_bits()),
            vop3m(0x103, DST, [V0, V1, 0], Mods { neg: 1, abs: 1, clamp: true, ..Mods::default() }),
        ],
        Reg::V(DST as u8),
    );
    assert_eq!(vop3_neg_abs, 0.5f32.to_bits(), "VOP3 abs+neg must yield -|x|");
}

/// `v_cvt_f32_ubyte{0..3}` with an SDWA source (VOP1, `src0_sel`): the source
/// is narrowed first, then the byte is converted. The title's vertex shaders
/// use `v_cvt_f32_ubyte0 v, v src0_sel:BYTE_1`.
#[test]
fn sdwa_selects_the_source_of_cvt_ubyte() {
    let mut rng = Rng(0x5eed_0bad_f00d);
    for byte in 0..4u32 {
        for sel in 0..=5u32 {
            for sext in [false, true] {
                let a = rng.next() | 0x0104_0200;
                let want = ((sdwa_extract(a, sel, sext) >> (8 * byte)) & 0xff) as f32;
                let vop1_sdwa = vec![
                    (0x3F << 25) | (DST << 17) | ((0x11 + byte) << 9) | 0xF9,
                    (V0 - 256) | (6 << 8) | (sel << 16) | (u32::from(sext) << 19) | (6 << 24),
                ];
                let got = run_reg(&[mov(0, a), vop1_sdwa], Reg::V(DST as u8));
                assert_eq!(got, want.to_bits(), "v_cvt_f32_ubyte{byte} src0_sel={sel} sext={sext} of {a:#x}");
            }
        }
    }
}
