//! Differential RDNA2-vs-SPIR-V opcode fuzzer (CPU-only).
//!
//! Compares `victory-spirv-emit`'s emitted SPIR-V (executed via `sim`) against
//! `victory-isa-ref` (and exact RDNA2 ISA semantics for ops not yet in
//! `victory-isa-ref`) across edge cases (0, -1, 1, `INT_MIN`, `INT_MAX`, NaN,
//! -0.0, +/-inf, subnormals, shift >= 32, bitfield width 0/32) plus
//! deterministic PRNG vectors.

use victory_isa_ref::{Op, Operands, Source, run_one};
use victory_shader::ir::{Reg, VCC};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::{Mods, V0, V1, V2, mov, smov, vop2, vop3, vop3m};

const DST: u32 = 3;
const S0: u32 = 0;
const S1: u32 = 1;
const SDST: u32 = 4;

fn vop1(op: u32, vdst: u32, src0: u32) -> Vec<u32> {
    vec![0x7E00_0000 | (vdst << 17) | (op << 9) | src0]
}

fn sop1(op: u32, sdst: u32, ssrc0: u32) -> Vec<u32> {
    vec![0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0]
}

fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
    vec![0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0]
}

fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
    vec![0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0]
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

const INT_EDGES: [u32; 12] = [
    0,
    1,
    0xffff_ffff,
    0x8000_0000,
    0x7fff_ffff,
    0x00ff_ffff,
    0x0080_0000,
    0x007f_ffff,
    0x1f,
    0x20,
    0x3f,
    0x0020_0000, // bfe width=32, offset=0
];

const FLOAT_EDGES: [u32; 14] = [
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x3f80_0000, // +1.0
    0xbf80_0000, // -1.0
    0x4000_0000, // +2.0
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // qNaN
    0xffc0_0001, // -qNaN
    0x0000_0001, // min +subnormal
    0x8000_0001, // min -subnormal
    0x007f_ffff, // max +subnormal
    0x477f_e000, // max f16 (65504.0)
    0x4780_0000, // f16 overflow (65536.0)
];

fn run_emitted(parts: &[Vec<u32>]) -> (u32, u32, u32, u32) {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    let program = NativeProgram {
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
    };
    let (module, registers) =
        crate::driver::translate_with_registers(&program).expect("it translates");
    let outcome = sim::run(&module);
    let read = |reg: Reg| -> u32 {
        let Some(id) = registers.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id) else {
            return 0;
        };
        match outcome.vars.get(&id) {
            Some(Val::Int(v)) => *v,
            Some(Val::Float(v)) => v.to_bits(),
            Some(Val::Bool(b)) => u32::from(*b),
            other => panic!("{reg:?} holds {other:?}"),
        }
    };
    (
        read(Reg::V(DST as u8)),
        read(Reg::S(VCC)) & 1,
        read(Reg::S(SDST as u8)),
        read(Reg::Scc) & 1,
    )
}

fn oracle_vec(op: Op, srcs: &[u32], vcc_in: u64) -> (u32, u32) {
    let src_arr: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    let operands = Operands::with(&src_arr).vcc(vcc_in);
    let res = run_one(op, &operands);
    (res.vector[0], (res.vcc & 1) as u32)
}

fn oracle_scalar(op: Op, srcs: &[u32]) -> u32 {
    let src_arr: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    let operands = Operands::with(&src_arr);
    run_one(op, &operands).scalar
}

fn float_bits_eq(a: u32, b: u32) -> bool {
    if f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan() {
        return true;
    }
    a == b
}

/// Differential fuzz of vector 3-op min3/max3/med3 (f32/i32/u32), mul_hi,
/// v_cndmask_b32 (both VOP2 and VOP3), v_sub_co/v_subrev_co carry/borrow,
/// and v_mad_u32_u24/v_mad_i32_i24.
#[test]
fn differential_vector_high_risk_opcodes() {
    let mut rng = Rng(0xA11C_E500_C0DE_CAFE);
    let mut mismatches = Vec::new();
    let sample_int = |rng: &mut Rng, i: usize| -> [u32; 3] {
        if i < INT_EDGES.len() {
            [
                INT_EDGES[i],
                INT_EDGES[(i * 5 + 1) % INT_EDGES.len()],
                INT_EDGES[(i * 7 + 3) % INT_EDGES.len()],
            ]
        } else {
            [rng.next(), rng.next(), rng.next()]
        }
    };
    let sample_flt = |rng: &mut Rng, i: usize| -> [u32; 3] {
        if i < FLOAT_EDGES.len() * 2 {
            [
                FLOAT_EDGES[i % FLOAT_EDGES.len()],
                FLOAT_EDGES[(i * 3 + 2) % FLOAT_EDGES.len()],
                FLOAT_EDGES[(i * 5 + 7) % FLOAT_EDGES.len()],
            ]
        } else {
            [rng.next(), rng.next(), rng.next()]
        }
    };

    // 1. v_min3 / v_max3 / v_med3 (i32, u32, f32) + v_mul_hi_u32 / v_mul_hi_i32
    let vec3_ops: &[(&str, u32, Op, usize, bool)] = &[
        ("v_min3_i32", 0x152, Op::VMin3I32, 3, false),
        ("v_min3_u32", 0x153, Op::VMin3U32, 3, false),
        ("v_max3_i32", 0x155, Op::VMax3I32, 3, false),
        ("v_max3_u32", 0x156, Op::VMax3U32, 3, false),
        ("v_med3_i32", 0x158, Op::VMed3I32, 3, false),
        ("v_med3_u32", 0x159, Op::VMed3U32, 3, false),
        ("v_min3_f32", 0x151, Op::VMin3F32, 3, true),
        ("v_max3_f32", 0x154, Op::VMax3F32, 3, true),
        ("v_med3_f32", 0x157, Op::VMed3F32, 3, true),
        ("v_mul_hi_u32", 0x16a, Op::VMulHiU32, 2, false),
        ("v_mul_hi_i32", 0x16c, Op::VMulHiI32, 2, false),
    ];
    for &(name, opcode, op, nsrc, is_float) in vec3_ops {
        for i in 0..80 {
            let w = if is_float {
                sample_flt(&mut rng, i)
            } else {
                sample_int(&mut rng, i)
            };
            let mut parts = vec![mov(0, w[0]), mov(1, w[1])];
            if nsrc == 3 {
                parts.push(mov(2, w[2]));
            }
            parts.push(vop3(opcode, DST, [V0, V1, if nsrc == 3 { V2 } else { 128 }]));
            let (got, _) = {
                let (v, vcc, _, _) = run_emitted(&parts);
                (v, vcc)
            };
            let (want, _) = oracle_vec(op, &w[..nsrc], 0);
            let ok = if is_float {
                float_bits_eq(got, want)
            } else {
                got == want
            };
            if !ok {
                mismatches.push(format!(
                    "{name}({:#010x}, {:#010x}, {:#010x}): got {got:#010x} want {want:#010x}",
                    w[0], w[1], w[2]
                ));
                break;
            }
        }
    }

    // 2. v_cndmask_b32 (VOP2 with VCC=0 and VCC=1, and VOP3 with SGPR mask)
    for mask in [0u32, 1u32] {
        for i in 0..20 {
            let w = sample_int(&mut rng, i);
            let (want, _) = oracle_vec(Op::VCndmaskB32, &[w[0], w[1]], u64::from(mask));
            let parts = vec![
                mov(0, w[0]),
                mov(1, w[1]),
                smov(u32::from(VCC), mask),
                vop2(0x01, DST, V0, V1),
            ];
            let (got, _, _, _) = run_emitted(&parts);
            if got != want {
                mismatches.push(format!(
                    "v_cndmask_b32(VOP2, {:#x}, {:#x}, vcc={mask}): got {got:#x} want {want:#x}",
                    w[0], w[1]
                ));
                break;
            }
            let parts_vop3 = vec![
                mov(0, w[0]),
                mov(1, w[1]),
                smov(0, mask),
                vop3(0x101, DST, [V0, V1, S0]),
            ];
            let (got3, _, _, _) = run_emitted(&parts_vop3);
            if got3 != want {
                mismatches.push(format!(
                    "v_cndmask_b32(VOP3, {:#x}, {:#x}, s0={mask}): got {got3:#x} want {want:#x}",
                    w[0], w[1]
                ));
                break;
            }
        }
    }

    // 3. v_sub_co_u32 / v_subrev_co_u32 / v_sub_co_ci_u32 / v_subrev_co_ci_u32
    for &(name, ref words_fn, op, preset_vcc) in &[
        (
            "v_sub_co_u32",
            vop3m(
                0x310,
                DST,
                [V0, V1, 128],
                Mods {
                    abs: u32::from(VCC),
                    ..Mods::default()
                },
            ),
            Op::VSubCoU32,
            false,
        ),
        (
            "v_subrev_co_u32",
            vop3m(
                0x319,
                DST,
                [V0, V1, 128],
                Mods {
                    abs: u32::from(VCC),
                    ..Mods::default()
                },
            ),
            Op::VSubrevCoU32,
            false,
        ),
        (
            "v_sub_co_ci_u32",
            vop2(0x29, DST, V0, V1),
            Op::VSubbU32,
            true,
        ),
    ] {
        for i in 0..40 {
            let w = sample_int(&mut rng, i);
            let mut parts = vec![mov(0, w[0]), mov(1, w[1])];
            if preset_vcc {
                parts.push(smov(u32::from(VCC), 1));
            }
            parts.push(words_fn.clone());
            let (got, got_vcc, _, _) = run_emitted(&parts);
            let (want, want_vcc) = oracle_vec(op, &[w[0], w[1]], u64::from(preset_vcc));
            if (got, got_vcc) != (want, want_vcc) {
                mismatches.push(format!(
                    "{name}({:#x}, {:#x}): got ({got:#x}, vcc={got_vcc}) want ({want:#x}, vcc={want_vcc})",
                    w[0], w[1]
                ));
                break;
            }
        }
    }

    // 4. v_mad_u32_u24 & v_mad_i32_i24
    for i in 0..40 {
        let w = sample_int(&mut rng, i);
        let parts_u = vec![
            mov(0, w[0]),
            mov(1, w[1]),
            mov(2, w[2]),
            vop3(0x143, DST, [V0, V1, V2]),
        ];
        let (got_u, _, _, _) = run_emitted(&parts_u);
        let want_u = (w[0] & 0x00ff_ffff)
            .wrapping_mul(w[1] & 0x00ff_ffff)
            .wrapping_add(w[2]);
        if got_u != want_u {
            mismatches.push(format!(
                "v_mad_u32_u24({:#x}, {:#x}, {:#x}): got {got_u:#x} want {want_u:#x}",
                w[0], w[1], w[2]
            ));
            break;
        }
        let parts_i = vec![
            mov(0, w[0]),
            mov(1, w[1]),
            mov(2, w[2]),
            vop3(0x142, DST, [V0, V1, V2]),
        ];
        let (got_i, _, _, _) = run_emitted(&parts_i);
        let a24 = ((w[0] << 8) as i32) >> 8;
        let b24 = ((w[1] << 8) as i32) >> 8;
        let want_i = a24.wrapping_mul(b24).wrapping_add(w[2] as i32) as u32;
        if got_i != want_i {
            mismatches.push(format!(
                "v_mad_i32_i24({:#x}, {:#x}, {:#x}): got {got_i:#x} want {want_i:#x}",
                w[0], w[1], w[2]
            ));
            break;
        }
    }

    assert!(
        mismatches.is_empty(),
        "vector differential mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Differential fuzz of bitfield/half-float/scalar bit ops:
/// `v_bfe_{u,i}32` (including width=0, width=32, offset+width>32),
/// `v_cvt_pkrtz_f16_f32`, `v_pack_b32_f16`, `v_cvt_f16_f32`/`v_cvt_f32_f16`,
/// `s_bfe_{u,i}32`, `s_ff1_i32_b32/b64`, `s_flbit_i32_b32`, `s_bcnt1_i32_b32/b64`,
/// and `s_bitcmp{0,1}_b32`.
#[test]
fn differential_bitfield_half_and_scalar_opcodes() {
    let mut rng = Rng(0xBEEF_F00D_1234_5678);
    let mut mismatches = Vec::new();

    // 1. v_bfe_u32 / v_bfe_i32 edge cases: width=0, width=32, offset=31..32, offset+width>32
    let bfe_cases: &[(u32, u32, u32)] = &[
        (0xdead_beef, 0, 0),
        (0xdead_beef, 0, 32),
        (0x8000_0000, 0, 32),
        (0x8000_0000, 24, 16),
        (0xdead_beef, 16, 16),
        (0xdead_beef, 20, 20),
        (0xdead_beef, 31, 1),
        (0xdead_beef, 31, 4),
        (0x8000_0000, 31, 1),
        (0x7fff_ffff, 31, 1),
    ];
    for &(src, off, width) in bfe_cases {
        for &(name, opcode, op) in &[
            ("v_bfe_u32", 0x148u32, Op::VBfeU32),
            ("v_bfe_i32", 0x149u32, Op::VBfeI32),
        ] {
            let parts = vec![
                mov(0, src),
                mov(1, off),
                mov(2, width),
                vop3(opcode, DST, [V0, V1, V2]),
            ];
            let (got, _, _, _) = run_emitted(&parts);
            let (want, _) = oracle_vec(op, &[src, off, width], 0);
            if got != want {
                mismatches.push(format!(
                    "{name}({src:#x}, off={off}, w={width}): got {got:#x} want {want:#x}"
                ));
            }
        }
    }

    // 2. s_bfe_u32 / s_bfe_i32 against victory-isa-ref
    for &(name, opcode, op) in &[
        ("s_bfe_u32", 0x27u32, Op::SBfeU32),
        ("s_bfe_i32", 0x28u32, Op::SBfeI32),
    ] {
        for &(src, off, width) in bfe_cases {
            let ctrl = ((width & 0x7f) << 16) | (off & 0x1f);
            let parts = vec![smov(S0, src), smov(S1, ctrl), sop2(opcode, SDST, S0, S1)];
            let (_, _, got, _) = run_emitted(&parts);
            let want = oracle_scalar(op, &[src, ctrl]);
            if got != want {
                mismatches.push(format!(
                    "{name}({src:#x}, off={off}, w={width}): got {got:#x} want {want:#x}"
                ));
                break;
            }
            if let Some(m) = super::tests_diff_scc::scc_mismatch(name, op, super::tests_diff_scc::sop2_word(opcode), [src, ctrl], [src, ctrl]) {
                mismatches.push(m);
                break;
            }
        }
    }

    // 3. s_ff1_i32_b32, s_ff1_i32_b64 (non-EXEC pair), s_flbit_i32_b32,
    //    s_bcnt1_i32_b32, s_bcnt1_i32_b64 (non-EXEC pair), s_bitcmp{0,1}_b32
    for i in 0..32 {
        let lo = if i < INT_EDGES.len() { INT_EDGES[i] } else { rng.next() };
        let hi = if i < INT_EDGES.len() {
            INT_EDGES[(i * 3 + 1) % INT_EDGES.len()]
        } else {
            rng.next()
        };
        let pair = u64::from(lo) | (u64::from(hi) << 32);

        // s_ff1_i32_b32
        let (_, _, got, _) = run_emitted(&[smov(S0, lo), sop1(0x13, SDST, S0)]);
        let want = if lo == 0 { u32::MAX } else { lo.trailing_zeros() };
        if got != want {
            mismatches.push(format!("s_ff1_i32_b32({lo:#x}): got {got:#x} want {want:#x}"));
            break;
        }
        // s_ff1_i32_b64 (non-EXEC pair s[0:1])
        let (_, _, got, _) = run_emitted(&[smov(S0, lo), smov(S1, hi), sop1(0x14, SDST, S0)]);
        let want = if pair == 0 { u32::MAX } else { pair.trailing_zeros() };
        if got != want {
            mismatches.push(format!("s_ff1_i32_b64({pair:#018x}): got {got:#x} want {want:#x}"));
            break;
        }
        // s_flbit_i32_b32
        let (_, _, got, _) = run_emitted(&[smov(S0, lo), sop1(0x15, SDST, S0)]);
        let want = if lo == 0 { 32 } else { lo.leading_zeros() };
        if got != want {
            mismatches.push(format!("s_flbit_i32_b32({lo:#x}): got {got:#x} want {want:#x}"));
            break;
        }
        // s_bcnt1_i32_b32
        let (_, _, got, _) = run_emitted(&[smov(S0, lo), sop1(0x0f, SDST, S0)]);
        let want = lo.count_ones();
        if got != want {
            mismatches.push(format!("s_bcnt1_i32_b32({lo:#x}): got {got} want {want}"));
            break;
        }
        // s_bcnt1_i32_b64 (non-EXEC pair s[0:1])
        let (_, _, got, _) = run_emitted(&[smov(S0, lo), smov(S1, hi), sop1(0x10, SDST, S0)]);
        let want = pair.count_ones();
        if got != want {
            mismatches.push(format!("s_bcnt1_i32_b64({pair:#018x}): got {got} want {want}"));
            break;
        }
        // s_bitcmp0_b32 & s_bitcmp1_b32
        let bit = i as u32 & 31;
        let (_, _, _, scc0) = run_emitted(&[smov(S0, lo), smov(S1, bit), sopc(0x0c, S0, S1)]);
        let want0 = u32::from(((lo >> bit) & 1) == 0);
        if scc0 != want0 {
            mismatches.push(format!("s_bitcmp0_b32({lo:#x}, {bit}): got {scc0} want {want0}"));
            break;
        }
        let (_, _, _, scc1) = run_emitted(&[smov(S0, lo), smov(S1, bit), sopc(0x0d, S0, S1)]);
        let want1 = u32::from(((lo >> bit) & 1) == 1);
        if scc1 != want1 {
            mismatches.push(format!("s_bitcmp1_b32({lo:#x}, {bit}): got {scc1} want {want1}"));
            break;
        }
    }

    // 4. v_cvt_f16_f32 -> v_cvt_f32_f16 roundtrip + v_pack_b32_f16 + v_cvt_pkrtz_f16_f32
    let finite_f16: [f32; 8] = [0.0, -0.0, 1.0, -1.0, 0.5, 42.0, -1024.0, 65504.0];
    for &x in &finite_f16 {
        let bits = x.to_bits();
        let (h16, _, _, _) = run_emitted(&[mov(0, bits), vop1(0x0a, DST, V0)]);
        let (back, _, _, _) = run_emitted(&[mov(0, h16), vop1(0x0b, DST, V0)]);
        if back != bits {
            mismatches.push(format!(
                "v_cvt_f16_f32/f32_f16({x}): h16={h16:#x} back={:#x} want={bits:#x}",
                back
            ));
            break;
        }
        let y = -x;
        let (pk, _, _, _) = run_emitted(&[
            mov(0, bits),
            mov(1, y.to_bits()),
            vop2(0x2f, DST, V0, V1), // v_cvt_pkrtz_f16_f32
        ]);
        let (h16_y, _, _, _) = run_emitted(&[mov(0, y.to_bits()), vop1(0x0a, DST, V0)]);
        let (packed, _, _, _) = run_emitted(&[
            mov(0, h16),
            mov(1, h16_y),
            vop3(0x311, DST, [V0, V1, 128]), // v_pack_b32_f16
        ]);
        if pk != packed {
            mismatches.push(format!(
                "v_cvt_pkrtz_f16_f32 vs v_pack_b32_f16({x}, {y}): pk={pk:#x} pack={packed:#x}"
            ));
            break;
        }
    }

    assert!(
        mismatches.is_empty(),
        "bitfield/half/scalar differential mismatches:\n{}",
        mismatches.join("\n")
    );
}
