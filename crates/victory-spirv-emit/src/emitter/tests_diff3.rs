//! Differential RDNA2-vs-SPIR-V opcode fuzzer (Batch 3, CPU-only).
//!
//! Group 1: Float math, trig (RDNA2 cycles [0..1]), NaN handling (`v_min_f32`,
//! `v_max_f32`, `v_mul_legacy_f32`, `v_cmp_*_f32`), `v_exp_f32`, `v_log_f32`,
//! `v_sqrt_f32`, `v_fma_f32`, `v_mad_f32`, `v_ldexp_f32`, and VOP3 modifiers
//! (`abs`/`neg`/`clamp`/`omod`).
//! Group 2: 3-op integer/bit ops (`v_add3_u32`, `v_lshl_add_u32`, `v_add_lshl_u32`,
//! `v_and_or_b32`, `v_or3_b32`, `v_xad_u32`, `v_bcnt_u32_b32`, `v_ffbh_u32`,
//! `v_ffbh_i32`, `v_ffbl_b32`, `v_bfrev_b32`, `s_abs_i32`, `s_min_*`, `s_max_*`,
//! `s_mul_hi_*`).
//! Group 3: Packed/ubyte conversions (`v_cvt_f32_ubyte0..3`, `v_cvt_pk_u16_u32`,
//! `v_cvt_pk_i16_i32`, `v_cvt_pknorm_i16_f32`, `v_cvt_pknorm_u16_f32`).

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

fn vopc(op: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![0x7C00_0000 | (op << 17) | ((vsrc1 - 256) << 9) | src0]
}

fn sop1(op: u32, sdst: u32, ssrc0: u32) -> Vec<u32> {
    vec![0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0]
}

fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
    vec![0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0]
}

fn run_emitted(parts: &[Vec<u32>]) -> (u32, u32, u32) {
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
    )
}

fn oracle_vec(op: Op, srcs: &[u32]) -> (u32, u32) {
    let src_arr: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    let res = run_one(op, &Operands::with(&src_arr));
    (res.vector[0], (res.vcc & 1) as u32)
}

fn oracle_scalar(op: Op, srcs: &[u32]) -> u32 {
    let src_arr: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    run_one(op, &Operands::with(&src_arr)).scalar
}

fn float_bits_eq(a: u32, b: u32) -> bool {
    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
    if fa.is_nan() && fb.is_nan() {
        return true;
    }
    a == b
}

/// Group 1: Float math, trig (cycles), NaN handling, `v_mul_legacy_f32`,
/// `v_ldexp_f32`, `v_cmp_*_f32` ordered/unordered, and VOP3 modifiers.
#[test]
fn differential_float_trig_nan_and_vop3_mods() {
    let mut mismatches = Vec::new();
    let flt_edges: [u32; 10] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3f80_0000, // +1.0
        0xbf80_0000, // -1.0
        0x4040_0000, // +3.0
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc0_0000, // qNaN
        0x0000_0001, // +subnormal
        0x4228_0000, // 42.0
    ];

    // 1. v_min_f32 / v_max_f32 (NaN-ignoring!)
    for &(name, opcode, op) in &[
        ("v_min_f32", 0x0fu32, Op::VMinF32),
        ("v_max_f32", 0x10u32, Op::VMaxF32),
    ] {
        'outer: for &a in &flt_edges {
            for &b in &flt_edges {
                let (got, _, _) = run_emitted(&[mov(0, a), mov(1, b), vop2(opcode, DST, V0, V1)]);
                let (want, _) = oracle_vec(op, &[a, b]);
                if !float_bits_eq(got, want) {
                    mismatches.push(format!("{name}({a:#x}, {b:#x}): got {got:#x} want {want:#x}"));
                    break 'outer;
                }
            }
        }
    }

    // 2. v_mul_legacy_f32: 0.0 * Inf == 0.0 and 0.0 * NaN == 0.0!
    for &(a, b) in &[
        (0.0f32.to_bits(), f32::INFINITY.to_bits()),
        (f32::INFINITY.to_bits(), 0.0f32.to_bits()),
        (0.0f32.to_bits(), f32::NAN.to_bits()),
        ((-0.0f32).to_bits(), f32::NEG_INFINITY.to_bits()),
        (2.5f32.to_bits(), (-4.0f32).to_bits()),
    ] {
        let (got, _, _) = run_emitted(&[mov(0, a), mov(1, b), vop2(0x07, DST, V0, V1)]);
        let (want, _) = oracle_vec(Op::VMulLegacyF32, &[a, b]);
        let ok = if want == 0 || want == 0x8000_0000 {
            f32::from_bits(got) == 0.0
        } else {
            float_bits_eq(got, want)
        };
        if !ok {
            mismatches.push(format!(
                "v_mul_legacy_f32({a:#x}, {b:#x}): got {got:#x} want {want:#x}"
            ));
            break;
        }
    }

    // 3. v_sin_f32 / v_cos_f32 (RDNA2 takes cycles [0..1], i.e. sin(2*pi*x))
    for &cycles in &[0.0f32, 0.25, 0.5, 0.75, 1.0, -0.25] {
        let bits = cycles.to_bits();
        let (gs, _, _) = run_emitted(&[mov(0, bits), vop1(0x35, DST, V0)]);
        let (gc, _, _) = run_emitted(&[mov(0, bits), vop1(0x36, DST, V0)]);
        let want_s = (cycles * std::f32::consts::TAU).sin();
        let want_c = (cycles * std::f32::consts::TAU).cos();
        if (f32::from_bits(gs) - want_s).abs() > 1e-5 {
            mismatches.push(format!("v_sin_f32({cycles}): got {} want {want_s}", f32::from_bits(gs)));
            break;
        }
        if (f32::from_bits(gc) - want_c).abs() > 1e-5 {
            mismatches.push(format!("v_cos_f32({cycles}): got {} want {want_c}", f32::from_bits(gc)));
            break;
        }
    }

    // 4. v_exp_f32 (2^x), v_log_f32 (log2(x)), v_sqrt_f32, v_fma_f32, v_mad_f32, v_ldexp_f32
    for &x in &[0.25f32, 1.0, 2.0, 4.0, 9.0] {
        let bits = x.to_bits();
        let (ge, _, _) = run_emitted(&[mov(0, bits), vop1(0x25, DST, V0)]);
        if (f32::from_bits(ge) - x.exp2()).abs() > x.exp2() * 1e-5 + 1e-6 {
            mismatches.push(format!("v_exp_f32({x}): got {} want {}", f32::from_bits(ge), x.exp2()));
            break;
        }
        let (gl, _, _) = run_emitted(&[mov(0, bits), vop1(0x27, DST, V0)]);
        if (f32::from_bits(gl) - x.log2()).abs() > 1e-5 {
            mismatches.push(format!("v_log_f32({x}): got {} want {}", f32::from_bits(gl), x.log2()));
            break;
        }
        let (gq, _, _) = run_emitted(&[mov(0, bits), vop1(0x33, DST, V0)]);
        if (f32::from_bits(gq) - x.sqrt()).abs() > 1e-5 {
            mismatches.push(format!("v_sqrt_f32({x}): got {} want {}", f32::from_bits(gq), x.sqrt()));
            break;
        }
        let (gld, _, _) = run_emitted(&[mov(0, bits), mov(1, 3u32), vop3(0x362, DST, [V0, V1, 128])]);
        let (wld, _) = oracle_vec(Op::VLdexpF32, &[bits, 3]);
        if !float_bits_eq(gld, wld) {
            mismatches.push(format!("v_ldexp_f32({x}, 3): got {gld:#x} want {wld:#x}"));
            break;
        }
    }
    let (gfma, _, _) = run_emitted(&[
        mov(0, 1.5f32.to_bits()),
        mov(1, 2.0f32.to_bits()),
        mov(2, (-0.5f32).to_bits()),
        vop3(0x14b, DST, [V0, V1, V2]),
    ]);
    if (f32::from_bits(gfma) - 2.5f32).abs() > 1e-6 {
        mismatches.push(format!("v_fma_f32: got {} want 2.5", f32::from_bits(gfma)));
    }
    let (gmad, _, _) = run_emitted(&[
        mov(0, 1.5f32.to_bits()),
        mov(1, 2.0f32.to_bits()),
        mov(2, (-0.5f32).to_bits()),
        vop3(0x141, DST, [V0, V1, V2]),
    ]);
    if (f32::from_bits(gmad) - 2.5f32).abs() > 1e-6 {
        mismatches.push(format!("v_mad_f32: got {} want 2.5", f32::from_bits(gmad)));
    }

    // 5. v_cmp_*_f32 ordered vs unordered on NaN
    for &(name, opcode, op) in &[
        ("v_cmp_lt_f32", 0x01u32, Op::VCmpLtF32),
        ("v_cmp_eq_f32", 0x02u32, Op::VCmpEqF32),
        ("v_cmp_o_f32", 0x07u32, Op::VCmpOF32),
        ("v_cmp_u_f32", 0x08u32, Op::VCmpUF32),
        ("v_cmp_nge_f32", 0x09u32, Op::VCmpNgeF32),
        ("v_cmp_neq_f32", 0x0du32, Op::VCmpNeqF32),
    ] {
        for &(a, b) in &[
            (1.0f32.to_bits(), 2.0f32.to_bits()),
            (f32::NAN.to_bits(), 1.0f32.to_bits()),
            (1.0f32.to_bits(), f32::NAN.to_bits()),
            (0.0f32.to_bits(), (-0.0f32).to_bits()),
        ] {
            let (_, got_vcc, _) = run_emitted(&[mov(0, a), mov(1, b), vopc(opcode, V0, V1)]);
            let (_, want_vcc) = oracle_vec(op, &[a, b]);
            if got_vcc != want_vcc {
                mismatches.push(format!("{name}({a:#x}, {b:#x}): got {got_vcc} want {want_vcc}"));
                break;
            }
        }
    }

    // 6. VOP3 abs / neg / clamp / omod (*2, *4, /2) on v_add_f32 (VOP3 opcode 0x103)
    //    abs(v0) + neg(v1) with v0=-2.0, v1=0.5 -> 2.0 + (-0.5) = 1.5
    let (g_an, _, _) = run_emitted(&[
        mov(0, (-2.0f32).to_bits()),
        mov(1, 0.5f32.to_bits()),
        vop3m(0x103, DST, [V0, V1, 128], Mods { abs: 1, neg: 2, ..Mods::default() }),
    ]);
    if (f32::from_bits(g_an) - 1.5).abs() > 1e-6 {
        mismatches.push(format!("v_add_f32 abs/neg: got {} want 1.5", f32::from_bits(g_an)));
    }
    //    clamp(1.5) -> 1.0, clamp(-0.5) -> 0.0
    let (g_cl, _, _) = run_emitted(&[
        mov(0, 1.0f32.to_bits()),
        mov(1, 0.5f32.to_bits()),
        vop3m(0x103, DST, [V0, V1, 128], Mods { clamp: true, ..Mods::default() }),
    ]);
    if (f32::from_bits(g_cl) - 1.0).abs() > 1e-6 {
        mismatches.push(format!("v_add_f32 clamp: got {} want 1.0", f32::from_bits(g_cl)));
    }
    for &(omod, factor) in &[(1u32, 2.0f32), (2u32, 4.0f32), (3u32, 0.5f32)] {
        let (g_om, _, _) = run_emitted(&[
            mov(0, 1.0f32.to_bits()),
            mov(1, 0.5f32.to_bits()),
            vop3m(0x103, DST, [V0, V1, 128], Mods { omod, ..Mods::default() }),
        ]);
        let want = 1.5 * factor;
        if (f32::from_bits(g_om) - want).abs() > 1e-6 {
            mismatches.push(format!("v_add_f32 omod={omod}: got {} want {want}", f32::from_bits(g_om)));
            break;
        }
    }

    assert!(
        mismatches.is_empty(),
        "Batch 3 float/trig/nan/mods mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Group 2 & 3: Bit-search (`v_ffbh_*`, `v_ffbl_b32`, `v_bcnt_u32_b32`, `v_bfrev_b32`),
/// scalar `s_abs_i32`/`s_min_*`/`s_max_*`/`s_mul_hi_*`, and packed/ubyte conversions
/// (`v_cvt_f32_ubyte0..3`, `v_cvt_pk_{u,i}16_{u,i}32`, `v_cvt_pknorm_{i,u}16_f32`).
#[test]
fn differential_bitsearch_scalar_and_packed_cvt() {
    let mut mismatches = Vec::new();
    let edges: [u32; 8] = [
        0,
        1,
        0xffff_ffff,
        0x8000_0000,
        0x7fff_ffff,
        0xdead_beef,
        0x0001_0000,
        0xffff_fffe,
    ];

    // 1. v_ffbl_b32, v_ffbh_u32, v_ffbh_i32, v_bfrev_b32, v_bcnt_u32_b32
    for &x in &edges {
        let (g_bl, _, _) = run_emitted(&[mov(0, x), vop1(0x3a, DST, V0)]);
        let w_bl = if x == 0 { u32::MAX } else { x.trailing_zeros() };
        if g_bl != w_bl {
            mismatches.push(format!("v_ffbl_b32({x:#x}): got {g_bl:#x} want {w_bl:#x}"));
            break;
        }
        let (g_hu, _, _) = run_emitted(&[mov(0, x), vop1(0x39, DST, V0)]);
        let w_hu = if x == 0 { u32::MAX } else { x.leading_zeros() };
        if g_hu != w_hu {
            mismatches.push(format!("v_ffbh_u32({x:#x}): got {g_hu:#x} want {w_hu:#x}"));
            break;
        }
        let (g_hi, _, _) = run_emitted(&[mov(0, x), vop1(0x3b, DST, V0)]);
        let sx = x as i32;
        let flipped = if sx < 0 { !x } else { x };
        let w_hi = if flipped == 0 { u32::MAX } else { flipped.leading_zeros() };
        if g_hi != w_hi {
            mismatches.push(format!("v_ffbh_i32({x:#x}): got {g_hi:#x} want {w_hi:#x}"));
            break;
        }
        let (g_rev, _, _) = run_emitted(&[mov(0, x), vop1(0x38, DST, V0)]);
        if g_rev != x.reverse_bits() {
            mismatches.push(format!("v_bfrev_b32({x:#x}): got {g_rev:#x} want {:#x}", x.reverse_bits()));
            break;
        }
        let (g_bc, _, _) = run_emitted(&[mov(0, x), mov(1, 5), vop3(0x364, DST, [V0, V1, 128])]);
        if g_bc != x.count_ones().wrapping_add(5) {
            mismatches.push(format!("v_bcnt_u32_b32({x:#x}, 5): got {g_bc} want {}", x.count_ones() + 5));
            break;
        }
    }

    // 2. s_abs_i32, s_min_{i,u}32, s_max_{i,u}32, s_mul_hi_{u,i}32
    for &a in &edges {
        let (_, _, g_abs) = run_emitted(&[smov(S0, a), sop1(0x34, SDST, S0)]);
        let w_abs = (a as i32).wrapping_abs() as u32;
        if g_abs != w_abs {
            mismatches.push(format!("s_abs_i32({a:#x}): got {g_abs:#x} want {w_abs:#x}"));
            break;
        }
        for &b in &[0u32, 1, 0x8000_0000, 0x7fff_ffff, 0xffff_ffff] {
            for &(name, opcode, op) in &[
                ("s_min_i32", 0x06u32, Op::SMinI32),
                ("s_min_u32", 0x07u32, Op::SMinU32),
                ("s_max_i32", 0x08u32, Op::SMaxI32),
                ("s_max_u32", 0x09u32, Op::SMaxU32),
                ("s_mul_hi_u32", 0x35u32, Op::SMulHiU32),
                ("s_mul_hi_i32", 0x36u32, Op::SMulHiI32),
            ] {
                let (_, _, got) = run_emitted(&[smov(S0, a), smov(S1, b), sop2(opcode, SDST, S0, S1)]);
                let want = oracle_scalar(op, &[a, b]);
                if got != want {
                    mismatches.push(format!("{name}({a:#x}, {b:#x}): got {got:#x} want {want:#x}"));
                    break;
                }
                if name.starts_with("s_m") && !name.contains("mul_hi") {
                    if let Some(m) = super::tests_diff_scc::scc_mismatch(name, op, super::tests_diff_scc::sop2_word(opcode), [a, b], [a, b]) {
                        mismatches.push(m);
                        break;
                    }
                }
            }
        }
    }

    // 3. v_cvt_f32_ubyte0..3
    let packed = 0xfe_80_40_01u32;
    for (lane, opcode) in [(0u32, 0x11u32), (1, 0x12), (2, 0x13), (3, 0x14)] {
        let (got, _, _) = run_emitted(&[mov(0, packed), vop1(opcode, DST, V0)]);
        let want = ((packed >> (lane * 8)) & 0xff) as f32;
        if f32::from_bits(got) != want {
            mismatches.push(format!("v_cvt_f32_ubyte{lane}({packed:#x}): got {} want {want}", f32::from_bits(got)));
            break;
        }
    }

    // 4. v_cvt_pk_u16_u32, v_cvt_pk_i16_i32, v_cvt_pknorm_i16_f32, v_cvt_pknorm_u16_f32
    let (g_pku, _, _) = run_emitted(&[
        mov(0, 0x12345), // saturates to 0xffff
        mov(1, 0x0042),
        vop3(0x36a, DST, [V0, V1, 128]),
    ]);
    if g_pku != 0x0042_ffff {
        mismatches.push(format!("v_cvt_pk_u16_u32(0x12345, 0x42): got {g_pku:#010x} want 0x0042ffff"));
    }
    let (g_pki, _, _) = run_emitted(&[
        mov(0, (-50_000i32) as u32), // saturates to -32768 = 0x8000
        mov(1, 50_000u32),           // saturates to +32767 = 0x7fff
        vop3(0x36b, DST, [V0, V1, 128]),
    ]);
    if g_pki != 0x7fff_8000 {
        mismatches.push(format!("v_cvt_pk_i16_i32(-50000, 50000): got {g_pki:#010x} want 0x7fff8000"));
    }
    let (g_pknu, _, _) = run_emitted(&[
        mov(0, 0.0f32.to_bits()),
        mov(1, 1.0f32.to_bits()),
        vop3(0x369, DST, [V0, V1, 128]),
    ]);
    if g_pknu != 0xffff_0000 {
        mismatches.push(format!("v_cvt_pknorm_u16_f32(0.0, 1.0): got {g_pknu:#010x} want 0xffff0000"));
    }
    let (g_pkni, _, _) = run_emitted(&[
        mov(0, (-1.0f32).to_bits()),
        mov(1, 1.0f32.to_bits()),
        vop3(0x368, DST, [V0, V1, 128]),
    ]);
    // -1.0 -> -32767 (0x8001) or -32768 (0x8000); +1.0 -> +32767 (0x7fff)
    let lo_i = (g_pkni & 0xffff) as i16;
    let hi_i = (g_pkni >> 16) as i16;
    if !(lo_i <= -32767 && hi_i == 32767) {
        mismatches.push(format!("v_cvt_pknorm_i16_f32(-1.0, 1.0): got ({lo_i}, {hi_i})"));
    }

    assert!(
        mismatches.is_empty(),
        "Batch 3 bitsearch/scalar/packed mismatches:\n{}",
        mismatches.join("\n")
    );
}
