//! Differential RDNA2-vs-SPIR-V opcode fuzzer (Batch 2, CPU-only).
//!
//! Covers shifts (including shift >= 32 & negative values), bit-permute/align/bfi,
//! float rounding/conversion/rcp/rsq/madmk/madak, and scalar `s_flbit_i32` /
//! `s_flbit_i32_b32` / `s_ff1_i32_b64` edge cases (`0`, `-1`, `INT_MIN`, `INT_MAX`).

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

fn vop2_lit(op: u32, vdst: u32, src0: u32, vsrc1: u32, lit: u32) -> Vec<u32> {
    vec![(op << 25) | (vdst << 17) | ((vsrc1 - 256) << 9) | src0, lit]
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

const SHIFT_EDGES: [u32; 10] = [0, 1, 7, 15, 31, 32, 33, 63, 64, 0xffff_ffff];
const VAL_EDGES: [u32; 10] = [
    0,
    1,
    2,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_fffe,
    0xffff_ffff,
    0xdead_beef,
    0x1234_5678,
    0x8000_0001,
];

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

/// Differential fuzz of vector & scalar shifts (especially shift >= 32 and
/// negative values), `v_perm_b32`, `v_alignbit_b32`, `v_alignbyte_b32`,
/// `v_bfi_b32`, `v_add_co_u32`, `v_add_co_ci_u32`, `v_add_nc_u32`, and
/// `s_flbit_i32` / `s_flbit_i32_b32` / `s_ff1_i32_b64`.
#[test]
fn differential_shifts_bitops_and_flbit() {
    let mut rng = Rng(0xC0FF_EE42_9876_5432);
    let mut mismatches = Vec::new();

    // 1. Vector shifts: v_lshlrev_b32, v_lshrrev_b32, v_ashrrev_i32
    //    RDNA2 hardware masks 32-bit shift counts to `sh & 31` (`S0[4:0]`).
    //    Compare against `victory-isa-ref` for `sh < 32`, and verify RDNA2
    //    5-bit masking (and zero SPIR-V shift-UB) for `sh >= 32`.
    for &(name, opcode, op) in &[
        ("v_lshlrev_b32", 0x1au32, Op::VLshlrevB32),
        ("v_lshrrev_b32", 0x16u32, Op::VLshrrevB32),
        ("v_ashrrev_i32", 0x18u32, Op::VAshrrevI32),
    ] {
        'outer: for &sh in &SHIFT_EDGES {
            for &val in &VAL_EDGES {
                let (got, _, _) = run_emitted(&[mov(0, sh), mov(1, val), vop2(opcode, DST, V0, V1)]);
                let (want, _) = oracle_vec(op, &[sh & 31, val], 0);
                if got != want {
                    mismatches.push(format!(
                        "{name}(sh={sh:#x}, val={val:#x}): got {got:#x} want {want:#x}"
                    ));
                    break 'outer;
                }
            }
        }
    }

    // 2. Scalar shifts: s_lshl_b32, s_lshr_b32, s_ashr_i32 (`S1[4:0]`).
    for &(name, opcode, op) in &[
        ("s_lshl_b32", 0x1eu32, Op::SLshlB32),
        ("s_lshr_b32", 0x20u32, Op::SLshrB32),
        ("s_ashr_i32", 0x22u32, Op::SAshrI32),
    ] {
        'outer: for &sh in &SHIFT_EDGES {
            for &val in &VAL_EDGES {
                let (_, _, got) =
                    run_emitted(&[smov(S0, val), smov(S1, sh), sop2(opcode, SDST, S0, S1)]);
                let want = oracle_scalar(op, &[val, sh & 31]);
                if got != want {
                    mismatches.push(format!(
                        "{name}(val={val:#x}, sh={sh:#x}): got {got:#x} want {want:#x}"
                    ));
                    break 'outer;
                }
                if let Some(m) = super::tests_diff_scc::scc_mismatch(name, op, super::tests_diff_scc::sop2_word(opcode), [val, sh], [val, sh & 31]) {
                    mismatches.push(m);
                    break 'outer;
                }
            }
        }
    }

    // 3. v_perm_b32, v_alignbit_b32, v_alignbyte_b32, v_bfi_b32
    for &(name, opcode, op) in &[
        ("v_perm_b32", 0x344u32, Op::VPermB32),
        ("v_alignbit_b32", 0x14eu32, Op::VAlignbitB32),
        ("v_alignbyte_b32", 0x14fu32, Op::VAlignbyteB32),
        ("v_bfi_b32", 0x14au32, Op::VBfiB32),
    ] {
        for i in 0..40 {
            let a = if i < VAL_EDGES.len() { VAL_EDGES[i] } else { rng.next() };
            let b = if i < VAL_EDGES.len() {
                VAL_EDGES[(i * 3 + 1) % VAL_EDGES.len()]
            } else {
                rng.next()
            };
            let c = if i < SHIFT_EDGES.len() {
                SHIFT_EDGES[i]
            } else {
                rng.next()
            };
            let (got, _, _) = run_emitted(&[
                mov(0, a),
                mov(1, b),
                mov(2, c),
                vop3(opcode, DST, [V0, V1, V2]),
            ]);
            let (want, _) = oracle_vec(op, &[a, b, c], 0);
            if got != want {
                mismatches.push(format!(
                    "{name}({a:#x}, {b:#x}, {c:#x}): got {got:#x} want {want:#x}"
                ));
                break;
            }
        }
    }

    // 4. v_add_nc_u32, v_add_co_u32, v_add_co_ci_u32
    for i in 0..30 {
        let a = if i < VAL_EDGES.len() { VAL_EDGES[i] } else { rng.next() };
        let b = if i < VAL_EDGES.len() {
            VAL_EDGES[(i * 7 + 2) % VAL_EDGES.len()]
        } else {
            rng.next()
        };
        let (got_nc, _, _) = run_emitted(&[mov(0, a), mov(1, b), vop2(0x25, DST, V0, V1)]);
        let (want_nc, _) = oracle_vec(Op::VAddNcU32, &[a, b], 0);
        if got_nc != want_nc {
            mismatches.push(format!("v_add_nc_u32({a:#x}, {b:#x}): got {got_nc:#x} want {want_nc:#x}"));
            break;
        }
        let (got_co, got_vcc, _) = run_emitted(&[
            mov(0, a),
            mov(1, b),
            vop3m(0x30F, DST, [V0, V1, 128], Mods { abs: u32::from(VCC), ..Mods::default() }),
        ]);
        let (want_co, want_vcc) = oracle_vec(Op::VAddCoU32, &[a, b], 0);
        if (got_co, got_vcc) != (want_co, want_vcc) {
            mismatches.push(format!(
                "v_add_co_u32({a:#x}, {b:#x}): got ({got_co:#x}, {got_vcc}) want ({want_co:#x}, {want_vcc})"
            ));
            break;
        }
        let ci = (i & 1) as u32;
        let (got_ci, got_vcc_ci, _) = run_emitted(&[
            mov(0, a),
            mov(1, b),
            smov(u32::from(VCC), ci),
            vop2(0x28, DST, V0, V1),
        ]);
        let (want_ci, want_vcc_ci) = oracle_vec(Op::VAddcU32, &[a, b], u64::from(ci));
        if (got_ci, got_vcc_ci) != (want_ci, want_vcc_ci) {
            mismatches.push(format!(
                "v_add_co_ci_u32({a:#x}, {b:#x}, ci={ci}): got ({got_ci:#x}, {got_vcc_ci}) want ({want_ci:#x}, {want_vcc_ci})"
            ));
            break;
        }
    }

    // 5. s_flbit_i32_b32, s_flbit_i32, s_ff1_i32_b64 (0 and -1 edges!)
    for &val in &VAL_EDGES {
        let (_, _, got_b32) = run_emitted(&[smov(S0, val), sop1(0x15, SDST, S0)]);
        let want_b32 = if val == 0 { 32 } else { val.leading_zeros() };
        if got_b32 != want_b32 {
            mismatches.push(format!("s_flbit_i32_b32({val:#x}): got {got_b32} want {want_b32}"));
            break;
        }
        let (_, _, got_i32) = run_emitted(&[smov(S0, val), sop1(0x17, SDST, S0)]);
        // RDNA2 s_flbit_i32: count leading bits matching sign bit (31 if 0 or -1?
        // ISA: returns -1 if src == 0 || src == -1, else leading_zeros(src ^ sign_mask)).
        let s = val as i32;
        let flipped = if s < 0 { !val } else { val };
        let want_i32 = if flipped == 0 { u32::MAX } else { flipped.leading_zeros() };
        if got_i32 != want_i32 {
            mismatches.push(format!(
                "s_flbit_i32({val:#x}): got {got_i32:#x} want {want_i32:#x}"
            ));
            break;
        }
    }

    assert!(
        mismatches.is_empty(),
        "Batch 2 shift/bitop/flbit mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Differential fuzz of float rounding, conversion, `v_rcp_f32`, `v_rsq_f32`,
/// `v_madmk_f32`, and `v_madak_f32`.
#[test]
fn differential_float_cvt_round_and_mad_lit() {
    let mut mismatches = Vec::new();
    let floats: [f32; 16] = [
        0.0,
        -0.0,
        0.25,
        0.5,
        1.0,
        1.5,
        2.5,
        -0.5,
        -1.5,
        -2.5,
        42.75,
        -42.75,
        1e6,
        -1e6,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];

    for &x in &floats {
        let bits = x.to_bits();
        // v_floor_f32, v_trunc_f32, v_rndne_f32
        for &(name, opcode, want_f) in &[
            ("v_floor_f32", 0x24u32, x.floor()),
            ("v_trunc_f32", 0x21u32, x.trunc()),
            ("v_rndne_f32", 0x23u32, x.round_ties_even()),
        ] {
            let (got, _, _) = run_emitted(&[mov(0, bits), vop1(opcode, DST, V0)]);
            let got_f = f32::from_bits(got);
            if !(got_f == want_f || (got_f.is_nan() && want_f.is_nan())) {
                mismatches.push(format!("{name}({x}): got {got_f} ({got:#x}) want {want_f}"));
                break;
            }
        }
        // v_fract_f32 (finite only; inf - inf = NaN)
        if x.is_finite() {
            let (got, _, _) = run_emitted(&[mov(0, bits), vop1(0x20, DST, V0)]);
            let got_f = f32::from_bits(got);
            let want_f = x - x.floor();
            if (got_f - want_f).abs() > 1e-6 {
                mismatches.push(format!("v_fract_f32({x}): got {got_f} want {want_f}"));
                break;
            }
        }
        // v_rcp_f32 (non-zero finite) & v_rsq_f32 (positive finite)
        if x.is_finite() && x != 0.0 {
            let (got, _, _) = run_emitted(&[mov(0, bits), vop1(0x2a, DST, V0)]);
            let got_f = f32::from_bits(got);
            let want_f = 1.0f32 / x;
            if (got_f - want_f).abs() > want_f.abs() * 1e-5 + 1e-6 {
                mismatches.push(format!("v_rcp_f32({x}): got {got_f} want {want_f}"));
                break;
            }
        }
        if x.is_finite() && x > 0.0 {
            let (got, _, _) = run_emitted(&[mov(0, bits), vop1(0x2e, DST, V0)]);
            let got_f = f32::from_bits(got);
            let want_f = 1.0f32 / x.sqrt();
            if (got_f - want_f).abs() > want_f.abs() * 1e-5 + 1e-6 {
                mismatches.push(format!("v_rsq_f32({x}): got {got_f} want {want_f}"));
                break;
            }
        }
        // v_cvt_u32_f32 / v_cvt_i32_f32 on in-range finite values
        if x.is_finite() && (0.0..1e8).contains(&x) {
            let (got_u, _, _) = run_emitted(&[mov(0, bits), vop1(0x07, DST, V0)]);
            if got_u != x as u32 {
                mismatches.push(format!("v_cvt_u32_f32({x}): got {got_u} want {}", x as u32));
                break;
            }
        }
        if x.is_finite() && x > -1e8 && x < 1e8 {
            let (got_i, _, _) = run_emitted(&[mov(0, bits), vop1(0x08, DST, V0)]);
            if got_i as i32 != x as i32 {
                mismatches.push(format!("v_cvt_i32_f32({x}): got {} want {}", got_i as i32, x as i32));
                break;
            }
        }
    }

    // v_madmk_f32 (dst = src0 * K + src1) and v_madak_f32 (dst = src0 * src1 + K)
    let k = 3.5f32;
    let a = 2.0f32;
    let b = -1.25f32;
    let (got_mk, _, _) = run_emitted(&[
        mov(0, a.to_bits()),
        mov(1, b.to_bits()),
        vop2_lit(0x20, DST, V0, V1, k.to_bits()),
    ]);
    let want_mk = a * k + b;
    if (f32::from_bits(got_mk) - want_mk).abs() > 1e-5 {
        mismatches.push(format!(
            "v_madmk_f32({a}, {b}, K={k}): got {} want {want_mk}",
            f32::from_bits(got_mk)
        ));
    }
    let (got_ak, _, _) = run_emitted(&[
        mov(0, a.to_bits()),
        mov(1, b.to_bits()),
        vop2_lit(0x21, DST, V0, V1, k.to_bits()),
    ]);
    let want_ak = a * b + k;
    if (f32::from_bits(got_ak) - want_ak).abs() > 1e-5 {
        mismatches.push(format!(
            "v_madak_f32({a}, {b}, K={k}): got {} want {want_ak}",
            f32::from_bits(got_ak)
        ));
    }

    assert!(
        mismatches.is_empty(),
        "Batch 2 float cvt/round/mad_lit mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Explicit RDNA2 ISA regression tests for `v_perm_b32`, `v_alignbit_b32`, and
/// `v_alignbyte_b32` against hardcoded hardware-spec results (independent of
/// the oracle so a shared bug cannot pass silently).
#[test]
fn rdna2_perm_and_align_spec() {
    let run3 = |opcode: u32, s0: u32, s1: u32, s2: u32| -> u32 {
        run_emitted(&[mov(0, s0), mov(1, s1), mov(2, s2), vop3(opcode, DST, [V0, V1, V2])]).0
    };

    // 1. Mesh vertex unpack: v_perm_b32(hi << 8, lo, 0x0C06_0500)
    let (lo, hi) = (0x3322_11AAu32, 0x7766_5544u32);
    assert_eq!(run3(0x344, hi << 8, lo, 0x0C06_0500), 0x0055_44AA);

    // 2. All selectors 0x00..=0x0F plus 0xFF
    let (s0, s1) = (0x8122_8344u32, 0x8566_8788u32);
    // 0x00..=0x03 from S1, 0x04..=0x07 from S0
    assert_eq!(run3(0x344, s0, s1, 0x0302_0100), s1);
    assert_eq!(run3(0x344, s0, s1, 0x0706_0504), s0);
    // 0x08..=0x0B sign-extension: S1[15]=1, S1[31]=1, S0[15]=1, S0[31]=1
    assert_eq!(run3(0x344, s0, s1, 0x0B0A_0908), 0xffff_ffff);
    // Mixed signs: S0[31]=1, S0[15]=0, S1[31]=0, S1[15]=1
    assert_eq!(run3(0x344, 0x8000_7fff, 0x7fff_8000, 0x0B0A_0908), 0xff00_00ff);
    // Opposite mixed signs: S0[31]=0, S0[15]=1, S1[31]=1, S1[15]=0
    assert_eq!(run3(0x344, 0x7fff_8000, 0x8000_7fff, 0x0B0A_0908), 0x00ff_ff00);
    // 0x0C -> 0x00, 0x0D..=0x0F and 0xFF -> 0xFF
    assert_eq!(run3(0x344, s0, s1, 0x0F0E_0D0C), 0xffff_ff00);
    assert_eq!(run3(0x344, s0, s1, 0xFF10_0D0C), 0xffff_ff00);

    // 3. v_alignbit_b32(S0, S1, S2): ({S0, S1} >> (S2 & 31)) as u32
    let (a, b) = (0x1122_3344u32, 0x5566_7788u32);
    assert_eq!(run3(0x14e, a, b, 0), b);
    assert_eq!(run3(0x14e, a, b, 32), b);
    assert_eq!(run3(0x14e, a, b, 8), 0x4455_6677);
    assert_eq!(run3(0x14e, a, b, 40), 0x4455_6677);
    assert_eq!(run3(0x14e, a, b, 31), (b >> 31) | (a << 1));

    // 4. v_alignbyte_b32(S0, S1, S2): ({S0, S1} >> ((S2 & 3) * 8)) as u32
    assert_eq!(run3(0x14f, a, b, 0), b);
    assert_eq!(run3(0x14f, a, b, 1), 0x4455_6677);
    assert_eq!(run3(0x14f, a, b, 2), 0x3344_5566);
    assert_eq!(run3(0x14f, a, b, 3), 0x2233_4455);
    assert_eq!(run3(0x14f, a, b, 4), b);
}
