//! Differential RDNA2-vs-SPIR-V opcode fuzzer (Batch 4, CPU-only).
//!
//! Group 1: 64-bit shifts (`s_lshl_b64`, `s_lshr_b64`, `s_ashr_i64`,
//! `v_lshlrev_b64`, `v_lshrrev_b64`, `v_ashrrev_i64` across shift 0..=64).
//! Group 2: Scalar SCC carry/borrow (`s_add_u32`+`s_addc_u32`, `s_sub_u32`+`s_subb_u32`,
//! `s_absdiff_i32`, `s_cmp_{eq,lg,gt,ge,lt,le}_{i32,u32}`, `s_cmp_{eq,lg}_u64`).
//! Group 3: Cubemap (`v_cubeid_f32`/`v_cubesc_f32`/`v_cubetc_f32`/`v_cubema_f32`)
//! and 16-bit half-float ops (`v_add_f16`, `v_mul_f16`, `v_fma_f16`, `v_min_f16`, `v_max_f16`).

use victory_isa_ref::{Op, Operands, Source, run_one};
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::{V0, V1, V2, mov, smov, vop2, vop3};

const DST: u32 = 4; // uses v[4:5] for 64-bit vector dst
const S0: u32 = 0; // s[0:1] for 64-bit scalar src0
const S1: u32 = 1;
const S2: u32 = 2; // s[2:3] for 64-bit scalar src1
const S3: u32 = 3;
const SDST: u32 = 6; // s[6:7] for 64-bit scalar dst

fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
    vec![0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0]
}

fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
    vec![0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0]
}

fn run_emitted(parts: &[Vec<u32>]) -> (u32, u32, u32, u32, u32) {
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
        read(Reg::V((DST + 1) as u8)),
        read(Reg::S(SDST as u8)),
        read(Reg::S((SDST + 1) as u8)),
        read(Reg::Scc) & 1,
    )
}

fn oracle_scalar(op: Op, srcs: &[u32]) -> (u32, u32) {
    let src_arr: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    let res = run_one(op, &Operands::with(&src_arr));
    (res.scalar, u32::from(res.scc))
}

/// Group 1: 64-bit scalar & vector shifts across shift counts `0..=64`.
#[test]
fn differential_64bit_shifts() {
    let mut mismatches = Vec::new();
    let pairs: [u64; 6] = [
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0001,
        0x8000_0000_0000_0000,
        0xdead_beef_1234_5678,
        0xffff_ffff_ffff_ffff,
        0x7fff_ffff_8000_0001,
    ];
    let shifts: [u32; 8] = [0, 1, 7, 31, 32, 33, 63, 64];

    // 1. Scalar 64-bit shifts: s_lshl_b64 (0x1f), s_lshr_b64 (0x21), s_ashr_i64 (0x23)
    for &(name, opcode) in &[
        ("s_lshl_b64", 0x1fu32),
        ("s_lshr_b64", 0x21u32),
        ("s_ashr_i64", 0x23u32),
    ] {
        'outer: for &val in &pairs {
            let (lo, hi) = (val as u32, (val >> 32) as u32);
            for &sh in &shifts {
                let (_, _, glo, ghi, _) = run_emitted(&[
                    smov(S0, lo),
                    smov(S1, hi),
                    smov(S2, sh),
                    sop2(opcode, SDST, S0, S2),
                ]);
                let got = u64::from(glo) | (u64::from(ghi) << 32);
                let s = sh & 63;
                let want = match name {
                    "s_lshl_b64" => val << s,
                    "s_lshr_b64" => val >> s,
                    _ => ((val as i64) >> s) as u64,
                };
                if got != want {
                    mismatches.push(format!(
                        "{name}({val:#018x}, sh={sh}): got {got:#018x} want {want:#018x}"
                    ));
                    break 'outer;
                }
            }
        }
    }

    // 2. Vector 64-bit shifts: v_lshlrev_b64 (0x2ff), v_lshrrev_b64 (0x300), v_ashrrev_i64 (0x301)
    //    src0 = shift (v0), src1 = pair (v[1:2])
    for &(name, opcode) in &[
        ("v_lshlrev_b64", 0x2ffu32),
        ("v_lshrrev_b64", 0x300u32),
        ("v_ashrrev_i64", 0x301u32),
    ] {
        'outer: for &val in &pairs {
            let (lo, hi) = (val as u32, (val >> 32) as u32);
            for &sh in &shifts {
                let (glo, ghi, _, _, _) = run_emitted(&[
                    mov(0, sh),
                    mov(1, lo),
                    mov(2, hi),
                    vop3(opcode, DST, [V0, V1, 128]),
                ]);
                let got = u64::from(glo) | (u64::from(ghi) << 32);
                let s = sh & 63;
                let want = match name {
                    "v_lshlrev_b64" => val << s,
                    "v_lshrrev_b64" => val >> s,
                    _ => ((val as i64) >> s) as u64,
                };
                if got != want {
                    mismatches.push(format!(
                        "{name}(sh={sh}, {val:#018x}): got {got:#018x} want {want:#018x}"
                    ));
                    break 'outer;
                }
            }
        }
    }

    assert!(
        mismatches.is_empty(),
        "Batch 4 64-bit shift mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Group 2: Scalar SCC carry/borrow (`s_add_u32`+`s_addc_u32`, `s_sub_u32`+`s_subb_u32`),
/// `s_absdiff_i32`, `s_cmp_*_{i32,u32}`, and `s_cmp_{eq,lg}_u64`.
#[test]
fn differential_scalar_carry_and_cmp() {
    let mut mismatches = Vec::new();
    let edges: [u32; 7] = [0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe, 0xffff_ffff];

    // 1. 64-bit scalar add (`s_add_u32` + `s_addc_u32`) and sub (`s_sub_u32` + `s_subb_u32`)
    for &a_lo in &edges {
        for &b_lo in &edges {
            let a_hi = 0x1234_5678u32;
            let b_hi = 0x8765_4321u32;
            let a64 = u64::from(a_lo) | (u64::from(a_hi) << 32);
            let b64 = u64::from(b_lo) | (u64::from(b_hi) << 32);
            // s_add_u32 (0x00) + s_addc_u32 (0x04)
            let (_, _, glo, ghi, _) = run_emitted(&[
                smov(S0, a_lo),
                smov(S1, a_hi),
                smov(S2, b_lo),
                smov(S3, b_hi),
                sop2(0x00, SDST, S0, S2),
                sop2(0x04, SDST + 1, S1, S3),
            ]);
            let got_add = u64::from(glo) | (u64::from(ghi) << 32);
            let want_add = a64.wrapping_add(b64);
            if got_add != want_add {
                mismatches.push(format!(
                    "s_add_u32+s_addc_u32({a64:#018x}, {b64:#018x}): got {got_add:#018x} want {want_add:#018x}"
                ));
                break;
            }
            // s_sub_u32 (0x01) + s_subb_u32 (0x05)
            let (_, _, glo, ghi, _) = run_emitted(&[
                smov(S0, a_lo),
                smov(S1, a_hi),
                smov(S2, b_lo),
                smov(S3, b_hi),
                sop2(0x01, SDST, S0, S2),
                sop2(0x05, SDST + 1, S1, S3),
            ]);
            let got_sub = u64::from(glo) | (u64::from(ghi) << 32);
            let want_sub = a64.wrapping_sub(b64);
            if got_sub != want_sub {
                mismatches.push(format!(
                    "s_sub_u32+s_subb_u32({a64:#018x}, {b64:#018x}): got {got_sub:#018x} want {want_sub:#018x}"
                ));
                break;
            }
        }
    }
    // 1b. `s_subb_u32` borrow-out regression: check SCC directly when
    // `a == c && scc_in == 1` (must borrow) and `c == 0 && a > 0 && scc_in == 1`
    // (must NOT borrow).
    for &(a, c, scc_in) in &[
        (0u32, 0u32, false),
        (0, 0, true),
        (5, 5, true),
        (5, 0, true),
        (5, 4, true),
        (4, 5, false),
    ] {
        // Seed SCC via `s_sub_u32`: `0 - 1` sets SCC=1, `0 - 0` sets SCC=0.
        let seed_rhs = if scc_in { 1u32 } else { 0u32 };
        let (_, _, got, _, got_scc) = run_emitted(&[
            smov(S0, 0),
            smov(S1, seed_rhs),
            sop2(0x01, SDST + 1, S0, S1), // s_sub_u32 -> sets SCC = scc_in
            smov(S2, a),
            smov(S3, c),
            sop2(0x05, SDST, S2, S3), // s_subb_u32
        ]);
        let (p, b1) = a.overflowing_sub(c);
        let (want, b2) = p.overflowing_sub(u32::from(scc_in));
        let want_scc = u32::from(b1 || b2);
        if got != want || got_scc != want_scc {
            mismatches.push(format!(
                "s_subb_u32({a:#x}, {c:#x}, scc={scc_in}): got ({got:#x}, {got_scc}) want ({want:#x}, {want_scc})"
            ));
        }
    }

    // 2. s_absdiff_i32 (0x2c)
    'abs_outer: for &a in &edges {
        for &b in &edges {
            let (_, _, got, _, _) = run_emitted(&[smov(S0, a), smov(S1, b), sop2(0x2c, SDST, S0, S1)]);
            let (want, _) = oracle_scalar(Op::SAbsdiffI32, &[a, b]);
            if got != want {
                mismatches.push(format!("s_absdiff_i32({a:#x}, {b:#x}): got {got:#x} want {want:#x}"));
                break 'abs_outer;
            }
            if let Some(m) = super::tests_diff_scc::scc_mismatch("s_absdiff_i32", Op::SAbsdiffI32, super::tests_diff_scc::sop2_word(0x2c), [a, b], [a, b]) {
                mismatches.push(m);
                break 'abs_outer;
            }
        }
    }

    // 3. s_cmp_{eq,lg,gt,ge,lt,le}_{i32,u32}
    for &(name, opcode, op) in &[
        ("s_cmp_eq_i32", 0x00u32, Op::SCmpEqI32),
        ("s_cmp_lg_i32", 0x01u32, Op::SCmpLgI32),
        ("s_cmp_gt_i32", 0x02u32, Op::SCmpGtI32),
        ("s_cmp_ge_i32", 0x03u32, Op::SCmpGeI32),
        ("s_cmp_lt_i32", 0x04u32, Op::SCmpLtI32),
        ("s_cmp_le_i32", 0x05u32, Op::SCmpLeI32),
        ("s_cmp_eq_u32", 0x06u32, Op::SCmpEqU32),
        ("s_cmp_lg_u32", 0x07u32, Op::SCmpLgU32),
        ("s_cmp_gt_u32", 0x08u32, Op::SCmpGtU32),
        ("s_cmp_ge_u32", 0x09u32, Op::SCmpGeU32),
        ("s_cmp_lt_u32", 0x0au32, Op::SCmpLtU32),
        ("s_cmp_le_u32", 0x0bu32, Op::SCmpLeU32),
    ] {
        'cmp_outer: for &a in &edges {
            for &b in &edges {
                let (_, _, _, _, got_scc) = run_emitted(&[smov(S0, a), smov(S1, b), sopc(opcode, S0, S1)]);
                let (_, want_scc) = oracle_scalar(op, &[a, b]);
                if got_scc != want_scc {
                    mismatches.push(format!("{name}({a:#x}, {b:#x}): got {got_scc} want {want_scc}"));
                    break 'cmp_outer;
                }
            }
        }
    }

    // 4. s_cmp_eq_u64 (0x12) & s_cmp_lg_u64 (0x13)
    for &(a_lo, a_hi, b_lo, b_hi) in &[
        (0u32, 0u32, 0u32, 0u32),
        (1, 0, 1, 1),
        (0, 1, 1, 1),
        (0xdead_beef, 0x1234_5678, 0xdead_beef, 0x1234_5678),
    ] {
        let eq = u32::from(a_lo == b_lo && a_hi == b_hi);
        let (_, _, _, _, g_eq) = run_emitted(&[
            smov(S0, a_lo),
            smov(S1, a_hi),
            smov(S2, b_lo),
            smov(S3, b_hi),
            sopc(0x12, S0, S2),
        ]);
        if g_eq != eq {
            mismatches.push(format!("s_cmp_eq_u64: got {g_eq} want {eq}"));
        }
        let (_, _, _, _, g_lg) = run_emitted(&[
            smov(S0, a_lo),
            smov(S1, a_hi),
            smov(S2, b_lo),
            smov(S3, b_hi),
            sopc(0x13, S0, S2),
        ]);
        if g_lg != (1 - eq) {
            mismatches.push(format!("s_cmp_lg_u64: got {g_lg} want {}", 1 - eq));
        }
    }

    assert!(
        mismatches.is_empty(),
        "Batch 4 scalar carry/cmp mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Group 3: Cubemap (`v_cubeid`/`sc`/`tc`/`ma_f32`) and half-float
/// (`v_add_f16`, `v_mul_f16`, `v_fma_f16`, `v_min_f16`, `v_max_f16`).
#[test]
fn differential_cubemap_and_f16_ops() {
    let mut mismatches = Vec::new();
    // 1. Cubemap directions: +X(0), -X(1), +Y(2), -Y(3), +Z(4), -Z(5)
    //    RDNA2 `v_cubema_f32` returns `2.0 * major_axis` (preserving sign).
    for &(x, y, z, want_id, want_ma) in &[
        (3.0f32, 1.0f32, -2.0f32, 0.0f32, 6.0f32),
        (-3.0, 1.0, -2.0, 1.0, -6.0),
        (1.0, 4.0, -2.0, 2.0, 8.0),
        (1.0, -4.0, -2.0, 3.0, -8.0),
        (1.0, 2.0, 5.0, 4.0, 10.0),
        (1.0, 2.0, -5.0, 5.0, -10.0),
    ] {
        let (gid, _, _, _, _) = run_emitted(&[
            mov(0, x.to_bits()),
            mov(1, y.to_bits()),
            mov(2, z.to_bits()),
            vop3(0x144, DST, [V0, V1, V2]),
        ]);
        let (gma, _, _, _, _) = run_emitted(&[
            mov(0, x.to_bits()),
            mov(1, y.to_bits()),
            mov(2, z.to_bits()),
            vop3(0x147, DST, [V0, V1, V2]),
        ]);
        if f32::from_bits(gid) != want_id {
            mismatches.push(format!("v_cubeid_f32({x},{y},{z}): got {} want {want_id}", f32::from_bits(gid)));
        }
        if f32::from_bits(gma) != want_ma {
            mismatches.push(format!("v_cubema_f32({x},{y},{z}): got {} want {want_ma}", f32::from_bits(gma)));
        }
    }

    // 2. Half-float ops: v_add_f16 (0x32), v_mul_f16 (0x35), v_max_f16 (0x39),
    //    v_min_f16 (0x3a), v_fma_f16 (0x34b).
    //    f16 encodings: 1.5 = 0x3e00, 2.0 = 0x4000, -0.5 = 0xb800, 3.5 = 0x4300, 3.0 = 0x4200, 2.5 = 0x4100
    let (h15, h20, hm05) = (0x3e00u32, 0x4000u32, 0xb800u32);
    let (g_add, _, _, _, _) = run_emitted(&[mov(0, h15), mov(1, h20), vop2(0x32, DST, V0, V1)]);
    if (g_add & 0xffff) != 0x4300 {
        mismatches.push(format!("v_add_f16(1.5, 2.0): got {g_add:#x} want 0x4300"));
    }
    let (g_mul, _, _, _, _) = run_emitted(&[mov(0, h15), mov(1, h20), vop2(0x35, DST, V0, V1)]);
    if (g_mul & 0xffff) != 0x4200 {
        mismatches.push(format!("v_mul_f16(1.5, 2.0): got {g_mul:#x} want 0x4200"));
    }
    let (g_max, _, _, _, _) = run_emitted(&[mov(0, h15), mov(1, h20), vop2(0x39, DST, V0, V1)]);
    if (g_max & 0xffff) != h20 {
        mismatches.push(format!("v_max_f16(1.5, 2.0): got {g_max:#x} want {h20:#x}"));
    }
    let (g_min, _, _, _, _) = run_emitted(&[mov(0, h15), mov(1, h20), vop2(0x3a, DST, V0, V1)]);
    if (g_min & 0xffff) != h15 {
        mismatches.push(format!("v_min_f16(1.5, 2.0): got {g_min:#x} want {h15:#x}"));
    }
    let (g_fma, _, _, _, _) = run_emitted(&[
        mov(0, h15),
        mov(1, h20),
        mov(2, hm05),
        vop3(0x34b, DST, [V0, V1, V2]),
    ]);
    if (g_fma & 0xffff) != 0x4100 {
        mismatches.push(format!("v_fma_f16(1.5, 2.0, -0.5): got {g_fma:#x} want 0x4100"));
    }

    assert!(
        mismatches.is_empty(),
        "Batch 4 cubemap/f16 mismatches:\n{}",
        mismatches.join("\n")
    );
}
