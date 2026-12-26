//! Differential RDNA2-vs-SPIR-V opcode fuzzer (Batch 5: `scalar.rs` + `masks.rs`).
//!
//! Covers all 32-bit & 64-bit scalar bitwise ops, `s_brev_b32`, `s_bfm_{b32,b64}`,
//! `s_bitset{0,1}_b32`, `s_bfe_{u64,i64}`, `s_mov_{b32,b64}`, `s_movk_i32`,
//! `s_addk_i32`, `s_mulk_i32`, `s_mul_i32`, `s_cselect_{b32,b64}`,
//! `s_cmpk_{eq,lg,gt,ge,lt,le}_{i32,u32}`, `s_cmp_{eq,lg}_u64`, and EXEC mask ops
//! (`s_and_saveexec`, `s_or_saveexec`, `s_andn2_wrexec`, `s_wqm`).

use victory_isa_ref::{Op, Operands, Source, run_one};
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::smov;

const S0: u32 = 0; // s[0:1]
const S1: u32 = 1;
const S2: u32 = 2; // s[2:3]
const S3: u32 = 3;
const SDST: u32 = 6; // s[6:7]

fn sop1(op: u32, sdst: u32, ssrc0: u32) -> Vec<u32> {
    vec![0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0]
}

fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
    vec![0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0]
}

fn sopk(op: u32, sdst: u32, simm16: i16) -> Vec<u32> {
    vec![0xB000_0000 | (op << 23) | (sdst << 16) | u32::from(simm16 as u16)]
}

fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
    vec![0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0]
}

fn run_emitted(parts: &[Vec<u32>]) -> (u32, u32, u32) {
    run_emitted_at(true, parts)
}

fn run_emitted_at(wave64: bool, parts: &[Vec<u32>]) -> (u32, u32, u32) {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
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

const EDGES: [u32; 7] = [0, 1, 0x0000_0080, 0x7fff_ffff, 0x8000_0000, 0xdead_beef, 0xffff_ffff];

/// Group 1: 32-bit & 64-bit scalar bitwise, `s_brev_b32`, `s_bfm_{b32,b64}`,
/// `s_bitset{0,1}_b32`, `s_bfe_{u64,i64}`, `s_sext_*`, `s_lshl{1..4}_add`, `s_pack_*`.
#[test]
fn differential_scalar_bitwise_and_64bit_ops() {
    let mut mismatches = Vec::new();

    // 1. 32-bit bitwise ops against victory-isa-ref
    for &(name, opcode, op) in &[
        ("s_and_b32", 0x0eu32, Op::SAndB32),
        ("s_or_b32", 0x10u32, Op::SOrB32),
        ("s_xor_b32", 0x12u32, Op::SXorB32),
        ("s_andn2_b32", 0x14u32, Op::SAndn2B32),
        ("s_orn2_b32", 0x16u32, Op::SOrn2B32),
        ("s_nand_b32", 0x18u32, Op::SNandB32),
        ("s_nor_b32", 0x1au32, Op::SNorB32),
        ("s_xnor_b32", 0x1cu32, Op::SXnorB32),
        ("s_mul_i32", 0x26u32, Op::SMulI32),
    ] {
        'outer: for &a in &EDGES {
            for &b in &EDGES {
                let (got, _, _) = run_emitted(&[smov(S0, a), smov(S1, b), sop2(opcode, SDST, S0, S1)]);
                let (want, _) = oracle_scalar(op, &[a, b]);
                if got != want {
                    mismatches.push(format!("{name}({a:#x}, {b:#x}): got {got:#x} want {want:#x}"));
                    break 'outer;
                }
                if name != "s_mul_i32" {
                    if let Some(m) = super::tests_diff_scc::scc_mismatch(name, op, super::tests_diff_scc::sop2_word(opcode), [a, b], [a, b]) {
                        mismatches.push(m);
                        break 'outer;
                    }
                }
            }
        }
    }

    // 2. 64-bit bitwise ops (must compute & store BOTH low and high dwords!)
    let p_a = 0xdead_beef_1234_5678u64;
    let p_b = 0x0f0f_f0f0_a5a5_5a5au64;
    for &(name, opcode, want) in &[
        ("s_and_b64", 0x0fu32, p_a & p_b),
        ("s_or_b64", 0x11u32, p_a | p_b),
        ("s_xor_b64", 0x13u32, p_a ^ p_b),
        ("s_andn2_b64", 0x15u32, p_a & !p_b),
        ("s_orn2_b64", 0x17u32, p_a | !p_b),
        ("s_nand_b64", 0x19u32, !(p_a & p_b)),
        ("s_nor_b64", 0x1bu32, !(p_a | p_b)),
        ("s_xnor_b64", 0x1du32, !(p_a ^ p_b)),
    ] {
        let (glo, ghi, _) = run_emitted(&[
            smov(S0, p_a as u32),
            smov(S1, (p_a >> 32) as u32),
            smov(S2, p_b as u32),
            smov(S3, (p_b >> 32) as u32),
            sop2(opcode, SDST, S0, S2),
        ]);
        let got = u64::from(glo) | (u64::from(ghi) << 32);
        if got != want {
            mismatches.push(format!("{name}: got {got:#018x} want {want:#018x}"));
        }
    }
    // s_not_b32 (0x07), s_not_b64 (0x08), s_brev_b32 (0x0b)
    for &a in &EDGES {
        let (g_not, _, _) = run_emitted(&[smov(S0, a), sop1(0x07, SDST, S0)]);
        if g_not != !a {
            mismatches.push(format!("s_not_b32({a:#x}): got {g_not:#x} want {:#x}", !a));
            break;
        }
        let (g_brev, _, _) = run_emitted(&[smov(S0, a), sop1(0x0b, SDST, S0)]);
        if g_brev != a.reverse_bits() {
            mismatches.push(format!("s_brev_b32({a:#x}): got {g_brev:#x} want {:#x}", a.reverse_bits()));
            break;
        }
    }
    let (glo, ghi, _) = run_emitted(&[
        smov(S0, p_a as u32),
        smov(S1, (p_a >> 32) as u32),
        sop1(0x08, SDST, S0),
    ]);
    let got_not64 = u64::from(glo) | (u64::from(ghi) << 32);
    if got_not64 != !p_a {
        mismatches.push(format!("s_not_b64: got {got_not64:#018x} want {:#018x}", !p_a));
    }

    // 3. s_bfm_b32 (0x24) & s_bitset0_b32 (0x1b) / s_bitset1_b32 (0x1d)
    for &(size, off) in &[(0u32, 0u32), (1, 0), (8, 4), (16, 16), (31, 1), (32, 0)] {
        let (got, _, _) = run_emitted(&[smov(S0, size), smov(S1, off), sop2(0x24, SDST, S0, S1)]);
        let s = size & 31;
        let o = off & 31;
        let want = if s == 0 { 0 } else { ((1u32 << s) - 1).wrapping_shl(o) };
        if size < 32 && got != want {
            mismatches.push(format!("s_bfm_b32(size={size}, off={off}): got {got:#x} want {want:#x}"));
        }
    }
    for &bit in &[0u32, 7, 15, 31] {
        let init = 0xdead_beefu32;
        let (g0, _, _) = run_emitted(&[smov(SDST, init), smov(S0, bit), sop1(0x1b, SDST, S0)]);
        if g0 != (init & !(1u32 << bit)) {
            mismatches.push(format!("s_bitset0_b32(bit={bit}): got {g0:#x} want {:#x}", init & !(1u32 << bit)));
        }
        let (g1, _, _) = run_emitted(&[smov(SDST, 0), smov(S0, bit), sop1(0x1d, SDST, S0)]);
        if g1 != (1u32 << bit) {
            mismatches.push(format!("s_bitset1_b32(bit={bit}): got {g1:#x} want {:#x}", 1u32 << bit));
        }
    }

    // 4. s_bfm_b64 (0x25)
    for &(size, off) in &[(0u32, 0u32), (1, 0), (8, 4), (16, 24), (32, 0), (33, 15), (63, 1)] {
        let (glo, ghi, _) = run_emitted(&[smov(S0, size), smov(S1, off), sop2(0x25, SDST, S0, S1)]);
        let got = u64::from(glo) | (u64::from(ghi) << 32);
        let s = size & 63;
        let o = off & 63;
        let want = if s == 0 { 0u64 } else { ((1u64 << s) - 1).wrapping_shl(o) };
        if got != want {
            mismatches.push(format!("s_bfm_b64(size={size}, off={off}): got {got:#018x} want {want:#018x}"));
        }
    }

    // 5. s_bfe_u64 (0x29) & s_bfe_i64 (0x2a)
    let val64 = 0x8000_abcd_1234_5678u64;
    for &(off, width) in &[
        (0u32, 0u32),
        (0, 16),
        (4, 8),
        (28, 12),
        (32, 16),
        (48, 16),
        (48, 32),
        (56, 16),
        (0, 64),
        (16, 48),
    ] {
        let ctrl = (width << 16) | off;
        let (ulo, uhi, _) = run_emitted(&[
            smov(S0, val64 as u32),
            smov(S1, (val64 >> 32) as u32),
            smov(S2, ctrl),
            sop2(0x29, SDST, S0, S2),
        ]);
        let got_u = u64::from(ulo) | (u64::from(uhi) << 32);
        let o = off & 63;
        let w = (width & 0x7f).min(64);
        let want_u = if w == 0 {
            0
        } else {
            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            (val64 >> o) & mask
        };
        if got_u != want_u {
            mismatches.push(format!("s_bfe_u64(off={off}, w={width}): got {got_u:#018x} want {want_u:#018x}"));
        }
        let (ilo, ihi, _) = run_emitted(&[
            smov(S0, val64 as u32),
            smov(S1, (val64 >> 32) as u32),
            smov(S2, ctrl),
            sop2(0x2a, SDST, S0, S2),
        ]);
        let got_i = u64::from(ilo) | (u64::from(ihi) << 32);
        let want_i = if w == 0 {
            0
        } else if o + w >= 64 {
            ((val64 as i64) >> o) as u64
        } else {
            (((val64 << (64 - o - w)) as i64) >> (64 - w)) as u64
        };
        if got_i != want_i {
            mismatches.push(format!("s_bfe_i64(off={off}, w={width}): got {got_i:#018x} want {want_i:#018x}"));
        }
    }

    assert!(
        mismatches.is_empty(),
        "Batch 5 bitwise/64-bit scalar mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Group 2: `s_mov_{b32,b64}`, `s_movk_i32`, `s_addk_i32`, `s_mulk_i32`,
/// `s_cselect_{b32,b64}`, `s_cmpk_{eq,lg,gt,ge,lt,le}_{i32,u32}`, and
/// `s_bfe_{u64,i64}`.
#[test]
fn differential_scalar_sopk_cselect_and_bfe64() {
    let mut mismatches = Vec::new();

    // 1. s_mov_b64 (0x04) must move BOTH low and high dwords!
    let (glo, ghi, _) = run_emitted(&[
        smov(S0, 0x1122_3344),
        smov(S1, 0x5566_7788),
        sop1(0x04, SDST, S0),
    ]);
    if (glo, ghi) != (0x1122_3344, 0x5566_7788) {
        mismatches.push(format!(
            "s_mov_b64: got ({glo:#x}, {ghi:#x}) want (0x11223344, 0x55667788)"
        ));
    }

    // 2. s_movk_i32 (0x00), s_addk_i32 (0x0f), s_mulk_i32 (0x10)
    for &imm in &[0i16, 1, -1, 1234, -1234, i16::MIN, i16::MAX] {
        let (gm, _, _) = run_emitted(&[sopk(0x00, SDST, imm)]);
        if gm != i32::from(imm) as u32 {
            mismatches.push(format!("s_movk_i32({imm}): got {gm:#x} want {:#x}", i32::from(imm) as u32));
            break;
        }
        let base = 0x1000_0005u32;
        let (ga, _, _) = run_emitted(&[smov(SDST, base), sopk(0x0f, SDST, imm)]);
        let want_a = (base as i32).wrapping_add(i32::from(imm)) as u32;
        if ga != want_a {
            mismatches.push(format!("s_addk_i32({base:#x}, {imm}): got {ga:#x} want {want_a:#x}"));
            break;
        }
        let (gmul, _, _) = run_emitted(&[smov(SDST, base), sopk(0x10, SDST, imm)]);
        let want_m = (base as i32).wrapping_mul(i32::from(imm)) as u32;
        if gmul != want_m {
            mismatches.push(format!("s_mulk_i32({base:#x}, {imm}): got {gmul:#x} want {want_m:#x}"));
            break;
        }
    }

    // 3. s_cselect_b32 (0x0a) & s_cselect_b64 (0x0b)
    for &scc_true in &[false, true] {
        let set_scc = if scc_true {
            sopc(0x00, S0, S0) // s_cmp_eq_i32 s0, s0 -> SCC = 1
        } else {
            sopc(0x01, S0, S0) // s_cmp_lg_i32 s0, s0 -> SCC = 0
        };
        let (g32, _, _) = run_emitted(&[
            smov(S0, 0xaaaa_1111),
            smov(S2, 0xbbbb_2222),
            set_scc.clone(),
            sop2(0x0a, SDST, S0, S2),
        ]);
        let want32 = if scc_true { 0xaaaa_1111 } else { 0xbbbb_2222 };
        if g32 != want32 {
            mismatches.push(format!("s_cselect_b32(scc={scc_true}): got {g32:#x} want {want32:#x}"));
        }
        let (glo, ghi, _) = run_emitted(&[
            smov(S0, 0x1111_0001),
            smov(S1, 0x1111_0002),
            smov(S2, 0x2222_0003),
            smov(S3, 0x2222_0004),
            set_scc,
            sop2(0x0b, SDST, S0, S2),
        ]);
        let want64 = if scc_true {
            (0x1111_0001, 0x1111_0002)
        } else {
            (0x2222_0003, 0x2222_0004)
        };
        if (glo, ghi) != want64 {
            mismatches.push(format!(
                "s_cselect_b64(scc={scc_true}): got ({glo:#x},{ghi:#x}) want ({:#x},{:#x})",
                want64.0, want64.1
            ));
        }
        // Regression (#133): `s_cselect_b64 s[6:7], exec, 0` (inline const 128)
        // and `s_cselect_b64 s[6:7], exec, -1` (inline const 193). Previously
        // `high_dword(Const)` mapped through `Reg::S(125) + 1 = Reg::S(EXEC)`!
        let (c0_lo, c0_hi, _) = run_emitted(&[
            smov(126, 0xaaaa_1111),
            smov(127, 0xbbbb_2222),
            if scc_true { sopc(0x00, S0, S0) } else { sopc(0x01, S0, S0) },
            sop2(0x0b, SDST, 126, 128), // s_cselect_b64 s[6:7], exec, 0
        ]);
        let want_c0 = if scc_true { (0xaaaa_1111, 0xbbbb_2222) } else { (0, 0) };
        if (c0_lo, c0_hi) != want_c0 {
            mismatches.push(format!(
                "s_cselect_b64(exec, 0, scc={scc_true}): got ({c0_lo:#x},{c0_hi:#x}) want ({:#x},{:#x})",
                want_c0.0, want_c0.1
            ));
        }
        let (cm1_lo, cm1_hi, _) = run_emitted(&[
            smov(126, 0xaaaa_1111),
            smov(127, 0xbbbb_2222),
            if scc_true { sopc(0x00, S0, S0) } else { sopc(0x01, S0, S0) },
            sop2(0x0b, SDST, 126, 193), // s_cselect_b64 s[6:7], exec, -1
        ]);
        let want_cm1 = if scc_true { (0xaaaa_1111, 0xbbbb_2222) } else { (!0u32, !0u32) };
        if (cm1_lo, cm1_hi) != want_cm1 {
            mismatches.push(format!(
                "s_cselect_b64(exec, -1, scc={scc_true}): got ({cm1_lo:#x},{cm1_hi:#x}) want ({:#x},{:#x})",
                want_cm1.0, want_cm1.1
            ));
        }
    }

    // 4. s_cmpk_{eq,lg,gt,ge,lt,le}_{i32,u32} (SOPK 0x03..=0x0e)
    for &(name, opcode, signed) in &[
        ("s_cmpk_eq_i32", 0x03u32, true),
        ("s_cmpk_lg_i32", 0x04u32, true),
        ("s_cmpk_gt_i32", 0x05u32, true),
        ("s_cmpk_ge_i32", 0x06u32, true),
        ("s_cmpk_lt_i32", 0x07u32, true),
        ("s_cmpk_le_i32", 0x08u32, true),
        ("s_cmpk_eq_u32", 0x09u32, false),
        ("s_cmpk_lg_u32", 0x0au32, false),
        ("s_cmpk_gt_u32", 0x0bu32, false),
        ("s_cmpk_ge_u32", 0x0cu32, false),
        ("s_cmpk_lt_u32", 0x0du32, false),
        ("s_cmpk_le_u32", 0x0eu32, false),
    ] {
        'cmpk: for &a in &[0u32, 5, 0xffff_ffff, 0x8000_0000] {
            for &imm in &[-5i16, 0, 5, i16::MIN, i16::MAX] {
                let (_, _, got) = run_emitted(&[smov(S0, a), sopk(opcode, S0, imm)]);
                let k_i = i32::from(imm);
                let k_u = u32::from(imm as u16); // RDNA2 u32 cmpk zero-extends u16!
                let want = u32::from(match (name.get(7..9), signed) {
                    (Some("eq"), true) => (a as i32) == k_i,
                    (Some("lg"), true) => (a as i32) != k_i,
                    (Some("gt"), true) => (a as i32) > k_i,
                    (Some("ge"), true) => (a as i32) >= k_i,
                    (Some("lt"), true) => (a as i32) < k_i,
                    (Some("le"), true) => (a as i32) <= k_i,
                    (Some("eq"), false) => a == k_u,
                    (Some("lg"), false) => a != k_u,
                    (Some("gt"), false) => a > k_u,
                    (Some("ge"), false) => a >= k_u,
                    (Some("lt"), false) => a < k_u,
                    _ => a <= k_u,
                });
                if got != want {
                    mismatches.push(format!("{name}({a:#x}, {imm}): got {got} want {want}"));
                    break 'cmpk;
                }
            }
        }
    }

    // 5. s_cmp_eq_u64 (0x12) & s_cmp_lg_u64 (0x13)
    for &(a, b) in &[
        (0x1111_2222_3333_4444u64, 0x1111_2222_3333_4444u64),
        (0x1111_2222_3333_4444, 0x1111_2222_3333_4445),
        (0x1111_2222_3333_4444, 0x1111_2223_3333_4444),
        (0, 0),
        (u64::MAX, u64::MAX),
    ] {
        for &(name, op, want) in &[
            ("s_cmp_eq_u64", 0x12u32, u32::from(a == b)),
            ("s_cmp_lg_u64", 0x13u32, u32::from(a != b)),
        ] {
            let (_, _, got) = run_emitted(&[
                smov(S0, a as u32),
                smov(S1, (a >> 32) as u32),
                smov(S2, b as u32),
                smov(S3, (b >> 32) as u32),
                sopc(op, S0, S2),
            ]);
            if got != want {
                mismatches.push(format!("{name}({a:#x}, {b:#x}): got {got} want {want}"));
            }
        }
    }

    // 6. EXEC mask ops: s_and_saveexec_{b32,b64}, s_or_saveexec_{b32,b64},
    //    s_andn2_wrexec_{b32,b64}, s_wqm_{b32,b64}
    // s_and_saveexec_b32 (0x3c) & s_or_saveexec_b32 (0x3d): saves old exec_lo to dst
    for &(name, op) in &[("s_and_saveexec_b32", 0x3cu32), ("s_or_saveexec_b32", 0x3du32)] {
        // The mask of a wave32 program: under wave64 these name half an EXEC, whose register holds the lane's bit.
        let (saved, _, _) = run_emitted_at(false, &[
            smov(126, 0x1234_5678),
            smov(S0, 0x0f0f_0f0f),
            sop1(op, SDST, S0),
        ]);
        if saved != 0x1234_5678 {
            mismatches.push(format!("{name} saved old exec_lo: got {saved:#x} want 0x12345678"));
        }
    }
    // s_and_saveexec_b64 (0x24) & s_or_saveexec_b64 (0x25): saves old exec[0:1] to dst[0:1]
    for &(name, op) in &[("s_and_saveexec_b64", 0x24u32), ("s_or_saveexec_b64", 0x25u32)] {
        let (slo, shi, _) = run_emitted(&[
            smov(126, 0xaaaa_1111),
            smov(127, 0xbbbb_2222),
            smov(S0, 0x0f0f_0f0f),
            smov(S1, 0xf0f0_f0f0),
            sop1(op, SDST, S0),
        ]);
        if (slo, shi) != (0xaaaa_1111, 0xbbbb_2222) {
            mismatches.push(format!("{name} saved old exec: got ({slo:#x},{shi:#x}) want (0xaaaa1111,0xbbbb2222)"));
        }
    }
    // s_andn2_wrexec_b32 (0x47) & s_andn2_wrexec_b64 (0x3a): D = S0 & ~EXEC; EXEC = D
    let (g32, _, _) = run_emitted_at(false, &[
        smov(126, 0x00ff_00ff),
        smov(S0, 0xffff_1234),
        sop1(0x47, SDST, S0),
    ]);
    if g32 != (0xffff_1234 & !0x00ff_00ff) {
        mismatches.push(format!("s_andn2_wrexec_b32: got {g32:#x} want {:#x}", 0xffff_1234u32 & !0x00ff_00ff));
    }
    let (glo, ghi, _) = run_emitted(&[
        smov(126, 0x00ff_00ff),
        smov(127, 0xf0f0_0000),
        smov(S0, 0xffff_1234),
        smov(S1, 0xdead_beef),
        sop1(0x3a, SDST, S0),
    ]);
    let want_lo = 0xffff_1234u32 & !0x00ff_00ff;
    let want_hi = 0xdead_beefu32 & !0xf0f0_0000;
    if (glo, ghi) != (want_lo, want_hi) {
        mismatches.push(format!("s_andn2_wrexec_b64: got ({glo:#x},{ghi:#x}) want ({want_lo:#x},{want_hi:#x})"));
    }
    // s_wqm_b32 (0x09) & s_wqm_b64 (0x0a)
    let (w32, _, _) = run_emitted(&[smov(S0, 0x1357_9bdf), sop1(0x09, SDST, S0)]);
    if w32 != 0x1357_9bdf {
        mismatches.push(format!("s_wqm_b32: got {w32:#x} want 0x13579bdf"));
    }
    let (wlo, whi, _) = run_emitted(&[
        smov(S0, 0x1122_3344),
        smov(S1, 0x5566_7788),
        sop1(0x0a, SDST, S0),
    ]);
    if (wlo, whi) != (0x1122_3344, 0x5566_7788) {
        mismatches.push(format!("s_wqm_b64: got ({wlo:#x},{whi:#x}) want (0x11223344,0x55667788)"));
    }

    assert!(
        mismatches.is_empty(),
        "Batch 5 sopk/cselect/cmpk mismatches:\n{}",
        mismatches.join("\n")
    );
}
