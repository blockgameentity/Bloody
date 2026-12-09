//! Differential: the SCC bit the scalar ALU writes, against `victory-isa-ref`.
//!
//! The older scalar fuzzers compared the result and threw the oracle's SCC
//! away, so the emitter's missing SCC write for bitwise, shift, min/max and
//! signed add/sub went unseen (`scalar_scc.rs`). Each case sets SCC to the
//! opposite of what the oracle expects first, so a missing write fails.

use victory_isa_ref::{Op, Operands, Source, run_one};
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::smov;

const S0: u32 = 0;
const S1: u32 = 1;
const SDST: u32 = 6;

const EDGES: [u32; 8] =
    [0, 1, 2, 0x0000_0080, 0x7fff_ffff, 0x8000_0000, 0xdead_beef, 0xffff_ffff];

fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

/// `s_cmp_eq_u32 0, 0` (SCC = 1) or `s_cmp_lg_u32 0, 0` (SCC = 0).
fn preset_scc(bit: u32) -> u32 {
    if bit == 1 { 0xBF06_8080 } else { 0xBF07_8080 }
}

/// Runs `words` (then `s_endpgm`) and returns (s6, SCC).
fn run(parts: &[Vec<u32>]) -> (u32, u32) {
    let mut code: Vec<u32> = parts.iter().flatten().copied().collect();
    code.push(0xBF81_0000);
    let program = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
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
            Some(Val::Bool(b)) => u32::from(*b),
            other => panic!("{reg:?} holds {other:?}"),
        }
    };
    (read(Reg::S(SDST as u8)), read(Reg::Scc) & 1)
}

fn oracle(op: Op, srcs: &[u32]) -> (u32, u32) {
    let src: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    let res = run_one(op, &Operands::with(&src));
    (res.scalar, u32::from(res.scc))
}

#[test]
fn differential_scalar_scc_sop2() {
    let mut bad = Vec::new();
    for &(name, opcode, op) in &[
        ("s_add_i32", 0x02u32, Op::SAddI32),
        ("s_sub_i32", 0x03, Op::SSubI32),
        ("s_min_i32", 0x06, Op::SMinI32),
        ("s_min_u32", 0x07, Op::SMinU32),
        ("s_max_i32", 0x08, Op::SMaxI32),
        ("s_max_u32", 0x09, Op::SMaxU32),
        ("s_and_b32", 0x0e, Op::SAndB32),
        ("s_or_b32", 0x10, Op::SOrB32),
        ("s_xor_b32", 0x12, Op::SXorB32),
        ("s_andn2_b32", 0x14, Op::SAndn2B32),
        ("s_orn2_b32", 0x16, Op::SOrn2B32),
        ("s_nand_b32", 0x18, Op::SNandB32),
        ("s_nor_b32", 0x1a, Op::SNorB32),
        ("s_xnor_b32", 0x1c, Op::SXnorB32),
        ("s_lshl_b32", 0x1e, Op::SLshlB32),
        ("s_lshr_b32", 0x20, Op::SLshrB32),
        ("s_ashr_i32", 0x22, Op::SAshrI32),
        ("s_bfe_u32", 0x27, Op::SBfeU32),
        ("s_bfe_i32", 0x28, Op::SBfeI32),
        ("s_absdiff_i32", 0x2c, Op::SAbsdiffI32),
    ] {
        'pairs: for &a in &EDGES {
            for &c in &EDGES {
                let (want, want_scc) = oracle(op, &[a, c]);
                let (got, got_scc) = run(&[
                    smov(S0, a),
                    smov(S1, c),
                    vec![preset_scc(1 - want_scc)],
                    vec![sop2(opcode, SDST, S0, S1)],
                ]);
                if (got, got_scc) != (want, want_scc) {
                    bad.push(format!(
                        "{name}({a:#x}, {c:#x}): got {got:#x} scc {got_scc}, want {want:#x} scc {want_scc}"
                    ));
                    break 'pairs;
                }
            }
        }
    }
    assert!(bad.is_empty(), "SCC mismatches:\n{}", bad.join("\n"));
}

#[test]
fn differential_scalar_scc_sop1() {
    let mut bad = Vec::new();
    // The oracle has no s_abs / s_bcnt: their results by the ISA text,
    // SCC = result != 0 for all four.
    let not = |a: u32| !a;
    let abs = |a: u32| (a as i32).unsigned_abs();
    let bcnt1 = |a: u32| a.count_ones();
    for &(name, opcode, f) in &[
        ("s_not_b32", 0x07u32, &not as &dyn Fn(u32) -> u32),
        ("s_abs_i32", 0x34, &abs),
        ("s_bcnt1_i32_b32", 0x0f, &bcnt1),
    ] {
        for &a in &EDGES {
            let want = f(a);
            let want_scc = u32::from(want != 0);
            let (got, got_scc) =
                run(&[smov(S0, a), vec![preset_scc(1 - want_scc)], vec![sop1(opcode, SDST, S0)]]);
            if (got, got_scc) != (want, want_scc) {
                bad.push(format!(
                    "{name}({a:#x}): got {got:#x} scc {got_scc}, want {want:#x} scc {want_scc}"
                ));
                break;
            }
        }
    }
    assert!(bad.is_empty(), "SCC mismatches:\n{}", bad.join("\n"));
}

/// `s_addk_i32`: SCC = signed overflow of `D + sext(imm16)` (SOPK; the
/// oracle has no SOPK, so the ISA text decides).
#[test]
fn s_addk_i32_writes_scc_overflow() {
    let sopk = |imm: u32| 0xB000_0000 | 0x0f << 23 | SDST << 16 | imm;
    for &a in &EDGES {
        for &imm in &[0u32, 1, 0x7fff, 0x8000, 0xffff, 0x1234] {
            let k = i32::from(imm as u16 as i16);
            let (sum, overflow) = (a as i32).overflowing_add(k);
            let want = u32::from(overflow);
            let (got, scc) = run(&[
                smov(SDST, a),
                vec![preset_scc(1 - want)],
                vec![sopk(imm)],
            ]);
            assert_eq!((got, scc), (sum as u32, want), "s_addk_i32({a:#x}, {imm:#x})");
        }
    }
}
