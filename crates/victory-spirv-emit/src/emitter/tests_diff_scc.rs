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
    let (lo, _, scc) = run_all(parts);
    (lo, scc)
}

/// As [`run`], with the pair's high dword (s7) too.
fn run_all(parts: &[Vec<u32>]) -> (u32, u32, u32) {
    let mut code: Vec<u32> = parts.iter().flatten().copied().collect();
    code.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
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
            Some(Val::Float(v)) => v.to_bits(),
            Some(Val::Bool(b)) => u32::from(*b),
            other => panic!("{reg:?} holds {other:?}"),
        }
    };
    (read(Reg::S(SDST as u8)), read(Reg::S(SDST as u8 + 1)), read(Reg::Scc) & 1)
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
    for &(name, opcode, op) in &[
        ("s_not_b32", 0x07u32, Op::SNotB32),
        ("s_abs_i32", 0x34, Op::SAbsI32),
        ("s_bcnt1_i32_b32", 0x0f, Op::SBcnt1I32B32),
    ] {
        for &a in &EDGES {
            let (want, want_scc) = oracle(op, &[a]);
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
            let res = victory_isa_ref::run_one(
                Op::SAddkI32,
                &Operands::with(&[Source::of(a)]).literal(imm),
            );
            let (sum, want) = (res.scalar as i32, u32::from(res.scc));
            let (got, scc) = run(&[
                smov(SDST, a),
                vec![preset_scc(1 - want)],
                vec![sopk(imm)],
            ]);
            assert_eq!((got, scc), (sum as u32, want), "s_addk_i32({a:#x}, {imm:#x})");
        }
    }
}

/// Shared by the older scalar fuzzers, which compared only the result: runs
/// the SOP2 `word` on `srcs` with SCC preset to the wrong answer and returns
/// a message when the result or SCC differs from the oracle's (`oracle_srcs`
/// are the operands as the ISA reads them, e.g. a shift count masked to 5 bits).
pub(super) fn scc_mismatch(
    name: &str,
    op: Op,
    word: u32,
    srcs: [u32; 2],
    oracle_srcs: [u32; 2],
) -> Option<String> {
    let (want, want_scc) = oracle(op, &oracle_srcs);
    let (got, got_scc) = run(&[
        smov(S0, srcs[0]),
        smov(S1, srcs[1]),
        vec![preset_scc(1 - want_scc)],
        vec![word],
    ]);
    ((got, got_scc) != (want, want_scc)).then(|| {
        format!(
            "{name}({:#x}, {:#x}): got {got:#x} scc {got_scc}, want {want:#x} scc {want_scc}",
            srcs[0], srcs[1]
        )
    })
}

pub(super) fn sop2_word(op: u32) -> u32 {
    sop2(op, SDST, S0, S1)
}

fn pair_mov(lo_reg: u32, value: u64) -> Vec<Vec<u32>> {
    vec![smov(lo_reg, value as u32), smov(lo_reg + 1, (value >> 32) as u32)]
}

/// The 64-bit scalar bitwise ops and shifts: result (both dwords) and SCC
/// (`D != 0` over all 64 bits) against the oracle, SCC preset to the wrong
/// answer.
#[test]
fn differential_scalar_b64_scc_and_high_dword() {
    use victory_isa_ref::run_one as run_ref;
    let values: [u64; 6] = [
        0,
        1,
        0x8000_0000_0000_0000,
        0x0000_0001_0000_0000,
        0xdead_beef_1234_5678,
        0xffff_ffff_ffff_ffff,
    ];
    let mut bad = Vec::new();
    for &(name, opcode, op) in &[
        ("s_and_b64", 0x0fu32, Op::SAndB64),
        ("s_or_b64", 0x11, Op::SOrB64),
        ("s_xor_b64", 0x13, Op::SXorB64),
        ("s_andn2_b64", 0x15, Op::SAndn2B64),
        ("s_orn2_b64", 0x17, Op::SOrn2B64),
        ("s_nand_b64", 0x19, Op::SNandB64),
        ("s_nor_b64", 0x1b, Op::SNorB64),
        ("s_xnor_b64", 0x1d, Op::SXnorB64),
        ("s_lshl_b64", 0x1f, Op::SLshlB64),
        ("s_lshr_b64", 0x21, Op::SLshrB64),
        ("s_ashr_i64", 0x23, Op::SAshrI64),
    ] {
        let shift = name.contains("sh");
        'cases: for &a in &values {
            for &c in &values {
                let c = if shift { c & 0x7f } else { c };
                let res = run_ref(op, &Operands::with(&[Source::pair(a), Source::pair(c)]));
                let (want_lo, want_hi, want_scc) =
                    (res.pair as u32, (res.pair >> 32) as u32, u32::from(res.scc));
                let mut parts = pair_mov(0, a);
                parts.extend(if shift { vec![smov(2, c as u32)] } else { pair_mov(2, c) });
                parts.push(vec![preset_scc(1 - want_scc)]);
                parts.push(vec![sop2(opcode, SDST, S0, 2)]);
                let got = run_all(&parts);
                if got != (want_lo, want_hi, want_scc) {
                    bad.push(format!(
                        "{name}({a:#x}, {c:#x}): got {got:x?}, want {:x?}",
                        (want_lo, want_hi, want_scc)
                    ));
                    break 'cases;
                }
            }
        }
    }
    for &a in &values {
        let res = run_ref(Op::SNotB64, &Operands::with(&[Source::pair(a)]));
        let want = (res.pair as u32, (res.pair >> 32) as u32, u32::from(res.scc));
        let mut parts = pair_mov(0, a);
        parts.push(vec![preset_scc(1 - want.2)]);
        parts.push(vec![sop1(0x08, SDST, S0)]);
        let got = run_all(&parts);
        if got != want {
            bad.push(format!("s_not_b64({a:#x}): got {got:x?}, want {want:x?}"));
        }
    }
    assert!(bad.is_empty(), "b64 mismatches:\n{}", bad.join("\n"));
}
