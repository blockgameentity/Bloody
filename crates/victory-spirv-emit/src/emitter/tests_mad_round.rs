//! `VICTORY_MAD_UNFUSED` (`mad_unfused.rs`) and `VICTORY_MODE_ROUND` (`round16.rs`), on the interpreter
//! against the project's reference (`victory-isa-ref`). Both were found in vodka (GPL-3.0).
use victory_isa_ref::{Op, Operands, Source, run_one};
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::{V0, V1, V2, mov, vop3};

const DST: u32 = 3;

fn vop1(op: u32, vdst: u32, src0: u32) -> Vec<u32> {
    vec![0x7E00_0000 | (vdst << 17) | (op << 9) | src0]
}

/// `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), value`: the f16/f64 rounding field.
fn set_round16(value: u32) -> Vec<u32> {
    vec![0xBA80_0881, value]
}

fn run_with(vars: &[(&str, &str)], parts: &[Vec<u32>]) -> u32 {
    let saved: Vec<_> = vars.iter().map(|(k, _)| (*k, std::env::var_os(k))).collect();
    for (k, v) in vars {
        // SAFETY: the emitter reads these; tests that set them translate through here.
        unsafe { std::env::set_var(k, v) };
    }
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) = crate::driver::translate_with_registers(&program).expect("it translates");
    let outcome = sim::run(&module);
    for (k, v) in saved {
        // SAFETY: as above.
        unsafe {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }
    let id = registers.iter().find(|(r, _)| *r == Reg::V(DST as u8)).map(|(_, id)| *id).expect("dst register");
    match outcome.vars.get(&id) {
        Some(Val::Int(v)) => *v,
        Some(Val::Float(v)) => v.to_bits(),
        other => panic!("v{DST} holds {other:?}"),
    }
}

fn oracle(op: Op, srcs: &[u32]) -> u32 {
    let s: Vec<Source> = srcs.iter().map(|&w| Source::of(w)).collect();
    run_one(op, &Operands::with(&s)).vector[0]
}

/// `a = 1 + 2^-12`: `a * a = 1 + 2^-11 + 2^-24`, which one rounding takes to `1 + 2^-11` (a tie to even)
/// and the fused form keeps. `d = -(1 + 2^-11)` then gives 0 unfused and `2^-24` fused.
const A: u32 = 0x3F80_0800;
const D: u32 = 0xBF80_1000;

fn mad(op: u32, vars: &[(&str, &str)]) -> u32 {
    run_with(vars, &[mov(0, A), mov(1, A), mov(2, D), vop3(op, DST, [V0, V1, V2])])
}

#[test]
fn v_mad_f32_rounds_the_product_on_its_own() {
    let want = oracle(Op::VMadF32, &[A, A, D]);
    assert_eq!(want, 0, "the reference's MAD is two roundings");
    assert_eq!(mad(0x141, &[]), want, "default: unfused");
    assert_eq!(mad(0x141, &[("VICTORY_MAD_UNFUSED", "1")]), want);
    // The old reading: one rounding.
    assert_eq!(mad(0x141, &[("VICTORY_MAD_UNFUSED", "0")]), 0x3380_0000, "2^-24");
}

#[test]
fn v_fma_f32_stays_fused() {
    let want = oracle(Op::VFmaF32, &[A, A, D]);
    assert_eq!(want, 0x3380_0000);
    assert_eq!(mad(0x14b, &[]), want);
    assert_eq!(mad(0x14b, &[("VICTORY_MAD_UNFUSED", "0")]), want);
}

#[test]
fn mad_on_exact_products_is_unchanged() {
    for op in [0x141, 0x14b] {
        let r = run_with(&[], &[mov(0, 1.5f32.to_bits()), mov(1, 2.0f32.to_bits()), mov(2, (-0.5f32).to_bits()), vop3(op, DST, [V0, V1, V2])]);
        assert_eq!(f32::from_bits(r), 2.5);
    }
}

/// `1 + 3 * 2^-12`: three quarters of a half-precision ulp above 1.0.
const ABOVE: u32 = 0x3F80_1800;

fn cvt_f16(vars: &[(&str, &str)], toward_zero: bool) -> u32 {
    let mut parts = vec![mov(0, ABOVE)];
    if toward_zero {
        parts.push(set_round16(3));
    }
    parts.push(vop1(0x0a, DST, V0));
    run_with(vars, &parts) & 0xFFFF
}

#[test]
fn the_round_mode_a_program_sets_rounds_its_halves_toward_zero() {
    assert_eq!(cvt_f16(&[], false), 0x3C01, "nearest even without a MODE write");
    assert_eq!(cvt_f16(&[], true), 0x3C00, "toward zero after s_setreg MODE[3:2] = 3");
    assert_eq!(cvt_f16(&[("VICTORY_MODE_ROUND", "0")], true), 0x3C01, "old: always nearest even");
}

#[test]
fn rounding_toward_zero_follows_the_sign_and_the_restore() {
    // -(1 + 3 * 2^-12) toward zero is -1.0 (0xBC00), not -1.00098 (0xBC01).
    let neg = ABOVE | 0x8000_0000;
    let r = run_with(&[], &[mov(0, neg), set_round16(3), vop1(0x0a, DST, V0)]) & 0xFFFF;
    assert_eq!(r, 0xBC00);
    // Back to 0: nearest even again.
    let r = run_with(&[], &[mov(0, ABOVE), set_round16(3), set_round16(0), vop1(0x0a, DST, V0)]) & 0xFFFF;
    assert_eq!(r, 0x3C01);
    // An exact half and an overflow: toward zero never rounds a finite value to infinity.
    let r = run_with(&[], &[mov(0, 1.0e6f32.to_bits()), set_round16(3), vop1(0x0a, DST, V0)]) & 0xFFFF;
    assert_eq!(r, 0x7BFF, "the largest half, not +inf");
}

#[test]
fn v_mad_legacy_f32_is_unfused_too() {
    assert_eq!(mad(0x140, &[]), 0);
    assert_eq!(mad(0x140, &[("VICTORY_MAD_UNFUSED", "0")]), 0x3380_0000);
    // The DX9 rule stays: a zero factor makes the product +0 whatever the other is (inf here).
    let r = run_with(&[], &[mov(0, 0), mov(1, 0x7F80_0000), mov(2, 0x4040_0000), vop3(0x140, DST, [V0, V1, V2])]);
    assert_eq!(f32::from_bits(r), 3.0);
}

