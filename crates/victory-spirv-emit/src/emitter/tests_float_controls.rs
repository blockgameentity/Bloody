//! The program's `FLOAT_MODE` as SPIR-V denormal execution modes
//! (`victory_shader::float_mode`, `crate::float_controls`).
//!
//! A D3D12 program (`0xc0`: `f32` denormals flushed) translated for a device
//! that offers `shaderDenormFlushToZeroFloat32` declares `DenormFlushToZero 32`,
//! validates, computes the console's flushed result in the simulator and drops
//! the per-operand `|x| < 2^-126` of the legacy multiply; for a device that
//! offers nothing (the RTX 4090) the module is today's, word for word.

use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_isa_ref::op::Op;
use victory_isa_ref::run::{Operands, Source, run_one};
use victory_shader::float_mode::{self, FloatMode, support};
use victory_shader::ir::Reg;
use victory_spirv::ops::{Capability, ExecutionMode};

use super::sim::{self, Val};
use super::tests_audit_writes::program;
use super::tests_valu::{mov, vop2, vop3};

const DST: u32 = 3;
const NVIDIA: u32 = support::STATED | support::PRESERVE16 | support::INDEPENDENT_ALL;
/// `OpExecutionMode` and `OpCapability`.
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
/// `OpExtInst` and GLSL.std.450 `FAbs`.
const OP_EXT_INST: u32 = 12;
const GLSL_FABS: u32 = 4;

/// `v3 = v_mul_legacy_f32(a + 0.0, c + 0.0)` (the adds hide the values from `finite`).
fn legacy_mul(a: u32, c: u32) -> Vec<u32> {
    let mut code: Vec<u32> = [mov(4, a), mov(5, c), mov(9, 0), vop2(0x03, 6, 260, 265), vop2(0x03, 7, 261, 265)]
        .concat();
    code.extend(vop3(0x107, DST, [262, 263, 0]));
    code.push(0xBF81_0000);
    code
}

/// The module and `v3` after running it, translated for a device with `bits`.
fn translate(code: &[u32], bits: u32) -> (Vec<u32>, u32) {
    let mut p = program(code);
    p.float_mode = Some(FloatMode::D3D);
    let (module, regs) = float_mode::with_float_controls(bits, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(&p)))
            .expect("no panic")
            .expect("it translates")
    });
    assert!(crate::validate::validate(&module).reason().is_none(), "the module validates");
    let outcome = sim::run(&module);
    let id = regs.iter().find(|(r, _)| *r == Reg::V(DST as u8)).map(|(_, id)| *id).expect("v3 written");
    let v3 = match outcome.vars.get(&id) {
        Some(Val::Int(v)) => *v,
        Some(Val::Float(v)) => v.to_bits(),
        other => panic!("v3 holds {other:?}"),
    };
    let words = module.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
    (words, v3)
}

/// Every instruction of `words` past the header, as (opcode, operands).
fn instructions(words: &[u32]) -> Vec<(u32, &[u32])> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        out.push((words[at] & 0xffff, &words[at + 1..at + count.max(1)]));
        at += count.max(1);
    }
    out
}

fn declares_ftz32(words: &[u32]) -> bool {
    let modes = instructions(words);
    let mode = modes.iter().any(|&(op, rest)| {
        op == OP_EXECUTION_MODE && rest.get(1) == Some(&(ExecutionMode::DenormFlushToZero as u32)) && rest.get(2) == Some(&32)
    });
    let cap = modes.iter().any(|&(op, rest)| op == OP_CAPABILITY && rest == [Capability::DenormFlushToZero as u32]);
    mode && cap
}

fn fabs_count(words: &[u32]) -> usize {
    instructions(words).iter().filter(|&&(op, rest)| op == OP_EXT_INST && rest.get(3) == Some(&GLSL_FABS)).count()
}

/// The console's answer: the reference under the program's mode.
fn console(a: u32, c: u32) -> u32 {
    let srcs = [Source::of(a), Source::of(c)];
    run_one(Op::VMulLegacyF32, &Operands::with(&srcs).denorm32(FloatMode::D3D.0 >> 4 & 3)).vector[0]
}

#[test]
fn a_flushing_device_gets_the_mode_and_the_console_s_result() {
    // 2^-126 * 0.5 is a denormal the console flushes to +0.
    let (min, half) = (f32::MIN_POSITIVE.to_bits(), 0.5f32.to_bits());
    let (radv, got) = translate(&legacy_mul(min, half), support::RADV_LIKE);
    assert!(declares_ftz32(&radv));
    assert_eq!(got, console(min, half));
    assert_eq!(got, 0);
    // The 4090 offers no 32-bit mode: today's module, and today's (unflushed) result.
    let (nv, got) = translate(&legacy_mul(min, half), NVIDIA);
    assert!(!declares_ftz32(&nv));
    assert_eq!(got, 0x0040_0000);
    let (none, _) = translate(&legacy_mul(min, half), 0);
    assert_eq!(nv, none, "a device with nothing to declare gets the unchanged module");
}

#[test]
fn a_denormal_operand_is_a_legacy_zero_under_the_mode() {
    // 2^-127 * +inf: the console reads the denormal as zero, and 0 * inf is +0 (DX9 rule).
    let (den, inf) = (0x0040_0000, f32::INFINITY.to_bits());
    for (a, c) in [(den, inf), (inf, den), (0x8040_0000, inf)] {
        let (_, got) = translate(&legacy_mul(a, c), support::RADV_LIKE);
        assert_eq!(got, console(a, c), "{a:#x} * {c:#x}");
    }
}

#[test]
fn the_mode_drops_the_magnitude_test_of_each_legacy_operand() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    super::switch::off_in_this_test("VICTORY_LEGACY_MUL_FINITE");
    let code = legacy_mul(0x3f80_0000, 0x4000_0000);
    let (radv, _) = translate(&code, support::RADV_LIKE);
    let (nv, _) = translate(&code, NVIDIA);
    assert_eq!(fabs_count(&nv) - fabs_count(&radv), 2, "one FAbs per operand");
    assert!(radv.len() < nv.len() + 16, "the mode costs no more than its declarations");
}

/// A device offering `shaderSignedZeroInfNanPreserveFloat32` (the RTX 4090 does) gets the mode and its
/// capability, and the module validates; one that does not gets neither.
#[test]
fn a_device_that_keeps_nan_and_inf_declares_it() {
    let declares = |words: &[u32]| {
        let all = instructions(words);
        let mode = all.iter().any(|&(op, rest)| {
            op == OP_EXECUTION_MODE
                && rest.get(1) == Some(&(ExecutionMode::SignedZeroInfNanPreserve as u32))
                && rest.get(2) == Some(&32)
        });
        let cap = all.iter().any(|&(op, rest)| op == OP_CAPABILITY && rest == [Capability::SignedZeroInfNanPreserve as u32]);
        mode && cap
    };
    let code = legacy_mul(1.0f32.to_bits(), 2.0f32.to_bits());
    let (with, got) = translate(&code, NVIDIA | support::INFNAN32);
    assert!(declares(&with));
    assert_eq!(got, 2.0f32.to_bits());
    let (without, _) = translate(&code, NVIDIA);
    assert!(!declares(&without));
}

#[test]
fn a_nonzero_factor_needs_only_the_other_zero_test_and_a_finite_one_none() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    super::switch::off_in_this_test("VICTORY_LEGACY_MUL_FINITE");
    for k in [1.0f32.to_bits(), f32::INFINITY.to_bits(), f32::NAN.to_bits()] {
        for x in [0, 0x8000_0000, 1, 0x8040_0000, 2.0f32.to_bits()] {
            let mut code = [mov(4, k), mov(5, x), mov(9, 0), vop2(0x03, 7, 261, 265)].concat();
            code.extend(vop3(0x107, DST, [260, 263, 0]));
            code.push(0xBF81_0000);
            let (words, got) = translate(&code, NVIDIA);
            // A factor also known finite needs neither test (`legacy_facts`, one finite factor); the product is then
            // exact where the host's `fma` flushes a denormal, which the simulator does not.
            let finite = f32::from_bits(k).is_finite();
            assert_eq!(fabs_count(&words), usize::from(!finite));
            if finite && f32::from_bits(x).is_subnormal() {
                continue;
            }
            let expected = console(k, x);
            assert!(got == expected || (f32::from_bits(got).is_nan() && f32::from_bits(expected).is_nan()));
        }
    }
}
