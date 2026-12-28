//! `VICTORY_LEGACY_MUL_FACTS` (`legacy_facts.rs`): every rule is run in the SPIR-V simulator over
//! edge values (`+-0`, denormals, `+-inf`, NaN, tiny and huge normals) and compared bit for bit
//! with the exact expansion `(|a| < 2^-126 || |c| < 2^-126) ? +0 : a * c` -- no value is exempt,
//! the denormal ones included -- and with the console's `victory-isa-ref` `v_mul_legacy_f32`
//! (denormal *results* aside: the host keeps them). Module checks count the instructions each
//! rule saves; `=0` is shown to restore the old module.

use victory_isa_ref::op::Op;
use victory_isa_ref::run::{Operands, Source, run_one};
use victory_shader::float_mode::FloatMode;

use super::finite::local_counts;
use super::legacy_facts::local_hits;
use super::tests_audit_writes::program;
use super::tests_diff6::{float_bits_eq, run_emitted};
use super::tests_valu::{LITERAL, Mods, V2, mov, vop1, vop2, vop3, vop3m};

const DST: u32 = 3;
pub(super) const V4: u32 = 260;
pub(super) const V5: u32 = 261;

/// `bits * 1.0`: the value is known to the test and to nothing in `finite`.
fn unknown(dst: u32, tmp: u32, bits: u32) -> Vec<Vec<u32>> {
    vec![mov(tmp, bits), mov(9, 1.0f32.to_bits()), vop2(0x08, dst, 256 + tmp, 256 + 9)]
}

/// `bits ^ v0`, and `v0` (the invocation's `x`) is 0 where the tests look: nothing in `finite` knows the value,
/// which it does of [`unknown`]'s (it folds constants, so there an infinity is nonzero and a zero finite).
pub(super) fn opaque(dst: u32, bits: u32) -> Vec<Vec<u32>> {
    let mut xor = vop2(0x1d, dst, LITERAL, 256);
    xor.push(bits);
    vec![xor]
}

fn times_one(bits: u32) -> f32 {
    f32::from_bits(bits) * 1.0
}

pub(super) const EDGES: [u32; 26] = [
    0x0000_0000, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x4020_0000, 0xc020_0000, 0x7f80_0000, 0xff80_0000,
    0x7fc0_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x0080_0000, 0x8080_0000, 0x3f00_0000,
    // denormals, a tiny normal whose square underflows, a normal whose square is a denormal
    0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x807f_ffff, 0x0040_0000, 0x1e00_0000, 0x9e00_0000, 0x1f80_0000,
    // huge, and a NaN with a payload
    0x7f00_0000, 0xff00_0000, 0x7fa0_0001, 0x2000_0000,
];

/// The exact expansion the emitter keeps.
pub(super) fn expansion(a: f32, c: f32) -> f32 {
    if a.abs() < f32::MIN_POSITIVE || c.abs() < f32::MIN_POSITIVE { 0.0 } else { a * c }
}

pub(super) fn console(a: f32, c: f32) -> u32 {
    let srcs = [Source::of(a.to_bits()), Source::of(c.to_bits())];
    run_one(Op::VMulLegacyF32, &Operands::with(&srcs).denorm32(FloatMode::D3D.0 >> 4 & 3)).vector[0]
}

/// A result the console flushed and the host kept (a nonzero denormal).
fn denormal_result(x: u32) -> bool {
    f32::from_bits(x) != 0.0 && f32::from_bits(x).abs() < f32::MIN_POSITIVE
}

/// The factor as the operand sees it: `neg` / `abs` bit `bit` of the modifiers applied.
fn seen(x: f32, bit: u32, m: Mods) -> f32 {
    let v = if m.abs >> bit & 1 != 0 { x.abs() } else { x };
    if m.neg >> bit & 1 != 0 { -v } else { v }
}

fn off() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LEGACY_MUL_FACTS", "0") };
}

fn on() {
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_LEGACY_MUL_FACTS") };
}

/// `v3 = legacy_mul(|-x|, |-x|)` over one unknown register `v4`.
fn square_program(x: u32, m: Mods) -> Vec<Vec<u32>> {
    let mut prog = unknown(4, 6, x);
    prog.push(vop3m(0x107, DST, [V4, V4, 0], m));
    prog
}

fn check_square(m: Mods, rule: usize, plain: bool) {
    super::switch::off_in_this_test("VICTORY_LEGACY_MUL_FINITE");
    let mut bad = Vec::new();
    for &x in &EDGES {
        let fx = times_one(x);
        let (fa, fc) = (seen(fx, 0, m), seen(fx, 1, m));
        let (hits, lifts) = (local_hits(), local_counts());
        let got = run_emitted(&square_program(x, m));
        let (hits, lifts) = (local_hits()[rule] - hits[rule], local_counts()[1] - lifts[1]);
        let want = expansion(fa, fc).to_bits();
        if !float_bits_eq(got, want) {
            bad.push(format!("{x:#x} {:?}: got {got:#x} expansion {want:#x}", (m.neg, m.abs)));
        }
        let cons = console(fa, fc);
        if !denormal_result(got) && !float_bits_eq(got, cons) {
            bad.push(format!("{x:#x} {:?}: got {got:#x} console {cons:#x}", (m.neg, m.abs)));
        }
        if hits != 1 || (lifts == 1) != plain {
            bad.push(format!("{x:#x} {:?}: rule hits {hits}, plain {}", (m.neg, m.abs), lifts == 1));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn one_value_with_equal_modifiers_is_a_plain_exact_product() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    // x*x, (-x)*(-x), |x|*|x|, (-|x|)*(-|x|)
    for (neg, abs) in [(0, 0), (3, 0), (0, 3), (3, 3)] {
        check_square(Mods { neg, abs, ..Mods::default() }, 0, true);
    }
}

#[test]
fn one_value_with_other_modifiers_tests_its_magnitude_once() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    // x * -x, -x * x, |x| * x, x * |x|, |x| * -x, -|x| * x
    for (neg, abs) in [(2, 0), (1, 0), (0, 1), (0, 2), (2, 1), (1, 2), (1, 3), (2, 3)] {
        check_square(Mods { neg, abs, ..Mods::default() }, 1, false);
    }
}

/// The module of `code` for the 4090's float controls (no `f32` mode), and what it computes.
pub(super) fn module_of(code: &[u32]) -> Vec<u32> {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let mut p = program(code);
    p.float_mode = Some(FloatMode::D3D);
    let nvidia = victory_shader::float_mode::support::STATED
        | victory_shader::float_mode::support::PRESERVE16
        | victory_shader::float_mode::support::INDEPENDENT_ALL;
    let (module, _) = victory_shader::float_mode::with_float_controls(nvidia, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(&p)))
            .expect("no panic")
            .expect("it translates")
    });
    assert!(crate::validate::validate(&module).reason().is_none(), "the module validates");
    module.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// How many instructions of `op` (and, for `OpExtInst`, GLSL instruction `ext`) the module has.
pub(super) fn count(words: &[u32], op: u32, ext: Option<u32>) -> usize {
    let mut at = 5;
    let mut n = 0;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if words[at] & 0xffff == op && ext.is_none_or(|e| words.get(at + 4) == Some(&e)) {
            n += 1;
        }
        at += len.max(1);
    }
    n
}

const OP_FMUL: u32 = 133;
const OP_FADD: u32 = 129;
pub(super) const OP_SELECT: u32 = 169;
pub(super) const OP_FORD_LESS: u32 = 184;
const OP_LOGICAL_OR: u32 = 166;
const OP_EXT_INST: u32 = 12;
const GLSL_FMA: u32 = 50;

fn legacy_code(m: Mods, same: bool) -> Vec<u32> {
    let mut parts = unknown(4, 6, 0x3fc0_0000);
    if !same {
        parts.extend(unknown(5, 7, 0x4010_0000));
    }
    parts.push(vop3m(0x107, DST, [V4, if same { V4 } else { V5 }, 0], m));
    let mut code: Vec<u32> = parts.concat();
    code.push(0xBF81_0000);
    code
}

#[test]
fn a_squared_value_costs_one_multiply() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    super::switch::off_in_this_test("VICTORY_LEGACY_MUL_FINITE");
    let code = legacy_code(Mods::default(), true);
    let facts = module_of(&code);
    off();
    let old = module_of(&code);
    on();
    assert_eq!(count(&old, OP_SELECT, None) - count(&facts, OP_SELECT, None), 1, "the select goes");
    assert_eq!(count(&old, OP_FORD_LESS, None) - count(&facts, OP_FORD_LESS, None), 1, "the magnitude test goes");
    assert_eq!(count(&facts, OP_FMUL, None), count(&old, OP_FMUL, None), "the multiply stays");
}

#[test]
fn x_times_minus_x_tests_one_magnitude_not_two() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    super::switch::off_in_this_test("VICTORY_LEGACY_MUL_FINITE");
    super::switch::off_in_this_test("VICTORY_GUARD_COALESCE");
    let code = legacy_code(Mods { neg: 2, ..Mods::default() }, true);
    let facts = module_of(&code);
    off();
    let old = module_of(&code);
    on();
    assert_eq!(count(&old, OP_FORD_LESS, None) - count(&facts, OP_FORD_LESS, None), 1, "one test of two goes");
    assert_eq!(count(&old, OP_LOGICAL_OR, None) - count(&facts, OP_LOGICAL_OR, None), 1, "and the or");
    assert_eq!(count(&old, OP_SELECT, None), count(&facts, OP_SELECT, None), "still the exact expansion");
}

#[test]
fn the_switch_off_is_the_old_module() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    off();
    let (hits, lifts) = (local_hits(), local_counts());
    for m in [Mods::default(), Mods { neg: 2, ..Mods::default() }] {
        run_emitted(&square_program(0x3fc0_0000, m));
    }
    assert_eq!(local_hits(), hits, "no rule fires");
    assert_eq!(local_counts()[1], lifts[1], "nothing lifts");
}

/// `v3 = legacy_mul(<constant>, v5)` as the encodings spell it: VOP2 with a literal, and an
/// inline constant.
fn constant_program(src0: u32, literal: Option<u32>, y: u32) -> Vec<Vec<u32>> {
    let mut prog = unknown(5, 7, y);
    let mut word = vop2(0x07, DST, src0, V5);
    if let Some(l) = literal {
        word.push(l);
    }
    prog.push(word);
    prog
}

#[test]
fn a_constant_the_console_reads_as_zero_gives_plus_zero() {
    let mut bad = Vec::new();
    // (src0, literal word, the value the console reads)
    let zeros: [(u32, Option<u32>, u32); 7] = [
        (128, None, 0),
        (129, None, 1),
        (192, None, 64),
        (LITERAL, Some(0x8000_0000), 0x8000_0000),
        (LITERAL, Some(0x007f_ffff), 0x007f_ffff),
        (LITERAL, Some(0), 0),
        (LITERAL, Some(0x8000_0001), 0x8000_0001),
    ];
    for (src0, lit, bits) in zeros {
        for &y in &EDGES {
            let hits = local_hits()[2];
            let got = run_emitted(&constant_program(src0, lit, y));
            let (fa, fc) = (f32::from_bits(bits), times_one(y));
            if got != 0 || local_hits()[2] - hits != 1 || got != expansion(fa, fc).to_bits() {
                bad.push(format!("{bits:#x} * {y:#x}: got {got:#x}"));
            }
            if !float_bits_eq(got, console(fa, fc)) {
                bad.push(format!("{bits:#x} * {y:#x}: console {:#x}", console(fa, fc)));
            }
        }
    }
    // A nonzero normal constant is not this rule (nor does it lift): the expansion stays.
    let hits = local_hits()[2];
    let got = run_emitted(&constant_program(LITERAL, Some(0x4020_0000), 0x7f80_0000));
    assert_eq!(local_hits()[2], hits);
    assert_eq!(got, f32::INFINITY.to_bits());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_zero_constant_takes_the_modifiers_and_the_mad_s_addend() {
    // x2 of +0 is +0; clamp of +0 is +0.
    let prog = |m: Mods| vec![unknown(5, 7, 0x7f80_0000).concat(), vop3m(0x107, DST, [128, V5, 0], m)];
    assert_eq!(run_emitted(&prog(Mods { omod: 1, ..Mods::default() })), 0);
    assert_eq!(run_emitted(&prog(Mods { clamp: true, ..Mods::default() })), 0);
    // v_mad_legacy_f32(0, inf, d) = 0 + d, for a d that is -0, a number, a NaN.
    for d in [0x8000_0000u32, 0x3fc0_0000, 0x7fc0_0000, 0xff80_0000] {
        let mut p = unknown(5, 7, 0x7f80_0000);
        p.push(mov(2, d));
        p.push(vop3(0x140, DST, [128, V5, V2]));
        let got = run_emitted(&p);
        let want = (0.0f32 + f32::from_bits(d)).to_bits();
        assert!(float_bits_eq(got, want), "mad(0, inf, {d:#x}): got {got:#x} want {want:#x}");
    }
}

/// A finite non-negative `fract` of `x` and the finite value `k` (an integer converted to float):
/// both factors proved finite, so the product is `AddZero`.
fn finite_pair(a: u32, k: u32) -> Vec<Vec<u32>> {
    // v4 = v_cvt_f32_i32(a) (finite), v5 = v_cvt_f32_i32(k)
    vec![
        mov(6, a),
        mov(7, k),
        vop1(0x05, 4, 256 + 6),
        vop1(0x05, 5, 256 + 7),
        vop3(0x107, DST, [V4, V5, 0]),
    ]
}

#[test]
fn both_finite_is_one_fma_and_matches_the_expansion() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    let ints = [0u32, 1, 2, 255, 65_536, 0x7fff_ffff, 0xffff_ffff, 0x8000_0000, 0xdead_beef];
    let mut bad = Vec::new();
    for &a in &ints {
        for &k in &ints {
            let hits = local_hits()[3];
            let got = run_emitted(&finite_pair(a, k));
            let (fa, fc) = (a as i32 as f32, k as i32 as f32);
            if local_hits()[3] - hits != 1 {
                bad.push(format!("{a:#x} * {k:#x}: not the fma form"));
            }
            if !float_bits_eq(got, expansion(fa, fc).to_bits()) || !float_bits_eq(got, console(fa, fc)) {
                bad.push(format!("{a:#x} * {k:#x}: got {got:#x} want {:#x}", expansion(fa, fc).to_bits()));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // One `fma` where `fmul` + `fadd +0.0` were two.
    let code: Vec<u32> = [finite_pair(3, 5).concat(), vec![0xBF81_0000]].concat();
    let facts = module_of(&code);
    off();
    let old = module_of(&code);
    on();
    assert_eq!(count(&old, OP_FMUL, None) - count(&facts, OP_FMUL, None), 1);
    assert_eq!(count(&old, OP_FADD, None) - count(&facts, OP_FADD, None), 1);
    assert_eq!(count(&facts, OP_EXT_INST, Some(GLSL_FMA)), count(&old, OP_EXT_INST, Some(GLSL_FMA)) + 1);
}

#[test]
fn a_product_of_two_nonzero_factors_that_underflows_keeps_its_sign() {
    // -1e-30 (a constant) * fract(1e-30) (finite): both finite -> AddZero. The product is -1e-60,
    // which rounds to -0.0; the expansion keeps it (neither factor is zero), `fmul` + `fadd +0.0`
    // turned it into +0.0, the single `fma` does not.
    let tiny = 1e-30f32.to_bits();
    let neg_tiny = (-1e-30f32).to_bits();
    let mut prog = vec![mov(6, tiny), vop1(0x20, 5, 256 + 6)];
    prog.push(vop2(0x07, DST, LITERAL, V5));
    prog.last_mut().unwrap().push(neg_tiny);
    let hits = local_hits()[3];
    let got = run_emitted(&prog);
    assert_eq!(local_hits()[3] - hits, 1, "the fma form");
    assert_eq!(got, 0x8000_0000, "-0.0, as the expansion");
    assert_eq!(expansion(-1e-30, 1e-30).to_bits(), 0x8000_0000);
    off();
    let old = run_emitted(&prog);
    on();
    assert_eq!(old, 0, "the old pair gave +0.0 here");
}

#[test]
fn unknown_pairs_and_mads_keep_the_expansion() {
    let mut prog = opaque(4, 0x7f80_0000);
    prog.extend(opaque(5, 0));
    prog.push(vop3(0x107, DST, [V4, V5, 0]));
    let (hits, lifts) = (local_hits(), local_counts());
    assert_eq!(run_emitted(&prog), 0, "inf * 0 is +0");
    assert_eq!(local_hits(), hits);
    assert_eq!(local_counts()[1], lifts[1]);
}

#[test]
fn a_squared_mad_matches_the_legacy_mad() {
    let mut bad = Vec::new();
    for &x in &EDGES {
        for &d in &[0u32, 0x8000_0000, 0x3fc0_0000, 0x7fc0_0000, 0xff80_0000, 0x0000_0001] {
            let mut p = unknown(4, 6, x);
            p.push(mov(2, d));
            p.push(vop3(0x140, DST, [V4, V4, V2]));
            let got = run_emitted(&p);
            let (fx, fd) = (times_one(x), f32::from_bits(d));
            let want = if fx.abs() < f32::MIN_POSITIVE { 0.0 + fd } else { fx * fx + fd };
            if !float_bits_eq(got, want.to_bits()) {
                bad.push(format!("mad({x:#x}, {x:#x}, {d:#x}): got {got:#x} want {:#x}", want.to_bits()));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
