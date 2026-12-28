//! Tests for `VICTORY_LEGACY_MUL_FINITE` (`legacy_mul_finite.rs`):
//! - Every rewrite rule verified bit-for-bit against the exact DX9 expansion over
//!   edge values (`±0`, subnormals, min normal, normals, `±MAX`, `±Inf`, `NaN`) in
//!   the SPIR-V simulator + `spirv-val`.
//! - Soundness checks proving non-finite / possibly-NaN cases are NOT folded.
//! - Real-shader sweep test (`LEGACY_MUL_FINITE_SPV=<dir>`) validating all outputs
//!   with `spirv-val` and printing exact op & guard deltas.

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::ops::Op;

use super::guard_spv::{find_functions, ops_of, to_words};
use super::late_fold::tests::{T, count, module};
use super::sim::{self, mem::Hooks};

const GLSL_FABS: u32 = 4;
const GLSL_SIN: u32 = 13;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMA: u32 = 50;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

fn nclamp(b: &mut Builder, ty: Id, glsl: Id, x: Id, lo: Id, hi: Id) -> Id {
    let raised = b.ext_inst(ty, glsl, GLSL_NMAX, &[x, lo]);
    b.ext_inst(ty, glsl, GLSL_NMIN, &[raised, hi])
}

const EDGES: &[u32] = &[
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x0000_0001, // smallest +subnormal
    0x8000_0001, // smallest -subnormal
    0x007f_ffff, // largest +subnormal
    0x807f_ffff, // largest -subnormal
    0x0080_0000, // f32::MIN_POSITIVE
    0x8080_0000, // -f32::MIN_POSITIVE
    0x3586_37bd, // 1e-6
    0x3f00_0000, // 0.5
    0x3f80_0000, // 1.0
    0xbf80_0000, // -1.0
    0x4000_0000, // 2.0
    0x437f_0000, // 255.0
    0x5015_02f9, // 1e10
    0x7f7f_ffff, // f32::MAX
    0xff7f_ffff, // -f32::MAX
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // qNaN
    0xffc0_0001, // -qNaN payload
];

struct Mem {
    storage: Vec<u64>,
    out: u32,
}

impl Hooks for Mem {
    fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, _a: u64, _b: u32) -> u64 {
        0
    }
    fn store(&mut self, _a: u64, _b: u32, v: u64) {
        self.out = v as u32;
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn glsl_id(b: &mut Builder) -> Id {
    b.ext_inst_import("GLSL.std.450")
}

fn legacy_mul_expr(b: &mut Builder, t: &T, glsl: Id, a: Id, c: Id, _with_nc: bool) -> Id {
    let zero = b.constant_f32(0.0);
    let minpos = b.constant_f32(f32::MIN_POSITIVE);
    let aa = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[a]);
    let ac = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[c]);
    let za = b.ford_less_than(t.bool_, aa, minpos);
    let zc = b.ford_less_than(t.bool_, ac, minpos);
    let z = b.logical_or(t.bool_, za, zc);
    // `Builder::fmul` already decorates `NoContraction`.
    let p = b.fmul(t.f32_, a, c);
    b.select(t.f32_, z, zero, p)
}

fn raw_op(b: &mut Builder, op: Op, ty: Id, args: &[Id]) -> Id {
    let id = b.id();
    let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
    b.module.op(op, Some(ty), Some(id), &ops);
    id
}

fn count_glsl(spv: &[u8], ext: u32) -> usize {
    let (w, insts) = to_words(spv).unwrap();
    insts
        .iter()
        .filter(|&&i| i.op == Op::ExtInst as u32 && ops_of(&w, i).get(3) == Some(&ext))
        .count()
}

fn run_spv(spv: &[u8], x: u32, y: u32) -> u32 {
    let mut mem = Mem { storage: vec![0x2000_0000, x.into(), y.into(), 0], out: 0xdead_beef };
    sim::run_hooked(spv, &[], &mut mem);
    assert_ne!(mem.out, 0xdead_beef, "module stored nothing");
    mem.out
}

fn bits_eq(a: u32, b: u32) -> bool {
    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
    if fa.is_nan() && fb.is_nan() { true } else { a == b }
}

fn check_equiv(spv: &[u8], ftz: bool) -> Vec<u8> {
    if ftz {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("ARCHDIFF_HOST_FTZ", "1") };
    }
    assert_eq!(crate::validate::validate(spv).reason(), None, "input invalid");
    let new = super::legacy_mul_finite::run(spv).expect("expected pass to simplify");
    assert_eq!(crate::validate::validate(&new).reason(), None, "output invalid");
    for &x in EDGES {
        for &y in EDGES {
            let want = run_spv(spv, x, y);
            let got = run_spv(&new, x, y);
            assert!(
                bits_eq(want, got),
                "mismatch at x={x:#x} y={y:#x} ftz={ftz}: got {got:#x} want {want:#x}"
            );
        }
    }
    new
}

fn return_f32(b: &mut Builder, t: &T, v: Id) -> Id {
    b.bitcast(t.u32_, v)
}

#[test]
fn switch_is_off_by_default() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_LEGACY_MUL_FINITE") };
    assert!(!super::legacy_mul_finite::enabled());
    let mut spv = module(|b, t| {
        let glsl = glsl_id(b);
        let a = b.constant_f32(2.0);
        let c = b.bitcast(t.f32_, t.y);
        let r = legacy_mul_expr(b, t, glsl, a, c, true);
        return_f32(b, t, r)
    });
    let orig = spv.clone();
    super::legacy_mul_finite::apply(&mut spv);
    assert_eq!(spv, orig, "must not modify when unset");
    unsafe { std::env::set_var("VICTORY_LEGACY_MUL_FINITE", "1") };
    assert!(super::legacy_mul_finite::enabled());
    super::legacy_mul_finite::apply(&mut spv);
    assert_ne!(spv, orig, "must modify when =1");
}

#[test]
fn nonzero_finite_constant_collapses_entire_guard() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let two = b.constant_f32(2.0);
        let y = b.bitcast(t.f32_, t.y);
        let r = legacy_mul_expr(b, t, glsl, two, y, true);
        return_f32(b, t, r)
    });
    let new = check_equiv(&spv, true);
    assert_eq!(count(&new, Op::Select), 0);
    assert_eq!(count(&new, Op::FOrdLessThan), 0);
    assert_eq!(count_glsl(&new, GLSL_FABS), 0);
    assert_eq!(count_glsl(&new, GLSL_FMA), 1);
}

#[test]
fn both_finite_nclamp_and_convert_collapse_to_single_fma() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let zero = b.constant_f32(0.0);
        let one = b.constant_f32(1.0);
        let fx = b.bitcast(t.f32_, t.x);
        let clamped = nclamp(b, t.f32_, glsl, fx, zero, one);
        let cvt = raw_op(b, Op::ConvertUToF, t.f32_, &[t.y]);
        let r = legacy_mul_expr(b, t, glsl, clamped, cvt, true);
        return_f32(b, t, r)
    });
    let new = check_equiv(&spv, true);
    assert_eq!(count(&new, Op::Select), 0);
    assert_eq!(count(&new, Op::FOrdLessThan), 0);
    assert_eq!(count(&new, Op::FMul), 0);
    assert_eq!(count_glsl(&new, GLSL_FMA), 1);
}

#[test]
fn both_nonzero_normal_collapse_to_raw_fmul_even_without_ftz() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let fx = b.bitcast(t.f32_, t.x);
        let fy = b.bitcast(t.f32_, t.y);
        let lo = b.constant_f32(1.0);
        let hi = b.constant_f32(4.0);
        let a = nclamp(b, t.f32_, glsl, fx, lo, hi);
        let c = nclamp(b, t.f32_, glsl, fy, lo, hi);
        let r = legacy_mul_expr(b, t, glsl, a, c, true);
        return_f32(b, t, r)
    });
    let new = check_equiv(&spv, false);
    assert_eq!(count(&new, Op::Select), 0);
    assert_eq!(count(&new, Op::FOrdLessThan), 0);
    assert_eq!(count(&new, Op::FMul), 1);
}

#[test]
fn vector_composite_construct_extract_tracks_finiteness() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let v2f32 = b.vector(t.f32_, 2);
        let zero = b.constant_f32(0.0);
        let one = b.constant_f32(1.0);
        let fx = b.bitcast(t.f32_, t.x);
        let a = nclamp(b, t.f32_, glsl, fx, zero, one);
        let cvt = raw_op(b, Op::ConvertUToF, t.f32_, &[t.y]);
        let vec = raw_op(b, Op::CompositeConstruct, v2f32, &[a, cvt]);
        let e0 = b.composite_extract(t.f32_, vec, 0);
        let e1 = b.composite_extract(t.f32_, vec, 1);
        let r = legacy_mul_expr(b, t, glsl, e0, e1, true);
        return_f32(b, t, r)
    });
    let new = check_equiv(&spv, true);
    assert_eq!(count(&new, Op::Select), 0);
    assert_eq!(count(&new, Op::FOrdLessThan), 0);
    assert_eq!(count_glsl(&new, GLSL_FMA), 1);
}

#[test]
fn select_nonzero_or_zero_rewrites_zero_test_to_logical_not() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let zero = b.constant_f32(0.0);
        let one = b.constant_f32(1.0);
        let k = b.constant_u32(7);
        let cond = b.iequal(t.bool_, t.x, k);
        let sel = b.select(t.f32_, cond, one, zero);
        let fy = b.bitcast(t.f32_, t.y);
        let r = legacy_mul_expr(b, t, glsl, sel, fy, true);
        return_f32(b, t, r)
    });
    let new = check_equiv(&spv, true);
    assert_eq!(count(&new, Op::FOrdLessThan), 0);
    assert_eq!(count_glsl(&new, GLSL_FABS), 0);
    assert_eq!(count(&new, Op::LogicalNot), 1);
}

#[test]
fn unknown_sin_and_fclamp_with_nan_input_are_not_assumed_finite() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let zero = b.constant_f32(0.0);
        let one = b.constant_f32(1.0);
        let fx = b.bitcast(t.f32_, t.x);
        let fy = b.bitcast(t.f32_, t.y);
        let s = b.ext_inst(t.f32_, glsl, GLSL_SIN, &[fx]);
        let fc = b.ext_inst(t.f32_, glsl, GLSL_FCLAMP, &[fy, zero, one]);
        let r = legacy_mul_expr(b, t, glsl, s, fc, true);
        return_f32(b, t, r)
    });
    assert!(super::legacy_mul_finite::run(&spv).is_none(), "must leave possibly-NaN Sin * FClamp alone");
    let spv2 = module(|b, t| {
        let glsl = glsl_id(b);
        let zero = b.constant_f32(0.0);
        let one = b.constant_f32(1.0);
        let fx = b.bitcast(t.f32_, t.x);
        let fy = b.bitcast(t.f32_, t.y);
        let hi = b.ext_inst(t.f32_, glsl, GLSL_FMAX, &[fx, zero]);
        let a = b.ext_inst(t.f32_, glsl, GLSL_FMIN, &[hi, one]);
        let r = legacy_mul_expr(b, t, glsl, a, fy, true);
        return_f32(b, t, r)
    });
    assert!(super::legacy_mul_finite::run(&spv2).is_none(), "must leave FMin/FMax(NaN) alone");
}

#[test]
fn sin_of_clamped_finite_value_is_finite() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let zero = b.constant_f32(0.0);
        let one = b.constant_f32(1.0);
        let fx = b.bitcast(t.f32_, t.x);
        let clamped = nclamp(b, t.f32_, glsl, fx, zero, one);
        let s = b.ext_inst(t.f32_, glsl, GLSL_SIN, &[clamped]);
        let fy = b.bitcast(t.f32_, t.y);
        let c = nclamp(b, t.f32_, glsl, fy, zero, one);
        let r = legacy_mul_expr(b, t, glsl, s, c, true);
        return_f32(b, t, r)
    });
    let new = check_equiv(&spv, true);
    assert_eq!(count(&new, Op::Select), 0);
    assert_eq!(count(&new, Op::FOrdLessThan), 0);
    assert_eq!(count_glsl(&new, GLSL_FMA), 1);
}

#[test]
fn floored_nmax_zero_drops_both_tests() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let zero = b.constant_f32(0.0);
        let fx = b.bitcast(t.f32_, t.x);
        let fy = b.bitcast(t.f32_, t.y);
        let p = legacy_mul_expr(b, t, glsl, fx, fy, true);
        let r = b.ext_inst(t.f32_, glsl, GLSL_NMAX, &[p, zero]);
        return_f32(b, t, r)
    });
    let new = check_equiv(&spv, true);
    assert_eq!(count(&new, Op::Select), 0);
    assert_eq!(count(&new, Op::FOrdLessThan), 0);
    assert_eq!(count_glsl(&new, GLSL_FMA), 1);
}

/// Instructions inside functions excluding labels, merges, OpFunction, OpFunctionEnd.
fn body_len(spv: &[u8]) -> usize {
    const SKIP: [Op; 4] = [Op::Label, Op::SelectionMerge, Op::LoopMerge, Op::Function];
    let insts = to_words(spv).unwrap().1;
    find_functions(&insts)
        .iter()
        .map(|&(s, e)| insts[s..e].iter().filter(|i| i.op != 56 && !SKIP.iter().any(|&o| o as u32 == i.op)).count())
        .sum()
}

/// Sweep every `.spv` in `LEGACY_MUL_FINITE_SPV`: validate with `crate::validate`,
/// check idempotence, and print exact op/guard deltas.
#[test]
#[ignore]
fn legacy_mul_finite_sweep() {
    let dir = std::env::var("LEGACY_MUL_FINITE_SPV").expect("LEGACY_MUL_FINITE_SPV");
    let out_dir = std::env::var("LEGACY_MUL_FINITE_OUT").ok();
    if let Some(ref od) = out_dir {
        let _ = std::fs::create_dir_all(od);
    }
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "spv"))
        .collect();
    entries.sort();
    for p in entries {
        let name = p.file_stem().unwrap().to_string_lossy();
        let before = std::fs::read(&p).unwrap();
        let b_insts = body_len(&before);
        let b_lt = count(&before, Op::FOrdLessThan);
        let b_eq = count(&before, Op::FOrdEqual);
        let b_sel = count(&before, Op::Select);
        let b_fmul = count(&before, Op::FMul);
        let b_fma = count_glsl(&before, GLSL_FMA);
        match super::legacy_mul_finite::run(&before) {
            None => println!("{name}: unchanged (body={b_insts} lt={b_lt} eq={b_eq} sel={b_sel} fmul={b_fmul} fma={b_fma})"),
            Some(after) => {
                assert_eq!(crate::validate::validate(&after).reason(), None, "{name} invalid after pass");
                assert!(super::legacy_mul_finite::run(&after).is_none(), "{name} not idempotent");
                if let Some(ref od) = out_dir {
                    std::fs::write(std::path::Path::new(od).join(format!("{name}.spv")), &after).unwrap();
                }
                let a_insts = body_len(&after);
                let a_lt = count(&after, Op::FOrdLessThan);
                let a_eq = count(&after, Op::FOrdEqual);
                let a_sel = count(&after, Op::Select);
                let a_fmul = count(&after, Op::FMul);
                let a_fma = count_glsl(&after, GLSL_FMA);
                println!(
                    "{name}: body {b_insts}->{a_insts} ({:+}) | lt {b_lt}->{a_lt} ({:+}) | eq {b_eq}->{a_eq} ({:+}) | sel {b_sel}->{a_sel} ({:+}) | fmul {b_fmul}->{a_fmul} | fma {b_fma}->{a_fma}",
                    a_insts as isize - b_insts as isize,
                    a_lt as isize - b_lt as isize,
                    a_eq as isize - b_eq as isize,
                    a_sel as isize - b_sel as isize,
                );
            }
        }
    }
}
