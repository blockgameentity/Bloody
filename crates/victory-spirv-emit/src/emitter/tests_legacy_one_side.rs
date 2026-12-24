//! The one-sided zero tests of DX9 products (`legacy.rs`'s `one_sided`) and the ones a reader's floor makes
//! needless (`legacy_one_side.rs`), run in the SPIR-V simulator over edge values against the exact expansion.
//!
//! The hosts' `fma` flushes `f32` denormals (`legacy_facts`, "Denormals"), so the simulator is told to as well.

use super::legacy_facts::{local_hits, one_sided};
use super::tests_diff6::{float_bits_eq, run_emitted};
use super::tests_legacy_facts::{EDGES, OP_FORD_LESS, OP_SELECT, V4, V5, console, count, module_of, opaque};
use super::tests_valu::{LITERAL, mov, vop1, vop2, vop3};
use crate::module::Stage;

const DST: u32 = 3;
const V8: u32 = 264;
const ZERO: u32 = 128;
const MINUS_ONE: u32 = 243;

/// The simulator as a host that flushes `f32` denormals, the results included.
fn flushing_host() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HOST_FTZ", "1") };
}

/// The expansion there: a denormal product is a zero of its sign.
fn expansion(a: f32, c: f32) -> f32 {
    let x = super::tests_legacy_facts::expansion(a, c);
    if x.is_subnormal() { 0.0f32.copysign(x) } else { x }
}

fn set(value: Option<&str>) {
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        match value {
            Some(v) => std::env::set_var("VICTORY_LEGACY_MUL_FACTS", v),
            None => std::env::remove_var("VICTORY_LEGACY_MUL_FACTS"),
        }
    }
}

/// `v3 = k * v5` for a normal literal `k`.
fn literal_times(k: f32, y: u32) -> Vec<Vec<u32>> {
    let mut p = opaque(5, y);
    let mut mul = vop2(0x07, DST, LITERAL, V5);
    mul.push(k.to_bits());
    p.push(mul);
    p
}

/// `v3 = v4 * v5` with `v4` an integer made a float (finite, maybe zero).
fn integer_times(a: u32, y: u32) -> Vec<Vec<u32>> {
    let mut p = opaque(5, y);
    p.extend(opaque(6, a));
    p.extend([vop1(0x05, 4, 256 + 6), vop3(0x107, DST, [V4, V5, 0])]);
    p
}

fn module(parts: &[Vec<u32>]) -> Vec<u32> {
    module_of(&[parts.concat(), vec![0xBF81_0000]].concat())
}

#[test]
fn a_factor_that_is_finite_and_never_zero_needs_no_test() {
    flushing_host();
    let mut bad = Vec::new();
    for k in [2.5f32, -2.5, f32::MIN_POSITIVE, f32::MAX, -f32::MAX, 1e-30] {
        for &y in &EDGES {
            let hits = local_hits();
            let got = run_emitted(&literal_times(k, y));
            let want = expansion(k, f32::from_bits(y));
            if local_hits()[4] - hits[4] != 1 || !float_bits_eq(got, want.to_bits()) {
                bad.push(format!("{k:e} * {y:#x}: got {got:#x} want {:#x}", want.to_bits()));
            }
            if !float_bits_eq(got, console(k, f32::from_bits(y))) {
                bad.push(format!("{k:e} * {y:#x}: got {got:#x}, the console differs"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_factor_that_is_finite_is_the_only_one_tested() {
    flushing_host();
    let mut bad = Vec::new();
    for a in [0u32, 1, 0xffff_ffff, 0x7fff_ffff, 0x8000_0000] {
        for &y in &EDGES {
            let hits = local_hits();
            let got = run_emitted(&integer_times(a, y));
            let want = expansion(a as i32 as f32, f32::from_bits(y));
            if local_hits()[5] - hits[5] != 1 || !float_bits_eq(got, want.to_bits()) {
                bad.push(format!("{} * {y:#x}: got {got:#x} want {:#x}", a as i32, want.to_bits()));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn the_tests_that_go_are_counted_and_two_sided_brings_them_back() {
    super::switch::off_in_this_test("VICTORY_FINITE_FLOW");
    let tests = |p: &[Vec<u32>], v| {
        set(v);
        let m = module(p);
        set(None);
        (count(&m, OP_FORD_LESS, None), count(&m, OP_SELECT, None))
    };
    let (sure, finite) = (literal_times(2.5, 0x4010_0000), integer_times(3, 0x4010_0000));
    let (old, new) = (tests(&sure, Some("two-sided")), tests(&sure, None));
    assert_eq!((old.0 - new.0, old.1 - new.1), (1, 1), "a literal: its product is one fma");
    let (old, new) = (tests(&finite, Some("two-sided")), tests(&finite, None));
    assert_eq!((old.0 - new.0, old.1 - new.1), (1, 0), "a finite factor: one test of two");
}

#[test]
fn compute_and_mesh_take_the_rules_pixel_and_vertex_do_not() {
    let stages = [Stage::Compute, Stage::Mesh, Stage::Pixel, Stage::Vertex];
    set(None);
    assert_eq!(stages.map(one_sided), [true, true, false, false]);
    for v in ["two-sided", "0"] {
        set(Some(v));
        assert_eq!(stages.map(one_sided), [false; 4], "{v}");
    }
}

/// `v8 = v4 * v5` over two unknown factors, `reader` of it into `v3`, and `v8` gone.
fn read_by(x: u32, y: u32, reader: Vec<u32>) -> Vec<Vec<u32>> {
    let mut p = opaque(4, x);
    p.extend(opaque(5, y));
    p.extend([vop3(0x107, 8, [V4, V5, 0]), reader, mov(8, 0)]);
    p
}

#[test]
fn a_floor_at_zero_or_above_answers_a_nan_as_a_zero() {
    let floor = || vop2(0x10, DST, ZERO, V8); // v_max_f32 v3, 0.0, v8
    assert_eq!(count(&module(&read_by(0x3fc0_0000, 0x4010_0000, floor())), OP_SELECT, None), 0, "no test is left");
    flushing_host();
    let mut bad = Vec::new();
    for &x in &EDGES {
        for &y in &EDGES {
            let got = run_emitted(&read_by(x, y, floor()));
            let want = expansion(f32::from_bits(x), f32::from_bits(y)).max(0.0);
            // `max(+0, -0)` is either zero to the host, in the expansion's module too.
            if !float_bits_eq(got, want.to_bits()) && !(f32::from_bits(got) == 0.0 && want == 0.0) {
                bad.push(format!("max({x:#x} * {y:#x}, 0): got {got:#x} want {:#x}", want.to_bits()));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_reader_that_tells_a_nan_from_a_zero_keeps_the_test() {
    let readers = [
        ("max with -1", vop2(0x10, DST, MINUS_ONE, V8)),
        ("min with 0", vop2(0x0f, DST, ZERO, V8)),
        ("add", vop2(0x03, DST, ZERO, V8)),
        ("the bits", vop1(0x01, DST, V8)),
    ];
    for (name, reader) in readers {
        let p = read_by(0x7f80_0000, 0, reader);
        assert!(count(&module(&p), OP_SELECT, None) >= 1, "{name}: the test stays");
        let got = f32::from_bits(run_emitted(&p));
        assert!(!got.is_nan(), "{name}: inf * 0 is +0, got {got}");
    }
}
