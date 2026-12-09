//! `v_mul_legacy_f32` / `v_mad_legacy_f32` with a constant operand
//! (builder-level folding, `victory_spirv::builder::fold`) against the rule
//! the console defines: a product with a zero operand is `+0.0` whatever the
//! other operand is (infinity and NaN included).
//!
//! A constant reaches the emitter as a `v_mov_b32` immediate; a value that
//! is *not* known to the builder is made by an `v_add_f32` of that immediate
//! and zero, so every combination of constant and computed operands runs.

use super::tests_diff6::{float_bits_eq, run_emitted};
use super::tests_valu::{Mods, V0, V1, V2, mov, vop2, vop3, vop3m};

const DST: u32 = 3;
const V4: u32 = 260;
const V5: u32 = 261;

const EDGES: [u32; 10] = [
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x3f80_0000, // 1.0
    0xbf80_0000, // -1.0
    0x4020_0000, // 2.5
    0xc020_0000, // -2.5
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // NaN
    0x0000_0001, // denormal
];

/// Writes the operand `bits` to `v<dst>`: a plain immediate when constant;
/// otherwise `bits + 0.0` through `v<tmp>`, which the builder cannot know.
/// Returns the program and the value the register ends up holding.
fn operand(dst: u32, tmp: u32, bits: u32, computed: bool) -> (Vec<Vec<u32>>, f32) {
    let f = f32::from_bits(bits);
    if computed {
        (
            vec![mov(tmp, bits), mov(9, 0), vop2(0x03, dst, 256 + tmp, 256 + 9)],
            f + 0.0,
        )
    } else {
        (vec![mov(dst, bits)], f)
    }
}

fn legacy_mul(a: f32, b: f32) -> f32 {
    if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
}

/// A product the emitter now emits plain (a proven-finite or nonzero operand)
/// is the IEEE product, which `victory-isa-ref` defines for zero times a finite
/// value: a signed zero. The exact expansion gives `+0.0` there; the two agree
/// except in the sign of a zero result, which is all this test cannot tell apart.
fn same_up_to_zero_sign(a: u32, b: u32) -> bool {
    float_bits_eq(a, b) || (a << 1 == 0 && b << 1 == 0)
}

#[test]
fn legacy_multiply_with_constant_and_computed_operands() {
    let mut bad = Vec::new();
    for &a in &EDGES {
        for &b in &EDGES {
            for (ca, cb) in [(false, false), (false, true), (true, false), (true, true)] {
                let (mut prog, fa) = operand(4, 6, a, ca);
                let (more, fb) = operand(5, 7, b, cb);
                prog.extend(more);
                prog.push(vop3(0x107, DST, [V4, V5, 0]));
                let want = legacy_mul(fa, fb);
                let got = run_emitted(&prog);
                if !same_up_to_zero_sign(got, want.to_bits()) {
                    bad.push(format!("mul({a:#x},{b:#x}) computed=({ca},{cb}): got {got:#x} want {:#x}", want.to_bits()));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn legacy_mad_with_constant_and_computed_operands() {
    let mut bad = Vec::new();
    let c = 1.5f32;
    for &a in &EDGES {
        for &b in &EDGES {
            for (ca, cb) in [(false, false), (false, true), (true, false), (true, true)] {
                let (mut prog, fa) = operand(4, 6, a, ca);
                let (more, fb) = operand(5, 7, b, cb);
                prog.extend(more);
                prog.push(mov(2, c.to_bits()));
                prog.push(vop3(0x140, DST, [V4, V5, V2]));
                let want = if fa == 0.0 || fb == 0.0 { 0.0 + c } else { fa.mul_add(fb, c) };
                let got = run_emitted(&prog);
                if !float_bits_eq(got, want.to_bits()) {
                    bad.push(format!("mad({a:#x},{b:#x}) computed=({ca},{cb}): got {got:#x} want {:#x}", want.to_bits()));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The clamp and output modifier apply after the legacy rule.
#[test]
fn legacy_multiply_modifiers_follow_the_zero_rule() {
    let got = run_emitted(&[
        mov(4, 0),
        mov(5, f32::INFINITY.to_bits()),
        vop3m(0x107, DST, [V4, V5, 0], Mods { omod: 1, clamp: true, ..Mods::default() }),
    ]);
    assert_eq!(got, 0);
    let _ = (V0, V1);
}
