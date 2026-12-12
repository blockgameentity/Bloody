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

/// A zero after the legacy ops' input flush: a denormal counts (`victory_isa_ref::float::mul_legacy`).
fn flushed_zero(x: f32) -> bool {
    x.abs() < f32::MIN_POSITIVE
}

fn legacy_mul(a: f32, b: f32) -> f32 {
    if flushed_zero(a) || flushed_zero(b) { 0.0 } else { a * b }
}

/// The emitted bits against the rule, a denormal and a zero result taken as one: the console
/// flushes a denormal result too, the translation leaves that to the host (only a denormal
/// *operand* facing an infinity or a NaN changes the class of the answer).
fn legacy_eq(got: u32, want: u32) -> bool {
    float_bits_eq(got, want) || (flushed_zero(f32::from_bits(got)) && flushed_zero(f32::from_bits(want)))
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
                if !legacy_eq(got, want.to_bits()) {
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
                let want = if flushed_zero(fa) || flushed_zero(fb) { 0.0 + c } else { fa.mul_add(fb, c) };
                let got = run_emitted(&prog);
                if !legacy_eq(got, want.to_bits()) {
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

/// A computed denormal facing a computed infinity: the console flushes the denormal and answers
/// `+0.0` (`mul`) or `0 + d` (`mad`); the old `x == 0.0` test answered `inf`. The archive case is
/// `MSNC_VS_Cable` (c5826526b62595ae): `rsq(0) * 0x0001bf8a`, positions NaN in 909 mesh programs.
#[test]
fn legacy_ops_flush_a_denormal_facing_an_infinity() {
    for (x, y) in [(0x7f80_0000, 0x0001_bf8a), (0x8000_0001, 0xff80_0000), (0x007f_ffff, 0x7fc0_0000)] {
        let (mut prog, _) = operand(4, 6, x, true);
        prog.extend(operand(5, 7, y, true).0);
        prog.push(vop3(0x107, DST, [V4, V5, 0]));
        assert_eq!(run_emitted(&prog), 0, "mul({x:#x}, {y:#x})");
        let (mut prog, _) = operand(4, 6, x, true);
        prog.extend(operand(5, 7, y, true).0);
        prog.push(mov(2, 1.5f32.to_bits()));
        prog.push(vop3(0x140, DST, [V4, V5, V2]));
        assert_eq!(run_emitted(&prog), 1.5f32.to_bits(), "mad({x:#x}, {y:#x}, 1.5)");
    }
}
