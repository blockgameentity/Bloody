//! The float half: the places where "just use the host's `f32`" is wrong.
//!
//! NaN through every arithmetic op, `-0.0` against `+0.0` in min/max and in
//! compare, a denormal into `v_mul_legacy_f32` and `v_mul_f32`, `inf - inf`,
//! the fused-against-unfused multiply-add, and the clamp bit.

use crate::op::Op;
use crate::run::{Operands, Source, run_one};

const NAN: u32 = 0x7fc0_0000;
const PINF: f32 = f32::INFINITY;
const NINF: f32 = f32::NEG_INFINITY;
/// The smallest positive denormal, and 2^-127: denormals both.
const D_MIN: f32 = f32::from_bits(1);
const HALF_MIN_NORMAL: f32 = f32::from_bits(0x0040_0000);

/// Run a vector op at lane 0 and answer its result as `f32`.
fn f(op: Op, args: &[f32]) -> f32 {
    let srcs: Vec<Source> = args.iter().map(|x| Source::of(x.to_bits())).collect();
    f32::from_bits(run_one(op, &Operands::with(&srcs)).vector[0])
}

fn bits(op: Op, args: &[f32]) -> u32 {
    f(op, args).to_bits()
}

/// Whether a float compare holds at lane 0.
fn cmp(op: Op, a: f32, b: f32) -> bool {
    let srcs = [Source::of(a.to_bits()), Source::of(b.to_bits())];
    run_one(op, &Operands::with(&srcs)).vcc & 1 != 0
}

// --- NaN: arithmetic propagates it, min/max does not -----------------------

#[test]
fn every_arithmetic_op_propagates_a_nan() {
    let q = f32::from_bits(NAN);
    for op in [Op::VAddF32, Op::VSubF32, Op::VMulF32, Op::VMulLegacyF32] {
        assert!(f(op, &[q, 1.0]).is_nan(), "{} with NaN src0", op.name());
        assert!(f(op, &[1.0, q]).is_nan(), "{} with NaN src1", op.name());
        assert!(f(op, &[q, q]).is_nan(), "{} with both NaN", op.name());
    }
    // A fused multiply-add propagates from any of its three sources.
    for (args, which) in
        [([q, 1.0, 1.0], 0), ([1.0, q, 1.0], 1), ([1.0, 1.0, q], 2), ([q, q, q], 3)]
    {
        assert!(f(Op::VFmaF32, &args).is_nan(), "v_fma_f32 NaN src{}", which);
        assert!(f(Op::VMadF32, &args).is_nan(), "v_mad_f32 NaN src{}", which);
    }
    // 0 * infinity and infinity - infinity are NaN, not a wrong finite value.
    assert!(f(Op::VMulF32, &[0.0, PINF]).is_nan());
    assert!(f(Op::VMulLegacyF32, &[0.0, NINF]).is_nan());
    assert!(f(Op::VSubF32, &[PINF, PINF]).is_nan());
    assert!(f(Op::VAddF32, &[PINF, NINF]).is_nan());
    assert!(f(Op::VMadF32, &[PINF, 0.0, 1.0]).is_nan());
}

#[test]
fn min_and_max_ignore_one_nan_and_keep_two() {
    let q = f32::from_bits(NAN);
    // minNum/maxNum: the other operand, either way round.
    assert_eq!(f(Op::VMinF32, &[q, 1.0]), 1.0);
    assert_eq!(f(Op::VMinF32, &[1.0, q]), 1.0);
    assert_eq!(f(Op::VMaxF32, &[q, 1.0]), 1.0);
    assert_eq!(f(Op::VMaxF32, &[1.0, q]), 1.0);
    assert_eq!(f(Op::VMinF32, &[q, NINF]), NINF);
    // Both NaN: the NaN survives.
    assert!(f(Op::VMinF32, &[q, q]).is_nan());
    assert!(f(Op::VMaxF32, &[q, q]).is_nan());
    // ... and neither NaN leaks a wrong finite answer into the clamp.
    let out = f(Op::VMinF32, &[q, 0.5]);
    assert_eq!(out.to_bits(), 0.5f32.to_bits());
}

// --- -0.0 is below +0.0 for min/max, equal for compare ---------------------

#[test]
fn min_and_max_order_the_two_zeroes() {
    // The sign of the answer is the whole test: `==` cannot see it.
    assert_eq!(bits(Op::VMinF32, &[0.0, -0.0]), (-0.0f32).to_bits());
    assert_eq!(bits(Op::VMinF32, &[-0.0, 0.0]), (-0.0f32).to_bits());
    assert_eq!(bits(Op::VMaxF32, &[0.0, -0.0]), 0.0f32.to_bits());
    assert_eq!(bits(Op::VMaxF32, &[-0.0, 0.0]), 0.0f32.to_bits());
    // Rust's own `f32::min` leaves this to the host, which is why the oracle
    // writes it out; the oracle's answer is the one asserted here.
    assert_eq!(bits(Op::VAddF32, &[-0.0, -0.0]), (-0.0f32).to_bits());
    assert_eq!(bits(Op::VMulF32, &[-1.0, 0.0]), (-0.0f32).to_bits());
}

#[test]
fn compares_see_the_two_zeroes_as_equal() {
    for lhs in [0.0f32, -0.0] {
        for rhs in [0.0f32, -0.0] {
            assert!(cmp(Op::VCmpEqF32, lhs, rhs));
            assert!(cmp(Op::VCmpLeF32, lhs, rhs));
            assert!(cmp(Op::VCmpGeF32, lhs, rhs));
            assert!(!cmp(Op::VCmpLtF32, lhs, rhs), "-0.0 is not above +0.0 either");
            assert!(!cmp(Op::VCmpGtF32, lhs, rhs));
            assert!(!cmp(Op::VCmpLgF32, lhs, rhs));
        }
    }
}

// --- the whole f32 predicate table, pinned on a NaN ------------------------

#[test]
fn a_nan_makes_every_ordered_predicate_false() {
    let q = f32::from_bits(NAN);
    for (op, want) in [
        (Op::VCmpFF32, false),
        (Op::VCmpLtF32, false),
        (Op::VCmpEqF32, false),
        (Op::VCmpLeF32, false),
        (Op::VCmpGtF32, false),
        (Op::VCmpLgF32, false), // ordered not-equal: a NaN is neither
        (Op::VCmpGeF32, false),
        (Op::VCmpOF32, false),
        (Op::VCmpUF32, true),
        (Op::VCmpNgeF32, true),
        (Op::VCmpNlgF32, true),
        (Op::VCmpNgtF32, true),
        (Op::VCmpNleF32, true),
        (Op::VCmpNeqF32, true),
        (Op::VCmpNltF32, true),
        (Op::VCmpTF32, true),
    ] {
        assert_eq!(cmp(op, q, 1.0), want, "{} with NaN src0", op.name());
        assert_eq!(cmp(op, 1.0, q), want, "{} with NaN src1", op.name());
    }
    // The same rows on ordinary values, so a transposition fails here too.
    assert!(cmp(Op::VCmpLtF32, 1.0, 2.0) && !cmp(Op::VCmpLtF32, 2.0, 1.0));
    assert!(cmp(Op::VCmpNltF32, 2.0, 1.0) && !cmp(Op::VCmpNltF32, 1.0, 2.0));
    assert!(cmp(Op::VCmpLgF32, 1.0, 2.0) && !cmp(Op::VCmpLgF32, 1.0, 1.0));
    assert!(cmp(Op::VCmpNeqF32, 1.0, 2.0) && !cmp(Op::VCmpNeqF32, 1.0, 1.0));
    assert!(cmp(Op::VCmpOF32, NINF, PINF) && !cmp(Op::VCmpUF32, NINF, PINF));
    // A `v_cmpx_*` narrows EXEC to the held lanes.
    let srcs = [Source::of(1.0f32.to_bits()), Source::of(2.0f32.to_bits())];
    let out = run_one(Op::VCmpxLtF32, &Operands::with(&srcs).exec(0b111));
    assert_eq!(out.exec, 0b111);
    let out = run_one(Op::VCmpxGtF32, &Operands::with(&srcs).exec(0b111));
    assert_eq!(out.exec, 0);
}

// --- denormals: flushed by the legacy multiply only ------------------------

#[test]
fn legacy_multiply_flushes_denormals_and_plain_multiply_does_not() {
    // A denormal input: exact in `v_mul_f32`, zero in `v_mul_legacy_f32`.
    assert_eq!(bits(Op::VMulF32, &[HALF_MIN_NORMAL, 1.0]), HALF_MIN_NORMAL.to_bits());
    assert_eq!(bits(Op::VMulLegacyF32, &[HALF_MIN_NORMAL, 1.0]), 0);
    assert_eq!(bits(Op::VMulLegacyF32, &[1.0, D_MIN]), 0);
    // The flush keeps the sign of -0.0.
    assert_eq!(bits(Op::VMulLegacyF32, &[-HALF_MIN_NORMAL, 1.0]), (-0.0f32).to_bits());
    // A denormal *result*: the smallest normal halved, from normal inputs.
    assert_eq!(bits(Op::VMulF32, &[f32::MIN_POSITIVE, 0.5]), HALF_MIN_NORMAL.to_bits());
    assert_eq!(bits(Op::VMulLegacyF32, &[f32::MIN_POSITIVE, 0.5]), 0);
    // Everything else multiplies the same in both.
    assert_eq!(bits(Op::VMulLegacyF32, &[3.0, 4.0]), bits(Op::VMulF32, &[3.0, 4.0]));
    assert!(f(Op::VMulLegacyF32, &[PINF, 2.0]).is_infinite());
}

// --- fma rounds once, mad rounds twice ------------------------------------

#[test]
fn fma_is_fused_and_mad_is_not() {
    // (1 + 2^-23) * (1 - 2^-24) = 1 + 2^-24 - 2^-47, which is not an f32: the
    // unfused multiply rounds it to 1.0 and the subtraction cancels to +0.0,
    // while the fused one cancels first and keeps 2^-24 - 2^-47.
    let a = f32::from_bits(0x3f80_0001);
    let b = f32::from_bits(0x3f7f_ffff);
    let fused = f(Op::VFmaF32, &[a, b, -1.0]);
    let split = f(Op::VMadF32, &[a, b, -1.0]);
    assert_eq!(fused.to_bits(), 0x337f_fffe, "2^-24 - 2^-47");
    assert_eq!(split.to_bits(), 0, "the product rounded to 1.0, then to +0.0");
    assert_ne!(fused, split);
    // The two against Rust's own expressions, which is the same claim.
    assert_eq!(fused.to_bits(), a.mul_add(b, -1.0).to_bits());
    assert_eq!(split.to_bits(), (a * b - 1.0).to_bits());
    // Where the product is exact anyway, the two agree.
    assert_eq!(f(Op::VFmaF32, &[2.0, 3.0, 1.0]), f(Op::VMadF32, &[2.0, 3.0, 1.0]));
    assert_eq!(f(Op::VFmaF32, &[2.0, 3.0, 1.0]), 7.0);
    // The accumulator's own sign survives: -0.0 + 0.0 is +0.0.
    assert_eq!(f(Op::VFmaF32, &[0.0, 2.0, -0.0]).to_bits(), 0);
}

// --- the VOP3 clamp bit ---------------------------------------------------

#[test]
fn the_clamp_bit_limits_a_float_result_to_0_1() {
    let clamped = |op, args: &[f32]| {
        let srcs: Vec<Source> = args.iter().map(|x| Source::of(x.to_bits())).collect();
        f32::from_bits(run_one(op, &Operands::with(&srcs).with_clamp(true)).vector[0])
    };
    assert_eq!(clamped(Op::VAddF32, &[2.0, 2.0]), 1.0);
    assert_eq!(clamped(Op::VAddF32, &[2.0, 2.0]).to_bits(), 1.0f32.to_bits());
    assert_eq!(clamped(Op::VSubF32, &[1.0, 3.0]).to_bits(), 0.0f32.to_bits());
    assert_eq!(clamped(Op::VMulF32, &[0.5, 0.5]), 0.25, "inside the range: untouched");
    assert_eq!(clamped(Op::VMulLegacyF32, &[0.5, 0.5]), 0.25);
    // Cleared, the same instruction answers what it computed.
    assert_eq!(f(Op::VAddF32, &[2.0, 2.0]), 4.0);
}
