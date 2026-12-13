//! The float half: the places where "just use the host's `f32`" is wrong.
//!
//! NaN through every arithmetic op, `-0.0` against `+0.0` in min/max and in
//! compare, a denormal into `v_mul_legacy_f32` and `v_mul_f32`, `inf - inf`,
//! the fused-against-unfused multiply-add, and the clamp bit.

use crate::op::Op;
use crate::run::{Operands, Source, run_one, run_wave};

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
    for (args, which) in [
        ([q, 1.0, 1.0], 0),
        ([1.0, q, 1.0], 1),
        ([1.0, 1.0, q], 2),
        ([q, q, q], 3),
    ] {
        assert!(f(Op::VFmaF32, &args).is_nan(), "v_fma_f32 NaN src{}", which);
        assert!(f(Op::VMadF32, &args).is_nan(), "v_mad_f32 NaN src{}", which);
    }
    // 0 * infinity and infinity - infinity are NaN for IEEE ops; DX9 legacy
    // multiply defines `0.0 * +/-Inf == +0.0` and `0.0 * NaN == +0.0`.
    assert!(f(Op::VMulF32, &[0.0, PINF]).is_nan());
    assert_eq!(f(Op::VMulLegacyF32, &[0.0, NINF]), 0.0);
    assert_eq!(f(Op::VMulLegacyF32, &[0.0, q]), 0.0);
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
            assert!(
                !cmp(Op::VCmpLtF32, lhs, rhs),
                "-0.0 is not above +0.0 either"
            );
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
    assert_eq!(
        bits(Op::VMulF32, &[HALF_MIN_NORMAL, 1.0]),
        HALF_MIN_NORMAL.to_bits()
    );
    assert_eq!(bits(Op::VMulLegacyF32, &[HALF_MIN_NORMAL, 1.0]), 0);
    assert_eq!(bits(Op::VMulLegacyF32, &[1.0, D_MIN]), 0);
    // A flushed operand is a zero, and a zero operand gives +0.0 whatever its
    // sign (LLVM folds `amdgcn.fmul.legacy` of a zero to `+0.0`); so does a
    // plain zero times a finite value.
    assert_eq!(bits(Op::VMulLegacyF32, &[-HALF_MIN_NORMAL, 1.0]), 0);
    assert_eq!(bits(Op::VMulLegacyF32, &[0.0, -3.0]), 0);
    assert_eq!(bits(Op::VMulLegacyF32, &[-0.0, 3.0]), 0);
    assert_eq!(bits(Op::VMulLegacyF32, &[-0.0, -0.0]), 0);
    // A denormal *result*: the smallest normal halved, from normal inputs.
    assert_eq!(
        bits(Op::VMulF32, &[f32::MIN_POSITIVE, 0.5]),
        HALF_MIN_NORMAL.to_bits()
    );
    assert_eq!(bits(Op::VMulLegacyF32, &[f32::MIN_POSITIVE, 0.5]), 0);
    // Everything else multiplies the same in both.
    assert_eq!(
        bits(Op::VMulLegacyF32, &[3.0, 4.0]),
        bits(Op::VMulF32, &[3.0, 4.0])
    );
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
    assert_eq!(
        split.to_bits(),
        0,
        "the product rounded to 1.0, then to +0.0"
    );
    assert_ne!(fused, split);
    // The two against Rust's own expressions, which is the same claim.
    assert_eq!(fused.to_bits(), a.mul_add(b, -1.0).to_bits());
    assert_eq!(split.to_bits(), (a * b - 1.0).to_bits());
    // Where the product is exact anyway, the two agree.
    assert_eq!(
        f(Op::VFmaF32, &[2.0, 3.0, 1.0]),
        f(Op::VMadF32, &[2.0, 3.0, 1.0])
    );
    assert_eq!(f(Op::VFmaF32, &[2.0, 3.0, 1.0]), 7.0);
    // The accumulator's own sign survives: -0.0 + 0.0 is +0.0.
    assert_eq!(f(Op::VFmaF32, &[0.0, 2.0, -0.0]).to_bits(), 0);
}

// --- frexp: the pair that multiplies back ---------------------------------

/// The mantissa and the exponent of one `f32`, through the two instructions.
fn frexp(x: f32) -> (u32, i32) {
    let mant = run_one(
        Op::VFrexpMantF32,
        &Operands::with(&[Source::of(x.to_bits())]),
    )
    .vector[0];
    let exp = run_one(
        Op::VFrexpExpI32F32,
        &Operands::with(&[Source::of(x.to_bits())]),
    )
    .vector[0];
    (mant, exp as i32)
}

#[test]
fn frexp_splits_a_value_into_mant_and_exponent() {
    // The manual's pairs, as bits: the mantissa is the significand with the
    // exponent taken out, so it is exact and in [0.5, 1) in magnitude.
    for (x, mant, exp) in [
        (1.0f32, 0.5f32, 1),
        (2.0, 0.5, 2),
        (3.0, 0.75, 2),
        (-3.0, -0.75, 2),
        (0.5, 0.5, 0),
        (0.1, f32::from_bits(0x3f4c_cccd), -3),
        (f32::MAX, f32::from_bits(0x3f7f_ffff), 128),
        (f32::MIN_POSITIVE, 0.5, -125),
        // A subnormal: the hardware's own exponent for it, not a flush and
        // not the zero its biased field would say.
        (f32::from_bits(0x0040_0000), 0.5, -126),
        (f32::from_bits(1), 0.5, -148),
    ] {
        assert_eq!(frexp(x), (mant.to_bits(), exp), "frexp({x:e})");
        // The pair multiplies back exactly, which is the whole contract. In
        // `f64` the power of two is exact and so is the product, so the only
        // rounding is back onto `f32`.
        let back = (f64::from(mant) * f64::powi(2.0, exp)) as f32;
        assert_eq!(back.to_bits(), x.to_bits(), "mant * 2^exp for {x:e}");
    }
}

#[test]
fn frexp_of_zero_nan_and_infinity() {
    for x in [0.0f32, -0.0] {
        let (mant, exp) = frexp(x);
        assert_eq!(exp, 0, "a zero has exponent zero");
        assert_eq!(mant, x.to_bits(), "and keeps its own sign");
    }
    for x in [f32::INFINITY, f32::NEG_INFINITY] {
        let (mant, exp) = frexp(x);
        assert_eq!(exp, 0);
        assert_eq!(mant, x.to_bits(), "an infinity is not split");
    }
    let (mant, exp) = frexp(f32::from_bits(NAN));
    assert_eq!(exp, 0);
    assert!(f32::from_bits(mant).is_nan());
}

// --- ldexp: the exponent is a count, not a biased field -------------------

fn ldexp_of(value: f32, exponent: u32) -> f32 {
    f32::from_bits(
        run_one(
            Op::VLdexpF32,
            &Operands::with(&[Source::of(value.to_bits()), Source::of(exponent)]),
        )
        .vector[0],
    )
}

#[test]
fn ldexp_scales_by_a_power_of_two() {
    assert_eq!(ldexp_of(1.0, 3).to_bits(), 8.0f32.to_bits());
    assert_eq!(ldexp_of(1.0, 0).to_bits(), 1.0f32.to_bits());
    assert_eq!(ldexp_of(3.0, 4).to_bits(), 48.0f32.to_bits());
    // A negative count, as the two's complement word a shader would pass.
    assert_eq!(ldexp_of(1.0, (-1i32) as u32).to_bits(), 0.5f32.to_bits());
    assert_eq!(
        ldexp_of(1.0, (-149i32) as u32).to_bits(),
        f32::from_bits(1).to_bits()
    );
    // Past the top of the range: an infinity, and past the bottom: a zero.
    assert_eq!(ldexp_of(1.0, 128), f32::INFINITY);
    assert_eq!(ldexp_of(1.0, (-150i32) as u32), 0.0);
    // The count does not wrap: a count of 512 does not shift back down.
    assert_eq!(ldexp_of(1.0, 512), f32::INFINITY);
    assert_eq!(ldexp_of(1.0, (-512i32) as u32), 0.0);
    // A zero, a NaN and an infinity pass through.
    assert_eq!(ldexp_of(0.0, 5).to_bits(), 0.0f32.to_bits());
    assert_eq!(ldexp_of(-0.0, 5).to_bits(), (-0.0f32).to_bits());
    assert_eq!(ldexp_of(f32::INFINITY, (-5i32) as u32), f32::INFINITY);
    assert!(ldexp_of(f32::from_bits(NAN), 5).is_nan());
    // A denormal in, a normal out: exact, because the scale is exact.
    assert_eq!(
        ldexp_of(f32::from_bits(1), 23).to_bits(),
        f32::MIN_POSITIVE.to_bits(),
        "the smallest subnormal scaled into the normals"
    );
    // frexp then ldexp puts the value back, over the interesting ones.
    for x in [1.0f32, -3.0, f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)] {
        let (mant, exp) = frexp(x);
        let back = ldexp_of(f32::from_bits(mant), exp as u32);
        assert_eq!(back.to_bits(), x.to_bits(), "round trip {x:e}");
    }
}

// --- med3/min3/max3 on floats ---------------------------------------------

fn med3(op: Op, a: f32, b: f32, c: f32) -> f32 {
    let sources = [
        Source::of(a.to_bits()),
        Source::of(b.to_bits()),
        Source::of(c.to_bits()),
    ];
    f32::from_bits(run_one(op, &Operands::with(&sources)).vector[0])
}

#[test]
fn float_median_of_three() {
    assert_eq!(med3(Op::VMed3F32, 1.0, 2.0, 3.0), 2.0);
    assert_eq!(med3(Op::VMed3F32, 3.0, 1.0, 2.0), 2.0);
    assert_eq!(med3(Op::VMed3F32, 2.0, 2.0, 1.0), 2.0);
    assert_eq!(med3(Op::VMed3F32, -1.0, 0.0, 1.0), 0.0);
    // A NaN is dropped by minNum/maxNum, so it is never the median unless it
    // is in every operand.
    assert_eq!(med3(Op::VMed3F32, f32::from_bits(NAN), 1.0, 2.0), 1.0);
    // With a NaN the ISA gives `v_min3_f32`, the smallest number, wherever the NaN sits
    // (vodka `Lower::med3`; a plain median would give 1.0, 2.0 and 1.0 here).
    assert_eq!(med3(Op::VMed3F32, 0.0, 1.0, f32::from_bits(NAN)), 0.0);
    assert_eq!(med3(Op::VMed3F32, f32::from_bits(NAN), 2.0, 1.0), 1.0);
    assert_eq!(med3(Op::VMed3F32, 2.0, f32::from_bits(NAN), 1.0), 1.0);
    assert!(
        med3(
            Op::VMed3F32,
            f32::from_bits(NAN),
            f32::from_bits(NAN),
            f32::from_bits(NAN)
        )
        .is_nan()
    );
    // A NaN in any slot makes it min3 of the rest (ISA manual V_MED3_F32).
    let nan = f32::from_bits(NAN);
    assert_eq!(med3(Op::VMed3F32, 1.0, 5.0, nan), 1.0);
    assert_eq!(med3(Op::VMed3F32, 5.0, nan, 1.0), 1.0);
    assert_eq!(med3(Op::VMed3F32, nan, 5.0, 1.0), 1.0);
    // -0.0 sorts below +0.0 throughout.
    assert_eq!(
        med3(Op::VMed3F32, -0.0, 0.0, 1.0).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        med3(Op::VMed3F32, -1.0, -0.0, 0.0).to_bits(),
        (-0.0f32).to_bits()
    );
    // min3/max3, the same two rules composed.
    assert_eq!(med3(Op::VMin3F32, 2.0, -1.0, 3.0), -1.0);
    assert_eq!(med3(Op::VMax3F32, 2.0, -1.0, 3.0), 3.0);
    assert_eq!(med3(Op::VMin3F32, f32::from_bits(NAN), -1.0, PINF), -1.0);
    assert_eq!(med3(Op::VMax3F32, f32::from_bits(NAN), -1.0, PINF), PINF);
}

// --- the wave-level entry point for the float ops -------------------------

#[test]
fn the_new_float_ops_run_over_a_whole_wave() {
    // A `v_frexp_*` pair leaves the lanes outside EXEC alone, and answers the
    // exponent as a signed word in the low bits.
    let x = Source {
        scalar: 0,
        lanes: [0x4000_0000; 64],
        high: [0; 64],
    };
    let out = run_wave(Op::VFrexpExpI32F32, &Operands::with(&[x]).exec(0b11), 32);
    assert_eq!(out.vector[0], 2, "2.0 has exponent 2");
    assert_eq!(out.vector[1], 2);
    assert_eq!(out.vector[2], 0x4000_0000, "lane 2 does not execute");
    // A wave32 cannot touch a lane above 31, whatever EXEC says.
    let out = run_wave(Op::VFrexpExpI32F32, &Operands::with(&[x]).exec(1 << 40), 32);
    assert_eq!(out.vector[40], 0x4000_0000);
    // `v_ldexp_f32` at every lane of a wave64 (`src0 = value, src1 = exponent`).
    let value = Source::of(1.0f32.to_bits());
    let shift = Source::of(4);
    let out = run_wave(Op::VLdexpF32, &Operands::with(&[value, shift]), 64);
    assert!(out.vector.iter().all(|&word| word == 16.0f32.to_bits()));
}

// --- the VOP3 clamp bit ---------------------------------------------------

#[test]
fn the_clamp_bit_limits_a_float_result_to_0_1() {
    let clamped = |op, args: &[f32]| {
        let srcs: Vec<Source> = args.iter().map(|x| Source::of(x.to_bits())).collect();
        f32::from_bits(run_one(op, &Operands::with(&srcs).with_clamp(true)).vector[0])
    };
    assert_eq!(clamped(Op::VAddF32, &[2.0, 2.0]), 1.0);
    assert_eq!(
        clamped(Op::VAddF32, &[2.0, 2.0]).to_bits(),
        1.0f32.to_bits()
    );
    assert_eq!(
        clamped(Op::VSubF32, &[1.0, 3.0]).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        clamped(Op::VMulF32, &[0.5, 0.5]),
        0.25,
        "inside the range: untouched"
    );
    assert_eq!(clamped(Op::VMulLegacyF32, &[0.5, 0.5]), 0.25);
    // Cleared, the same instruction answers what it computed.
    assert_eq!(f(Op::VAddF32, &[2.0, 2.0]), 4.0);
    // The new float ops take the same bit.
    assert_eq!(clamped(Op::VMed3F32, &[0.0, 0.5, 2.0]), 0.5);
    assert_eq!(
        clamped(Op::VMax3F32, &[0.0, 0.5, 2.0]),
        1.0,
        "clamped to 1.0"
    );
    let out = run_one(
        Op::VFrexpMantF32,
        &Operands::with(&[Source::of(3.0f32.to_bits())]).with_clamp(true),
    );
    assert_eq!(out.vector[0], 0.75f32.to_bits());
}

#[test]
fn class_selects_one_of_ten_classes_by_mask_bit() {
    let probes: [(u32, u32); 10] = [
        (0x7f80_0001, 0), // signaling NaN
        (NAN, 1),
        (NINF.to_bits(), 2),
        ((-1.5f32).to_bits(), 3),
        ((-D_MIN).to_bits(), 4),
        ((-0.0f32).to_bits(), 5),
        (0.0f32.to_bits(), 6),
        (D_MIN.to_bits(), 7),
        (1.5f32.to_bits(), 8),
        (PINF.to_bits(), 9),
    ];
    for (value, class) in probes {
        for bit in 0..10u32 {
            let srcs = [Source::of(value), Source::of(1 << bit)];
            let held = run_one(Op::VCmpClassF32, &Operands::with(&srcs)).vcc & 1 != 0;
            assert_eq!(held, bit == class, "{value:#x} against mask bit {bit}");
        }
    }
}

// --- The program's `f32` denormal mode (`FLOAT_MODE[5:4]`) ------------------

/// `op` at lane 0 under the D3D12 mode (`denorm32` 0: flush inputs and results).
fn flushed(op: Op, args: &[f32]) -> u32 {
    let srcs: Vec<Source> = args.iter().map(|x| Source::of(x.to_bits())).collect();
    run_one(op, &Operands::with(&srcs).denorm32(0)).vector[0]
}

#[test]
fn the_d3d_mode_flushes_f32_inputs_and_results() {
    // A denormal result is the zero of its sign: 2^-126 * 0.5 = 2^-127.
    assert_eq!(bits(Op::VMulF32, &[f32::MIN_POSITIVE, 0.5]), HALF_MIN_NORMAL.to_bits());
    assert_eq!(flushed(Op::VMulF32, &[f32::MIN_POSITIVE, 0.5]), 0);
    assert_eq!(flushed(Op::VMulF32, &[-f32::MIN_POSITIVE, 0.5]), 0x8000_0000);
    // A denormal input reads as zero: 2^-127 * 2 is 2^-126 when kept, 0 when flushed.
    assert_eq!(flushed(Op::VMulF32, &[HALF_MIN_NORMAL, 2.0]), 0);
    assert_eq!(flushed(Op::VAddF32, &[D_MIN, 0.0]), 0);
    assert_eq!(flushed(Op::VFmaF32, &[HALF_MIN_NORMAL, 4.0, 0.0]), 0);
    // A compare sees the flushed operand: a denormal equals zero.
    let srcs = [Source::of(D_MIN.to_bits()), Source::of(0)];
    assert_eq!(run_one(Op::VCmpEqF32, &Operands::with(&srcs)).vcc & 1, 0);
    assert_eq!(run_one(Op::VCmpEqF32, &Operands::with(&srcs).denorm32(0)).vcc & 1, 1);
    // A move keeps the bits; normals are untouched.
    assert_eq!(flushed(Op::VMovB32, &[D_MIN]), 1);
    assert_eq!(flushed(Op::VMulF32, &[3.0, 0.5]), 1.5f32.to_bits());
}

#[test]
fn a_mode_can_flush_inputs_or_results_alone() {
    let run = |field: u8, args: [f32; 2]| {
        let srcs = args.map(|x| Source::of(x.to_bits()));
        run_one(Op::VMulF32, &Operands::with(&srcs).denorm32(field)).vector[0]
    };
    // 1: inputs kept, results flushed.
    assert_eq!(run(1, [HALF_MIN_NORMAL, 2.0]), f32::MIN_POSITIVE.to_bits());
    assert_eq!(run(1, [f32::MIN_POSITIVE, 0.5]), 0);
    // 2: inputs flushed, results kept.
    assert_eq!(run(2, [HALF_MIN_NORMAL, 2.0]), 0);
    assert_eq!(run(2, [f32::MIN_POSITIVE, 0.5]), HALF_MIN_NORMAL.to_bits());
}
