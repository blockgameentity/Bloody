//! `v_fract_*` stays below 1.0 and `v_sin_*`/`v_cos_*` reduce whole turns
//! first, as the hardware does (`Emitter::fract_below_one`,
//! `Emitter::sin_cos_turns`; vodka's `fract` and `trig_turns`).

use super::tests_valu::{V0, mov_f, run, vop1};

const FRACT: u32 = 0x20;
const SIN: u32 = 0x35;
const COS: u32 = 0x36;

fn one(op: u32, x: f32) -> u32 {
    run(&[mov_f(0, x), vop1(op, 1, V0)]).v(1)
}

#[test]
fn fract_of_a_tiny_negative_is_below_one() {
    // -1e-9 - floor(-1e-9) = 1 - 1e-9, which rounds to 1.0 in f32.
    assert_eq!(one(FRACT, -1e-9), 0x3F7F_FFFF);
    assert_eq!(one(FRACT, -0.0), 0);
    assert_eq!(f32::from_bits(one(FRACT, 1.25)), 0.25);
    assert_eq!(f32::from_bits(one(FRACT, -0.25)), 0.75);
    assert!(f32::from_bits(one(FRACT, f32::NAN)).is_nan(), "NaN stays NaN");
}

#[test]
fn sine_and_cosine_take_whole_turns_off_first() {
    // Exact zeros at a half turn (sine) and a quarter turn (cosine).
    assert_eq!(one(SIN, 0.5), 0);
    assert_eq!(one(SIN, -0.5), 0);
    assert_eq!(one(COS, 0.25), 0);
    assert_eq!(one(COS, 0.75), 0);
    // A large angle keeps its fraction: 1,000,000.25 turns is a quarter turn
    // (1e6 * 2 pi rounded first is about 6.3e6 radians, off by a whole ulp of it).
    assert!((f32::from_bits(one(SIN, 1_000_000.25)) - 1.0).abs() < 1e-6);
    assert!((f32::from_bits(one(COS, 1_000_000.5)) + 1.0).abs() < 1e-6);
    // -0 passes unreduced.
    assert_eq!(one(SIN, -0.0), 0x8000_0000);
    assert!((f32::from_bits(one(SIN, 0.25)) - 1.0).abs() < 1e-6);
    assert!(f32::from_bits(one(SIN, f32::INFINITY)).is_nan());
}
