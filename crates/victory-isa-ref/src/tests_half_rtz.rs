//! [`crate::half::to_f16_bits_rtz`] (`v_cvt_pkrtz_f16_f32`) against hand-worked
//! halves, beside the nearest-even [`crate::half::to_f16_bits`] where the two differ.

use crate::half::{to_f16_bits, to_f16_bits_rtz};

#[test]
fn toward_zero_truncates_the_significand() {
    assert_eq!(to_f16_bits_rtz(1.0, true), 0x3c00);
    // 1 + 2^-10 is a half; 1 + 2^-10 + 2^-11 is a tie: nearest-even goes up, toward zero down.
    assert_eq!(to_f16_bits_rtz(1.0 + 2f32.powi(-10), true), 0x3c01);
    let tie = 1.0 + 2f32.powi(-10) + 2f32.powi(-11);
    assert_eq!(to_f16_bits_rtz(tie, true), 0x3c01);
    assert_eq!(to_f16_bits(tie, true), 0x3c02);
    // Just under 2.0 truncates to the largest half below 2.
    assert_eq!(to_f16_bits_rtz(2.0 - 2f32.powi(-20), true), 0x3fff);
    assert_eq!(to_f16_bits_rtz(-1.5, true), 0xbe00);
}

#[test]
fn toward_zero_never_overflows_to_infinity() {
    assert_eq!(to_f16_bits_rtz(65504.0, true), 0x7bff);
    assert_eq!(to_f16_bits_rtz(65519.0, true), 0x7bff);
    assert_eq!(to_f16_bits_rtz(70000.0, true), 0x7bff);
    assert_eq!(to_f16_bits(70000.0, true), 0x7c00);
    assert_eq!(to_f16_bits_rtz(-1.0e30, true), 0xfbff);
    assert_eq!(to_f16_bits_rtz(f32::INFINITY, true), 0x7c00);
    assert_eq!(to_f16_bits_rtz(f32::NEG_INFINITY, true), 0xfc00);
}

#[test]
fn toward_zero_on_the_subnormal_grid() {
    assert_eq!(to_f16_bits_rtz(2f32.powi(-14), true), 0x0400);
    assert_eq!(to_f16_bits_rtz(2f32.powi(-15), true), 0x0200);
    assert_eq!(to_f16_bits_rtz(2f32.powi(-24), true), 0x0001);
    assert_eq!(to_f16_bits_rtz(2f32.powi(-25), true), 0x0000);
    // 1.5 * 2^-24: toward zero 1, nearest-even 2.
    assert_eq!(to_f16_bits_rtz(1.5 * 2f32.powi(-24), true), 0x0001);
    assert_eq!(to_f16_bits(1.5 * 2f32.powi(-24), true), 0x0002);
    // (2^-14 - 2^-24) + 2^-30: truncated to the largest subnormal.
    assert_eq!(to_f16_bits_rtz(2f32.powi(-14) - 2f32.powi(-24) + 2f32.powi(-30), true), 0x03ff);
    assert_eq!(to_f16_bits_rtz(-0.0, true), 0x8000);
    // An `f32` subnormal input is a zero of its sign.
    assert_eq!(to_f16_bits_rtz(-f32::from_bits(1), true), 0x8000);
}
