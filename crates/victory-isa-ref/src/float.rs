//! The IEEE-754 rules the console's float ops need and Rust's `f32` does not
//! give directly.
//!
//! Three of them, and the first is why this module exists at all:
//!
//! - **`min`/`max` are `minNum`/`maxNum`, not Rust's `f32::min`.** The manual's
//!   `v_min_f32` answers the other operand when one is NaN (and NaN only when
//!   both are), and it orders `-0.0` below `+0.0`. `f32::min` also ignores a
//!   single NaN, but the tie between `-0.0` and `+0.0` is left to the host: it
//!   is whichever of the two the intrinsic expands to, which differs by target
//!   and by optimisation level, and its documentation says so. An oracle that
//!   inherited that would be testing the host's choice rather than the
//!   hardware's, so both are written out here on `<`/`>` -- IEEE ordered
//!   compares, false for a NaN -- plus a sign test for the tie.
//! - **`v_mul_legacy_f32` flushes denormals**, in and out; `v_mul_f32` does not.
//! - **the VOP3 `clamp` bit is `min(1.0, max(0.0, x))`**, composed from those
//!   same two rules, so a NaN clamps to `0.0`.
//!
//! Everything else is exact in Rust: `+`, `-`, `*` and `mul_add` round once, to
//! nearest-even, as the manual says. There is no fast-math here: nothing may be
//! reassociated, and only the fused forms fuse.

/// `minNum`: the smaller of two, a NaN ignored unless both are, and `-0.0`
/// below `+0.0`.
pub fn min_num(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a < b {
        return a;
    }
    if b < a {
        return b;
    }
    // Equal: only zero's sign is interesting, and the negative one wins.
    if a.is_sign_negative() { a } else { b }
}

/// `maxNum`: the larger of two, a NaN ignored unless both are, and `+0.0`
/// above `-0.0`.
pub fn max_num(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a > b {
        return a;
    }
    if b > a {
        return b;
    }
    if b.is_sign_negative() { a } else { b }
}

/// A non-zero value below the smallest normal magnitude: a denormal.
fn is_denormal(x: f32) -> bool {
    x != 0.0 && x.abs() < f32::MIN_POSITIVE
}

/// A denormal replaced by a zero of the same sign.
fn flushed(x: f32) -> f32 {
    if is_denormal(x) {
        0.0f32.copysign(x)
    } else {
        x
    }
}

/// `v_mul_legacy_f32`: DX9 legacy multiply: **`+0.0` whenever either operand is
/// a zero**, whatever the other is (finite, `Inf`, `NaN`) and whatever the zero's
/// sign. This is the rule LLVM AMDGPU folds `llvm.amdgcn.fmul.legacy` by
/// (InstCombine: a zero operand gives `ConstantFP::getZero`, i.e. `+0.0`).
/// Denormal inputs and results are flushed to signed zero.
pub fn mul_legacy(a: f32, b: f32) -> f32 {
    let a = flushed(a);
    let b = flushed(b);
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    flushed(a * b)
}

/// The exponent half of `frexp(x)`: the `e` with `x == mant * 2^e` and
/// `|mant|` in `[0.5, 1)`, as an `i32`.
///
/// `v_frexp_exp_i32_f32` answers zero for a zero, a NaN and an infinity, and
/// the manual's own row for a subnormal is its real exponent (a subnormal is
/// no more special here than it is to `frexp` in C), so that is what this
/// returns: `-149` for the smallest one.
pub fn frexp_exp(x: f32) -> i32 {
    if !x.is_finite() || x == 0.0 {
        return 0;
    }
    if x.abs() < f32::MIN_POSITIVE {
        // Scale into the normal range first: the biased exponent of a
        // subnormal is zero and carries no information, and multiplying by
        // `2^23` moves the smallest subnormal to the smallest normal.
        let scaled = x * f32::from_bits(0x4b00_0000);
        return frexp_exp(scaled) - 23;
    }
    (x.to_bits() >> 23 & 0xff) as i32 - 126
}

/// The mantissa half of `frexp(x)`: what is left after the exponent is taken
/// out, `|mant|` in `[0.5, 1)`, with the sign of `x`.
///
/// Written as a product by a power of two held in `f64`, so neither factor can
/// overflow or lose a bit: the result is one of `x`'s own significand bits
/// moved, so it is exact.
pub fn frexp_mant(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let exp = frexp_exp(x);
    // `2^-exp` as an `f64`: the exponent stays in `895..=1172`, always normal.
    let scale = f64::from_bits(((1023 - i64::from(exp)) as u64) << 52);
    (f64::from(x) * scale) as f32
}

/// `v_ldexp_f32 value, exponent`: `value * 2^exponent`.
///
/// The scaling is done in `f64`, where `value` is exact and a power of two
/// within `2^+-300` is exact, so the only rounding is the one onto `f32` — an
/// infinity above the range and a zero (or a subnormal) below it. The exponent
/// is a count, not an `f32`'s biased exponent field: a count past either end
/// saturates instead of wrapping into the other one.
pub fn ldexp(value: f32, exponent: i32) -> f32 {
    if value.is_nan() || value == 0.0 {
        return value;
    }
    let power = exponent.clamp(-300, 300);
    let scale = f64::from_bits(((1023 + i64::from(power)) as u64) << 52);
    (f64::from(value) * scale) as f32
}

/// The VOP3 `clamp` bit: the result limited to `0.0..=1.0`.
pub fn clamp_01(x: f32) -> f32 {
    min_num(max_num(x, 0.0), 1.0)
}
