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
    if is_denormal(x) { 0.0f32.copysign(x) } else { x }
}

/// `v_mul_legacy_f32`: `a * b` with denormal inputs and a denormal result
/// flushed to (signed) zero. Every other input multiplies exactly as
/// `v_mul_f32` does.
pub fn mul_legacy(a: f32, b: f32) -> f32 {
    flushed(flushed(a) * flushed(b))
}

/// The VOP3 `clamp` bit: the result limited to `0.0..=1.0`.
pub fn clamp_01(x: f32) -> f32 {
    min_num(max_num(x, 0.0), 1.0)
}
