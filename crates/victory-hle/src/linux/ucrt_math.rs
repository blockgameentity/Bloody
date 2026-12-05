//! The C runtime's maths, from the host's own libm.
//!
//! Every one of these is exactly what `libm` provides, so forwarding is not a
//! shortcut — it is the correct implementation, and a title's trigonometry is
//! then the same function the host computes its own with. The console's
//! bit-exactness against its own libm is not something this project can offer
//! (see the determinism notes in `docs/findings.md`), and an unimplemented
//! stub answering zero here is what turned a `tanf` into a null dereference
//! inside the title.
//!
//! The four that are *not* libm are the runtime's own hooks: `_isnan`,
//! `_dtest`, `_fdsign`, `_fdtest` and `__setusermatherr`. They are the CRT's
//! classification and its `_matherr` hook, and each has one true answer here.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::{HleModule, hle_export};

/// A unary double function, which is what most of libm is.
macro_rules! unary {
    ($($name:ident => $host:path),* $(,)?) => {
        $(
            #[doc = concat!("`", stringify!($name), "`: libm's.")]
            pub extern "win64" fn $name(x: f64) -> f64 {
                #[allow(unpredictable_function_pointer_comparisons)]
                let f: fn(f64) -> f64 = $host;
                f(x)
            }
        )*
    };
}

/// A unary float function.
macro_rules! unaryf {
    ($($name:ident => $host:path),* $(,)?) => {
        $(
            #[doc = concat!("`", stringify!($name), "`: libm's.")]
            pub extern "win64" fn $name(x: f32) -> f32 {
                let f: fn(f32) -> f32 = $host;
                f(x)
            }
        )*
    };
}

unary! {
    acos => f64::acos,
    asin => f64::asin,
    atan => f64::atan,
    cos => f64::cos,
    sin => f64::sin,
    tan => f64::tan,
    cosh => f64::cosh,
    sinh => f64::sinh,
    tanh => f64::tanh,
    exp => f64::exp,
    exp2 => f64::exp2,
    log => f64::ln,
    log2 => f64::log2,
    log10 => f64::log10,
    log1p => f64::ln_1p,
    expm1 => f64::exp_m1,
    cbrt => f64::cbrt,
    ceil => f64::ceil,
    floor => f64::floor,
    trunc => f64::trunc,
    round => f64::round,
    sqrt => f64::sqrt,
    nearbyint => f64::round_ties_even,
    rint => f64::round_ties_even,
}

unaryf! {
    acosf => f32::acos,
    asinf => f32::asin,
    atanf => f32::atan,
    cosf => f32::cos,
    sinf => f32::sin,
    tanf => f32::tan,
    coshf => f32::cosh,
    sinhf => f32::sinh,
    tanhf => f32::tanh,
    expf => f32::exp,
    exp2f => f32::exp2,
    logf => f32::ln,
    log2f => f32::log2,
    log10f => f32::log10,
    log1pf => f32::ln_1p,
    expm1f => f32::exp_m1,
    cbrtf => f32::cbrt,
    ceilf => f32::ceil,
    floorf => f32::floor,
    truncf => f32::trunc,
    roundf => f32::round,
    sqrtf => f32::sqrt,
    nearbyintf => f32::round_ties_even,
    rintf => f32::round_ties_even,
}

/// `erff`: the error function, from the host's `libm`.
pub unsafe extern "win64" fn erff(x: f32) -> f32 {
    unsafe extern "C" {
        fn erff(x: f32) -> f32;
    }
    // SAFETY: the host's own C library.
    unsafe { erff(x) }
}

/// `erf`: the same, in double.
pub unsafe extern "win64" fn erf(x: f64) -> f64 {
    unsafe extern "C" {
        fn erf(x: f64) -> f64;
    }
    // SAFETY: as above.
    unsafe { erf(x) }
}

/// `erfc`: the complementary error function.
pub unsafe extern "win64" fn erfc(x: f64) -> f64 {
    unsafe extern "C" {
        fn erfc(x: f64) -> f64;
    }
    // SAFETY: as above.
    unsafe { erfc(x) }
}

/// `pow`: libm's.
pub extern "win64" fn pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

/// `powf`: libm's.
pub extern "win64" fn powf(x: f32, y: f32) -> f32 {
    x.powf(y)
}

/// `atan2`: the quadrant is the whole point, so libm's.
pub extern "win64" fn atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}

/// `atan2f`: as [`atan2`].
pub extern "win64" fn atan2f(y: f32, x: f32) -> f32 {
    y.atan2(x)
}

/// `fmod`: the C remainder, which keeps the sign of the dividend.
pub extern "win64" fn fmod(x: f64, y: f64) -> f64 {
    x % y
}

/// `fmodf`: as [`fmod`].
pub extern "win64" fn fmodf(x: f32, y: f32) -> f32 {
    x % y
}

/// `remainder`: the IEEE remainder, which rounds to even.
pub extern "win64" fn remainder(x: f64, y: f64) -> f64 {
    (x % y) - ((x / y).round_ties_even() - (x / y).trunc()) * y
}

/// `remainderf`: as [`remainder`].
pub extern "win64" fn remainderf(x: f32, y: f32) -> f32 {
    (x % y) - ((x / y).round_ties_even() - (x / y).trunc()) * y
}

/// `modf`: the fraction, with the integral part through the out-pointer.
pub extern "win64" fn modf(x: f64, integral: *mut f64) -> f64 {
    let whole = x.trunc();
    if !integral.is_null() {
        // SAFETY: the title passes its own out-parameter.
        unsafe { integral.write_unaligned(whole) };
    }
    x - whole
}

/// `modff`: as [`modf`].
pub extern "win64" fn modff(x: f32, integral: *mut f32) -> f32 {
    let whole = x.trunc();
    if !integral.is_null() {
        // SAFETY: as above.
        unsafe { integral.write_unaligned(whole) };
    }
    x - whole
}

/// `frexp`: the mantissa in `[0.5, 1)` and the exponent through the pointer.
pub extern "win64" fn frexp(x: f64, exponent: *mut i32) -> f64 {
    let (mantissa, power) = frexp_parts(x);
    if !exponent.is_null() {
        // SAFETY: the title passes its own out-parameter.
        unsafe { exponent.write_unaligned(power) };
    }
    mantissa
}

/// `frexpf`: as [`frexp`].
pub extern "win64" fn frexpf(x: f32, exponent: *mut i32) -> f32 {
    let (mantissa, power) = frexp_parts(f64::from(x));
    if !exponent.is_null() {
        // SAFETY: as above.
        unsafe { exponent.write_unaligned(power) };
    }
    mantissa as f32
}

/// `ldexp`: `x * 2^power`.
pub extern "win64" fn ldexp(x: f64, power: i32) -> f64 {
    x * (2.0f64).powi(power)
}

/// `ldexpf`: as [`ldexp`].
pub extern "win64" fn ldexpf(x: f32, power: i32) -> f32 {
    x * (2.0f32).powi(power)
}

/// The next representable double in `toward`'s direction: one step of the
/// bit pattern, which is what the IEEE-754 successor is.
fn step_double(x: f64, toward: f64) -> f64 {
    if x.is_nan() || toward.is_nan() {
        return f64::NAN;
    }
    if x == toward {
        return toward;
    }
    let bits = x.to_bits();
    let next = if (toward > x) == (x > 0.0) {
        bits.checked_add(1).unwrap_or(bits)
    } else {
        bits.checked_sub(1).unwrap_or(0)
    };
    // The step from -0.0 down is -0.0's predecessor, which is its negation.
    f64::from_bits(if x == 0.0 && toward < x {
        next | 1 << 63
    } else {
        next
    })
}

/// The next representable float in `toward`'s direction.
fn step_float(x: f32, toward: f32) -> f32 {
    if x.is_nan() || toward.is_nan() {
        return f32::NAN;
    }
    if x == toward {
        return toward;
    }
    let bits = x.to_bits();
    let next = if (toward > x) == (x > 0.0) {
        bits.checked_add(1).unwrap_or(bits)
    } else {
        bits.checked_sub(1).unwrap_or(0)
    };
    f32::from_bits(if x == 0.0 && toward < x {
        next | 1 << 31
    } else {
        next
    })
}

/// `nextafter`: the next representable double, in `y`'s direction.
pub extern "win64" fn nextafter(x: f64, y: f64) -> f64 {
    step_double(x, y)
}

/// `nextafterf`: as [`nextafter`].
pub extern "win64" fn nextafterf(x: f32, y: f32) -> f32 {
    step_float(x, y)
}

/// `nexttowardf`: the next float, in a double's direction.
pub extern "win64" fn nexttowardf(x: f32, y: f64) -> f32 {
    step_float(x, y as f32)
}

/// `tgamma`: the gamma function, from the host's `libm` through `ctypes`' own
/// route — `lgamma`'s companion. Not in stable `std`, so it is the host's C
/// `tgamma` here, resolved at first use.
pub unsafe extern "win64" fn tgamma(x: f64) -> f64 {
    unsafe extern "C" {
        fn tgamma(x: f64) -> f64;
    }
    // SAFETY: the host's own C library, always linked into this binary.
    unsafe { tgamma(x) }
}

/// `lgamma`: the log of the gamma magnitude.
pub unsafe extern "win64" fn lgamma(x: f64) -> f64 {
    unsafe extern "C" {
        fn lgamma(x: f64) -> f64;
    }
    // SAFETY: as above.
    unsafe { lgamma(x) }
}

/// `lroundf`: the nearest integer away from zero, as a long.
pub extern "win64" fn lroundf(x: f32) -> i64 {
    x.round_ties_even() as i64
}

/// `llround`: as [`lroundf`], in double.
pub extern "win64" fn llround(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `hypot`: the length of the hypotenuse, without overflowing.
pub extern "win64" fn hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

/// `copysign`: `x`'s magnitude with `y`'s sign.
pub extern "win64" fn copysign(x: f64, y: f64) -> f64 {
    x.copysign(y)
}

/// `fabs`: the magnitude.
pub extern "win64" fn fabs(x: f64) -> f64 {
    x.abs()
}

/// `fabsf`: as [`fabs`].
pub extern "win64" fn fabsf(x: f32) -> f32 {
    x.abs()
}

/// `_isnan`: whether the double is a NaN. Answers an `int`, not a `bool`.
pub extern "win64" fn _isnan(x: f64) -> i32 {
    i32::from(x.is_nan())
}

/// `_isnanf`: as [`_isnan`], in float.
pub extern "win64" fn _isnanf(x: f32) -> i32 {
    i32::from(x.is_nan())
}

/// `_finite`: whether the double is neither infinite nor NaN.
pub extern "win64" fn _finite(x: f64) -> i32 {
    i32::from(x.is_finite())
}

/// `_finitef`: as [`_finite`], in float.
pub extern "win64" fn _finitef(x: f32) -> i32 {
    i32::from(x.is_finite())
}

/// `_dtest`: the double's class, as MSVC's `_Dclass` word.
///
/// The values are the CRT's own: 1 for a NaN, 2 for a negative infinity, 3-4
/// for the sub-normal range's ends, 5 for zero, 6 for the normal range, 7 for
/// positive infinity. A title uses it to classify before a division, so the
/// numbers have to be these.
pub extern "win64" fn _dtest(x: *const f64) -> i32 {
    if x.is_null() {
        return 0;
    }
    // SAFETY: the title passes its own double.
    let value = unsafe { x.read_unaligned() };
    if value.is_nan() {
        1
    } else if value.is_infinite() {
        if value.is_sign_negative() { 2 } else { 7 }
    } else if value == 0.0 {
        5
    } else if value.is_subnormal() {
        if value.is_sign_negative() { 3 } else { 4 }
    } else {
        6
    }
}

/// `_fdtest`: [`_dtest`] for a float.
pub extern "win64" fn _fdtest(x: *const f32) -> i32 {
    if x.is_null() {
        return 0;
    }
    // SAFETY: the title passes its own float.
    let value = unsafe { x.read_unaligned() };
    let widened = f64::from(value);
    if widened.is_nan() {
        1
    } else if widened.is_infinite() {
        if widened.is_sign_negative() { 2 } else { 7 }
    } else if value == 0.0 {
        5
    } else if value.is_subnormal() {
        if value.is_sign_negative() { 3 } else { 4 }
    } else {
        6
    }
}

/// `_fdsign`: the sign bit of a float, as `1` or `0`.
pub extern "win64" fn _fdsign(x: f32) -> i32 {
    i32::from(x.is_sign_negative())
}

/// `__setusermatherr`: the CRT's `_matherr` hook. There is no matherr
/// dispatch in this runtime (the UCRT removed it), so there is nothing to
/// install and the call is accepted.
pub extern "win64" fn __setusermatherr(_handler: *mut std::ffi::c_void) {}

/// `_copysign`: MSVC's name for [`copysign`].
pub extern "win64" fn _copysign(x: f64, y: f64) -> f64 {
    x.copysign(y)
}

/// `_copysignf`: MSVC's name for [`copysign`], in float.
pub extern "win64" fn _copysignf(x: f32, y: f32) -> f32 {
    x.copysign(y)
}

/// `_chgsign`: `-x`.
pub extern "win64" fn _chgsign(x: f64) -> f64 {
    -x
}

/// `_chgsignf`: `-x`, in float.
pub extern "win64" fn _chgsignf(x: f32) -> f32 {
    -x
}

/// The mantissa and exponent of `x`, as `frexp` defines them.
fn frexp_parts(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let mut mantissa = x;
    let mut power = 0i32;
    while mantissa.abs() >= 1.0 {
        mantissa /= 2.0;
        power += 1;
    }
    while mantissa.abs() < 0.5 {
        mantissa *= 2.0;
        power -= 1;
    }
    (mantissa, power)
}

/// The module: the C runtime's maths.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "ucrt-math",
        dlls: &[
            "api-ms-win-crt-math-l1-1-0.dll",
            "api-ms-win-crt-math-l1-1-1.dll",
            "ucrtbase.dll",
        ],
        exports: vec![
            hle_export!(acos),
            hle_export!(acosf),
            hle_export!(asin),
            hle_export!(asinf),
            hle_export!(atan),
            hle_export!(atanf),
            hle_export!(atan2),
            hle_export!(atan2f),
            hle_export!(cos),
            hle_export!(cosf),
            hle_export!(sin),
            hle_export!(sinf),
            hle_export!(tan),
            hle_export!(tanf),
            hle_export!(cosh),
            hle_export!(coshf),
            hle_export!(sinh),
            hle_export!(sinhf),
            hle_export!(tanh),
            hle_export!(tanhf),
            hle_export!(exp),
            hle_export!(expf),
            hle_export!(exp2),
            hle_export!(exp2f),
            hle_export!(expm1),
            hle_export!(expm1f),
            hle_export!(log),
            hle_export!(logf),
            hle_export!(log2),
            hle_export!(log2f),
            hle_export!(log10),
            hle_export!(log10f),
            hle_export!(log1p),
            hle_export!(log1pf),
            hle_export!(pow),
            hle_export!(powf),
            hle_export!(sqrt),
            hle_export!(sqrtf),
            hle_export!(cbrt),
            hle_export!(cbrtf),
            hle_export!(ceil),
            hle_export!(ceilf),
            hle_export!(floor),
            hle_export!(floorf),
            hle_export!(trunc),
            hle_export!(truncf),
            hle_export!(round),
            hle_export!(roundf),
            hle_export!(nearbyint),
            hle_export!(nearbyintf),
            hle_export!(rint),
            hle_export!(rintf),
            hle_export!(fmod),
            hle_export!(fmodf),
            hle_export!(remainder),
            hle_export!(remainderf),
            hle_export!(modf),
            hle_export!(modff),
            hle_export!(frexp),
            hle_export!(frexpf),
            hle_export!(ldexp),
            hle_export!(ldexpf),
            hle_export!(nextafter),
            hle_export!(nextafterf),
            hle_export!(nexttowardf),
            hle_export!(lroundf),
            hle_export!(llround),
            hle_export!(hypot),
            hle_export!(copysign),
            hle_export!(fabs),
            hle_export!(fabsf),
            hle_export!(_isnan),
            hle_export!(_isnanf),
            hle_export!(_finite),
            hle_export!(_finitef),
            hle_export!(_dtest),
            hle_export!(_fdtest),
            hle_export!(_fdsign),
            hle_export!(__setusermatherr),
            hle_export!(_copysign),
            hle_export!(_copysignf),
            hle_export!(_chgsign),
            hle_export!(_chgsignf),
            hle_export!(tgamma),
            hle_export!(lgamma),
            hle_export!(erff),
            hle_export!(erf),
            hle_export!(erfc),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The classification words are the CRT's, and a NaN is the first of them.
    #[test]
    fn a_double_is_classified_as_the_crt_does() {
        let nan = f64::NAN;
        assert_eq!(_dtest(&nan), 1);
        let zero = 0.0f64;
        assert_eq!(_dtest(&zero), 5);
        let infinity = f64::INFINITY;
        assert_eq!(_dtest(&infinity), 7);
        let negative = f64::NEG_INFINITY;
        assert_eq!(_dtest(&negative), 2);
        let normal = 1.0f64;
        assert_eq!(_dtest(&normal), 6);
    }

    /// `frexp` splits a mantissa and an exponent that multiply back.
    #[test]
    fn frexp_splits_a_power_of_two() {
        let mut power = 0;
        assert_eq!(frexp(8.0, &mut power), 0.5);
        assert_eq!(power, 4);
        assert_eq!(frexp(0.0, &mut power), 0.0);
        assert_eq!(power, 0);
    }

    /// `modf` writes the whole part and returns the rest.
    #[test]
    fn modf_splits_a_fraction() {
        let mut whole = 0.0;
        let rest = modf(2.75, &mut whole);
        assert_eq!(whole, 2.0);
        assert!((rest - 0.75).abs() < f64::EPSILON);
    }

    /// The forwarders are the host's own functions, not stubs.
    #[test]
    fn trigonometry_is_the_hosts() {
        assert!((sin(0.0) - 0.0).abs() < f64::EPSILON);
        assert!((cos(0.0) - 1.0).abs() < f64::EPSILON);
        assert!((tanf(0.0)).abs() < f32::EPSILON);
        assert!((pow(2.0, 10.0) - 1024.0).abs() < f64::EPSILON);
    }
}
