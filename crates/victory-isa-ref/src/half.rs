//! The 16-bit half of the float rules: IEEE-754 binary16.
//!
//! The console's `f16` and packed `v_pk_*_f16` instructions are binary16, and
//! three of their rules are not what a host gives for free:
//!
//! - **A NaN has a canonical form.** Overflow is not the only source: the
//!   hardware answers `0xfe00` (sign set, one significand bit) rather than
//!   propagating the input's payload, so a comparison of bits between the GPU
//!   and the emitter has to know which of the two is expected. The form is a
//!   parameter here ([`to_f16_bits`]'s `canonical`), because an op that
//!   propagates a NaN input's own bits is a different rule.
//! - **`min`/`max` are `minNum`/`maxNum`**, as for `f32`: one NaN is ignored,
//!   both make a NaN, and `-0.0` sorts below `+0.0`.
//! - **The denormal mode decides subnormals**, which is `s_denorm_mode`
//!   `[3:2]`: [`DenormMode::Dependent`] (the reset value) computes `f16`
//!   subnormals exactly and only flushes `f32` ones, [`DenormMode::Flush`]
//!   flushes a subnormal `f16` input and result, and [`DenormMode::Zero`]
//!   is the same for the ops here that never see an `f32`.
//!
//! The three flags travel together as a [`Mode`], so an operation's signature
//! is `(a, b, mode)` rather than four loose booleans.
//!
//! Every half is carried in the low 16 bits of a `u32` here. [`pack`],
//! [`low`] and [`high`] are what a fuzz harness loads and stores a lane of a
//! packed `v_pk_*` instruction with.
//!
//! The conversions are written out rather than taken from a library: an `f16`
//! conversion rounds the 24-bit `f32` significand to 11 bits, nearest-even,
//! and a result below `2^-14` lands on the subnormal grid `k * 2^-24`.

use crate::float::{max_num, min_num};

/// The canonical quiet NaN of a 16-bit float: sign set, one significand bit.
pub const QUIET_NAN: u16 = 0xfe00;

/// Positive infinity, and the largest finite half.
pub const INFINITY: u16 = 0x7c00;
pub const MAX: u16 = 0x7bff;

/// The smallest positive normal half (`2^-14`) and the smallest subnormal
/// (`2^-24`).
pub const MIN_POSITIVE: u16 = 0x0400;
pub const MIN_SUBNORMAL: u16 = 0x0001;

/// How a 16-bit operation treats subnormals: `s_denorm_mode` `[3:2]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DenormMode {
    /// Mode 0, the reset value: `f32` denormals flush, `f16` denormals are
    /// computed exactly in and out.
    #[default]
    Dependent,
    /// Mode 1: a subnormal `f16` input and a subnormal `f16` result are
    /// flushed to a zero of the same sign.
    Flush,
    /// Mode 2: as [`DenormMode::Flush`], for every format.
    Zero,
}

/// The value of a half, exactly.
pub fn to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15);
    let exp = u32::from(h >> 10 & 0x1f);
    let mant = u32::from(h & 0x3ff);
    let bits = match exp {
        0 if mant == 0 => sign << 31,
        // A subnormal is `mant * 2^-24`, a 10-bit significand: exact in `f32`
        // and exactly representable there too, so the conversion is the value.
        0 => ((f64::from(mant) * (1.0 / 16_777_216.0)) as f32).to_bits() | sign << 31,
        0x1f => sign << 31 | 0x7f80_0000 | mant << 13,
        _ => sign << 31 | (exp + 127 - 15) << 23 | mant << 13,
    };
    f32::from_bits(bits)
}

/// The half nearest `x`, ties to even: overflow to an infinity, a result below
/// `2^-14` onto the subnormal grid, `-0.0` kept as `-0.0`.
///
/// `canonical` picks which NaN an overflow of the significand's rounding, or a
/// NaN input, answers: [`QUIET_NAN`] when set (the hardware's own), otherwise
/// the input's high half with its quiet bit set.
pub fn to_f16_bits(x: f32, canonical: bool) -> u16 {
    if x.is_nan() {
        return if canonical {
            QUIET_NAN
        } else {
            (x.to_bits() >> 16) as u16 | 0x0200
        };
    }
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    if exp == 0xff {
        return sign | INFINITY;
    }
    // An `f32` subnormal is below `2^-126`, far under the half's `2^-24` grid.
    if exp == 0 {
        return sign;
    }
    let mant = bits & 0x7f_ffff;
    // Round the 23-bit significand to the half's 10 bits, nearest-even.
    let mut sig = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && sig & 1 == 1) {
        sig += 1;
    }
    let mut power = exp - 127;
    if sig == 0x400 {
        sig = 0;
        power += 1;
    }
    if power > 15 {
        return sign | INFINITY;
    }
    if power >= -14 {
        return sign | (((power + 15) as u16) << 10) | sig as u16;
    }
    // The result is subnormal: `full * 2^(power - 10)` on the `2^-24` grid.
    let full = 0x400 | sig;
    let drop = (-14 - power).min(31) as u32;
    let keep = (full >> drop) as u16;
    let rest = full & ((1u32 << drop) - 1);
    let halfway = 1u32 << (drop - 1);
    let mut k = keep;
    if rest > halfway || (rest == halfway && keep & 1 == 1) {
        k += 1;
    }
    sign | k
}

/// The half of `x` rounded toward zero (`v_cvt_pkrtz_f16_f32`): a finite value
/// past the largest half answers the largest half (toward zero never reaches
/// an infinity), a value under `2^-14` is truncated onto the `2^-24` grid, an
/// infinity stays one. An `f32` subnormal input reads as a zero of its sign
/// (the reset denormal mode flushes `f32` inputs). A NaN answers the form
/// `canonical` picks, as [`to_f16_bits`].
pub fn to_f16_bits_rtz(x: f32, canonical: bool) -> u16 {
    if x.is_nan() {
        return to_f16_bits(x, canonical);
    }
    let bits = x.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32;
    if exp == 0xff {
        return sign | INFINITY;
    }
    if exp == 0 {
        return sign;
    }
    let power = exp - 127;
    let mant = bits & 0x7f_ffff;
    if power > 15 {
        return sign | MAX;
    }
    if power >= -14 {
        return sign | (((power + 15) as u16) << 10) | (mant >> 13) as u16;
    }
    // `1.m * 2^power` on the `2^-24` grid: the 24-bit significand times `2^(power + 1)`.
    let shift = (-(power + 1)) as u32;
    let k = if shift >= 32 { 0 } else { (0x80_0000 | mant) >> shift };
    sign | k as u16
}

/// A subnormal half's magnitude, below `2^-14`.
fn is_denormal(x: f32) -> bool {
    x != 0.0 && x.abs() < 6.103_515_6e-5
}

/// The float mode of one 16-bit operation: the denormal mode, which NaN form
/// a NaN answers, and the VOP3P `clamp` bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mode {
    /// How subnormal halves are treated.
    pub denorm: DenormMode,
    /// Whether a NaN answers [`QUIET_NAN`] rather than the input's bits.
    pub canonical_nan: bool,
    /// Whether the result is limited to `0.0..=1.0` first, as the VOP3P
    /// `clamp` bit says.
    pub clamp: bool,
}

impl Default for Mode {
    fn default() -> Self {
        Mode {
            denorm: DenormMode::Dependent,
            canonical_nan: true,
            clamp: false,
        }
    }
}

/// A half as the value an operation reads: flushed to a signed zero under a
/// flushing denormal mode.
pub fn read(h: u16, mode: Mode) -> f32 {
    let x = to_f32(h);
    if mode.denorm == DenormMode::Dependent || !is_denormal(x) {
        x
    } else {
        0.0f32.copysign(x)
    }
}

/// A computed value on its way to a half: the clamp bit, the result flush, then
/// the rounding.
pub fn store(x: f32, mode: Mode) -> u16 {
    let x = if mode.clamp {
        crate::float::clamp_01(x)
    } else {
        x
    };
    let x = if mode.denorm == DenormMode::Dependent || !is_denormal(x) {
        x
    } else {
        0.0f32.copysign(x)
    };
    to_f16_bits(x, mode.canonical_nan)
}

/// `v_pk_add_f16`: one half's addition, exactly IEEE-754 binary16.
///
/// A sum of two halves is exact in `f32` (`11` significand bits each), so the
/// only rounding is the one onto the half grid.
pub fn add(a: u16, b: u16, mode: Mode) -> u16 {
    store(read(a, mode) + read(b, mode), mode)
}

/// `v_pk_mul_f16`.
pub fn mul(a: u16, b: u16, mode: Mode) -> u16 {
    store(read(a, mode) * read(b, mode), mode)
}

/// `v_pk_fma_f16`: one rounding, where [`mul`] then [`add`] rounds twice.
///
/// The product is exact in `f64` (22 significand bits) and the sum is exact
/// there too unless the accumulator is more than 30 binades below it, where it
/// is below half of the half's last place either way.
pub fn fma(a: u16, b: u16, c: u16, mode: Mode) -> u16 {
    let wide = f64::from(read(a, mode)) * f64::from(read(b, mode)) + f64::from(read(c, mode));
    store(wide as f32, mode)
}

/// `v_pk_min_f16`: `minNum`, with `-0.0` below `+0.0`.
pub fn min(a: u16, b: u16, mode: Mode) -> u16 {
    store(min_num(read(a, mode), read(b, mode)), mode)
}

/// `v_pk_max_f16`: `maxNum`, with `+0.0` above `-0.0`.
pub fn max(a: u16, b: u16, mode: Mode) -> u16 {
    store(max_num(read(a, mode), read(b, mode)), mode)
}

/// The median of three halves, composed from the same `minNum`/`maxNum`.
pub fn med3(a: u16, b: u16, c: u16, mode: Mode) -> u16 {
    let (x, y, z) = (read(a, mode), read(b, mode), read(c, mode));
    let med = if x.is_nan() || y.is_nan() || z.is_nan() {
        min_num(min_num(x, y), z)
    } else {
        max_num(min_num(x, y), min_num(max_num(x, y), z))
    };
    store(med, mode)
}

/// Two halves in one dword, the low lane first: what a packed instruction
/// writes.
pub fn pack(low: u16, high: u16) -> u32 {
    (high as u32) << 16 | low as u32
}

/// The low half of a dword, a packed instruction's first lane.
pub fn low(word: u32) -> u16 {
    word as u16
}

/// The high half of a dword, a packed instruction's second lane.
pub fn high(word: u32) -> u16 {
    (word >> 16) as u16
}
