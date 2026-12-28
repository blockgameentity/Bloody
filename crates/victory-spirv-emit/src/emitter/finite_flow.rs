//! `VICTORY_FINITE_FLOW` (default on, `=0` off; keyed in both shader caches): an exact
//! inter-block forward dataflow pass over the IR's SSA values that computes
//! sound outward-rounded `f32` intervals plus `NaN` / `-0.0` / zero-or-denormal
//! flags, then projects them into the [`super::finite`] fact bits.
//!
//! Every transfer function is sound against both the RDNA2 console (with
//! `f32` denormals flushed to zero) and the emitter's exact DX9 expansion
//! `(|a| < 2^-126 || |c| < 2^-126) ? +0.0 : a * c`:
//!
//! - Outward-rounded `f64` interval arithmetic (Knuth `TwoSum` for addition,
//!   exact `f64` product for two `f32` factors, conservative ULPs for `rcp`/`rsq`/
//!   `sqrt`/`exp2`/`log2`).
//! - Flush-to-zero widening: any interval touching a nonzero subnormal is
//!   widened to include `0.0` and marked `may_zero_or_denorm`.
//! - `NZN` is claimed only when `|x| >= f32::MIN_POSITIVE` is guaranteed.
//! - `POSZ` is claimed only when `lo >= 0.0`, `!may_nan`, and `!may_neg_zero`.
//! - Scalar ops (`s_mov_b32`, `s_cselect_b32`, sign-mask `s_and`/`s_or`/`s_xor`),
//!   bitwise sign ops (`v_and`/`v_or`/`v_xor`), lane reads (`v_readfirstlane_b32`,
//!   `v_readlane_b32`, `ds_bpermute_b32`, `ds_permute_b32`, `v_permlane*`),
//!   `v_min`/`v_max`/`v_min3`/`v_max3`/`v_med3` (exploiting IEEE `minNum`/`maxNum`
//!   NaN-ignoring semantics even on unknown inputs), `rcp`/`rsq` over `[eps, +inf]`,
//!   and `add`/`sub`/`mul`/`fma`/`mad`/`fmac`/`mac`/`madak`/`madmk`/`fmaak`/`fmamk`
//!   are all modelled.
//! - Bounded widening guarantees convergence on loops in a small number of passes.

use victory_shader::gfx10::{Fields, Operand, Valu};
use victory_shader::ir::{Inst, Program, Value};
use victory_spirv::det::HashMap;

use super::finite::{BND, FIN, NONNEG, NZN, POSZ};
use super::finite_flow_int::{
    IntInfo, LinearSource, discrete_linear_min_abs, int_op_is_modelled, is_cvt_f32_f16, transfer_int,
};
use super::operands::{const_value, register_of};

/// Whether `VICTORY_FINITE_FLOW` is on (the default; `0`, `off`, `false` = off).
pub fn enabled() -> bool {
    super::switch::default_on("VICTORY_FINITE_FLOW")
}

/// Abstract domain for a 32-bit float value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Domain {
    /// Lower and upper bounds on all non-NaN values (`lo <= hi` when non-NaN
    /// values may be present; `lo = +inf, hi = -inf` when NaN-only or empty).
    pub(crate) lo: f32,
    pub(crate) hi: f32,
    /// Sound lower bound on `|x|` across all non-NaN values (`f32::INFINITY`
    /// when empty or NaN-only; `0.0` whenever zero/denormal may occur;
    /// `>= f32::MIN_POSITIVE` whenever `!may_zero_or_denorm`).
    pub(crate) min_abs: f32,
    /// True before any concrete value has reached this definition (optimistic GFP start).
    empty: bool,
    /// True if a NaN bit pattern may occur.
    pub(crate) may_nan: bool,
    /// True if `-0.0` (or a negative subnormal flushed to `-0.0`) may occur.
    pub(crate) may_neg_zero: bool,
    /// True if a zero or subnormal (`|x| < f32::MIN_POSITIVE`) may occur.
    pub(crate) may_zero_or_denorm: bool,
}

const BOUND_100: f32 = 1.267_650_6e30; // 2^100 exact in f32
const BELOW_ONE: f32 = f32::from_bits(0x3f7f_ffff); // largest f32 < 1.0
/// `1 / sqrt(f32::MAX) ≈ 5.421011e-20`, rounded conservatively down by 4 ULPs.
const RSQ_MIN_ABS: f32 = 5.421_010_4e-20;
/// `2^125` (`exp_field = 252`), safe cutoff matching `rcp_round::RCP_EXP_MAX`.
const RCP_SAFE_MAX: f32 = f32::from_bits(0x7e00_0000);
/// Smallest positive `f16` subnormal (`2^-24 ≈ 5.96e-8`), strictly normal in `f32`.
const F16_MIN_SUB_F32: f32 = f32::from_bits(0x3380_0000);
const F16_MAX_FINITE: f32 = 65_504.0;
const MAX_ITERS: usize = 32;
const WIDEN_AFTER: u8 = 4;

#[inline]
fn interval_min_abs(lo: f32, hi: f32) -> f32 {
    if lo > hi {
        f32::INFINITY
    } else if lo >= f32::MIN_POSITIVE {
        lo
    } else if hi <= -f32::MIN_POSITIVE {
        -hi
    } else {
        0.0
    }
}

impl Domain {
    pub(crate) const EMPTY: Domain = Domain {
        lo: f32::INFINITY,
        hi: f32::NEG_INFINITY,
        min_abs: f32::INFINITY,
        empty: true,
        may_nan: false,
        may_neg_zero: false,
        may_zero_or_denorm: false,
    };

    pub(crate) const NAN_ONLY: Domain = Domain {
        lo: f32::INFINITY,
        hi: f32::NEG_INFINITY,
        min_abs: f32::INFINITY,
        empty: false,
        may_nan: true,
        may_neg_zero: false,
        may_zero_or_denorm: false,
    };

    pub(crate) const TOP: Domain = Domain {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
        min_abs: 0.0,
        empty: false,
        may_nan: true,
        may_neg_zero: true,
        may_zero_or_denorm: true,
    };

    /// Exact domain of a single 32-bit float bit pattern.
    pub(crate) fn from_bits(bits: u32) -> Domain {
        let exp = bits >> 23 & 0xff;
        let mant = bits & 0x7f_ffff;
        let neg = bits >> 31 != 0;
        if exp == 255 {
            if mant != 0 {
                return Domain::NAN_ONLY;
            }
            let v = f32::from_bits(bits);
            return Domain {
                lo: v,
                hi: v,
                min_abs: f32::INFINITY,
                empty: false,
                may_nan: false,
                may_neg_zero: false,
                may_zero_or_denorm: false,
            };
        }
        let x = norm_zero(f32::from_bits(bits));
        Domain {
            lo: x,
            hi: x,
            min_abs: if exp == 0 { 0.0 } else { x.abs() },
            empty: false,
            may_nan: false,
            may_neg_zero: neg && exp == 0,
            may_zero_or_denorm: exp == 0,
        }
    }

    fn finite_range(lo: f32, hi: f32, may_neg_zero: bool, may_zero_or_denorm: bool) -> Domain {
        normalize_ftz(lo, hi, may_neg_zero, may_zero_or_denorm)
    }

    pub(super) fn is_finite(self) -> bool {
        !self.empty && !self.may_nan && self.lo <= self.hi && self.lo.is_finite() && self.hi.is_finite()
    }

    pub(super) fn has_non_nan(self) -> bool {
        !self.empty && self.lo <= self.hi
    }

    fn is_always_zero_or_denorm(self) -> bool {
        !self.empty
            && !self.may_nan
            && self.lo <= self.hi
            && self.lo > -f32::MIN_POSITIVE
            && self.hi < f32::MIN_POSITIVE
    }

    pub(super) fn exact_finite_const(self) -> Option<f32> {
        (self.is_finite() && self.lo == self.hi).then_some(self.lo)
    }

    /// Sound union of two concrete value sets.
    pub(crate) fn join(self, other: Domain) -> Domain {
        if self.empty {
            return other;
        }
        if other.empty {
            return self;
        }
        let (lo, hi, min_abs) = match (self.has_non_nan(), other.has_non_nan()) {
            (true, true) => (
                norm_zero(self.lo.min(other.lo)),
                norm_zero(self.hi.max(other.hi)),
                self.min_abs.min(other.min_abs),
            ),
            (true, false) => (self.lo, self.hi, self.min_abs),
            (false, true) => (other.lo, other.hi, other.min_abs),
            (false, false) => (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY),
        };
        let may_zero_or_denorm = self.may_zero_or_denorm || other.may_zero_or_denorm;
        Domain {
            lo,
            hi,
            min_abs: if may_zero_or_denorm { 0.0 } else { min_abs },
            empty: false,
            may_nan: self.may_nan || other.may_nan,
            may_neg_zero: self.may_neg_zero || other.may_neg_zero,
            may_zero_or_denorm,
        }
    }

    /// Sound intersection of two over-approximations (used to refine a float
    /// domain with known-bits information).
    fn intersect(self, other: Domain) -> Domain {
        if self.empty || other.empty {
            return Domain::EMPTY;
        }
        let (lo, hi) = match (self.has_non_nan(), other.has_non_nan()) {
            (true, true) => (norm_zero(self.lo.max(other.lo)), norm_zero(self.hi.min(other.hi))),
            _ => (f32::INFINITY, f32::NEG_INFINITY),
        };
        let has_nn = lo <= hi;
        let may_nan = self.may_nan && other.may_nan;
        if !has_nn && !may_nan {
            return Domain::EMPTY;
        }
        let may_zero_or_denorm = has_nn && self.may_zero_or_denorm && other.may_zero_or_denorm;
        let min_abs = if !has_nn {
            f32::INFINITY
        } else if may_zero_or_denorm {
            0.0
        } else {
            self.min_abs.max(other.min_abs).max(interval_min_abs(lo, hi))
        };
        Domain {
            lo: if has_nn { lo } else { f32::INFINITY },
            hi: if has_nn { hi } else { f32::NEG_INFINITY },
            min_abs,
            empty: false,
            may_nan,
            may_neg_zero: has_nn && self.may_neg_zero && other.may_neg_zero,
            may_zero_or_denorm,
        }
    }

    /// Widening join: ensures every loop-carried value settles in a handful of steps.
    pub(super) fn widen(self, next: Domain) -> Domain {
        let joined = self.join(next);
        if self.empty || joined == self {
            return joined;
        }
        let mut lo = joined.lo;
        let mut hi = joined.hi;
        let mut widened_bound = false;
        if joined.has_non_nan() && self.has_non_nan() {
            if lo < self.lo {
                let wlo = if lo >= 0.0 {
                    0.0
                } else if lo >= -1.0 {
                    -1.0
                } else if lo >= -256.0 {
                    -256.0
                } else if lo >= -65_536.0 {
                    -65_536.0
                } else if lo >= -1.0e12 {
                    -1.0e12
                } else {
                    f32::NEG_INFINITY
                };
                if wlo != lo {
                    lo = wlo;
                    widened_bound = true;
                }
            }
            if hi > self.hi {
                let whi = if hi <= 0.0 {
                    0.0
                } else if hi <= 1.0 {
                    1.0
                } else if hi <= 256.0 {
                    256.0
                } else if hi <= 65_536.0 {
                    65_536.0
                } else if hi <= 1.0e12 {
                    1.0e12
                } else {
                    f32::INFINITY
                };
                if whi != hi {
                    hi = whi;
                    widened_bound = true;
                }
            }
        }
        let min_abs = if widened_bound {
            interval_min_abs(lo, hi)
        } else {
            joined.min_abs
        };
        let may_zero_or_denorm = if widened_bound {
            min_abs < f32::MIN_POSITIVE
        } else {
            joined.may_zero_or_denorm
        };
        let may_neg_zero = joined.may_neg_zero || (lo < 0.0 && hi >= 0.0);
        Domain {
            lo: norm_zero(lo),
            hi: norm_zero(hi),
            min_abs: if may_zero_or_denorm { 0.0 } else { min_abs },
            empty: false,
            may_nan: joined.may_nan,
            may_neg_zero,
            may_zero_or_denorm,
        }
    }

    /// Projects this domain into [`super::finite`] fact bits.
    pub(crate) fn to_facts(self) -> u8 {
        if self.empty {
            return 0;
        }
        let mut out = 0u8;
        if self.is_finite() {
            out |= FIN;
        }
        if !self.may_zero_or_denorm {
            out |= NZN;
        }
        if !self.may_nan && self.has_non_nan() {
            if self.lo >= 0.0 {
                out |= NONNEG;
                if !self.may_neg_zero {
                    out |= POSZ;
                }
            }
            if self.lo > -BOUND_100 && self.hi < BOUND_100 {
                out |= BND;
            }
        }
        out
    }

    pub(super) fn apply_mods(mut self, abs: bool, neg: bool) -> Domain {
        if self.empty {
            return self;
        }
        if abs {
            if self.has_non_nan() {
                let (lo, hi) = if self.lo >= 0.0 {
                    (self.lo, self.hi)
                } else if self.hi <= 0.0 {
                    (-self.hi, -self.lo)
                } else {
                    (self.min_abs.min((-self.lo).max(self.hi)), (-self.lo).max(self.hi))
                };
                self.lo = norm_zero(lo);
                self.hi = norm_zero(hi);
            }
            self.may_neg_zero = false;
        }
        if neg {
            if self.has_non_nan() {
                let (lo, hi) = (-self.hi, -self.lo);
                self.lo = norm_zero(lo);
                self.hi = norm_zero(hi);
            }
            if self.may_zero_or_denorm {
                self.may_neg_zero = true;
            }
        }
        self
    }

    fn apply_output(self, v: &Valu) -> Domain {
        if self.empty {
            return self;
        }
        let d = match v.omod {
            0 => self,
            1 => mul_domain(self, Domain::from_bits(2.0f32.to_bits())),
            2 => mul_domain(self, Domain::from_bits(4.0f32.to_bits())),
            _ => mul_domain(self, Domain::from_bits(0.5f32.to_bits())),
        };
        if v.clamp {
            // `NMax(x, +0.0)` then `NMin(..., 1.0)`: maps NaN and negative values to 0.0;
            // leave `may_neg_zero = true` conservatively because GLSL permits `-0.0` from `NMax(-0.0, +0.0)`.
            Domain {
                lo: 0.0,
                hi: 1.0,
                min_abs: 0.0,
                empty: false,
                may_nan: false,
                may_neg_zero: true,
                may_zero_or_denorm: true,
            }
        } else {
            d
        }
    }
}

#[inline]
fn norm_zero(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
fn next_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let b = x.to_bits();
    f32::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
}

#[inline]
fn next_down(x: f32) -> f32 {
    -next_up(-x)
}

#[inline]
fn next_up_n(mut x: f32, n: u32) -> f32 {
    for _ in 0..n {
        x = next_up(x);
    }
    x
}

#[inline]
fn next_down_n(mut x: f32, n: u32) -> f32 {
    for _ in 0..n {
        x = next_down(x);
    }
    x
}

#[inline]
fn round_down_f32(x: f64) -> f32 {
    if x.is_nan() {
        return f32::NEG_INFINITY;
    }
    let r = x as f32;
    if (r as f64) > x { next_down(r) } else { r }
}

#[inline]
fn round_up_f32(x: f64) -> f32 {
    if x.is_nan() {
        return f32::INFINITY;
    }
    let r = x as f32;
    if (r as f64) < x { next_up(r) } else { r }
}

/// Exact outward-rounded `f32` bounds for `a + b` using Knuth's `TwoSum` in `f64`.
fn add_exact_bounds(a: f32, b: f32) -> (f32, f32) {
    let (af, bf) = (a as f64, b as f64);
    let s = af + bf;
    let r = s as f32;
    let bb = s - af;
    let err = (af - (s - bb)) + (bf - bb);
    let lo = if (r as f64) > s || ((r as f64) == s && err < 0.0) { next_down(r) } else { r };
    let hi = if (r as f64) < s || ((r as f64) == s && err > 0.0) { next_up(r) } else { r };
    (lo, hi)
}

/// Widen a finite-or-infinite interval to account for denormal flush-to-zero.
fn normalize_ftz(mut lo: f32, mut hi: f32, mut may_neg_zero: bool, mut may_zero_or_denorm: bool) -> Domain {
    if lo > 0.0 && lo < f32::MIN_POSITIVE {
        lo = 0.0;
        may_zero_or_denorm = true;
    }
    if hi < 0.0 && hi > -f32::MIN_POSITIVE {
        hi = 0.0;
        may_neg_zero = true;
        may_zero_or_denorm = true;
    }
    let min_abs = if may_zero_or_denorm { 0.0 } else { interval_min_abs(lo, hi) };
    if min_abs < f32::MIN_POSITIVE {
        may_zero_or_denorm = true;
    }
    Domain {
        lo: norm_zero(lo),
        hi: norm_zero(hi),
        min_abs: if may_zero_or_denorm { 0.0 } else { min_abs },
        empty: false,
        may_nan: false,
        may_neg_zero,
        may_zero_or_denorm,
    }
}

fn f16_to_f32_domain(bits: u16) -> Domain {
    let sign = u32::from(bits >> 15);
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x3ff;
    if exp == 0x1f {
        return if mant != 0 {
            Domain::NAN_ONLY
        } else {
            Domain::from_bits((sign << 31) | 0x7f80_0000)
        };
    }
    let val = if exp == 0 {
        let mag = (mant as f32) * f16_to_f32_sub_scale();
        if sign != 0 { -mag } else { mag }
    } else {
        let f_exp = (i32::from(exp) - 15 + 127) as u32;
        f32::from_bits((sign << 31) | (f_exp << 23) | (u32::from(mant) << 13))
    };
    Domain::from_bits(val.to_bits())
}

#[inline]
fn f16_to_f32_sub_scale() -> f32 {
    F16_MIN_SUB_F32
}

pub(super) fn cvt_f32_f16_domain(info: IntInfo) -> Domain {
    if info.empty {
        return Domain::EMPTY;
    }
    if let Some(c) = info.as_const() {
        return f16_to_f32_domain(c as u16);
    }
    let always_nonzero = (info.ones & 0x7fff) != 0;
    let always_finite = (info.zeros & 0x7c00) != 0;
    let nonneg = (info.zeros & 0x8000) != 0;
    let nonpos = (info.ones & 0x8000) != 0;
    let always_nan = (info.ones & 0x7c00) == 0x7c00 && (info.ones & 0x03ff) != 0;
    if always_nan {
        return Domain::NAN_ONLY;
    }
    let (lo, hi) = if always_finite {
        let lo = if nonneg {
            if always_nonzero { F16_MIN_SUB_F32 } else { 0.0 }
        } else {
            -F16_MAX_FINITE
        };
        let hi = if nonpos {
            if always_nonzero { -F16_MIN_SUB_F32 } else { 0.0 }
        } else {
            F16_MAX_FINITE
        };
        (lo, hi)
    } else {
        let lo = if nonneg {
            if always_nonzero { F16_MIN_SUB_F32 } else { 0.0 }
        } else {
            f32::NEG_INFINITY
        };
        let hi = if nonpos {
            if always_nonzero { -F16_MIN_SUB_F32 } else { 0.0 }
        } else {
            f32::INFINITY
        };
        (lo, hi)
    };
    let may_zero_or_denorm = !always_nonzero;
    Domain {
        lo: norm_zero(lo),
        hi: norm_zero(hi),
        min_abs: if always_nonzero { F16_MIN_SUB_F32 } else { 0.0 },
        empty: false,
        may_nan: !always_finite,
        may_neg_zero: !nonneg && !always_nonzero,
        may_zero_or_denorm,
    }
}

pub(super) fn known_bits_domain(info: IntInfo) -> Domain {
    if info.empty {
        return Domain::EMPTY;
    }
    let exp_always_nz = (info.ones & 0x7f80_0000) != 0;
    let exp_always_fin = (info.zeros & 0x7f80_0000) != 0;
    let always_nan = (info.ones & 0x7f80_0000) == 0x7f80_0000 && (info.ones & 0x007f_ffff) != 0;
    if always_nan {
        return Domain::NAN_ONLY;
    }
    let nonneg = (info.zeros & 0x8000_0000) != 0;
    let nonpos = (info.ones & 0x8000_0000) != 0;
    let min_mag = if exp_always_nz {
        f32::from_bits(info.ones & 0x7fff_ffff)
    } else {
        0.0
    };
    let max_mag = if exp_always_fin {
        f32::from_bits(!info.zeros & 0x7fff_ffff)
    } else {
        f32::INFINITY
    };
    let lo = if nonneg { min_mag } else { -max_mag };
    let hi = if nonpos { -min_mag } else { max_mag };
    let may_zero_or_denorm = !exp_always_nz;
    let may_nan = !exp_always_fin && (info.zeros & 0x007f_ffff) != 0x007f_ffff;
    let mut out = Domain {
        lo: norm_zero(lo),
        hi: norm_zero(hi),
        min_abs: if exp_always_nz { min_mag.max(f32::MIN_POSITIVE) } else { 0.0 },
        empty: false,
        may_nan,
        may_neg_zero: !nonneg && !exp_always_nz,
        may_zero_or_denorm,
    };
    if exp_always_fin && !exp_always_nz && max_mag < f32::MIN_POSITIVE {
        out.lo = if nonneg { 0.0 } else { norm_zero(-0.0) };
        out.hi = 0.0;
    }
    out
}

pub(super) fn u32_range_to_f32_domain(u_lo: u32, u_hi: u32) -> Domain {
    if u_lo > u_hi {
        return Domain::EMPTY;
    }
    let lo = norm_zero(round_down_f32(u_lo as f64));
    let hi = norm_zero(round_up_f32(u_hi as f64));
    let min_abs = if u_lo == 0 { 0.0 } else { lo.max(f32::MIN_POSITIVE) };
    Domain {
        lo,
        hi,
        min_abs,
        empty: false,
        may_nan: false,
        may_neg_zero: false,
        may_zero_or_denorm: u_lo == 0,
    }
}

pub(super) fn i32_range_to_f32_domain(s_lo: i32, s_hi: i32) -> Domain {
    if s_lo > s_hi {
        return Domain::EMPTY;
    }
    let lo = norm_zero(round_down_f32(s_lo as f64));
    let hi = norm_zero(round_up_f32(s_hi as f64));
    let may_zero_or_denorm = s_lo <= 0 && s_hi >= 0;
    let min_abs = if may_zero_or_denorm {
        0.0
    } else if s_lo > 0 {
        lo.max(f32::MIN_POSITIVE)
    } else {
        (-hi).max(f32::MIN_POSITIVE)
    };
    Domain {
        lo,
        hi,
        min_abs,
        empty: false,
        may_nan: false,
        may_neg_zero: false,
        may_zero_or_denorm,
    }
}

pub(super) fn add_domain(a: Domain, b: Domain) -> Domain {
    if a.empty || b.empty {
        return Domain::EMPTY;
    }
    if !a.has_non_nan() || !b.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if !a.is_finite() || !b.is_finite() {
        // Finite + (+inf) or (+inf) + (+inf) cannot produce NaN; only (-inf) + (+inf) can.
        let neg_inf = a.lo == f32::NEG_INFINITY || b.lo == f32::NEG_INFINITY;
        let pos_inf = a.hi == f32::INFINITY || b.hi == f32::INFINITY;
        let may_nan = a.may_nan || b.may_nan || (neg_inf && pos_inf);
        if a.lo >= 0.0 && b.lo >= 0.0 {
            let lo = add_exact_bounds(a.lo, b.lo).0;
            let hi = if pos_inf { f32::INFINITY } else { add_exact_bounds(a.hi, b.hi).1 };
            let may_neg_zero = lo <= 0.0 && (a.may_neg_zero || b.may_neg_zero);
            let min_abs = interval_min_abs(lo, hi);
            let may_zero_or_denorm = min_abs < f32::MIN_POSITIVE;
            return Domain {
                lo: norm_zero(lo),
                hi: norm_zero(hi),
                min_abs,
                empty: false,
                may_nan,
                may_neg_zero,
                may_zero_or_denorm,
            };
        }
        if a.hi <= 0.0 && b.hi <= 0.0 {
            let lo = if neg_inf { f32::NEG_INFINITY } else { add_exact_bounds(a.lo, b.lo).0 };
            let hi = add_exact_bounds(a.hi, b.hi).1;
            let may_neg_zero = hi >= 0.0;
            let min_abs = interval_min_abs(lo, hi);
            let may_zero_or_denorm = min_abs < f32::MIN_POSITIVE;
            return Domain {
                lo: norm_zero(lo),
                hi: norm_zero(hi),
                min_abs,
                empty: false,
                may_nan,
                may_neg_zero,
                may_zero_or_denorm,
            };
        }
        if !(neg_inf && pos_inf) {
            let lo = if neg_inf { f32::NEG_INFINITY } else { add_exact_bounds(a.lo, b.lo).0 };
            let hi = if pos_inf { f32::INFINITY } else { add_exact_bounds(a.hi, b.hi).1 };
            let may_neg_zero = lo <= 0.0 && hi >= 0.0;
            let mut out = normalize_ftz(lo, hi, may_neg_zero, false);
            out.may_nan = may_nan;
            return out;
        }
        return Domain::TOP;
    }
    let lo = add_exact_bounds(a.lo, b.lo).0;
    let hi = add_exact_bounds(a.hi, b.hi).1;
    let may_neg_zero = if a.lo >= 0.0 && b.lo >= 0.0 && !a.may_neg_zero && !b.may_neg_zero {
        false
    } else {
        lo <= 0.0 && hi >= 0.0
    };
    normalize_ftz(lo, hi, may_neg_zero, false)
}

fn square_domain(a: Domain, legacy: bool) -> Domain {
    if a.empty {
        return Domain::EMPTY;
    }
    if !a.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if a.is_finite() {
        let mut d = if legacy { legacy_mul_domain(a, a) } else { mul_domain(a, a) };
        if d.has_non_nan() {
            d.lo = norm_zero(d.lo.max(0.0));
        }
        d.may_neg_zero = false;
        return d;
    }
    // `x * x` is always `>= +0.0` (or NaN when `x` is NaN).
    let min_abs = if a.min_abs >= f32::MIN_POSITIVE {
        round_down_f32(a.min_abs as f64 * a.min_abs as f64)
    } else {
        0.0
    };
    let may_zero_or_denorm = min_abs < f32::MIN_POSITIVE;
    Domain {
        lo: if may_zero_or_denorm { 0.0 } else { min_abs },
        hi: f32::INFINITY,
        min_abs: if may_zero_or_denorm { 0.0 } else { min_abs },
        empty: false,
        may_nan: a.may_nan,
        may_neg_zero: false,
        may_zero_or_denorm,
    }
}

fn mul_min_abs(a: Domain, b: Domain) -> f32 {
    if a.min_abs >= f32::MIN_POSITIVE && b.min_abs >= f32::MIN_POSITIVE {
        let p = round_down_f32(a.min_abs as f64 * b.min_abs as f64);
        if p >= f32::MIN_POSITIVE { p } else { 0.0 }
    } else {
        0.0
    }
}

pub(super) fn mul_domain(a: Domain, b: Domain) -> Domain {
    if a.empty || b.empty {
        return Domain::EMPTY;
    }
    if !a.has_non_nan() || !b.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    let m_abs = mul_min_abs(a, b);
    let both_nzn = a.min_abs >= f32::MIN_POSITIVE && b.min_abs >= f32::MIN_POSITIVE;
    if !a.is_finite() || !b.is_finite() {
        if a.lo >= 0.0 && b.lo >= 0.0 {
            let zero_inf = !both_nzn && ((a.lo == 0.0 && b.hi.is_infinite()) || (b.lo == 0.0 && a.hi.is_infinite()));
            let lo = round_down_f32(a.lo as f64 * b.lo as f64);
            let lo = if lo.is_nan() { 0.0 } else { norm_zero(lo) };
            let hi = if a.hi.is_infinite() || b.hi.is_infinite() {
                f32::INFINITY
            } else {
                round_up_f32(a.hi as f64 * b.hi as f64)
            };
            let min_abs = m_abs.max(interval_min_abs(lo, hi));
            let may_zero_or_denorm = min_abs < f32::MIN_POSITIVE;
            return Domain {
                lo: if may_zero_or_denorm { lo } else { lo.max(min_abs) },
                hi,
                min_abs: if may_zero_or_denorm { 0.0 } else { min_abs },
                empty: false,
                may_nan: a.may_nan || b.may_nan || zero_inf,
                may_neg_zero: false,
                may_zero_or_denorm,
            };
        }
        if a.hi <= 0.0 && b.hi <= 0.0 {
            let zero_inf = !both_nzn && ((a.hi == 0.0 && b.lo.is_infinite()) || (b.hi == 0.0 && a.lo.is_infinite()));
            let lo = round_down_f32(a.hi as f64 * b.hi as f64);
            let lo = if lo.is_nan() { 0.0 } else { norm_zero(lo) };
            let hi = if a.lo.is_infinite() || b.lo.is_infinite() {
                f32::INFINITY
            } else {
                round_up_f32(a.lo as f64 * b.lo as f64)
            };
            let min_abs = m_abs.max(interval_min_abs(lo, hi));
            let may_zero_or_denorm = min_abs < f32::MIN_POSITIVE;
            return Domain {
                lo: if may_zero_or_denorm { lo } else { lo.max(min_abs) },
                hi,
                min_abs: if may_zero_or_denorm { 0.0 } else { min_abs },
                empty: false,
                may_nan: a.may_nan || b.may_nan || zero_inf,
                may_neg_zero: false,
                may_zero_or_denorm,
            };
        }
        if both_nzn {
            // Mixed-sign product of two guaranteed-nonzero/non-denormal values:
            // `0 * ±inf = NaN` is impossible, and `|a * b| >= m_abs`.
            let may_zero_or_denorm = m_abs < f32::MIN_POSITIVE;
            let (lo, hi) = if (a.lo >= 0.0 && b.hi <= 0.0) || (a.hi <= 0.0 && b.lo >= 0.0) {
                (f32::NEG_INFINITY, if may_zero_or_denorm { 0.0 } else { -m_abs })
            } else {
                (f32::NEG_INFINITY, f32::INFINITY)
            };
            return Domain {
                lo,
                hi,
                min_abs: m_abs,
                empty: false,
                may_nan: a.may_nan || b.may_nan,
                may_neg_zero: may_zero_or_denorm,
                may_zero_or_denorm,
            };
        }
        return Domain::TOP;
    }
    // `f32 * f32` is bit-exact in `f64` (24 + 24 = 48 <= 53 mantissa bits).
    let ps = [
        a.lo as f64 * b.lo as f64,
        a.lo as f64 * b.hi as f64,
        a.hi as f64 * b.lo as f64,
        a.hi as f64 * b.hi as f64,
    ];
    let lo = round_down_f32(ps.into_iter().fold(f64::INFINITY, f64::min));
    let hi = round_up_f32(ps.into_iter().fold(f64::NEG_INFINITY, f64::max));
    let both_pos_no_nz = a.lo >= 0.0 && !a.may_neg_zero && b.lo >= 0.0 && !b.may_neg_zero;
    let both_neg = a.hi < 0.0 && b.hi < 0.0;
    let may_neg_zero = if both_pos_no_nz || both_neg { false } else { lo <= 0.0 && hi >= 0.0 };
    let mut out = normalize_ftz(lo, hi, may_neg_zero, false);
    if m_abs >= f32::MIN_POSITIVE {
        out.min_abs = out.min_abs.max(m_abs);
        out.may_zero_or_denorm = false;
    }
    out
}

pub(super) fn legacy_mul_domain(a: Domain, b: Domain) -> Domain {
    if a.empty || b.empty {
        return Domain::EMPTY;
    }
    if a.is_always_zero_or_denorm() || b.is_always_zero_or_denorm() {
        return Domain::from_bits(0);
    }
    if !a.has_non_nan() || !b.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if a.min_abs >= f32::MIN_POSITIVE && b.min_abs >= f32::MIN_POSITIVE {
        return mul_domain(a, b);
    }
    if !a.is_finite() || !b.is_finite() {
        if a.lo >= 0.0 && b.lo >= 0.0 {
            let mut d = mul_domain(a, b);
            d.may_nan = a.may_nan || b.may_nan;
            if a.may_zero_or_denorm || b.may_zero_or_denorm {
                d.lo = 0.0;
                d.min_abs = 0.0;
                d.may_zero_or_denorm = true;
            }
            return d;
        }
        if a.hi <= 0.0 && b.hi <= 0.0 {
            let mut d = mul_domain(a, b);
            d.may_nan = a.may_nan || b.may_nan;
            if a.may_zero_or_denorm || b.may_zero_or_denorm {
                d.lo = 0.0;
                d.min_abs = 0.0;
                d.may_zero_or_denorm = true;
            }
            return d;
        }
        if !a.may_nan && !b.may_nan {
            if (a.lo >= 0.0 && b.hi <= 0.0) || (a.hi <= 0.0 && b.lo >= 0.0) {
                let (pos, neg) = if a.lo >= 0.0 { (a, b) } else { (b, a) };
                let lo = if pos.hi.is_finite() && neg.lo.is_finite() {
                    norm_zero(round_down_f32(pos.hi as f64 * neg.lo as f64))
                } else {
                    f32::NEG_INFINITY
                };
                return Domain {
                    lo,
                    hi: 0.0,
                    min_abs: 0.0,
                    empty: false,
                    may_nan: false,
                    may_neg_zero: true,
                    may_zero_or_denorm: true,
                };
            }
            return Domain {
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
                min_abs: 0.0,
                empty: false,
                may_nan: false,
                may_neg_zero: true,
                may_zero_or_denorm: true,
            };
        }
        return Domain::TOP;
    }
    let p = mul_domain(a, b);
    if a.may_zero_or_denorm || b.may_zero_or_denorm {
        // Legacy rule yields +0.0 on zero/denormal factor.
        p.join(Domain::from_bits(0))
    } else {
        p
    }
}

pub(super) fn fma_domain(a: Domain, b: Domain, c: Domain) -> Domain {
    if a.empty || b.empty || c.empty {
        return Domain::EMPTY;
    }
    if !a.has_non_nan() || !b.has_non_nan() || !c.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return add_domain(mul_domain(a, b), c);
    }
    // `a * b` is exact in `f64`, then Knuth `TwoSum` with `c` gives exact fused bounds.
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for af in [a.lo, a.hi] {
        for bf in [b.lo, b.hi] {
            let p = af as f64 * bf as f64;
            for cf in [c.lo, c.hi] {
                let cf64 = cf as f64;
                let s = p + cf64;
                let r = s as f32;
                let bb = s - p;
                let err = (p - (s - bb)) + (cf64 - bb);
                let l = if (r as f64) > s || ((r as f64) == s && err < 0.0) { next_down(r) } else { r };
                let h = if (r as f64) < s || ((r as f64) == s && err > 0.0) { next_up(r) } else { r };
                lo = lo.min(l);
                hi = hi.max(h);
            }
        }
    }
    let all_pos_no_nz = a.lo >= 0.0
        && b.lo >= 0.0
        && c.lo >= 0.0
        && !a.may_neg_zero
        && !b.may_neg_zero
        && !c.may_neg_zero;
    let may_neg_zero = if all_pos_no_nz { false } else { lo <= 0.0 && hi >= 0.0 };
    normalize_ftz(lo, hi, may_neg_zero, false)
}

/// IEEE `maxNum` (`NMax`): returns the non-NaN operand if one is NaN.
pub(super) fn max_domain(a: Domain, b: Domain) -> Domain {
    if a.empty || b.empty {
        return Domain::EMPTY;
    }
    let (a_ok, b_ok) = (!a.may_nan && a.has_non_nan(), !b.may_nan && b.has_non_nan());
    let (lo, hi, may_nan) = match (a_ok, b_ok) {
        (true, true) => (a.lo.max(b.lo), a.hi.max(b.hi), false),
        (false, true) => (b.lo, if a.has_non_nan() { a.hi.max(b.hi) } else { b.hi }, false),
        (true, false) => (a.lo, if b.has_non_nan() { a.hi.max(b.hi) } else { a.hi }, false),
        (false, false) => {
            if a.has_non_nan() && b.has_non_nan() {
                (a.lo.max(b.lo), a.hi.max(b.hi), true)
            } else {
                (f32::NEG_INFINITY, f32::INFINITY, true)
            }
        }
    };
    let may_neg_zero = if lo > 0.0 {
        false
    } else {
        a.may_neg_zero || b.may_neg_zero
    };
    let min_abs = interval_min_abs(lo, hi);
    let may_zero_or_denorm = min_abs < f32::MIN_POSITIVE;
    Domain {
        lo: norm_zero(lo),
        hi: norm_zero(hi),
        min_abs,
        empty: false,
        may_nan,
        may_neg_zero,
        may_zero_or_denorm,
    }
}

/// IEEE `minNum` (`NMin`): returns the non-NaN operand if one is NaN.
pub(super) fn min_domain(a: Domain, b: Domain) -> Domain {
    max_domain(a.apply_mods(false, true), b.apply_mods(false, true)).apply_mods(false, true)
}

/// `v_med3_f32(a, b, c)` matching `trans.rs` (`nan_minmax`): returns `min3` if any operand is NaN.
fn med3_domain(a: Domain, b: Domain, c: Domain) -> Domain {
    if a.empty || b.empty || c.empty {
        return Domain::EMPTY;
    }
    // Fast exact case: when two arguments are guaranteed non-NaN (e.g. `med3(x, 0.0, 1.0)`),
    // a NaN third argument produces `min(b, c)` and a non-NaN produces `[min(b,c), max(b,c)]`.
    let non_nan_med = |x: Domain, lo_d: Domain, hi_d: Domain| -> Option<Domain> {
        if lo_d.may_nan || hi_d.may_nan || !lo_d.has_non_nan() || !hi_d.has_non_nan() {
            return None;
        }
        let low = min_domain(lo_d, hi_d);
        let high = max_domain(lo_d, hi_d);
        let mut out = if !x.may_nan && x.has_non_nan() {
            max_domain(low, min_domain(high, x))
        } else {
            // `x` non-NaN lands in `[low.lo, high.hi]`; `x` NaN gives `min3 = low`.
            let joined = low.join(high);
            if x.has_non_nan() {
                let min_abs = interval_min_abs(joined.lo, joined.hi);
                Domain {
                    lo: joined.lo,
                    hi: joined.hi,
                    min_abs,
                    empty: false,
                    may_nan: false,
                    may_neg_zero: low.may_neg_zero || high.may_neg_zero || x.may_neg_zero,
                    may_zero_or_denorm: min_abs < f32::MIN_POSITIVE,
                }
            } else {
                low
            }
        };
        if !x.may_nan && x.has_non_nan() {
            out.may_nan = false;
        }
        Some(out)
    };
    if !a.may_nan && !b.may_nan && !c.may_nan {
        let low = min_domain(a, b);
        let high = max_domain(a, b);
        return max_domain(low, min_domain(high, c));
    }
    if let Some(d) = non_nan_med(a, b, c).or_else(|| non_nan_med(b, a, c)).or_else(|| non_nan_med(c, a, b)) {
        return d;
    }
    let low = min_domain(a, b);
    let high = max_domain(a, b);
    max_domain(low, min_domain(high, c)).join(min_domain(low, c))
}

pub(super) fn round_op_domain(d: Domain, name: &str) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if !d.has_non_nan() {
        return d;
    }
    let f = |x: f32| match name {
        "v_floor_f32" => x.floor(),
        "v_ceil_f32" => x.ceil(),
        "v_trunc_f32" => x.trunc(),
        _ => x.round_ties_even(),
    };
    let lo = norm_zero(f(d.lo));
    let hi = norm_zero(f(d.hi));
    let may_neg_zero = lo <= 0.0 && hi >= 0.0 && (d.may_neg_zero || (name != "v_floor_f32" && d.lo < 0.0));
    let min_abs = interval_min_abs(lo, hi);
    let may_zero_or_denorm = min_abs < f32::MIN_POSITIVE;
    Domain { lo, hi, min_abs, empty: false, may_nan: d.may_nan, may_neg_zero, may_zero_or_denorm }
}

pub(super) fn rcp_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if !d.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if !d.may_nan {
        if d.lo >= f32::MIN_POSITIVE {
            let lo = if d.hi.is_infinite() {
                0.0
            } else {
                next_down_n(round_down_f32(1.0 / d.hi as f64), 4)
            };
            let hi = next_up_n(round_up_f32(1.0 / d.lo as f64), 4);
            if hi.is_finite() {
                return normalize_ftz(lo.max(0.0), hi, false, lo < f32::MIN_POSITIVE);
            }
        } else if d.hi <= -f32::MIN_POSITIVE {
            let lo = next_down_n(round_down_f32(1.0 / d.hi as f64), 4);
            let hi = if d.lo.is_infinite() {
                0.0
            } else {
                next_up_n(round_up_f32(1.0 / d.lo as f64), 4)
            };
            if lo.is_finite() {
                let hi = hi.min(0.0);
                let zero = hi > -f32::MIN_POSITIVE;
                return normalize_ftz(lo, hi, zero, zero);
            }
        }
    }
    // For |x| <= 2^125, rcp(x) is never zero or denormal (even for x == ±0 or NaN;
    // matches `rcp_round::RCP_EXP_MAX = 251`).
    if d.lo >= -RCP_SAFE_MAX && d.hi <= RCP_SAFE_MAX {
        let max_abs = (-d.lo).max(d.hi);
        let min_abs = if max_abs == 0.0 {
            f32::INFINITY
        } else {
            next_down_n(round_down_f32(1.0 / max_abs as f64), 4).max(f32::MIN_POSITIVE)
        };
        let (lo, hi) = if d.lo >= f32::MIN_POSITIVE {
            (min_abs, next_up_n(round_up_f32(1.0 / d.lo as f64), 4))
        } else if d.hi <= -f32::MIN_POSITIVE {
            (next_down_n(round_down_f32(1.0 / d.hi as f64), 4), -min_abs)
        } else if d.lo >= 0.0 && !d.may_neg_zero {
            (min_abs, f32::INFINITY)
        } else if d.hi <= 0.0 && !d.may_zero_or_denorm {
            (f32::NEG_INFINITY, -min_abs)
        } else {
            (f32::NEG_INFINITY, f32::INFINITY)
        };
        return Domain {
            lo,
            hi,
            min_abs,
            empty: false,
            may_nan: d.may_nan,
            may_neg_zero: false,
            may_zero_or_denorm: false,
        };
    }
    Domain::TOP
}

pub(super) fn rsq_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if !d.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if !d.may_nan && d.lo >= f32::MIN_POSITIVE {
        let lo = if d.hi.is_infinite() {
            0.0
        } else {
            next_down_n(round_down_f32(1.0 / (d.hi as f64).sqrt()), 4)
        };
        let hi = next_up_n(round_up_f32(1.0 / (d.lo as f64).sqrt()), 4);
        if hi.is_finite() {
            return normalize_ftz(lo.max(0.0), hi, false, lo < f32::MIN_POSITIVE);
        }
    }
    // For every f32 x != +inf, rsq(x) is in {NaN, ±inf} ∪ [5.42e-20, +inf) -> always NZN!
    if d.hi < f32::INFINITY {
        let lo = if d.lo < 0.0 || d.may_neg_zero { f32::NEG_INFINITY } else { RSQ_MIN_ABS };
        let may_nan = d.may_nan || d.lo < 0.0;
        let min_abs = if d.lo >= 0.0 && d.hi > 0.0 {
            next_down_n(round_down_f32(1.0 / (d.hi as f64).sqrt()), 4).max(RSQ_MIN_ABS)
        } else {
            RSQ_MIN_ABS
        };
        return Domain {
            lo,
            hi: f32::INFINITY,
            min_abs,
            empty: false,
            may_nan,
            may_neg_zero: false,
            may_zero_or_denorm: false,
        };
    }
    Domain::TOP
}

pub(super) fn sqrt_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if !d.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if d.hi <= -f32::MIN_POSITIVE {
        return Domain::NAN_ONLY;
    }
    if d.lo >= f32::MIN_POSITIVE {
        let lo = next_down_n(round_down_f32((d.lo as f64).sqrt()), 2).max(f32::MIN_POSITIVE);
        let hi = if d.hi.is_infinite() {
            f32::INFINITY
        } else {
            next_up_n(round_up_f32((d.hi as f64).sqrt()), 2)
        };
        return Domain {
            lo,
            hi,
            min_abs: lo,
            empty: false,
            may_nan: d.may_nan,
            may_neg_zero: false,
            may_zero_or_denorm: false,
        };
    }
    if d.may_nan || d.lo < 0.0 || !d.hi.is_finite() {
        return Domain::TOP;
    }
    let lo = next_down_n(round_down_f32((d.lo as f64).sqrt()), 2).max(0.0);
    let hi = next_up_n(round_up_f32((d.hi as f64).sqrt()), 2);
    normalize_ftz(lo, hi, d.may_neg_zero && lo == 0.0, lo < f32::MIN_POSITIVE)
}

pub(super) fn exp2_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if !d.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if d.lo >= -125.0 {
        let lo = next_down_n(round_down_f32((d.lo as f64).exp2()), 4).max(f32::MIN_POSITIVE);
        let hi = if d.hi > 126.0 {
            f32::INFINITY
        } else {
            next_up_n(round_up_f32((d.hi as f64).exp2()), 4)
        };
        return Domain {
            lo,
            hi,
            min_abs: lo,
            empty: false,
            may_nan: d.may_nan,
            may_neg_zero: false,
            may_zero_or_denorm: false,
        };
    }
    if d.may_nan || d.hi > 126.0 {
        return Domain::TOP;
    }
    let lo = if d.lo.is_infinite() {
        0.0
    } else {
        next_down_n(round_down_f32((d.lo as f64).exp2()), 4).max(0.0)
    };
    let hi = next_up_n(round_up_f32((d.hi as f64).exp2()), 4);
    if hi.is_finite() {
        normalize_ftz(lo, hi, false, lo < f32::MIN_POSITIVE)
    } else {
        Domain::TOP
    }
}

pub(super) fn log2_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if !d.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    if d.may_nan || d.lo < f32::MIN_POSITIVE || !d.hi.is_finite() {
        return Domain::TOP;
    }
    let lo = next_down_n(round_down_f32((d.lo as f64).log2()), 4);
    let hi = next_up_n(round_up_f32((d.hi as f64).log2()), 4);
    let zero = lo < f32::MIN_POSITIVE && hi > -f32::MIN_POSITIVE;
    normalize_ftz(lo, hi, zero, zero)
}

/// Sound `f32` division (`a / b`), accounting for Vulkan's 2.5 ULP bound, `±0`, `±inf`, and `NaN`.
pub(super) fn div_domain(a: Domain, b: Domain) -> Domain {
    if a.empty || b.empty {
        return Domain::EMPTY;
    }
    if !a.has_non_nan() || !b.has_non_nan() {
        return Domain::NAN_ONLY;
    }
    // Tight finite non-NaN positive/negative denominator cases.
    if !a.may_nan && !b.may_nan && a.is_finite() && b.lo >= f32::MIN_POSITIVE && b.hi.is_finite() {
        let qs = [
            a.lo as f64 / b.lo as f64,
            a.lo as f64 / b.hi as f64,
            a.hi as f64 / b.lo as f64,
            a.hi as f64 / b.hi as f64,
        ];
        let lo = next_down_n(round_down_f32(qs.into_iter().fold(f64::INFINITY, f64::min)), 4);
        let hi = next_up_n(round_up_f32(qs.into_iter().fold(f64::NEG_INFINITY, f64::max)), 4);
        if lo.is_finite() && hi.is_finite() {
            let mut out = normalize_ftz(lo, hi, lo <= 0.0 && hi >= 0.0 && a.lo <= 0.0, false);
            if a.min_abs >= f32::MIN_POSITIVE {
                let m = next_down_n(round_down_f32(a.min_abs as f64 / b.hi as f64), 4);
                if m >= f32::MIN_POSITIVE {
                    out.min_abs = out.min_abs.max(m);
                    out.may_zero_or_denorm = false;
                }
            }
            return out;
        }
    }
    if !a.may_nan && !b.may_nan && a.is_finite() && b.hi <= -f32::MIN_POSITIVE && b.lo.is_finite() {
        let qs = [
            a.lo as f64 / b.lo as f64,
            a.lo as f64 / b.hi as f64,
            a.hi as f64 / b.lo as f64,
            a.hi as f64 / b.hi as f64,
        ];
        let lo = next_down_n(round_down_f32(qs.into_iter().fold(f64::INFINITY, f64::min)), 4);
        let hi = next_up_n(round_up_f32(qs.into_iter().fold(f64::NEG_INFINITY, f64::max)), 4);
        if lo.is_finite() && hi.is_finite() {
            let mut out = normalize_ftz(lo, hi, lo <= 0.0 && hi >= 0.0, false);
            if a.min_abs >= f32::MIN_POSITIVE {
                let m = next_down_n(round_down_f32(a.min_abs as f64 / (-b.lo) as f64), 4);
                if m >= f32::MIN_POSITIVE {
                    out.min_abs = out.min_abs.max(m);
                    out.may_zero_or_denorm = false;
                }
            }
            return out;
        }
    }
    // A finite number over a positive one with no upper bound (`1 / NMax(eps, x)`): between `0` and `a / b.lo`.
    if !a.may_nan && !b.may_nan && a.is_finite() && b.lo >= f32::MIN_POSITIVE && b.hi == f32::INFINITY {
        let lo = next_down_n(round_down_f32((a.lo as f64 / b.lo as f64).min(0.0)), 4);
        let hi = next_up_n(round_up_f32((a.hi as f64 / b.lo as f64).max(0.0)), 4);
        if lo.is_finite() && hi.is_finite() {
            return normalize_ftz(lo, hi, true, true);
        }
    }
    // General NZN case: if `|a| >= min_a > 0` and `|b| <= 2^125`, then
    // `a / ±0 = ±inf`, `a / NaN = NaN`, `±inf / finite = ±inf`, and `|a / b| >= min_a / max_b`.
    if a.min_abs >= f32::MIN_POSITIVE && b.lo >= -RCP_SAFE_MAX && b.hi <= RCP_SAFE_MAX {
        let max_b = (-b.lo).max(b.hi);
        let min_abs = if max_b == 0.0 {
            f32::INFINITY
        } else {
            next_down_n(round_down_f32(a.min_abs as f64 / max_b as f64), 4)
        };
        if min_abs >= f32::MIN_POSITIVE {
            return Domain {
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
                min_abs,
                empty: false,
                may_nan: true,
                may_neg_zero: false,
                may_zero_or_denorm: false,
            };
        }
    }
    Domain::TOP
}

pub(super) fn fract_domain(a: Domain) -> Domain {
    if a.empty {
        Domain::EMPTY
    } else if !a.has_non_nan() {
        Domain::NAN_ONLY
    } else if a.is_finite() {
        Domain::finite_range(0.0, BELOW_ONE, false, true)
    } else {
        Domain {
            lo: 0.0,
            hi: BELOW_ONE,
            min_abs: 0.0,
            empty: false,
            may_nan: true,
            may_neg_zero: false,
            may_zero_or_denorm: true,
        }
    }
}

pub(super) fn sin_cos_domain(a: Domain) -> Domain {
    if a.empty {
        Domain::EMPTY
    } else if !a.has_non_nan() {
        Domain::NAN_ONLY
    } else if !a.may_nan && a.lo > -BOUND_100 && a.hi < BOUND_100 {
        Domain::finite_range(-1.0, 1.0, true, true)
    } else {
        Domain {
            lo: -1.0,
            hi: 1.0,
            min_abs: 0.0,
            empty: false,
            may_nan: true,
            may_neg_zero: true,
            may_zero_or_denorm: true,
        }
    }
}

fn const_bits(op: Operand) -> Option<u32> {
    match op {
        Operand::Literal(word) => Some(word),
        Operand::Const(code) => Some(const_value(code) as u32),
        _ => None,
    }
}

struct LinearMul {
    coeff: f32,
    lo: i64,
    hi: i64,
}

struct Flow {
    map: HashMap<Value, Domain>,
    changes: HashMap<Value, u8>,
    ints: HashMap<Value, IntInfo>,
    int_changes: HashMap<Value, u8>,
    linear: HashMap<Value, LinearSource>,
    lin_mul: HashMap<Value, LinearMul>,
}

impl Flow {
    fn get(&self, value: Value) -> Domain {
        self.map.get(&value).copied().unwrap_or(Domain::TOP)
    }

    fn get_int(&self, value: Value) -> IntInfo {
        self.ints.get(&value).copied().unwrap_or(IntInfo::TOP)
    }

    fn update(&mut self, value: Value, new: Domain) -> bool {
        let old = self.get(value);
        let count = self.changes.get(&value).copied().unwrap_or(0);
        let next = if count >= WIDEN_AFTER { old.widen(new) } else { old.join(new) };
        if next == old {
            return false;
        }
        self.map.insert(value, next);
        self.changes.insert(value, count.saturating_add(1));
        true
    }

    fn update_int(&mut self, value: Value, new: IntInfo) -> bool {
        let old = self.get_int(value);
        let count = self.int_changes.get(&value).copied().unwrap_or(0);
        let next = if count >= WIDEN_AFTER { old.widen(new) } else { old.join(new) };
        if next == old {
            return false;
        }
        self.ints.insert(value, next);
        self.int_changes.insert(value, count.saturating_add(1));
        true
    }

    fn raw_operand(&self, inst: &Inst, op: Operand) -> Domain {
        match op {
            Operand::Literal(word) => Domain::from_bits(word),
            Operand::Const(code) => Domain::from_bits(const_value(code) as u32),
            Operand::Vector { .. } | Operand::Scalar { .. } => {
                inst.read(register_of(op)).map_or(Domain::TOP, |val| self.get(val))
            }
            Operand::Attr { .. } => Domain::TOP,
        }
    }

    fn raw_int_operand(&self, inst: &Inst, op: Operand) -> IntInfo {
        match op {
            Operand::Literal(word) => IntInfo::exact(word),
            Operand::Const(code) => IntInfo::exact(const_value(code) as u32),
            Operand::Vector { .. } | Operand::Scalar { .. } => {
                inst.read(register_of(op)).map_or(IntInfo::TOP, |val| self.get_int(val))
            }
            Operand::Attr { .. } => IntInfo::TOP,
        }
    }

    fn valu_operand(&self, inst: &Inst, v: &Valu, at: usize) -> Domain {
        if v.sdwa.is_some() || v.dpp.is_some() {
            return Domain::TOP;
        }
        let Some(&op) = v.src.get(at) else {
            return Domain::TOP;
        };
        let d = self.raw_operand(inst, op);
        d.apply_mods(v.abs >> at & 1 != 0, v.neg >> at & 1 != 0)
    }

    fn linear_bounds(&self, inst: &Inst, v: &Valu, at: usize) -> Option<(i64, i64)> {
        if v.abs >> at & 1 != 0 {
            return None;
        }
        let op = *v.src.get(at)?;
        let val = match op {
            Operand::Vector { .. } | Operand::Scalar { .. } => inst.read(register_of(op))?,
            _ => return None,
        };
        let neg = (v.neg >> at & 1) != 0;
        let (lo, hi) = match self.linear.get(&val).copied().unwrap_or(LinearSource::None) {
            LinearSource::None => return None,
            LinearSource::UByte => (0i64, 255i64),
            LinearSource::U32(iv) => {
                let info = self.get_int(iv);
                if !info.is_exact_u32_range() {
                    return None;
                }
                (i64::from(info.u_lo), i64::from(info.u_hi))
            }
            LinearSource::I32(iv) => {
                let info = self.get_int(iv);
                if !info.is_exact_i32_range() {
                    return None;
                }
                (i64::from(info.s_lo), i64::from(info.s_hi))
            }
        };
        if neg { Some((-hi, -lo)) } else { Some((lo, hi)) }
    }

    fn lin_mul_of(&self, inst: &Inst, v: &Valu, at: usize) -> Option<(f32, i64, i64)> {
        if v.abs >> at & 1 != 0 {
            return None;
        }
        let op = *v.src.get(at)?;
        let val = match op {
            Operand::Vector { .. } | Operand::Scalar { .. } => inst.read(register_of(op))?,
            _ => return None,
        };
        let lm = self.lin_mul.get(&val)?;
        let coeff = if v.neg >> at & 1 != 0 { -lm.coeff } else { lm.coeff };
        Some((coeff, lm.lo, lm.hi))
    }

    #[allow(clippy::too_many_arguments)] fn sharpen_linear_fma(
        &self,
        inst: &Inst,
        v: &Valu,
        a: Domain,
        b: Domain,
        c: Domain,
        fused: bool,
        mut out: Domain,
    ) -> Domain {
        let Some(cv) = c.exact_finite_const() else {
            return out;
        };
        let try_pair = |coeff: Option<f32>, bounds: Option<(i64, i64)>| -> Option<f32> {
            discrete_linear_min_abs(coeff?, cv, bounds?.0, bounds?.1, fused)
        };
        let m = try_pair(a.exact_finite_const(), self.linear_bounds(inst, v, 1))
            .or_else(|| try_pair(b.exact_finite_const(), self.linear_bounds(inst, v, 0)));
        if let Some(min_abs) = m
            && min_abs >= f32::MIN_POSITIVE
        {
            out.min_abs = out.min_abs.max(min_abs);
            out.may_zero_or_denorm = false;
        }
        out
    }

    fn sharpen_linear_add(
        &self,
        inst: &Inst,
        v: &Valu,
        p_idx: usize,
        c_dom: Domain,
        mut out: Domain,
    ) -> Domain {
        let Some(cv) = c_dom.exact_finite_const() else {
            return out;
        };
        let Some((coeff, lo, hi)) = self.lin_mul_of(inst, v, p_idx) else {
            return out;
        };
        if let Some(min_abs) = discrete_linear_min_abs(coeff, cv, lo, hi, false)
            && min_abs >= f32::MIN_POSITIVE
        {
            out.min_abs = out.min_abs.max(min_abs);
            out.may_zero_or_denorm = false;
        }
        out
    }

    fn transfer_bitwise(&self, inst: &Inst, name: &str, src: &[Operand]) -> Domain {
        let (Some(&op0), Some(&op1)) = (src.first(), src.get(1)) else {
            return Domain::TOP;
        };
        let (c0, c1) = (const_bits(op0), const_bits(op1));
        let other = |which: usize| self.raw_operand(inst, if which == 0 { op1 } else { op0 });
        match name {
            "v_and_b32" | "s_and_b32" => match (c0, c1) {
                (Some(0), _) | (_, Some(0)) => Domain::from_bits(0),
                (Some(0x7fff_ffff), _) => other(0).apply_mods(true, false),
                (_, Some(0x7fff_ffff)) => other(1).apply_mods(true, false),
                (Some(0xffff_ffff), _) => other(0),
                (_, Some(0xffff_ffff)) => other(1),
                // Any AND mask clearing at least one exponent bit can never yield Inf or NaN.
                (Some(m), _) | (_, Some(m)) if m & 0x7f80_0000 != 0x7f80_0000 => {
                    let max_pos = f32::from_bits(m & 0x7fff_ffff);
                    let neg = m & 0x8000_0000 != 0;
                    Domain::finite_range(if neg { -max_pos } else { 0.0 }, max_pos, neg, true)
                }
                _ => Domain::TOP,
            },
            "v_or_b32" | "s_or_b32" => match (c0, c1) {
                (Some(0x8000_0000), _) => other(0).apply_mods(true, true),
                (_, Some(0x8000_0000)) => other(1).apply_mods(true, true),
                (Some(0), _) => other(0),
                (_, Some(0)) => other(1),
                _ => Domain::TOP,
            },
            "v_xor_b32" | "s_xor_b32" => match (c0, c1) {
                (Some(0x8000_0000), _) => other(0).apply_mods(false, true),
                (_, Some(0x8000_0000)) => other(1).apply_mods(false, true),
                (Some(0), _) => other(0),
                (_, Some(0)) => other(1),
                _ => Domain::TOP,
            },
            _ => Domain::TOP,
        }
    }

    fn record_linear_mul(&mut self, value: Value, inst: &Inst, v: &Valu, a: Domain, b: Domain) {
        if v.omod != 0 || v.clamp || v.sdwa.is_some() || v.dpp.is_some() {
            return;
        }
        let lm = if let (Some(c), Some((lo, hi))) = (a.exact_finite_const(), self.linear_bounds(inst, v, 1)) {
            Some(LinearMul { coeff: c, lo, hi })
        } else if let (Some(c), Some((lo, hi))) = (b.exact_finite_const(), self.linear_bounds(inst, v, 0)) {
            Some(LinearMul { coeff: c, lo, hi })
        } else {
            None
        };
        if let Some(lm) = lm {
            self.lin_mul.insert(value, lm);
        } else {
            self.lin_mul.remove(&value);
        }
    }

    fn transfer_int_inst(&mut self, inst: &Inst) -> bool {
        let Some(dst) = dst_reg(inst) else { return false };
        let Some(value) = inst.write(dst) else { return false };
        let Some(info) = transfer_int(inst, |op| self.raw_int_operand(inst, op)) else {
            return false;
        };
        self.update_int(value, info)
    }

    fn transfer(&mut self, inst: &Inst) -> Option<(Value, Domain)> {
        let name = inst.name();
        if !modelled(inst) {
            return None;
        }
        match &inst.fields {
            Fields::Sop { dst, src, .. } => {
                let value = inst.write(register_of((*dst)?))?;
                let d = match name {
                    "s_mov_b32" => {
                        if let Some(&op0) = src.first()
                            && matches!(op0, Operand::Vector { .. } | Operand::Scalar { .. })
                            && let Some(sv) = inst.read(register_of(op0))
                            && let Some(&ls) = self.linear.get(&sv)
                        {
                            self.linear.insert(value, ls);
                        }
                        self.raw_operand(inst, *src.first()?)
                    }
                    "s_cselect_b32" => self
                        .raw_operand(inst, *src.first()?)
                        .join(self.raw_operand(inst, *src.get(1)?)),
                    "s_and_b32" | "s_or_b32" | "s_xor_b32" => self.transfer_bitwise(inst, name, src),
                    _ => return None,
                };
                let d = if int_op_is_modelled(inst) {
                    let kb = known_bits_domain(self.get_int(value));
                    d.intersect(kb)
                } else {
                    d
                };
                Some((value, d))
            }
            Fields::Ds { dst, data, .. } => {
                let value = inst.write(register_of((*dst)?))?;
                let d = data
                    .first()
                    .map_or(Domain::TOP, |op| self.raw_operand(inst, *op))
                    .join(Domain::from_bits(0));
                Some((value, d))
            }
            Fields::Valu(v) => {
                let dst_op = v.dst?;
                let dst = register_of(dst_op);
                let value = inst.write(dst)?;
                if v.sdwa.is_some() || v.dpp.is_some() {
                    return Some((value, Domain::TOP));
                }
                if v.clamp && !is_valu_named(name) {
                    return Some((
                        value,
                        Domain {
                            lo: 0.0,
                            hi: 1.0,
                            min_abs: 0.0,
                            empty: false,
                            may_nan: false,
                            may_neg_zero: true,
                            may_zero_or_denorm: true,
                        },
                    ));
                }
                let s_vals = [
                    self.valu_operand(inst, v, 0),
                    self.valu_operand(inst, v, 1),
                    self.valu_operand(inst, v, 2),
                ];
                let s = |at: usize| s_vals[at];
                let raw = match name {
                    "v_mov_b32" | "v_cndmask_b32" if v.neg | v.abs != 0 => Domain::TOP,
                    "v_mov_b32" => {
                        if let Some(&op0) = v.src.first()
                            && matches!(op0, Operand::Vector { .. } | Operand::Scalar { .. })
                            && let Some(sv) = inst.read(register_of(op0))
                            && let Some(&ls) = self.linear.get(&sv)
                        {
                            self.linear.insert(value, ls);
                        }
                        s(0)
                    }
                    "v_cndmask_b32" => s(0).join(s(1)),
                    "v_and_b32" | "v_or_b32" | "v_xor_b32" => {
                        let d = self.transfer_bitwise(inst, name, &v.src);
                        d.intersect(known_bits_domain(self.get_int(value)))
                    }
                    "v_readfirstlane_b32" | "v_readlane_b32" | "v_permlane16_b32" | "v_permlanex16_b32" => {
                        self.raw_operand(inst, *v.src.first()?).join(Domain::from_bits(0))
                    }
                    "v_cvt_f32_i32" => {
                        let info = v
                            .src
                            .first()
                            .copied()
                            .map_or(IntInfo::TOP, |op| self.raw_int_operand(inst, op));
                        if let Some(&op0) = v.src.first()
                            && matches!(op0, Operand::Vector { .. } | Operand::Scalar { .. })
                            && let Some(iv) = inst.read(register_of(op0))
                        {
                            self.linear.insert(value, LinearSource::I32(iv));
                        }
                        if info.empty {
                            Domain::EMPTY
                        } else {
                            let lo = round_down_f32(f64::from(info.s_lo));
                            let hi = round_up_f32(f64::from(info.s_hi));
                            Domain::finite_range(lo, hi, false, lo < f32::MIN_POSITIVE && hi > -f32::MIN_POSITIVE)
                        }
                    }
                    "v_cvt_f32_u32" => {
                        let info = v
                            .src
                            .first()
                            .copied()
                            .map_or(IntInfo::TOP, |op| self.raw_int_operand(inst, op));
                        if let Some(&op0) = v.src.first()
                            && matches!(op0, Operand::Vector { .. } | Operand::Scalar { .. })
                            && let Some(iv) = inst.read(register_of(op0))
                        {
                            self.linear.insert(value, LinearSource::U32(iv));
                        }
                        if info.empty {
                            Domain::EMPTY
                        } else {
                            let lo = round_down_f32(f64::from(info.u_lo));
                            let hi = round_up_f32(f64::from(info.u_hi));
                            Domain::finite_range(lo, hi, false, lo < f32::MIN_POSITIVE)
                        }
                    }
                    "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                        self.linear.insert(value, LinearSource::UByte);
                        Domain::finite_range(0.0, 255.0, false, true)
                    }
                    "v_cvt_f32_f16" => {
                        if !is_cvt_f32_f16(v, name) || (v.neg | v.abs) != 0 {
                            Domain::TOP
                        } else {
                            let info = v
                                .src
                                .first()
                                .copied()
                                .map_or(IntInfo::TOP, |op| self.raw_int_operand(inst, op));
                            cvt_f32_f16_domain(info)
                        }
                    }
                    "v_rcp_f32" | "v_rcp_iflag_f32" => rcp_domain(s(0)),
                    "v_rsq_f32" => rsq_domain(s(0)),
                    "v_sqrt_f32" => sqrt_domain(s(0)),
                    "v_exp_f32" => exp2_domain(s(0)),
                    "v_log_f32" => log2_domain(s(0)),
                    "v_sin_f32" | "v_cos_f32" => {
                        let a = s(0);
                        if a.empty {
                            Domain::EMPTY
                        } else if !a.has_non_nan() {
                            Domain::NAN_ONLY
                        } else if !a.may_nan && a.lo > -BOUND_100 && a.hi < BOUND_100 {
                            Domain::finite_range(-1.0, 1.0, true, true)
                        } else {
                            Domain {
                                lo: -1.0,
                                hi: 1.0,
                                min_abs: 0.0,
                                empty: false,
                                may_nan: true,
                                may_neg_zero: true,
                                may_zero_or_denorm: true,
                            }
                        }
                    }
                    "v_fract_f32" => {
                        let a = s(0);
                        if a.empty {
                            Domain::EMPTY
                        } else if !a.has_non_nan() {
                            Domain::NAN_ONLY
                        } else if a.is_finite() {
                            Domain::finite_range(0.0, BELOW_ONE, false, true)
                        } else {
                            Domain {
                                lo: 0.0,
                                hi: BELOW_ONE,
                                min_abs: 0.0,
                                empty: false,
                                may_nan: true,
                                may_neg_zero: false,
                                may_zero_or_denorm: true,
                            }
                        }
                    }
                    "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32" => round_op_domain(s(0), name),
                    "v_min_f32" => min_domain(s(0), s(1)),
                    "v_max_f32" => max_domain(s(0), s(1)),
                    "v_min3_f32" => min_domain(min_domain(s(0), s(1)), s(2)),
                    "v_max3_f32" => max_domain(max_domain(s(0), s(1)), s(2)),
                    "v_med3_f32" => med3_domain(s(0), s(1), s(2)),
                    "v_add_f32" => {
                        let (a, b) = (s(0), s(1));
                        let out = add_domain(a, b);
                        let out = self.sharpen_linear_add(inst, v, 0, b, out);
                        self.sharpen_linear_add(inst, v, 1, a, out)
                    }
                    "v_sub_f32" => {
                        let (a, b) = (s(0), s(1).apply_mods(false, true));
                        let out = add_domain(a, b);
                        self.sharpen_linear_add(inst, v, 0, b, out)
                    }
                    "v_subrev_f32" => {
                        let (a, b) = (s(1), s(0).apply_mods(false, true));
                        let out = add_domain(a, b);
                        self.sharpen_linear_add(inst, v, 1, b, out)
                    }
                    "v_mul_f32" => {
                        let (a, b) = (s(0), s(1));
                        if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(a, false)
                        } else {
                            self.record_linear_mul(value, inst, v, a, b);
                            mul_domain(a, b)
                        }
                    }
                    "v_mul_legacy_f32" | "v_mul_f32_legacy" => {
                        let (a, b) = (s(0), s(1));
                        if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(a, true)
                        } else {
                            self.record_linear_mul(value, inst, v, a, b);
                            legacy_mul_domain(a, b)
                        }
                    }
                    "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                        let (a, b, c) = (s(0), s(1), s(2));
                        let out = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            add_domain(square_domain(a, false), c)
                        } else {
                            fma_domain(a, b, c)
                        };
                        self.sharpen_linear_fma(inst, v, a, b, c, true, out)
                    }
                    "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" => {
                        let (a, b, c) = (s(0), s(1), s(2));
                        let p = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(a, false)
                        } else {
                            mul_domain(a, b)
                        };
                        let out = add_domain(p, c);
                        self.sharpen_linear_fma(inst, v, a, b, c, false, out)
                    }
                    "v_mad_legacy_f32" => {
                        let (a, b, c) = (s(0), s(1), s(2));
                        let p = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(a, true)
                        } else {
                            legacy_mul_domain(a, b)
                        };
                        let out = add_domain(p, c);
                        self.sharpen_linear_fma(inst, v, a, b, c, false, out)
                    }
                    "v_fmac_f32" => {
                        let acc = inst.read(dst).map_or(Domain::TOP, |val| self.get(val));
                        let acc = acc.apply_mods(v.abs >> 2 & 1 != 0, v.neg >> 2 & 1 != 0);
                        let (a, b) = (s(0), s(1));
                        let out = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            add_domain(square_domain(a, false), acc)
                        } else {
                            fma_domain(a, b, acc)
                        };
                        self.sharpen_linear_fma(inst, v, a, b, acc, true, out)
                    }
                    "v_mac_f32" => {
                        let acc = inst.read(dst).map_or(Domain::TOP, |val| self.get(val));
                        let acc = acc.apply_mods(v.abs >> 2 & 1 != 0, v.neg >> 2 & 1 != 0);
                        let (a, b) = (s(0), s(1));
                        let p = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(a, false)
                        } else {
                            mul_domain(a, b)
                        };
                        let out = add_domain(p, acc);
                        self.sharpen_linear_fma(inst, v, a, b, acc, false, out)
                    }
                    "v_fmac_legacy_f32" | "v_mac_legacy_f32" => {
                        let acc = inst.read(dst).map_or(Domain::TOP, |val| self.get(val));
                        let (a, b) = (s(0), s(1));
                        let p = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(a, true)
                        } else {
                            legacy_mul_domain(a, b)
                        };
                        let out = add_domain(p, acc);
                        self.sharpen_linear_fma(inst, v, a, b, acc, false, out)
                    }
                    "v_fma_legacy_f32" => {
                        let (a, b, c) = (s(0), s(1), s(2));
                        let out = if a.is_always_zero_or_denorm() || b.is_always_zero_or_denorm() {
                            add_domain(Domain::from_bits(0), c)
                        } else if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            add_domain(square_domain(a, false), c)
                        } else {
                            fma_domain(a, b, c)
                        };
                        self.sharpen_linear_fma(inst, v, a, b, c, true, out)
                    }
                    _ => return None,
                };
                let result = if matches!(
                    name,
                    "v_mov_b32"
                        | "v_cndmask_b32"
                        | "v_and_b32"
                        | "v_or_b32"
                        | "v_xor_b32"
                        | "v_readfirstlane_b32"
                        | "v_readlane_b32"
                        | "v_permlane16_b32"
                        | "v_permlanex16_b32"
                ) {
                    raw
                } else {
                    raw.apply_output(v)
                };
                Some((value, result))
            }
            _ => None,
        }
    }
}

fn dst_reg(inst: &Inst) -> Option<victory_shader::ir::Reg> {
    match &inst.fields {
        Fields::Sop { dst, .. } => (*dst).map(register_of),
        Fields::Ds { dst, .. } => (*dst).map(register_of),
        Fields::Valu(v) => v.dst.map(register_of),
        _ => None,
    }
}

fn modelled(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Sop { dst, .. } => {
            dst.is_some() && matches!(name, "s_mov_b32" | "s_cselect_b32" | "s_and_b32" | "s_or_b32" | "s_xor_b32")
        }
        Fields::Ds { dst, .. } => {
            dst.is_some() && matches!(name, "ds_bpermute_b32" | "ds_permute_b32")
        }
        Fields::Valu(v) => {
            v.dst.is_some() && (is_valu_named(name) || (v.clamp && super::Emitter::produces_float(name)))
        }
        _ => false,
    }
}

fn is_valu_named(name: &str) -> bool {
    matches!(
        name,
        "v_mov_b32"
            | "v_cndmask_b32"
            | "v_and_b32"
            | "v_or_b32"
            | "v_xor_b32"
            | "v_readfirstlane_b32"
            | "v_readlane_b32"
            | "v_permlane16_b32"
            | "v_permlanex16_b32"
            | "v_cvt_f32_i32"
            | "v_cvt_f32_u32"
            | "v_cvt_f32_f16"
            | "v_cvt_f32_ubyte0"
            | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3"
            | "v_rcp_f32"
            | "v_rcp_iflag_f32"
            | "v_rsq_f32"
            | "v_sqrt_f32"
            | "v_exp_f32"
            | "v_log_f32"
            | "v_sin_f32"
            | "v_cos_f32"
            | "v_fract_f32"
            | "v_floor_f32"
            | "v_ceil_f32"
            | "v_trunc_f32"
            | "v_rndne_f32"
            | "v_min_f32"
            | "v_max_f32"
            | "v_min3_f32"
            | "v_max3_f32"
            | "v_med3_f32"
            | "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_mul_legacy_f32"
            | "v_mul_f32_legacy"
            | "v_fma_f32"
            | "v_fmaak_f32"
            | "v_fmamk_f32"
            | "v_mad_f32"
            | "v_madak_f32"
            | "v_madmk_f32"
            | "v_mad_legacy_f32"
            | "v_fmac_f32"
            | "v_mac_f32"
            | "v_fmac_legacy_f32"
            | "v_mac_legacy_f32"
            | "v_fma_legacy_f32"
    )
}

/// Runs the exact forward interval dataflow analysis and returns the projected fact map.
pub(crate) fn analyze(ir: &Program) -> Option<HashMap<Value, u8>> {
    let mut flow = Flow {
        map: HashMap::default(),
        changes: HashMap::default(),
        ints: HashMap::default(),
        int_changes: HashMap::default(),
        linear: HashMap::default(),
        lin_mul: HashMap::default(),
    };
    for block in &ir.blocks {
        for phi in &block.phis {
            flow.map.insert(phi.value, Domain::EMPTY);
            flow.ints.insert(phi.value, IntInfo::EMPTY);
        }
        for inst in &block.insts {
            let m_dst = if modelled(inst) { dst_reg(inst) } else { None };
            let i_dst = if int_op_is_modelled(inst) { dst_reg(inst) } else { None };
            for (reg, value) in &inst.writes {
                flow.map.insert(*value, if Some(*reg) == m_dst { Domain::EMPTY } else { Domain::TOP });
                flow.ints.insert(*value, if Some(*reg) == i_dst { IntInfo::EMPTY } else { IntInfo::TOP });
            }
        }
    }
    let mut converged = false;
    for _ in 0..MAX_ITERS {
        let mut changed = false;
        for block in &ir.blocks {
            for phi in &block.phis {
                let joined = phi.args.iter().fold(Domain::EMPTY, |acc, a| acc.join(flow.get(*a)));
                changed |= flow.update(phi.value, joined);
                let ijoined = phi.args.iter().fold(IntInfo::EMPTY, |acc, a| acc.join(flow.get_int(*a)));
                changed |= flow.update_int(phi.value, ijoined);
            }
            for inst in &block.insts {
                changed |= flow.transfer_int_inst(inst);
                if let Some((value, new)) = flow.transfer(inst) {
                    changed |= flow.update(value, new);
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }
    let mut out = HashMap::default();
    for (val, dom) in flow.map {
        let facts = dom.to_facts();
        if facts != 0 {
            out.insert(val, facts);
        }
    }
    Some(out)
}
