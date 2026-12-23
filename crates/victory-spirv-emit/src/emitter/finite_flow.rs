//! `VICTORY_FINITE_FLOW=1` (default off; keyed in both shader caches): an exact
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
use super::operands::{const_value, register_of};

/// Whether `VICTORY_FINITE_FLOW=1` is enabled (default off).
pub fn enabled() -> bool {
    std::env::var_os("VICTORY_FINITE_FLOW").is_some_and(|v| v == "1")
}

/// Abstract domain for a 32-bit float value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Domain {
    /// Lower and upper bounds on all non-NaN values (`lo <= hi` when non-NaN
    /// values may be present; `lo = +inf, hi = -inf` when NaN-only or empty).
    pub(crate) lo: f32,
    pub(crate) hi: f32,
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
const MAX_ITERS: usize = 32;
const WIDEN_AFTER: u8 = 4;

impl Domain {
    pub(crate) const EMPTY: Domain = Domain {
        lo: f32::INFINITY,
        hi: f32::NEG_INFINITY,
        empty: true,
        may_nan: false,
        may_neg_zero: false,
        may_zero_or_denorm: false,
    };

    pub(crate) const TOP: Domain = Domain {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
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
                return Domain {
                    lo: f32::INFINITY,
                    hi: f32::NEG_INFINITY,
                    empty: false,
                    may_nan: true,
                    may_neg_zero: false,
                    may_zero_or_denorm: false,
                };
            }
            let v = f32::from_bits(bits);
            return Domain {
                lo: v,
                hi: v,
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
            empty: false,
            may_nan: false,
            may_neg_zero: neg && exp == 0,
            may_zero_or_denorm: exp == 0,
        }
    }

    fn finite_range(lo: f32, hi: f32, may_neg_zero: bool, may_zero_or_denorm: bool) -> Domain {
        normalize_ftz(lo, hi, may_neg_zero, may_zero_or_denorm)
    }

    fn is_finite(self) -> bool {
        !self.empty && !self.may_nan && self.lo <= self.hi && self.lo.is_finite() && self.hi.is_finite()
    }

    fn has_non_nan(self) -> bool {
        !self.empty && self.lo <= self.hi
    }

    fn is_always_zero_or_denorm(self) -> bool {
        !self.empty
            && !self.may_nan
            && self.lo <= self.hi
            && self.lo > -f32::MIN_POSITIVE
            && self.hi < f32::MIN_POSITIVE
    }

    /// Sound union of two concrete value sets.
    pub(crate) fn join(self, other: Domain) -> Domain {
        if self.empty {
            return other;
        }
        if other.empty {
            return self;
        }
        let (lo, hi) = match (self.has_non_nan(), other.has_non_nan()) {
            (true, true) => (norm_zero(self.lo.min(other.lo)), norm_zero(self.hi.max(other.hi))),
            (true, false) => (self.lo, self.hi),
            (false, true) => (other.lo, other.hi),
            (false, false) => (f32::INFINITY, f32::NEG_INFINITY),
        };
        Domain {
            lo,
            hi,
            empty: false,
            may_nan: self.may_nan || other.may_nan,
            may_neg_zero: self.may_neg_zero || other.may_neg_zero,
            may_zero_or_denorm: self.may_zero_or_denorm || other.may_zero_or_denorm,
        }
    }

    /// Widening join: ensures every loop-carried value settles in a handful of steps.
    fn widen(self, next: Domain) -> Domain {
        let joined = self.join(next);
        if self.empty || joined == self {
            return joined;
        }
        let mut lo = joined.lo;
        let mut hi = joined.hi;
        if joined.has_non_nan() && self.has_non_nan() {
            if lo < self.lo {
                lo = if lo >= 0.0 {
                    0.0
                } else if lo >= -1.0 {
                    -1.0
                } else if lo >= -256.0 {
                    -256.0
                } else {
                    f32::NEG_INFINITY
                };
            }
            if hi > self.hi {
                hi = if hi <= 0.0 {
                    0.0
                } else if hi <= 1.0 {
                    1.0
                } else if hi <= 256.0 {
                    256.0
                } else {
                    f32::INFINITY
                };
            }
        }
        let may_zero_or_denorm =
            joined.may_zero_or_denorm || (lo < f32::MIN_POSITIVE && hi > -f32::MIN_POSITIVE);
        let may_neg_zero = joined.may_neg_zero || (lo < 0.0 && hi >= 0.0);
        Domain {
            lo: norm_zero(lo),
            hi: norm_zero(hi),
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

    fn apply_mods(mut self, abs: bool, neg: bool) -> Domain {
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
                    (0.0, (-self.lo).max(self.hi))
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
    if lo < f32::MIN_POSITIVE && hi > -f32::MIN_POSITIVE {
        may_zero_or_denorm = true;
    }
    Domain {
        lo: norm_zero(lo),
        hi: norm_zero(hi),
        empty: false,
        may_nan: false,
        may_neg_zero,
        may_zero_or_denorm,
    }
}

fn add_domain(a: Domain, b: Domain) -> Domain {
    if a.empty || b.empty {
        return Domain::EMPTY;
    }
    if !a.is_finite() || !b.is_finite() {
        if a.has_non_nan() && b.has_non_nan() {
            // Finite + (+inf) or (+inf) + (+inf) cannot produce NaN; only (-inf) + (+inf) can.
            let neg_inf = a.lo == f32::NEG_INFINITY || b.lo == f32::NEG_INFINITY;
            let pos_inf = a.hi == f32::INFINITY || b.hi == f32::INFINITY;
            let may_nan = a.may_nan || b.may_nan || (neg_inf && pos_inf);
            if a.lo >= 0.0 && b.lo >= 0.0 {
                let lo = add_exact_bounds(a.lo, b.lo).0;
                let hi = if pos_inf { f32::INFINITY } else { add_exact_bounds(a.hi, b.hi).1 };
                let may_neg_zero = lo <= 0.0 && (a.may_neg_zero || b.may_neg_zero);
                let may_zero_or_denorm = lo < f32::MIN_POSITIVE;
                return Domain {
                    lo: norm_zero(lo),
                    hi: norm_zero(hi),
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
                let may_zero_or_denorm = hi > -f32::MIN_POSITIVE;
                return Domain {
                    lo: norm_zero(lo),
                    hi: norm_zero(hi),
                    empty: false,
                    may_nan,
                    may_neg_zero,
                    may_zero_or_denorm,
                };
            }
            if !may_nan {
                let lo = if neg_inf { f32::NEG_INFINITY } else { add_exact_bounds(a.lo, b.lo).0 };
                let hi = if pos_inf { f32::INFINITY } else { add_exact_bounds(a.hi, b.hi).1 };
                let may_neg_zero = lo <= 0.0 && hi >= 0.0;
                return normalize_ftz(lo, hi, may_neg_zero, false);
            }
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
    if a.is_finite() {
        let mut d = if legacy { legacy_mul_domain(a, a) } else { mul_domain(a, a) };
        if d.has_non_nan() {
            d.lo = norm_zero(d.lo.max(0.0));
        }
        d.may_neg_zero = false;
        return d;
    }
    // `x * x` is always `>= +0.0` (or NaN when `x` is NaN); may underflow to `+0.0`.
    Domain {
        lo: 0.0,
        hi: f32::INFINITY,
        empty: false,
        may_nan: a.may_nan,
        may_neg_zero: false,
        may_zero_or_denorm: true,
    }
}

fn mul_domain(a: Domain, b: Domain) -> Domain {
    if a.empty || b.empty {
        return Domain::EMPTY;
    }
    if !a.is_finite() || !b.is_finite() {
        if a.has_non_nan() && b.has_non_nan() {
            if a.lo >= 0.0 && b.lo >= 0.0 {
                let zero_inf = (a.lo == 0.0 && b.hi.is_infinite()) || (b.lo == 0.0 && a.hi.is_infinite());
                let lo = round_down_f32(a.lo as f64 * b.lo as f64);
                let lo = if lo.is_nan() { 0.0 } else { norm_zero(lo) };
                let hi = if a.hi.is_infinite() || b.hi.is_infinite() {
                    f32::INFINITY
                } else {
                    round_up_f32(a.hi as f64 * b.hi as f64)
                };
                return Domain {
                    lo,
                    hi,
                    empty: false,
                    may_nan: a.may_nan || b.may_nan || zero_inf,
                    may_neg_zero: false,
                    may_zero_or_denorm: lo < f32::MIN_POSITIVE,
                };
            }
            if a.hi <= 0.0 && b.hi <= 0.0 {
                let zero_inf = (a.hi == 0.0 && b.lo.is_infinite()) || (b.hi == 0.0 && a.lo.is_infinite());
                let lo = round_down_f32(a.hi as f64 * b.hi as f64);
                let lo = if lo.is_nan() { 0.0 } else { norm_zero(lo) };
                let hi = if a.lo.is_infinite() || b.lo.is_infinite() {
                    f32::INFINITY
                } else {
                    round_up_f32(a.lo as f64 * b.lo as f64)
                };
                return Domain {
                    lo,
                    hi,
                    empty: false,
                    may_nan: a.may_nan || b.may_nan || zero_inf,
                    may_neg_zero: false,
                    may_zero_or_denorm: lo < f32::MIN_POSITIVE,
                };
            }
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
    normalize_ftz(lo, hi, may_neg_zero, false)
}

fn legacy_mul_domain(a: Domain, b: Domain) -> Domain {
    if a.empty || b.empty {
        return Domain::EMPTY;
    }
    if a.is_always_zero_or_denorm() || b.is_always_zero_or_denorm() {
        return Domain::from_bits(0);
    }
    if !a.is_finite() || !b.is_finite() {
        if a.has_non_nan() && b.has_non_nan() {
            if a.lo >= 0.0 && b.lo >= 0.0 {
                let mut d = mul_domain(a, b);
                d.may_nan = a.may_nan || b.may_nan;
                if a.may_zero_or_denorm || b.may_zero_or_denorm {
                    d.lo = 0.0;
                    d.may_zero_or_denorm = true;
                }
                return d;
            }
            if a.hi <= 0.0 && b.hi <= 0.0 {
                let mut d = mul_domain(a, b);
                d.may_nan = a.may_nan || b.may_nan;
                if a.may_zero_or_denorm || b.may_zero_or_denorm {
                    d.lo = 0.0;
                    d.may_zero_or_denorm = true;
                }
                return d;
            }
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

fn fma_domain(a: Domain, b: Domain, c: Domain) -> Domain {
    if a.empty || b.empty || c.empty {
        return Domain::EMPTY;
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
fn max_domain(a: Domain, b: Domain) -> Domain {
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
    let may_zero_or_denorm = lo < f32::MIN_POSITIVE && hi > -f32::MIN_POSITIVE;
    Domain {
        lo: norm_zero(lo),
        hi: norm_zero(hi),
        empty: false,
        may_nan,
        may_neg_zero,
        may_zero_or_denorm,
    }
}

/// IEEE `minNum` (`NMin`): returns the non-NaN operand if one is NaN.
fn min_domain(a: Domain, b: Domain) -> Domain {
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
                // Actually `max(low, min(high, x))` over non-NaN `x` is always inside `[low.lo, high.hi]`.
                Domain {
                    lo: joined.lo,
                    hi: joined.hi,
                    empty: false,
                    may_nan: false,
                    may_neg_zero: low.may_neg_zero || high.may_neg_zero || x.may_neg_zero,
                    may_zero_or_denorm: joined.lo < f32::MIN_POSITIVE && joined.hi > -f32::MIN_POSITIVE,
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

fn round_op_domain(d: Domain, name: &str) -> Domain {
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
    let may_zero_or_denorm = lo < f32::MIN_POSITIVE && hi > -f32::MIN_POSITIVE;
    Domain { lo, hi, empty: false, may_nan: d.may_nan, may_neg_zero, may_zero_or_denorm }
}

fn rcp_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if d.may_nan || !d.has_non_nan() {
        return Domain::TOP;
    }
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
    Domain::TOP
}

fn rsq_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if d.may_nan || !d.has_non_nan() || d.lo < f32::MIN_POSITIVE {
        return Domain::TOP;
    }
    let lo = if d.hi.is_infinite() {
        0.0
    } else {
        next_down_n(round_down_f32(1.0 / (d.hi as f64).sqrt()), 4)
    };
    let hi = next_up_n(round_up_f32(1.0 / (d.lo as f64).sqrt()), 4);
    if hi.is_finite() {
        normalize_ftz(lo.max(0.0), hi, false, lo < f32::MIN_POSITIVE)
    } else {
        Domain::TOP
    }
}

fn sqrt_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if d.may_nan || !d.has_non_nan() || d.lo < 0.0 || !d.hi.is_finite() {
        return Domain::TOP;
    }
    let lo = next_down_n(round_down_f32((d.lo as f64).sqrt()), 2).max(0.0);
    let hi = next_up_n(round_up_f32((d.hi as f64).sqrt()), 2);
    normalize_ftz(lo, hi, d.may_neg_zero && lo == 0.0, lo < f32::MIN_POSITIVE)
}

fn exp2_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if d.may_nan || !d.has_non_nan() || d.hi > 126.0 {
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

fn log2_domain(d: Domain) -> Domain {
    if d.empty {
        return Domain::EMPTY;
    }
    if d.may_nan || !d.has_non_nan() || d.lo < f32::MIN_POSITIVE || !d.hi.is_finite() {
        return Domain::TOP;
    }
    let lo = next_down_n(round_down_f32((d.lo as f64).log2()), 4);
    let hi = next_up_n(round_up_f32((d.hi as f64).log2()), 4);
    let zero = lo < f32::MIN_POSITIVE && hi > -f32::MIN_POSITIVE;
    normalize_ftz(lo, hi, zero, zero)
}

fn const_bits(op: Operand) -> Option<u32> {
    match op {
        Operand::Literal(word) => Some(word),
        Operand::Const(code) => Some(const_value(code) as u32),
        _ => None,
    }
}

struct Flow {
    map: HashMap<Value, Domain>,
    changes: HashMap<Value, u8>,
}

impl Flow {
    fn get(&self, value: Value) -> Domain {
        self.map.get(&value).copied().unwrap_or(Domain::TOP)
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

    fn transfer(&self, inst: &Inst) -> Option<(Value, Domain)> {
        let name = inst.name();
        if !modelled(inst) {
            return None;
        }
        match &inst.fields {
            Fields::Sop { dst, src, .. } => {
                let value = inst.write(register_of((*dst)?))?;
                let d = match name {
                    "s_mov_b32" => self.raw_operand(inst, *src.first()?),
                    "s_cselect_b32" => self
                        .raw_operand(inst, *src.first()?)
                        .join(self.raw_operand(inst, *src.get(1)?)),
                    "s_and_b32" | "s_or_b32" | "s_xor_b32" => self.transfer_bitwise(inst, name, src),
                    _ => return None,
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
                            empty: false,
                            may_nan: false,
                            may_neg_zero: true,
                            may_zero_or_denorm: true,
                        },
                    ));
                }
                let s = |at: usize| self.valu_operand(inst, v, at);
                let raw = match name {
                    "v_mov_b32" | "v_cndmask_b32" if v.neg | v.abs != 0 => Domain::TOP,
                    "v_mov_b32" => s(0),
                    "v_cndmask_b32" => s(0).join(s(1)),
                    "v_and_b32" | "v_or_b32" | "v_xor_b32" => self.transfer_bitwise(inst, name, &v.src),
                    "v_readfirstlane_b32" | "v_readlane_b32" | "v_permlane16_b32" | "v_permlanex16_b32" => {
                        self.raw_operand(inst, *v.src.first()?).join(Domain::from_bits(0))
                    }
                    "v_cvt_f32_i32" => Domain::finite_range(-2_147_483_648.0, 2_147_483_648.0, false, true),
                    "v_cvt_f32_u32" => Domain::finite_range(0.0, 4_294_967_296.0, false, true),
                    "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                        Domain::finite_range(0.0, 255.0, false, true)
                    }
                    "v_rcp_f32" | "v_rcp_iflag_f32" => rcp_domain(s(0)),
                    "v_rsq_f32" => rsq_domain(s(0)),
                    "v_sqrt_f32" => sqrt_domain(s(0)),
                    "v_exp_f32" => exp2_domain(s(0)),
                    "v_log_f32" => log2_domain(s(0)),
                    "v_sin_f32" | "v_cos_f32" => {
                        let a = s(0);
                        if !a.empty && !a.may_nan && a.has_non_nan() && a.lo > -BOUND_100 && a.hi < BOUND_100 {
                            Domain::finite_range(-1.0, 1.0, true, true)
                        } else {
                            Domain::TOP
                        }
                    }
                    "v_fract_f32" => {
                        let a = s(0);
                        if a.is_finite() {
                            Domain::finite_range(0.0, BELOW_ONE, false, true)
                        } else {
                            Domain::TOP
                        }
                    }
                    "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32" => round_op_domain(s(0), name),
                    "v_min_f32" => min_domain(s(0), s(1)),
                    "v_max_f32" => max_domain(s(0), s(1)),
                    "v_min3_f32" => min_domain(min_domain(s(0), s(1)), s(2)),
                    "v_max3_f32" => max_domain(max_domain(s(0), s(1)), s(2)),
                    "v_med3_f32" => med3_domain(s(0), s(1), s(2)),
                    "v_add_f32" => add_domain(s(0), s(1)),
                    "v_sub_f32" => add_domain(s(0), s(1).apply_mods(false, true)),
                    "v_subrev_f32" => add_domain(s(1), s(0).apply_mods(false, true)),
                    "v_mul_f32" => {
                        if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(s(0), false)
                        } else {
                            mul_domain(s(0), s(1))
                        }
                    }
                    "v_mul_legacy_f32" | "v_mul_f32_legacy" => {
                        if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(s(0), true)
                        } else {
                            legacy_mul_domain(s(0), s(1))
                        }
                    }
                    "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                        if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            add_domain(square_domain(s(0), false), s(2))
                        } else {
                            fma_domain(s(0), s(1), s(2))
                        }
                    }
                    "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" => {
                        let p = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(s(0), false)
                        } else {
                            mul_domain(s(0), s(1))
                        };
                        add_domain(p, s(2))
                    }
                    "v_mad_legacy_f32" => {
                        let p = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(s(0), true)
                        } else {
                            legacy_mul_domain(s(0), s(1))
                        };
                        add_domain(p, s(2))
                    }
                    "v_fmac_f32" => {
                        let acc = inst.read(dst).map_or(Domain::TOP, |val| self.get(val));
                        let acc = acc.apply_mods(v.abs >> 2 & 1 != 0, v.neg >> 2 & 1 != 0);
                        if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            add_domain(square_domain(s(0), false), acc)
                        } else {
                            fma_domain(s(0), s(1), acc)
                        }
                    }
                    "v_mac_f32" => {
                        let acc = inst.read(dst).map_or(Domain::TOP, |val| self.get(val));
                        let acc = acc.apply_mods(v.abs >> 2 & 1 != 0, v.neg >> 2 & 1 != 0);
                        let p = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(s(0), false)
                        } else {
                            mul_domain(s(0), s(1))
                        };
                        add_domain(p, acc)
                    }
                    "v_fmac_legacy_f32" | "v_mac_legacy_f32" => {
                        let acc = inst.read(dst).map_or(Domain::TOP, |val| self.get(val));
                        let p = if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            square_domain(s(0), true)
                        } else {
                            legacy_mul_domain(s(0), s(1))
                        };
                        add_domain(p, acc)
                    }
                    "v_fma_legacy_f32" => {
                        let (a, b) = (s(0), s(1));
                        if a.is_always_zero_or_denorm() || b.is_always_zero_or_denorm() {
                            add_domain(Domain::from_bits(0), s(2))
                        } else if super::legacy_facts::relation(inst, v) == super::legacy_facts::Relation::Same {
                            add_domain(square_domain(a, false), s(2))
                        } else {
                            fma_domain(a, b, s(2))
                        }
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
    let mut flow = Flow { map: HashMap::default(), changes: HashMap::default() };
    for block in &ir.blocks {
        for phi in &block.phis {
            flow.map.insert(phi.value, Domain::EMPTY);
        }
        for inst in &block.insts {
            let m_dst = if modelled(inst) { dst_reg(inst) } else { None };
            for (reg, value) in &inst.writes {
                flow.map.insert(*value, if Some(*reg) == m_dst { Domain::EMPTY } else { Domain::TOP });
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
            }
            for inst in &block.insts {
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
