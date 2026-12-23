//! Sound integer range and known-bits tracking for [`super::finite_flow`].
//!
//! Feeds three exact facts back into the float interval analysis:
//! 1. Tight `v_cvt_f32_u32` / `v_cvt_f32_i32` / `v_cvt_f32_f16` float domains.
//! 2. Known-bits float bounds for `uintBitsToFloat` / bitwise ops.
//! 3. Discrete-linear `a * k + b` `NZN` + `min_abs` proof (catches snorm8/10/12/13/16
//!    unpacks such as `u * (2.0 / 255.0) - 1.0`, whose exact root lies strictly
//!    between two adjacent integers).

use victory_shader::gfx10::{Fields, Operand, Valu};
use victory_shader::ir::{Inst, Value};

/// Abstract integer domain: unsigned range, signed range, and known 0/1 bitmasks.
///
/// Invariant: every concrete 32-bit value `x` satisfies:
/// - `u_lo <= x <= u_hi` (unsigned)
/// - `s_lo <= (x as i32) <= s_hi` (signed)
/// - `(x & zeros) == 0` and `(x & ones) == ones`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IntInfo {
    pub(super) u_lo: u32,
    pub(super) u_hi: u32,
    pub(super) s_lo: i32,
    pub(super) s_hi: i32,
    pub(super) zeros: u32,
    pub(super) ones: u32,
    pub(super) empty: bool,
}

impl IntInfo {
    pub(super) const EMPTY: IntInfo = IntInfo {
        u_lo: u32::MAX,
        u_hi: 0,
        s_lo: i32::MAX,
        s_hi: i32::MIN,
        zeros: u32::MAX,
        ones: u32::MAX,
        empty: true,
    };

    pub(super) const TOP: IntInfo = IntInfo {
        u_lo: 0,
        u_hi: u32::MAX,
        s_lo: i32::MIN,
        s_hi: i32::MAX,
        zeros: 0,
        ones: 0,
        empty: false,
    };

    pub(super) fn exact(x: u32) -> IntInfo {
        IntInfo {
            u_lo: x,
            u_hi: x,
            s_lo: x as i32,
            s_hi: x as i32,
            zeros: !x,
            ones: x,
            empty: false,
        }
    }

    pub(super) fn from_urange(u_lo: u32, u_hi: u32) -> IntInfo {
        if u_lo > u_hi {
            return IntInfo::EMPTY;
        }
        let diff = u_lo ^ u_hi;
        let varies = if diff == 0 { 0 } else { u32::MAX >> diff.leading_zeros() };
        let zeros = !u_hi & !varies;
        let ones = u_lo & !varies;
        let (s_lo, s_hi) = if (u_lo ^ u_hi) & 0x8000_0000 == 0 {
            (u_lo as i32, u_hi as i32)
        } else {
            (i32::MIN, i32::MAX)
        };
        IntInfo { u_lo, u_hi, s_lo, s_hi, zeros, ones, empty: false }
    }

    pub(super) fn from_srange(s_lo: i32, s_hi: i32) -> IntInfo {
        if s_lo > s_hi {
            return IntInfo::EMPTY;
        }
        let (u_lo, u_hi) = if (s_lo ^ s_hi) >= 0 {
            (s_lo as u32, s_hi as u32)
        } else {
            (0, u32::MAX)
        };
        let mut info = IntInfo { u_lo, u_hi, s_lo, s_hi, zeros: 0, ones: 0, empty: false };
        if (s_lo ^ s_hi) >= 0 {
            let diff = (s_lo as u32) ^ (s_hi as u32);
            let varies = if diff == 0 { 0 } else { u32::MAX >> diff.leading_zeros() };
            info.zeros = !(s_hi as u32) & !varies;
            info.ones = (s_lo as u32) & !varies;
        }
        info
    }

    pub(super) fn normalize(mut self) -> IntInfo {
        if self.empty {
            return IntInfo::EMPTY;
        }
        // Known bits tighten unsigned bounds.
        self.u_lo = self.u_lo.max(self.ones);
        self.u_hi = self.u_hi.min(!self.zeros);
        if self.u_lo > self.u_hi {
            return IntInfo::EMPTY;
        }
        // Tightened unsigned bounds can refine known bits and signed bounds.
        let diff = self.u_lo ^ self.u_hi;
        let varies = if diff == 0 { 0 } else { u32::MAX >> diff.leading_zeros() };
        self.zeros |= !self.u_hi & !varies;
        self.ones |= self.u_lo & !varies;
        if (self.u_lo ^ self.u_hi) & 0x8000_0000 == 0 {
            self.s_lo = self.s_lo.max(self.u_lo as i32);
            self.s_hi = self.s_hi.min(self.u_hi as i32);
        }
        if self.s_lo > self.s_hi {
            return IntInfo::EMPTY;
        }
        self
    }

    pub(super) fn join(self, other: IntInfo) -> IntInfo {
        if self.empty {
            return other;
        }
        if other.empty {
            return self;
        }
        IntInfo {
            u_lo: self.u_lo.min(other.u_lo),
            u_hi: self.u_hi.max(other.u_hi),
            s_lo: self.s_lo.min(other.s_lo),
            s_hi: self.s_hi.max(other.s_hi),
            zeros: self.zeros & other.zeros,
            ones: self.ones & other.ones,
            empty: false,
        }
    }

    pub(super) fn widen(self, next: IntInfo) -> IntInfo {
        let j = self.join(next);
        if self.empty || j == self {
            return j;
        }
        let u_lo = if j.u_lo < self.u_lo { 0 } else { j.u_lo };
        let u_hi = if j.u_hi > self.u_hi {
            if j.u_hi <= 255 {
                255
            } else if j.u_hi <= 65535 {
                65535
            } else {
                u32::MAX
            }
        } else {
            j.u_hi
        };
        let s_lo = if j.s_lo < self.s_lo { i32::MIN } else { j.s_lo };
        let s_hi = if j.s_hi > self.s_hi { i32::MAX } else { j.s_hi };
        IntInfo { u_lo, u_hi, s_lo, s_hi, zeros: j.zeros, ones: j.ones, empty: false }
    }

    pub(super) fn as_const(self) -> Option<u32> {
        (!self.empty && self.u_lo == self.u_hi).then_some(self.u_lo)
    }

    /// True if every value in this domain fits exactly in `f32` without rounding.
    pub(super) fn is_exact_u32_range(self) -> bool {
        !self.empty && self.u_hi <= (1u32 << 24)
    }

    pub(super) fn is_exact_i32_range(self) -> bool {
        !self.empty && self.s_lo >= -(1i32 << 24) && self.s_hi <= (1i32 << 24)
    }
}

/// Tag for values produced directly by `v_cvt_f32_u32`, `v_cvt_f32_i32`, or
/// `v_cvt_f32_ubyte{0..3}`, enabling discrete-linear `a * k + b` `NZN` proofs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LinearSource {
    None,
    U32(Value),
    I32(Value),
    UByte,
}

pub(super) fn int_op_is_modelled(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Sop { dst, .. } => {
            dst.is_some()
                && matches!(
                    name,
                    "s_mov_b32"
                        | "s_cselect_b32"
                        | "s_and_b32"
                        | "s_or_b32"
                        | "s_xor_b32"
                        | "s_not_b32"
                        | "s_lshl_b32"
                        | "s_lshr_b32"
                        | "s_ashr_i32"
                        | "s_bfe_u32"
                        | "s_bfe_i32"
                        | "s_add_u32"
                        | "s_add_i32"
                        | "s_sub_u32"
                        | "s_sub_i32"
                        | "s_min_u32"
                        | "s_max_u32"
                        | "s_min_i32"
                        | "s_max_i32"
                )
        }
        Fields::Ds { dst, .. } => {
            dst.is_some() && matches!(name, "ds_bpermute_b32" | "ds_permute_b32")
        }
        Fields::Valu(v) => {
            v.dst.is_some()
                && matches!(
                    name,
                    "v_mov_b32"
                        | "v_cndmask_b32"
                        | "v_and_b32"
                        | "v_or_b32"
                        | "v_xor_b32"
                        | "v_not_b32"
                        | "v_and_or_b32"
                        | "v_bfi_b32"
                        | "v_lshlrev_b32"
                        | "v_lshrrev_b32"
                        | "v_ashrrev_i32"
                        | "v_bfe_u32"
                        | "v_bfe_i32"
                        | "v_add_nc_u32"
                        | "v_sub_nc_u32"
                        | "v_min_u32"
                        | "v_max_u32"
                        | "v_min_i32"
                        | "v_max_i32"
                        | "v_mbcnt_lo_u32_b32"
                        | "v_mbcnt_hi_u32_b32"
                        | "v_readfirstlane_b32"
                        | "v_readlane_b32"
                        | "v_permlane16_b32"
                        | "v_permlanex16_b32"
                )
        }
        _ => false,
    }
}

pub(super) fn transfer_int(
    inst: &Inst,
    get_int: impl Fn(Operand) -> IntInfo,
) -> Option<IntInfo> {
    if !int_op_is_modelled(inst) {
        return None;
    }
    let name = inst.name();
    let src: &[Operand] = match &inst.fields {
        Fields::Sop { src, .. } => src,
        Fields::Ds { data, .. } => data,
        Fields::Valu(v) => {
            if v.sdwa.is_some() || v.dpp.is_some() {
                return Some(IntInfo::TOP);
            }
            if matches!(name, "v_mov_b32" | "v_cndmask_b32") && (v.neg | v.abs) != 0 {
                return Some(IntInfo::TOP);
            }
            &v.src
        }
        _ => return None,
    };
    let s = |i: usize| src.get(i).copied().map_or(IntInfo::TOP, &get_int);
    let out = match name {
        "s_mov_b32" | "v_mov_b32" => s(0),
        "s_cselect_b32" | "v_cndmask_b32" => s(0).join(s(1)),
        "v_readfirstlane_b32"
        | "v_readlane_b32"
        | "v_permlane16_b32"
        | "v_permlanex16_b32"
        | "ds_bpermute_b32"
        | "ds_permute_b32" => s(0).join(IntInfo::exact(0)),
        "s_not_b32" | "v_not_b32" => {
            let a = s(0);
            if a.empty {
                IntInfo::EMPTY
            } else {
                IntInfo {
                    u_lo: !a.u_hi,
                    u_hi: !a.u_lo,
                    s_lo: !a.s_hi,
                    s_hi: !a.s_lo,
                    zeros: a.ones,
                    ones: a.zeros,
                    empty: false,
                }
            }
        }
        "s_and_b32" | "v_and_b32" => {
            let (a, b) = (s(0), s(1));
            if a.empty || b.empty {
                IntInfo::EMPTY
            } else {
                IntInfo {
                    u_lo: 0,
                    u_hi: a.u_hi.min(b.u_hi),
                    s_lo: i32::MIN,
                    s_hi: i32::MAX,
                    zeros: a.zeros | b.zeros,
                    ones: a.ones & b.ones,
                    empty: false,
                }
                .normalize()
            }
        }
        "s_or_b32" | "v_or_b32" => {
            let (a, b) = (s(0), s(1));
            if a.empty || b.empty {
                IntInfo::EMPTY
            } else {
                IntInfo {
                    u_lo: a.u_lo.max(b.u_lo),
                    u_hi: u32::MAX,
                    s_lo: i32::MIN,
                    s_hi: i32::MAX,
                    zeros: a.zeros & b.zeros,
                    ones: a.ones | b.ones,
                    empty: false,
                }
                .normalize()
            }
        }
        "s_xor_b32" | "v_xor_b32" => {
            let (a, b) = (s(0), s(1));
            if a.empty || b.empty {
                IntInfo::EMPTY
            } else {
                IntInfo {
                    u_lo: 0,
                    u_hi: u32::MAX,
                    s_lo: i32::MIN,
                    s_hi: i32::MAX,
                    zeros: (a.zeros & b.zeros) | (a.ones & b.ones),
                    ones: (a.zeros & b.ones) | (a.ones & b.zeros),
                    empty: false,
                }
                .normalize()
            }
        }
        "v_and_or_b32" => {
            let (a, b, c) = (s(0), s(1), s(2));
            if a.empty || b.empty || c.empty {
                IntInfo::EMPTY
            } else {
                let ab_zeros = a.zeros | b.zeros;
                let ab_ones = a.ones & b.ones;
                IntInfo {
                    u_lo: c.u_lo,
                    u_hi: u32::MAX,
                    s_lo: i32::MIN,
                    s_hi: i32::MAX,
                    zeros: ab_zeros & c.zeros,
                    ones: ab_ones | c.ones,
                    empty: false,
                }
                .normalize()
            }
        }
        "v_bfi_b32" => {
            let (m, a, b) = (s(0), s(1), s(2));
            if m.empty || a.empty || b.empty {
                IntInfo::EMPTY
            } else {
                let zeros = (m.ones & a.zeros) | (m.zeros & b.zeros) | (a.zeros & b.zeros);
                let ones = (m.ones & a.ones) | (m.zeros & b.ones) | (a.ones & b.ones);
                IntInfo {
                    u_lo: 0,
                    u_hi: u32::MAX,
                    s_lo: i32::MIN,
                    s_hi: i32::MAX,
                    zeros,
                    ones,
                    empty: false,
                }
                .normalize()
            }
        }
        "s_lshl_b32" => transfer_shl(s(0), s(1)),
        "v_lshlrev_b32" => transfer_shl(s(1), s(0)),
        "s_lshr_b32" => transfer_lshr(s(0), s(1)),
        "v_lshrrev_b32" => transfer_lshr(s(1), s(0)),
        "s_ashr_i32" => transfer_ashr(s(0), s(1)),
        "v_ashrrev_i32" => transfer_ashr(s(1), s(0)),
        "s_bfe_u32" => transfer_bfe_u32_packed(s(0), s(1)),
        "s_bfe_i32" => transfer_bfe_i32_packed(s(0), s(1)),
        "v_bfe_u32" => transfer_bfe_u32(s(0), s(1), s(2)),
        "v_bfe_i32" => transfer_bfe_i32(s(0), s(1), s(2)),
        "s_add_u32" | "s_add_i32" | "v_add_nc_u32" => transfer_add(s(0), s(1)),
        "s_sub_u32" | "s_sub_i32" | "v_sub_nc_u32" => transfer_sub(s(0), s(1)),
        "s_min_u32" | "v_min_u32" => {
            let (a, b) = (s(0), s(1));
            if a.empty || b.empty {
                IntInfo::EMPTY
            } else {
                IntInfo::from_urange(a.u_lo.min(b.u_lo), a.u_hi.min(b.u_hi))
            }
        }
        "s_max_u32" | "v_max_u32" => {
            let (a, b) = (s(0), s(1));
            if a.empty || b.empty {
                IntInfo::EMPTY
            } else {
                IntInfo::from_urange(a.u_lo.max(b.u_lo), a.u_hi.max(b.u_hi))
            }
        }
        "s_min_i32" | "v_min_i32" => {
            let (a, b) = (s(0), s(1));
            if a.empty || b.empty {
                IntInfo::EMPTY
            } else {
                IntInfo::from_srange(a.s_lo.min(b.s_lo), a.s_hi.min(b.s_hi))
            }
        }
        "s_max_i32" | "v_max_i32" => {
            let (a, b) = (s(0), s(1));
            if a.empty || b.empty {
                IntInfo::EMPTY
            } else {
                IntInfo::from_srange(a.s_lo.max(b.s_lo), a.s_hi.max(b.s_hi))
            }
        }
        "v_mbcnt_lo_u32_b32" => {
            let c = s(1);
            if c.empty {
                IntInfo::EMPTY
            } else {
                IntInfo::from_urange(c.u_lo, c.u_hi.saturating_add(32))
            }
        }
        "v_mbcnt_hi_u32_b32" => {
            let c = s(1);
            if c.empty {
                IntInfo::EMPTY
            } else {
                IntInfo::from_urange(c.u_lo, c.u_hi.saturating_add(32))
            }
        }
        _ => return None,
    };
    Some(out)
}

fn transfer_shl(val: IntInfo, sh: IntInfo) -> IntInfo {
    if val.empty || sh.empty {
        return IntInfo::EMPTY;
    }
    let Some(k) = sh.as_const() else { return IntInfo::TOP };
    let k = k & 31;
    if k == 0 {
        return val;
    }
    let low_mask = (1u32 << k) - 1;
    IntInfo {
        u_lo: 0,
        u_hi: u32::MAX,
        s_lo: i32::MIN,
        s_hi: i32::MAX,
        zeros: (val.zeros << k) | low_mask,
        ones: val.ones << k,
        empty: false,
    }
    .normalize()
}

fn transfer_lshr(val: IntInfo, sh: IntInfo) -> IntInfo {
    if val.empty || sh.empty {
        return IntInfo::EMPTY;
    }
    let Some(k) = sh.as_const() else { return IntInfo::TOP };
    let k = k & 31;
    if k == 0 {
        return val;
    }
    let high_mask = !((1u32 << (32 - k)) - 1);
    IntInfo::from_urange(val.u_lo >> k, val.u_hi >> k)
        .join_known_bits((val.zeros >> k) | high_mask, val.ones >> k)
}

impl IntInfo {
    fn join_known_bits(mut self, zeros: u32, ones: u32) -> IntInfo {
        if self.empty {
            return self;
        }
        self.zeros |= zeros;
        self.ones |= ones;
        self.normalize()
    }
}

fn transfer_ashr(val: IntInfo, sh: IntInfo) -> IntInfo {
    if val.empty || sh.empty {
        return IntInfo::EMPTY;
    }
    let Some(k) = sh.as_const() else { return IntInfo::TOP };
    let k = k & 31;
    if k == 0 {
        return val;
    }
    let high_mask = !((1u32 << (32 - k)) - 1);
    let zeros = (val.zeros >> k) | if val.zeros >> 31 != 0 { high_mask } else { 0 };
    let ones = (val.ones >> k) | if val.ones >> 31 != 0 { high_mask } else { 0 };
    IntInfo::from_srange(val.s_lo >> k, val.s_hi >> k).join_known_bits(zeros, ones)
}

fn transfer_bfe_u32(val: IntInfo, off: IntInfo, width: IntInfo) -> IntInfo {
    if val.empty || off.empty || width.empty {
        return IntInfo::EMPTY;
    }
    let (Some(o), Some(w)) = (off.as_const(), width.as_const()) else {
        return IntInfo::TOP;
    };
    let o = o & 31;
    let w = w & 31;
    if w == 0 {
        return IntInfo::exact(0);
    }
    let mask = if w >= 32 { u32::MAX } else { (1u32 << w) - 1 };
    let zeros = ((val.zeros >> o) | !mask) | if o == 0 { 0 } else { !((1u32 << (32 - o)) - 1) };
    let ones = (val.ones >> o) & mask;
    IntInfo {
        u_lo: 0,
        u_hi: mask,
        s_lo: 0,
        s_hi: mask as i32,
        zeros,
        ones,
        empty: false,
    }
    .normalize()
}

fn transfer_bfe_i32(val: IntInfo, off: IntInfo, width: IntInfo) -> IntInfo {
    if val.empty || off.empty || width.empty {
        return IntInfo::EMPTY;
    }
    let (Some(o), Some(w)) = (off.as_const(), width.as_const()) else {
        return IntInfo::TOP;
    };
    let o = o & 31;
    let w = w & 31;
    if w == 0 {
        return IntInfo::exact(0);
    }
    let lo = -(1i32 << (w - 1));
    let hi = (1i32 << (w - 1)) - 1;
    let _ = (val, o);
    IntInfo::from_srange(lo, hi)
}

fn transfer_bfe_u32_packed(val: IntInfo, sel: IntInfo) -> IntInfo {
    let Some(s) = sel.as_const() else { return IntInfo::TOP };
    let o = s & 31;
    let w = (s >> 16) & 0x7f;
    if w >= 32 {
        return transfer_lshr(val, IntInfo::exact(o));
    }
    transfer_bfe_u32(val, IntInfo::exact(o), IntInfo::exact(w))
}

fn transfer_bfe_i32_packed(val: IntInfo, sel: IntInfo) -> IntInfo {
    let Some(s) = sel.as_const() else { return IntInfo::TOP };
    let o = s & 31;
    let w = (s >> 16) & 0x7f;
    if w >= 32 {
        return transfer_ashr(val, IntInfo::exact(o));
    }
    transfer_bfe_i32(val, IntInfo::exact(o), IntInfo::exact(w))
}

fn transfer_add(a: IntInfo, b: IntInfo) -> IntInfo {
    if a.empty || b.empty {
        return IntInfo::EMPTY;
    }
    let u = match a.u_hi.checked_add(b.u_hi) {
        Some(hi) => IntInfo::from_urange(a.u_lo.saturating_add(b.u_lo), hi),
        None => IntInfo::TOP,
    };
    if let (Some(sl), Some(sh)) = (a.s_lo.checked_add(b.s_lo), a.s_hi.checked_add(b.s_hi)) {
        let s = IntInfo::from_srange(sl, sh);
        IntInfo {
            u_lo: u.u_lo.max(s.u_lo),
            u_hi: u.u_hi.min(s.u_hi),
            s_lo: u.s_lo.max(s.s_lo),
            s_hi: u.s_hi.min(s.s_hi),
            zeros: u.zeros | s.zeros,
            ones: u.ones | s.ones,
            empty: false,
        }
        .normalize()
    } else {
        u
    }
}

fn transfer_sub(a: IntInfo, b: IntInfo) -> IntInfo {
    if a.empty || b.empty {
        return IntInfo::EMPTY;
    }
    let u = if a.u_lo >= b.u_hi {
        IntInfo::from_urange(a.u_lo - b.u_hi, a.u_hi - b.u_lo)
    } else {
        IntInfo::TOP
    };
    if let (Some(sl), Some(sh)) = (a.s_lo.checked_sub(b.s_hi), a.s_hi.checked_sub(b.s_lo)) {
        let s = IntInfo::from_srange(sl, sh);
        IntInfo {
            u_lo: u.u_lo.max(s.u_lo),
            u_hi: u.u_hi.min(s.u_hi),
            s_lo: u.s_lo.max(s.s_lo),
            s_hi: u.s_hi.min(s.s_hi),
            zeros: u.zeros | s.zeros,
            ones: u.ones | s.ones,
            empty: false,
        }
        .normalize()
    } else {
        u
    }
}

/// Checks whether a discrete-linear expression `a * k + b` (for every integer
/// `k in [lo, hi]` exact in `f32`) is guaranteed `|y| >= f32::MIN_POSITIVE`, and
/// returns a sound lower bound `min_abs >= f32::MIN_POSITIVE` if so.
///
/// Handles both fused (`fma(a, k, b)`) and unfused (`rn(a * k) + b`) evaluation
/// by rounding `a * k` conservatively in `f64` before adding `b` in `f32`.
pub(super) fn discrete_linear_min_abs(a: f32, b: f32, lo: i64, hi: i64, fused: bool) -> Option<f32> {
    if lo > hi || !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
        return None;
    }
    // Every k in [lo, hi] must be exact in f32.
    if lo < -(1i64 << 24) || hi > (1i64 << 24) {
        return None;
    }
    let eval_range = |k: i64| -> (f32, f32) {
        let kf = k as f64;
        let p = (a as f64) * kf;
        let bf = b as f64;
        // Compute fused bounds (`fma(a, k, b)`).
        let (fl, fh) = {
            let s = p + bf;
            let r = s as f32;
            let bb = s - p;
            let err = (p - (s - bb)) + (bf - bb);
            let l = if (r as f64) > s || ((r as f64) == s && err < 0.0) {
                next_down_f32(r)
            } else {
                r
            };
            let h = if (r as f64) < s || ((r as f64) == s && err > 0.0) {
                next_up_f32(r)
            } else {
                r
            };
            (l, h)
        };
        if fused {
            return (fl, fh);
        }
        // Unfused (`rn(a * k) + b`), including FTZ on `a * k`.
        let pr = p as f32;
        let mut pl = if (pr as f64) > p { next_down_f32(pr) } else { pr };
        let mut ph = if (pr as f64) < p { next_up_f32(pr) } else { pr };
        if pl < f32::MIN_POSITIVE && ph > -f32::MIN_POSITIVE {
            pl = pl.min(0.0);
            ph = ph.max(0.0);
        }
        let (ul, _) = two_sum_bounds(pl, b);
        let (_, uh) = two_sum_bounds(ph, b);
        (fl.min(ul), fh.max(uh))
    };
    let root = -(b as f64) / (a as f64);
    let r_fl = root.floor();
    let r_cl = root.ceil();
    let k0 = r_fl.clamp(lo as f64, hi as f64) as i64;
    let k1 = r_cl.clamp(lo as f64, hi as f64) as i64;
    let (lo_l, lo_h) = eval_range(lo);
    let (hi_l, hi_h) = eval_range(hi);
    // Fast monotonicity check: if both endpoints have the same strict sign, every k in [lo, hi] does.
    if lo_l >= f32::MIN_POSITIVE && hi_l >= f32::MIN_POSITIVE {
        return Some(lo_l.min(hi_l));
    }
    if lo_h <= -f32::MIN_POSITIVE && hi_h <= -f32::MIN_POSITIVE {
        return Some((-lo_h).min(-hi_h));
    }
    // Otherwise the root crosses [lo, hi]: require the two integers bracketing the root
    // to be strictly on opposite sides of 0 with magnitude >= f32::MIN_POSITIVE.
    let (left_k, right_k) = if a > 0.0 {
        (k0, k1)
    } else {
        (k1, k0)
    };
    if a > 0.0 {
        if (left_k as f64) > root || (right_k as f64) < root || left_k >= right_k {
            return None;
        }
    } else if (right_k as f64) > root || (left_k as f64) < root || right_k >= left_k {
        return None;
    }
    let (_, lh) = eval_range(left_k);
    let (rl, _) = eval_range(right_k);
    if lh <= -f32::MIN_POSITIVE && rl >= f32::MIN_POSITIVE {
        Some((-lh).min(rl))
    } else {
        None
    }
}

#[inline]
fn next_up_f32(x: f32) -> f32 {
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
fn next_down_f32(x: f32) -> f32 {
    -next_up_f32(-x)
}

#[inline]
fn two_sum_bounds(a: f32, b: f32) -> (f32, f32) {
    let (af, bf) = (a as f64, b as f64);
    let s = af + bf;
    let r = s as f32;
    let bb = s - af;
    let err = (af - (s - bb)) + (bf - bb);
    let lo = if (r as f64) > s || ((r as f64) == s && err < 0.0) { next_down_f32(r) } else { r };
    let hi = if (r as f64) < s || ((r as f64) == s && err > 0.0) { next_up_f32(r) } else { r };
    (lo, hi)
}

/// Checks if a VALU instruction is `v_cvt_f32_f16` (without `sdwa`/`dpp`).
pub(super) fn is_cvt_f32_f16(v: &Valu, name: &str) -> bool {
    name == "v_cvt_f32_f16" && v.sdwa.is_none() && v.dpp.is_none()
}
