//! `v_cmp_class_f32` whose class mask is known when the shader is translated (`VICTORY_CLASS_CONST`,
//! default on, `=0` = the generic ten-class expansion of `bitops::compare_class`).
//!
//! The title tests with literal masks (`0x3` = isnan, `0x204` = isinf, `0x1f8` = isfinite, `0x60` =
//! is zero, ...). The generic form builds all ten class predicates and shifts the mask out bit by bit
//! (~85 SPIR-V instructions); for a known mask the answer is a handful of integer compares:
//!
//! Every float is in exactly one of six sign-independent classes, which partition `abs = bits &
//! 0x7fffffff` into contiguous ranges, in this order (`CLASSES`): zero `[0, 0]`, subnormal
//! `[1, 0x7fffff]`, normal `[0x800000, 0x7f7fffff]`, infinity `[0x7f800000]`, signalling NaN
//! `[0x7f800001, 0x7fbfffff]` (quiet bit 22 clear), quiet NaN `[0x7fc00000, 0x7fffffff]`. The mask
//! names each class once per sign (NaN bits 0/1 hold for both signs). A class named for both signs
//! needs no sign test; named for one, `&& negative` / `&& positive`. Adjacent classes of one set
//! merge into one range test, so `0x1f8` is `abs < 0x7f800000` and `0x3` is `abs > 0x7f800000`.

use victory_shader::gfx10::Valu;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use crate::Error;

/// Whether `VICTORY_CLASS_CONST` is on (default; `=0` is off).
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_CLASS_CONST").is_some_and(|v| v == "0")
}

/// `abs` ranges of the six classes, in order.
const CLASSES: [(u32, u32); 6] = [
    (0, 0),
    (1, 0x007f_ffff),
    (0x0080_0000, 0x7f7f_ffff),
    (0x7f80_0000, 0x7f80_0000),
    (0x7f80_0001, 0x7fbf_ffff),
    (0x7fc0_0000, 0x7fff_ffff),
];

/// The mask bit of each class, per sign: `[negative, positive]`.
const BITS: [[u32; 2]; 6] = [[5, 6], [4, 7], [3, 8], [2, 9], [0, 0], [1, 1]];

/// What a mask asks, as `abs` range unions (a range is `(lo, hi)` inclusive).
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Plan {
    /// Ranges that hold for either sign.
    pub both: Vec<(u32, u32)>,
    /// Ranges that hold for a negative value only.
    pub neg: Vec<(u32, u32)>,
    /// Ranges that hold for a positive value only.
    pub pos: Vec<(u32, u32)>,
}

/// Merges the classes of `set` (a bitset over `CLASSES`) into ranges.
fn ranges(set: u8) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (i, &(lo, hi)) in CLASSES.iter().enumerate() {
        if set >> i & 1 == 0 {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.1 + 1 == lo => last.1 = hi,
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// The plan for `mask` (bits above 9 name nothing).
pub(super) fn plan(mask: u32) -> Plan {
    let set = |sign: usize| (0..6).filter(|&i| mask >> BITS[i][sign] & 1 != 0).fold(0u8, |s, i| s | 1 << i);
    let (neg, pos) = (set(0), set(1));
    let both = neg & pos;
    Plan { both: ranges(both), neg: ranges(neg & !both), pos: ranges(pos & !both) }
}

/// Whether `bits` is in the plan (the reference the emitted code must equal).
#[cfg(test)]
pub(super) fn holds(plan: &Plan, bits: u32) -> bool {
    let abs = bits & 0x7fff_ffff;
    let inside = |r: &[(u32, u32)]| r.iter().any(|&(lo, hi)| abs >= lo && abs <= hi);
    inside(&plan.both) || (bits >> 31 != 0 && inside(&plan.neg)) || (bits >> 31 == 0 && inside(&plan.pos))
}

impl<'a> Emitter<'a> {
    /// `v_cmp_class_f32`: whether the first source's value is in any of the
    /// classes the second source names.
    ///
    /// RDNA2's ten bits are: sNaN (0), qNaN (1), -Inf (2), -Normal (3),
    /// -Subnormal (4), -0 (5), +0 (6), +Subnormal (7), +Normal (8), +Inf (9).
    /// Built from sign, exponent and mantissa rather than float compares,
    /// which cannot distinguish zeros, subnormals, or quiet vs signaling NaN.
    pub(crate) fn compare_class(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let mut bits = self.selected_bits(b, inst, v, 0);
        let mask = self.selected_bits(b, inst, v, 1);
        if !super::bitops::whole_sources() {
            // The class is that of `-x`, `|x|` or `-|x|` where the instruction says so.
            if v.abs & 1 != 0 {
                let rest = b.constant_u32(0x7fff_ffff);
                bits = b.bitwise_and(u32_, bits, rest);
            }
            if v.neg & 1 != 0 {
                let sign = b.constant_u32(1 << 31);
                bits = b.bitwise_xor(u32_, bits, sign);
            }
        }
        if enabled() && let Some(known) = b.int32_value(mask) {
            return Ok(self.class_constant(b, bits, known));
        }
        let zero = b.constant_u32(0);
        let one = b.constant_u32(1);
        let thirty_one = b.constant_u32(31);
        let twenty_three = b.constant_u32(23);
        let exponent_mask = b.constant_u32(0xff);
        let mantissa_mask = b.constant_u32(0x007f_ffff);
        let sign = b.shift_right_logical(u32_, bits, thirty_one);
        let negative = b.iequal(bool_, sign, one);
        let positive = b.logical_not(bool_, negative);
        let exponent = b.shift_right_logical(u32_, bits, twenty_three);
        let exponent = b.bitwise_and(u32_, exponent, exponent_mask);
        let mantissa = b.bitwise_and(u32_, bits, mantissa_mask);
        let mantissa_zero = b.iequal(bool_, mantissa, zero);
        let has_mantissa = b.logical_not(bool_, mantissa_zero);
        let exponent_zero = b.iequal(bool_, exponent, zero);
        let exponent_full = b.iequal(bool_, exponent, exponent_mask);
        let is_zero = b.logical_and(bool_, exponent_zero, mantissa_zero);
        let is_subnormal = b.logical_and(bool_, exponent_zero, has_mantissa);
        let is_nan = b.logical_and(bool_, exponent_full, has_mantissa);
        let is_infinity = b.logical_and(bool_, exponent_full, mantissa_zero);
        let has_exponent = b.logical_not(bool_, exponent_zero);
        let finite = b.logical_not(bool_, exponent_full);
        let is_normal = b.logical_and(bool_, has_exponent, finite);
        let twenty_two = b.constant_u32(22);
        let quiet_bit = b.shift_right_logical(u32_, bits, twenty_two);
        let quiet_bit = b.bitwise_and(u32_, quiet_bit, one);
        let is_qnan = b.iequal(bool_, quiet_bit, one);
        let is_snan = b.logical_not(bool_, is_qnan);
        // (bit, class, extra_condition) in RDNA2 V_CMP_CLASS_F32 mask order.
        let classes = [
            (0u32, is_nan, is_snan),
            (1, is_nan, is_qnan),
            (2, is_infinity, negative),
            (3, is_normal, negative),
            (4, is_subnormal, negative),
            (5, is_zero, negative),
            (6, is_zero, positive),
            (7, is_subnormal, positive),
            (8, is_normal, positive),
            (9, is_infinity, positive),
        ];
        let mut hit = b.constant_bool(false);
        for (bit, class, side) in classes {
            let at = b.constant_u32(bit);
            let shifted = b.shift_right_logical(u32_, mask, at);
            let named = b.bitwise_and(u32_, shifted, one);
            let asked = b.iequal(bool_, named, one);
            let in_class = b.logical_and(bool_, class, side);
            let both = b.logical_and(bool_, in_class, asked);
            hit = b.logical_or(bool_, hit, both);
        }
        Ok(hit)
    }


    /// `abs` against a union of ranges, as the cheapest compares.
    fn in_ranges(&mut self, b: &mut Builder, abs: Id, ranges: &[(u32, u32)]) -> Option<Id> {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let mut hit: Option<Id> = None;
        for &(lo, hi) in ranges {
            let test = if lo == hi {
                let c = b.constant_u32(lo);
                b.iequal(bool_, abs, c)
            } else if lo == 0 {
                let c = b.constant_u32(hi);
                b.ule(bool_, abs, c)
            } else if hi == 0x7fff_ffff {
                let c = b.constant_u32(lo);
                b.uge(bool_, abs, c)
            } else {
                // `abs - lo` wraps below `lo`, so one unsigned compare checks both ends.
                let (low, span) = (b.constant_u32(lo), b.constant_u32(hi - lo + 1));
                let shifted = b.isub(u32_, abs, low);
                b.ult(bool_, shifted, span)
            };
            hit = Some(match hit {
                Some(h) => b.logical_or(bool_, h, test),
                None => test,
            });
        }
        hit
    }

    /// `v_cmp_class_f32` of the u32 `bits` against the constant `mask`.
    pub(super) fn class_constant(&mut self, b: &mut Builder, bits: Id, mask: u32) -> Id {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let plan = plan(mask & 0x3ff);
        let everything = [(0, 0x7fff_ffff)];
        if plan.both == everything {
            return b.constant_bool(true);
        }
        if plan.both.is_empty() && plan.neg.is_empty() && plan.pos.is_empty() {
            return b.constant_bool(false);
        }
        let abs_mask = b.constant_u32(0x7fff_ffff);
        let abs = b.bitwise_and(u32_, bits, abs_mask);
        let mut hit = self.in_ranges(b, abs, &plan.both);
        for (sided, negative) in [(&plan.neg, true), (&plan.pos, false)] {
            let Some(test) = self.in_ranges(b, abs, sided) else { continue };
            let sign_bit = b.constant_u32(0x8000_0000);
            let sign = if negative { b.uge(bool_, bits, sign_bit) } else { b.ult(bool_, bits, sign_bit) };
            let side = b.logical_and(bool_, test, sign);
            hit = Some(match hit {
                Some(h) => b.logical_or(bool_, h, side),
                None => side,
            });
        }
        hit.unwrap_or_else(|| b.constant_bool(false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The generic expansion, as plain Rust: the ten RDNA2 class bits of `bits`.
    fn reference(bits: u32, mask: u32) -> bool {
        let (neg, exp, man) = (bits >> 31 != 0, bits >> 23 & 0xff, bits & 0x7f_ffff);
        let quiet = bits >> 22 & 1 == 1;
        let nan = exp == 0xff && man != 0;
        let classes = [
            (nan && !quiet),
            (nan && quiet),
            (exp == 0xff && man == 0 && neg),
            (exp != 0 && exp != 0xff && neg),
            (exp == 0 && man != 0 && neg),
            (exp == 0 && man == 0 && neg),
            (exp == 0 && man == 0 && !neg),
            (exp == 0 && man != 0 && !neg),
            (exp != 0 && exp != 0xff && !neg),
            (exp == 0xff && man == 0 && !neg),
        ];
        classes.iter().enumerate().any(|(i, &c)| c && mask >> i & 1 == 1)
    }

    /// Edge patterns around every class boundary, both signs, plus a deterministic spread.
    fn samples() -> Vec<u32> {
        let mut v = Vec::new();
        for edge in [0u32, 1, 2, 0x7f_fffe, 0x7f_ffff, 0x80_0000, 0x80_0001, 0x3f80_0000, 0x7f7f_fffe, 0x7f7f_ffff, 0x7f80_0000, 0x7f80_0001, 0x7fbf_ffff, 0x7fc0_0000, 0x7fc0_0001, 0x7fff_ffff] {
            v.push(edge);
            v.push(edge | 0x8000_0000);
        }
        let mut x = 0x9e37_79b9u32;
        for _ in 0..4000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            v.push(x);
        }
        v
    }

    #[test]
    fn every_mask_equals_the_ten_class_expansion() {
        let samples = samples();
        for mask in 0..0x400u32 {
            let p = plan(mask);
            for &bits in &samples {
                assert_eq!(holds(&p, bits), reference(bits, mask), "mask {mask:#x} bits {bits:#010x} plan {p:?}");
            }
        }
        // Bits above the ten name no class.
        assert_eq!(plan(0xffff_fc00), Plan::default());
    }

    #[test]
    fn the_classes_partition_every_value() {
        let mut next = 0u32;
        for &(lo, hi) in &CLASSES {
            assert_eq!(lo, next);
            next = hi.wrapping_add(1);
        }
        assert_eq!(next, 0x8000_0000);
    }

    #[test]
    fn common_masks_are_one_or_two_ranges() {
        assert_eq!(plan(0x3), Plan { both: vec![(0x7f80_0001, 0x7fff_ffff)], ..Plan::default() });
        assert_eq!(plan(0x204), Plan { both: vec![(0x7f80_0000, 0x7f80_0000)], ..Plan::default() });
        assert_eq!(plan(0x004), Plan { neg: vec![(0x7f80_0000, 0x7f80_0000)], ..Plan::default() });
        assert_eq!(plan(0x1f8).both, vec![(0, 0x7f7f_ffff)]);
        assert_eq!(plan(0x60).both, vec![(0, 0)]);
        assert_eq!(plan(0x3ff).both, vec![(0, 0x7fff_ffff)]);
    }

    /// A VOP3 `v_cmp_class_f32` with a literal mask takes the constant path; the whole
    /// translated program must agree with the class bits.
    #[test]
    fn literal_mask_program_matches_the_bits() {
        use super::super::tests_diff8::run_reg;
        use super::super::tests_valu::{LITERAL, V0, mov, vop3};
        use victory_shader::ir::Reg;
        let values = [
            0x7f80_0001u32, 0xff80_0001, 0x7fc0_0000, 0xffc0_0001, 0x7f80_0000, 0xff80_0000, 0x3f80_0000,
            0xbf80_0000, 0x0000_0001, 0x8000_0001, 0x0000_0000, 0x8000_0000, 0x007f_ffff, 0x0080_0000,
        ];
        let masks = [0x3u32, 0x1, 0x2, 0x204, 0x1f8, 0x3ff, 0x0, 0x060, 0x180, 0x004, 0x200, 0x1c, 0x240];
        for &bits in &values {
            for &mask in &masks {
                let mut cmp = vop3(0x088, 106, [V0, LITERAL, 0]);
                cmp.push(mask);
                let got = run_reg(&[mov(0, bits), cmp], Reg::S(106));
                assert_eq!(got, u32::from(reference(bits, mask)), "bits={bits:#010x} mask={mask:#05x}");
            }
        }
    }
}
