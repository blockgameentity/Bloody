//! `v_mul_legacy_f32` and `v_mad_legacy_f32`: the DX9 rule (`+0.0` when an
//! operand is zero, whatever the other is), emitted as a plain multiply or a
//! multiply plus `+0.0` when `finite` proves the operands allow it, and as the
//! exact expansion otherwise.

use victory_shader::gfx10::Valu;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::finite::{self, Lift};
use super::legacy_facts::{self, Relation, Rule};
use super::trans::Glsl;
use super::Emitter;
use crate::Error;

impl<'a> Emitter<'a> {
    fn lift_for(&self, inst: &Inst, v: &Valu) -> (Lift, [u8; 2], Relation) {
        let (a, c) = (self.facts.operand(inst, v, 0), self.facts.operand(inst, v, 1));
        let lift = if finite::wide() {
            finite::lift_wide(a, c, same_source(inst, v))
        } else {
            finite::lift_of(a, c)
        };
        let relation = if legacy_facts::enabled() { legacy_facts::relation(inst, v) } else { Relation::Apart };
        // `x * x` is the DX9 product with nothing added: see `legacy_facts`.
        let lift = if relation == Relation::Same && lift != Lift::Plain {
            legacy_facts::hit(Rule::SameValue);
            Lift::Plain
        } else {
            lift
        };
        (finite::assume(lift), [a, c], relation)
    }

    // Only operands that can flush to zero need a comparison. This also
    // covers dynamic values proved nonzero, including infinity and NaN. Two reads of one value
    // (`x * -x`) have one magnitude, so one comparison.
    fn zero_factor(&mut self, b: &mut Builder, a: Id, c: Id, facts: [u8; 2], relation: Relation) -> Id {
        if facts[0] & finite::NZN != 0 {
            return self.flushed_zero(b, c);
        }
        if facts[1] & finite::NZN != 0 || a == c {
            return self.flushed_zero(b, a);
        }
        if relation != Relation::Apart {
            legacy_facts::hit(Rule::SameMagnitude);
            return self.flushed_zero(b, a);
        }
        let x = self.flushed_zero(b, a);
        let y = self.flushed_zero(b, c);
        b.logical_or(self.types.bool_, x, y)
    }

    /// `x + 0.0`, which maps `-0.0` to `+0.0` and leaves every other value.
    fn add_plus_zero(&mut self, b: &mut Builder, x: Id) -> Id {
        let zero = b.constant_f32(0.0);
        // `fadd` is decorated `NoContraction` by the builder.
        b.fadd(self.types.f32_, x, zero)
    }

    /// Whether `x` is a zero once the legacy ops' input flush has run: `|x| < 2^-126`, so a
    /// denormal counts. `x == 0.0` left a denormal facing an infinity as `inf * tiny = inf` (or
    /// NaN) where the console's `v_mul_legacy_f32` flushes it and answers `+0.0`; whether the host
    /// itself flushes denormals is the driver's choice, so the test does not lean on it. Found by
    /// the whole-workgroup archdiff (`MSNC_VS_Cable` c5826526b62595ae: `rsq(0) * 1.6e-40`).
    ///
    /// Under `DenormFlushToZero 32` (the console's own `f32` mode, declared where the device
    /// offers it: `crate::float_controls`) the driver reads a denormal operand as zero, and the
    /// test is the plain `x == 0.0` it was before (one instruction instead of two per operand).
    /// Devices offering the mode run it as a hardware denormal mode (AMD's `MODE.FP_DENORM`,
    /// Intel's `cr0`), which flushes the inputs of compares too.
    fn flushed_zero(&mut self, b: &mut Builder, x: Id) -> Id {
        if self.flush32 {
            let zero = b.constant_f32(0.0);
            return b.ford_equal(self.types.bool_, x, zero);
        }
        let magnitude = self.glsl(b, self.types.f32_, Glsl::FAbs, &[x]);
        let smallest = b.constant_f32(f32::MIN_POSITIVE);
        b.ford_less_than(self.types.bool_, magnitude, smallest)
    }

    /// `v_mul_legacy_f32` with the VOP3 output modifier and clamp.
    pub(super) fn legacy_mul(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        finite::count(0);
        if self.zero_constant_side(v) {
            let zero = b.constant_f32(0.0);
            return self.output_modifier(b, zero, v);
        }
        let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
        let c = self.float_of(b, inst, v.src[1], Some(v), 1)?;
        let (lift, facts, relation) = self.lift_for(inst, v);
        let out = self.legacy_product(b, a, c, lift, facts, relation);
        self.output_modifier(b, out, v)
    }

    /// A constant factor the console reads as zero makes the product the constant `+0.0`.
    fn zero_constant_side(&self, v: &Valu) -> bool {
        let zero = legacy_facts::enabled() && (legacy_facts::zero_constant(v, 0) || legacy_facts::zero_constant(v, 1));
        if zero {
            legacy_facts::hit(Rule::ZeroConstant);
        }
        zero
    }

    /// The DX9 product of `a` and `c` (`+0.0` when either is zero), by what `finite` proved.
    fn legacy_product(&mut self, b: &mut Builder, a: Id, c: Id, lift: Lift, facts: [u8; 2], relation: Relation) -> Id {
        let f32_ = self.types.f32_;
        if lift == Lift::No {
            let zero = b.constant_f32(0.0);
            if relation == Relation::Apart && legacy_facts::one_sided(self.stage()) {
                if let Some(product) = self.one_sided(b, a, c, facts, zero) {
                    return product;
                }
            }
            let zero_prod = self.zero_factor(b, a, c, facts, relation);
            let product = b.fmul(f32_, a, c);
            b.select(f32_, zero_prod, zero, product)
        } else {
            finite::count(1);
            if lift == Lift::AddZero && legacy_facts::enabled() {
                // One `fma` against `+0.0`: the product rounded once (an underflow to `-0.0` stays,
                // as in the expansion), a zero factor giving `+0.0`; `fmul` + `fadd` were two.
                legacy_facts::hit(Rule::FmaAddZero);
                let zero = b.constant_f32(0.0);
                return self.glsl(b, f32_, Glsl::Fma, &[a, c, zero]);
            }
            let product = b.fmul(f32_, a, c);
            // The console rounds the product on its own: `fmul` is decorated
            // `NoContraction` by the builder, so no driver fuses it with an add.
            if lift == Lift::AddZero { self.add_plus_zero(b, product) } else { product }
        }
    }

    /// The product with at most one zero test, where `finite` knows one factor `f` finite (`x` is the other).
    ///
    /// `fma(f, x, +0.0)` is the expansion's answer unless a zero meets an infinity or a NaN, and `f` finite leaves
    /// one way for that: `f` zero, `x` not finite. So the test of `x` goes (`x` zero against a finite `f` is
    /// `+-0 + +0 = +0`), and `f`'s own goes too when `f` is never zero. Denormal factors: see `legacy_facts`.
    fn one_sided(&mut self, b: &mut Builder, a: Id, c: Id, facts: [u8; 2], zero: Id) -> Option<Id> {
        let finite = |f: u8| f & finite::FIN != 0;
        let sure = |f: u8| finite(f) && f & finite::NZN != 0;
        let f32_ = self.types.f32_;
        if sure(facts[0]) || sure(facts[1]) {
            legacy_facts::hit(Rule::OneSideSure);
            return Some(self.glsl(b, f32_, Glsl::Fma, &[a, c, zero]));
        }
        let own = if finite(facts[0]) { a } else if finite(facts[1]) { c } else { return None };
        legacy_facts::hit(Rule::OneSideFinite);
        let own = self.flushed_zero(b, own);
        let product = self.glsl(b, f32_, Glsl::Fma, &[a, c, zero]);
        Some(b.select(f32_, own, zero, product))
    }

    /// `v_mad_legacy_f32`: the legacy product rounded on its own, then the add (RDNA's MAD is not
    /// fused, `VICTORY_MAD_UNFUSED`); with `=0`, `a * c + d` fused, `0 + d` when a factor is zero.
    pub(super) fn legacy_mad(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        finite::count(2);
        if self.zero_constant_side(v) {
            // `0 + d`, as the expansion's `zero_sum`.
            let zero = b.constant_f32(0.0);
            let out = match v.src.get(2).copied() {
                Some(third) => {
                    let d = self.float_of(b, inst, third, Some(v), 2)?;
                    b.fadd(f32_, zero, d)
                }
                None => zero,
            };
            return self.output_modifier(b, out, v);
        }
        let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
        let c = self.float_of(b, inst, v.src[1], Some(v), 1)?;
        let d = match v.src.get(2).copied() {
            Some(third) => self.float_of(b, inst, third, Some(v), 2)?,
            None => b.constant_f32(0.0),
        };
        let (lift, facts, relation) = self.lift_for(inst, v);
        if super::mad_unfused::enabled() {
            let product = self.legacy_product(b, a, c, lift, facts, relation);
            if lift != Lift::No {
                finite::count(3);
            }
            let out = b.fadd(f32_, product, d);
            return self.output_modifier(b, out, v);
        }
        let out = if lift == Lift::No {
            let zero = b.constant_f32(0.0);
            let zero_prod = self.zero_factor(b, a, c, facts, relation);
            let mad = self.glsl(b, f32_, Glsl::Fma, &[a, c, d]);
            let zero_sum = b.fadd(f32_, zero, d);
            b.select(f32_, zero_prod, zero_sum, mad)
        } else {
            finite::count(3);
            // Fused, as before. With a zero factor the fma is `+-0 + d`, which
            // differs from `+0 + d` only when `d` is a zero: adding `+0.0`
            // to the result fixes that sign and nothing else.
            let fused = self.glsl(b, f32_, Glsl::Fma, &[a, c, d]);
            if lift == Lift::AddZero { self.add_plus_zero(b, fused) } else { fused }
        };
        self.output_modifier(b, out, v)
    }
}

/// Whether both factors of a legacy product read one value (`v_mul_legacy_f32
/// v0, v1, v1`): the same register holding the same SSA value, no SDWA/DPP.
fn same_source(inst: &Inst, v: &Valu) -> finite::Same {
    use victory_shader::gfx10::Operand;
    let (Some(&x), Some(&y)) = (v.src.first(), v.src.get(1)) else {
        return finite::Same::No;
    };
    let register = |o: Operand| matches!(o, Operand::Vector { .. } | Operand::Scalar { .. });
    if v.sdwa.is_some() || v.dpp.is_some() || x != y || !register(x) {
        return finite::Same::No;
    }
    let reg = super::operands::register_of(x);
    if inst.read(reg).is_none() {
        return finite::Same::No;
    }
    if (v.neg & 1) == (v.neg >> 1 & 1) && (v.abs & 1) == (v.abs >> 1 & 1) {
        finite::Same::Exact
    } else {
        finite::Same::Modified
    }
}
