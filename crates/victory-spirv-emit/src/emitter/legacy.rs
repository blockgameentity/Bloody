//! `v_mul_legacy_f32` and `v_mad_legacy_f32`: the DX9 rule (`+0.0` when an
//! operand is zero, whatever the other is), emitted as a plain multiply or a
//! multiply plus `+0.0` when `finite` proves the operands allow it, and as the
//! exact expansion otherwise.

use victory_shader::gfx10::Valu;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::enums::Decoration;
use victory_spirv::module::Id;

use super::finite::{self, Lift};
use super::trans::Glsl;
use super::Emitter;
use crate::Error;

impl<'a> Emitter<'a> {
    fn lift_for(&self, inst: &Inst, v: &Valu) -> Lift {
        finite::lift_of(self.facts.operand(inst, v, 0), self.facts.operand(inst, v, 1))
    }

    /// `x + 0.0`, which maps `-0.0` to `+0.0` and leaves every other value.
    fn add_plus_zero(&mut self, b: &mut Builder, x: Id) -> Id {
        let zero = b.constant_f32(0.0);
        let sum = b.fadd(self.types.f32_, x, zero);
        b.decorate(sum, Decoration::NoContraction, &[]);
        sum
    }

    /// `v_mul_legacy_f32` with the VOP3 output modifier and clamp.
    pub(super) fn legacy_mul(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let bool_ = self.types.bool_;
        let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
        let c = self.float_of(b, inst, v.src[1], Some(v), 1)?;
        finite::count(0);
        let lift = self.lift_for(inst, v);
        let out = if lift == Lift::No {
            let zero = b.constant_f32(0.0);
            let a_zero = b.ford_equal(bool_, a, zero);
            let c_zero = b.ford_equal(bool_, c, zero);
            let zero_prod = b.logical_or(bool_, a_zero, c_zero);
            let product = b.fmul(f32_, a, c);
            b.select(f32_, zero_prod, zero, product)
        } else {
            finite::count(1);
            let product = b.fmul(f32_, a, c);
            // The console rounds the product on its own; a driver must not
            // fuse it with a following add (the select kept it apart).
            b.decorate(product, Decoration::NoContraction, &[]);
            if lift == Lift::AddZero { self.add_plus_zero(b, product) } else { product }
        };
        self.output_modifier(b, out, v)
    }

    /// `v_mad_legacy_f32`: `a * c + d` fused, `0 + d` when a factor is zero.
    pub(super) fn legacy_mad(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let bool_ = self.types.bool_;
        let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
        let c = self.float_of(b, inst, v.src[1], Some(v), 1)?;
        let d = match v.src.get(2).copied() {
            Some(third) => self.float_of(b, inst, third, Some(v), 2)?,
            None => b.constant_f32(0.0),
        };
        finite::count(2);
        let lift = self.lift_for(inst, v);
        let out = if lift == Lift::No {
            let zero = b.constant_f32(0.0);
            let a_zero = b.ford_equal(bool_, a, zero);
            let c_zero = b.ford_equal(bool_, c, zero);
            let zero_prod = b.logical_or(bool_, a_zero, c_zero);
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
