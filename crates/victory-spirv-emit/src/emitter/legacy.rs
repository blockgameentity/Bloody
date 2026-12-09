//! `v_mul_legacy_f32` and `v_mad_legacy_f32`: the DX9 rule (`0 * x = 0`
//! even for infinity and NaN), emitted as a plain multiply when `finite`
//! proves the operands cannot tell it from IEEE, and as the exact expansion
//! otherwise.

use victory_shader::gfx10::Valu;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::enums::Decoration;
use victory_spirv::module::Id;

use super::finite;
use super::trans::Glsl;
use super::Emitter;
use crate::Error;

impl<'a> Emitter<'a> {
    /// `v_mul_legacy_f32` with the VOP3 output modifier and clamp.
    pub(super) fn legacy_mul(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let bool_ = self.types.bool_;
        let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
        let c = self.float_of(b, inst, v.src[1], Some(v), 1)?;
        finite::count(0);
        let plain = finite::mul_is_plain(self.facts.operand(inst, v, 0), self.facts.operand(inst, v, 1));
        let out = if plain {
            finite::count(1);
            let product = b.fmul(f32_, a, c);
            // The console rounds the product on its own; a driver may not
            // fuse it with a following add (the select of the expansion
            // below kept it apart).
            b.decorate(product, Decoration::NoContraction, &[]);
            product
        } else {
            let zero = b.constant_f32(0.0);
            let a_zero = b.ford_equal(bool_, a, zero);
            let c_zero = b.ford_equal(bool_, c, zero);
            let zero_prod = b.logical_or(bool_, a_zero, c_zero);
            let product = b.fmul(f32_, a, c);
            b.select(f32_, zero_prod, zero, product)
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
        let plain = finite::mad_is_plain(self.facts.operand(inst, v, 0), self.facts.operand(inst, v, 1));
        let out = if plain {
            finite::count(3);
            self.glsl(b, f32_, Glsl::Fma, &[a, c, d])
        } else {
            let zero = b.constant_f32(0.0);
            let a_zero = b.ford_equal(bool_, a, zero);
            let c_zero = b.ford_equal(bool_, c, zero);
            let zero_prod = b.logical_or(bool_, a_zero, c_zero);
            let mad = self.glsl(b, f32_, Glsl::Fma, &[a, c, d]);
            let zero_sum = b.fadd(f32_, zero, d);
            b.select(f32_, zero_prod, zero_sum, mad)
        };
        self.output_modifier(b, out, v)
    }
}
