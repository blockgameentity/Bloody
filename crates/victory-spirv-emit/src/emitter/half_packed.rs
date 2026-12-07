//! The packed forms of the 16-bit instructions (VOP3P): `v_pk_*`, the mixed
//! precision `v_fma_mix*` and the half-pair dot products.
//!
//! One instruction does the same thing to both halves of its dwords. For
//! each source `op_sel[i]` says which half the *low* lane reads and
//! `op_sel_hi[i]` which half the *high* lane reads; `neg[i]` and `neg_hi[i]`
//! negate the two lanes' operands separately.

use victory_shader::gfx10::Valu;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::trans::Glsl;
use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// The half source `at` gives `lane` (`false` the low lane): `op_sel` or
    /// `op_sel_hi` picks the half, and the lane's own negate applies.
    fn lane_f32(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, at: usize, high: bool) -> Id {
        let from_high = if high {
            v.opsel_hi >> at & 1
        } else {
            v.opsel >> at & 1
        } != 0;
        let field = self.half_field(b, inst, v, at, from_high);
        let value = self.unpack_half(b, field);
        let negate = if high {
            v.neg_hi >> at & 1
        } else {
            v.neg >> at & 1
        } != 0;
        self.apply_modifiers(b, value, negate, false)
    }

    /// `v_pk_*`: the low and the high lane, then both halves in one dword.
    pub(crate) fn packed(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        name: &str,
    ) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let u32_ = self.types.u32_;
        let stem = name.strip_prefix("v_pk_").unwrap_or(name);
        if let Some(op) = stem.strip_suffix("_f16") {
            let mut lanes = [None; 2];
            for (n, slot) in lanes.iter_mut().enumerate() {
                let high = n == 1;
                let a = self.lane_f32(b, inst, v, 0, high);
                let c = self.lane_f32(b, inst, v, 1, high);
                let out = match op {
                    "add" => b.fadd(f32_, a, c),
                    "mul" => b.fmul(f32_, a, c),
                    "min" => self.glsl(b, f32_, Glsl::NMin, &[a, c]),
                    "max" => self.glsl(b, f32_, Glsl::NMax, &[a, c]),
                    "fma" => {
                        let d = self.lane_f32(b, inst, v, 2, high);
                        self.glsl(b, f32_, Glsl::Fma, &[a, c, d])
                    }
                    _ => return Err(unsupported(inst)),
                };
                *slot = Some(self.output_modifier(b, out, v)?);
            }
            let [Some(low), Some(high)] = lanes else {
                return Err(unsupported(inst));
            };
            let both = self.pack_halves(b, low, high);
            return Ok(b.bitcast(self.types.i32_, both));
        }
        // The 16-bit integer forms, lane by lane.
        let signed = stem.ends_with("_i16");
        let op = stem
            .trim_end_matches("_u16")
            .trim_end_matches("_i16")
            .trim_end_matches("_b16");
        let mask = b.constant_u32(0xFFFF);
        let sixteen = b.constant_u32(16);
        let mut parts = [None; 2];
        for (n, slot) in parts.iter_mut().enumerate() {
            let mut operands = Vec::with_capacity(3);
            let is_shift = matches!(op, "lshlrev" | "lshrrev" | "ashrrev");
            for at in 0..v.src.len().min(3) {
                let from_high = if n == 1 {
                    v.opsel_hi >> at & 1
                } else {
                    v.opsel >> at & 1
                } != 0;
                let field = self.half_field(b, inst, v, at, from_high);
                operands.push(self.widen16(b, field, signed && !(is_shift && at == 0)));
            }
            let mut res = self.int16(b, inst, op, signed, &operands)?;
            if is_shift {
                let in_range = b.ult(self.types.bool_, operands[0], sixteen);
                let fill = if op == "ashrrev" {
                    let thirty_one = b.constant_u32(31);
                    b.shift_right_arithmetic(u32_, operands[1], thirty_one)
                } else {
                    b.constant_u32(0)
                };
                res = b.select(u32_, in_range, res, fill);
            }
            *slot = Some(res);
        }
        let [Some(low), Some(high)] = parts else {
            return Err(unsupported(inst));
        };
        let low = b.bitwise_and(u32_, low, mask);
        let high = b.shift_left(u32_, high, sixteen);
        let both = b.bitwise_or(u32_, low, high);
        Ok(b.bitcast(self.types.i32_, both))
    }

    /// `v_fma_mix_f32` / `v_fma_mixlo_f16` / `v_fma_mixhi_f16`: a fused
    /// multiply-add whose operands are each a single or a half. `op_sel_hi[i]`
    /// clear means source `i` is a single; set means a half, which `op_sel[i]`
    /// picks from the dword. `neg` negates and `neg_hi` takes the absolute
    /// value (applied first). The single answer fills the dword; the half
    /// ones write one half of the destination and keep the other.
    pub(crate) fn fma_mix(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
        name: &str,
    ) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let u32_ = self.types.u32_;
        let mut operands = [None; 3];
        for (at, slot) in operands.iter_mut().enumerate() {
            if v.src.len() <= at {
                return Err(unsupported(inst));
            }
            let value = if v.opsel_hi >> at & 1 != 0 {
                let field = self.half_field(b, inst, v, at, v.opsel >> at & 1 != 0);
                self.unpack_half(b, field)
            } else {
                let bits = self.src_bits(b, inst, v, at);
                b.bitcast(f32_, bits)
            };
            *slot =
                Some(self.apply_modifiers(b, value, v.neg >> at & 1 != 0, v.neg_hi >> at & 1 != 0));
        }
        let [Some(a), Some(c), Some(d)] = operands else {
            return Err(unsupported(inst));
        };
        let fused = self.glsl(b, f32_, Glsl::Fma, &[a, c, d]);
        let modified = self.output_modifier(b, fused, v)?;
        if name == "v_fma_mix_f32" {
            return Ok(modified);
        }
        let half = self.half_of_f32(b, modified);
        let mask = b.constant_u32(0xFFFF);
        let half = b.bitwise_and(u32_, half, mask);
        let old = inst.read(dst).and_then(|value| self.load_i32(b, value));
        let old = match old {
            Some(old) => b.bitcast(u32_, old),
            None => b.constant_u32(0),
        };
        let out = if name == "v_fma_mixlo_f16" {
            let high = b.constant_u32(0xFFFF_0000);
            let kept = b.bitwise_and(u32_, old, high);
            b.bitwise_or(u32_, half, kept)
        } else {
            let sixteen = b.constant_u32(16);
            let placed = b.shift_left(u32_, half, sixteen);
            let kept = b.bitwise_and(u32_, old, mask);
            b.bitwise_or(u32_, placed, kept)
        };
        Ok(b.bitcast(self.types.i32_, out))
    }

    /// `v_dot2_f32_f16` (`S0.lo * S1.lo + S0.hi * S1.hi + S2`) and its
    /// accumulating VOP2 form `v_dot2c_f32_f16` (the sum goes into `D`).
    /// The answer is a single, returned as its dword.
    pub(crate) fn dot2(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
        name: &str,
    ) -> Result<Id, Error> {
        if !name.ends_with("_f32_f16") {
            return Err(unsupported(inst));
        }
        let f32_ = self.types.f32_;
        // The VOP2 form has no `op_sel_hi`: its high lane reads the high halves.
        let mut widened = v.clone();
        if name == "v_dot2c_f32_f16" {
            widened.opsel_hi = 0b11;
        }
        let v = &widened;
        let low = {
            let a = self.lane_f32(b, inst, v, 0, false);
            let c = self.lane_f32(b, inst, v, 1, false);
            b.fmul(f32_, a, c)
        };
        let a = self.lane_f32(b, inst, v, 0, true);
        let c = self.lane_f32(b, inst, v, 1, true);
        let both = self.glsl(b, f32_, Glsl::Fma, &[a, c, low]);
        let accumulator = if v.src.len() > 2 {
            let bits = self.src_bits(b, inst, v, 2);
            let raw = b.bitcast(f32_, bits);
            self.apply_modifiers(b, raw, v.neg >> 2 & 1 != 0, false)
        } else {
            match inst.read(dst).and_then(|value| self.load_f32(b, value)) {
                Some(old) => old,
                None => b.constant_f32(0.0),
            }
        };
        let sum = b.fadd(f32_, both, accumulator);
        let modified = self.output_modifier(b, sum, v)?;
        Ok(b.bitcast(self.types.i32_, modified))
    }
}
