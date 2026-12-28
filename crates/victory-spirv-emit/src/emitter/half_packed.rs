//! The packed forms of the 16-bit instructions (VOP3P): `v_pk_*`, the mixed
//! precision `v_fma_mix*` and the half-pair dot products.
//!
//! One instruction does the same thing to both halves of its dwords. For
//! each source `op_sel[i]` says which half the *low* lane reads and
//! `op_sel_hi[i]` which half the *high* lane reads; `neg[i]` and `neg_hi[i]`
//! negate the two lanes' operands separately.

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;
use victory_spirv::ops::Capability;

use super::trans::Glsl;
use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// Lazily enables `OpCapability Float16` and returns `f16`.
    pub(super) fn require_float16(&mut self, b: &mut Builder) -> Id {
        if !self.float16 {
            b.capability(Capability::Float16);
            self.float16 = true;
        }
        b.float(16)
    }

    /// Lazily enables `OpCapability Float16` and returns `vec2<f16>`.
    pub(super) fn v2f16_type(&mut self, b: &mut Builder) -> Id {
        let f16_ = self.require_float16(b);
        b.vector(f16_, 2)
    }

    /// Source `at` as `vec2<f16>` with `op_sel`/`op_sel_hi` swizzles and
    /// per-lane `neg`/`neg_hi` applied.
    fn packed_f16_src(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        at: usize,
        v2f16: Id,
    ) -> Id {
        let neg_lo = (v.neg >> at) & 1 != 0;
        let neg_hi = (v.neg_hi >> at) & 1 != 0;
        if let Operand::Const(code) = v.src[at]
            && let Some(bits) = super::half::inline_half(code)
        {
            let bits = bits as u16;
            let c_lo = b.constant_f16(if neg_lo { bits ^ 0x8000 } else { bits });
            let c_hi = b.constant_f16(if neg_hi { bits ^ 0x8000 } else { bits });
            return b.constant_composite(v2f16, &[c_lo, c_hi]);
        }
        let raw = self.src_bits(b, inst, v, at);
        let mut vec = b.bitcast(v2f16, raw);
        let lo_sel = u32::from((v.opsel >> at) & 1);
        let hi_sel = u32::from((v.opsel_hi >> at) & 1);
        if (lo_sel, hi_sel) != (0, 1) {
            vec = b.vector_shuffle(v2f16, vec, vec, &[lo_sel, hi_sel]);
        }
        match (neg_lo, neg_hi) {
            (false, false) => vec,
            (true, true) => b.fnegate(v2f16, vec),
            (true, false) => {
                let neg = b.fnegate(v2f16, vec);
                b.vector_shuffle(v2f16, neg, vec, &[0, 3])
            }
            (false, true) => {
                let neg = b.fnegate(v2f16, vec);
                b.vector_shuffle(v2f16, vec, neg, &[0, 3])
            }
        }
    }

    /// Applies VOP3P `omod` and `clamp` natively on `vec2<f16>`.
    fn output_modifier_v2f16(&mut self, b: &mut Builder, value: Id, v: &Valu, v2f16: Id) -> Id {
        let mut out = value;
        // 1: ×2, 2: ×4, 3: ÷2.
        let factor_bits = match v.omod {
            0 => None,
            1 => Some(0x4000u16), // 2.0h
            2 => Some(0x4400u16), // 4.0h
            3 => Some(0x3800u16), // 0.5h
            _ => unreachable!("omod is two bits"),
        };
        if let Some(bits) = factor_bits {
            let c = b.constant_f16(bits);
            let scale = b.constant_composite(v2f16, &[c, c]);
            out = b.fmul(v2f16, out, scale);
        }
        if v.clamp {
            let z = b.constant_f16(0x0000);
            let o = b.constant_f16(0x3C00);
            let zero = b.constant_composite(v2f16, &[z, z]);
            let one = b.constant_composite(v2f16, &[o, o]);
            // IEEE minNum/maxNum order maps NaN and -0.0 cleanly to +0.0.
            out = self.glsl(b, v2f16, Glsl::NMax, &[out, zero]);
            out = self.glsl(b, v2f16, Glsl::NMin, &[out, one]);
        }
        out
    }

    /// Unpacks both half lanes of source `at` in one `UnpackHalf2x16`, applying
    /// `op_sel`/`op_sel_hi` and per-lane `neg`/`neg_hi`.
    pub(super) fn unpacked_pair_f32(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, at: usize) -> (Id, Id) {
        let f32_ = self.types.f32_;
        let pair = if let Operand::Const(code) = v.src[at]
            && let Some(bits) = super::half::inline_half(code)
        {
            let packed = b.constant_u32(bits | (bits << 16));
            self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[packed])
        } else {
            let raw = self.src_bits(b, inst, v, at);
            let raw_u = b.bitcast(self.types.u32_, raw);
            self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[raw_u])
        };
        let lo_raw = b.composite_extract(f32_, pair, u32::from((v.opsel >> at) & 1));
        let hi_raw = b.composite_extract(f32_, pair, u32::from((v.opsel_hi >> at) & 1));
        let lo = self.apply_modifiers(b, lo_raw, v.neg >> at & 1 != 0, false);
        let hi = self.apply_modifiers(b, hi_raw, v.neg_hi >> at & 1 != 0, false);
        (lo, hi)
    }

    /// `v_pk_*`: the low and the high lane, then both halves in one dword.
    pub(crate) fn packed(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        name: &str,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let stem = name.strip_prefix("v_pk_").unwrap_or(name);
        if let Some(op) = stem.strip_suffix("_f16") {
            if !matches!(op, "add" | "mul" | "min" | "max" | "fma") {
                return Err(unsupported(inst));
            }
            if victory_shader::emit::f16_f32() {
                return Ok(self.packed_f16_as_f32(b, inst, v, op));
            }
            let v2f16 = self.v2f16_type(b);
            let a = self.packed_f16_src(b, inst, v, 0, v2f16);
            let c = self.packed_f16_src(b, inst, v, 1, v2f16);
            let out = match op {
                "add" => b.fadd(v2f16, a, c),
                "mul" => b.fmul(v2f16, a, c),
                "min" => self.glsl(b, v2f16, Glsl::NMin, &[a, c]),
                "max" => self.glsl(b, v2f16, Glsl::NMax, &[a, c]),
                "fma" => {
                    let d = self.packed_f16_src(b, inst, v, 2, v2f16);
                    self.glsl(b, v2f16, Glsl::Fma, &[a, c, d])
                }
                _ => unreachable!(),
            };
            let out = self.output_modifier_v2f16(b, out, v, v2f16);
            return Ok(b.bitcast(self.types.i32_, out));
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
            let res = self.int16(b, inst, op, signed, &operands)?;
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

    /// Half source `at` of a `v_fma_mix*` as a single. `UnpackHalf2x16` reads the
    /// dword's two halves in place, so `op_sel` only picks a component: no shift
    /// or mask first, and a dword read by two operands (`sel_lo(s0), sel_hi(s0)`)
    /// is unpacked once. `pairs[i]` remembers the `vec2<f32>` of operand `i`.
    fn mix_half_f32(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        at: usize,
        pairs: &mut [Option<(Operand, Id)>; 3],
    ) -> Id {
        let lane = u32::from(v.opsel >> at & 1);
        if let Operand::Const(code) = v.src[at]
            && super::half::inline_half(code).is_some()
        {
            let field = self.half_field(b, inst, v, at, lane != 0);
            return self.unpack_half(b, field);
        }
        let shareable = v.dpp.is_none() && v.sdwa.is_none();
        let known = pairs
            .iter()
            .flatten()
            .find(|(operand, _)| shareable && *operand == v.src[at])
            .map(|&(_, pair)| pair);
        let pair = match known {
            Some(pair) => pair,
            None => {
                let raw = self.src_bits(b, inst, v, at);
                let raw = b.bitcast(self.types.u32_, raw);
                let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[raw]);
                pairs[at] = Some((v.src[at], pair));
                pair
            }
        };
        b.composite_extract(self.types.f32_, pair, lane)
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
        let mut pairs = [None; 3];
        for (at, slot) in operands.iter_mut().enumerate() {
            if v.src.len() <= at {
                return Err(unsupported(inst));
            }
            let value = if v.opsel_hi >> at & 1 != 0 {
                self.mix_half_f32(b, inst, v, at, &mut pairs)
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
        // `half_of_f32` packs `(value, 0.0)`: the high half is already clear.
        let half = self.half_of_f32(b, modified);
        let mask = b.constant_u32(0xFFFF);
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
        let (a_lo, a_hi) = self.unpacked_pair_f32(b, inst, v, 0);
        let (c_lo, c_hi) = self.unpacked_pair_f32(b, inst, v, 1);
        let low = b.fmul(f32_, a_lo, c_lo);
        let both = self.glsl(b, f32_, Glsl::Fma, &[a_hi, c_hi, low]);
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

    /// Source `at` as a native scalar `f16`, respecting `op_sel`, `abs`, and `neg`.
    fn half_f16(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        at: usize,
        f16_: Id,
        v2f16: Id,
    ) -> Id {
        let abs = v.abs >> at & 1 != 0;
        let neg = v.neg >> at & 1 != 0;
        let apply_bits = |mut bits: u16| {
            if abs {
                bits &= 0x7FFF;
            }
            if neg {
                bits ^= 0x8000;
            }
            bits
        };
        if let Operand::Const(code) = v.src[at]
            && let Some(bits) = super::half::inline_half(code)
        {
            return b.constant_f16(apply_bits(bits as u16));
        }
        if v.dpp.is_none()
            && v.sdwa.is_none()
            && let Operand::Literal(lit) = v.src[at]
        {
            let bits = if self.opsel(v, at) {
                (lit >> 16) as u16
            } else {
                lit as u16
            };
            return b.constant_f16(apply_bits(bits));
        }
        let raw = self.src_bits(b, inst, v, at);
        let vec = b.bitcast(v2f16, raw);
        let lane = u32::from(self.opsel(v, at));
        let mut out = b.composite_extract(f16_, vec, lane);
        if abs {
            out = self.glsl(b, f16_, Glsl::FAbs, &[out]);
        }
        if neg {
            out = b.fnegate(f16_, out);
        }
        out
    }

    /// Applies VOP3 `omod` and `clamp` natively on scalar `f16`.
    fn output_modifier_f16(&mut self, b: &mut Builder, value: Id, v: &Valu, f16_: Id) -> Id {
        let mut out = value;
        let factor_bits = match v.omod {
            0 => None,
            1 => Some(0x4000u16), // 2.0h
            2 => Some(0x4400u16), // 4.0h
            3 => Some(0x3800u16), // 0.5h
            _ => unreachable!("omod is two bits"),
        };
        if let Some(bits) = factor_bits {
            let scale = b.constant_f16(bits);
            out = b.fmul(f16_, out, scale);
        }
        if v.clamp {
            let zero = b.constant_f16(0x0000);
            let one = b.constant_f16(0x3C00);
            out = self.glsl(b, f16_, Glsl::NMax, &[out, zero]);
            out = self.glsl(b, f16_, Glsl::NMin, &[out, one]);
        }
        out
    }

    /// Places a native `f16` result into the destination dword (`i32`),
    /// clearing the high half when `op_sel[3] == 0` or inserting into the
    /// high half while preserving the low half when `op_sel[3] == 1`.
    #[allow(clippy::too_many_arguments)] fn finish_half_f16(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
        value: Id,
        f16_: Id,
        v2f16: Id,
    ) -> Id {
        let modified = self.output_modifier_f16(b, value, v, f16_);
        let out_vec = if v.opsel & 8 != 0 && v.sdwa.is_none() {
            match inst.read(dst).and_then(|val| self.load_i32(b, val)) {
                Some(old) => {
                    let old_vec = b.bitcast(v2f16, old);
                    b.composite_insert(v2f16, modified, old_vec, 1)
                }
                None => {
                    let zero_h = b.constant_f16(0x0000);
                    b.composite_construct(v2f16, &[zero_h, modified])
                }
            }
        } else {
            let zero_h = b.constant_f16(0x0000);
            b.composite_construct(v2f16, &[modified, zero_h])
        };
        b.bitcast(self.types.i32_, out_vec)
    }

    /// Native scalar `f16` arithmetic for `v_{add,sub,subrev,mul,min,max,fma,mad,fmamk,fmaak,fmac}_f16`.
    pub(super) fn half_native_f16_op(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
        stem: &str,
    ) -> Result<Option<Id>, Error> {
        let Some(op) = stem.strip_suffix("_f16") else {
            return Ok(None);
        };
        if !matches!(
            op,
            "add"
                | "sub"
                | "subrev"
                | "mul"
                | "max"
                | "min"
                | "fma"
                | "mad"
                | "fmamk"
                | "fmaak"
                | "fmac"
        ) {
            return Ok(None);
        }
        if victory_shader::emit::f16_f32() {
            return Ok(Some(self.native_f16_as_f32(b, inst, v, dst, op)));
        }
        let f16_ = self.require_float16(b);
        let v2f16 = b.vector(f16_, 2);
        let a = self.half_f16(b, inst, v, 0, f16_, v2f16);
        let c = self.half_f16(b, inst, v, 1, f16_, v2f16);
        let res = match op {
            "add" => b.fadd(f16_, a, c),
            "sub" => b.fsub(f16_, a, c),
            "subrev" => b.fsub(f16_, c, a),
            "mul" => b.fmul(f16_, a, c),
            "max" => self.glsl(b, f16_, Glsl::NMax, &[a, c]),
            "min" => self.glsl(b, f16_, Glsl::NMin, &[a, c]),
            "fma" | "mad" | "fmamk" | "fmaak" => {
                let d = self.half_f16(b, inst, v, 2, f16_, v2f16);
                self.glsl(b, f16_, Glsl::Fma, &[a, c, d])
            }
            "fmac" => {
                let acc = match inst.read(dst).and_then(|val| self.load_i32(b, val)) {
                    Some(old) => {
                        let old_vec = b.bitcast(v2f16, old);
                        b.composite_extract(f16_, old_vec, 0)
                    }
                    None => b.constant_f16(0x0000),
                };
                self.glsl(b, f16_, Glsl::Fma, &[a, c, acc])
            }
            _ => unreachable!(),
        };
        Ok(Some(self.finish_half_f16(b, inst, v, dst, res, f16_, v2f16)))
    }
}

/// `VICTORY_F16=f32`: the same operations on singles, rounded to half once at
/// the end (a product or sum of two halves is exact in a single, so only `fma`
/// can differ from the native half form, and only in a double-rounding tie).
/// For a GPU with no (or 1/64-rate) `shaderFloat16`, such as Pascal.
impl<'a> Emitter<'a> {
    fn packed_f16_as_f32(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, op: &str) -> Id {
        let f32_ = self.types.f32_;
        let (a_lo, a_hi) = self.unpacked_pair_f32(b, inst, v, 0);
        let (c_lo, c_hi) = self.unpacked_pair_f32(b, inst, v, 1);
        let lane = |this: &mut Self, b: &mut Builder, a: Id, c: Id, d: Option<Id>| match op {
            "add" => b.fadd(f32_, a, c),
            "mul" => b.fmul(f32_, a, c),
            "min" => this.glsl(b, f32_, Glsl::NMin, &[a, c]),
            "max" => this.glsl(b, f32_, Glsl::NMax, &[a, c]),
            _ => this.glsl(b, f32_, Glsl::Fma, &[a, c, d.unwrap_or(a)]),
        };
        let (d_lo, d_hi) = if op == "fma" {
            let (l, h) = self.unpacked_pair_f32(b, inst, v, 2);
            (Some(l), Some(h))
        } else {
            (None, None)
        };
        let lo = lane(self, b, a_lo, c_lo, d_lo);
        let hi = lane(self, b, a_hi, c_hi, d_hi);
        let (lo, hi) = if v.clamp {
            let zero = b.constant_f32(0.0);
            let one = b.constant_f32(1.0);
            let clamp = |this: &mut Self, b: &mut Builder, x: Id| {
                let t = this.glsl(b, f32_, Glsl::NMax, &[x, zero]);
                this.glsl(b, f32_, Glsl::NMin, &[t, one])
            };
            (clamp(self, b, lo), clamp(self, b, hi))
        } else {
            (lo, hi)
        };
        let packed = self.pack_halves(b, lo, hi);
        b.bitcast(self.types.i32_, packed)
    }

    fn native_f16_as_f32(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, dst: Reg, op: &str) -> Id {
        let f32_ = self.types.f32_;
        let src = |this: &mut Self, b: &mut Builder, at: usize| this.half_f32(b, inst, v, at).expect("half source");
        let a = src(self, b, 0);
        let c = src(self, b, 1);
        let res = match op {
            "add" => b.fadd(f32_, a, c),
            "sub" => b.fsub(f32_, a, c),
            "subrev" => b.fsub(f32_, c, a),
            "mul" => b.fmul(f32_, a, c),
            "max" => self.glsl(b, f32_, Glsl::NMax, &[a, c]),
            "min" => self.glsl(b, f32_, Glsl::NMin, &[a, c]),
            "fmac" => {
                let acc = match inst.read(dst).and_then(|val| self.load_i32(b, val)) {
                    Some(old) => {
                        let u = b.bitcast(self.types.u32_, old);
                        let mask = b.constant_u32(0xFFFF);
                        let low = b.bitwise_and(self.types.u32_, u, mask);
                        self.unpack_half(b, low)
                    }
                    None => b.constant_f32(0.0),
                };
                self.glsl(b, f32_, Glsl::Fma, &[a, c, acc])
            }
            _ => {
                let d = src(self, b, 2);
                self.glsl(b, f32_, Glsl::Fma, &[a, c, d])
            }
        };
        let modified = self.output_modifier(b, res, v).expect("omod");
        let field = self.half_of_f32(b, modified);
        self.finish_half_field(b, inst, v, dst, field).expect("half dst")
    }
}

#[cfg(test)]
mod tests;
