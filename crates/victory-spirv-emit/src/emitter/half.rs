//! Half precision and 16-bit integer vector instructions.
//!
//! A 16-bit operand is the low half of a dword, or the high half when the
//! instruction's `op_sel` bit for it is set; an inline float constant is the
//! half's own bit pattern, not the single it would be in a 32-bit
//! instruction. A 16-bit result is written to the low half with the high half
//! cleared, or, with `op_sel[3]`, to the high half with the low half kept.
//!
//! Halves are real halves in the register file (as `v_pack_b32_f16` and the
//! D16 buffer loads already left them): an operand is widened with
//! `UnpackHalf2x16`, the arithmetic is done in single precision (a product
//! or sum of two halves is exact there, and the one rounding is the pack),
//! and the result is narrowed with `PackHalf2x16`. SPIR-V without the
//! `Float16` capability has no other rounding to half, and the packed
//! (`v_pk_*`) forms are the same operation on both halves of a dword.

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::trans::Glsl;
use super::{Emitter, unsupported};
use crate::Error;

/// Whether `name` is one of the 16-bit forms this module translates.
pub(crate) fn is_half(name: &str) -> bool {
    name.starts_with("v_pk_")
        || name.starts_with("v_fma_mix")
        || name.starts_with("v_dot2")
        || name.contains("_f16")
        || name.ends_with("_u16")
        || name.ends_with("_i16")
        || name.ends_with("_b16")
}

/// An inline float constant's bit pattern as a half (operand codes 240-248:
/// 0.5, -0.5, 1, -1, 2, -2, 4, -4 and 1/(2*pi)).
pub(super) fn inline_half(code: u8) -> Option<u32> {
    Some(match code {
        240 => 0x3800,
        241 => 0xB800,
        242 => 0x3C00,
        243 => 0xBC00,
        244 => 0x4000,
        245 => 0xC000,
        246 => 0x4400,
        247 => 0xC400,
        248 => 0x3118,
        _ => return None,
    })
}

impl<'a> Emitter<'a> {
    /// One 16-bit instruction: the result as the dword the destination
    /// receives (a float, for the forms whose result is a single).
    pub(crate) fn half(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
    ) -> Result<Id, Error> {
        let name = inst.name();
        if name.starts_with("v_pk_") {
            return self.packed(b, inst, v, name);
        }
        if name.starts_with("v_fma_mix") {
            return self.fma_mix(b, inst, v, dst, name);
        }
        if name.starts_with("v_dot2") {
            return self.dot2(b, inst, v, dst, name);
        }
        let f32_ = self.types.f32_;
        let u32_ = self.types.u32_;
        let stem = name.strip_prefix("v_").unwrap_or(name);
        // The conversions whose other side is a 32-bit float or integer.
        match stem {
            "cvt_f32_f16" => {
                let a = self.half_f32(b, inst, v, 0)?;
                return self.output_modifier(b, a, v);
            }
            // `D = S0.u16 * S1.u16 + S2`, the whole dword (the 16-bit multiplies
            // that widen).
            "mad_u32_u16" | "mad_i32_i16" => {
                let signed = stem.starts_with("mad_i");
                let a = self.half_field(b, inst, v, 0, self.opsel(v, 0));
                let c = self.half_field(b, inst, v, 1, self.opsel(v, 1));
                let a = self.widen16(b, a, signed);
                let c = self.widen16(b, c, signed);
                let product = b.imul(u32_, a, c);
                let extra = self.src_bits(b, inst, v, 2);
                let extra = b.bitcast(u32_, extra);
                let sum = b.iadd(u32_, product, extra);
                return Ok(b.bitcast(self.types.i32_, sum));
            }
            "cvt_f16_f32" | "cvt_f16_f32_d16" => {
                let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
                return self.finish_half_float(b, inst, v, dst, a);
            }
            // Two singles rounded to halves into one dword, low half first.
            "cvt_pk_f16_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(v), 1)?;
                let both = self.pack_halves(b, a, c);
                return Ok(b.bitcast(self.types.i32_, both));
            }
            "cvt_pkrtz_f16_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(v), 1)?;
                let low = self.half_rtz_of_f32(b, a);
                let high = self.half_rtz_of_f32(b, c);
                let shift = b.constant_u32(16);
                let high = b.shift_left(u32_, high, shift);
                let both = b.bitwise_or(u32_, low, high);
                return Ok(b.bitcast(self.types.i32_, both));
            }
            // Two halves moved into one dword: no conversion at all.
            "pack_b32_f16" => {
                let low = self.half_field(b, inst, v, 0, self.opsel(v, 0));
                let high = self.half_field(b, inst, v, 1, self.opsel(v, 1));
                let shift = b.constant_u32(16);
                let high = b.shift_left(u32_, high, shift);
                let both = b.bitwise_or(u32_, low, high);
                return Ok(b.bitcast(self.types.i32_, both));
            }
            "cvt_f16_u16" | "cvt_f16_i16" => {
                let field = self.half_field(b, inst, v, 0, self.opsel(v, 0));
                let value = if stem.ends_with("u16") {
                    b.convert_u_to_f(f32_, field)
                } else {
                    let signed = b.bitcast(self.types.i32_, field);
                    let signed = self.sign_extend(b, signed, 16);
                    b.convert_s_to_f(f32_, signed)
                };
                return self.finish_half_float(b, inst, v, dst, value);
            }
            "cvt_u16_f16" | "cvt_i16_f16" => {
                let a = self.half_f32(b, inst, v, 0)?;
                let zero = b.constant_f32(0.0);
                let number = if stem.starts_with("cvt_u16") {
                    let max_v = b.constant_f32(65535.0);
                    let lo = self.glsl(b, f32_, Glsl::NMax, &[a, zero]);
                    let clamped = self.glsl(b, f32_, Glsl::NMin, &[lo, max_v]);
                    b.convert_f_to_u(u32_, clamped)
                } else {
                    let is_num = b.ford_equal(self.types.bool_, a, a);
                    let safe = b.select(f32_, is_num, a, zero);
                    let min_v = b.constant_f32(-32768.0);
                    let max_v = b.constant_f32(32767.0);
                    let lo = self.glsl(b, f32_, Glsl::NMax, &[safe, min_v]);
                    let clamped = self.glsl(b, f32_, Glsl::NMin, &[lo, max_v]);
                    let signed = b.convert_f_to_s(self.types.i32_, clamped);
                    b.bitcast(u32_, signed)
                };
                return self.finish_half_field(b, inst, v, dst, number);
            }
            _ => {}
        }
        // The compares are not here: `compare.rs` reads their halves.
        if let Some(result) = self.half_native_f16_op(b, inst, v, dst, stem)? {
            return Ok(result);
        }
        if let Some(result) = self.half_float_op(b, inst, v, dst, stem)? {
            return self.finish_half_float(b, inst, v, dst, result);
        }
        let field = self.half_int_op(b, inst, v, stem)?;
        self.finish_half_field(b, inst, v, dst, field)
    }

    /// The `op_sel` bit of source `at`: the half it reads.
    pub(super) fn opsel(&self, v: &Valu, at: usize) -> bool {
        v.opsel >> at & 1 != 0
    }

    /// The 16 bits source `at` contributes (`high` for the upper half), as a
    /// dword in `0..=0xFFFF`. An inline float constant is the half itself.
    pub(crate) fn half_field(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        at: usize,
        high: bool,
    ) -> Id {
        let u32_ = self.types.u32_;
        if let Operand::Const(code) = v.src[at]
            && let Some(bits) = inline_half(code)
        {
            return b.constant_u32(bits);
        }
        let raw = self.src_bits(b, inst, v, at);
        let raw = b.bitcast(u32_, raw);
        if high {
            let sixteen = b.constant_u32(16);
            return b.shift_right_logical(u32_, raw, sixteen);
        }
        let mask = b.constant_u32(0xFFFF);
        b.bitwise_and(u32_, raw, mask)
    }

    /// A half widened to a single.
    pub(super) fn unpack_half(&mut self, b: &mut Builder, field: Id) -> Id {
        let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[field]);
        b.composite_extract(self.types.f32_, pair, 0)
    }

    /// Source `at` as a single, from its half (or its high half, for
    /// `high`), through the instruction's negate and absolute modifiers.
    /// Ordinary 16-bit forms take them from `neg`/`abs`; the compares and
    /// conversions that call this get the same.
    pub(crate) fn half_f32(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        at: usize,
    ) -> Result<Id, Error> {
        let field = self.half_field(b, inst, v, at, self.opsel(v, at));
        let value = self.unpack_half(b, field);
        Ok(self.apply_modifiers(b, value, v.neg >> at & 1 != 0, v.abs >> at & 1 != 0))
    }

    /// `-x` and `|x|`, in the order the hardware applies them (absolute
    /// value first, then the negate).
    pub(super) fn apply_modifiers(
        &mut self,
        b: &mut Builder,
        value: Id,
        negate: bool,
        absolute: bool,
    ) -> Id {
        let f32_ = self.types.f32_;
        let mut out = value;
        if absolute {
            out = self.glsl(b, f32_, Glsl::FAbs, &[out]);
        }
        if negate {
            out = b.fnegate(f32_, out);
        }
        out
    }

    /// Two singles as two halves of one `u32`, `low` in the low half, rounded as the console's `MODE`
    /// says at this instruction (`round16.rs`: toward zero where the program set it, else nearest even).
    pub(super) fn pack_halves(&mut self, b: &mut Builder, low: Id, high: Id) -> Id {
        if !self.rounds_16_toward_zero() {
            return self.pack_halves_rne(b, low, high);
        }
        let u32_ = self.types.u32_;
        let lo = self.half_rtz_of_f32(b, low);
        let hi = self.half_rtz_of_f32(b, high);
        let sixteen = b.constant_u32(16);
        let hi = b.shift_left(u32_, hi, sixteen);
        b.bitwise_or(u32_, lo, hi)
    }

    /// Two singles as two halves of one `u32`, rounded to nearest even (`PackHalf2x16`).
    pub(super) fn pack_halves_rne(&mut self, b: &mut Builder, low: Id, high: Id) -> Id {
        let pair = b.composite_construct(self.types.f32_2, &[low, high]);
        self.glsl(b, self.types.u32_, Glsl::PackHalf2x16, &[pair])
    }

    /// A single rounded to a half in the low 16 bits of a `u32`.
    pub(super) fn half_of_f32(&mut self, b: &mut Builder, value: Id) -> Id {
        let zero = b.constant_f32(0.0);
        self.pack_halves(b, value, zero)
    }

    /// A single rounded toward zero to a half in the low 16 bits of a `u32`.
    fn half_rtz_of_f32(&mut self, b: &mut Builder, value: Id) -> Id {
        let (f32_, u32_, bool_) = (self.types.f32_, self.types.u32_, self.types.bool_);
        let zero = b.constant_f32(0.0);
        let h = self.pack_halves_rne(b, value, zero);
        let back = self.unpack_half(b, h);
        let abs_back = self.glsl(b, f32_, Glsl::FAbs, &[back]);
        let abs_val = self.glsl(b, f32_, Glsl::FAbs, &[value]);
        let overshot = b.ford_greater_than(bool_, abs_back, abs_val);
        let one = b.constant_u32(1);
        let stepped = b.isub(u32_, h, one);
        b.select(u32_, overshot, stepped, h)
    }

    /// A float result: the output modifier and clamp, rounded to a half and
    /// placed where the destination wants it.
    pub(super) fn finish_half_float(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
        value: Id,
    ) -> Result<Id, Error> {
        let modified = self.output_modifier(b, value, v)?;
        let field = self.half_of_f32(b, modified);
        self.finish_half_field(b, inst, v, dst, field)
    }

    /// A 16-bit result: the low half with the high one clear, or (`op_sel[3]`)
    /// the high half with the low one kept.
    pub(super) fn finish_half_field(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
        field: Id,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let mask = b.constant_u32(0xFFFF);
        let low = b.bitwise_and(u32_, field, mask);
        let out = if v.opsel & 8 != 0 && v.sdwa.is_none() {
            let sixteen = b.constant_u32(16);
            let placed = b.shift_left(u32_, low, sixteen);
            let old = inst.read(dst).and_then(|value| self.load_i32(b, value));
            match old {
                Some(old) => {
                    let old = b.bitcast(u32_, old);
                    let kept = b.bitwise_and(u32_, old, mask);
                    b.bitwise_or(u32_, placed, kept)
                }
                None => placed,
            }
        } else {
            low
        };
        Ok(b.bitcast(self.types.i32_, out))
    }

    /// A 16-bit result that preserves the unwritten half in both `op_sel[3]`
    /// positions (`v_interp_p2_f16`, RDNA2 ISA section 12.12).
    pub(super) fn finish_half_field_keep(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
        field: Id,
    ) -> Result<Id, Error> {
        if v.opsel & 8 != 0 && v.sdwa.is_none() {
            return self.finish_half_field(b, inst, v, dst, field);
        }
        let u32_ = self.types.u32_;
        let low_mask = b.constant_u32(0xFFFF);
        let low = b.bitwise_and(u32_, field, low_mask);
        let old = inst.read(dst).and_then(|value| self.load_i32(b, value));
        let out = match old {
            Some(old) => {
                let old = b.bitcast(u32_, old);
                let high_mask = b.constant_u32(0xFFFF_0000);
                let kept = b.bitwise_and(u32_, old, high_mask);
                b.bitwise_or(u32_, kept, low)
            }
            None => low,
        };
        Ok(b.bitcast(self.types.i32_, out))
    }

    /// The single-precision result of a half-precision arithmetic form, or
    /// `None` when `stem` is not one.
    fn half_float_op(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        _dst: Reg,
        stem: &str,
    ) -> Result<Option<Id>, Error> {
        let f32_ = self.types.f32_;
        let Some(op) = stem.strip_suffix("_f16") else {
            return Ok(None);
        };
        let unary = match op {
            "rcp" => Some(None),
            "sqrt" => Some(Some(Glsl::Sqrt)),
            "rsq" => Some(Some(Glsl::InverseSqrt)),
            "exp" => Some(Some(Glsl::Exp2)),
            "log" => Some(Some(Glsl::Log2)),
            "floor" => Some(Some(Glsl::Floor)),
            "ceil" => Some(Some(Glsl::Ceil)),
            "trunc" => Some(Some(Glsl::Trunc)),
            "rndne" => Some(Some(Glsl::RoundEven)),
            "fract" => Some(Some(Glsl::Fract)),
            "sin" | "cos" => Some(Some(if op == "sin" { Glsl::Sin } else { Glsl::Cos })),
            _ => None,
        };
        if let Some(which) = unary {
            let a = self.half_f32(b, inst, v, 0)?;
            return Ok(Some(match (op, which) {
                ("rcp", _) => {
                    let one = b.constant_f32(1.0);
                    b.fdiv(f32_, one, a)
                }
                ("sin" | "cos", Some(_)) => self.sin_cos_turns(b, a, op == "cos"),
                // Below 1.0 in half precision: f32 results from 1 - 2^-12 on
                // round to 1.0 there; the largest half below 1.0 is 1 - 2^-11.
                ("fract", _) => self.fract_below_one(b, a, 1.0 - 1.0 / 4096.0, 1.0 - 1.0 / 2048.0),
                (_, Some(which)) => self.glsl(b, f32_, which, &[a]),
                _ => return Err(unsupported(inst)),
            }));
        }
        Ok(Some(match op {
            "min3" | "max3" | "med3" => {
                let a = self.half_f32(b, inst, v, 0)?;
                let c = self.half_f32(b, inst, v, 1)?;
                let d = self.half_f32(b, inst, v, 2)?;
                self.three(b, &format!("v_{op}_f32"), a, c, d, true)
            }
            _ => return Ok(None),
        }))
    }

    /// A 16-bit field as a 32-bit number: zero or sign extended.
    pub(crate) fn widen16(&mut self, b: &mut Builder, field: Id, signed: bool) -> Id {
        if !signed {
            return field;
        }
        let bits = b.bitcast(self.types.i32_, field);
        let wide = self.sign_extend(b, bits, 16);
        b.bitcast(self.types.u32_, wide)
    }

    /// The 16-bit integer forms: the low 16 bits of the result.
    fn half_int_op(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        stem: &str,
    ) -> Result<Id, Error> {
        let signed = stem.ends_with("_i16");
        let mut operands = Vec::with_capacity(3);
        for at in 0..v.src.len().min(3) {
            let field = self.half_field(b, inst, v, at, self.opsel(v, at));
            operands.push(self.widen16(b, field, signed));
        }
        let op = stem
            .trim_end_matches("_u16")
            .trim_end_matches("_i16")
            .trim_end_matches("_b16");
        self.int16(b, inst, op, signed, &operands)
    }

    /// `op` on 16-bit operands already widened to 32 bits: the result's low
    /// 16 bits are the answer, the rest is whatever the arithmetic left.
    pub(crate) fn int16(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        op: &str,
        signed: bool,
        x: &[Id],
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let operand = |at: usize| x.get(at).copied().ok_or_else(|| unsupported(inst));
        Ok(match op {
            "add_nc" | "add" => b.iadd(u32_, operand(0)?, operand(1)?),
            "sub_nc" | "sub" => b.isub(u32_, operand(0)?, operand(1)?),
            "mul_lo" => b.imul(u32_, operand(0)?, operand(1)?),
            "max" | "min" => {
                let (a, c) = (operand(0)?, operand(1)?);
                let less = if signed {
                    b.slt(bool_, a, c)
                } else {
                    b.ult(bool_, a, c)
                };
                if op == "min" {
                    b.select(u32_, less, a, c)
                } else {
                    b.select(u32_, less, c, a)
                }
            }
            // The shifts take the amount first and the value second, and the
            // amount is the low four bits.
            "lshlrev" | "lshrrev" | "ashrrev" => {
                let mask = b.constant_u32(15);
                let amount = b.bitwise_and(u32_, operand(0)?, mask);
                let value = operand(1)?;
                match op {
                    "lshlrev" => b.shift_left(u32_, value, amount),
                    "lshrrev" => b.shift_right_logical(u32_, value, amount),
                    _ => {
                        // The value's signed 16 bits, shifted with the sign.
                        let wide = self.widen16(b, value, true);
                        b.shift_right_arithmetic(u32_, wide, amount)
                    }
                }
            }
            "mad" => {
                let product = b.imul(u32_, operand(0)?, operand(1)?);
                b.iadd(u32_, product, operand(2)?)
            }
            "med3" | "min3" | "max3" => {
                let name = if signed {
                    format!("v_{op}_i32")
                } else {
                    format!("v_{op}_u32")
                };
                let a = b.bitcast(i32_, operand(0)?);
                let c = b.bitcast(i32_, operand(1)?);
                let d = b.bitcast(i32_, operand(2)?);
                let picked = self.three(b, &name, a, c, d, false);
                b.bitcast(u32_, picked)
            }
            _ => return Err(unsupported(inst)),
        })
    }
}
