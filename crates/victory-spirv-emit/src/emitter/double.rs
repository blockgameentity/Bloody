//! Double precision: the `_f64` vector instructions.
//!
//! A double is two consecutive VGPRs (or SGPRs), low dword first. The register
//! file is dwords, so a double operand is made from its two (`OpUConvert`,
//! shift, `OpBitcast`) and a result is split back into two, the high dword
//! stored here and the low one returned for the caller's store. The module
//! declares `Float64` the first time one is used, so a shader with no double
//! needs a device with none.

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;
use victory_spirv::ops::Capability;

use super::operands::register_of;
use super::trans::Glsl;
use super::{Emitter, unsupported};
use crate::Error;

/// Whether `name` is a double-precision instruction this module does.
pub(crate) fn is_double(name: &str) -> bool {
    name.starts_with("v_")
        && (name.ends_with("_f64") || name.contains("_f64_") || name.ends_with("_f64_f32"))
}

/// An inline float constant as a double (operand codes 240-248).
fn inline_double(code: u8) -> Option<f64> {
    Some(match code {
        240 => 0.5,
        241 => -0.5,
        242 => 1.0,
        243 => -1.0,
        244 => 2.0,
        245 => -2.0,
        246 => 4.0,
        247 => -4.0,
        248 => 0.159_154_943_091_895_35,
        _ => return None,
    })
}

impl<'a> Emitter<'a> {
    fn f64_type(&mut self, b: &mut Builder) -> Id {
        if !self.float64 {
            b.capability(Capability::Float64);
            self.float64 = true;
        }
        b.float(64)
    }

    /// The double source `at` names, through its negate and absolute value.
    fn double_of(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        at: usize,
    ) -> Result<Id, Error> {
        let f64_ = self.f64_type(b);
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let operand = v.src[at];
        let value = match operand {
            Operand::Const(code) if inline_double(code).is_some() => {
                b.constant_f64(inline_double(code).unwrap_or(0.0))
            }
            // A literal is the *high* dword of the double.
            Operand::Literal(high) => b.constant_f64(f64::from_bits(u64::from(high) << 32)),
            Operand::Vector { .. } | Operand::Scalar { .. } => {
                let low = register_of(operand);
                let high = match low {
                    Reg::V(r) => Reg::V(r.wrapping_add(1)),
                    Reg::S(r) => Reg::S(r.wrapping_add(1)),
                    other => other,
                };
                let mut dword = |this: &mut Self, b: &mut Builder, reg: Reg| match inst
                    .read(reg)
                    .and_then(|value| this.load_i32(b, value))
                {
                    Some(bits) => b.bitcast(u32_, bits),
                    None => b.constant_u32(0),
                };
                let low = dword(self, b, low);
                let high = dword(self, b, high);
                let low = b.uconvert(u64_, low);
                let high = b.uconvert(u64_, high);
                let thirty_two = b.constant_u64(32);
                let high = b.shift_left(u64_, high, thirty_two);
                let both = b.bitwise_or(u64_, low, high);
                b.bitcast(f64_, both)
            }
            _ => return Err(unsupported(inst)),
        };
        let mut out = value;
        if v.abs >> at & 1 != 0 {
            out = self.glsl(b, f64_, Glsl::FAbs, &[out]);
        }
        if v.neg >> at & 1 != 0 {
            out = b.fnegate(f64_, out);
        }
        Ok(out)
    }

    /// Stores a double into the register pair at `dst`, the high dword here
    /// and the low one returned.
    fn double_result(&mut self, b: &mut Builder, dst: Reg, value: Id) -> Id {
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let u64_ = b.int(64, false);
        let bits = b.bitcast(u64_, value);
        let low = b.uconvert(u32_, bits);
        let thirty_two = b.constant_u64(32);
        let shifted = b.shift_right_logical(u64_, bits, thirty_two);
        let high = b.uconvert(u32_, shifted);
        let next = match dst {
            Reg::V(r) => Reg::V(r.wrapping_add(1)),
            Reg::S(r) => Reg::S(r.wrapping_add(1)),
            other => other,
        };
        let high = b.bitcast(i32_, high);
        self.store_i32(b, next, high);
        b.bitcast(i32_, low)
    }

    /// One double-precision instruction: the dword the destination's low
    /// register receives (or a single / integer result, for the conversions
    /// out of a double).
    pub(crate) fn double(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
    ) -> Result<Id, Error> {
        let name = inst.name();
        let f64_ = self.f64_type(b);
        let (f32_, bool_) = (self.types.f32_, self.types.bool_);
        let stem = name.strip_prefix("v_").unwrap_or(name);
        let result = match stem {
            "add_f64" | "mul_f64" | "min_f64" | "max_f64" => {
                let a = self.double_of(b, inst, v, 0)?;
                let c = self.double_of(b, inst, v, 1)?;
                match stem {
                    "add_f64" => b.fadd(f64_, a, c),
                    "mul_f64" => b.fmul(f64_, a, c),
                    "min_f64" => self.glsl(b, f64_, Glsl::NMin, &[a, c]),
                    _ => self.glsl(b, f64_, Glsl::NMax, &[a, c]),
                }
            }
            "fma_f64" => {
                let a = self.double_of(b, inst, v, 0)?;
                let c = self.double_of(b, inst, v, 1)?;
                let d = self.double_of(b, inst, v, 2)?;
                self.glsl(b, f64_, Glsl::Fma, &[a, c, d])
            }
            "rcp_f64" => {
                let a = self.double_of(b, inst, v, 0)?;
                let one = b.constant_f64(1.0);
                b.fdiv(f64_, one, a)
            }
            "sqrt_f64" | "rsq_f64" | "floor_f64" | "ceil_f64" | "trunc_f64" | "rndne_f64" => {
                let a = self.double_of(b, inst, v, 0)?;
                match stem {
                    "sqrt_f64" => self.glsl(b, f64_, Glsl::Sqrt, &[a]),
                    "rsq_f64" => self.glsl(b, f64_, Glsl::InverseSqrt, &[a]),
                    "floor_f64" => self.glsl(b, f64_, Glsl::Floor, &[a]),
                    "ceil_f64" => self.glsl(b, f64_, Glsl::Ceil, &[a]),
                    "trunc_f64" => self.glsl(b, f64_, Glsl::Trunc, &[a]),
                    _ => self.glsl(b, f64_, Glsl::RoundEven, &[a]),
                }
            }
            // Out of a double: a single or an integer in one register.
            "cvt_f32_f64" => {
                let a = self.double_of(b, inst, v, 0)?;
                let single = b.fconvert(f32_, a);
                return self.output_modifier(b, single, v);
            }
            "cvt_i32_f64" => {
                let a = self.double_of(b, inst, v, 0)?;
                let zero = b.constant_f64(0.0);
                let is_num = b.ford_equal(bool_, a, a);
                let safe = b.select(f64_, is_num, a, zero);
                let min_v = b.constant_f64(-2_147_483_648.0);
                let max_v = b.constant_f64(2_147_483_647.0);
                let lo = self.glsl(b, f64_, Glsl::NMax, &[safe, min_v]);
                let clamped = self.glsl(b, f64_, Glsl::NMin, &[lo, max_v]);
                return Ok(b.convert_f_to_s(self.types.i32_, clamped));
            }
            "cvt_u32_f64" => {
                let a = self.double_of(b, inst, v, 0)?;
                let zero = b.constant_f64(0.0);
                let max_v = b.constant_f64(4_294_967_295.0);
                let lo = self.glsl(b, f64_, Glsl::NMax, &[a, zero]);
                let clamped = self.glsl(b, f64_, Glsl::NMin, &[lo, max_v]);
                let number = b.convert_f_to_u(self.types.u32_, clamped);
                return Ok(b.bitcast(self.types.i32_, number));
            }
            // Into a double.
            "cvt_f64_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
                b.fconvert(f64_, a)
            }
            "cvt_f64_i32" => {
                let bits = self.src_bits(b, inst, v, 0);
                b.convert_s_to_f(f64_, bits)
            }
            "cvt_f64_u32" => {
                let bits = self.src_bits(b, inst, v, 0);
                let bits = b.bitcast(self.types.u32_, bits);
                b.convert_u_to_f(f64_, bits)
            }
            _ => {
                let _ = bool_;
                return Err(unsupported(inst));
            }
        };
        Ok(self.double_result(b, dst, result))
    }
}
