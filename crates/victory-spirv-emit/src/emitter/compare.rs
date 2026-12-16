//! Comparisons: `v_cmp_*` / `v_cmpx_*` and the families they share.
//!
//! A compare writes a lane mask, so its result is a per-lane boolean that the
//! vector arms turn into a dword (1 or 0) and `v_cmpx_` writes into EXEC. The
//! float forms are the *ordered* and *unordered* predicates of SPIR-V, which
//! is why each `n`-prefixed console form maps to a `FUnord*` one: a NaN
//! operand makes an ordered predicate false and an unordered one true, and a
//! shader that picks the wrong family draws the wrong pixels with no error
//! anywhere.

use victory_shader::gfx10::Valu;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// A compare's per-lane condition.
    pub(crate) fn compare(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        name: &str,
        v: &Valu,
    ) -> Result<Id, Error> {
        let bool_ = self.types.bool_;
        // `v_cmpx_*` is a compare that only narrows EXEC: its dword is the
        // per-lane condition either way, which is what `v_cmp_*` writes to
        // VCC, so the two forms share an arm.
        let plain = name.replace("v_cmpx_", "v_cmp_");
        let name = plain.as_str();
        // The half and 16-bit forms compare the widened operands exactly as the
        // 32-bit forms do, so they take the 32-bit form's name.
        let half = name.ends_with("_f16");
        let short = name.ends_with("_u16") || name.ends_with("_i16");
        if half && name.contains("_class_") {
            return Err(unsupported(inst));
        }
        let wide = name
            .replace("_f16", "_f32")
            .replace("_u16", "_u32")
            .replace("_i16", "_i32");
        let name = wide.as_str();
        let float = name.contains("_f32");
        if float {
            let (a, c) = if half {
                (self.half_f32(b, inst, v, 0)?, self.half_f32(b, inst, v, 1)?)
            } else {
                (
                    self.float_of(b, inst, v.src[0], Some(&v), 0)?,
                    self.float_of(b, inst, v.src[1], Some(&v), 1)?,
                )
            };
            let condition = match name {
                "v_cmp_eq_f32" => b.ford_equal(bool_, a, c),
                "v_cmp_lt_f32" => b.ford_less_than(bool_, a, c),
                "v_cmp_le_f32" => b.ford_less_than_equal(bool_, a, c),
                "v_cmp_gt_f32" => b.ford_greater_than(bool_, a, c),
                "v_cmp_ge_f32" => b.ford_greater_than_equal(bool_, a, c),
                "v_cmp_lg_f32" => b.ford_not_equal(bool_, a, c),
                // The `n` forms are the negations, so true when unordered.
                "v_cmp_neq_f32" => b.funord_not_equal(bool_, a, c),
                "v_cmp_nlg_f32" => b.funord_equal(bool_, a, c),
                "v_cmp_nlt_f32" => b.funord_greater_than_equal(bool_, a, c),
                "v_cmp_nle_f32" => b.funord_greater_than(bool_, a, c),
                "v_cmp_ngt_f32" => b.funord_less_than_equal(bool_, a, c),
                "v_cmp_nge_f32" => b.funord_less_than(bool_, a, c),
                "v_cmp_o_f32" | "v_cmp_u_f32" => {
                    let a_nan = b.isnan(bool_, a);
                    let c_nan = b.isnan(bool_, c);
                    let either = b.logical_or(bool_, a_nan, c_nan);
                    if name == "v_cmp_u_f32" {
                        either
                    } else {
                        b.logical_not(bool_, either)
                    }
                }
                "v_cmp_f_f32" => b.constant_bool(false),
                "v_cmp_tru_f32" | "v_cmp_t_f32" => b.constant_bool(true),
                "v_cmp_class_f32" => return self.compare_class(b, inst, &v),
                _other => return Err(unsupported(inst)),
            };
            return Ok(condition);
        }
        if name.ends_with("_u64") || name.ends_with("_i64") {
            return self.compare_64(b, inst, &v, name);
        }
        let (a, c) = if short {
            let signed = name.ends_with("_i32");
            let first = self.half_field(b, inst, v, 0, v.opsel & 1 != 0);
            let second = self.half_field(b, inst, v, 1, v.opsel >> 1 & 1 != 0);
            let a = self.widen16(b, first, signed);
            let c = self.widen16(b, second, signed);
            (b.bitcast(self.types.i32_, a), b.bitcast(self.types.i32_, c))
        } else {
            (self.src_bits(b, inst, v, 0), self.src_bits(b, inst, v, 1))
        };
        let condition = match name {
            "v_cmp_eq_i32" | "v_cmp_eq_u32" => b.iequal(bool_, a, c),
            "v_cmp_ne_i32" | "v_cmp_ne_u32" | "v_cmp_lg_i32" | "v_cmp_lg_u32" => {
                b.inotequal(bool_, a, c)
            }
            "v_cmp_lt_i32" => b.slt(bool_, a, c),
            "v_cmp_gt_i32" => b.sgt(bool_, a, c),
            "v_cmp_le_i32" => b.sle(bool_, a, c),
            "v_cmp_ge_i32" => b.sge(bool_, a, c),
            "v_cmp_lt_u32" => b.ult(bool_, a, c),
            "v_cmp_gt_u32" => b.ugt(bool_, a, c),
            "v_cmp_le_u32" => b.ule(bool_, a, c),
            "v_cmp_ge_u32" => b.uge(bool_, a, c),
            "v_cmp_f_i32" | "v_cmp_f_u32" => b.constant_bool(false),
            "v_cmp_t_i32" | "v_cmp_t_u32" | "v_cmp_tru_i32" | "v_cmp_tru_u32" => {
                b.constant_bool(true)
            }
            _other => return Err(unsupported(inst)),
        };
        Ok(condition)
    }
}

impl<'a> Emitter<'a> {
    /// `v_cmp_*_u64`: two dwords against two dwords, unsigned.
    ///
    /// The comparison is lexicographic — the high halves decide unless they
    /// are equal — because that is what a 64-bit unsigned compare is. `f` and
    /// `t` are the always-false and always-true forms, and `ne` / `lg` the
    /// negation of `eq`.
    fn compare_64(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        name: &str,
    ) -> Result<Id, Error> {
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        if name.contains("_f_") {
            return Ok(b.constant_bool(false));
        }
        if name.contains("_t_") || name.contains("_tru_") {
            return Ok(b.constant_bool(true));
        }
        let signed = name.ends_with("_i64");
        let low_a = self.src_bits(b, inst, v, 0);
        let low_c = self.src_bits(b, inst, v, 1);
        let high_a_i = self.high_dword(b, inst, v.src[0]);
        let high_c_i = self.high_dword(b, inst, v.src[1]);
        let low_a = b.bitcast(u32_, low_a);
        let low_c = b.bitcast(u32_, low_c);
        let high_a = b.bitcast(u32_, high_a_i);
        let high_c = b.bitcast(u32_, high_c_i);
        let same_high = b.iequal(bool_, high_a, high_c);
        let (above, below) = if signed {
            (
                b.sgt(bool_, high_a_i, high_c_i),
                b.slt(bool_, high_a_i, high_c_i),
            )
        } else {
            (b.ugt(bool_, high_a, high_c), b.ult(bool_, high_a, high_c))
        };
        let low_above = b.ugt(bool_, low_a, low_c);
        let low_below = b.ult(bool_, low_a, low_c);
        let low_same = b.iequal(bool_, low_a, low_c);
        let same_and_below = b.logical_and(bool_, same_high, low_below);
        let less = b.logical_or(bool_, below, same_and_below);
        let same_and_above = b.logical_and(bool_, same_high, low_above);
        let greater = b.logical_or(bool_, above, same_and_above);
        let equal = b.logical_and(bool_, same_high, low_same);
        Ok(match name.get(6..8) {
            Some("eq") => equal,
            Some("ne") | Some("lg") => b.logical_not(bool_, equal),
            Some("lt") => less,
            Some("le") => b.logical_not(bool_, greater),
            Some("gt") => greater,
            Some("ge") => b.logical_not(bool_, less),
            _ => return Err(unsupported(inst)),
        })
    }

    /// The second dword of the pair an operand names, read as `i32`.
    ///
    /// Inline negative integer constants (`-1..=-16`, codes `193..=208`) sign-
    /// extend to `-1` in the high dword; all other inline constants and 32-bit
    /// literals zero-extend to `0`. (Falling through `register_of` mapped them
    /// to `Reg::S(125)`, whose `+ 1` was `Reg::S(126) == EXEC`!)
    pub(crate) fn high_dword(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        operand: victory_shader::gfx10::Operand,
    ) -> Id {
        use victory_shader::gfx10::Operand;
        match operand {
            Operand::Const(193..=208) => return b.constant_i32(-1),
            Operand::Const(_) | Operand::Literal(_) => return b.constant_i32(0),
            _ => {}
        }
        let reg = super::operands::register_of(operand);
        let next = match reg {
            Reg::V(code) => Reg::V(code.wrapping_add(1)),
            Reg::S(code) => Reg::S(code.wrapping_add(1)),
            other => other,
        };
        if let Some(word) = self.mask_word_of(next) {
            return word;
        }
        match inst.read(next).and_then(|v| self.load_i32(b, v)) {
            Some(id) => id,
            None => b.constant_i32(0),
        }
    }
}

/// Whether an instruction name is a compare.
pub(crate) fn is_compare(name: &str) -> bool {
    name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")
}

impl<'a> Emitter<'a> {
    /// `s_cmpk_*` (SOPK): register `a` against the 16-bit immediate, sign
    /// extended for the `_i32` forms and zero extended for `_u32`. The
    /// caller stores the result in SCC.
    pub(crate) fn compare_k(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        name: &str,
        a: Id,
        imm: Option<u16>,
    ) -> Result<Id, Error> {
        let signed = name.ends_with("_i32");
        let raw = imm.unwrap_or(0);
        let value = if signed {
            i32::from(raw as i16)
        } else {
            i32::from(raw)
        };
        let c = b.constant_i32(value);
        let bool_ = self.types.bool_;
        let condition = match (&name["s_cmpk_".len()..name.len() - 4], signed) {
            ("eq", _) => b.iequal(bool_, a, c),
            ("lg", _) => b.inotequal(bool_, a, c),
            ("gt", true) => b.sgt(bool_, a, c),
            ("ge", true) => b.sge(bool_, a, c),
            ("lt", true) => b.slt(bool_, a, c),
            ("le", true) => b.sle(bool_, a, c),
            ("gt", false) => b.ugt(bool_, a, c),
            ("ge", false) => b.uge(bool_, a, c),
            ("lt", false) => b.ult(bool_, a, c),
            ("le", false) => b.ule(bool_, a, c),
            _ => return Err(unsupported(inst)),
        };
        Ok(self.bool_value(b, condition))
    }
}
