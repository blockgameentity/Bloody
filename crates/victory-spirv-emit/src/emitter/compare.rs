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
use victory_shader::ir::Inst;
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
        let float = name.contains("_f32");
        if float {
            let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
            let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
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
                other => return Err(unsupported(inst)),
            };
            return Ok(condition);
        }
        let a = self.bits_of(b, inst, v.src[0]);
        let c = self.bits_of(b, inst, v.src[1]);
        let condition = match name {
            "v_cmp_eq_i32" | "v_cmp_eq_u32" => b.iequal(bool_, a, c),
            "v_cmp_ne_i32" | "v_cmp_ne_u32" => b.inotequal(bool_, a, c),
            "v_cmp_lt_i32" => b.slt(bool_, a, c),
            "v_cmp_gt_i32" => b.sgt(bool_, a, c),
            "v_cmp_le_i32" => b.sle(bool_, a, c),
            "v_cmp_ge_i32" => b.sge(bool_, a, c),
            "v_cmp_lt_u32" => b.ult(bool_, a, c),
            "v_cmp_gt_u32" => b.ugt(bool_, a, c),
            "v_cmp_le_u32" => b.ule(bool_, a, c),
            "v_cmp_ge_u32" => b.uge(bool_, a, c),
            other => return Err(unsupported(inst)),
        };
        Ok(condition)
    }
}

/// Whether an instruction name is a compare.
pub(crate) fn is_compare(name: &str) -> bool {
    name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")
}
