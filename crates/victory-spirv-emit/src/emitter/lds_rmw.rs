//! The LDS read-modify-write instructions, and how each one combines.
//!
//! Every `ds_<op>_u32`, `ds_<op>_b32` and `ds_<op>_f32` (and the `_rtn_`
//! forms, which also read the old value) is one load, one operation and one
//! store. The operation is the only thing that differs, so it is named once
//! and the two families share it.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use crate::Error;

/// What a read-modify-write does with the value it read and the value the
/// lane supplies.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Combine {
    Add,
    Sub,
    Rsub,
    Inc,
    Dec,
    MinS,
    MaxS,
    MinU,
    MaxU,
    MinF,
    MaxF,
    And,
    Or,
    Xor,
    MskOr,
}

/// The operation a name performs, and whether it reads the old value back.
///
/// The mnemonic is `ds_<op>[_rtn]_<type>`, so the type suffix and the `_rtn`
/// infix come off first and what is left names the operation. `inc`/`dec` are
/// `+1`/`-1` on the old value alone. The `src2` forms take their operand from
/// a different encoding and are not listed.
pub(crate) fn ds_rmw(name: &str) -> Option<(Combine, bool)> {
    let rest = name.strip_prefix("ds_")?;
    let stem = rest
        .strip_suffix("_u32")
        .or_else(|| rest.strip_suffix("_b32"))
        .or_else(|| rest.strip_suffix("_i32"))
        .or_else(|| rest.strip_suffix("_f32"))?;
    let (stem, rtn) = match stem.strip_suffix("_rtn") {
        Some(stem) => (stem, true),
        None => (stem, false),
    };
    Some((
        match stem {
            "add" => Combine::Add,
            "sub" => Combine::Sub,
            "rsub" => Combine::Rsub,
            "inc" => Combine::Inc,
            "dec" => Combine::Dec,
            "min_i" => Combine::MinS,
            "max_i" => Combine::MaxS,
            "min_u" => Combine::MinU,
            "max_u" => Combine::MaxU,
            "min_f" => Combine::MinF,
            "max_f" => Combine::MaxF,
            "and" => Combine::And,
            "or" => Combine::Or,
            "xor" => Combine::Xor,
            "mskor" => Combine::MskOr,
            _ => return None,
        },
        rtn,
    ))
}

impl Emitter<'_> {
    /// `old` combined with `value`, at the type the operation works in.
    ///
    /// Every arm keeps its comparison in a local: each `Builder` method
    /// borrows the module mutably, so `b.select(t, b.ult(..), a, c)` does not
    /// compile.
    pub(crate) fn ds_combine(
        &mut self,
        b: &mut Builder,
        operation: Combine,
        old: Id,
        value: Id,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let f32_ = self.types.f32_;
        let bool_ = self.types.bool_;
        Ok(match operation {
            Combine::Add => b.iadd(u32_, old, value),
            Combine::Sub => b.isub(u32_, old, value),
            Combine::Rsub => b.isub(u32_, value, old),
            Combine::Inc => {
                let one = b.constant_u32(1);
                b.iadd(u32_, old, one)
            }
            Combine::Dec => {
                let one = b.constant_u32(1);
                b.isub(u32_, old, one)
            }
            Combine::MinS | Combine::MaxS => {
                let a = b.bitcast(i32_, old);
                let c = b.bitcast(i32_, value);
                let less = b.slt(bool_, a, c);
                let condition = if operation == Combine::MinS {
                    less
                } else {
                    b.logical_not(bool_, less)
                };
                let picked = b.select(i32_, condition, a, c);
                b.bitcast(u32_, picked)
            }
            Combine::MinU => {
                let condition = b.ult(bool_, old, value);
                b.select(u32_, condition, old, value)
            }
            Combine::MaxU => {
                let condition = b.ugt(bool_, old, value);
                b.select(u32_, condition, old, value)
            }
            Combine::MinF | Combine::MaxF => {
                let a = b.bitcast(f32_, old);
                let c = b.bitcast(f32_, value);
                // Ordered, so a NaN operand keeps the value already stored,
                // which is what the console's min/max do.
                let condition = if operation == Combine::MinF {
                    b.ford_less_than(bool_, a, c)
                } else {
                    b.ford_greater_than(bool_, a, c)
                };
                let picked = b.select(f32_, condition, a, c);
                b.bitcast(u32_, picked)
            }
            Combine::And => b.bitwise_and(u32_, old, value),
            Combine::Or => b.bitwise_or(u32_, old, value),
            Combine::Xor => b.bitwise_xor(u32_, old, value),
            // `ds_mskor_b32`: the reference is the data operand's low dword
            // and the new value its high one, so the mask is the high half.
            Combine::MskOr => b.bitwise_or(u32_, old, value),
        })
    }
}
