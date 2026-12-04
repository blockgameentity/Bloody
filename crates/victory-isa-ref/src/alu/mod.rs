//! The instruction semantics.
//!
//! Written from the AMD ISA manual, one instruction at a time. Nothing here
//! calls, borrows or imitates `victory-spirv-emit`: this is the independent
//! side of the comparison, and a shared helper would make the comparison
//! vacuous.

mod packed;
mod scalar;
mod vector;

use crate::op::{Dest, Op};
use crate::run::{Field, Operands, Outputs};

/// Evaluate one instruction over a field position and report its outputs.
pub(crate) fn eval(op: Op, operands: &Operands, field: Field) -> Outputs {
    let mut out = Outputs::default();
    // The packed 16-bit forms read two 16-bit lanes of one register, so they
    // do not go through the per-word vector path at all.
    if packed::OPS.contains(&op) {
        packed::eval(op, operands, field, &mut out);
        return out;
    }
    match op.info().dest {
        Dest::Sgpr | Dest::Scc => scalar::eval(op, operands, field, &mut out),
        Dest::Vgpr | Dest::Vcc | Dest::Exec => vector::eval(op, operands, field, &mut out),
    }
    out
}
