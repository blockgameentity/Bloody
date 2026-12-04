//! The instruction semantics.
//!
//! Written from the AMD ISA manual, one instruction at a time. Nothing here
//! calls, borrows or imitates `victory-spirv-emit`: this is the independent
//! side of the comparison, and a shared helper would make the comparison
//! vacuous.

mod scalar;
mod vector;

use crate::op::{Dest, Op};
use crate::run::{Field, Operands, Outputs};

/// Evaluate one instruction over a field position and report its outputs.
pub(crate) fn eval(op: Op, operands: &Operands, field: Field) -> Outputs {
    let mut out = Outputs::default();
    match op.info().dest {
        Dest::Sgpr | Dest::Scc => scalar::eval(op, operands, field, &mut out),
        Dest::Vgpr | Dest::Vcc | Dest::Exec => vector::eval(op, operands, field, &mut out),
    }
    out
}
