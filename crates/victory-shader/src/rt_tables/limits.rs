//! The two ways a walk misses a hit other than its stack, its commit: accepted as the
//! console's approximations and listed per site, so a later hit/miss difference against the
//! query can be traced to them. A query has neither.

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program};

/// One limit of a walk, at its compare's offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limit {
    /// Above 256 stacked entries the walk jumps over the push: the subtree is dropped.
    Depth(usize),
    /// The pass counter against 65535: a lane past it leaves the walk.
    Passes(usize),
}

/// Whether `inst` compares a pass counter with its budget.
pub(super) fn is_passes(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Sop { imm, .. } => inst.name().starts_with("s_cmpk_") && matches!(imm, Some(65534 | 65535)),
        Fields::Valu(v) => {
            inst.name().starts_with("v_cmp") && v.src.contains(&Operand::Literal(0xFFFF))
        }
        _ => false,
    }
}

fn is_depth(inst: &Inst) -> bool {
    matches!(&inst.fields, Fields::Sop { imm: Some(256), .. } if inst.name() == "s_cmpk_gt_i32")
}

/// The limits in the walk `w`, in the order of their offsets.
pub(super) fn found(p: &Program, w: &[bool]) -> Vec<Limit> {
    let insts = p.blocks.iter().zip(w).filter(|(_, x)| **x).flat_map(|(b, _)| &b.insts);
    let mut found: Vec<(usize, Limit)> = insts
        .filter_map(|i| {
            let at = i.machine.offset;
            if is_depth(i) {
                Some((at, Limit::Depth(at)))
            } else {
                is_passes(i).then_some((at, Limit::Passes(at)))
            }
        })
        .collect();
    found.sort_by_key(|x| x.0);
    found.dedup();
    found.into_iter().map(|x| x.1).collect()
}
