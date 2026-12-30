//! Shape matching and operand rewriting helpers for [`super::tail_merge`].

use victory_spirv::det::HashMap;
use victory_spirv::ops::Op;

use super::super::ir::{
    Block, Cfg, FuncIr, OP_BRANCH, OP_BRANCH_COND, OP_EXT_INST, OP_FNEGATE, OP_FORD_EQ,
    OP_LOGICAL_OR, OP_PHI, OP_SELECT, OP_SELECTION_MERGE, OP_STORE, def_id, inst_op,
};

pub(super) fn or_contains(id: u32, target: u32, defs: &HashMap<u32, Vec<u32>>, depth: u32) -> bool {
    if id == target {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some(inst) = defs.get(&id) else {
        return false;
    };
    if inst_op(inst) == OP_LOGICAL_OR && inst.len() == 5 {
        or_contains(inst[3], target, defs, depth - 1)
            || or_contains(inst[4], target, defs, depth - 1)
    } else {
        false
    }
}

pub(super) fn is_pure_prefix_movable(op: u32) -> bool {
    matches!(op, OP_FORD_EQ | OP_SELECT | OP_FNEGATE)
}

/// Returns id-operand pairs if `a` and `b` share identical opcode, result type,
/// and non-ID literals.
pub(super) fn inst_shape_pairs(a: &[u32], b: &[u32]) -> Option<Vec<(u32, u32)>> {
    let oa = inst_op(a);
    if oa != inst_op(b) || a.len() != b.len() {
        return None;
    }
    if matches!(oa, OP_SELECTION_MERGE | OP_BRANCH | OP_BRANCH_COND | OP_PHI) {
        return None;
    }
    if oa == OP_STORE {
        return (a.len() >= 3 && a[1] == b[1]).then(|| vec![(a[2], b[2])]);
    }
    if oa == OP_EXT_INST {
        return (a.len() >= 5 && a[1] == b[1] && a[3] == b[3] && a[4] == b[4])
            .then(|| a[5..].iter().copied().zip(b[5..].iter().copied()).collect());
    }
    if oa == Op::CompositeExtract as u32 {
        return (a.len() >= 5 && a[1] == b[1] && a[4..] == b[4..]).then(|| vec![(a[3], b[3])]);
    }
    if def_id(a).is_some() {
        return (a.len() >= 3 && a[1] == b[1])
            .then(|| a[3..].iter().copied().zip(b[3..].iter().copied()).collect());
    }
    None
}

pub(super) fn is_unreachable_merge(b: &Block, cfg: &Cfg, bi: usize) -> bool {
    cfg.preds[bi].is_empty()
        && b.insts.len() == 1
        && inst_op(&b.insts[0]) == Op::Unreachable as u32
}

pub(super) type InnerMatch = (Vec<Vec<u32>>, Vec<usize>, Vec<(u32, u32)>);

/// Matches two single-block inner bodies (allowing pure movable instructions
/// `FOrdEqual | Select | FNegate` anywhere in `inner_a` to hoist into `arm_e`
/// before matching the remaining instructions 1-to-1 with `inner_b`).
/// Returns `(movable_insts_a, moved_body_indices, input_pairs)`.
pub(super) fn match_inner_block(
    inner_a: &[Vec<u32>],
    inner_b: &[Vec<u32>],
    a_to_b: &HashMap<u32, u32>,
) -> Option<InnerMatch> {
    if inner_a.is_empty() || inner_b.is_empty() {
        return None;
    }
    let body_a = &inner_a[..inner_a.len() - 1];
    let body_b = &inner_b[..inner_b.len() - 1];
    if body_a.len() < body_b.len() {
        return None;
    }
    let mut local_a_to_b = a_to_b.clone();
    let mut input_pairs = Vec::new();
    let mut movable = Vec::new();
    let mut moved_idxs = Vec::new();
    let mut bi = 0usize;
    for (ai, ia) in body_a.iter().enumerate() {
        if bi < body_b.len()
            && let Some(op_pairs) = inst_shape_pairs(ia, &body_b[bi])
        {
            let mut ok = true;
            let mut local_inputs = Vec::new();
            for (ua, ub) in op_pairs {
                if let Some(&mapped_b) = local_a_to_b.get(&ua) {
                    if mapped_b != ub {
                        ok = false;
                        break;
                    }
                } else {
                    local_inputs.push((ua, ub));
                }
            }
            if ok {
                input_pairs.extend(local_inputs);
                if let (Some(da), Some(db)) = (def_id(ia), def_id(&body_b[bi])) {
                    local_a_to_b.insert(da, db);
                }
                bi += 1;
                continue;
            }
        }
        if is_pure_prefix_movable(inst_op(ia)) {
            movable.push(ia.clone());
            moved_idxs.push(ai);
        } else {
            return None;
        }
    }
    if bi != body_b.len() {
        return None;
    }
    Some((movable, moved_idxs, input_pairs))
}

pub(super) fn find_block_by_label(f: &FuncIr, lbl: u32) -> Option<usize> {
    f.blocks.iter().position(|b| b.label == lbl)
}

pub(super) fn rewrite_inst_operands(
    ni: &mut [u32],
    op: u32,
    pairs: &[(u32, u32)],
    pair_to_phi: &HashMap<(u32, u32), u32>,
) {
    if op == OP_STORE {
        if ni.len() >= 3
            && let Some(&p) = pairs.first()
            && let Some(&pid) = pair_to_phi.get(&p)
        {
            ni[2] = pid;
        }
        return;
    }
    let start = if op == OP_EXT_INST { 5 } else { 3 };
    for (idx, &p) in pairs.iter().enumerate() {
        if start + idx < ni.len()
            && let Some(&pid) = pair_to_phi.get(&p)
        {
            ni[start + idx] = pid;
        }
    }
}
