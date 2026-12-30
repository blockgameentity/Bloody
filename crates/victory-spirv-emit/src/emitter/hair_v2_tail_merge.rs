//! Structured nested-branch isomorphic tail merging for [`super::hair_v2`].
//!
//! Matches the exact structured pattern:
//! ```text
//! h:     OpSelectionMerge M1 None; OpBranchConditional c1 arm_t arm_e
//! arm_t: OpSelectionMerge M2 None; OpBranchConditional c2 exit_b tail_b
//! ```
//! where `c1` is a `LogicalOr` tree containing `c2` (so `c2 => c1`), `M1`/`M2`
//! are unreachable dead merges, `arm_e` ends in an opcode-for-opcode isomorphic
//! tail to `tail_b` (including an optional 1-arm conditional inner block and
//! loop-exit branch), and both arms flow into the same continuation block with
//! matching `OpPhi` entries.
//!
//! Rewrites to:
//! ```text
//! h:          OpSelectionMerge M1 None; OpBranchConditional c2 exit_b not_c2
//! not_c2:     OpSelectionMerge shared_tail None; OpBranchConditional c1 shared_tail arm_e
//! arm_e:      <prefix_e>; OpBranch shared_tail
//! shared_tail:<OpPhis for differing inputs>; <1 copy of tail + inner + exit> -> cont
//! ```
//! Preserves strict Vulkan SPIR-V structured control flow and merges duplicate
//! loop bodies (such as the 92-line duplicated tail in `4411bf2b`).

use victory_spirv::det::{HashMap, HashSet};

#[path = "hair_v2_tail_match.rs"]
mod tmatch;

use self::tmatch::{
    find_block_by_label, inst_shape_pairs, is_unreachable_merge, match_inner_block, or_contains,
    rewrite_inst_operands,
};
use super::ir::{
    Block, Cfg, FuncIr, ModuleIr, OP_BRANCH, OP_BRANCH_COND, OP_IEQUAL, OP_PHI,
    OP_SELECTION_MERGE, def_id, enc, inst_op, visit_operands,
};

pub(super) fn run(m: &mut ModuleIr) -> usize {
    let mut next_id = m.word_header[3];
    let type_of_const = m.type_of_const.clone();
    let mut total = 0usize;
    for f in &mut m.funcs {
        if let Some(n) = merge_one_func(f, &type_of_const, &mut next_id) {
            total += n;
        }
    }
    m.word_header[3] = next_id;
    total
}

fn merge_one_func(
    f: &mut FuncIr,
    type_of_const: &HashMap<u32, u32>,
    next_id: &mut u32,
) -> Option<usize> {
    if f.blocks.len() < 10 {
        return None;
    }
    let cfg = Cfg::build(f);
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut def_ty: HashMap<u32, u32> = type_of_const.clone();
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(d) = def_id(inst) {
                defs.insert(d, inst.clone());
                if inst.len() >= 3 {
                    def_ty.insert(d, inst[1]);
                }
            }
        }
    }
    // Also index module constants' types by scanning `OpPhi` / `OpStore` / `OpExtInst` operands when needed.
    // We fetch exact types from the operand position of the instruction consuming `(ua, ub)`.
    let mut op_type_hint: HashMap<(u32, u32), u32> = HashMap::default();

    for h in 0..f.blocks.len() {
        let h_insts = &f.blocks[h].insts;
        if h_insts.len() < 2 {
            continue;
        }
        let merge_h = &h_insts[h_insts.len() - 2];
        let br_h = &h_insts[h_insts.len() - 1];
        if inst_op(merge_h) != OP_SELECTION_MERGE || inst_op(br_h) != OP_BRANCH_COND {
            continue;
        }
        if br_h.len() < 4 || br_h[2] == br_h[3] {
            continue;
        }
        let c1 = br_h[1];
        let (Some(m1_bi), Some(arm_t), Some(arm_e)) = (
            find_block_by_label(f, merge_h[1]),
            find_block_by_label(f, br_h[2]),
            find_block_by_label(f, br_h[3]),
        ) else {
            continue;
        };
        if !is_unreachable_merge(&f.blocks[m1_bi], &cfg, m1_bi) {
            continue;
        }
        if cfg.preds[arm_t].len() != 1 || cfg.preds[arm_e].len() != 1 {
            continue;
        }
        // Check `arm_t`: `OpSelectionMerge M2; OpBranchConditional c2 exit_b tail_b`.
        let t_insts = &f.blocks[arm_t].insts;
        if t_insts.len() != 2
            || inst_op(&t_insts[0]) != OP_SELECTION_MERGE
            || inst_op(&t_insts[1]) != OP_BRANCH_COND
        {
            continue;
        }
        let c2 = t_insts[1][1];
        if !or_contains(c1, c2, &defs, 6) {
            continue;
        }
        let (Some(m2_bi), Some(exit_b), Some(tail_b)) = (
            find_block_by_label(f, t_insts[0][1]),
            find_block_by_label(f, t_insts[1][2]),
            find_block_by_label(f, t_insts[1][3]),
        ) else {
            continue;
        };
        if !is_unreachable_merge(&f.blocks[m2_bi], &cfg, m2_bi) {
            continue;
        }
        if cfg.preds[tail_b].len() != 1 || cfg.preds[tail_b][0] != arm_t {
            continue;
        }
        // Check both `arm_e` and `tail_b` end with `OpSelectionMerge after; OpBranchConditional cond inner after`.
        let ea = &f.blocks[arm_e].insts;
        let tb = &f.blocks[tail_b].insts;
        if ea.len() < 3 || tb.len() < 3 {
            continue;
        }
        let tail_len = tb.len() - 2;
        if ea.len() - 2 < tail_len {
            continue;
        }
        let ea_merge = &ea[ea.len() - 2];
        let ea_br = &ea[ea.len() - 1];
        let tb_merge = &tb[tb.len() - 2];
        let tb_br = &tb[tb.len() - 1];
        if inst_op(ea_merge) != OP_SELECTION_MERGE
            || inst_op(ea_br) != OP_BRANCH_COND
            || inst_op(tb_merge) != OP_SELECTION_MERGE
            || inst_op(tb_br) != OP_BRANCH_COND
        {
            continue;
        }
        // Both inner guards must match the same condition id (e.g., `%2739`) and be 1-arm.
        if ea_br[1] != tb_br[1] || ea_br[3] != ea_merge[1] || tb_br[3] != tb_merge[1] {
            continue;
        }
        let (Some(inner_a), Some(after_a), Some(inner_b), Some(after_b)) = (
            find_block_by_label(f, ea_br[2]),
            find_block_by_label(f, ea_merge[1]),
            find_block_by_label(f, tb_br[2]),
            find_block_by_label(f, tb_merge[1]),
        ) else {
            continue;
        };
        if cfg.preds[inner_a] != [arm_e] || cfg.preds[inner_b] != [tail_b] {
            continue;
        }
        if f.blocks[inner_a].insts.last().is_none_or(|i| inst_op(i) != OP_BRANCH || i[1] != ea_merge[1])
            || f.blocks[inner_b].insts.last().is_none_or(|i| inst_op(i) != OP_BRANCH || i[1] != tb_merge[1])
        {
            continue;
        }
        // Check `after_a` and `after_b` are identical loop-exit checks branching to the same `loop_exit` and `cont_blk`.
        let aa = &f.blocks[after_a].insts;
        let ab = &f.blocks[after_b].insts;
        if aa.len() != 3 || ab.len() != 3 {
            continue;
        }
        if inst_op(&aa[0]) != OP_IEQUAL || inst_op(&ab[0]) != OP_IEQUAL {
            continue;
        }
        if inst_op(&aa[1]) != OP_SELECTION_MERGE
            || inst_op(&ab[1]) != OP_SELECTION_MERGE
            || inst_op(&aa[2]) != OP_BRANCH_COND
            || inst_op(&ab[2]) != OP_BRANCH_COND
        {
            continue;
        }
        if aa[2][2] != ab[2][2] || aa[2][3] != aa[1][1] || ab[2][3] != ab[1][1] {
            continue;
        }
        // Ensure `aa[0]` and `ab[0]` are identical `OpIEqual` (same operands).
        if aa[0].len() < 5 || ab[0].len() < 5 || aa[0][3..] != ab[0][3..] {
            continue;
        }
        let (Some(step_a), Some(step_b)) = (
            find_block_by_label(f, aa[1][1]),
            find_block_by_label(f, ab[1][1]),
        ) else {
            continue;
        };
        if f.blocks[step_a].insts.len() != 1
            || f.blocks[step_b].insts.len() != 1
            || inst_op(&f.blocks[step_a].insts[0]) != OP_BRANCH
            || inst_op(&f.blocks[step_b].insts[0]) != OP_BRANCH
        {
            continue;
        }
        let cont_lbl = f.blocks[step_a].insts[0][1];
        if f.blocks[step_b].insts[0][1] != cont_lbl {
            continue;
        }
        let Some(cont_bi) = find_block_by_label(f, cont_lbl) else {
            continue;
        };

        // Match `tail_a` (last `tail_len` instructions of `ea[..ea.len()-2]`) with `tb[..tail_len]`.
        let prefix_len = ea.len() - 2 - tail_len;
        let tail_a = &ea[prefix_len..ea.len() - 2];
        let tail_b_slice = &tb[..tail_len];
        let mut a_to_b: HashMap<u32, u32> = HashMap::default();
        let mut inputs: Vec<(u32, u32)> = Vec::new();
        let mut ok = true;
        for (ia, ib) in tail_a.iter().zip(tail_b_slice.iter()) {
            let Some(op_pairs) = inst_shape_pairs(ia, ib) else {
                ok = false;
                break;
            };
            for (ua, ub) in op_pairs {
                if ua == ub {
                    continue;
                }
                if let Some(&mb) = a_to_b.get(&ua) {
                    if mb != ub {
                        ok = false;
                        break;
                    }
                } else {
                    if let Some(&ty) = def_ty.get(&ua).or_else(|| def_ty.get(&ub)) {
                        op_type_hint.insert((ua, ub), ty);
                    }
                    inputs.push((ua, ub));
                }
            }
            if !ok {
                break;
            }
            if let (Some(da), Some(db)) = (def_id(ia), def_id(ib)) {
                a_to_b.insert(da, db);
            }
        }
        if !ok {
            continue;
        }

        let Some((movable_inner, moved_idxs, inner_inputs)) =
            match_inner_block(&f.blocks[inner_a].insts, &f.blocks[inner_b].insts, &a_to_b)
        else {
            continue;
        };
        let moved_idx_set: HashSet<usize> = moved_idxs.into_iter().collect();
        for (ua, ub) in inner_inputs {
            if ua != ub {
                if let Some(&ty) = def_ty.get(&ua).or_else(|| def_ty.get(&ub)) {
                    op_type_hint.insert((ua, ub), ty);
                }
                inputs.push((ua, ub));
            }
        }

        // Deduplicate differing `(ua, ub)` input pairs (making sure we know their result type!).
        let mut uniq_inputs: Vec<(u32, u32)> = Vec::new();
        let mut seen_pair: HashSet<(u32, u32)> = HashSet::default();
        let mut all_typed = true;
        for (ua, ub) in inputs {
            if seen_pair.insert((ua, ub)) {
                if let std::collections::hash_map::Entry::Vacant(e) =
                    op_type_hint.entry((ua, ub))
                {
                    // Fallback: grab type from any instruction defining `ua` or `ub`, else bail.
                    let ty = def_ty.get(&ua).or_else(|| def_ty.get(&ub)).copied();
                    if let Some(t) = ty {
                        e.insert(t);
                    } else {
                        all_typed = false;
                        break;
                    }
                }
                uniq_inputs.push((ua, ub));
            }
        }
        if !all_typed {
            continue;
        }

        // Also handle any `OpPhi`s in `cont_bi` whose `(step_a, step_b)` entries differ
        // by creating a `shared_tail` `OpPhi` for them and collapsing `(step_a, step_b)` -> `step_a`!
        let step_a_lbl = f.blocks[step_a].label;
        let step_b_lbl = f.blocks[step_b].label;
        let mut cont_extra_phis: Vec<(usize, u32, u32, u32)> = Vec::new(); // (phi_idx, ty, va, vb)
        for (pi, inst) in f.blocks[cont_bi].insts.iter().enumerate() {
            if inst_op(inst) != OP_PHI {
                break;
            }
            let (mut va, mut vb) = (0u32, 0u32);
            let mut k = 3;
            while k + 1 < inst.len() {
                if inst[k + 1] == step_a_lbl {
                    va = inst[k];
                } else if inst[k + 1] == step_b_lbl {
                    vb = inst[k];
                }
                k += 2;
            }
            if va != 0 && vb != 0 {
                if va != vb && seen_pair.insert((va, vb)) {
                    op_type_hint.insert((va, vb), inst[1]);
                    uniq_inputs.push((va, vb));
                }
                cont_extra_phis.push((pi, inst[1], va, vb));
            }
        }

        // All checks passed! Ensure no movable_inner def escapes outside `inner_a`,
        // and no `tail_a` def escapes outside `tail_a`/`inner_a`/`cont_bi` (via `cont_extra_phis`).
        let mut tail_a_defs: HashSet<u32> = HashSet::default();
        for inst in tail_a {
            if let Some(d) = def_id(inst) {
                tail_a_defs.insert(d);
            }
        }
        let mut movable_defs: HashSet<u32> = HashSet::default();
        for inst in &movable_inner {
            if let Some(d) = def_id(inst) {
                movable_defs.insert(d);
            }
        }
        // Check `movable_inner` only depends on values dominating `arm_e` (prefix or before `h`).
        let mut inner_a_body_defs: HashSet<u32> = HashSet::default();
        for inst in &f.blocks[inner_a].insts {
            if let Some(d) = def_id(inst) {
                inner_a_body_defs.insert(d);
            }
        }
        let mut movable_ok = true;
        for inst in &movable_inner {
            visit_operands(inst, inst_op(inst), |u| {
                if inner_a_body_defs.contains(&u) && !movable_defs.contains(&u) {
                    movable_ok = false;
                }
            });
        }
        if !movable_ok {
            continue;
        }
        // Also ensure any `(ua, ub)` from `movable_inner` is defined before `arm_e` ends (not inside `tail_a`).
        if uniq_inputs.iter().any(|&(ua, _)| tail_a_defs.contains(&ua)) {
            continue;
        }
        // Ensure `tail_b` defs are not used anywhere outside `tail_b`/`inner_b` (except `cont_bi` phis handled above).
        let mut tail_b_defs: HashSet<u32> = HashSet::default();
        for inst in tb {
            if let Some(d) = def_id(inst) {
                tail_b_defs.insert(d);
            }
        }
        for inst in &f.blocks[inner_b].insts {
            if let Some(d) = def_id(inst) {
                tail_b_defs.insert(d);
            }
        }
        let mut escape = false;
        for (bi, b) in f.blocks.iter().enumerate() {
            if bi == tail_b || bi == inner_b || bi == after_b || bi == cont_bi {
                continue;
            }
            for inst in &b.insts {
                visit_operands(inst, inst_op(inst), |u| {
                    if tail_b_defs.contains(&u) {
                        escape = true;
                    }
                });
            }
        }
        if escape {
            continue;
        }
        let _ = exit_b;

        // Check if `aa[0]` and `ab[0]` are identical, and ensure no `tail_b` def leaks.
        // Clone everything we need before mutating `f.blocks`.
        let tail_a_vec: Vec<Vec<u32>> = tail_a.to_vec();
        let tb_vec: Vec<Vec<u32>> = tb.to_vec();
        let prefix_a_vec: Vec<Vec<u32>> = ea[..prefix_len].to_vec();
        let ea_merge_vec = ea_merge.clone();
        let ea_br_vec = ea_br.clone();
        let inner_a_vec = f.blocks[inner_a].insts.clone();
        let inner_b_body_vec: Vec<Vec<u32>> =
            f.blocks[inner_b].insts[..f.blocks[inner_b].insts.len() - 1].to_vec();
        let exit_b_lbl = f.blocks[exit_b].label;
        let arm_e_lbl = f.blocks[arm_e].label;
        let arm_t_lbl = f.blocks[arm_t].label;

        // Materialize the rewrite!
        let not_c2_lbl = *next_id;
        *next_id += 1;
        let st_lbl = *next_id;
        *next_id += 1;

        // Create `OpPhi` nodes at top of `shared_tail`.
        let mut pair_to_phi: HashMap<(u32, u32), u32> = HashMap::default();
        let mut phi_insts: Vec<Vec<u32>> = Vec::with_capacity(uniq_inputs.len());
        for &(ua, ub) in &uniq_inputs {
            let ty = op_type_hint[&(ua, ub)];
            let pid = *next_id;
            *next_id += 1;
            phi_insts.push(enc(OP_PHI, &[ty, pid, ua, arm_e_lbl, ub, arm_t_lbl]));
            pair_to_phi.insert((ua, ub), pid);
        }

        // Rewrite `tail_a` operands from `(ua, ub)` to `pair_to_phi[(ua, ub)]`.
        let mut shared_body = phi_insts;
        for (idx, inst) in tail_a_vec.iter().enumerate() {
            let mut ni = inst.clone();
            let op = inst_op(&ni);
            if let Some(pair_slice) = inst_shape_pairs(inst, &tb_vec[idx]) {
                rewrite_inst_operands(&mut ni, op, &pair_slice, &pair_to_phi);
            }
            shared_body.push(ni);
        }
        shared_body.push(ea_merge_vec);
        shared_body.push(ea_br_vec);

        // Rewrite `inner_a` suffix (dropping moved instructions, which hoisted to end of `arm_e`).
        let mut new_inner_a = Vec::new();
        let mut bi_match = 0usize;
        for (ai, inst) in inner_a_vec.iter().enumerate() {
            if moved_idx_set.contains(&ai) {
                continue;
            }
            let mut ni = inst.clone();
            if bi_match < inner_b_body_vec.len()
                && let Some(ps) = inst_shape_pairs(inst, &inner_b_body_vec[bi_match])
            {
                let op = inst_op(&ni);
                rewrite_inst_operands(&mut ni, op, &ps, &pair_to_phi);
                bi_match += 1;
            }
            new_inner_a.push(ni);
        }

        // Update `h`: `OpSelectionMerge M1; OpBranchConditional c2 exit_b not_c2`.
        let hl = f.blocks[h].insts.len();
        f.blocks[h].insts[hl - 1] = enc(OP_BRANCH_COND, &[c2, exit_b_lbl, not_c2_lbl]);

        // Update `arm_e`: `<prefix_e> + <movable_inner> + OpBranch st_lbl`.
        let mut new_arm_e: Vec<Vec<u32>> = prefix_a_vec;
        new_arm_e.extend(movable_inner);
        new_arm_e.push(enc(OP_BRANCH, &[st_lbl]));
        f.blocks[arm_e].insts = new_arm_e;

        // Replace `arm_t` with trampoline to `st_lbl` and `not_c2` block.
        let not_c2_blk = Block {
            label: not_c2_lbl,
            insts: vec![
                enc(OP_SELECTION_MERGE, &[st_lbl, 0]),
                enc(OP_BRANCH_COND, &[c1, arm_t_lbl, arm_e_lbl]),
            ],
        };
        f.blocks[arm_t].insts = vec![enc(OP_BRANCH, &[st_lbl])];
        let shared_tail_blk = Block { label: st_lbl, insts: shared_body };
        f.blocks[inner_a].insts = new_inner_a;

        // Update `cont_bi` phis: drop `step_b_lbl` entry and replace `step_a_lbl` value with `pair_to_phi` if different.
        for (pi, _ty, va, vb) in cont_extra_phis {
            let new_val = if va != vb { pair_to_phi[&(va, vb)] } else { va };
            let old = &f.blocks[cont_bi].insts[pi];
            let mut ops = vec![old[1], old[2]];
            let mut k = 3;
            while k + 1 < old.len() {
                if old[k + 1] == step_b_lbl {
                    // drop
                } else if old[k + 1] == step_a_lbl {
                    ops.push(new_val);
                    ops.push(step_a_lbl);
                } else {
                    ops.push(old[k]);
                    ops.push(old[k + 1]);
                }
                k += 2;
            }
            f.blocks[cont_bi].insts[pi] = enc(OP_PHI, &ops);
        }

        // Remove dead blocks `m2_bi`, `tail_b`, `inner_b`, `after_b`, `step_b`,
        // and relocate `inner_a`, `after_a`, `step_a` right after `shared_tail_blk`
        // so `shared_tail` precedes them AND both `arm_e`/`arm_t` precede `shared_tail`.
        let mut drop_blks = HashSet::default();
        drop_blks.insert(m2_bi);
        drop_blks.insert(tail_b);
        drop_blks.insert(inner_b);
        drop_blks.insert(after_b);
        drop_blks.insert(step_b);
        let relocate = [inner_a, after_a, step_a];
        let relocate_set: HashSet<usize> = relocate.iter().copied().collect();

        let st_after = arm_e.max(arm_t);
        let mut raw_blks: Vec<Option<Block>> = f.blocks.drain(..).map(Some).collect();
        let mut relocated_blks: Vec<Block> = relocate
            .iter()
            .filter_map(|&ri| raw_blks[ri].take())
            .collect();
        let mut rebuilt: Vec<Block> = Vec::with_capacity(raw_blks.len() + 2);
        let mut opt_not_c2 = Some(not_c2_blk);
        let mut opt_st = Some(shared_tail_blk);
        for (bi, maybe_blk) in raw_blks.into_iter().enumerate() {
            if drop_blks.contains(&bi) || relocate_set.contains(&bi) {
                continue;
            }
            if let Some(blk) = maybe_blk {
                rebuilt.push(blk);
            }
            if bi == h
                && let Some(nb) = opt_not_c2.take()
            {
                rebuilt.push(nb);
            }
            if bi == st_after
                && let Some(sb) = opt_st.take()
            {
                rebuilt.push(sb);
                rebuilt.append(&mut relocated_blks);
            }
        }
        if let Some(sb) = opt_st.take() {
            rebuilt.push(sb);
            rebuilt.append(&mut relocated_blks);
        }
        f.blocks = rebuilt;
        return Some(tail_len + inner_b_body_vec.len() + 3);
    }
    None
}
