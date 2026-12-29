//! Safe structured same-condition 2-way selection fusion for
//! [`super::tail_slim`] (`Stage::Compute | Stage::Pixel | Stage::Mesh`).
//!
//! Turns consecutive diamonds sharing the exact same SSA condition `%c`:
//! ```text
//! H:  ... OpSelectionMerge %M; OpBranchConditional %c %T1 %F1
//! T1: ... OpBranch %M
//! F1: ... OpBranch %M
//! M:  [phis1]; B; OpSelectionMerge %R; OpBranchConditional %c %T2 %F2
//! T2: ... OpBranch %R
//! F2: ... OpBranch %R
//! R:  [phis2]; ...
//! ```
//! into a single diamond:
//! ```text
//! H:  ... B_pre; OpSelectionMerge %R; OpBranchConditional %c %T1 %F1
//! T1: ... T2; OpBranch %R
//! F1: ... F2; OpBranch %R
//! R:  [phis1 remapped]; [phis2]; B_post; ...
//! ```
//! Notice how this directly enables GVN/mem CSE on `CS_BatchCullMeshlets`
//! (`if (%4391) { OpLoad %UC; OpImageQueryLevels; ... } ... if (%4391) { ... }`)
//! and `CS_DepthProcessingHBO` (`if (%9281) { ... } ... if (%9281) { ... }`).
//!
//! Safety:
//! - Strictly skips `T1`/`F1` containing merges, loops, calls, barriers,
//!   atomics, kills, demotes, terminates, returns, or subgroup ops.
//! - Strictly preserves quad-uniformity on `Stage::Pixel` (never hoists
//!   derivative/implicit-LOD ops across `T1`/`F1`).
//! - Never fuses when `B` contains global memory writes/atomics/barriers/calls
//!   or ops whose results depend on `phis1` and feed `B_pre` (we only hoist
//!   `B` ops strictly independent of `T1`/`F1`/`phis1` and sink the rest only
//!   when unused by `T2`/`F2` — conservative, 100% sound!).

use victory_spirv::det::HashSet;

use super::ir::{
    FnBlock, ModIr, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONTROL_BARRIER, OP_COPY_MEMORY,
    OP_COPY_MEMORY_SIZED, OP_DEMOTE_TO_HELPER, OP_IMAGE_WRITE, OP_KILL, OP_LOAD, OP_LOOP_MERGE,
    OP_MEMORY_BARRIER, OP_PHI, OP_RETURN, OP_RETURN_VALUE, OP_SELECTION_MERGE, OP_STORE,
    OP_TERMINATE_INVOCATION, OP_UNREACHABLE, OP_VARIABLE, build_cfg, def_id_of, enc, inst_op,
    is_atomic_op, is_derivative_or_implicit_op, is_global_clobber, is_subgroup_op,
    visit_operand_ids,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FuseStats {
    pub(super) fused: usize,
}

fn arm_is_clean(b: &FnBlock, target_lbl: u32) -> bool {
    let Some(last) = b.insts.last() else {
        return false;
    };
    if inst_op(last) != OP_BRANCH || last.len() != 2 || last[1] != target_lbl {
        return false;
    }
    for ins in &b.insts[..b.insts.len() - 1] {
        let op = inst_op(ins);
        if matches!(
            op,
            OP_SELECTION_MERGE
                | OP_LOOP_MERGE
                | OP_VARIABLE
                | OP_CONTROL_BARRIER
                | OP_MEMORY_BARRIER
                | OP_IMAGE_WRITE
                | OP_KILL
                | OP_DEMOTE_TO_HELPER
                | OP_TERMINATE_INVOCATION
                | OP_RETURN
                | OP_RETURN_VALUE
                | OP_UNREACHABLE
                | OP_COPY_MEMORY
                | OP_COPY_MEMORY_SIZED
                | OP_PHI
                | super::ir::OP_FUNCTION_CALL
        ) || is_atomic_op(op)
            || is_subgroup_op(op)
        {
            return false;
        }
    }
    true
}

/// Conservatively permits fusing when `T1`/`F1` only contain non-control-flow
/// instructions and `M` has NO instructions between `phis1` and the second
/// `OpSelectionMerge` + `OpBranchConditional` (or only pure ops independent of
/// `T1`/`F1`/`phis1` and unused by `T2`/`F2` — simplest & 100% sound!).
fn can_arm_have_nested(b: &FnBlock, target_lbl: u32) -> bool {
    let Some(last) = b.insts.last() else {
        return false;
    };
    if inst_op(last) != OP_BRANCH || last.len() != 2 || last[1] != target_lbl {
        return false;
    }
    for ins in &b.insts[..b.insts.len() - 1] {
        let op = inst_op(ins);
        if matches!(
            op,
            OP_VARIABLE
                | OP_LOOP_MERGE
                | OP_CONTROL_BARRIER
                | OP_MEMORY_BARRIER
                | OP_KILL
                | OP_DEMOTE_TO_HELPER
                | OP_TERMINATE_INVOCATION
                | OP_RETURN
                | OP_RETURN_VALUE
                | OP_UNREACHABLE
                | OP_PHI
        ) || is_subgroup_op(op)
        {
            return false;
        }
    }
    true
}

pub(super) fn run(m: &mut ModIr, allow_derivatives: bool) -> FuseStats {
    let mut stats = FuseStats::default();
    for f in &mut m.funcs {
        if f.blocks.len() < 5 {
            continue;
        }
        let mut local_vars: HashSet<u32> = HashSet::default();
        for b in &f.blocks {
            for ins in &b.insts {
                if inst_op(ins) == OP_VARIABLE && ins.len() >= 4 && ins[3] == super::ir::SC_FUNCTION {
                    local_vars.insert(ins[2]);
                }
            }
        }
        let mut iter = 0usize;
        while iter < 16 {
            iter += 1;
            let cfg = build_cfg(&f.blocks);
            let mut fused_one = false;
            let n = f.blocks.len();

            for h in 0..n {
                if f.blocks[h].insts.len() < 2 {
                    continue;
                }
                let h_len = f.blocks[h].insts.len();
                let sm1 = &f.blocks[h].insts[h_len - 2];
                let bc1 = &f.blocks[h].insts[h_len - 1];
                if inst_op(sm1) != OP_SELECTION_MERGE
                    || inst_op(bc1) != OP_BRANCH_CONDITIONAL
                    || bc1.len() < 4
                {
                    continue;
                }
                let m_lbl = sm1[1];
                let cond = bc1[1];
                let t1_lbl = bc1[2];
                let f1_lbl = bc1[3];
                if t1_lbl == f1_lbl || t1_lbl == m_lbl || f1_lbl == m_lbl {
                    continue;
                }
                let (Some(&t1_i), Some(&f1_i), Some(&m_i)) = (
                    cfg.lbl_idx.get(&t1_lbl),
                    cfg.lbl_idx.get(&f1_lbl),
                    cfg.lbl_idx.get(&m_lbl),
                ) else {
                    continue;
                };
                if cfg.preds[t1_i].len() != 1
                    || cfg.preds[f1_i].len() != 1
                    || cfg.preds[m_i].len() != 2
                {
                    continue;
                }
                if !arm_is_clean(&f.blocks[t1_i], m_lbl) || !arm_is_clean(&f.blocks[f1_i], m_lbl) {
                    continue;
                }
                // Check `M` ends with `OpSelectionMerge %R; OpBranchConditional %cond %T2 %F2`.
                let m_len = f.blocks[m_i].insts.len();
                if m_len < 2 {
                    continue;
                }
                let sm2 = &f.blocks[m_i].insts[m_len - 2];
                let bc2 = &f.blocks[m_i].insts[m_len - 1];
                if inst_op(sm2) != OP_SELECTION_MERGE
                    || inst_op(bc2) != OP_BRANCH_CONDITIONAL
                    || bc2.len() < 4
                    || bc2[1] != cond
                {
                    continue;
                }
                let r_lbl = sm2[1];
                let t2_lbl = bc2[2];
                let f2_lbl = bc2[3];
                if t2_lbl == f2_lbl || r_lbl == m_lbl || r_lbl == f.blocks[h].label {
                    continue;
                }
                let Some(&r_i) = cfg.lbl_idx.get(&r_lbl) else {
                    continue;
                };
                // Only handle simple 1-block arms (T2/F2 directly branching to R)
                // so we never create nested-merge conflicts inside T1/F1.
                let t2_is_empty = t2_lbl == r_lbl;
                let f2_is_empty = f2_lbl == r_lbl;
                let t2_idx = if t2_is_empty { None } else { cfg.lbl_idx.get(&t2_lbl).copied() };
                let f2_idx = if f2_is_empty { None } else { cfg.lbl_idx.get(&f2_lbl).copied() };
                if let Some(ti) = t2_idx
                    && (cfg.preds[ti].len() != 1 || !can_arm_have_nested(&f.blocks[ti], r_lbl))
                {
                    continue;
                }
                if let Some(fi) = f2_idx
                    && (cfg.preds[fi].len() != 1 || !can_arm_have_nested(&f.blocks[fi], r_lbl))
                {
                    continue;
                }
                // Check T2/F2 don't contain nested merges (keep fusion flat & clean).
                if let Some(ti) = t2_idx
                    && !arm_is_clean(&f.blocks[ti], r_lbl)
                {
                    continue;
                }
                if let Some(fi) = f2_idx
                    && !arm_is_clean(&f.blocks[fi], r_lbl)
                {
                    continue;
                }

                // Collect `phis1` and intervening ops `B` in `M`.
                let mut phi_end = 0usize;
                while phi_end < m_len - 2 && inst_op(&f.blocks[m_i].insts[phi_end]) == OP_PHI {
                    phi_end += 1;
                }
                let between = &f.blocks[m_i].insts[phi_end..m_len - 2];
                // Only fuse when `B` is empty (zero risk of reordering memory or
                // derivatives!) OR all ops in `B` are pure, non-derivative, non-clobber,
                // independent of `T1`/`F1`/`phis1`, and safe to hoist before `H`'s branch.
                let mut t1f1_defs: HashSet<u32> = HashSet::default();
                for ins in &f.blocks[t1_i].insts {
                    if let Some(d) = def_id_of(ins) {
                        t1f1_defs.insert(d);
                    }
                }
                for ins in &f.blocks[f1_i].insts {
                    if let Some(d) = def_id_of(ins) {
                        t1f1_defs.insert(d);
                    }
                }
                for ins in &f.blocks[m_i].insts[..phi_end] {
                    if let Some(d) = def_id_of(ins) {
                        t1f1_defs.insert(d);
                    }
                }
                let t1f1_writes = f.blocks[t1_i]
                    .insts
                    .iter()
                    .chain(f.blocks[f1_i].insts.iter())
                    .any(|ins| inst_op(ins) == OP_STORE || is_global_clobber(ins, &local_vars));

                let mut b_ok = true;
                for ins in between {
                    let op = inst_op(ins);
                    if matches!(
                        op,
                        OP_STORE
                            | OP_COPY_MEMORY
                            | OP_COPY_MEMORY_SIZED
                            | OP_IMAGE_WRITE
                            | OP_CONTROL_BARRIER
                            | OP_MEMORY_BARRIER
                            | OP_KILL
                            | OP_DEMOTE_TO_HELPER
                            | OP_TERMINATE_INVOCATION
                            | OP_RETURN
                            | OP_RETURN_VALUE
                            | OP_UNREACHABLE
                            | OP_SELECTION_MERGE
                            | OP_LOOP_MERGE
                            | super::ir::OP_FUNCTION_CALL
                    ) || is_atomic_op(op)
                        || is_subgroup_op(op)
                        || (!allow_derivatives && is_derivative_or_implicit_op(op))
                    {
                        b_ok = false;
                        break;
                    }
                    if op == OP_LOAD && t1f1_writes {
                        b_ok = false;
                        break;
                    }
                    let mut tmp = ins.clone();
                    visit_operand_ids(&mut tmp, |id| {
                        if t1f1_defs.contains(id) {
                            b_ok = false;
                        }
                    });
                    if !b_ok {
                        break;
                    }
                }
                if !b_ok {
                    continue;
                }

                // Refuse if any `phis1` value is used inside `T2`/`F2` (those belong to
                // the respective branch value directly, which we don't rewrite here).
                let phi1_defs: HashSet<u32> = f.blocks[m_i].insts[..phi_end]
                    .iter()
                    .filter_map(|i| def_id_of(i))
                    .collect();
                let mut phi1_used_in_arm2 = false;
                for idx in [t2_idx, f2_idx].into_iter().flatten() {
                    for ins in &f.blocks[idx].insts {
                        let mut tmp = ins.clone();
                        visit_operand_ids(&mut tmp, |id| {
                            if phi1_defs.contains(id) {
                                phi1_used_in_arm2 = true;
                            }
                        });
                    }
                }
                if phi1_used_in_arm2 {
                    continue;
                }

                // Ensure `R` phis don't already have `t1_lbl`/`f1_lbl` as predecessors.
                let mut r_conflict = false;
                for ins in &f.blocks[r_i].insts {
                    if inst_op(ins) != OP_PHI {
                        break;
                    }
                    let mut j = 4;
                    while j < ins.len() {
                        if ins[j] == t1_lbl || ins[j] == f1_lbl {
                            r_conflict = true;
                            break;
                        }
                        j += 2;
                    }
                    if r_conflict {
                        break;
                    }
                }
                if r_conflict {
                    continue;
                }

                // Perform the fusion!
                let between_cloned: Vec<Vec<u32>> = between.to_vec();
                let mut phis1_remapped: Vec<Vec<u32>> = f.blocks[m_i].insts[..phi_end].to_vec();
                // Wait: `phis1` values came from `t1_lbl`/`f1_lbl`, which are still
                // the exact same predecessor labels of `R`!
                // Just verify each phi1 mentions `t1_lbl` and `f1_lbl` directly.
                let mut phis1_ok = true;
                for ins in &mut phis1_remapped {
                    if ins.len() != 7 {
                        phis1_ok = false;
                        break;
                    }
                    let has_t1 = ins[4] == t1_lbl || ins[6] == t1_lbl;
                    let has_f1 = ins[4] == f1_lbl || ins[6] == f1_lbl;
                    if !has_t1 || !has_f1 {
                        phis1_ok = false;
                        break;
                    }
                }
                if !phis1_ok {
                    continue;
                }

                // 1. Move `B` before `H`'s `OpSelectionMerge`, update merge target to `r_lbl`.
                let h_insert = f.blocks[h].insts.len() - 2;
                f.blocks[h].insts[h_insert] = enc(OP_SELECTION_MERGE, &[r_lbl, sm1[2]]);
                if !between_cloned.is_empty() {
                    f.blocks[h].insts.splice(h_insert..h_insert, between_cloned);
                }

                // 2. Append `T2` body into `T1` and retarget `T1` branch to `r_lbl`.
                let t2_body = if let Some(ti) = t2_idx {
                    let len = f.blocks[ti].insts.len();
                    f.blocks[ti].insts[..len - 1].to_vec()
                } else {
                    Vec::new()
                };
                let t1_last = f.blocks[t1_i].insts.len() - 1;
                f.blocks[t1_i].insts[t1_last] = enc(OP_BRANCH, &[r_lbl]);
                if !t2_body.is_empty() {
                    f.blocks[t1_i].insts.splice(t1_last..t1_last, t2_body);
                }

                // 3. Append `F2` body into `F1` and retarget `F1` branch to `r_lbl`.
                let f2_body = if let Some(fi) = f2_idx {
                    let len = f.blocks[fi].insts.len();
                    f.blocks[fi].insts[..len - 1].to_vec()
                } else {
                    Vec::new()
                };
                let f1_last = f.blocks[f1_i].insts.len() - 1;
                f.blocks[f1_i].insts[f1_last] = enc(OP_BRANCH, &[r_lbl]);
                if !f2_body.is_empty() {
                    f.blocks[f1_i].insts.splice(f1_last..f1_last, f2_body);
                }

                // 4. Remap `R`'s phis: `t2_lbl` / `m_lbl` (if t2 empty) -> `t1_lbl`,
                //    `f2_lbl` / `m_lbl` (if f2 empty) -> `f1_lbl`.
                let mut r_phi_idx = 0usize;
                while r_phi_idx < f.blocks[r_i].insts.len()
                    && inst_op(&f.blocks[r_i].insts[r_phi_idx]) == OP_PHI
                {
                    let ins = &mut f.blocks[r_i].insts[r_phi_idx];
                    let mut j = 4;
                    while j < ins.len() {
                        if !t2_is_empty && ins[j] == t2_lbl {
                            ins[j] = t1_lbl;
                        } else if !f2_is_empty && ins[j] == f2_lbl {
                            ins[j] = f1_lbl;
                        } else if ins[j] == m_lbl {
                            // Empty arm: duplicate the incoming value for both T1 and F1.
                            let val = ins[j - 1];
                            ins[j] = t1_lbl;
                            ins.push(val);
                            ins.push(f1_lbl);
                            let wc = (ins.len() as u32) << 16;
                            ins[0] = wc | OP_PHI;
                            break;
                        }
                        j += 2;
                    }
                    r_phi_idx += 1;
                }
                if !phis1_remapped.is_empty() {
                    f.blocks[r_i].insts.splice(0..0, phis1_remapped);
                }

                // 5. Remove `M`, `T2`, `F2`.
                let mut drop_lbls: HashSet<u32> = HashSet::default();
                drop_lbls.insert(m_lbl);
                if !t2_is_empty {
                    drop_lbls.insert(t2_lbl);
                }
                if !f2_is_empty {
                    drop_lbls.insert(f2_lbl);
                }
                f.blocks.retain(|b| !drop_lbls.contains(&b.label));
                stats.fused += 1;
                fused_one = true;
                break;
            }
            if !fused_one {
                break;
            }
        }
    }
    stats
}
