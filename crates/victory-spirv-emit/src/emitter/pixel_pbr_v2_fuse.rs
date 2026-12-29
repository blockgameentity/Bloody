//! Safe structured same-condition selection fusion for
//! [`super::pixel_pbr_v2`].
//!
//! Handles 2-arm, 1-arm (`if` without `else`), mixed, and nested
//! single-entry/single-exit structured selections sharing the exact same SSA
//! condition `%c`:
//! ```text
//! H: ... OpSelectionMerge %M; OpBranchConditional %c %T1 %F1
//! T1/F1: clean single-entry/single-exit region (or Empty == %M)
//! M: phis1; B; OpSelectionMerge %R; OpBranchConditional %c %T2 %F2
//! T2/F2: clean single-entry/single-exit region (or Empty == %R)
//! R: phis2; ...
//! ```
//! Quad-uniformity for derivative/implicit-LOD ops is strictly preserved:
//! `%c` is the exact same SSA value and no arm region contains kills, demotes,
//! terminates, returns, barriers, atomics, calls, loop merges, variables, or
//! subgroup ops. Derivative/implicit-LOD ops are never hoisted out of `B`.

#[path = "pixel_pbr_v2_fuse_region.rs"]
mod region;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::guard_spv::{encode, find_functions, to_words};
use super::ir::{
    FnBlock, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_PHI, OP_SELECTION_MERGE, OP_VARIABLE,
    build_cfg, def_id_of, rebuild_module, rewrite_inst, scan_mod_meta, serialize_fn, split_fn,
};
use self::region::{
    ArmKind, arm_has_local_store, arm_has_non_local_write, classify_arm, inst_is_hoist_safe,
    used_ids,
};

const MAX_BETWEEN: usize = 160;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FuseStats {
    pub(super) fused: usize,
}

fn stitch_side(
    blocks: &mut [FnBlock],
    parent_lbl: u32,
    r_lbl: u32,
    arm1: &ArmKind,
    arm2: &ArmKind,
    arm_repl: &HashMap<u32, u32>,
    drop_lbls: &mut HashSet<u32>,
) -> (u32, u32) {
    // Returns `(new_h_branch_target, new_exit_lbl_for_R_phis)`.
    match (arm1, arm2) {
        (ArmKind::Empty, ArmKind::Empty) => (r_lbl, parent_lbl),
        (ArmKind::Empty, ArmKind::Region(r2)) => {
            if !arm_repl.is_empty() {
                for &bi in &r2.blocks {
                    for ins in &mut blocks[bi].insts {
                        rewrite_inst(ins, arm_repl);
                    }
                }
            }
            (r2.entry_lbl, r2.exit_lbl)
        }
        (ArmKind::Region(r1), ArmKind::Empty) => {
            blocks[r1.exit_bi].insts.pop();
            blocks[r1.exit_bi].insts.push(encode(OP_BRANCH, &[r_lbl]));
            (r1.entry_lbl, r1.exit_lbl)
        }
        (ArmKind::Region(r1), ArmKind::Region(r2)) => {
            // Rewrite `phi1` references across all blocks in `r2`.
            if !arm_repl.is_empty() {
                for &bi in &r2.blocks {
                    for ins in &mut blocks[bi].insts {
                        rewrite_inst(ins, arm_repl);
                    }
                }
            }
            // If `r2.entry` is referenced as a predecessor in any nested `OpPhi` inside `r2`,
            // remap it to `r1.exit_lbl` because `r2.entry` is spliced into `r1.exit`.
            let old_e = r2.entry_lbl;
            let new_e = r1.exit_lbl;
            for &bi in &r2.blocks {
                if bi == r2.entry_bi {
                    continue;
                }
                for ins in &mut blocks[bi].insts {
                    if (ins[0] & 0xffff) != OP_PHI {
                        break;
                    }
                    for pair in ins[3..].as_chunks_mut::<2>().0 {
                        if pair[1] == old_e {
                            pair[1] = new_e;
                        }
                    }
                }
            }
            let r2_entry_insts = blocks[r2.entry_bi].insts.clone();
            blocks[r1.exit_bi].insts.pop(); // drop OpBranch %M
            blocks[r1.exit_bi].insts.extend(r2_entry_insts);
            drop_lbls.insert(r2.entry_lbl);
            let exit_lbl = if r2.exit_bi == r2.entry_bi { r1.exit_lbl } else { r2.exit_lbl };
            (r1.entry_lbl, exit_lbl)
        }
    }
}

fn fuse_one_pass(
    blocks: &mut Vec<FnBlock>,
    local_vars: &HashSet<u32>,
    var_sc: &HashMap<u32, u32>,
    no_global_writes: bool,
) -> bool {
    let cfg = build_cfg(blocks);
    let n = blocks.len();

    for h in 0..n {
        if blocks[h].insts.len() < 2 {
            continue;
        }
        let hlen = blocks[h].insts.len();
        let (h_merge, h_term) = (&blocks[h].insts[hlen - 2], &blocks[h].insts[hlen - 1]);
        if (h_merge[0] & 0xffff) != OP_SELECTION_MERGE
            || (h_term[0] & 0xffff) != OP_BRANCH_CONDITIONAL
            || h_term.len() < 4
        {
            continue;
        }
        let cond = h_term[1];
        let h_lbl = blocks[h].label;
        let m_lbl = h_merge[1];
        let (t1_lbl, f1_lbl) = (h_term[2], h_term[3]);
        if t1_lbl == f1_lbl || m_lbl == h_lbl {
            continue;
        }
        let Some(&m) = cfg.idx.get(&m_lbl) else {
            continue;
        };
        if blocks[m].insts.len() < 2 {
            continue;
        }
        let mlen = blocks[m].insts.len();
        let (m_merge, m_term) = (&blocks[m].insts[mlen - 2], &blocks[m].insts[mlen - 1]);
        if (m_merge[0] & 0xffff) != OP_SELECTION_MERGE
            || (m_term[0] & 0xffff) != OP_BRANCH_CONDITIONAL
            || m_term.len() < 4
            || m_term[1] != cond
        {
            continue;
        }
        let r_lbl = m_merge[1];
        let (t2_lbl, f2_lbl) = (m_term[2], m_term[3]);
        if t2_lbl == f2_lbl || r_lbl == m_lbl || r_lbl == h_lbl {
            continue;
        }
        let Some(&r) = cfg.idx.get(&r_lbl) else {
            continue;
        };

        let forbidden = [h, m, r];
        let Some(arm1_t) = classify_arm(blocks, &cfg, h, t1_lbl, m_lbl, &forbidden) else {
            continue;
        };
        let Some(arm1_f) = classify_arm(blocks, &cfg, h, f1_lbl, m_lbl, &forbidden) else {
            continue;
        };
        let Some(arm2_t) = classify_arm(blocks, &cfg, m, t2_lbl, r_lbl, &forbidden) else {
            continue;
        };
        let Some(arm2_f) = classify_arm(blocks, &cfg, m, f2_lbl, r_lbl, &forbidden) else {
            continue;
        };
        if arm1_t.overlaps(&arm1_f)
            || arm1_t.overlaps(&arm2_t)
            || arm1_t.overlaps(&arm2_f)
            || arm1_f.overlaps(&arm2_t)
            || arm1_f.overlaps(&arm2_f)
            || arm2_t.overlaps(&arm2_f)
        {
            continue;
        }
        let t1_in_lbl = arm1_t.incoming_lbl(h_lbl);
        let f1_in_lbl = arm1_f.incoming_lbl(h_lbl);
        let t1_in_bi = cfg.idx[&t1_in_lbl];
        let f1_in_bi = cfg.idx[&f1_in_lbl];
        if cfg.preds[m].len() != 2
            || !cfg.preds[m].contains(&t1_in_bi)
            || !cfg.preds[m].contains(&f1_in_bi)
        {
            continue;
        }
        let t2_in_lbl = arm2_t.incoming_lbl(m_lbl);
        let f2_in_lbl = arm2_f.incoming_lbl(m_lbl);
        let t2_in_bi = cfg.idx[&t2_in_lbl];
        let f2_in_bi = cfg.idx[&f2_in_lbl];
        if cfg.preds[r].len() != 2
            || !cfg.preds[r].contains(&t2_in_bi)
            || !cfg.preds[r].contains(&f2_in_bi)
        {
            continue;
        }

        // Split `M` into phis1 and body `B`.
        let phi_end = blocks[m]
            .insts
            .iter()
            .position(|ins| (ins[0] & 0xffff) != OP_PHI)
            .unwrap_or(mlen - 2);
        let b_start = phi_end;
        let b_end = mlen - 2;
        if b_end - b_start > MAX_BETWEEN {
            continue;
        }
        if !no_global_writes
            && b_end > b_start
            && (arm_has_non_local_write(blocks, &arm1_t, local_vars)
                || arm_has_non_local_write(blocks, &arm1_f, local_vars))
        {
            continue;
        }
        let mut phi1_map: HashMap<u32, (u32, u32)> = HashMap::default();
        for ins in &blocks[m].insts[..phi_end] {
            if ins.len() != 7 {
                phi1_map.clear();
                break;
            }
            let (mut tv, mut fv) = (0u32, 0u32);
            for &pair in ins[3..].as_chunks::<2>().0 {
                if pair[1] == t1_in_lbl {
                    tv = pair[0];
                } else if pair[1] == f1_in_lbl {
                    fv = pair[0];
                }
            }
            if tv == 0 || fv == 0 {
                phi1_map.clear();
                break;
            }
            phi1_map.insert(ins[2], (tv, fv));
        }
        if phi_end > 0 && phi1_map.is_empty() {
            continue;
        }

        // Partition `B` into `b_pre` (hoisted into `H`) and `b_post` (placed in `R`).
        let b_slice = &blocks[m].insts[b_start..b_end];
        let mut b_defs: HashMap<u32, usize> = HashMap::default();
        for (bi, ins) in b_slice.iter().enumerate() {
            if let Some(id) = def_id_of(ins) {
                b_defs.insert(id, bi);
            }
        }
        let mut need_pre = vec![false; b_slice.len()];
        let mut work: Vec<usize> = Vec::new();
        let mark_uses = |ins: &[u32],
                         b_defs: &HashMap<u32, usize>,
                         need_pre: &mut [bool],
                         work: &mut Vec<usize>| {
            for u in used_ids(ins) {
                if let Some(&idx) = b_defs.get(&u)
                    && !need_pre[idx]
                {
                    need_pre[idx] = true;
                    work.push(idx);
                }
            }
        };
        for &bi in arm2_t.blocks().iter().chain(arm2_f.blocks().iter()) {
            for ins in &blocks[bi].insts {
                mark_uses(ins, &b_defs, &mut need_pre, &mut work);
            }
        }
        for ins in &blocks[r].insts {
            if (ins[0] & 0xffff) != OP_PHI {
                break;
            }
            mark_uses(ins, &b_defs, &mut need_pre, &mut work);
        }
        let mut ok = true;
        while let Some(idx) = work.pop() {
            let ins = &b_slice[idx];
            if !inst_is_hoist_safe(ins, local_vars, var_sc) {
                ok = false;
                break;
            }
            for u in used_ids(ins) {
                if phi1_map.contains_key(&u) {
                    ok = false;
                    break;
                }
                if let Some(&didx) = b_defs.get(&u)
                    && !need_pre[didx]
                {
                    need_pre[didx] = true;
                    work.push(didx);
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        let t2f2_write = (!no_global_writes
            && (arm_has_non_local_write(blocks, &arm2_t, local_vars)
                || arm_has_non_local_write(blocks, &arm2_f, local_vars)))
            || arm_has_local_store(blocks, &arm2_t, local_vars)
            || arm_has_local_store(blocks, &arm2_f, local_vars);
        let mut b_pre: Vec<Vec<u32>> = Vec::new();
        let mut b_post: Vec<Vec<u32>> = Vec::new();
        for (idx, ins) in b_slice.iter().enumerate() {
            if need_pre[idx] {
                b_pre.push(ins.clone());
            } else {
                if t2f2_write && !inst_is_hoist_safe(ins, local_vars, var_sc) {
                    ok = false;
                    break;
                }
                b_post.push(ins.clone());
            }
        }
        if !ok {
            continue;
        }

        // Reject if result would be trivial same-target branch.
        let _ = (arm1_t.entry_lbl(m_lbl), arm1_f.entry_lbl(m_lbl));

        let t_repl: HashMap<u32, u32> = phi1_map.iter().map(|(&k, &(tv, _))| (k, tv)).collect();
        let f_repl: HashMap<u32, u32> = phi1_map.iter().map(|(&k, &(_, fv))| (k, fv)).collect();
        let mut phis1: Vec<Vec<u32>> = blocks[m].insts[..phi_end].to_vec();
        let mut drop_lbls: HashSet<u32> = [m_lbl].into_iter().collect();

        // Stitch both sides.
        let (new_h_t, new_t_exit) =
            stitch_side(blocks, h_lbl, r_lbl, &arm1_t, &arm2_t, &t_repl, &mut drop_lbls);
        let (new_h_f, new_f_exit) =
            stitch_side(blocks, h_lbl, r_lbl, &arm1_f, &arm2_f, &f_repl, &mut drop_lbls);

        // Update H: splice b_pre before OpSelectionMerge, update merge target & branch targets.
        let h_at = blocks[h].insts.len() - 2;
        blocks[h].insts[h_at][1] = r_lbl;
        blocks[h].insts[h_at + 1][2] = new_h_t;
        blocks[h].insts[h_at + 1][3] = new_h_f;
        blocks[h].insts.splice(h_at..h_at, b_pre);

        // Update phis1 incoming labels to the new exits entering R.
        for ins in &mut phis1 {
            for pair in ins[3..].as_chunks_mut::<2>().0 {
                if pair[1] == t1_in_lbl {
                    pair[1] = new_t_exit;
                } else if pair[1] == f1_in_lbl {
                    pair[1] = new_f_exit;
                }
            }
        }
        // Update phis2 in R: remap incoming labels & phi1 operands.
        let r_phi_end = blocks[r]
            .insts
            .iter()
            .position(|ins| (ins[0] & 0xffff) != OP_PHI)
            .unwrap_or(blocks[r].insts.len());
        for ins in &mut blocks[r].insts[..r_phi_end] {
            for pair in ins[3..].as_chunks_mut::<2>().0 {
                if pair[1] == t2_in_lbl {
                    pair[1] = new_t_exit;
                    if let Some(&v) = t_repl.get(&pair[0]) {
                        pair[0] = v;
                    }
                } else if pair[1] == f2_in_lbl {
                    pair[1] = new_f_exit;
                    if let Some(&v) = f_repl.get(&pair[0]) {
                        pair[0] = v;
                    }
                }
            }
        }
        if !phis1.is_empty() {
            let mut new_r = phis1;
            new_r.extend(blocks[r].insts.drain(..r_phi_end));
            new_r.extend(b_post);
            new_r.append(&mut blocks[r].insts);
            blocks[r].insts = new_r;
        } else if !b_post.is_empty() {
            blocks[r].insts.splice(r_phi_end..r_phi_end, b_post);
        }

        blocks.retain(|b| !drop_lbls.contains(&b.label));
        return true;
    }
    false
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FuseStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let facts = super::ir::analyze_fns(&w, &insts, &meta);
    let fns = find_functions(&insts);
    let mut stats = FuseStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    let global_sc = meta.var_storage.clone();
    let mut global_local: HashSet<u32> = HashSet::default();
    for (&vid, &sc) in &meta.var_storage {
        if sc == StorageClass::Function as u32
            || sc == StorageClass::Private as u32
            || sc == StorageClass::Output as u32
        {
            global_local.insert(vid);
        }
    }

    for &(fstart, fend) in &fns {
        let (header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let mut var_sc = global_sc.clone();
        let mut local_vars = global_local.clone();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                if op == OP_VARIABLE && ins.len() >= 4 {
                    var_sc.insert(ins[2], ins[3]);
                    if ins[3] == StorageClass::Function as u32 {
                        local_vars.insert(ins[2]);
                    }
                } else if op == super::ir::OP_CONVERT_U_TO_PTR && ins.len() == 4 {
                    var_sc.insert(ins[2], StorageClass::PhysicalStorageBuffer as u32);
                } else if matches!(
                    op,
                    super::ir::OP_ACCESS_CHAIN | super::ir::OP_IN_BOUNDS_ACCESS_CHAIN
                ) && ins.len() >= 4
                    && let Some(&sc) = var_sc.get(&ins[3])
                {
                    var_sc.insert(ins[2], sc);
                }
            }
        }
        let mut iters = 0usize;
        while iters < 64 {
            if !fuse_one_pass(&mut blocks, &local_vars, &var_sc, facts.no_global_writes) {
                break;
            }
            stats.fused += 1;
            any_changed = true;
            iters += 1;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}
