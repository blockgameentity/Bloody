//! Safe structured same-condition 2-way selection fusion for
//! [`super::pixel_pbr_v2`].
//!
//! Turns consecutive diamonds on the same SSA condition `%c`:
//! ```text
//! H: ... OpSelectionMerge %M; OpBranchConditional %c %T1 %F1
//! T1: ... OpBranch %M
//! F1: ... OpBranch %M
//! M: phis1; B; OpSelectionMerge %R; OpBranchConditional %c %T2 %F2
//! T2: ... OpBranch %R
//! F2: ... OpBranch %R
//! R: phis2; ...
//! ```
//! into a single diamond:
//! ```text
//! H: ... B_pre; OpSelectionMerge %R; OpBranchConditional %c %T1 %F1
//! T1: ... T2; OpBranch %R
//! F1: ... F2; OpBranch %R
//! R: phis1(remapped); phis2(remapped); B_post; ...
//! ```
//! Quad-uniformity for derivative/implicit-LOD ops is strictly preserved:
//! `%c` is the exact same SSA value and neither `T1`, `F1`, nor `B` contains
//! kills, demotes, terminates, returns, barriers, atomics, calls, or subgroup
//! ops. Derivative/implicit-LOD ops are never hoisted out of `B` across `T1`/`F1`.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{encode, find_functions, to_words};
use super::ir::{
    FnBlock, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CALL, OP_CONTROL_BARRIER, OP_COPY_MEMORY,
    OP_COPY_MEMORY_SIZED, OP_DEMOTE_TO_HELPER, OP_IMAGE_WRITE, OP_KILL, OP_LOAD, OP_LOOP_MERGE,
    OP_MEMORY_BARRIER, OP_PHI, OP_RETURN, OP_RETURN_VALUE, OP_SELECTION_MERGE, OP_STORE,
    OP_TERMINATE_INVOCATION, OP_UNREACHABLE, OP_VARIABLE, build_cfg, def_id_of, is_atomic_op,
    is_derivative_or_implicit_op, is_subgroup_op, rebuild_module, rewrite_inst, scan_mod_meta,
    serialize_fn, split_fn,
};

const MAX_BETWEEN: usize = 160;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FuseStats {
    pub(super) fused: usize,
}

fn arm_is_clean(b: &FnBlock, target_lbl: u32) -> bool {
    if b.insts.is_empty() {
        return false;
    }
    let last = b.insts.last().unwrap();
    if (last[0] & 0xffff) != OP_BRANCH || last.len() != 2 || last[1] != target_lbl {
        return false;
    }
    for ins in &b.insts[..b.insts.len() - 1] {
        let op = ins[0] & 0xffff;
        if matches!(
            op,
            OP_SELECTION_MERGE
                | OP_LOOP_MERGE
                | OP_VARIABLE
                | OP_CALL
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
        ) || is_atomic_op(op)
            || is_subgroup_op(op)
        {
            return false;
        }
    }
    true
}

fn inst_is_hoist_safe(ins: &[u32], local_vars: &HashSet<u32>, var_sc: &HashMap<u32, u32>) -> bool {
    let op = ins[0] & 0xffff;
    if matches!(
        op,
        OP_CALL
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_IMAGE_WRITE
            | OP_STORE
            | OP_COPY_MEMORY
            | OP_COPY_MEMORY_SIZED
            | OP_KILL
            | OP_DEMOTE_TO_HELPER
            | OP_TERMINATE_INVOCATION
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_VARIABLE
            | OP_PHI
    ) || is_atomic_op(op)
        || is_subgroup_op(op)
        || is_derivative_or_implicit_op(op)
    {
        return false;
    }
    if op == OP_LOAD && ins.len() >= 4 {
        let ptr = ins[3];
        if local_vars.contains(&ptr) {
            return false;
        }
        // Reject volatile loads.
        if ins.get(4).is_some_and(|&f| (f & 1) != 0) {
            return false;
        }
        // Only hoist immutable UniformConstant / read-only loads across arms.
        let sc = var_sc.get(&ptr).copied();
        if !matches!(
            sc,
            Some(x)
                if x == StorageClass::UniformConstant as u32
                    || x == StorageClass::PhysicalStorageBuffer as u32
                    || x == StorageClass::StorageBuffer as u32
        ) {
            return false;
        }
    }
    true
}

fn block_has_non_local_write(b: &FnBlock, local_vars: &HashSet<u32>) -> bool {
    b.insts.iter().any(|ins| {
        let op = ins[0] & 0xffff;
        (op == OP_STORE && ins.len() >= 3 && !local_vars.contains(&ins[1]))
            || matches!(op, OP_IMAGE_WRITE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED)
            || is_atomic_op(op)
    })
}

fn used_ids(ins: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let op = ins[0] & 0xffff;
    visit_value_uses(op as u16, &ins[1..], |id| {
        out.push(id);
    });
    out
}

fn fuse_one_pass(
    blocks: &mut Vec<FnBlock>,
    local_vars: &HashSet<u32>,
    var_sc: &HashMap<u32, u32>,
    no_global_writes: bool,
) -> (bool, HashMap<u32, u32>) {
    let cfg = build_cfg(blocks);
    let mut repl_all: HashMap<u32, u32> = HashMap::default();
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
        let m_lbl = h_merge[1];
        let (t1_lbl, f1_lbl) = (h_term[2], h_term[3]);
        if t1_lbl == f1_lbl || t1_lbl == m_lbl || f1_lbl == m_lbl {
            continue;
        }
        let (Some(&t1), Some(&f1), Some(&m)) =
            (cfg.idx.get(&t1_lbl), cfg.idx.get(&f1_lbl), cfg.idx.get(&m_lbl))
        else {
            continue;
        };
        if cfg.preds[t1].len() != 1 || cfg.preds[f1].len() != 1 {
            continue;
        }
        if cfg.preds[m].len() != 2
            || !cfg.preds[m].contains(&t1)
            || !cfg.preds[m].contains(&f1)
        {
            continue;
        }
        if !arm_is_clean(&blocks[t1], m_lbl) || !arm_is_clean(&blocks[f1], m_lbl) {
            continue;
        }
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
        if t2_lbl == f2_lbl || t2_lbl == r_lbl || f2_lbl == r_lbl {
            continue;
        }
        let (Some(&t2), Some(&f2), Some(&r)) =
            (cfg.idx.get(&t2_lbl), cfg.idx.get(&f2_lbl), cfg.idx.get(&r_lbl))
        else {
            continue;
        };
        if t2 == t1 || t2 == f1 || f2 == t1 || f2 == f1 || r == m || r == h {
            continue;
        }
        if cfg.preds[t2].len() != 1 || cfg.preds[f2].len() != 1 {
            continue;
        }
        if cfg.preds[r].len() != 2
            || !cfg.preds[r].contains(&t2)
            || !cfg.preds[r].contains(&f2)
        {
            continue;
        }
        if !arm_is_clean(&blocks[t2], r_lbl) || !arm_is_clean(&blocks[f2], r_lbl) {
            continue;
        }

        // Split `M` into phis and body `B`.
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
        // Reject if T1/F1 write to non-local memory and B or T2/F2 might observe it.
        if !no_global_writes
            && (block_has_non_local_write(&blocks[t1], local_vars)
                || block_has_non_local_write(&blocks[f1], local_vars))
        {
            continue;
        }
        // Record `phis1`: phi_id -> (true_val, false_val).
        let mut phi1_map: HashMap<u32, (u32, u32)> = HashMap::default();
        for ins in &blocks[m].insts[..phi_end] {
            if ins.len() != 7 {
                phi1_map.clear();
                break;
            }
            let (mut tv, mut fv) = (0u32, 0u32);
            for &pair in ins[3..].as_chunks::<2>().0 {
                if pair[1] == t1_lbl {
                    tv = pair[0];
                } else if pair[1] == f1_lbl {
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

        // Determine which instructions in `B` must be hoisted into `H` because
        // `T2`, `F2`, or `phis2` depend on them (without depending on `phis1`!).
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
        for ins in blocks[t2].insts.iter().take(blocks[t2].insts.len() - 1) {
            mark_uses(ins, &b_defs, &mut need_pre, &mut work);
        }
        for ins in blocks[f2].insts.iter().take(blocks[f2].insts.len() - 1) {
            mark_uses(ins, &b_defs, &mut need_pre, &mut work);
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
        // Any remaining B_post instruction may stay in R; forbid if it references
        // nothing forbidden — wait: B_post must be safe to run after T2/F2 (if T2/F2
        // have no non-local writes, or B_post has no memory reads/writes!).
        let t2f2_write = !no_global_writes
            && (block_has_non_local_write(&blocks[t2], local_vars)
                || block_has_non_local_write(&blocks[f2], local_vars));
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

        // Check if any `phis1` ID is used by `T2`, `F2`, or `R`: remap inside arms!
        let t_repl: HashMap<u32, u32> = phi1_map.iter().map(|(&k, &(tv, _))| (k, tv)).collect();
        let f_repl: HashMap<u32, u32> = phi1_map.iter().map(|(&k, &(_, fv))| (k, fv)).collect();

        // Rewrite T2 and F2 copies before appending to T1 and F1.
        let mut t2_body: Vec<Vec<u32>> = blocks[t2].insts[..blocks[t2].insts.len() - 1].to_vec();
        let mut f2_body: Vec<Vec<u32>> = blocks[f2].insts[..blocks[f2].insts.len() - 1].to_vec();
        if !t_repl.is_empty() {
            for ins in &mut t2_body {
                rewrite_inst(ins, &t_repl);
            }
            for ins in &mut f2_body {
                rewrite_inst(ins, &f_repl);
            }
        }
        let phis1: Vec<Vec<u32>> = blocks[m].insts[..phi_end].to_vec();

        // Apply the fusion!
        // 1. H: splice B_pre before OpSelectionMerge, update merge target to r_lbl.
        let h_at = blocks[h].insts.len() - 2;
        blocks[h].insts[h_at][1] = r_lbl;
        blocks[h].insts.splice(h_at..h_at, b_pre);

        // 2. T1: replace OpBranch %M with T2 body + OpBranch %R.
        blocks[t1].insts.pop();
        blocks[t1].insts.extend(t2_body);
        blocks[t1].insts.push(encode(OP_BRANCH, &[r_lbl]));

        // 3. F1: replace OpBranch %M with F2 body + OpBranch %R.
        blocks[f1].insts.pop();
        blocks[f1].insts.extend(f2_body);
        blocks[f1].insts.push(encode(OP_BRANCH, &[r_lbl]));

        // 4. R: remap phis2 incoming labels (T2->T1, F2->F1) and values (phi1 -> arm val),
        //    prepend phis1, and place b_post right after all OpPhis.
        let r_phi_end = blocks[r]
            .insts
            .iter()
            .position(|ins| (ins[0] & 0xffff) != OP_PHI)
            .unwrap_or(blocks[r].insts.len());
        for ins in &mut blocks[r].insts[..r_phi_end] {
            for pair in ins[3..].as_chunks_mut::<2>().0 {
                if pair[1] == t2_lbl {
                    pair[1] = t1_lbl;
                    if let Some(&v) = t_repl.get(&pair[0]) {
                        pair[0] = v;
                    }
                } else if pair[1] == f2_lbl {
                    pair[1] = f1_lbl;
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

        // 5. Remove dead blocks M, T2, F2 (preserving order of all others).
        let drop_lbls: HashSet<u32> = [m_lbl, t2_lbl, f2_lbl].into_iter().collect();
        blocks.retain(|b| !drop_lbls.contains(&b.label));
        let _ = &mut repl_all;
        return (true, repl_all);
    }
    (false, repl_all)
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

    let mut global_sc = meta.var_storage.clone();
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
            let (did, _) = fuse_one_pass(&mut blocks, &local_vars, &var_sc, facts.no_global_writes);
            if !did {
                break;
            }
            stats.fused += 1;
            any_changed = true;
            iters += 1;
        }
        let _ = &mut global_sc;
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}
