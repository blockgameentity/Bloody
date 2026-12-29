//! Loop-invariant preheader hoisting for [`super::screenprobes_slim_loop`]:
//! hoists pure non-trapping scalar ops and provably-safe `UniformConstant`
//! descriptor `OpAccessChain`/`OpLoad` instructions into dedicated loop preheaders.

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::OP_BRANCH_CONDITIONAL;
use super::ir::{
    FnBlocks, ModInfo, OP_ACCESS_CHAIN, OP_IMAGE, OP_IMAGE_QUERY_SIZE_LOD, OP_IN_BOUNDS_AC,
    OP_LOAD, OP_PHI, OP_SAMPLED_IMAGE, OP_STORE, SC_UNIFORM_CONSTANT,
    for_each_ref_id, inst_def, inst_op, is_pure_op_for_hoist,
};
use super::loop_opt::{LoopRegion, find_structured_loops};

/// Hoists loop-invariant pure ops and provably-safe `UniformConstant` descriptor loads
/// into each loop's dedicated unconditional preheader.
pub(super) fn hoist_invariants(fb: &mut FnBlocks, info: &ModInfo) -> (usize, usize) {
    let mut pure_hoisted = 0usize;
    let mut desc_hoisted = 0usize;
    let mut uc_ptrs: HashSet<u32> = info
        .var_sc
        .iter()
        .filter(|(_, sc)| **sc == SC_UNIFORM_CONSTANT)
        .map(|(&id, _)| id)
        .collect();
    let mut uc_ac_key: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    let mut uc_ac_blk: Vec<(usize, (u32, Vec<u32>))> = Vec::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for iw in body {
            let op = inst_op(iw);
            if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC)
                && iw.len() >= 4
                && uc_ptrs.contains(&iw[3])
            {
                uc_ptrs.insert(iw[2]);
                let key = (iw[3], iw[4..].to_vec());
                uc_ac_key.insert(iw[2], key.clone());
                uc_ac_blk.push((bi, key));
            }
        }
    }
    let mut uc_ac_by_blk: HashMap<usize, Vec<(u32, Vec<u32>)>> = HashMap::new();
    for (bi, key) in &uc_ac_blk {
        uc_ac_by_blk.entry(*bi).or_default().push(key.clone());
    }
    let fn_vars = super::ir::collect_fn_vars(fb);

    // CFG/dominators are invariant under instruction hoisting within existing blocks.
    let lmap = fb.label_map();
    let succs = fb.succs(&lmap);
    let preds = FnBlocks::preds(&succs);
    let (idom, _) = fb.idom(&succs);
    let loops = find_structured_loops(fb);
    for lp in loops {
        let (p, d) = hoist_one_loop(
            fb,
            info,
            &lp,
            &uc_ptrs,
            &uc_ac_key,
            &uc_ac_by_blk,
            &fn_vars,
            &lmap,
            &preds,
            &idom,
        );
        pure_hoisted += p;
        desc_hoisted += d;
    }
    (pure_hoisted, desc_hoisted)
}

#[allow(clippy::too_many_arguments)]
fn hoist_one_loop(
    fb: &mut FnBlocks,
    info: &ModInfo,
    lp: &LoopRegion,
    uc_ptrs: &HashSet<u32>,
    uc_ac_key: &HashMap<u32, (u32, Vec<u32>)>,
    uc_ac_by_blk: &HashMap<usize, Vec<(u32, Vec<u32>)>>,
    fn_vars: &HashSet<u32>,
    lmap: &HashMap<u32, usize>,
    preds: &[Vec<usize>],
    idom: &[usize],
) -> (usize, usize) {
    let mut pure_hoisted = 0usize;
    let mut desc_hoisted = 0usize;
    let mut loop_defs: HashSet<u32> = HashSet::new();
    for &bi in &lp.body {
        for iw in &fb.blocks[bi].1 {
            if let Some(d) = inst_def(iw) {
                loop_defs.insert(d);
            }
        }
    }
    let exit_preds: Vec<usize> =
        preds[lp.merge].iter().copied().filter(|&p| lp.body_set.contains(&p)).collect();
    let must_exec_all_exits = |bi: usize| -> bool {
        bi == lp.header
            || (!exit_preds.is_empty()
                && exit_preds.iter().all(|&ep| FnBlocks::dominates(idom, bi, ep)))
    };
    let must_exec_pure = |bi: usize| -> bool {
        bi == lp.header || FnBlocks::dominates(idom, bi, lp.cont) || must_exec_all_exits(bi)
    };

    // Exact `(base, indices)` keys already accessed along a dominating path (or matching branch arm).
    let mut safe_uc_keys: HashSet<(u32, Vec<u32>)> = HashSet::new();
    for (bi, keys) in uc_ac_by_blk {
        if !lp.body_set.contains(bi) && FnBlocks::dominates(idom, *bi, lp.pre) {
            safe_uc_keys.extend(keys.iter().cloned());
        }
    }
    if preds[lp.pre].len() == 1 {
        let br_blk = preds[lp.pre][0];
        if let Some(br_last) = fb.blocks[br_blk].1.last()
            && inst_op(br_last) == OP_BRANCH_CONDITIONAL
            && br_last.len() >= 4
        {
            let cond = br_last[1];
            let want_true = br_last[2] == fb.blocks[lp.pre].0;
            for (di, (_, dbody)) in fb.blocks.iter().enumerate() {
                if di == br_blk || !FnBlocks::dominates(idom, di, br_blk) {
                    continue;
                }
                if let Some(dlast) = dbody.last()
                    && inst_op(dlast) == OP_BRANCH_CONDITIONAL
                    && dlast.len() >= 4
                    && dlast[1] == cond
                {
                    let target_lbl = if want_true { dlast[2] } else { dlast[3] };
                    if let Some(&arm_bi) = lmap.get(&target_lbl)
                        && let Some(keys) = uc_ac_by_blk.get(&arm_bi)
                    {
                        safe_uc_keys.extend(keys.iter().cloned());
                    }
                }
            }
        }
    }

    let mut hoisted_uc_ptrs: HashSet<u32> = HashSet::new();
    let mut moved: Vec<Vec<u32>> = Vec::new();
    let mut changed_iter = true;
    while changed_iter {
        changed_iter = false;
        for &bi in &lp.body {
            if !must_exec_pure(bi) {
                continue;
            }
            let dom_all = must_exec_all_exits(bi);
            let mut stay = Vec::with_capacity(fb.blocks[bi].1.len());
            for iw in fb.blocks[bi].1.drain(..) {
                let op = inst_op(&iw);
                let Some(def) = inst_def(&iw) else {
                    stay.push(iw);
                    continue;
                };
                if op == OP_PHI
                    || op == OP_IMAGE
                    || op == OP_SAMPLED_IMAGE
                    || op == OP_IMAGE_QUERY_SIZE_LOD
                    || (op == OP_LOAD && iw.len() >= 4 && fn_vars.contains(&iw[3]))
                    || op == OP_STORE
                {
                    stay.push(iw);
                    continue;
                }
                let is_uc_ac = (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC)
                    && iw.len() >= 4
                    && uc_ptrs.contains(&iw[3])
                    && (dom_all || safe_uc_keys.contains(&(iw[3], iw[4..].to_vec())));
                let is_uc_load = op == OP_LOAD
                    && iw.len() >= 4
                    && uc_ptrs.contains(&iw[3])
                    && (dom_all
                        || hoisted_uc_ptrs.contains(&iw[3])
                        || uc_ac_key.get(&iw[3]).is_some_and(|k| safe_uc_keys.contains(k)));
                let is_pure = is_pure_op_for_hoist(op, &iw, info);
                if !(is_uc_ac || is_uc_load || is_pure) {
                    stay.push(iw);
                    continue;
                }
                let mut all_inv = true;
                for_each_ref_id(&iw, |rid| {
                    if loop_defs.contains(&rid) {
                        all_inv = false;
                    }
                });
                if all_inv {
                    loop_defs.remove(&def);
                    if is_uc_ac {
                        hoisted_uc_ptrs.insert(def);
                        desc_hoisted += 1;
                    } else if is_uc_load {
                        desc_hoisted += 1;
                    } else {
                        pure_hoisted += 1;
                    }
                    moved.push(iw);
                    changed_iter = true;
                } else {
                    stay.push(iw);
                }
            }
            fb.blocks[bi].1 = stay;
        }
    }
    if !moved.is_empty() {
        let pre_body = &mut fb.blocks[lp.pre].1;
        let insert_at = pre_body.len().saturating_sub(1);
        pre_body.splice(insert_at..insert_at, moved);
    }
    (pure_hoisted, desc_hoisted)
}
