//! Hot-loop optimizations for [`super::screenprobes_slim`]:
//! 1. **Structured loop-invariant `if` unswitching** (`unswitch_loops`):
//!    For a structured `OpLoopMerge` loop containing an `OpSelectionMerge` diamond
//!    whose condition is strictly loop-invariant and whose two single-block arms
//!    perform only pure ops / `UniformConstant` descriptor loads / explicit-LOD
//!    image reads (no barriers, atomics, calls, global stores, or implicit
//!    derivatives), duplicates the loop into two mutually exclusive branches on
//!    `%cond`:
//!    - eliminates the per-iteration `OpBranchConditional %cond` and merge `OpPhi`,
//!    - isolates each branch's `UniformConstant` descriptor load so it can be
//!      hoisted cleanly out of the loop!
//!
//!    Strictly sound across wave32 and wave64 (no cross-lane ops or barriers in
//!    the loop, so diverging lanes into the two clones is always legal).
//! 2. **Loop-invariant preheader hoisting** (`hoist_invariants`):
//!    Hoists pure non-trapping loop-invariant scalar ops AND loop-invariant
//!    `UniformConstant` `OpAccessChain` / `OpLoad` descriptor loads (when
//!    unconditional in the loop body, e.g., right after unswitching!) into the
//!    loop's dedicated unconditional preheader.
//!    Note: keeps `OpImage` / `OpSampledImage` inside their consuming block to
//!    satisfy Vulkan SPIR-V standalone rules.

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE,
};
use super::hoist::hoist_invariants;
use super::ir::{
    FnBlocks, ModInfo, OP_ACCESS_CHAIN, OP_CALL, OP_CONTROL_BARRIER, OP_IMAGE_FETCH,
    OP_IMAGE_GATHER, OP_IMAGE_SAMPLE_EXP, OP_IMAGE_WRITE, OP_IN_BOUNDS_AC, OP_LOAD,
    OP_MEMORY_BARRIER, OP_PHI, OP_RETURN, OP_RETURN_VALUE, clone_inst_remapped, enc,
    for_each_ref_id, inst_def, inst_op, is_atomic_op, remap_labels, remap_value_ids,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoopStats {
    pub(crate) loops_unswitched: usize,
    pub(crate) inv_hoisted: usize,
    pub(crate) desc_hoisted: usize,
}

impl LoopStats {
    pub(crate) fn any(self) -> bool {
        self.loops_unswitched + self.inv_hoisted + self.desc_hoisted > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.loops_unswitched += o.loops_unswitched;
        self.inv_hoisted += o.inv_hoisted;
        self.desc_hoisted += o.desc_hoisted;
    }
}

pub(super) fn run(bytes: &[u8], do_unswitch: bool, allow_spec: bool) -> Option<(Vec<u8>, LoopStats)> {
    let (mut info, ranges) = ModInfo::parse(bytes)?;
    let mut fn_words = Vec::with_capacity(ranges.len());
    let mut total = LoopStats::default();
    for (s, e) in ranges {
        let mut fb = FnBlocks::split(&info.words[s..e])?;
        if fb.blocks.len() >= 4 {
            if do_unswitch {
                total.loops_unswitched += unswitch_one_level(&mut fb, &mut info);
            }
            let (h, d) = hoist_invariants(&mut fb, &mut info, allow_spec);
            total.inv_hoisted += h;
            total.desc_hoisted += d;
        }
        fn_words.push(fb.into_words());
    }
    total.any().then(|| (info.finish(fn_words), total))
}

pub(super) struct LoopRegion {
    pub(super) header: usize,
    pub(super) pre: usize,
    pub(super) merge: usize,
    pub(super) cont: usize,
    pub(super) body: Vec<usize>,
    pub(super) body_set: HashSet<usize>,
}

pub(super) fn find_structured_loops(fb: &FnBlocks) -> Vec<LoopRegion> {
    let lmap = fb.label_map();
    let succs = fb.succs(&lmap);
    let preds = FnBlocks::preds(&succs);
    let (idom, _) = fb.idom(&succs);
    let mut loops = Vec::new();

    for (hi, (_, body)) in fb.blocks.iter().enumerate() {
        if idom[hi] == usize::MAX {
            continue;
        }
        let Some(lm) = body.iter().find(|iw| inst_op(iw) == OP_LOOP_MERGE && iw.len() >= 3) else {
            continue;
        };
        let (Some(&merge), Some(&cont)) = (lmap.get(&lm[1]), lmap.get(&lm[2])) else {
            continue;
        };
        let mut bset = HashSet::default();
        let mut q = VecDeque::new();
        bset.insert(hi);
        q.push_back(hi);
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if v != merge && !bset.contains(&v) && FnBlocks::dominates(&idom, hi, v) {
                    bset.insert(v);
                    q.push_back(v);
                }
            }
        }
        let outside: Vec<usize> =
            preds[hi].iter().copied().filter(|&p| idom[p] != usize::MAX && !bset.contains(&p)).collect();
        if outside.len() != 1 {
            continue;
        }
        let pre = outside[0];
        if succs[pre].len() != 1 || succs[pre][0] != hi {
            continue;
        }
        if fb.blocks[pre].1.iter().any(|iw| matches!(inst_op(iw), OP_SELECTION_MERGE | OP_LOOP_MERGE)) {
            continue;
        }
        let mut bvec: Vec<usize> = bset.iter().copied().collect();
        bvec.sort_unstable();
        loops.push(LoopRegion { header: hi, pre, merge, cont, body: bvec, body_set: bset });
    }
    // Innermost first.
    loops.sort_by_key(|l| (l.body.len(), l.header));
    loops
}

fn is_barrier_call_or_cross_lane(op: u32) -> bool {
    op == OP_CALL
        || op == OP_CONTROL_BARRIER
        || op == OP_MEMORY_BARRIER
        || op == OP_IMAGE_WRITE
        || op == OP_RETURN
        || op == OP_RETURN_VALUE
        || is_atomic_op(op)
        || (Op::GroupNonUniformElect as u32..=Op::GroupNonUniformQuadSwap as u32).contains(&op)
        || op == Op::GroupNonUniformBallot as u32
        || op == Op::GroupNonUniformBroadcastFirst as u32
        || op == Op::ImageSampleImplicitLod as u32
        || op == Op::ImageSampleDrefImplicitLod as u32
        || op == Op::ImageSampleProjImplicitLod as u32
        || op == Op::DPdx as u32
        || op == Op::DPdy as u32
        || op == Op::Fwidth as u32
}

/// Checks if a loop body contains a single-level loop-invariant two-arm `if (cond) { A } else { B }`
/// worth unswitching (at least one arm loads a `UniformConstant` descriptor or runs an image op).
fn find_unswitch_candidate(
    fb: &FnBlocks,
    lp: &LoopRegion,
    info: &ModInfo,
) -> Option<(u32, usize, usize, usize, usize)> {
    // Cap loop clone size to avoid instruction bloat.
    let total_insts: usize = lp.body.iter().map(|&bi| fb.blocks[bi].1.len()).sum();
    if total_insts > 160 || lp.body.len() > 24 {
        return None;
    }
    let lmap = fb.label_map();
    let succs = fb.succs(&lmap);
    let preds = FnBlocks::preds(&succs);
    let mut defs_in_loop = HashSet::default();
    for &bi in &lp.body {
        for iw in &fb.blocks[bi].1 {
            let op = inst_op(iw);
            if is_barrier_call_or_cross_lane(op) {
                return None;
            }
            if op == OP_LOOP_MERGE
                && (bi != lp.header
                    || iw.len() < 3
                    || !lmap.get(&iw[2]).is_some_and(|&ci| lp.body_set.contains(&ci)))
            {
                return None;
            }
            if op == OP_SELECTION_MERGE
                && (iw.len() < 2
                    || !lmap.get(&iw[1]).is_some_and(|&mi| lp.body_set.contains(&mi)))
            {
                return None;
            }
            if let Some(d) = inst_def(iw) {
                defs_in_loop.insert(d);
            }
        }
    }
    // Ensure no value defined inside `lp.body_set` escapes outside `lp.body_set` except
    // through `OpPhi` instructions at the start of `lp.merge` (loop-closed SSA).
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        if lp.body_set.contains(&bi) {
            continue;
        }
        let mut escapes = false;
        for iw in body {
            if bi == lp.merge && inst_op(iw) == OP_PHI {
                continue;
            }
            for_each_ref_id(iw, |rid| {
                if defs_in_loop.contains(&rid) {
                    escapes = true;
                }
            });
            if escapes {
                return None;
            }
        }
    }
    // Check that the merge block only has exit predecessors from inside `lp.body_set`.
    if preds[lp.merge].iter().any(|&p| !lp.body_set.contains(&p)) {
        return None;
    }
    // Look for `bi` ending in SelectionMerge %m; BranchConditional %cond %t %f with %cond invariant.
    for &bi in &lp.body {
        let b = &fb.blocks[bi].1;
        if b.len() < 2 {
            continue;
        }
        let sm = &b[b.len() - 2];
        let br = &b[b.len() - 1];
        if inst_op(sm) != OP_SELECTION_MERGE || inst_op(br) != OP_BRANCH_CONDITIONAL || br.len() < 4 {
            continue;
        }
        let cond = br[1];
        if defs_in_loop.contains(&cond) {
            continue;
        }
        let (Some(&ti), Some(&fi), Some(&mi)) = (lmap.get(&br[2]), lmap.get(&br[3]), lmap.get(&sm[1])) else {
            continue;
        };
        if ti == fi || ti == mi || fi == mi {
            continue;
        }
        if !lp.body_set.contains(&ti) || !lp.body_set.contains(&fi) || !lp.body_set.contains(&mi) {
            continue;
        }
        if preds[ti].len() != 1 || preds[fi].len() != 1 {
            continue;
        }
        let (tb, fbb) = (&fb.blocks[ti].1, &fb.blocks[fi].1);
        if tb.is_empty()
            || fbb.is_empty()
            || inst_op(tb.last().unwrap()) != OP_BRANCH
            || inst_op(fbb.last().unwrap()) != OP_BRANCH
            || tb.last().unwrap()[1] != fb.blocks[mi].0
            || fbb.last().unwrap()[1] != fb.blocks[mi].0
        {
            continue;
        }
        let is_profitable_arm = |body: &[Vec<u32>]| {
            body.iter().any(|iw| {
                let op = inst_op(iw);
                op == OP_IMAGE_SAMPLE_EXP
                    || op == OP_IMAGE_FETCH
                    || op == OP_IMAGE_GATHER
                    || (op == OP_LOAD
                        && iw.len() >= 4
                        && info.is_uniform_constant_ptr(iw[3]))
                    || ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC)
                        && iw.len() >= 4
                        && info.is_uniform_constant_ptr(iw[3]))
            })
        };
        if is_profitable_arm(tb) || is_profitable_arm(fbb) {
            return Some((cond, bi, ti, fi, mi));
        }
    }
    None
}

struct CloneSpec {
    branch_blk: usize,
    keep_arm: usize,
    drop_arm: usize,
    arm_merge: usize,
    pre_lbl: u32,
    join_lbl: u32,
}

struct ClonedSide {
    blocks: Vec<(u32, Vec<Vec<u32>>)>,
    hdr_lbl: u32,
    exit_lbl: u32,
    exit_phi_pairs: Vec<(u32, u32)>,
}

fn clone_loop_side(fb: &FnBlocks, lp: &LoopRegion, info: &mut ModInfo, spec: CloneSpec) -> ClonedSide {
    let CloneSpec { branch_blk, keep_arm, drop_arm, arm_merge, pre_lbl, join_lbl } = spec;
    let keep_lbl = fb.blocks[keep_arm].0;
    let drop_lbl = fb.blocks[drop_arm].0;
    let orig_merge_lbl = fb.blocks[lp.merge].0;
    let orig_pre_lbl = fb.blocks[lp.pre].0;
    let orig_hdr_lbl = fb.blocks[lp.header].0;

    // Assign fresh IDs for every label and every defined value inside `lp.body` (except `drop_arm`).
    let mut id_map: HashMap<u32, u32> = HashMap::default();
    let mut lbl_map: HashMap<u32, u32> = HashMap::default();
    for &bi in &lp.body {
        if bi == drop_arm {
            for iw in &fb.blocks[bi].1 {
                if let Some(d) = inst_def(iw) {
                    info.drop_decos.insert(d);
                }
            }
            continue;
        }
        let nl = info.fresh_id();
        lbl_map.insert(fb.blocks[bi].0, nl);
        id_map.insert(fb.blocks[bi].0, nl);
        for iw in &fb.blocks[bi].1 {
            if let Some(d) = inst_def(iw) {
                let nd = info.fresh_id();
                id_map.insert(d, nd);
                info.drop_decos.insert(d);
                info.copy_decos(d, nd);
            }
        }
    }
    let exit_lbl = info.fresh_id();
    lbl_map.insert(orig_pre_lbl, pre_lbl);
    lbl_map.insert(orig_merge_lbl, exit_lbl);

    // Collect exit phis from the original merge block so we can materialize them in `exit_lbl`.
    let mut exit_phi_pairs: Vec<(u32, u32)> = Vec::new();
    let mut exit_body = Vec::new();
    for iw in &fb.blocks[lp.merge].1 {
        if inst_op(iw) != OP_PHI || iw.len() < 5 {
            break;
        }
        let mut ni = vec![iw[0], iw[1], info.fresh_id()];
        let mut j = 3;
        while j + 1 < iw.len() {
            let v = iw[j];
            let pred = iw[j + 1];
            let nv = id_map.get(&v).copied().unwrap_or(v);
            let np = lbl_map.get(&pred).copied().unwrap_or(pred);
            ni.push(nv);
            ni.push(np);
            j += 2;
        }
        ni[0] = ((ni.len() as u32) << 16) | OP_PHI;
        exit_phi_pairs.push((iw[2], ni[2]));
        exit_body.push(ni);
    }
    exit_body.push(enc(OP_BRANCH, &[join_lbl]));

    // Clone blocks, rewriting `branch_blk` to fall directly into `keep_arm`, and simplifying `arm_merge` phis.
    let mut cloned = Vec::with_capacity(lp.body.len());
    for &bi in &lp.body {
        if bi == drop_arm {
            continue;
        }
        let new_lbl = lbl_map[&fb.blocks[bi].0];
        let mut new_body = Vec::with_capacity(fb.blocks[bi].1.len());
        let src_body = &fb.blocks[bi].1;
        for (ii, iw) in src_body.iter().enumerate() {
            // Drop SelectionMerge + replace BranchConditional at `branch_blk`.
            if bi == branch_blk && ii == src_body.len() - 2 && inst_op(iw) == OP_SELECTION_MERGE {
                continue;
            }
            if bi == branch_blk && ii == src_body.len() - 1 && inst_op(iw) == OP_BRANCH_CONDITIONAL {
                new_body.push(enc(OP_BRANCH, &[lbl_map[&keep_lbl]]));
                continue;
            }
            // Strip dropped arm incoming edges from OpPhis in `arm_merge`.
            if bi == arm_merge && inst_op(iw) == OP_PHI && iw.len() >= 5 {
                let mut kept = Vec::new();
                let mut j = 3;
                while j + 1 < iw.len() {
                    if iw[j + 1] != drop_lbl {
                        kept.push((iw[j], iw[j + 1]));
                    }
                    j += 2;
                }
                if kept.len() == 1 {
                    let nv = id_map.get(&kept[0].0).copied().unwrap_or(kept[0].0);
                    let np = lbl_map[&kept[0].1];
                    new_body.push(enc(OP_PHI, &[iw[1], id_map[&iw[2]], nv, np]));
                    continue;
                }
            }
            let mut ni = clone_inst_remapped(iw, &id_map);
            remap_labels(&mut ni, &lbl_map);
            new_body.push(ni);
        }
        cloned.push((new_lbl, new_body));
    }
    cloned.push((exit_lbl, exit_body));
    let hdr_lbl = lbl_map[&orig_hdr_lbl];
    ClonedSide { blocks: cloned, hdr_lbl, exit_lbl, exit_phi_pairs }
}

fn unswitch_one_level(fb: &mut FnBlocks, info: &mut ModInfo) -> usize {
    let loops = find_structured_loops(fb);
    for lp in loops {
        let Some((cond, branch_blk, ti, fi, mi)) = find_unswitch_candidate(fb, &lp, info) else {
            continue;
        };
        let pre_t_lbl = info.fresh_id();
        let pre_f_lbl = info.fresh_id();
        let join_lbl = info.fresh_id();

        let ClonedSide { blocks: blocks_t, hdr_lbl: hdr_t, exit_lbl: exit_t, exit_phi_pairs: phis_t } =
            clone_loop_side(
                fb,
                &lp,
                info,
                CloneSpec { branch_blk, keep_arm: ti, drop_arm: fi, arm_merge: mi, pre_lbl: pre_t_lbl, join_lbl },
            );
        let ClonedSide { blocks: blocks_f, hdr_lbl: hdr_f, exit_lbl: exit_f, exit_phi_pairs: phis_f } =
            clone_loop_side(
                fb,
                &lp,
                info,
                CloneSpec { branch_blk, keep_arm: fi, drop_arm: ti, arm_merge: mi, pre_lbl: pre_f_lbl, join_lbl },
            );

        // Build `join_lbl` block: merge exit phis from `exit_t`/`exit_f`, then carry the rest of `lp.merge`.
        let mut join_body = Vec::new();
        for ((orig_id, vt), (_, vf)) in phis_t.iter().zip(phis_f.iter()) {
            let orig_ty = fb.blocks[lp.merge]
                .1
                .iter()
                .find(|iw| inst_op(iw) == OP_PHI && iw[2] == *orig_id)
                .map(|iw| iw[1])
                .unwrap();
            join_body.push(enc(OP_PHI, &[orig_ty, *orig_id, *vt, exit_t, *vf, exit_f]));
        }
        for iw in &fb.blocks[lp.merge].1 {
            if inst_op(iw) != OP_PHI {
                join_body.push(iw.clone());
            }
        }

        // Update any block outside `lp` that had `OpPhi` referencing `lp.merge` -> `join_lbl`.
        let old_merge_lbl = fb.blocks[lp.merge].0;
        let merge_remap: HashMap<u32, u32> = [(old_merge_lbl, join_lbl)].into_iter().collect();

        // Replace `lp.pre`'s terminator with `OpSelectionMerge join_lbl; OpBranchConditional cond pre_t pre_f`.
        let pre_body = &mut fb.blocks[lp.pre].1;
        pre_body.pop();
        pre_body.push(enc(OP_SELECTION_MERGE, &[join_lbl, 0]));
        pre_body.push(enc(OP_BRANCH_CONDITIONAL, &[cond, pre_t_lbl, pre_f_lbl]));

        // Assemble new block list cleanly in structured CFG order.
        let mut new_blocks = Vec::with_capacity(fb.blocks.len() + blocks_t.len() + blocks_f.len() + 4);
        let skip: HashSet<usize> = lp.body_set.iter().copied().chain(std::iter::once(lp.merge)).collect();
        let mut blocks_t = Some(blocks_t);
        let mut blocks_f = Some(blocks_f);
        let mut join_body = Some(join_body);
        for (bi, blk) in fb.blocks.drain(..).enumerate() {
            if bi == lp.pre {
                new_blocks.push(blk);
                new_blocks.push((pre_t_lbl, vec![enc(OP_BRANCH, &[hdr_t])]));
                new_blocks.extend(blocks_t.take().unwrap());
                new_blocks.push((pre_f_lbl, vec![enc(OP_BRANCH, &[hdr_f])]));
                new_blocks.extend(blocks_f.take().unwrap());
                new_blocks.push((join_lbl, join_body.take().unwrap()));
            } else if !skip.contains(&bi) {
                let (l, mut b) = blk;
                for iw in &mut b {
                    if inst_op(iw) == OP_PHI {
                        remap_labels(iw, &merge_remap);
                    }
                }
                new_blocks.push((l, b));
            }
        }
        fb.blocks = new_blocks;
        // Collapse single-entry `OpPhi`s created inside `arm_merge_t` and `arm_merge_f`.
        let mut phi_alias: HashMap<u32, u32> = HashMap::default();
        for (_, body) in &fb.blocks {
            for iw in body {
                if inst_op(iw) == OP_PHI && iw.len() == 5 && iw[2] != iw[3] {
                    phi_alias.insert(iw[2], iw[3]);
                }
            }
        }
        if !phi_alias.is_empty() {
            for (_, body) in &mut fb.blocks {
                body.retain(|iw| !(inst_op(iw) == OP_PHI && iw.len() == 5 && phi_alias.contains_key(&iw[2])));
                for iw in body.iter_mut() {
                    remap_value_ids(iw, &phi_alias);
                }
            }
        }
        let _ = lp.cont;
        // At most one unswitch per call keeps clone growth strictly bounded.
        return 1;
    }
    0
}
