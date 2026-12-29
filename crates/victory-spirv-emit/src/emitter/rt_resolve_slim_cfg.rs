//! Structured-CFG trampoline block collapse & single-predecessor straight-line
//! block fusion for [`super::rt_resolve_slim`].
//!
//! Strictly preserves every SPIR-V structured CFG invariant:
//! - Trampolines never have `OpPhi`, are never the entry block, never a merge
//!   or continue target, and never a header.
//! - Bypassing a trampoline into a target with `OpPhi` is allowed only when the
//!   redirected predecessor is not already an incoming edge of that target's
//!   `OpPhi`s (updating the `OpPhi` operands cleanly).
//! - Straight-line fusion merges `P: [..., OpBranch B]` with `B` when `B` is
//!   unprotected, has no `OpPhi`, and has `P` as its sole predecessor.

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH,
};
use super::ir::{FnIr, ModIr, OP_PHI, build_cfg, enc, inst_op};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CfgStats {
    pub(super) trampolines_removed: usize,
    pub(super) blocks_fused: usize,
    pub(super) dead_blocks_removed: usize,
}

impl CfgStats {
    pub(super) fn any(self) -> bool {
        self.trampolines_removed > 0 || self.blocks_fused > 0 || self.dead_blocks_removed > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.trampolines_removed += o.trampolines_removed;
        self.blocks_fused += o.blocks_fused;
        self.dead_blocks_removed += o.dead_blocks_removed;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, CfgStats)> {
    let mut m = ModIr::parse(bytes)?;
    let mut stats = CfgStats::default();
    for f in &mut m.funcs {
        if f.blocks.len() > 2 {
            stats.add(opt_fn(f));
        }
    }
    stats.any().then(|| (m.finish(), stats))
}

fn opt_fn(f: &mut FnIr) -> CfgStats {
    let mut st = CfgStats::default();
    let n = f.blocks.len();
    let l2i: HashMap<u32, usize> = f.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();

    let mut protected: HashSet<u32> = HashSet::default();
    protected.insert(f.blocks[0].0);
    for (_, body) in &f.blocks {
        for inst in body {
            match inst_op(inst) {
                OP_SELECTION_MERGE if inst.len() >= 2 => {
                    protected.insert(inst[1]);
                }
                OP_LOOP_MERGE if inst.len() >= 3 => {
                    protected.insert(inst[1]);
                    protected.insert(inst[2]);
                }
                _ => {}
            }
        }
    }

    // Collect pure forwarding trampolines: `[OpBranch %target]`, unprotected, no OpPhi.
    let mut tramp: HashMap<u32, u32> = HashMap::default();
    for (bi, (lbl, body)) in f.blocks.iter().enumerate() {
        if bi == 0 || protected.contains(lbl) {
            continue;
        }
        if body.len() == 1 && inst_op(&body[0]) == OP_BRANCH && body[0].len() == 2 {
            let tgt = body[0][1];
            if tgt != *lbl {
                tramp.insert(*lbl, tgt);
            }
        }
    }
    // Single-hop trampoline target map for phi-safe rewriting.
    let phi_preds: HashMap<u32, HashSet<u32>> = f
        .blocks
        .iter()
        .filter_map(|(lbl, body)| {
            let p = body.iter().find(|i| inst_op(i) == OP_PHI && i.len() >= 5)?;
            let mut s = HashSet::default();
            let mut k = 4;
            while k < p.len() {
                s.insert(p[k]);
                k += 2;
            }
            Some((*lbl, s))
        })
        .collect();

    let follow = |mut l: u32| -> u32 {
        let mut hops = 0;
        while let Some(&nxt) = tramp.get(&l) {
            if nxt == l || hops >= 32 {
                break;
            }
            l = nxt;
            hops += 1;
        }
        l
    };

    // Pending `(tgt_lbl, old_pred_lbl, new_pred_lbl)` phi additions.
    let mut phi_adds: HashMap<u32, Vec<(u32, u32)>> = HashMap::default();
    let mut redirected_from: HashMap<u32, u32> = HashMap::default();

    if !tramp.is_empty() {
        let (_, preds_init) = build_cfg(&f.blocks);
        for blk in &mut f.blocks {
            let my_lbl = blk.0;
            let Some(term) = blk.1.last() else { continue };
            match inst_op(term) {
                OP_BRANCH if term.len() == 2 => {
                    let old = term[1];
                    let new = follow(old);
                    if new != old && new != my_lbl && !tramp.contains_key(&my_lbl) {
                        if let Some(pp) = phi_preds.get(&new) {
                            // Only bypass single-hop into a phi block when `my_lbl` isn't already a pred
                            // and `old` directly jumps to `new` (so `old` is the exact phi incoming label).
                            if tramp.get(&old) == Some(&new)
                                && !pp.contains(&my_lbl)
                                && !redirected_from.contains_key(&my_lbl)
                                && preds_init[l2i[&old]].len() == 1
                            {
                                blk.1.last_mut().unwrap()[1] = new;
                                phi_adds.entry(new).or_default().push((old, my_lbl));
                                redirected_from.insert(my_lbl, old);
                                st.trampolines_removed += 1;
                            }
                        } else {
                            blk.1.last_mut().unwrap()[1] = new;
                            st.trampolines_removed += 1;
                        }
                    }
                }
                OP_BRANCH_CONDITIONAL if term.len() >= 4 => {
                    let (old_t, old_f) = (term[2], term[3]);
                    let mut new_t = follow(old_t);
                    let mut new_f = follow(old_f);
                    if phi_preds.contains_key(&new_t) {
                        new_t = old_t;
                    }
                    if phi_preds.contains_key(&new_f) {
                        new_f = old_f;
                    }
                    if new_t == new_f && new_t != my_lbl {
                        let body = &mut blk.1;
                        body.pop();
                        if body.last().is_some_and(|i| inst_op(i) == OP_SELECTION_MERGE) {
                            body.pop();
                        }
                        body.push(enc(OP_BRANCH, &[new_t]));
                        st.trampolines_removed += 1;
                    } else if new_t != old_t || new_f != old_f {
                        let t = blk.1.last_mut().unwrap();
                        t[2] = new_t;
                        t[3] = new_f;
                        st.trampolines_removed += 1;
                    }
                }
                OP_SWITCH if term.len() >= 3 => {
                    let old_def = term[2];
                    let new_def = follow(old_def);
                    if new_def != old_def && !phi_preds.contains_key(&new_def) {
                        blk.1.last_mut().unwrap()[2] = new_def;
                        st.trampolines_removed += 1;
                    }
                }
                _ => {}
            }
        }
    }

    // Apply single-pred trampoline label renames inside target OpPhis.
    if !phi_adds.is_empty() {
        for (lbl, body) in &mut f.blocks {
            if let Some(renames) = phi_adds.get(lbl) {
                for inst in body.iter_mut() {
                    if inst_op(inst) != OP_PHI || inst.len() < 5 {
                        break;
                    }
                    let mut k = 4;
                    while k < inst.len() {
                        for &(old_l, new_l) in renames {
                            if inst[k] == old_l {
                                inst[k] = new_l;
                                break;
                            }
                        }
                        k += 2;
                    }
                }
            }
        }
    }

    // Straight-line block fusion: `P: [..., OpBranch B]` where `preds(B) == [P]`,
    // `B` is unprotected, and `B` has no `OpPhi` (unlocks same-block fn-var fwd & GVN!).
    let (succs_f, preds_f) = build_cfg(&f.blocks);
    let mut fused_away = vec![false; n];
    let mut fuse_rename: HashMap<u32, u32> = HashMap::default();
    let mut merge_phi_owner: HashMap<u32, u32> = HashMap::default();
    for bi in 0..n {
        if fused_away[bi] {
            continue;
        }
        let mut cur = bi;
        loop {
            if succs_f[cur].len() != 1 {
                break;
            }
            let Some(term) = f.blocks[bi].1.last() else { break };
            if inst_op(term) != OP_BRANCH || term.len() != 2 {
                break;
            }
            let b_lbl = term[1];
            let Some(&b_idx) = l2i.get(&b_lbl) else { break };
            if b_idx == bi
                || b_idx == 0
                || fused_away[b_idx]
                || protected.contains(&b_lbl)
                || preds_f[b_idx].len() != 1
                || f.blocks[bi]
                    .1
                    .iter()
                    .any(|i| matches!(inst_op(i), OP_SELECTION_MERGE | OP_LOOP_MERGE))
                || f.blocks[b_idx].1.iter().any(|i| inst_op(i) == OP_PHI)
                || f.blocks[b_idx]
                    .1
                    .iter()
                    .any(|i| matches!(inst_op(i), OP_SELECTION_MERGE | OP_LOOP_MERGE))
            {
                break;
            }
            // Also skip fusing if `b_lbl` is referenced by any surviving OpPhi.
            if phi_preds.values().any(|s| s.contains(&b_lbl)) {
                break;
            }
            f.blocks[bi].1.pop();
            let tail = std::mem::take(&mut f.blocks[b_idx].1);
            f.blocks[bi].1.extend(tail);
            fused_away[b_idx] = true;
            fuse_rename.insert(b_lbl, f.blocks[bi].0);
            merge_phi_owner.insert(b_lbl, f.blocks[bi].0);
            cur = b_idx;
            st.blocks_fused += 1;
        }
    }
    let _ = merge_phi_owner;

    // Prune unreachable and fused blocks (keeping any merge/continue label of live headers).
    let (succs, _) = build_cfg(&f.blocks);
    let mut reach = vec![false; n];
    let mut q = VecDeque::new();
    reach[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reach[v] {
                reach[v] = true;
                q.push_back(v);
            }
        }
    }
    let mut live_merge: HashSet<u32> = HashSet::default();
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        if !reach[bi] || fused_away[bi] {
            continue;
        }
        for inst in body {
            match inst_op(inst) {
                OP_SELECTION_MERGE if inst.len() >= 2 => {
                    live_merge.insert(inst[1]);
                }
                OP_LOOP_MERGE if inst.len() >= 3 => {
                    live_merge.insert(inst[1]);
                    live_merge.insert(inst[2]);
                }
                _ => {}
            }
        }
    }
    let mut kept = vec![false; n];
    let mut live_labels = HashSet::default();
    for bi in 0..n {
        if !fused_away[bi] && (reach[bi] || live_merge.contains(&f.blocks[bi].0)) {
            kept[bi] = true;
            live_labels.insert(f.blocks[bi].0);
        }
    }
    let removed = kept.iter().filter(|&&k| !k).count();
    if removed > 0 {
        let mut new_blocks = Vec::with_capacity(n - removed);
        for (bi, blk) in f.blocks.drain(..).enumerate() {
            if kept[bi] {
                new_blocks.push(blk);
            }
        }
        let mut phi_remap: HashMap<u32, u32> = HashMap::default();
        for (_, body) in &mut new_blocks {
            let mut rebuilt = Vec::with_capacity(body.len());
            for inst in body.drain(..) {
                if inst_op(&inst) == OP_PHI && inst.len() >= 5 {
                    let mut ops = vec![inst[1], inst[2]];
                    let mut k = 3;
                    while k + 1 < inst.len() {
                        let lbl = fuse_rename.get(&inst[k + 1]).copied().unwrap_or(inst[k + 1]);
                        if live_labels.contains(&lbl) {
                            ops.push(inst[k]);
                            ops.push(lbl);
                        }
                        k += 2;
                    }
                    if ops.len() == 4 {
                        phi_remap.insert(inst[2], ops[2]);
                        continue;
                    }
                    rebuilt.push(enc(OP_PHI, &ops));
                } else {
                    rebuilt.push(inst);
                }
            }
            *body = rebuilt;
        }
        if !phi_remap.is_empty() {
            for (_, body) in &mut new_blocks {
                for inst in body {
                    super::ir::rewrite_map(inst, &phi_remap);
                }
            }
        }
        f.blocks = new_blocks;
        st.dead_blocks_removed += removed;
    }
    st
}
