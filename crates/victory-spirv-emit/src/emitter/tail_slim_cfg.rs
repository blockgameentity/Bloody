//! Structured-CFG simplification for [`super::tail_slim`]:
//! - Constant-condition & same-target `OpBranchConditional` folding.
//! - Trivial `OpPhi` elimination (`phi(x, ..., x)` / `phi(x, ..., self)`).
//! - Unreachable block pruning (updating successor `OpPhi`s cleanly).
//! - Conservative structured-CFG empty-trampoline redirection (only skips
//!   `T: OpBranch %M` when `T` is neither entry nor any merge/continue target
//!   nor a loop header, `M` is not a loop header/merge/continue target, `pred`
//!   does not already branch to `M` and has no duplicate `OpPhi` conflict, and
//!   `pred` is not a merge header itself — strictly preserving SPIR-V
//!   structured nesting for `spirv-val`).

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    ModIr, NO_DOM, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_PHI, OP_SELECTION_MERGE,
    OP_SWITCH, apply_replacements, build_cfg, enc, inst_op, resolve_id, term_succs,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CfgStats {
    pub(super) branches_folded: usize,
    pub(super) phis_folded: usize,
    pub(super) trampolines_bypassed: usize,
    pub(super) blocks_pruned: usize,
}

impl CfgStats {
    pub(super) fn any(self) -> bool {
        self.branches_folded + self.phis_folded + self.trampolines_bypassed + self.blocks_pruned > 0
    }
}

fn replace_term_target(term: &mut [u32], from: u32, to: u32) -> bool {
    let mut changed = false;
    match inst_op(term) {
        OP_BRANCH if term.len() >= 2 => {
            if term[1] == from {
                term[1] = to;
                changed = true;
            }
        }
        OP_BRANCH_CONDITIONAL if term.len() >= 4 => {
            if term[2] == from {
                term[2] = to;
                changed = true;
            }
            if term[3] == from {
                term[3] = to;
                changed = true;
            }
        }
        OP_SWITCH if term.len() >= 3 => {
            if term[2] == from {
                term[2] = to;
                changed = true;
            }
            let mut i = 4;
            while i < term.len() {
                if term[i] == from {
                    term[i] = to;
                    changed = true;
                }
                i += 2;
            }
        }
        _ => {}
    }
    changed
}

fn phi_has_pred(block_insts: &[Vec<u32>], pred_lbl: u32) -> bool {
    for ins in block_insts {
        if inst_op(ins) != OP_PHI {
            break;
        }
        let mut i = 4;
        while i < ins.len() {
            if ins[i] == pred_lbl {
                return true;
            }
            i += 2;
        }
    }
    false
}

fn rewrite_phi_pred(block_insts: &mut [Vec<u32>], from_lbl: u32, to_lbl: u32) {
    for ins in block_insts {
        if inst_op(ins) != OP_PHI {
            break;
        }
        let mut i = 4;
        while i < ins.len() {
            if ins[i] == from_lbl {
                ins[i] = to_lbl;
            }
            i += 2;
        }
    }
}

pub(super) fn run(m: &mut ModIr) -> CfgStats {
    let mut stats = CfgStats::default();
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let const_bool = m.const_bool.clone();

    for f in &mut m.funcs {
        if f.blocks.is_empty() {
            continue;
        }

        // 1. Fold constant-condition / same-target conditional branches.
        for b in &mut f.blocks {
            if let Some(term) = b.insts.last()
                && inst_op(term) == OP_BRANCH_CONDITIONAL
                && term.len() >= 4
            {
                let has_sel_merge = b.insts.len() >= 2
                    && inst_op(&b.insts[b.insts.len() - 2]) == OP_SELECTION_MERGE;
                let has_loop_merge = b.insts.len() >= 2
                    && inst_op(&b.insts[b.insts.len() - 2]) == OP_LOOP_MERGE;
                let chosen = if term[2] == term[3] {
                    Some(term[2])
                } else if let Some(&cv) = const_bool.get(&resolve_id(&repl, term[1])) {
                    Some(if cv { term[2] } else { term[3] })
                } else {
                    None
                };
                if let Some(target) = chosen
                    && !has_loop_merge
                {
                    if has_sel_merge {
                        b.insts.remove(b.insts.len() - 2);
                    }
                    *b.insts.last_mut().unwrap() = enc(OP_BRANCH, &[target]);
                    stats.branches_folded += 1;
                }
            }
        }

        // 2. Collect structured-CFG protected labels (merge/continue/header).
        let mut protected_tramp: HashSet<u32> = HashSet::default();
        let mut loop_or_merge_targets: HashSet<u32> = HashSet::default();
        let mut merge_headers: HashSet<u32> = HashSet::default();
        protected_tramp.insert(f.blocks[0].label);
        for b in &f.blocks {
            for ins in &b.insts {
                match inst_op(ins) {
                    OP_SELECTION_MERGE if ins.len() >= 2 => {
                        protected_tramp.insert(ins[1]);
                        loop_or_merge_targets.insert(ins[1]);
                        merge_headers.insert(b.label);
                    }
                    OP_LOOP_MERGE if ins.len() >= 3 => {
                        protected_tramp.insert(b.label);
                        protected_tramp.insert(ins[1]);
                        protected_tramp.insert(ins[2]);
                        loop_or_merge_targets.insert(b.label);
                        loop_or_merge_targets.insert(ins[1]);
                        loop_or_merge_targets.insert(ins[2]);
                        merge_headers.insert(b.label);
                    }
                    _ => {}
                }
            }
        }

        // 3. Bypass empty single-predecessor trampoline blocks (`pred -> T -> M`)
        //    only when `T` is unprotected, `M` is not a merge/loop/continue target,
        //    and `pred` is an unconditional branch (or conditional without merge
        //    conflict) and not itself a merge header.
        let cfg0 = build_cfg(&f.blocks);
        let mut lbl_to_idx: HashMap<u32, usize> = HashMap::default();
        for (i, b) in f.blocks.iter().enumerate() {
            lbl_to_idx.insert(b.label, i);
        }
        let mut tramps: Vec<(usize, u32, u32)> = Vec::new();
        for (i, b) in f.blocks.iter().enumerate() {
            if b.insts.len() == 1
                && inst_op(&b.insts[0]) == OP_BRANCH
                && b.insts[0].len() == 2
                && !protected_tramp.contains(&b.label)
                && cfg0.preds[i].len() == 1
            {
                let target = b.insts[0][1];
                if target != b.label
                    && !loop_or_merge_targets.contains(&target)
                    && let Some(&mi) = lbl_to_idx.get(&target)
                    && mi != i
                {
                    let pi = cfg0.preds[i][0];
                    let plbl = f.blocks[pi].label;
                    if pi != i
                        && pi != mi
                        && !merge_headers.contains(&plbl)
                        && !term_succs(f.blocks[pi].insts.last().unwrap()).contains(&target)
                        && !phi_has_pred(&f.blocks[mi].insts, plbl)
                    {
                        tramps.push((pi, b.label, target));
                    }
                }
            }
        }
        // Only apply trampolines when the destination isn't itself redirected in
        // the same sweep, avoiding multi-hop OpPhi label skew.
        let mut touched_dest: HashSet<u32> = HashSet::default();
        let mut redirected_from: HashSet<u32> = HashSet::default();
        for (pi, t_lbl, m_lbl) in tramps {
            if redirected_from.contains(&m_lbl)
                || touched_dest.contains(&t_lbl)
                || redirected_from.contains(&f.blocks[pi].label)
            {
                continue;
            }
            let Some(&mi) = lbl_to_idx.get(&m_lbl) else {
                continue;
            };
            let plbl = f.blocks[pi].label;
            if phi_has_pred(&f.blocks[mi].insts, plbl) {
                continue;
            }
            if let Some(term) = f.blocks[pi].insts.last_mut()
                && replace_term_target(term, t_lbl, m_lbl)
            {
                rewrite_phi_pred(&mut f.blocks[mi].insts, t_lbl, plbl);
                redirected_from.insert(t_lbl);
                touched_dest.insert(m_lbl);
                stats.trampolines_bypassed += 1;
            }
        }

        // 4. Prune unreachable blocks and clean successor OpPhis.
        let cfg1 = build_cfg(&f.blocks);
        if cfg1.rpo.len() < f.blocks.len() {
            let mut dead_labels: HashSet<u32> = HashSet::default();
            for (i, b) in f.blocks.iter().enumerate() {
                if cfg1.rpo_pos[i] == NO_DOM {
                    dead_labels.insert(b.label);
                }
            }
            // Keep any label still referenced by a live merge header (defensive).
            let mut live_refs: HashSet<u32> = HashSet::default();
            for (i, b) in f.blocks.iter().enumerate() {
                if cfg1.rpo_pos[i] == NO_DOM {
                    continue;
                }
                for ins in &b.insts {
                    match inst_op(ins) {
                        OP_SELECTION_MERGE if ins.len() >= 2 => {
                            live_refs.insert(ins[1]);
                        }
                        OP_LOOP_MERGE if ins.len() >= 3 => {
                            live_refs.insert(ins[1]);
                            live_refs.insert(ins[2]);
                        }
                        _ => {}
                    }
                }
            }
            dead_labels.retain(|l| !live_refs.contains(l));
            if !dead_labels.is_empty() {
                let before = f.blocks.len();
                f.blocks.retain(|b| !dead_labels.contains(&b.label));
                stats.blocks_pruned += before - f.blocks.len();
            }
        }

        // 4b. Filter every live block's OpPhis against its actual CFG predecessors
        //     (catches both pruned dead blocks AND edges dropped by branch folding
        //     where the predecessor block remained reachable).
        let cfg2 = build_cfg(&f.blocks);
        let block_labels: Vec<u32> = f.blocks.iter().map(|b| b.label).collect();
        for (bi, b) in f.blocks.iter_mut().enumerate() {
            let live_pred_lbls: HashSet<u32> = cfg2.preds[bi]
                .iter()
                .map(|&pi| block_labels[pi])
                .collect();
            for ins in &mut b.insts {
                if inst_op(ins) != OP_PHI {
                    break;
                }
                if ins.len() >= 5 {
                    let mut new_ops = vec![ins[1], ins[2]];
                    let mut j = 3;
                    while j + 1 < ins.len() {
                        if live_pred_lbls.contains(&ins[j + 1]) {
                            new_ops.push(ins[j]);
                            new_ops.push(ins[j + 1]);
                        }
                        j += 2;
                    }
                    if new_ops.len() < ins.len() - 1 && new_ops.len() >= 4 {
                        *ins = enc(OP_PHI, &new_ops);
                    }
                }
            }
        }

        // 5. Trivial OpPhi elimination (`phi(x, ..., x)` or `phi(x, ..., self)`).
        for b in &mut f.blocks {
            b.insts.retain(|ins| {
                if inst_op(ins) != OP_PHI || ins.len() < 5 {
                    return true;
                }
                let res = ins[2];
                let mut unique: Option<u32> = None;
                let mut trivial = true;
                let mut j = 3;
                while j + 1 < ins.len() {
                    let v = resolve_id(&repl, ins[j]);
                    if v != res {
                        match unique {
                            None => unique = Some(v),
                            Some(u) if u == v => {}
                            Some(_) => {
                                trivial = false;
                                break;
                            }
                        }
                    }
                    j += 2;
                }
                if trivial
                    && let Some(u) = unique
                    && u != res
                {
                    repl.insert(res, u);
                    stats.phis_folded += 1;
                    return false;
                }
                true
            });
        }
    }

    apply_replacements(&mut m.funcs, &repl);
    stats
}
