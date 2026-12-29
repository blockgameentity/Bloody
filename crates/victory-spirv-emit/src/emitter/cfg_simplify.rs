//! Strict-O(N) late structured-CFG simplification (`VICTORY_CFG_SIMPLIFY`, default on, `=0` off).
//!
//! Performs safe, structured-CFG-preserving cleanup at the end of `post_licm`:
//! 1. **Same-target conditional branch collapse**: `OpSelectionMerge %M _`,
//!    `OpBranchConditional %c %T %T` -> `OpBranch %T` when `%T == %M`.
//! 2. **Trampoline threading**: redirects branches/switches targeting an empty `OpBranch %T` block
//!    (not a merge/continue/header/entry block, and not referenced in any `OpPhi`) straight to `%T`.
//! 3. **Single-predecessor unconditional block merge**: when `A` ends with `OpBranch %B` (no merge
//!    instruction in `A`), `B` has sole predecessor `A`, `B` is not a merge/continue/entry target,
//!    and any `OpPhi` referencing `B` in `B`'s successors can be updated to `A` without creating
//!    duplicate predecessors, merges `B` into `A` (eliminating `OpBranch %B` + `%B = OpLabel`).
//! 4. **Unreachable block removal** (skipping any block referenced as a merge/continue target)
//!    and dead-`OpLabel` annotation cleanup.

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH,
    find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_PHI: u32 = Op::Phi as u32;
const MAX_ROUNDS: usize = 4;

/// Whether `VICTORY_CFG_SIMPLIFY` is on (default on; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_CFG_SIMPLIFY")
}

/// Applies [`run`] in place when enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
    // Last: shorten live ranges in modules that are over the register cliff.
    super::reg_opt::remat::apply(spirv);
}

/// Simplifies structured CFGs across all functions; returns `None` if nothing changed.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut words, mut insts) = to_words(bytes)?;
    let mut changed = false;
    for _ in 0..MAX_ROUNDS {
        match simplify_once_words(&mut words, &insts) {
            Some((next_words, next_insts)) => {
                words = next_words;
                insts = next_insts;
                changed = true;
            }
            None => break,
        }
    }
    changed.then(|| to_bytes(&words))
}

fn index_insts(words: &[u32]) -> Option<Vec<Inst>> {
    let mut out = Vec::with_capacity(words.len() / 3);
    let mut at = 5usize;
    while at < words.len() {
        let head = words[at];
        let len = (head >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return None;
        }
        out.push(Inst { at, len, op: head & 0xffff });
        at += len;
    }
    Some(out)
}

fn switch_targets(o: &[u32]) -> Vec<u32> {
    if o.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(1 + (o.len() - 2) / 2);
    out.push(o[1]);
    for pair in o[2..].as_chunks::<2>().0.iter() {
        out.push(pair[1]);
    }
    out
}

fn simplify_once_words(w: &mut [u32], insts: &[Inst]) -> Option<(Vec<u32>, Vec<Inst>)> {
    let fns = find_functions(insts);
    if fns.is_empty() {
        return None;
    }

    let mut dead = vec![false; insts.len()];
    let mut deleted_labels: HashSet<u32> = HashSet::default();
    let mut any_change = false;
    let mut extra_repl: HashMap<usize, Vec<u32>> = HashMap::default(); // replace inst at idx with words

    for &(fs, fe) in &fns {
        let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
        let mut bi = fs + 1;
        while bi < fe {
            if insts[bi].op == OP_LABEL {
                let lbl = ops_of(w, insts[bi])[0];
                let mut bj = bi + 1;
                while bj < fe && insts[bj].op != OP_LABEL {
                    bj += 1;
                }
                blocks.push((lbl, bi, bj));
                bi = bj;
            } else {
                bi += 1;
            }
        }
        if blocks.len() <= 1 {
            continue;
        }
        let nb = blocks.len();
        let lbl_to_bi: HashMap<u32, usize> =
            blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();

        // Collect protected labels: selection/loop merge targets, loop continue targets, loop headers.
        let mut protected: HashSet<u32> = HashSet::default();
        let mut phi_preds_of_lbl: HashSet<u32> = HashSet::default();
        for &(lbl, bs, be) in &blocks {
            for &inst in &insts[bs + 1..be] {
                let o = ops_of(w, inst);
                match inst.op {
                    OP_SELECTION_MERGE if !o.is_empty() => {
                        protected.insert(o[0]);
                    }
                    OP_LOOP_MERGE if o.len() >= 2 => {
                        protected.insert(lbl);
                        protected.insert(o[0]);
                        protected.insert(o[1]);
                    }
                    OP_PHI if o.len() >= 4 => {
                        for pair in o[2..].as_chunks::<2>().0.iter() {
                            phi_preds_of_lbl.insert(pair[1]);
                        }
                    }
                    _ => {}
                }
            }
        }

        // 1. Fold same-target OpBranchConditional (only when its OpSelectionMerge matches target).
        let mut folded_branch = false;
        for &(_, bs, be) in &blocks {
            if be - bs >= 3 {
                let merge = insts[be - 2];
                let term = insts[be - 1];
                if merge.op == OP_SELECTION_MERGE && term.op == OP_BRANCH_CONDITIONAL {
                    let mo = ops_of(w, merge);
                    let to = ops_of(w, term);
                    if !mo.is_empty() && to.len() >= 3 && to[1] == to[2] && to[1] == mo[0] {
                        dead[be - 2] = true;
                        extra_repl.insert(be - 1, vec![(2u32 << 16) | OP_BRANCH, to[1]]);
                        any_change = true;
                        folded_branch = true;
                    }
                }
            }
        }
        if folded_branch {
            // Recompute CFG cleanly next round after rewriting the terminator.
            continue;
        }

        // Build CFG + predecessor counts (multiplicity aware for duplicate edges).
        let mut preds_count = vec![0usize; nb];
        let mut preds_unique: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (k, &(_, bs, be)) in blocks.iter().enumerate() {
            if be <= bs + 1 {
                continue;
            }
            let term = insts[be - 1];
            let o = ops_of(w, term);
            let mut add = |to: u32| {
                if let Some(&t) = lbl_to_bi.get(&to) {
                    preds_count[t] += 1;
                    if !preds_unique[t].contains(&k) {
                        preds_unique[t].push(k);
                    }
                    if !succs[k].contains(&t) {
                        succs[k].push(t);
                    }
                }
            };
            match term.op {
                OP_BRANCH if !o.is_empty() => add(o[0]),
                OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                    add(o[1]);
                    add(o[2]);
                }
                OP_SWITCH => {
                    for t in switch_targets(o) {
                        add(t);
                    }
                }
                _ => {}
            }
        }

        // 2. Trampoline threading: empty `OpBranch %T` blocks not protected and not in OpPhi.
        let mut tramp: HashMap<u32, u32> = HashMap::default();
        for (k, &(lbl, bs, be)) in blocks.iter().enumerate() {
            if k == 0 || be - bs != 2 || protected.contains(&lbl) || phi_preds_of_lbl.contains(&lbl) {
                continue;
            }
            let term = insts[bs + 1];
            if term.op == OP_BRANCH {
                let tgt = ops_of(w, term)[0];
                if tgt != lbl {
                    tramp.insert(lbl, tgt);
                }
            }
        }
        if !tramp.is_empty() {
            let chase = |mut l: u32| -> u32 {
                let mut steps = 0;
                while let Some(&next) = tramp.get(&l) {
                    if next == l || steps > nb {
                        break;
                    }
                    l = next;
                    steps += 1;
                }
                l
            };
            let mut threaded = false;
            for &(_, bs, be) in &blocks {
                if be <= bs + 1 {
                    continue;
                }
                let term = insts[be - 1];
                let o = &mut w[term.at + 1..term.at + term.len];
                match term.op {
                    OP_BRANCH if !o.is_empty() => {
                        let nt = chase(o[0]);
                        if nt != o[0] {
                            o[0] = nt;
                            threaded = true;
                        }
                    }
                    OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                        let nt = chase(o[1]);
                        let nf = chase(o[2]);
                        if nt != o[1] || nf != o[2] {
                            o[1] = nt;
                            o[2] = nf;
                            threaded = true;
                        }
                    }
                    OP_SWITCH if o.len() >= 2 => {
                        let nd = chase(o[1]);
                        if nd != o[1] {
                            o[1] = nd;
                            threaded = true;
                        }
                        for pair in o[2..].as_chunks_mut::<2>().0.iter_mut() {
                            let nc = chase(pair[1]);
                            if nc != pair[1] {
                                pair[1] = nc;
                                threaded = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if threaded {
                any_change = true;
                continue;
            }
        }

        // 3. Remove unreachable non-protected blocks.
        let mut reachable = vec![false; nb];
        let mut q = VecDeque::new();
        reachable[0] = true;
        q.push_back(0usize);
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    q.push_back(v);
                }
            }
        }
        let mut removed_unreach = false;
        for (k, &(lbl, bs, be)) in blocks.iter().enumerate() {
            if !reachable[k] && !protected.contains(&lbl) && !phi_preds_of_lbl.contains(&lbl) {
                for slot in &mut dead[bs..be] {
                    *slot = true;
                }
                deleted_labels.insert(lbl);
                removed_unreach = true;
                any_change = true;
            }
        }
        if removed_unreach {
            continue;
        }

        // 4. Merge single-predecessor unconditional-OpBranch block `B` into `A`.
        // Note: if `B` is referenced in any OpPhi of its successors, only merge if `B`'s
        // sole predecessor `A` is not already referenced by that OpPhi.
        let mut phi_lbl_owners: HashMap<u32, Vec<usize>> = HashMap::default(); // pred_lbl -> phi inst indices
        let mut phi_sets: HashMap<usize, HashSet<u32>> = HashMap::default();
        for &(_, bs, be) in &blocks {
            #[allow(clippy::needless_range_loop)] for idx in bs + 1..be {
                let inst = insts[idx];
                if inst.op != OP_PHI {
                    break;
                }
                let o = ops_of(w, inst);
                if o.len() >= 4 {
                    let mut set = HashSet::default();
                    for pair in o[2..].as_chunks::<2>().0.iter() {
                        set.insert(pair[1]);
                        phi_lbl_owners.entry(pair[1]).or_default().push(idx);
                    }
                    phi_sets.insert(idx, set);
                }
            }
        }

        let mut merged_any = false;
        let mut touched: HashSet<usize> = HashSet::default();
        let mut phi_alias: HashMap<u32, u32> = HashMap::default();
        for (a, &(a_lbl, a_bs, a_be)) in blocks.iter().enumerate() {
            if !reachable[a] || touched.contains(&a) || a_be <= a_bs + 1 {
                continue;
            }
            // Must be unconditional OpBranch with no OpSelectionMerge/OpLoopMerge.
            let a_term = insts[a_be - 1];
            if a_term.op != OP_BRANCH {
                continue;
            }
            if a_be - a_bs >= 3
                && matches!(insts[a_be - 2].op, OP_SELECTION_MERGE | OP_LOOP_MERGE)
            {
                continue;
            }
            let b_lbl = ops_of(w, a_term)[0];
            let Some(&b) = lbl_to_bi.get(&b_lbl) else { continue };
            if b == 0 || b == a || touched.contains(&b) || !reachable[b] {
                continue;
            }
            if preds_count[b] != 1 || preds_unique[b] != [a] || protected.contains(&b_lbl) {
                continue;
            }
            // Check every OpPhi referencing `b_lbl` does not already reference `a_lbl`.
            let phi_ok = phi_lbl_owners
                .get(&b_lbl)
                .map(|owners| {
                    owners.iter().all(|&pi| {
                        phi_sets.get(&pi).is_none_or(|s| !s.contains(&a_lbl))
                    })
                })
                .unwrap_or(true);
            if !phi_ok {
                continue;
            }
            let (_, b_bs, b_be) = blocks[b];
            // Single-pred OpPhis at top of B fold directly to their value operand.
            let mut local_phis: Vec<(usize, u32, u32)> = Vec::new();
            let mut phi_bad = false;
            #[allow(clippy::needless_range_loop)] for idx in b_bs + 1..b_be {
                let inst = insts[idx];
                if inst.op != OP_PHI {
                    break;
                }
                let o = ops_of(w, inst);
                if o.len() == 4 && o[3] == a_lbl {
                    local_phis.push((idx, o[1], o[2]));
                } else {
                    phi_bad = true;
                    break;
                }
            }
            if phi_bad {
                continue;
            }
            // Check layout: we can only merge cleanly by erasing `OpBranch %B` and `B = OpLabel`
            // when `B` immediately follows `A` in instruction stream order!
            if b_bs != a_be {
                continue;
            }
            for (pidx, pid, pval) in local_phis {
                phi_alias.insert(pid, pval);
                dead[pidx] = true;
            }
            // Rewrite OpPhi incoming label `b_lbl` -> `a_lbl`.
            if let Some(owners) = phi_lbl_owners.get(&b_lbl) {
                for &pi in owners {
                    let pinst = insts[pi];
                    let po = &mut w[pinst.at + 1..pinst.at + pinst.len];
                    for pair in po[2..].as_chunks_mut::<2>().0.iter_mut() {
                        if pair[1] == b_lbl {
                            pair[1] = a_lbl;
                        }
                    }
                    if let Some(s) = phi_sets.get_mut(&pi) {
                        s.remove(&b_lbl);
                        s.insert(a_lbl);
                    }
                }
            }
            dead[a_be - 1] = true; // OpBranch %B
            dead[b_bs] = true; // %B = OpLabel
            deleted_labels.insert(b_lbl);
            touched.insert(a);
            touched.insert(b);
            merged_any = true;
            any_change = true;
        }
        if merged_any && !phi_alias.is_empty() {
            for idx in fs..=fe {
                if dead[idx] {
                    continue;
                }
                let inst = insts[idx];
                let ops = &mut w[inst.at + 1..inst.at + inst.len];
                rewrite_values(inst.op, ops, |mut id| {
                    while let Some(&n) = phi_alias.get(&id) {
                        if n == id {
                            break;
                        }
                        id = n;
                    }
                    id
                });
            }
        }
    }

    if !any_change {
        return None;
    }

    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (idx, &inst) in insts.iter().enumerate() {
        if dead[idx] {
            continue;
        }
        if is_id_annotation(inst.op)
            && let Some(&tgt) = ops_of(w, inst).first()
            && deleted_labels.contains(&tgt)
        {
            continue;
        }
        if let Some(repl) = extra_repl.get(&idx) {
            out.extend_from_slice(repl);
        } else {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
    }
    let next_insts = index_insts(&out)?;
    Some((out, next_insts))
}
