//! Dominator-edge interval/boolean fact propagation and safe single-block
//! dead-arm bypass for [`super::pixel_pbr_v2`].
//!
//! Along every CFG edge `H -> C` where `H` ends in `OpBranchConditional %cond %T %F`
//! and `C` has unique predecessor `H` (with `T != F`), this pass records exact:
//! - boolean truth facts (`cond == true/false`, decomposed across `OpLogicalAnd`,
//!   `OpLogicalOr`, `OpLogicalNot`),
//! - unsigned `[lo, hi]` intervals and signed `[lo, hi]` intervals for integer
//!   operands of `IEqual`, `INotEqual`, `ULessThan*`, `UGreaterThan*`, `SLessThan*`,
//!   `SGreaterThan*` (eliminating redundant `ptr_check_root_reach` and
//!   `resolve_table_bounds_root` checks!).
//!
//! Inside strictly dominated blocks, implied comparisons fold to `true`/`false`,
//! `OpLogical*` and `OpSelect` collapse, and provably-dead single-block
//! `OpSelectionMerge` arms are cleanly bypassed while preserving structured CFG.

use victory_spirv::det::{HashMap, HashSet};

use super::super::guard_spv::{encode, find_functions, to_words};
use super::ir::{
    FnBlock, ModMeta, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOGICAL_AND, OP_LOGICAL_NOT,
    OP_LOGICAL_OR, OP_LOOP_MERGE, OP_PHI, OP_SELECT, OP_SELECTION_MERGE, OP_VARIABLE, build_cfg,
    rebuild_module, rewrite_inst, scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DomStats {
    pub(super) cmps_folded: usize,
    pub(super) selects_folded: usize,
    pub(super) logic_folded: usize,
    pub(super) arms_bypassed: usize,
}

#[path = "pixel_pbr_v2_dom_facts.rs"]
mod dom_facts;
use self::dom_facts::{Def, Facts, is_int_cmp};

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, DomStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.first_fn >= insts.len() {
        return None;
    }
    let fns = find_functions(&insts);
    let mut stats = DomStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    for &(fstart, fend) in &fns {
        let (mut header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let cfg = build_cfg(&blocks);
        let mut defs: HashMap<u32, Def> = HashMap::default();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                match op {
                    OP_LOGICAL_NOT if ins.len() == 4 => {
                        defs.insert(ins[2], Def::Not(ins[3]));
                    }
                    OP_LOGICAL_AND if ins.len() == 5 => {
                        defs.insert(ins[2], Def::And(ins[3], ins[4]));
                    }
                    OP_LOGICAL_OR if ins.len() == 5 => {
                        defs.insert(ins[2], Def::Or(ins[3], ins[4]));
                    }
                    x if is_int_cmp(x) && ins.len() == 5 && ins[1] == meta.bool_ty => {
                        defs.insert(ins[2], Def::Cmp { op: x, lhs: ins[3], rhs: ins[4] });
                    }
                    _ => {}
                }
            }
        }

        let mut facts = Facts::default();
        let mut repl: HashMap<u32, u32> = HashMap::default();
        let mut fn_changed = false;

        struct Frame {
            bi: usize,
            child_idx: usize,
            mark: usize,
            entered: bool,
        }
        let mut stack = vec![Frame { bi: 0, child_idx: 0, mark: 0, entered: false }];
        while let Some(top) = stack.last_mut() {
            if !top.entered {
                top.entered = true;
                let bi = top.bi;
                top.mark = facts.mark();
                // Derive facts from unique predecessor's conditional edge.
                if cfg.preds[bi].len() == 1 {
                    let p = cfg.preds[bi][0];
                    if let Some(term) = blocks[p].insts.last()
                        && (term[0] & 0xffff) == OP_BRANCH_CONDITIONAL
                        && term.len() >= 4
                        && term[2] != term[3]
                    {
                        let cond = term[1];
                        let my_lbl = blocks[bi].label;
                        if my_lbl == term[2] {
                            facts.assert_bool(cond, true, &defs, &meta, 0);
                        } else if my_lbl == term[3] {
                            facts.assert_bool(cond, false, &defs, &meta, 0);
                        }
                    }
                }
                let mut kept = Vec::with_capacity(blocks[bi].insts.len());
                for mut ins in blocks[bi].insts.drain(..) {
                    if !repl.is_empty() {
                        rewrite_inst(&mut ins, &repl);
                    }
                    let op = ins[0] & 0xffff;
                    if is_int_cmp(op) && ins.len() == 5 && ins[1] == meta.bool_ty {
                        // Only fold 32-bit int comparisons (check consts/ranges safely).
                        if let Some(v) = facts.eval_cmp(op, ins[3], ins[4], &meta) {
                            let cid = meta.bool_const_id(v);
                            if cid != 0 {
                                repl.insert(ins[2], cid);
                                facts.set_bool(ins[2], v);
                                stats.cmps_folded += 1;
                                fn_changed = true;
                                continue;
                            }
                        }
                    } else if op == OP_LOGICAL_NOT && ins.len() == 4 {
                        if let Some(v) = facts.known_bool(ins[3], &meta) {
                            let cid = meta.bool_const_id(!v);
                            if cid != 0 {
                                repl.insert(ins[2], cid);
                                facts.set_bool(ins[2], !v);
                                stats.logic_folded += 1;
                                fn_changed = true;
                                continue;
                            }
                        }
                    } else if op == OP_LOGICAL_AND && ins.len() == 5 {
                        let ka = facts.known_bool(ins[3], &meta);
                        let kb = facts.known_bool(ins[4], &meta);
                        if ka == Some(false) || kb == Some(false) {
                            if meta.const_false != 0 {
                                repl.insert(ins[2], meta.const_false);
                                facts.set_bool(ins[2], false);
                                stats.logic_folded += 1;
                                fn_changed = true;
                                continue;
                            }
                        } else if ka == Some(true) {
                            repl.insert(ins[2], ins[4]);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        } else if kb == Some(true) {
                            repl.insert(ins[2], ins[3]);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                    } else if op == OP_LOGICAL_OR && ins.len() == 5 {
                        let ka = facts.known_bool(ins[3], &meta);
                        let kb = facts.known_bool(ins[4], &meta);
                        if ka == Some(true) || kb == Some(true) {
                            if meta.const_true != 0 {
                                repl.insert(ins[2], meta.const_true);
                                facts.set_bool(ins[2], true);
                                stats.logic_folded += 1;
                                fn_changed = true;
                                continue;
                            }
                        } else if ka == Some(false) {
                            repl.insert(ins[2], ins[4]);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        } else if kb == Some(false) {
                            repl.insert(ins[2], ins[3]);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                    } else if op == OP_SELECT
                        && ins.len() == 6
                        && let Some(v) = facts.known_bool(ins[3], &meta)
                    {
                        let target = if v { ins[4] } else { ins[5] };
                        repl.insert(ins[2], target);
                        stats.selects_folded += 1;
                        fn_changed = true;
                        continue;
                    }
                    kept.push(ins);
                }
                blocks[bi].insts = kept;
            }
            if top.child_idx < cfg.children[top.bi].len() {
                let child = cfg.children[top.bi][top.child_idx];
                top.child_idx += 1;
                stack.push(Frame { bi: child, child_idx: 0, mark: 0, entered: false });
            } else {
                let f = stack.pop().unwrap();
                facts.rollback(f.mark);
            }
        }

        if fn_changed {
            for h in &mut header {
                rewrite_inst(h, &repl);
            }
            for b in &mut blocks {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &repl);
                }
            }
        }

        // Bypass structured 2-way selections whose branch condition folded to a constant.
        let bypassed = bypass_const_selections(&mut blocks, &meta);
        if bypassed > 0 {
            stats.arms_bypassed += bypassed;
            fn_changed = true;
        }

        if fn_changed {
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}

fn bypass_const_selections(blocks: &mut Vec<FnBlock>, meta: &ModMeta) -> usize {
    let n = blocks.len();
    let cfg = build_cfg(blocks);
    let mut bypassed = 0usize;
    let mut dead_blks: HashSet<usize> = HashSet::default();
    let mut dead_lbls: HashSet<u32> = HashSet::default();
    let mut phi_repl: HashMap<u32, u32> = HashMap::default();

    for h in 0..n {
        if dead_blks.contains(&h) || blocks[h].insts.len() < 2 {
            continue;
        }
        let len = blocks[h].insts.len();
        let merge_ins = &blocks[h].insts[len - 2];
        let term = &blocks[h].insts[len - 1];
        if (merge_ins[0] & 0xffff) != OP_SELECTION_MERGE
            || (term[0] & 0xffff) != OP_BRANCH_CONDITIONAL
            || term.len() < 4
        {
            continue;
        }
        let cond = term[1];
        let take_true = if cond == meta.const_true && meta.const_true != 0 {
            true
        } else if cond == meta.const_false && meta.const_false != 0 {
            false
        } else {
            continue;
        };
        let merge_lbl = merge_ins[1];
        let live_lbl = if take_true { term[2] } else { term[3] };
        let dead_lbl = if take_true { term[3] } else { term[2] };
        if live_lbl == dead_lbl {
            continue;
        }
        let Some(&merge_bi) = cfg.idx.get(&merge_lbl) else {
            continue;
        };
        let Some(&dead_bi) = cfg.idx.get(&dead_lbl) else {
            continue;
        };
        if dead_bi == merge_bi || dead_blks.contains(&dead_bi) {
            continue;
        }
        // Require dead arm to be a simple single-block region jumping straight to merge.
        if cfg.preds[dead_bi].len() != 1 || cfg.preds[dead_bi][0] != h {
            continue;
        }
        if cfg.succs[dead_bi].len() != 1 || cfg.succs[dead_bi][0] != merge_bi {
            continue;
        }
        if blocks[dead_bi].insts.iter().any(|i| {
            matches!(i[0] & 0xffff, OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_VARIABLE)
        }) {
            continue;
        }
        // Replace `OpSelectionMerge` + `OpBranchConditional` with `OpBranch live_lbl`.
        blocks[h].insts.pop();
        blocks[h].insts.pop();
        blocks[h].insts.push(encode(OP_BRANCH, &[live_lbl]));
        // Strip dead_lbl from OpPhis in merge_bi; collapse single-entry OpPhis.
        let mut kept_merge = Vec::with_capacity(blocks[merge_bi].insts.len());
        for ins in blocks[merge_bi].insts.drain(..) {
            if (ins[0] & 0xffff) == OP_PHI {
                let mut new_ops = vec![ins[1], ins[2]];
                for &pair in ins[3..].as_chunks::<2>().0 {
                    if pair[1] != dead_lbl {
                        new_ops.push(pair[0]);
                        new_ops.push(pair[1]);
                    }
                }
                if new_ops.len() == 4 {
                    phi_repl.insert(ins[2], new_ops[2]);
                    continue;
                }
                kept_merge.push(encode(OP_PHI, &new_ops));
            } else {
                kept_merge.push(ins);
            }
        }
        blocks[merge_bi].insts = kept_merge;
        dead_blks.insert(dead_bi);
        dead_lbls.insert(dead_lbl);
        bypassed += 1;
    }
    if !dead_lbls.is_empty() {
        blocks.retain(|b| !dead_lbls.contains(&b.label));
    }
    if !phi_repl.is_empty() {
        for b in blocks.iter_mut() {
            for ins in &mut b.insts {
                rewrite_inst(ins, &phi_repl);
            }
        }
    }
    bypassed
}
