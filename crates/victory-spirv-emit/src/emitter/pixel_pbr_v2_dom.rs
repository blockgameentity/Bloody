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
    FnBlock, GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, ModMeta, OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_BITWISE_XOR, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_EXT_INST, OP_IADD,
    OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_NOT, OP_PHI,
    OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL,
    OP_UGREATER_EQUAL, OP_ULESS_THAN, OP_VARIABLE, build_cfg, rebuild_module, rewrite_inst,
    scan_mod_meta, serialize_fn, split_fn,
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
        // `no_wrap_add[res] = (a, b)` when `res = a + b` is proven not to wrap u32.
        let mut no_wrap_add: HashMap<u32, (u32, u32)> = HashMap::default();
        let mut not_of: HashMap<u32, u32> = HashMap::default();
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
                    let is_i32_ty = ins.len() >= 3
                        && (ins[1] == meta.u32_ty || ins[1] == meta.i32_ty);

                    // Record definition-based unsigned/signed range facts & fold identities.
                    if is_i32_ty && ins.len() == 5 && op == OP_BITWISE_AND {
                        let (a, b) = (ins[3], ins[4]);
                        let ca = meta.const_int_bits(a);
                        let cb = meta.const_int_bits(b);
                        if ca == Some(0) || cb == Some(0) {
                            let z = if ca == Some(0) { a } else { b };
                            repl.insert(ins[2], z);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        } else if ca == Some(u32::MAX) || cb == Some(u32::MAX) || a == b {
                            let x = if ca == Some(u32::MAX) { b } else { a };
                            repl.insert(ins[2], x);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                        if let Some(mask) = ca.or(cb) {
                            let other = if cb.is_some() { a } else { b };
                            let (_, ohi) = facts.u_bounds(other, &meta);
                            facts.tighten_u(ins[2], 0, mask.min(ohi));
                            if mask <= i32::MAX as u32 {
                                facts.tighten_s(ins[2], 0, mask.min(ohi) as i32);
                            }
                        }
                    } else if is_i32_ty && ins.len() == 5 && op == OP_BITWISE_OR {
                        let (a, b) = (ins[3], ins[4]);
                        let ca = meta.const_int_bits(a);
                        let cb = meta.const_int_bits(b);
                        if ca == Some(0) || cb == Some(0) || a == b {
                            let x = if ca == Some(0) { b } else { a };
                            repl.insert(ins[2], x);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        } else if ca == Some(u32::MAX) || cb == Some(u32::MAX) {
                            let all = if ca == Some(u32::MAX) { a } else { b };
                            repl.insert(ins[2], all);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                    } else if is_i32_ty && ins.len() == 5 && op == OP_BITWISE_XOR {
                        let (a, b) = (ins[3], ins[4]);
                        if meta.const_int_bits(b) == Some(0) {
                            repl.insert(ins[2], a);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        } else if meta.const_int_bits(a) == Some(0) {
                            repl.insert(ins[2], b);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                    } else if is_i32_ty && ins.len() == 5 && op == OP_IADD {
                        let (a, b) = (ins[3], ins[4]);
                        if meta.const_int_bits(b) == Some(0) {
                            repl.insert(ins[2], a);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        } else if meta.const_int_bits(a) == Some(0) {
                            repl.insert(ins[2], b);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                        let (alo, ahi) = facts.u_bounds(a, &meta);
                        let (blo, bhi) = facts.u_bounds(b, &meta);
                        if (ahi as u64) + (bhi as u64) <= u32::MAX as u64 {
                            facts.tighten_u(ins[2], alo + blo, ahi + bhi);
                            no_wrap_add.insert(ins[2], (a, b));
                        }
                    } else if is_i32_ty && ins.len() == 5 && op == OP_ISUB {
                        let (a, b) = (ins[3], ins[4]);
                        if meta.const_int_bits(b) == Some(0) {
                            repl.insert(ins[2], a);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                        let (alo, ahi) = facts.u_bounds(a, &meta);
                        let (blo, bhi) = facts.u_bounds(b, &meta);
                        if alo >= bhi {
                            facts.tighten_u(ins[2], alo - bhi, ahi - blo);
                        }
                    } else if is_i32_ty
                        && ins.len() == 5
                        && matches!(op, OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL)
                    {
                        let (a, b) = (ins[3], ins[4]);
                        if meta.const_int_bits(b) == Some(0) {
                            repl.insert(ins[2], a);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                        if op == OP_SHIFT_RIGHT_LOGICAL
                            && let Some(sh) = meta.const_int_bits(b)
                            && sh < 32
                        {
                            let (alo, ahi) = facts.u_bounds(a, &meta);
                            facts.tighten_u(ins[2], alo >> sh, ahi >> sh);
                            if (ahi >> sh) <= i32::MAX as u32 {
                                facts.tighten_s(ins[2], (alo >> sh) as i32, (ahi >> sh) as i32);
                            }
                        }
                    } else if is_i32_ty && ins.len() == 6 && op == OP_BITFIELD_U_EXTRACT {
                        if let Some(cnt) = meta.const_int_bits(ins[5]) {
                            let hi = if cnt >= 32 { u32::MAX } else { (1u32 << cnt).saturating_sub(1) };
                            facts.tighten_u(ins[2], 0, hi);
                            if hi <= i32::MAX as u32 {
                                facts.tighten_s(ins[2], 0, hi as i32);
                            }
                        }
                    } else if is_i32_ty
                        && ins.len() == 7
                        && meta.glsl_id != 0
                        && op == OP_EXT_INST
                        && ins[3] == meta.glsl_id
                    {
                        let (a, b) = (ins[5], ins[6]);
                        let (alo, ahi) = facts.u_bounds(a, &meta);
                        let (blo, bhi) = facts.u_bounds(b, &meta);
                        match ins[4] {
                            GLSL_UMIN => {
                                if a == b || meta.const_int_bits(b) == Some(u32::MAX) {
                                    repl.insert(ins[2], a);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                } else if meta.const_int_bits(a) == Some(u32::MAX) {
                                    repl.insert(ins[2], b);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                } else if ahi <= blo {
                                    repl.insert(ins[2], a);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                } else if bhi <= alo {
                                    repl.insert(ins[2], b);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                }
                                facts.tighten_u(ins[2], alo.min(blo), ahi.min(bhi));
                                if ahi.min(bhi) <= i32::MAX as u32 {
                                    facts.tighten_s(ins[2], 0, ahi.min(bhi) as i32);
                                }
                            }
                            GLSL_UMAX => {
                                if a == b || meta.const_int_bits(b) == Some(0) {
                                    repl.insert(ins[2], a);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                } else if meta.const_int_bits(a) == Some(0) {
                                    repl.insert(ins[2], b);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                } else if alo >= bhi {
                                    repl.insert(ins[2], a);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                } else if blo >= ahi {
                                    repl.insert(ins[2], b);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                }
                                facts.tighten_u(ins[2], alo.max(blo), ahi.max(bhi));
                            }
                            GLSL_SMAX => {
                                if a == b {
                                    repl.insert(ins[2], a);
                                    stats.logic_folded += 1;
                                    fn_changed = true;
                                    continue;
                                }
                                if meta.const_int_bits(b) == Some(0) {
                                    if ahi <= i32::MAX as u32 {
                                        repl.insert(ins[2], a);
                                        stats.logic_folded += 1;
                                        fn_changed = true;
                                        continue;
                                    } else if alo >= 0x8000_0000 {
                                        repl.insert(ins[2], b);
                                        stats.logic_folded += 1;
                                        fn_changed = true;
                                        continue;
                                    }
                                    facts.tighten_u(ins[2], 0, i32::MAX as u32);
                                    facts.tighten_s(ins[2], 0, i32::MAX);
                                } else if meta.const_int_bits(a) == Some(0) {
                                    if bhi <= i32::MAX as u32 {
                                        repl.insert(ins[2], b);
                                        stats.logic_folded += 1;
                                        fn_changed = true;
                                        continue;
                                    } else if blo >= 0x8000_0000 {
                                        repl.insert(ins[2], a);
                                        stats.logic_folded += 1;
                                        fn_changed = true;
                                        continue;
                                    }
                                    facts.tighten_u(ins[2], 0, i32::MAX as u32);
                                    facts.tighten_s(ins[2], 0, i32::MAX);
                                }
                            }
                            _ => {}
                        }
                    } else if is_i32_ty && ins.len() == 4 && op == OP_NOT {
                        if let Some(&orig) = not_of.get(&ins[3]) {
                            repl.insert(ins[2], orig);
                            stats.logic_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                        not_of.insert(ins[2], ins[3]);
                    } else if is_i32_ty && ins.len() == 6 && op == OP_SELECT {
                        let (alo, ahi) = facts.u_bounds(ins[4], &meta);
                        let (blo, bhi) = facts.u_bounds(ins[5], &meta);
                        facts.tighten_u(ins[2], alo.min(blo), ahi.max(bhi));
                    }

                    // Fold wrap-around checks: `OpUGreaterThanEqual(a + b, a) -> true` when no-wrap.
                    if matches!(op, OP_UGREATER_EQUAL | OP_ULESS_THAN)
                        && ins.len() == 5
                        && ins[1] == meta.bool_ty
                        && let Some(&(x, y)) = no_wrap_add.get(&ins[3])
                        && (ins[4] == x || ins[4] == y)
                    {
                        let v = op == OP_UGREATER_EQUAL;
                        let cid = meta.bool_const_id(v);
                        if cid != 0 {
                            repl.insert(ins[2], cid);
                            facts.set_bool(ins[2], v);
                            stats.cmps_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                    }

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
