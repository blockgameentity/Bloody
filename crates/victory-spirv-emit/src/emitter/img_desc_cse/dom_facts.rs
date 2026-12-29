//! Dominator-tree boolean fact propagation and redundant branch/select folding
//! for `img_desc_cse`.
//!
//! Inside the taken/not-taken arm of a single-predecessor `OpBranchConditional`,
//! propagates sound boolean facts (`LogicalAnd`, `LogicalOr`, `LogicalNot`,
//! mutually exclusive `OpIEqual x c1` vs `OpIEqual x c2` and `OpINotEqual x c1`)
//! to:
//! - Fold dominated `OpSelect %ty %cond %t %f` to `%t` / `%f` (exposing matching
//!   descriptor indices like `OpSelect %is_plain %idx 0 -> %idx`).
//! - Fold dominated `OpBranchConditional %cond %t %f` to unconditional
//!   `OpBranch %taken` (removing dead `OpSelectionMerge` and unreachable blocks
//!   while updating `OpPhi`s cleanly).

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_FUNCTION, OP_FUNCTION_END, OP_LABEL,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_SELECT, OP_SELECTION_MERGE, OP_SWITCH,
    build_cfg, def_id, encode, find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes,
    to_words,
};

const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
const OP_PHI: u32 = Op::Phi as u32;

struct ConstInfo {
    true_id: Option<u32>,
    false_id: Option<u32>,
    int_const: HashMap<u32, (u32, u64)>, // const_id -> (ty_id, value)
}

#[derive(Clone, Copy)]
enum BoolDef {
    And(u32, u32),
    Or(u32, u32),
    Not(u32),
    Eq(u32, u32), // (lhs, rhs)
    Ne(u32, u32), // (lhs, rhs)
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (mut w, insts) = to_words(bytes)?;
    let bound = (w[3] as usize).max(1) + 1;
    let mut bool_ty = 0u32;
    let mut int_widths: Vec<u32> = vec![0; bound];
    let mut cinfo = ConstInfo { true_id: None, false_id: None, int_const: HashMap::default() };
    let mut decorated = vec![false; bound];
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_FUNCTION => break,
            OP_TYPE_BOOL if !o.is_empty() => bool_ty = o[0],
            OP_TYPE_INT if o.len() >= 2 && (o[0] as usize) < bound => int_widths[o[0] as usize] = o[1],
            OP_CONSTANT_TRUE if o.len() == 2 => cinfo.true_id = Some(o[1]),
            OP_CONSTANT_FALSE if o.len() == 2 => cinfo.false_id = Some(o[1]),
            OP_CONSTANT if o.len() == 3 && (o[0] as usize) < bound && int_widths[o[0] as usize] == 32 => {
                cinfo.int_const.insert(o[1], (o[0], u64::from(o[2])));
            }
            OP_CONSTANT if o.len() == 4 && (o[0] as usize) < bound && int_widths[o[0] as usize] == 64 => {
                cinfo.int_const.insert(o[1], (o[0], u64::from(o[2]) | (u64::from(o[3]) << 32)));
            }
            op if is_id_annotation(op) && !o.is_empty() && (o[0] as usize) < bound => decorated[o[0] as usize] = true,
            _ => {}
        }
    }
    if bool_ty == 0 {
        return None;
    }

    let mut total_folded = 0usize;
    let mut drop_inst = vec![false; insts.len()];
    let mut replace_inst: HashMap<usize, [u32; 2]> = HashMap::default();
    let mut fn_remaps: Vec<(usize, usize, HashMap<u32, u32>)> = Vec::new();
    let mut need_true = false;
    let mut need_false = false;
    let mut next_id = w[3];
    let true_id = cinfo.true_id.unwrap_or_else(|| {
        need_true = true;
        let id = next_id;
        next_id += 1;
        id
    });
    let false_id = cinfo.false_id.unwrap_or_else(|| {
        need_false = true;
        let id = next_id;
        next_id += 1;
        id
    });

    let mut lbl_to_bi = vec![u32::MAX; bound];
    let mut bdefs: HashMap<u32, BoolDef> = HashMap::default();
    let mut facts: HashMap<u32, bool> = HashMap::default();
    let mut eq_const: HashMap<u32, (u32, u64)> = HashMap::default();
    let mut ne_const: HashSet<(u32, u32, u64)> = HashSet::default();
    let mut undo_f = Vec::new();
    let mut undo_eq = Vec::new();
    let mut undo_ne = Vec::new();
    let mut dead_blks = Vec::new();
    let mut stack: Vec<(usize, bool, [usize; 3])> = Vec::new();
    let mut pred_cnt = Vec::new();
    let mut edge_fact: Vec<Option<(u32, bool)>> = Vec::new();
    for (fs, fe) in find_functions(&insts) {
        let Some(cfg) = build_cfg(&w, &insts, fs + 1, fe) else { continue };
        let n = cfg.blocks.len();
        for (k, b) in cfg.blocks.iter().enumerate() {
            if (b.0 as usize) < bound {
                lbl_to_bi[b.0 as usize] = k as u32;
            }
        }
        pred_cnt.clear();
        pred_cnt.resize(n, 0u32);
        for u in 0..n {
            if cfg.reachable[u] {
                for &v in &cfg.succs[u] {
                    pred_cnt[v] += 1;
                }
            }
        }
        bdefs.clear();
        for &i in &insts[fs + 1..fe] {
            let o = ops_of(&w, i);
            match i.op {
                OP_LOGICAL_AND if o.len() == 4 => _ = bdefs.insert(o[1], BoolDef::And(o[2], o[3])),
                OP_LOGICAL_OR if o.len() == 4 => _ = bdefs.insert(o[1], BoolDef::Or(o[2], o[3])),
                OP_LOGICAL_NOT if o.len() == 3 => _ = bdefs.insert(o[1], BoolDef::Not(o[2])),
                OP_IEQUAL if o.len() == 4 => _ = bdefs.insert(o[1], BoolDef::Eq(o[2], o[3])),
                OP_INOT_EQUAL if o.len() == 4 => _ = bdefs.insert(o[1], BoolDef::Ne(o[2], o[3])),
                _ => {}
            }
        }
        edge_fact.clear();
        edge_fact.resize(n, None);
        for h in 0..n {
            if !cfg.reachable[h] {
                continue;
            }
            let (_, bs, be) = cfg.blocks[h];
            if be <= bs {
                continue;
            }
            let term = insts[be - 1];
            if term.op != OP_BRANCH_CONDITIONAL {
                continue;
            }
            let o = ops_of(&w, term);
            let (cond, t_lbl, f_lbl) = (o[0], o[1], o[2]);
            if t_lbl == f_lbl {
                continue;
            }
            if (t_lbl as usize) < bound {
                let t = lbl_to_bi[t_lbl as usize];
                if t != u32::MAX && pred_cnt[t as usize] == 1 {
                    edge_fact[t as usize] = Some((cond, true));
                }
            }
            if (f_lbl as usize) < bound {
                let f = lbl_to_bi[f_lbl as usize];
                if f != u32::MAX && pred_cnt[f as usize] == 1 {
                    edge_fact[f as usize] = Some((cond, false));
                }
            }
        }

        // Scoped dominator-tree walk with boolean + integer equality facts.
        facts.clear();
        eq_const.clear();
        ne_const.clear();
        let mut remap: HashMap<u32, u32> = HashMap::default();
        let mut folded_here = 0usize;

        #[allow(clippy::too_many_arguments)] fn assert_fact(
            id: u32,
            val: bool,
            bdefs: &HashMap<u32, BoolDef>,
            cinfo: &ConstInfo,
            facts: &mut HashMap<u32, bool>,
            eq_const: &mut HashMap<u32, (u32, u64)>,
            ne_const: &mut HashSet<(u32, u32, u64)>,
            undo_f: &mut Vec<u32>,
            undo_eq: &mut Vec<u32>,
            undo_ne: &mut Vec<(u32, u32, u64)>,
            depth: u8,
        ) {
            if depth > 6 {
                return;
            }
            if let Some(&prev) = facts.get(&id) {
                if prev != val {
                    return;
                }
            } else {
                facts.insert(id, val);
                undo_f.push(id);
            }
            let Some(&def) = bdefs.get(&id) else { return };
            match (def, val) {
                (BoolDef::And(a, b), true) => {
                    assert_fact(a, true, bdefs, cinfo, facts, eq_const, ne_const, undo_f, undo_eq, undo_ne, depth + 1);
                    assert_fact(b, true, bdefs, cinfo, facts, eq_const, ne_const, undo_f, undo_eq, undo_ne, depth + 1);
                }
                (BoolDef::Or(a, b), false) => {
                    assert_fact(a, false, bdefs, cinfo, facts, eq_const, ne_const, undo_f, undo_eq, undo_ne, depth + 1);
                    assert_fact(b, false, bdefs, cinfo, facts, eq_const, ne_const, undo_f, undo_eq, undo_ne, depth + 1);
                }
                (BoolDef::Not(a), v) => {
                    assert_fact(a, !v, bdefs, cinfo, facts, eq_const, ne_const, undo_f, undo_eq, undo_ne, depth + 1);
                }
                (BoolDef::Eq(a, b), true) | (BoolDef::Ne(a, b), false) => {
                    if let Some(&(ty, c)) = cinfo.int_const.get(&b) {
                        if let std::collections::hash_map::Entry::Vacant(e) = eq_const.entry(a) {
                            e.insert((ty, c));
                            undo_eq.push(a);
                        }
                    } else if let Some(&(ty, c)) = cinfo.int_const.get(&a)
                        && !eq_const.contains_key(&b)
                    {
                        eq_const.insert(b, (ty, c));
                        undo_eq.push(b);
                    }
                }
                (BoolDef::Eq(a, b), false) | (BoolDef::Ne(a, b), true) => {
                    if let Some(&(ty, c)) = cinfo.int_const.get(&b) {
                        if ne_const.insert((a, ty, c)) {
                            undo_ne.push((a, ty, c));
                        }
                    } else if let Some(&(ty, c)) = cinfo.int_const.get(&a)
                        && ne_const.insert((b, ty, c))
                    {
                        undo_ne.push((b, ty, c));
                    }
                }
                _ => {}
            }
        }

        fn eval_bool(
            id: u32,
            bdefs: &HashMap<u32, BoolDef>,
            cinfo: &ConstInfo,
            facts: &HashMap<u32, bool>,
            eq_const: &HashMap<u32, (u32, u64)>,
            ne_const: &HashSet<(u32, u32, u64)>,
            depth: u8,
        ) -> Option<bool> {
            if let Some(&v) = facts.get(&id) {
                return Some(v);
            }
            if cinfo.true_id == Some(id) {
                return Some(true);
            }
            if cinfo.false_id == Some(id) {
                return Some(false);
            }
            if depth > 4 {
                return None;
            }
            let &def = bdefs.get(&id)?;
            match def {
                BoolDef::And(a, b) => {
                    let av = eval_bool(a, bdefs, cinfo, facts, eq_const, ne_const, depth + 1);
                    let bv = eval_bool(b, bdefs, cinfo, facts, eq_const, ne_const, depth + 1);
                    match (av, bv) {
                        (Some(false), _) | (_, Some(false)) => Some(false),
                        (Some(true), Some(true)) => Some(true),
                        _ => None,
                    }
                }
                BoolDef::Or(a, b) => {
                    let av = eval_bool(a, bdefs, cinfo, facts, eq_const, ne_const, depth + 1);
                    let bv = eval_bool(b, bdefs, cinfo, facts, eq_const, ne_const, depth + 1);
                    match (av, bv) {
                        (Some(true), _) | (_, Some(true)) => Some(true),
                        (Some(false), Some(false)) => Some(false),
                        _ => None,
                    }
                }
                BoolDef::Not(a) => eval_bool(a, bdefs, cinfo, facts, eq_const, ne_const, depth + 1).map(|v| !v),
                BoolDef::Eq(a, b) => {
                    let (x, ty, c) = if let Some(&(t, c)) = cinfo.int_const.get(&b) {
                        (a, t, c)
                    } else if let Some(&(t, c)) = cinfo.int_const.get(&a) {
                        (b, t, c)
                    } else {
                        return None;
                    };
                    if let Some(&(ety, ec)) = eq_const.get(&x)
                        && ety == ty
                    {
                        return Some(ec == c);
                    }
                    if ne_const.contains(&(x, ty, c)) {
                        return Some(false);
                    }
                    None
                }
                BoolDef::Ne(a, b) => {
                    let (x, ty, c) = if let Some(&(t, c)) = cinfo.int_const.get(&b) {
                        (a, t, c)
                    } else if let Some(&(t, c)) = cinfo.int_const.get(&a) {
                        (b, t, c)
                    } else {
                        return None;
                    };
                    if let Some(&(ety, ec)) = eq_const.get(&x)
                        && ety == ty
                    {
                        return Some(ec != c);
                    }
                    if ne_const.contains(&(x, ty, c)) {
                        return Some(true);
                    }
                    None
                }
            }
        }

        undo_f.clear();
        undo_eq.clear();
        undo_ne.clear();
        dead_blks.clear();
        dead_blks.resize(n, false);
        stack.clear();
        stack.push((0, false, [0; 3]));
        while let Some((bi, exit, [mf, me, mn])) = stack.pop() {
            if exit {
                while undo_f.len() > mf {
                    facts.remove(&undo_f.pop().unwrap());
                }
                while undo_eq.len() > me {
                    eq_const.remove(&undo_eq.pop().unwrap());
                }
                while undo_ne.len() > mn {
                    ne_const.remove(&undo_ne.pop().unwrap());
                }
                continue;
            }
            if dead_blks[bi] {
                continue;
            }
            let marks = [undo_f.len(), undo_eq.len(), undo_ne.len()];
            if let Some((cond, val)) = edge_fact[bi] {
                assert_fact(
                    cond,
                    val,
                    &bdefs,
                    &cinfo,
                    &mut facts,
                    &mut eq_const,
                    &mut ne_const,
                    &mut undo_f,
                    &mut undo_eq,
                    &mut undo_ne,
                    0,
                );
            }
            let (_, bs, be) = cfg.blocks[bi];
            for k in bs..be {
                let i = insts[k];
                let o = ops_of(&w, i);
                if i.op == OP_SELECT && o.len() == 5 && ((o[1] as usize) >= bound || !decorated[o[1] as usize]) {
                    if let Some(v) = eval_bool(o[2], &bdefs, &cinfo, &facts, &eq_const, &ne_const, 0) {
                        let chosen = if v { o[3] } else { o[4] };
                        remap.insert(o[1], chosen);
                        drop_inst[k] = true;
                        folded_here += 1;
                    }
                } else if matches!(i.op, OP_LOGICAL_AND | OP_LOGICAL_OR) && o.len() == 4 && ((o[1] as usize) >= bound || !decorated[o[1] as usize]) {
                    if let Some(v) = eval_bool(o[1], &bdefs, &cinfo, &facts, &eq_const, &ne_const, 0) {
                        let chosen = if v { true_id } else { false_id };
                        remap.insert(o[1], chosen);
                        drop_inst[k] = true;
                        folded_here += 1;
                    }
                } else if i.op == OP_BRANCH_CONDITIONAL
                    && o.len() >= 3
                    && let Some(v) = eval_bool(o[0], &bdefs, &cinfo, &facts, &eq_const, &ne_const, 0)
                {
                    let taken_lbl = if v { o[1] } else { o[2] };
                    let untaken_lbl = if v { o[2] } else { o[1] };
                    if k > bs && insts[k - 1].op == OP_SELECTION_MERGE && insts[k - 1].op != OP_LOOP_MERGE {
                        let merge_lbl = ops_of(&w, insts[k - 1])[0];
                        let lookup_bi = |lbl: u32| -> Option<usize> {
                            let v = *lbl_to_bi.get(lbl as usize)?;
                            (v != u32::MAX).then_some(v as usize)
                        };
                        let taken_ok = taken_lbl == merge_lbl
                            || lookup_bi(taken_lbl).is_some_and(|tb| {
                                pred_cnt[tb] == 1
                                    && insts[cfg.blocks[tb].2 - 1].op == OP_BRANCH
                                    && ops_of(&w, insts[cfg.blocks[tb].2 - 1])[0] == merge_lbl
                            });
                        let untaken_ok = untaken_lbl == merge_lbl
                            || lookup_bi(untaken_lbl).is_some_and(|ub| {
                                pred_cnt[ub] == 1
                                    && insts[cfg.blocks[ub].2 - 1].op == OP_BRANCH
                                    && ops_of(&w, insts[cfg.blocks[ub].2 - 1])[0] == merge_lbl
                                    && !insts[cfg.blocks[ub].1..cfg.blocks[ub].2]
                                        .iter()
                                        .any(|i| matches!(i.op, OP_SELECTION_MERGE | OP_LOOP_MERGE))
                            });
                        if taken_ok && untaken_ok && taken_lbl != untaken_lbl {
                            drop_inst[k - 1] = true;
                            replace_inst.insert(k, [(2u32 << 16) | OP_BRANCH, taken_lbl]);
                            if let Some(mb) = lookup_bi(merge_lbl)
                                && pred_cnt[mb] == 2
                            {
                                let taken_pred = if taken_lbl == merge_lbl {
                                    cfg.blocks[bi].0
                                } else {
                                    taken_lbl
                                };
                                #[allow(clippy::needless_range_loop)] for pk in cfg.blocks[mb].1 + 1..cfg.blocks[mb].2 {
                                    let pi = insts[pk];
                                    if pi.op != OP_PHI {
                                        break;
                                    }
                                    let po = ops_of(&w, pi);
                                    if let Some(pair) = po[2..].as_chunks::<2>().0.iter().find(|p| p[1] == taken_pred) {
                                        remap.insert(po[1], pair[0]);
                                        drop_inst[pk] = true;
                                    }
                                }
                            }
                            if untaken_lbl != merge_lbl
                                && let Some(ub) = lookup_bi(untaken_lbl)
                            {
                                dead_blks[ub] = true;
                                for slot in &mut drop_inst[cfg.blocks[ub].1..cfg.blocks[ub].2] {
                                    *slot = true;
                                }
                            }
                            folded_here += 1;
                        }
                    }
                }
            }
            stack.push((bi, true, marks));
            for &ch in cfg.children[bi].iter().rev() {
                stack.push((ch, false, [0; 3]));
            }
        }
        for b in &cfg.blocks {
            if (b.0 as usize) < bound {
                lbl_to_bi[b.0 as usize] = u32::MAX;
            }
        }
        if folded_here > 0 {
            total_folded += folded_here;
            fn_remaps.push((fs, fe, remap));
        }
    }
    if total_folded == 0 {
        return None;
    }

    let resolve = |map: &HashMap<u32, u32>, mut id: u32| -> u32 {
        for _ in 0..32 {
            match map.get(&id) {
                Some(&n) if n != id => id = n,
                _ => break,
            }
        }
        id
    };
    let mut dropped_ids = vec![false; bound];
    for (k, &d) in drop_inst.iter().enumerate() {
        if d && let Some(id) = def_id(&w, insts[k]) && (id as usize) < bound {
            dropped_ids[id as usize] = true;
        }
    }
    for (fs, fe, map) in &fn_remaps {
        for &i in &insts[*fs..=*fe] {
            if i.op == OP_LABEL || i.op == OP_FUNCTION_END {
                continue;
            }
            let ops = &mut w[i.at + 1..i.at + i.len];
            let _ = rewrite_values(i.op, ops, |id| resolve(map, id));
        }
    }

    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION).unwrap_or(insts.len());
    let mut out = Vec::with_capacity(w.len() + 6);
    out.extend_from_slice(&w[..5]);
    out[3] = next_id;
    let mut uses_true = false;
    let mut uses_false = false;
    for (_, _, map) in &fn_remaps {
        for &v in map.values() {
            uses_true |= v == true_id;
            uses_false |= v == false_id;
        }
    }
    for (k, &i) in insts.iter().enumerate() {
        if k == first_fn {
            if need_true && uses_true {
                out.extend(encode(OP_CONSTANT_TRUE, &[bool_ty, true_id]));
            }
            if need_false && uses_false {
                out.extend(encode(OP_CONSTANT_FALSE, &[bool_ty, false_id]));
            }
        }
        if drop_inst[k] {
            continue;
        }
        if is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|&id| (id as usize) < bound && dropped_ids[id as usize]) {
            continue;
        }
        if let Some(rep) = replace_inst.get(&k) {
            out.extend_from_slice(rep);
        } else {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    let _ = OP_SWITCH;
    Some((to_bytes(&out), total_folded))
}
