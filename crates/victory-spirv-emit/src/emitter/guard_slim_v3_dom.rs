//! O(N) dominator-tree guard-check reuse, contiguous/strided envelope check folding,
//! `UMin`/`SMax` bound-implication elimination, and redundant bounds `OpSelect` collapse
//! for `VICTORY_GUARD_SLIM_V3`.

use std::collections::HashMap;

use victory_spirv::ops::Op;

use super::guard_slim_v3_dom_facts::{Facts, Undo, View};
use super::guard_slim_v3_gfp::compute_nonneg_set;
use super::guard_spv::{
    OP_BRANCH_CONDITIONAL, OP_COPY_OBJECT, OP_FUNCTION, OP_LABEL, OP_LOGICAL_AND, OP_LOGICAL_OR,
    OP_SELECT, OP_UGT_EQ, OP_ULE, OP_ULT, build_cfg, def_id, encode, find_functions, ops_of,
    rewrite_values, scan_meta, to_bytes, to_words,
};

const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DomStats {
    pub(super) checks_deduped: usize,
    pub(super) bounds_folded: usize,
    pub(super) envelope_folded: usize,
    pub(super) selects_collapsed: usize,
}

impl DomStats {
    pub(super) fn total(self) -> usize {
        self.checks_deduped + self.bounds_folded + self.envelope_folded + self.selects_collapsed
    }
}

/// Runs O(N) dominator-tree guard check reuse, envelope folding, bound-implication
/// elimination, and redundant `OpSelect` collapse.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, DomStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.u32_ty == 0 {
        return None;
    }
    let fns = find_functions(&insts);
    let nn = compute_nonneg_set(&w, &insts, &meta, &fns);

    let mut defs = HashMap::new();
    let mut known_true_id = None;
    let mut known_false_id = (meta.false_id != 0).then_some(meta.false_id);
    for &ins in &insts[..meta.first_fn_inst] {
        let o = ops_of(&w, ins);
        match ins.op {
            OP_CONSTANT_TRUE if o.len() >= 2 && o[0] == meta.bool_ty => {
                known_true_id = Some(o[1]);
                defs.insert(o[1], ins);
            }
            OP_CONSTANT_FALSE if o.len() >= 2 && o[0] == meta.bool_ty => {
                known_false_id = Some(o[1]);
                defs.insert(o[1], ins);
            }
            op if (op == Op::Constant as u32 || op == Op::ConstantNull as u32) && o.len() >= 2 => {
                defs.insert(o[1], ins);
            }
            _ => {}
        }
        if let Some(id) = def_id(&w, ins) {
            defs.insert(id, ins);
        }
    }
    for &ins in &insts[meta.first_fn_inst..] {
        if let Some(id) = def_id(&w, ins) {
            defs.insert(id, ins);
        }
    }

    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let ensure_bool = |val: bool,
                       kt: &mut Option<u32>,
                       kf: &mut Option<u32>,
                       bound: &mut u32,
                       new_consts: &mut Vec<Vec<u32>>|
     -> u32 {
        let slot = if val { kt } else { kf };
        if let Some(id) = *slot {
            return id;
        }
        let id = *bound;
        *bound += 1;
        let op = if val {
            OP_CONSTANT_TRUE
        } else {
            OP_CONSTANT_FALSE
        };
        new_consts.push(encode(op, &[meta.bool_ty, id]));
        *slot = Some(id);
        id
    };

    let mut view = View {
        w: &w,
        meta: &meta,
        defs,
        nn,
        alias: HashMap::new(),
    };
    let mut repl: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut stats = DomStats::default();

    for &(fs, fe) in &fns {
        let Some(cfg) = build_cfg(&w, &insts, fs, fe) else {
            continue;
        };
        let n = cfg.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for (u, succs) in cfg.succs.iter().enumerate() {
            if cfg.reachable[u] {
                for &v in succs {
                    if cfg.reachable[v] {
                        preds[v].push(u);
                    }
                }
            }
        }
        let mut facts = Facts::default();
        let mut seen_checks: HashMap<(u32, u32, u32), Vec<u32>> = HashMap::new();
        let mut stack: Vec<(usize, Option<Undo>)> = vec![(0, None)];

        while let Some((bi, exit)) = stack.pop() {
            if let Some(u) = exit {
                for k in u.seen_checks.iter().rev() {
                    if let Some(v) = seen_checks.get_mut(k) {
                        v.pop();
                    }
                }
                facts.restore(u);
                continue;
            }
            let mut u = Undo::default();
            if preds[bi].len() == 1 {
                let p = preds[bi][0];
                let (_, ps, pe) = cfg.blocks[p];
                if pe > ps && insts[pe - 1].op == OP_BRANCH_CONDITIONAL {
                    let bo = ops_of(&w, insts[pe - 1]);
                    if bo.len() >= 3 && bo[1] != bo[2] {
                        if bo[1] == cfg.blocks[bi].0 {
                            view.record_fact(bo[0], true, &mut facts, &mut u, 0);
                        } else if bo[2] == cfg.blocks[bi].0 {
                            view.record_fact(bo[0], false, &mut facts, &mut u, 0);
                        }
                    }
                }
            }
            let (_, bs, be) = cfg.blocks[bi];
            for (at, &ins) in insts.iter().enumerate().take(be).skip(bs + 1) {
                let o = ops_of(&w, ins);
                let Some(res) = def_id(&w, ins) else {
                    continue;
                };
                if view.meta.decorated.contains(&res) {
                    continue;
                }
                match (ins.op, o) {
                    (op @ (OP_ULE | OP_ULT | OP_UGT_EQ | OP_UGT), &[ty, id, a, b])
                        if ty == meta.bool_ty && view.is_word_val(a) =>
                    {
                        let (ra, rb) = (view.resolve(a), view.resolve(b));
                        if view.is_proved_true(op, ra, rb, &facts, 0) {
                            let tid = ensure_bool(
                                true,
                                &mut known_true_id,
                                &mut known_false_id,
                                &mut bound,
                                &mut new_consts,
                            );
                            view.alias.insert(id, tid);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, tid]));
                            stats.bounds_folded += 1;
                            continue;
                        }
                        if view.is_proved_false(op, ra, rb, &facts) {
                            let fid = ensure_bool(
                                false,
                                &mut known_true_id,
                                &mut known_false_id,
                                &mut bound,
                                &mut new_consts,
                            );
                            view.alias.insert(id, fid);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, fid]));
                            stats.bounds_folded += 1;
                            continue;
                        }
                        let key = (op, ra, rb);
                        if let Some(&prev) = seen_checks.get(&key).and_then(|v| v.last()) {
                            view.alias.insert(id, prev);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, prev]));
                            stats.checks_deduped += 1;
                        } else {
                            seen_checks.entry(key).or_default().push(id);
                            u.seen_checks.push(key);
                        }
                    }
                    (OP_LOGICAL_AND, &[ty, id, a, b]) if ty == meta.bool_ty => {
                        let (ra, rb) = (view.resolve(a), view.resolve(b));
                        let pick = if facts.known_false.contains(&ra)
                            || facts.known_false.contains(&rb)
                            || known_false_id == Some(ra)
                            || known_false_id == Some(rb)
                        {
                            Some(ensure_bool(
                                false,
                                &mut known_true_id,
                                &mut known_false_id,
                                &mut bound,
                                &mut new_consts,
                            ))
                        } else if facts.known_true.contains(&ra)
                            || known_true_id == Some(ra)
                            || view.implies(rb, ra, 0)
                        {
                            Some(rb)
                        } else if facts.known_true.contains(&rb)
                            || known_true_id == Some(rb)
                            || view.implies(ra, rb, 0)
                        {
                            Some(ra)
                        } else {
                            None
                        };
                        if let Some(to) = pick {
                            view.alias.insert(id, to);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, to]));
                            stats.envelope_folded += 1;
                            continue;
                        }
                        let key = (OP_LOGICAL_AND, ra.min(rb), ra.max(rb));
                        if let Some(&prev) = seen_checks.get(&key).and_then(|v| v.last()) {
                            view.alias.insert(id, prev);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, prev]));
                            stats.checks_deduped += 1;
                        } else {
                            seen_checks.entry(key).or_default().push(id);
                            u.seen_checks.push(key);
                        }
                    }
                    (OP_LOGICAL_OR, &[ty, id, a, b]) if ty == meta.bool_ty => {
                        let (ra, rb) = (view.resolve(a), view.resolve(b));
                        let pick = if facts.known_true.contains(&ra)
                            || facts.known_true.contains(&rb)
                            || known_true_id == Some(ra)
                            || known_true_id == Some(rb)
                        {
                            Some(ensure_bool(
                                true,
                                &mut known_true_id,
                                &mut known_false_id,
                                &mut bound,
                                &mut new_consts,
                            ))
                        } else if facts.known_false.contains(&ra)
                            || known_false_id == Some(ra)
                            || view.implies(ra, rb, 0)
                        {
                            Some(rb)
                        } else if facts.known_false.contains(&rb)
                            || known_false_id == Some(rb)
                            || view.implies(rb, ra, 0)
                        {
                            Some(ra)
                        } else {
                            None
                        };
                        if let Some(to) = pick {
                            view.alias.insert(id, to);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, to]));
                            stats.envelope_folded += 1;
                            continue;
                        }
                        let key = (OP_LOGICAL_OR, ra.min(rb), ra.max(rb));
                        if let Some(&prev) = seen_checks.get(&key).and_then(|v| v.last()) {
                            view.alias.insert(id, prev);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, prev]));
                            stats.checks_deduped += 1;
                        } else {
                            seen_checks.entry(key).or_default().push(id);
                            u.seen_checks.push(key);
                        }
                    }
                    (OP_SELECT, &[ty, id, c, t, f]) => {
                        let rc = view.resolve(c);
                        let (rt, rf) = (view.resolve(t), view.resolve(f));
                        let pick = if facts.known_true.contains(&rc)
                            || known_true_id == Some(rc)
                            || rt == rf
                        {
                            Some(rt)
                        } else if facts.known_false.contains(&rc) || known_false_id == Some(rc) {
                            Some(rf)
                        } else {
                            None
                        };
                        if let Some(to) = pick {
                            view.alias.insert(id, to);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, to]));
                            stats.selects_collapsed += 1;
                        }
                    }
                    _ => {}
                }
            }
            stack.push((bi, Some(u)));
            for &ch in &cfg.children[bi] {
                stack.push((ch, None));
            }
        }
    }

    if stats.total() == 0 {
        return None;
    }
    let first = insts[meta.first_fn_inst].at;
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..first]);
    for c in &new_consts {
        out.extend_from_slice(c);
    }
    out[3] = bound;
    let alias = view.alias;
    for (at, &ins) in insts.iter().enumerate().skip(meta.first_fn_inst) {
        if let Some(new) = repl.get(&at) {
            out.extend_from_slice(new);
        } else {
            out.extend_from_slice(&w[ins.at..ins.at + ins.len]);
        }
    }
    let (_, new_insts) = to_words(&to_bytes(&out))?;
    let mut in_fn = false;
    for ins in new_insts {
        if ins.op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if !in_fn || ins.op == OP_LABEL {
            continue;
        }
        rewrite_values(ins.op, &mut out[ins.at + 1..ins.at + ins.len], |mut id| {
            let mut steps = 0;
            while let Some(&n) = alias.get(&id) {
                if n == id || steps >= 1024 {
                    break;
                }
                id = n;
                steps += 1;
            }
            id
        })
        .then_some(())?;
    }
    Some((to_bytes(&out), stats))
}
