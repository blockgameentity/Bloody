//! O(N) scoped dominator-tree pure GVN and constant-offset bound implication
//! folding for [`super::rt_resolve_slim`].
//!
//! Uses a single undo stack during DFS over the dominator tree (zero map cloning
//! per block). `NoContraction`-safe: when two pure FP expressions unify and
//! either carries `NoContraction`, the surviving winning ID retains it.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE};
use super::ir::{
    FnIr, ModIr, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_COMPOSITE_EXTRACT,
    OP_CONVERT_UTOPTR, OP_EXT_INST, OP_IADD, OP_IEQ, OP_INEQ, OP_LOG_AND, OP_LOG_NOT, OP_LOG_OR,
    OP_SCONVERT, OP_SELECT, OP_SGE, OP_SGT, OP_SHR_A, OP_SHR_L, OP_SLE, OP_SLT, OP_UCONVERT,
    OP_UGE, OP_UGT, OP_ULE, OP_ULT, compute_idom, enc, inst_def, inst_op, is_pure_ext_id,
    resolve_id, rewrite_map,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GvnStats {
    pub(super) exprs_deduped: usize,
    pub(super) bounds_folded: usize,
}

impl GvnStats {
    pub(super) fn any(self) -> bool {
        self.exprs_deduped > 0 || self.bounds_folded > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.exprs_deduped += o.exprs_deduped;
        self.bounds_folded += o.bounds_folded;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GvnMode {
    Full,
    HighValue,
    BoundsOnly,
    Local,
}

pub(super) fn run(bytes: &[u8], mode: GvnMode) -> Option<(Vec<u8>, GvnStats)> {
    let mut m = ModIr::parse(bytes)?;
    let glsl = m.glsl_ext;
    let true_id = m.ensure_bool_const(true)?;
    let false_id = m.ensure_bool_const(false)?;
    let mut stats = GvnStats::default();
    let mut promote_nc: Vec<u32> = Vec::new();
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        if f.blocks.is_empty() {
            continue;
        }
        stats.add(opt_fn(
            f,
            glsl,
            &m.const_u64,
            &m.no_contraction,
            true_id,
            false_id,
            mode,
            &mut promote_nc,
        ));
    }
    m.funcs = fns;
    for id in promote_nc {
        m.mark_no_contraction(id);
    }
    stats.any().then(|| (m.finish(), stats))
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct ExprKey {
    op: u32,
    ty: u32,
    ops: Vec<u32>,
}

fn is_gvn_eligible(inst: &[u32], glsl: u32, mode: GvnMode) -> bool {
    let op = inst_op(inst);
    match mode {
        GvnMode::BoundsOnly => return false,
        GvnMode::HighValue => {
            return matches!(
                op,
                OP_UCONVERT
                    | OP_SCONVERT
                    | OP_BITCAST
                    | OP_CONVERT_UTOPTR
                    | OP_SELECT
                    | OP_LOG_AND
                    | OP_LOG_OR
                    | OP_LOG_NOT
            ) || op == Op::BitFieldUExtract as u32
                || op == Op::BitFieldSExtract as u32
                || op == Op::FOrdLessThan as u32
                || op == Op::FOrdLessThanEqual as u32
                || op == Op::FOrdGreaterThan as u32
                || op == Op::FOrdGreaterThanEqual as u32
                || op == Op::FOrdEqual as u32
                || op == Op::FOrdNotEqual as u32
                || op == Op::FDiv as u32
                || (op == OP_EXT_INST && inst.len() >= 5 && inst[3] == glsl && is_pure_ext_id(inst[4]));
        }
        GvnMode::Full | GvnMode::Local => {}
    }
    if matches!(
        op,
        OP_UCONVERT
            | OP_SCONVERT
            | OP_BITCAST
            | OP_CONVERT_UTOPTR
            | OP_IADD
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_SHR_L
            | OP_SHR_A
            | OP_IEQ
            | OP_INEQ
            | OP_ULT
            | OP_ULE
            | OP_UGT
            | OP_UGE
            | OP_SLT
            | OP_SLE
            | OP_SGT
            | OP_SGE
            | OP_LOG_AND
            | OP_LOG_OR
            | OP_LOG_NOT
            | OP_SELECT
            | OP_COMPOSITE_EXTRACT
    ) {
        return true;
    }
    if op == Op::ISub as u32
        || op == Op::IMul as u32
        || op == Op::ShiftLeftLogical as u32
        || op == Op::BitFieldUExtract as u32
        || op == Op::BitFieldSExtract as u32
        || op == Op::FOrdLessThan as u32
        || op == Op::FOrdLessThanEqual as u32
        || op == Op::FOrdGreaterThan as u32
        || op == Op::FOrdGreaterThanEqual as u32
        || op == Op::FOrdEqual as u32
        || op == Op::FOrdNotEqual as u32
        || op == Op::FMul as u32
        || op == Op::FAdd as u32
        || op == Op::FSub as u32
        || op == Op::FDiv as u32
        || op == Op::FNegate as u32
    {
        return true;
    }
    op == OP_EXT_INST && inst.len() >= 5 && inst[3] == glsl && is_pure_ext_id(inst[4])
}

#[derive(Clone, Copy)]
struct CmpFact {
    /// True means `lhs >= val` (`unsigned`); false means `lhs < val` (`unsigned`).
    is_ge: bool,
    lhs: u32,
    val: u64,
}

fn decode_u_bound(inst: &[u32], const_u64: &HashMap<u32, (u32, u64)>) -> Option<CmpFact> {
    if inst.len() != 5 {
        return None;
    }
    let (op, a, b) = (inst_op(inst), inst[3], inst[4]);
    let ac = const_u64.get(&a).map(|&(_, v)| v);
    let bc = const_u64.get(&b).map(|&(_, v)| v);
    match (op, ac, bc) {
        // c <= b  <=>  b >= c
        (OP_ULE, Some(c), None) => Some(CmpFact { is_ge: true, lhs: b, val: c }),
        // c < b   <=>  b >= c+1
        (OP_ULT, Some(c), None) => c.checked_add(1).map(|v| CmpFact { is_ge: true, lhs: b, val: v }),
        // a >= c
        (OP_UGE, None, Some(c)) => Some(CmpFact { is_ge: true, lhs: a, val: c }),
        // a > c   <=>  a >= c+1
        (OP_UGT, None, Some(c)) => c.checked_add(1).map(|v| CmpFact { is_ge: true, lhs: a, val: v }),
        // a < c
        (OP_ULT, None, Some(c)) => Some(CmpFact { is_ge: false, lhs: a, val: c }),
        // a <= c  <=>  a < c+1
        (OP_ULE, None, Some(c)) => c.checked_add(1).map(|v| CmpFact { is_ge: false, lhs: a, val: v }),
        // c > b   <=>  b < c
        (OP_UGT, Some(c), None) => Some(CmpFact { is_ge: false, lhs: b, val: c }),
        // c >= b  <=>  b < c+1
        (OP_UGE, Some(c), None) => c.checked_add(1).map(|v| CmpFact { is_ge: false, lhs: b, val: v }),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn opt_fn(
    f: &mut FnIr,
    glsl: u32,
    const_u64: &HashMap<u32, (u32, u64)>,
    no_contraction: &HashSet<u32>,
    true_id: u32,
    false_id: u32,
    mode: GvnMode,
    promote_nc: &mut Vec<u32>,
) -> GvnStats {
    let mut st = GvnStats::default();
    if mode == GvnMode::Local {
        let mut remap: HashMap<u32, u32> = HashMap::default();
        for (_, body) in &mut f.blocks {
            let mut tbl: HashMap<ExprKey, u32> = HashMap::default();
            for inst in body.iter_mut() {
                rewrite_map(inst, &remap);
                if !is_gvn_eligible(inst, glsl, mode) {
                    continue;
                }
                let Some(rid) = inst_def(inst) else { continue };
                let key = make_key(inst);
                if let Some(&prev) = tbl.get(&key) {
                    if no_contraction.contains(&rid) && !no_contraction.contains(&prev) {
                        promote_nc.push(prev);
                    }
                    remap.insert(rid, prev);
                    st.exprs_deduped += 1;
                } else {
                    tbl.insert(key, rid);
                }
            }
        }
        if !remap.is_empty() {
            for (_, body) in &mut f.blocks {
                for inst in body {
                    rewrite_map(inst, &remap);
                }
            }
        }
        return st;
    }

    let n = f.blocks.len();
    let (idom, children) = compute_idom(&f.blocks);
    let l2i: HashMap<u32, usize> = f.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
    let mut preds = vec![Vec::new(); n];
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        if let Some(t) = body.last() {
            for s in super::ir::term_succs(t) {
                if let Some(&si) = l2i.get(&s) {
                    preds[si].push(bi);
                }
            }
        }
    }
    let mut bool_defs: HashMap<u32, Vec<u32>> = HashMap::default();
    for (_, body) in &f.blocks {
        for inst in body {
            if let Some(d) = inst_def(inst)
                && matches!(
                    inst_op(inst),
                    OP_LOG_AND | OP_LOG_OR | OP_LOG_NOT | OP_ULT | OP_ULE | OP_UGT | OP_UGE
                )
            {
                bool_defs.insert(d, inst.clone());
            }
        }
    }

    let mut tbl: HashMap<ExprKey, u32> = HashMap::default();
    let mut expr_undo: Vec<ExprKey> = Vec::new();
    let mut known_bool: HashMap<u32, bool> = HashMap::default();
    let mut bool_undo: Vec<(u32, Option<bool>)> = Vec::new();
    let mut u_min: HashMap<u32, u64> = HashMap::default();
    let mut u_min_undo: Vec<(u32, Option<u64>)> = Vec::new();
    let mut u_max: HashMap<u32, u64> = HashMap::default(); // exclusive upper bound
    let mut u_max_undo: Vec<(u32, Option<u64>)> = Vec::new();
    let mut remap: HashMap<u32, u32> = HashMap::default();

    let push_bool = |id: u32,
                     val: bool,
                     known_bool: &mut HashMap<u32, bool>,
                     bool_undo: &mut Vec<(u32, Option<bool>)>,
                     u_min: &mut HashMap<u32, u64>,
                     u_min_undo: &mut Vec<(u32, Option<u64>)>,
                     u_max: &mut HashMap<u32, u64>,
                     u_max_undo: &mut Vec<(u32, Option<u64>)>| {
        let mut stack = vec![(id, val)];
        while let Some((cid, cv)) = stack.pop() {
            let prev = known_bool.insert(cid, cv);
            if prev != Some(cv) {
                bool_undo.push((cid, prev));
            }
            if let Some(def) = bool_defs.get(&cid) {
                let op = inst_op(def);
                if cv && op == OP_LOG_AND && def.len() == 5 {
                    stack.push((def[3], true));
                    stack.push((def[4], true));
                } else if !cv && op == OP_LOG_OR && def.len() == 5 {
                    stack.push((def[3], false));
                    stack.push((def[4], false));
                } else if op == OP_LOG_NOT && def.len() == 4 {
                    stack.push((def[3], !cv));
                } else if let Some(fact) = decode_u_bound(def, const_u64) {
                    let is_ge = if cv { fact.is_ge } else { !fact.is_ge };
                    if is_ge {
                        let cur = u_min.get(&fact.lhs).copied();
                        if cur.is_none_or(|old| fact.val > old) {
                            u_min_undo.push((fact.lhs, cur));
                            u_min.insert(fact.lhs, fact.val);
                        }
                    } else {
                        let cur = u_max.get(&fact.lhs).copied();
                        if cur.is_none_or(|old| fact.val < old) {
                            u_max_undo.push((fact.lhs, cur));
                            u_max.insert(fact.lhs, fact.val);
                        }
                    }
                }
            }
        }
    };

    // Explicit iterative DFS over dominator tree (no recursion overflow on 5,000-block shaders!).
    let mut stack: Vec<(usize, bool, usize, usize, usize, usize)> = vec![(0, false, 0, 0, 0, 0)];
    let mut visited = vec![false; n];
    while let Some((bi, exiting, em, bm, mn, mx)) = stack.pop() {
        if exiting {
            while expr_undo.len() > em {
                if let Some(k) = expr_undo.pop() {
                    tbl.remove(&k);
                }
            }
            while bool_undo.len() > bm {
                if let Some((k, prev)) = bool_undo.pop() {
                    match prev {
                        Some(v) => known_bool.insert(k, v),
                        None => known_bool.remove(&k),
                    };
                }
            }
            while u_min_undo.len() > mn {
                if let Some((k, prev)) = u_min_undo.pop() {
                    match prev {
                        Some(v) => u_min.insert(k, v),
                        None => u_min.remove(&k),
                    };
                }
            }
            while u_max_undo.len() > mx {
                if let Some((k, prev)) = u_max_undo.pop() {
                    match prev {
                        Some(v) => u_max.insert(k, v),
                        None => u_max.remove(&k),
                    };
                }
            }
            continue;
        }
        if visited[bi] {
            continue;
        }
        visited[bi] = true;
        let em0 = expr_undo.len();
        let bm0 = bool_undo.len();
        let mn0 = u_min_undo.len();
        let mx0 = u_max_undo.len();

        // If `bi` has a single predecessor `p` ending in `OpBranchConditional cond t f`, learn edge fact!
        if preds[bi].len() == 1 {
            let p = preds[bi][0];
            if idom[bi] == Some(p)
                && let Some(term) = f.blocks[p].1.last()
                && inst_op(term) == OP_BRANCH_CONDITIONAL
                && term.len() >= 4
                && term[2] != term[3]
            {
                let my_lbl = f.blocks[bi].0;
                if term[2] == my_lbl {
                    push_bool(
                        term[1],
                        true,
                        &mut known_bool,
                        &mut bool_undo,
                        &mut u_min,
                        &mut u_min_undo,
                        &mut u_max,
                        &mut u_max_undo,
                    );
                } else if term[3] == my_lbl {
                    push_bool(
                        term[1],
                        false,
                        &mut known_bool,
                        &mut bool_undo,
                        &mut u_min,
                        &mut u_min_undo,
                        &mut u_max,
                        &mut u_max_undo,
                    );
                }
            }
        }

        // Process instructions in `bi`.
        let body = &mut f.blocks[bi].1;
        let mut collapse_term: Option<u32> = None;
        let last_idx = body.len().saturating_sub(1);
        for (ii, inst) in body.iter_mut().enumerate() {
            rewrite_map(inst, &remap);
            if ii == last_idx
                && inst_op(inst) == OP_BRANCH_CONDITIONAL
                && inst.len() >= 4
                && let Some(&bv) = known_bool.get(&inst[1])
            {
                collapse_term = Some(if bv { inst[2] } else { inst[3] });
                st.bounds_folded += 1;
                continue;
            }
            if let Some(rid) = inst_def(inst) {
                if let Some(&bv) = known_bool.get(&rid) {
                    remap.insert(rid, if bv { true_id } else { false_id });
                    st.bounds_folded += 1;
                    continue;
                }
                if let Some(fact) = decode_u_bound(inst, const_u64) {
                    let proven = if fact.is_ge {
                        if u_min.get(&fact.lhs).is_some_and(|&lo| lo >= fact.val) {
                            Some(true)
                        } else if u_max.get(&fact.lhs).is_some_and(|&hi| hi <= fact.val) {
                            Some(false)
                        } else {
                            None
                        }
                    } else if u_max.get(&fact.lhs).is_some_and(|&hi| hi <= fact.val) {
                        Some(true)
                    } else if u_min.get(&fact.lhs).is_some_and(|&lo| lo >= fact.val) {
                        Some(false)
                    } else {
                        None
                    };
                    if let Some(pv) = proven {
                        remap.insert(rid, if pv { true_id } else { false_id });
                        st.bounds_folded += 1;
                        continue;
                    }
                }
                if inst_op(inst) == OP_SELECT && inst.len() == 6
                    && let Some(&bv) = known_bool.get(&inst[3])
                {
                    remap.insert(rid, if bv { inst[4] } else { inst[5] });
                    st.bounds_folded += 1;
                    continue;
                }
                if inst_op(inst) == OP_LOG_AND && inst.len() == 5 {
                    let a = known_bool.get(&inst[3]).copied();
                    let b = known_bool.get(&inst[4]).copied();
                    if a == Some(false) || b == Some(false) {
                        remap.insert(rid, false_id);
                        st.bounds_folded += 1;
                        continue;
                    } else if a == Some(true) {
                        remap.insert(rid, inst[4]);
                        st.bounds_folded += 1;
                        continue;
                    } else if b == Some(true) {
                        remap.insert(rid, inst[3]);
                        st.bounds_folded += 1;
                        continue;
                    }
                }
                if inst_op(inst) == OP_LOG_OR && inst.len() == 5 {
                    let a = known_bool.get(&inst[3]).copied();
                    let b = known_bool.get(&inst[4]).copied();
                    if a == Some(true) || b == Some(true) {
                        remap.insert(rid, true_id);
                        st.bounds_folded += 1;
                        continue;
                    } else if a == Some(false) {
                        remap.insert(rid, inst[4]);
                        st.bounds_folded += 1;
                        continue;
                    } else if b == Some(false) {
                        remap.insert(rid, inst[3]);
                        st.bounds_folded += 1;
                        continue;
                    }
                }
                if is_gvn_eligible(inst, glsl, mode) {
                    let key = make_key(inst);
                    if let Some(&prev) = tbl.get(&key) {
                        if no_contraction.contains(&rid) && !no_contraction.contains(&prev) {
                            promote_nc.push(prev);
                        }
                        remap.insert(rid, prev);
                        st.exprs_deduped += 1;
                    } else {
                        tbl.insert(key.clone(), rid);
                        expr_undo.push(key);
                    }
                }
            }
        }
        if let Some(target) = collapse_term {
            // Drop preceding OpSelectionMerge when converting BranchConditional -> Branch.
            body.pop();
            if body.last().is_some_and(|i| inst_op(i) == OP_SELECTION_MERGE) {
                body.pop();
            }
            body.push(enc(OP_BRANCH, &[target]));
        }

        stack.push((bi, true, em0, bm0, mn0, mx0));
        for &c in children[bi].iter().rev() {
            stack.push((c, false, 0, 0, 0, 0));
        }
    }

    if !remap.is_empty() {
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
        // Keep `resolve_id` imported cleanly.
        let _ = resolve_id(&remap, 0);
    }
    st
}

fn make_key(inst: &[u32]) -> ExprKey {
    let op = inst_op(inst);
    let ty = inst[1];
    let mut ops = inst[3..].to_vec();
    // Canonicalize commutative binary integer/logical ops.
    if ops.len() == 2
        && matches!(
            op,
            OP_IADD | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_IEQ | OP_INEQ | OP_LOG_AND | OP_LOG_OR
        )
        && ops[0] > ops[1]
    {
        ops.swap(0, 1);
    }
    ExprKey { op, ty, ops }
}
