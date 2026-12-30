//! O(N) scoped dominator-tree pure GVN and constant-offset unsigned/signed
//! bound + `IEqual` implication folding for [`super::rt_resolve_slim`].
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
    rewrite_map,
};

#[path = "rt_resolve_slim_gvn_bounds.rs"]
mod bounds;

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
            &m.int_tys,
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
                || (op == OP_EXT_INST
                    && inst.len() >= 5
                    && inst[3] == glsl
                    && is_pure_ext_id(inst[4]));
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

#[allow(clippy::too_many_arguments)]
fn opt_fn(
    f: &mut FnIr,
    glsl: u32,
    const_u64: &HashMap<u32, (u32, u64)>,
    int_tys: &HashMap<u32, (u32, u32)>,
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
                    OP_LOG_AND
                        | OP_LOG_OR
                        | OP_LOG_NOT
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
                )
            {
                bool_defs.insert(d, inst.clone());
            }
        }
    }

    let mut tbl: HashMap<ExprKey, u32> = HashMap::default();
    let mut expr_undo: Vec<ExprKey> = Vec::new();
    let mut facts = bounds::FactState::new();
    let mut remap: HashMap<u32, u32> = HashMap::default();

    let mut stack: Vec<(usize, bool, usize, bounds::Mark)> = vec![(0, false, 0, facts.mark())];
    let mut visited = vec![false; n];
    while let Some((bi, exiting, em, fm)) = stack.pop() {
        if exiting {
            while expr_undo.len() > em {
                if let Some(k) = expr_undo.pop() {
                    tbl.remove(&k);
                }
            }
            facts.rollback(fm);
            continue;
        }
        if visited[bi] {
            continue;
        }
        visited[bi] = true;
        let em0 = expr_undo.len();
        let fm0 = facts.mark();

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
                    facts.push_bool(term[1], true, &bool_defs, const_u64, int_tys);
                } else if term[3] == my_lbl {
                    facts.push_bool(term[1], false, &bool_defs, const_u64, int_tys);
                }
            }
        }

        let body = &mut f.blocks[bi].1;
        let mut collapse_term: Option<u32> = None;
        let last_idx = body.len().saturating_sub(1);
        for (ii, inst) in body.iter_mut().enumerate() {
            rewrite_map(inst, &remap);
            if ii == last_idx
                && inst_op(inst) == OP_BRANCH_CONDITIONAL
                && inst.len() >= 4
                && let Some(&bv) = facts.known_bool.get(&inst[1])
            {
                collapse_term = Some(if bv { inst[2] } else { inst[3] });
                st.bounds_folded += 1;
                continue;
            }
            if let Some(rid) = inst_def(inst) {
                if let Some(&bv) = facts.known_bool.get(&rid) {
                    remap.insert(rid, if bv { true_id } else { false_id });
                    st.bounds_folded += 1;
                    continue;
                }
                if let Some(pv) = facts.prove_cmp(inst, const_u64, int_tys) {
                    remap.insert(rid, if pv { true_id } else { false_id });
                    st.bounds_folded += 1;
                    continue;
                }
                if inst_op(inst) == OP_SELECT
                    && inst.len() == 6
                    && let Some(&bv) = facts.known_bool.get(&inst[3])
                {
                    remap.insert(rid, if bv { inst[4] } else { inst[5] });
                    st.bounds_folded += 1;
                    continue;
                }
                if inst_op(inst) == OP_LOG_AND && inst.len() == 5 {
                    let a = facts.known_bool.get(&inst[3]).copied();
                    let b = facts.known_bool.get(&inst[4]).copied();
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
                    let a = facts.known_bool.get(&inst[3]).copied();
                    let b = facts.known_bool.get(&inst[4]).copied();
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
            body.pop();
            if body.last().is_some_and(|i| inst_op(i) == OP_SELECTION_MERGE) {
                body.pop();
            }
            body.push(enc(OP_BRANCH, &[target]));
        }

        stack.push((bi, true, em0, fm0));
        for &c in children[bi].iter().rev() {
            stack.push((c, false, 0, fm0));
        }
    }

    if !remap.is_empty() {
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
    }
    st
}

fn make_key(inst: &[u32]) -> ExprKey {
    let op = inst_op(inst);
    let ty = inst[1];
    let mut ops = inst[3..].to_vec();
    if ops.len() == 2
        && matches!(
            op,
            OP_IADD
                | OP_BITWISE_AND
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_IEQ
                | OP_INEQ
                | OP_LOG_AND
                | OP_LOG_OR
        )
        && ops[0] > ops[1]
    {
        ops.swap(0, 1);
    }
    ExprKey { op, ty, ops }
}
