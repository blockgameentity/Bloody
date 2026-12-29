//! Dominated constant-offset unsigned bounds elimination, duplicate loop
//! counter consolidation, and loop-invariant pure hoisting for
//! [`super::hair_sim_slim`].

use std::collections::{HashMap, HashSet};

use super::ir::{
    Cfg, FuncIr, ModuleIr, OP_BRANCH, OP_BRANCH_COND, OP_IADD, OP_LOOP_MERGE, OP_PHI, OP_UGT,
    OP_UGE, OP_ULT, OP_ULE, before_term, def_id, inst_op, is_pure_op, remap_func, visit_uses,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BoundsStats {
    pub(crate) dom_bounds: usize,
    pub(crate) loop_inv_hoisted: usize,
    pub(crate) dup_phi: usize,
}

impl BoundsStats {
    pub(crate) fn any(self) -> bool {
        self.dom_bounds > 0 || self.loop_inv_hoisted > 0 || self.dup_phi > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.dom_bounds += o.dom_bounds;
        self.loop_inv_hoisted += o.loop_inv_hoisted;
        self.dup_phi += o.dup_phi;
    }
}

pub(super) fn run(m: &mut ModuleIr, allow_licm: bool) -> BoundsStats {
    let mut stats = BoundsStats::default();
    let true_id = if m.bool_ty != 0 { m.ensure_bool(true) } else { 0 };
    let false_id = if m.bool_ty != 0 { m.ensure_bool(false) } else { 0 };
    let glsl_id = m.glsl_id;
    let bool_ty = m.bool_ty;

    for f in &mut m.funcs {
        stats.add(dom_bounds_func(
            f,
            bool_ty,
            true_id,
            false_id,
            &m.const_u32,
            &m.const_i32,
        ));
        stats.add(dedup_loop_phis(f));
        if allow_licm {
            stats.add(licm_func(f, glsl_id));
        }
    }
    stats
}

/// Unsigned interval `[lo, hi]` known for a value ID along a dominator path.
#[derive(Clone, Copy)]
struct URange {
    lo: u32,
    hi: u32,
}

fn dom_bounds_func(
    f: &mut FuncIr,
    bool_ty: u32,
    true_id: u32,
    false_id: u32,
    const_u32: &HashMap<u32, u32>,
    const_i32: &HashMap<u32, i32>,
) -> BoundsStats {
    let mut st = BoundsStats::default();
    if bool_ty == 0 || f.blocks.is_empty() {
        return st;
    }
    let cfg = Cfg::build(&f.blocks);
    let l2i: HashMap<u32, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label, i))
        .collect();
    let const_u = |id: u32| -> Option<u32> {
        const_u32
            .get(&id)
            .copied()
            .or_else(|| const_i32.get(&id).map(|&v| v as u32))
    };
    let mut def_cmp: HashMap<u32, (u32, u32, u32)> = HashMap::new();
    for b in &f.blocks {
        for inst in &b.insts {
            let op = inst_op(inst);
            if matches!(op, OP_ULT | OP_ULE | OP_UGT | OP_UGE)
                && inst.len() == 5
                && inst[1] == bool_ty
            {
                def_cmp.insert(inst[2], (op, inst[3], inst[4]));
            }
        }
    }
    if def_cmp.is_empty() {
        return st;
    }

    let mut known: Vec<HashMap<u32, URange>> = vec![HashMap::new(); f.blocks.len()];
    let mut stack: Vec<(usize, HashMap<u32, URange>)> = vec![(0, HashMap::new())];
    while let Some((bi, map)) = stack.pop() {
        known[bi] = map;
        for &child in &cfg.dom_children[bi] {
            let mut next = known[bi].clone();
            if cfg.preds[child].len() == 1
                && cfg.preds[child][0] == bi
                && let Some(term) = f.blocks[bi].insts.last()
                && inst_op(term) == OP_BRANCH_COND
                && term.len() >= 4
                && term[2] != term[3]
                && let Some(&(op, a, b)) = def_cmp.get(&term[1])
            {
                let is_true = l2i.get(&term[2]).copied() == Some(child);
                if let Some((var, lo, hi)) = extract_edge_range(op, a, b, is_true, const_u) {
                    let e = next.entry(var).or_insert(URange { lo: 0, hi: u32::MAX });
                    e.lo = e.lo.max(lo);
                    e.hi = e.hi.min(hi);
                }
            }
            stack.push((child, next));
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut drop_at: Vec<(usize, usize)> = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        if known[bi].is_empty() {
            continue;
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            if !matches!(op, OP_ULT | OP_ULE | OP_UGT | OP_UGE)
                || inst.len() != 5
                || inst[1] != bool_ty
            {
                continue;
            }
            if let Some(ans) = eval_cmp(op, inst[3], inst[4], &known[bi], const_u) {
                remap.insert(inst[2], if ans { true_id } else { false_id });
                drop_at.push((bi, ii));
                st.dom_bounds += 1;
            }
        }
    }
    if !remap.is_empty() {
        for (bi, ii) in drop_at.into_iter().rev() {
            f.blocks[bi].insts.remove(ii);
        }
        remap_func(f, &remap);
    }
    st
}

fn extract_edge_range(
    op: u32,
    a: u32,
    b: u32,
    is_true: bool,
    const_u: impl Fn(u32) -> Option<u32>,
) -> Option<(u32, u32, u32)> {
    // Normalize to `var <op> C` under true branch.
    let (var, c, norm_op) = if let Some(cv) = const_u(a) {
        let flip = match op {
            OP_ULT => OP_UGT,
            OP_ULE => OP_UGE,
            OP_UGT => OP_ULT,
            OP_UGE => OP_ULE,
            _ => return None,
        };
        (b, cv, flip)
    } else {
        (a, const_u(b)?, op)
    };
    let eff = if is_true {
        norm_op
    } else {
        match norm_op {
            OP_ULT => OP_UGE,
            OP_ULE => OP_UGT,
            OP_UGT => OP_ULE,
            OP_UGE => OP_ULT,
            _ => return None,
        }
    };
    let (lo, hi) = match eff {
        OP_ULT => (0, c.checked_sub(1)?),
        OP_ULE => (0, c),
        OP_UGT => (c.checked_add(1)?, u32::MAX),
        OP_UGE => (c, u32::MAX),
        _ => return None,
    };
    Some((var, lo, hi))
}

fn eval_cmp(
    op: u32,
    a: u32,
    b: u32,
    known: &HashMap<u32, URange>,
    const_u: impl Fn(u32) -> Option<u32>,
) -> Option<bool> {
    let ra = const_u(a)
        .map(|v| URange { lo: v, hi: v })
        .or_else(|| known.get(&a).copied())?;
    let rb = const_u(b)
        .map(|v| URange { lo: v, hi: v })
        .or_else(|| known.get(&b).copied())?;
    match op {
        OP_ULT => {
            if ra.hi < rb.lo {
                Some(true)
            } else if ra.lo >= rb.hi {
                Some(false)
            } else {
                None
            }
        }
        OP_ULE => {
            if ra.hi <= rb.lo {
                Some(true)
            } else if ra.lo > rb.hi {
                Some(false)
            } else {
                None
            }
        }
        OP_UGT => {
            if ra.lo > rb.hi {
                Some(true)
            } else if ra.hi <= rb.lo {
                Some(false)
            } else {
                None
            }
        }
        OP_UGE => {
            if ra.lo >= rb.hi {
                Some(true)
            } else if ra.hi < rb.lo {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Consolidates identical `OpPhi` nodes in the same block (including duplicate
/// induction counters `%3739 = Phi(0, %3739+1)` and `%3740 = Phi(0, %3740+1)`).
fn dedup_loop_phis(f: &mut FuncIr) -> BoundsStats {
    let mut st = BoundsStats::default();
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut drop_at: Vec<(usize, usize)> = Vec::new();
    let cfg = Cfg::build(&f.blocks);
    let mut def_add: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut def_add_loc: HashMap<u32, (usize, usize)> = HashMap::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst_op(inst) == OP_IADD && inst.len() == 5 {
                def_add.insert(inst[2], (inst[3], inst[4]));
                def_add_loc.insert(inst[2], (bi, ii));
            }
        }
    }

    type IndKey = (u32, u32, u32, u32, u32);
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut seen_exact: HashMap<(u32, Vec<(u32, u32)>), u32> = HashMap::new();
        let mut seen_ind: HashMap<IndKey, (u32, u32)> = HashMap::new();
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst_op(inst) != OP_PHI || inst.len() < 5 {
                continue;
            }
            let (ty, res) = (inst[1], inst[2]);
            let mut pairs: Vec<(u32, u32)> = inst[3..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| (p[0], p[1]))
                .collect();
            pairs.sort_unstable_by_key(|p| p.1);
            if let Some(&prev) = seen_exact.get(&(ty, pairs.clone())) {
                remap.insert(res, prev);
                drop_at.push((bi, ii));
                st.dup_phi += 1;
                continue;
            }
            // Check 2-entry induction counter: `phi = (init, lbl_pre), (step_id, lbl_back)`
            // where `step_id = IAdd(phi, step_const)`.
            if pairs.len() == 2 {
                for (i0, i1) in [(0, 1), (1, 0)] {
                    let (init, lp) = pairs[i0];
                    let (step_id, lb) = pairs[i1];
                    if let Some(&(a, c)) = def_add.get(&step_id) {
                        let k = if a == res {
                            Some(c)
                        } else if c == res {
                            Some(a)
                        } else {
                            None
                        };
                        if let Some(step_c) = k {
                            let key = (ty, init, lp, lb, step_c);
                            if let Some(&(prev_phi, prev_step)) = seen_ind.get(&key) {
                                remap.insert(res, prev_phi);
                                // Only remap `step_id -> prev_step` if `prev_step` strictly
                                // dominates `step_id`; otherwise a use between `step_id` and
                                // `prev_step` would become a forward-referenced ID.
                                if let (Some(&(pbi, pii)), Some(&(sbi, sii))) =
                                    (def_add_loc.get(&prev_step), def_add_loc.get(&step_id))
                                    && ((pbi == sbi && pii < sii)
                                        || (pbi != sbi && cfg.dominates(pbi, sbi)))
                                {
                                    remap.insert(step_id, prev_step);
                                }
                                drop_at.push((bi, ii));
                                st.dup_phi += 1;
                                break;
                            }
                            seen_ind.insert(key, (res, step_id));
                        }
                    }
                }
            }
            seen_exact.insert((ty, pairs), res);
        }
    }
    if !remap.is_empty() {
        for (bi, ii) in drop_at.into_iter().rev() {
            f.blocks[bi].insts.remove(ii);
        }
        remap_func(f, &remap);
    }
    st
}

/// Hoists pure loop-invariant instructions out of natural single-preheader loops.
fn licm_func(f: &mut FuncIr, glsl_id: u32) -> BoundsStats {
    let mut st = BoundsStats::default();
    if f.blocks.is_empty() {
        return st;
    }
    let cfg = Cfg::build(&f.blocks);
    let l2i: HashMap<u32, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label, i))
        .collect();

    // Find loops via `OpLoopMerge`.
    let mut loops: Vec<(usize, usize, HashSet<usize>)> = Vec::new();
    for (hi, b) in f.blocks.iter().enumerate() {
        let Some(lm) = b.insts.iter().find(|i| inst_op(i) == OP_LOOP_MERGE) else {
            continue;
        };
        if lm.len() < 3 {
            continue;
        }
        let Some(&merge_bi) = l2i.get(&lm[1]) else {
            continue;
        };
        let Some(&cont_bi) = l2i.get(&lm[2]) else {
            continue;
        };
        let _ = merge_bi;
        // Collect all blocks in the natural loop dominated by `hi` that can reach `cont_bi`.
        let mut body: HashSet<usize> = HashSet::new();
        body.insert(hi);
        let mut stack = vec![cont_bi];
        while let Some(u) = stack.pop() {
            if body.insert(u) {
                for &p in &cfg.preds[u] {
                    if !body.contains(&p) && cfg.dominates(hi, p) {
                        stack.push(p);
                    }
                }
            }
        }
        // Require a unique outside predecessor that unconditionally jumps to `hi`.
        let outside: Vec<usize> = cfg.preds[hi]
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside.len() != 1 {
            continue;
        }
        let pre = outside[0];
        let Some(pre_term) = f.blocks[pre].insts.last() else {
            continue;
        };
        if inst_op(pre_term) != OP_BRANCH || pre_term.get(1).copied() != Some(b.label) {
            continue;
        }
        loops.push((hi, pre, body));
    }

    // Hoist innermost/smaller loops first; cap total hoists to avoid exploding live ranges.
    loops.sort_by_key(|(_, _, body)| body.len());
    for (hi, pre, body) in loops {
        let mut loop_defs: HashSet<u32> = HashSet::new();
        for &bi in &body {
            for inst in &f.blocks[bi].insts {
                if let Some(id) = def_id(inst) {
                    loop_defs.insert(id);
                }
            }
        }
        let mut hoisted: Vec<Vec<u32>> = Vec::new();
        let mut drop_set: HashSet<(usize, usize)> = HashSet::new();
        // Only hoist from blocks that unconditionally execute on every iteration
        // (i.e. `hi` and its single-succ chain? Even safer: `hi` itself and blocks
        // strictly dominating the continue block `cont_bi`!).
        let hoist_blks: Vec<usize> = {
            let mut v = vec![hi];
            // Also include immediate single-entry unconditional body block right after header.
            if cfg.succs[hi].len() == 1 {
                let b1 = cfg.succs[hi][0];
                if b1 != hi && body.contains(&b1) && cfg.preds[b1].len() == 1 {
                    v.push(b1);
                }
            }
            v
        };
        for _ in 0..8 {
            let mut any = false;
            for &bi in &hoist_blks {
                for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                    if drop_set.contains(&(bi, ii)) || !is_pure_op(inst, glsl_id) {
                        continue;
                    }
                    // Skip potentially trapping / expensive ops? Only hoist pure arithmetic/bounds.
                    let Some(res) = def_id(inst) else { continue };
                    let mut inv = true;
                    let ok = visit_uses(inst, |u| {
                        if loop_defs.contains(&u) {
                            inv = false;
                        }
                    });
                    if ok && inv {
                        hoisted.push(inst.clone());
                        drop_set.insert((bi, ii));
                        loop_defs.remove(&res);
                        any = true;
                    }
                }
            }
            if !any {
                break;
            }
        }
        if !hoisted.is_empty() {
            let count = hoisted.len();
            let pos = before_term(&f.blocks[pre]);
            f.blocks[pre].insts.splice(pos..pos, hoisted);
            // Remove hoisted instructions from loop blocks in reverse index order.
            let mut by_blk: HashMap<usize, Vec<usize>> = HashMap::new();
            for (bi, ii) in drop_set {
                by_blk.entry(bi).or_default().push(ii);
            }
            for (bi, mut idxs) in by_blk {
                idxs.sort_unstable_by(|a, b| b.cmp(a));
                for ii in idxs {
                    f.blocks[bi].insts.remove(ii);
                }
            }
            st.loop_inv_hoisted += count;
        }
    }
    st
}
