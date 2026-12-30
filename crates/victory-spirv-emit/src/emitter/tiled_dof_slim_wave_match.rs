//! Pattern matchers and full-wave/reconvergence analysis helpers for
//! [`super::wave`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::BuiltIn;

use super::super::ir::{
    Cfg, FuncIr, ModIr, OP_ACCESS_CHAIN, OP_BITWISE_XOR, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_EXTRACT, OP_CONTROL_BARRIER, OP_GROUP_BALLOT, OP_IADD, OP_IEQUAL,
    OP_IN_BOUNDS_AC, OP_INOT_EQUAL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR,
    OP_LOOP_MERGE, OP_MEMORY_BARRIER, OP_SELECTION_MERGE, OP_STORE, SC_FUNCTION, SC_PRIVATE,
    SC_WORKGROUP, SCOPE_SUBGROUP, SCOPE_WORKGROUP, inst_op, is_atomic_op, succ_labels,
};

pub(in crate::emitter::tiled_dof_slim) fn is_const_u32(m: &ModIr, id: u32, val: u32) -> bool {
    m.const_int
        .get(&id)
        .is_some_and(|&(ty, v)| m.int_width.get(&ty) == Some(&32) && v as u32 == val)
}

/// Checks whether `q` is strictly the boolean negation of `p` (`!p`), including
/// De Morgan (`p = a || b`, `q = !a && !b` or `p = a && b`, `q = !a || !b`) and
/// integer equality pairs (`IEqual(x, c)` vs `INotEqual(x, c)`).
pub(super) fn is_bool_negation(m: &ModIr, defs: &HashMap<u32, Vec<u32>>, p: u32, q: u32) -> bool {
    if p == q {
        return false;
    }
    let is_not_pair = |a: u32, b: u32| -> bool {
        if let Some(da) = defs.get(&a)
            && inst_op(da) == OP_LOGICAL_NOT
            && da.len() == 4
            && da[3] == b
        {
            return true;
        }
        if let Some(db) = defs.get(&b)
            && inst_op(db) == OP_LOGICAL_NOT
            && db.len() == 4
            && db[3] == a
        {
            return true;
        }
        if let (Some(da), Some(db)) = (defs.get(&a), defs.get(&b)) {
            let (oa, ob) = (inst_op(da), inst_op(db));
            if da.len() == 5
                && db.len() == 5
                && ((oa == OP_IEQUAL && ob == OP_INOT_EQUAL)
                    || (oa == OP_INOT_EQUAL && ob == OP_IEQUAL))
            {
                let same_ord = da[3] == db[3] && da[4] == db[4];
                let same_swap = da[3] == db[4] && da[4] == db[3];
                if same_ord || same_swap {
                    return true;
                }
            }
        }
        let _ = m;
        false
    };
    if is_not_pair(p, q) {
        return true;
    }
    if let (Some(dp), Some(dq)) = (defs.get(&p), defs.get(&q)) {
        let (op_p, op_q) = (inst_op(dp), inst_op(dq));
        if dp.len() == 5
            && dq.len() == 5
            && ((op_p == OP_LOGICAL_OR && op_q == OP_LOGICAL_AND)
                || (op_p == OP_LOGICAL_AND && op_q == OP_LOGICAL_OR))
        {
            let (p0, p1) = (dp[3], dp[4]);
            let (q0, q1) = (dq[3], dq[4]);
            return (is_not_pair(p0, q0) && is_not_pair(p1, q1))
                || (is_not_pair(p0, q1) && is_not_pair(p1, q0));
        }
    }
    false
}

/// Matched full-wave64 ballot exchange via Workgroup array.
pub(super) struct BallotXchg {
    pub(super) bi: usize,
    pub(super) store_ii: usize,
    pub(super) barrier_ii: usize,
    pub(super) load_ii: usize,
    pub(super) pred: u32,
    pub(super) b0_id: u32,
    pub(super) other_id: u32,
    pub(super) u32_ty: u32,
    pub(super) wg_var: u32,
    pub(super) tid_var: u32,
    pub(super) load_ptr: u32,
    pub(super) store_ptr: u32,
    pub(super) bank_base: Option<u32>,
}

fn match_wg_ac(defs: &HashMap<u32, Vec<u32>>, ptr: u32) -> Option<(u32, u32)> {
    let iw = defs.get(&ptr)?;
    let op = inst_op(iw);
    if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC) && iw.len() == 5 {
        Some((iw[3], iw[4]))
    } else {
        None
    }
}

fn match_tid_load(m: &ModIr, defs: &HashMap<u32, Vec<u32>>, id: u32) -> Option<u32> {
    let iw = defs.get(&id)?;
    if inst_op(iw) == OP_LOAD
        && iw.len() >= 4
        && m.builtin_vars.get(&iw[3]) == Some(&(BuiltIn::LocalInvocationIndex as u32))
    {
        Some(iw[3])
    } else {
        None
    }
}

pub(super) fn match_base_plus(m: &ModIr, defs: &HashMap<u32, Vec<u32>>, idx: u32) -> (Option<u32>, u32) {
    if let Some(iw) = defs.get(&idx)
        && inst_op(iw) == OP_IADD
        && iw.len() == 5
    {
        if match_tid_load(m, defs, iw[4]).is_some() {
            return (Some(iw[3]), iw[4]);
        }
        if match_tid_load(m, defs, iw[3]).is_some() {
            return (Some(iw[4]), iw[3]);
        }
        if m.const_int.contains_key(&iw[3]) {
            return (Some(iw[3]), iw[4]);
        }
        if m.const_int.contains_key(&iw[4]) {
            return (Some(iw[4]), iw[3]);
        }
    }
    (None, idx)
}

pub(super) fn match_ballot_xchg(
    m: &ModIr,
    defs: &HashMap<u32, Vec<u32>>,
    bi: usize,
    barrier_ii: usize,
    insts: &[Vec<u32>],
) -> Option<BallotXchg> {
    let bar = &insts[barrier_ii];
    if inst_op(bar) != OP_CONTROL_BARRIER || bar.len() != 4 {
        return None;
    }
    if !is_const_u32(m, bar[1], SCOPE_WORKGROUP) || !is_const_u32(m, bar[2], SCOPE_WORKGROUP) {
        return None;
    }
    if barrier_ii == 0 || barrier_ii + 1 >= insts.len() {
        return None;
    }
    let mut store_ii = None;
    for ii in (0..barrier_ii).rev() {
        let iw = &insts[ii];
        let op = inst_op(iw);
        if op == OP_STORE && iw.len() >= 3 {
            let sc = m
                .type_of
                .get(&iw[1])
                .and_then(|t| m.ptr_sc.get(t))
                .copied()
                .or_else(|| m.var_sc.get(&iw[1]).copied());
            if matches!(sc, Some(SC_FUNCTION | SC_PRIVATE)) {
                continue;
            }
            store_ii = Some(ii);
            break;
        }
        if matches!(op, OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_LOAD) || is_atomic_op(op) {
            return None;
        }
    }
    let store_ii = store_ii?;
    let st = &insts[store_ii];
    let (wg_var, st_idx) = match_wg_ac(defs, st[1])?;
    if m.var_sc.get(&wg_var) != Some(&SC_WORKGROUP) {
        return None;
    }
    let b0_id = st[2];
    let b0_iw = defs.get(&b0_id)?;
    if inst_op(b0_iw) != OP_COMPOSITE_EXTRACT || b0_iw.len() != 5 || b0_iw[4] != 0 {
        return None;
    }
    let bal_iw = defs.get(&b0_iw[3])?;
    if inst_op(bal_iw) != OP_GROUP_BALLOT || bal_iw.len() != 5 {
        return None;
    }
    if !is_const_u32(m, bal_iw[3], SCOPE_SUBGROUP) {
        return None;
    }
    let (bank_base, tid_id) = match_base_plus(m, defs, st_idx);
    let tid_var = match_tid_load(m, defs, tid_id)?;
    let u32_ty = b0_iw[1];

    let mut load_ii = None;
    for (ii, iw) in insts.iter().enumerate().skip(barrier_ii + 1) {
        let op = inst_op(iw);
        if op == OP_LOAD && iw.len() >= 4 {
            if let Some((lwg, lidx)) = match_wg_ac(defs, iw[3])
                && lwg == wg_var
            {
                load_ii = Some(ii);
                let (lbank, lxor) = if let Some(iw) = defs.get(&lidx)
                    && inst_op(iw) == OP_IADD
                    && iw.len() == 5
                {
                    if bank_base == Some(iw[3]) {
                        (Some(iw[3]), iw[4])
                    } else if bank_base == Some(iw[4]) {
                        (Some(iw[4]), iw[3])
                    } else {
                        match_base_plus(m, defs, lidx)
                    }
                } else {
                    match_base_plus(m, defs, lidx)
                };
                if lbank != bank_base {
                    return None;
                }
                let xiw = defs.get(&lxor)?;
                if inst_op(xiw) != OP_BITWISE_XOR || xiw.len() != 5 {
                    return None;
                }
                let ok = (xiw[3] == tid_id && is_const_u32(m, xiw[4], 32))
                    || (xiw[4] == tid_id && is_const_u32(m, xiw[3], 32));
                if !ok {
                    return None;
                }
                break;
            }
            return None;
        }
        if matches!(op, OP_CONTROL_BARRIER | OP_MEMORY_BARRIER) || is_atomic_op(op) {
            return None;
        }
        if op == OP_STORE && iw.len() >= 2 {
            let sc = m
                .type_of
                .get(&iw[1])
                .and_then(|t| m.ptr_sc.get(t))
                .copied()
                .or_else(|| m.var_sc.get(&iw[1]).copied());
            if !matches!(sc, Some(SC_FUNCTION | SC_PRIVATE)) {
                return None;
            }
        }
    }
    let load_ii = load_ii?;
    let ld = &insts[load_ii];
    Some(BallotXchg {
        bi,
        store_ii,
        barrier_ii,
        load_ii,
        pred: bal_iw[4],
        b0_id,
        other_id: ld[2],
        u32_ty,
        wg_var,
        tid_var,
        load_ptr: ld[3],
        store_ptr: st[1],
        bank_base,
    })
}

/// Computes blocks guaranteed to be executed by ALL 64 lanes (no enclosing loop,
/// return, kill, or demote).
pub(super) fn full_wave_blocks(m: &ModIr, f: &FuncIr, cfg: &Cfg) -> Vec<bool> {
    let n = f.blocks.len();
    let mut full = vec![false; n];
    if n == 0 || m.has_demote_or_kill || m.local_size_prod != Some(64) {
        return full;
    }
    let mut sel_merge_for: HashMap<usize, usize> = HashMap::default();
    let mut has_loop_or_ret = vec![false; n];
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut sm = None;
        for iw in &b.insts {
            let op = inst_op(iw);
            if op == OP_SELECTION_MERGE && iw.len() >= 2 {
                sm = cfg.label_to_idx.get(&iw[1]).copied();
            } else if op == OP_LOOP_MERGE {
                has_loop_or_ret[bi] = true;
            }
        }
        if let Some(term) = b.insts.last() {
            let top = inst_op(term);
            if top == OP_BRANCH_CONDITIONAL && let Some(mb) = sm {
                sel_merge_for.insert(bi, mb);
            } else if matches!(top, super::super::ir::OP_RETURN | super::super::ir::OP_RETURN_VALUE | super::super::ir::OP_UNREACHABLE) {
                has_loop_or_ret[bi] = true;
            }
        }
    }
    full[0] = true;
    let mut stack = vec![0usize];
    let mut seen = vec![false; n];
    seen[0] = true;
    while let Some(bi) = stack.pop() {
        if has_loop_or_ret[bi] {
            continue;
        }
        if let Some(&mb) = sel_merge_for.get(&bi) {
            if !seen[mb] && !branch_has_early_exit(cfg, bi, mb, &has_loop_or_ret) {
                seen[mb] = true;
                full[mb] = true;
                stack.push(mb);
            }
            continue;
        }
        if let Some(term) = f.blocks[bi].insts.last()
            && inst_op(term) == OP_BRANCH
            && let Some(&nxt) = succ_labels(term).first().and_then(|l| cfg.label_to_idx.get(l))
            && cfg.preds[nxt].len() == 1
            && !seen[nxt]
        {
            seen[nxt] = true;
            full[nxt] = true;
            stack.push(nxt);
        }
    }
    full
}

pub(super) fn branch_has_early_exit(
    cfg: &Cfg,
    hdr: usize,
    merge: usize,
    has_loop_or_ret: &[bool],
) -> bool {
    let mut stack: Vec<usize> = cfg.succs[hdr].iter().copied().filter(|&s| s != merge).collect();
    let mut vis: HashSet<usize> = HashSet::default();
    while let Some(u) = stack.pop() {
        if !vis.insert(u) {
            continue;
        }
        if has_loop_or_ret[u] {
            return true;
        }
        for &s in &cfg.succs[u] {
            if s != merge {
                stack.push(s);
            }
        }
    }
    false
}

/// Checks whether `cond` is a wave64-uniform all-zero-ballot skip guard
/// `LogicalAnd(IEqual(b0 | other, 0), LogicalNot(p))` (so the `false` arm
/// runs with the exact same active-lane mask as the header!).
pub(super) fn is_all_zero_guard(
    m: &ModIr,
    defs: &HashMap<u32, Vec<u32>>,
    cond: u32,
    xchg_or_by_pred: &HashMap<u32, u32>,
) -> bool {
    let Some(ciw) = defs.get(&cond) else { return false };
    if inst_op(ciw) != OP_LOGICAL_AND || ciw.len() != 5 {
        return false;
    }
    let check_pair = |z_id: u32, np_id: u32| -> bool {
        let Some(ziw) = defs.get(&z_id) else { return false };
        if inst_op(ziw) != OP_IEQUAL || ziw.len() != 5 {
            return false;
        }
        let or_id = if is_const_u32(m, ziw[3], 0) {
            ziw[4]
        } else if is_const_u32(m, ziw[4], 0) {
            ziw[3]
        } else {
            return false;
        };
        let Some(npiw) = defs.get(&np_id) else { return false };
        if inst_op(npiw) != OP_LOGICAL_NOT || npiw.len() != 4 {
            return false;
        }
        let pred = npiw[3];
        xchg_or_by_pred.get(&pred) == Some(&or_id)
    };
    check_pair(ciw[3], ciw[4]) || check_pair(ciw[4], ciw[3])
}
