//! Wave64-on-wave32 ballot/barrier cleanup sub-pass for [`super::tiled_dof_slim`]:
//! 1. Dead subgroup-scope `OpGroupNonUniformBallot/Shuffle/ShuffleXor/IAdd` removal.
//! 2. Same-predicate `OpGroupNonUniformBallot(Subgroup, p)` CSE across
//!    maximally reconvergent active-lane equivalence classes (`conv_epoch`),
//!    including across wave64-uniform `all_zero` ballot-skip guards.
//! 3. De Morgan complement-ballot wave64 exchange elimination (`8a807bf7`: 2 -> 1 barrier).
//! 4. Consecutive redundant `OpControlBarrier(WG, WG, sem)` merging.
//! 5. Immutable `Input` builtin `OpLoad` CSE (gated independently).

use victory_spirv::det::{HashMap, HashSet};

use super::super::compute_opt::visit_value_uses;
use super::ir::{
    ModIr, OP_ACCESS_CHAIN, OP_BITWISE_OR, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_CONTROL_BARRIER, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_FUNCTION_CALL,
    OP_GROUP_BALLOT, OP_IMAGE_WRITE, OP_IN_BOUNDS_AC, OP_LOAD, OP_LOOP_MERGE,
    OP_MEMORY_BARRIER, OP_NOT, OP_RETURN, OP_RETURN_VALUE, OP_SELECTION_MERGE, OP_STORE,
    OP_UNREACHABLE, SC_INPUT, SCOPE_SUBGROUP, SCOPE_WORKGROUP, apply_replacements, build_cfg,
    def_id, enc, inst_op, is_atomic_op, succ_labels,
};

#[path = "tiled_dof_slim_wave_match.rs"]
mod matcher;

use self::matcher::{
    BallotXchg, branch_has_early_exit, full_wave_blocks, is_all_zero_guard, is_bool_negation,
    is_const_u32, match_ballot_xchg, match_base_plus,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WaveStats {
    pub(super) ballots_cse: usize,
    pub(super) complement_barriers: usize,
    pub(super) barriers_merged: usize,
    pub(super) builtin_loads_cse: usize,
}

impl WaveStats {
    pub(super) fn any(self) -> bool {
        self.ballots_cse + self.complement_barriers + self.barriers_merged + self.builtin_loads_cse > 0
    }
}

pub(super) fn run_mode(m: &mut ModIr, do_builtins: bool) -> WaveStats {
    let mut stats = WaveStats::default();
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let mut new_not_defs: Vec<(usize, usize, usize, u32, u32, u32)> = Vec::new();

    for fi in 0..m.funcs.len() {
        let cfg = build_cfg(&m.funcs[fi].blocks);
        let full = full_wave_blocks(m, &m.funcs[fi], &cfg);
        let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
        for b in &m.funcs[fi].blocks {
            for iw in &b.insts {
                if let Some(d) = def_id(iw) {
                    defs.insert(d, iw.clone());
                }
            }
        }

        if do_builtins {
            let mut seen_bi: HashMap<u32, (usize, u32)> = HashMap::default();
            for &bi in &cfg.rpo {
                for iw in &m.funcs[fi].blocks[bi].insts {
                    if inst_op(iw) == OP_LOAD
                        && iw.len() == 4
                        && m.var_sc.get(&iw[3]) == Some(&SC_INPUT)
                        && m.builtin_vars.contains_key(&iw[3])
                    {
                        if let Some(&(dbi, prev)) = seen_bi.get(&iw[3])
                            && cfg.dominates(dbi, bi)
                        {
                            repl.insert(iw[2], prev);
                            stats.builtin_loads_cse += 1;
                        } else {
                            seen_bi.entry(iw[3]).or_insert((bi, iw[2]));
                        }
                    }
                }
            }
            continue;
        }

        // 1. Collect matched ballot exchanges (for complement elimination + all_zero guards).
        let mut all_xchgs: Vec<BallotXchg> = Vec::new();
        for (bi, b) in m.funcs[fi].blocks.iter().enumerate() {
            for (ii, iw) in b.insts.iter().enumerate() {
                if inst_op(iw) == OP_CONTROL_BARRIER
                    && let Some(x) = match_ballot_xchg(m, &defs, bi, ii, &b.insts)
                {
                    all_xchgs.push(x);
                }
            }
        }
        // Build `pred -> (b0 | other)` map for wave64-uniform `all_zero` skip detection.
        let mut xchg_or_by_pred: HashMap<u32, u32> = HashMap::default();
        for x in &all_xchgs {
            for iw in m.funcs[fi].blocks[x.bi].insts.iter().skip(x.load_ii + 1) {
                if inst_op(iw) == OP_BITWISE_OR
                    && iw.len() == 5
                    && ((iw[3] == x.b0_id && iw[4] == x.other_id)
                        || (iw[4] == x.b0_id && iw[3] == x.other_id))
                {
                    xchg_or_by_pred.insert(x.pred, iw[2]);
                }
            }
        }

        // 1b. Complement-ballot wave64 exchange elimination on full-wave blocks.
        let xchgs: Vec<&BallotXchg> = all_xchgs.iter().filter(|x| full[x.bi]).collect();
        if xchgs.len() >= 2 {
            let mut ptr_uses: HashMap<u32, usize> = HashMap::default();
            for b in &m.funcs[fi].blocks {
                for iw in &b.insts {
                    let _ = visit_value_uses(inst_op(iw) as u16, &iw[1..], |id| {
                        *ptr_uses.entry(id).or_default() += 1;
                    });
                }
            }
            let mut drop_insts: HashMap<usize, HashSet<usize>> = HashMap::default();
            for k in 0..xchgs.len() {
                let x2 = xchgs[k];
                let Some(bank_base) = x2.bank_base else { continue };
                let Some(bank_val) = m.const_int.get(&bank_base).map(|&(_, v)| v) else {
                    continue;
                };
                if ptr_uses.get(&x2.store_ptr).copied().unwrap_or(0) != 1
                    || ptr_uses.get(&x2.load_ptr).copied().unwrap_or(0) != 1
                {
                    continue;
                }
                let bank_aliased = defs.iter().any(|(&id, iw)| {
                    id != x2.store_ptr
                        && id != x2.load_ptr
                        && matches!(inst_op(iw), OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC)
                        && iw.len() == 5
                        && iw[3] == x2.wg_var
                        && match match_base_plus(m, &defs, iw[4]).0 {
                            Some(b) => {
                                b == bank_base
                                    || m.const_int.get(&b).map(|&(_, v)| v) == Some(bank_val)
                            }
                            None => bank_val == 0,
                        }
                });
                if bank_aliased {
                    continue;
                }
                let Some(x1) = xchgs[..k].iter().rev().find(|x1| {
                    x1.wg_var == x2.wg_var
                        && x1.tid_var == x2.tid_var
                        && x1.u32_ty == x2.u32_ty
                        && cfg.dominates(x1.bi, x2.bi)
                        && is_bool_negation(m, &defs, x1.pred, x2.pred)
                }) else {
                    continue;
                };
                let not_b0 = m.header[3];
                m.header[3] += 1;
                let not_other = m.header[3];
                m.header[3] += 1;
                new_not_defs.push((fi, x2.bi, x2.store_ii, x2.u32_ty, not_b0, x1.b0_id));
                new_not_defs.push((fi, x2.bi, x2.store_ii, x2.u32_ty, not_other, x1.other_id));
                repl.insert(x2.b0_id, not_b0);
                repl.insert(x2.other_id, not_other);
                let dm = drop_insts.entry(x2.bi).or_default();
                dm.insert(x2.store_ii);
                dm.insert(x2.barrier_ii);
                dm.insert(x2.load_ii);
                stats.complement_barriers += 1;
            }
            for (bi, ds) in drop_insts {
                let mut out = Vec::with_capacity(m.funcs[fi].blocks[bi].insts.len());
                for (ii, iw) in m.funcs[fi].blocks[bi].insts.drain(..).enumerate() {
                    if !ds.contains(&ii) {
                        out.push(iw);
                    }
                }
                m.funcs[fi].blocks[bi].insts = out;
            }
        }

        // 2. Consecutive redundant `OpControlBarrier(WG, WG, sem)` merging in same block.
        for bi in 0..m.funcs[fi].blocks.len() {
            let mut prev_bar: Option<(usize, u32)> = None;
            let mut drop = HashSet::default();
            for (ii, iw) in m.funcs[fi].blocks[bi].insts.iter().enumerate() {
                let op = inst_op(iw);
                if op == OP_CONTROL_BARRIER
                    && iw.len() == 4
                    && is_const_u32(m, iw[1], SCOPE_WORKGROUP)
                    && is_const_u32(m, iw[2], SCOPE_WORKGROUP)
                {
                    let Some(&(_, sem)) = m.const_int.get(&iw[3]) else {
                        prev_bar = None;
                        continue;
                    };
                    if let Some((p_ii, p_sem)) = prev_bar
                        && p_sem == sem as u32
                    {
                        drop.insert(ii);
                        stats.barriers_merged += 1;
                        prev_bar = Some((p_ii, p_sem));
                        continue;
                    }
                    prev_bar = Some((ii, sem as u32));
                } else if matches!(
                    op,
                    OP_STORE | OP_LOAD | OP_MEMORY_BARRIER | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE
                ) || is_atomic_op(op)
                    || op == OP_FUNCTION_CALL
                {
                    prev_bar = None;
                }
            }
            if !drop.is_empty() {
                let b = &mut m.funcs[fi].blocks[bi];
                let mut out = Vec::with_capacity(b.insts.len());
                for (ii, iw) in b.insts.drain(..).enumerate() {
                    if !drop.contains(&ii) {
                        out.push(iw);
                    }
                }
                b.insts = out;
            }
        }

        // 3. Same-predicate `OpGroupNonUniformBallot(Subgroup, p)` CSE across
        //    maximally-reconvergent active-lane equivalence classes (`conv_epoch`).
        let nblk = m.funcs[fi].blocks.len();
        let has_loop_or_ret: Vec<bool> = m.funcs[fi]
            .blocks
            .iter()
            .map(|b| {
                b.insts.iter().any(|iw| inst_op(iw) == OP_LOOP_MERGE)
                    || b.insts.last().is_some_and(|t| {
                        matches!(inst_op(t), OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE)
                    })
            })
            .collect();
        let mut epoch = vec![usize::MAX; nblk];
        let mut next_ep = 1usize;
        for &bi in &cfg.rpo {
            if epoch[bi] == usize::MAX {
                epoch[bi] = next_ep;
                next_ep += 1;
            }
            let cur_ep = epoch[bi];
            if has_loop_or_ret[bi] || m.has_demote_or_kill {
                continue;
            }
            let b = &m.funcs[fi].blocks[bi];
            let sm = b
                .insts
                .iter()
                .rev()
                .find(|iw| inst_op(iw) == OP_SELECTION_MERGE && iw.len() >= 2)
                .and_then(|iw| cfg.label_to_idx.get(&iw[1]).copied());
            if let Some(term) = b.insts.last() {
                let top = inst_op(term);
                if top == OP_BRANCH
                    && let Some(&nxt) = succ_labels(term).first().and_then(|l| cfg.label_to_idx.get(l))
                    && cfg.preds[nxt].len() == 1
                {
                    epoch[nxt] = cur_ep;
                } else if top == OP_BRANCH_CONDITIONAL && term.len() >= 4 {
                    if let Some(mb) = sm
                        && !branch_has_early_exit(&cfg, bi, mb, &has_loop_or_ret)
                    {
                        epoch[mb] = cur_ep;
                    }
                    // Wave64-uniform `all_zero` skip: false arm runs with exact same active mask!
                    if m.local_size_prod == Some(64)
                        && is_all_zero_guard(m, &defs, term[1], &xchg_or_by_pred)
                        && let Some(&f_bi) = cfg.label_to_idx.get(&term[3])
                        && cfg.preds[f_bi].len() == 1
                    {
                        epoch[f_bi] = cur_ep;
                    }
                }
            }
        }
        let mut seen_ep_bal: HashMap<(usize, u32, u32), (usize, u32)> = HashMap::default();
        for &bi in &cfg.rpo {
            let mut local_bal: HashMap<(u32, u32), u32> = HashMap::default();
            for iw in &m.funcs[fi].blocks[bi].insts {
                if inst_op(iw) == OP_GROUP_BALLOT
                    && iw.len() == 5
                    && is_const_u32(m, iw[3], SCOPE_SUBGROUP)
                {
                    let lkey = (iw[1], iw[4]);
                    let ekey = (epoch[bi], iw[1], iw[4]);
                    if let Some(&prev) = local_bal.get(&lkey) {
                        repl.insert(iw[2], prev);
                        stats.ballots_cse += 1;
                    } else if let Some(&(dbi, prev)) = seen_ep_bal.get(&ekey)
                        && cfg.dominates(dbi, bi)
                    {
                        repl.insert(iw[2], prev);
                        stats.ballots_cse += 1;
                    } else {
                        local_bal.insert(lkey, iw[2]);
                        seen_ep_bal.entry(ekey).or_insert((bi, iw[2]));
                    }
                } else if inst_op(iw) == OP_FUNCTION_CALL {
                    local_bal.clear();
                }
            }
        }
    }

    new_not_defs.sort_by(|a, b| (a.0, a.1, b.2).cmp(&(b.0, b.1, b.2)));
    for (fi, bi, pos, ty, dst, src) in new_not_defs.into_iter().rev() {
        let p = pos.min(m.funcs[fi].blocks[bi].insts.len());
        m.funcs[fi].blocks[bi].insts.insert(p, enc(OP_NOT, &[ty, dst, src]));
    }
    apply_replacements(m, &repl);
    stats
}
