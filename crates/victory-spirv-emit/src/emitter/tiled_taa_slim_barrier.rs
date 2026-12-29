//! Wave64-on-Wave32 barrier batching, same-predicate `readfirstlane` reuse, and
//! `LocalSize <= 64` wave-base folding for [`super::tiled_taa_slim`].
//!
//! Targets `CS_ClusterLightsWorldSpace` (`993228c80de75c41`: 43 barriers, including
//! 28 inside `loopD=3` loops) and `CS_MaterialTilesInitial` (`9c6a0916b376a83f`: 18 barriers).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{OP_CONSTANT, find_functions, rewrite_values, to_words};
use super::ir::{
    FnIr, ModMeta, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_CONTROL_BARRIER, OP_IADD, OP_IEQUAL, OP_IN_BOUNDS_AC, OP_LOAD, OP_SELECT, build_cfg,
    encode_inst, inst_def, rebuild_module, scan_mod_meta, serialize_fn, split_fn,
};

#[path = "tiled_taa_slim_barrier_match.rs"]
mod matcher;

use self::matcher::{BANK_SLOTS, RflExchange, match_exchange, spine_safe};

#[derive(Clone, Copy, Default)]
pub(super) struct BarrierStats {
    pub(super) wave_base_folded: usize,
    pub(super) ballot_reused: usize,
    pub(super) barriers_fused: usize,
}

impl BarrierStats {
    pub(super) fn any(self) -> bool {
        self.wave_base_folded + self.ballot_reused + self.barriers_fused > 0
    }
}

fn ensure_u32_const(
    meta: &mut ModMeta,
    bound: &mut u32,
    extra: &mut Vec<Vec<u32>>,
    ty: u32,
    val: u32,
) -> u32 {
    if let Some(&id) = meta.int_const_by_val.get(&(ty, val as u64)) {
        return id;
    }
    let id = *bound;
    *bound += 1;
    extra.push(encode_inst(OP_CONSTANT, &[ty, id, val]));
    meta.const_int.insert(id, (ty, val as u64));
    meta.int_const_by_val.insert((ty, val as u64), id);
    id
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

fn apply_alias_fn(fn_ir: &mut FnIr, alias: &HashMap<u32, u32>) {
    if alias.is_empty() {
        return;
    }
    for b in &mut fn_ir.blocks {
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            let mut buf = iw[1..].to_vec();
            let _ = rewrite_values(op, &mut buf, |id| resolve(alias, id));
            iw[1..].copy_from_slice(&buf);
        }
    }
}

/// Folds `gl_LocalInvocationIndex & ~63 -> 0` when `LocalSize` product <= 64, and propagates
/// trivial `+ 0` / `| 0` / `& 0` / const-const `IAdd` identities created by it.
fn fold_wave_base(
    fn_ir: &mut FnIr,
    meta: &mut ModMeta,
    bound: &mut u32,
    extra: &mut Vec<Vec<u32>>,
) -> usize {
    if meta.local_size_prod.is_none_or(|p| p == 0 || p > 64) || meta.local_inv_idx_vars.is_empty() {
        return 0;
    }
    let mut tid_ids: HashSet<u32> = HashSet::default();
    for b in &fn_ir.blocks {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_LOAD && o.len() >= 3 && meta.local_inv_idx_vars.contains(&o[2]) {
                tid_ids.insert(o[1]);
            }
        }
    }
    if tid_ids.is_empty() {
        return 0;
    }
    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut folded = 0usize;
    for b in &mut fn_ir.blocks {
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            if op == OP_BITWISE_AND && iw.len() == 5 {
                let (ty, dst) = (iw[1], iw[2]);
                let (a, c) = (resolve(&alias, iw[3]), resolve(&alias, iw[4]));
                let is_zero = (tid_ids.contains(&a) && meta.const_int.get(&c).is_some_and(|&(_, v)| (v & 63) == 0))
                    || (tid_ids.contains(&c) && meta.const_int.get(&a).is_some_and(|&(_, v)| (v & 63) == 0));
                if is_zero && meta.int_width.get(&ty) == Some(&32) {
                    let z = ensure_u32_const(meta, bound, extra, ty, 0);
                    alias.insert(dst, z);
                    folded += 1;
                    continue;
                }
            }
            if op == OP_IADD && iw.len() == 5 {
                let (ty, dst) = (iw[1], iw[2]);
                let (a, c) = (resolve(&alias, iw[3]), resolve(&alias, iw[4]));
                let ca = meta.const_int.get(&a).map(|&(_, v)| v);
                let cc = meta.const_int.get(&c).map(|&(_, v)| v);
                if ca == Some(0) {
                    alias.insert(dst, c);
                    folded += 1;
                } else if cc == Some(0) {
                    alias.insert(dst, a);
                    folded += 1;
                } else if let (Some(va), Some(vc)) = (ca, cc)
                    && meta.int_width.get(&ty) == Some(&32)
                {
                    let sum = (va as u32).wrapping_add(vc as u32);
                    let cid = ensure_u32_const(meta, bound, extra, ty, sum);
                    alias.insert(dst, cid);
                    folded += 1;
                }
            }
            if op == OP_BITWISE_OR && iw.len() == 5 {
                let dst = iw[2];
                let (a, c) = (resolve(&alias, iw[3]), resolve(&alias, iw[4]));
                if meta.const_int.get(&a).is_some_and(|&(_, v)| v == 0) {
                    alias.insert(dst, c);
                    folded += 1;
                } else if meta.const_int.get(&c).is_some_and(|&(_, v)| v == 0) {
                    alias.insert(dst, a);
                    folded += 1;
                }
            }
        }
    }
    if folded > 0 {
        apply_alias_fn(fn_ir, &alias);
    }
    folded
}

fn optimize_fn(
    fn_ir: &mut FnIr,
    meta: &mut ModMeta,
    bound: &mut u32,
    extra: &mut Vec<Vec<u32>>,
) -> BarrierStats {
    let mut stats = BarrierStats::default();
    stats.wave_base_folded += fold_wave_base(fn_ir, meta, bound, extra);
    if meta.has_demote_or_kill || meta.glsl_id == 0 || meta.bool_ty == 0 {
        return stats;
    }
    let defs: HashMap<u32, Vec<u32>> = fn_ir
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|iw| inst_def(iw).map(|d| (d, iw.clone())))
        .collect();
    let cfg = build_cfg(&fn_ir.blocks);
    let mut exs: Vec<RflExchange> = Vec::new();
    for (bi, b) in fn_ir.blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        for (ii, iw) in b.insts.iter().enumerate() {
            if (iw[0] & 0xffff) == OP_CONTROL_BARRIER
                && let Some(ex) = match_exchange(bi, ii, fn_ir, &defs, meta)
            {
                exs.push(ex);
            }
        }
    }
    if exs.len() < 2 {
        return stats;
    }

    // Build user locations map: id -> Vec<(bi, ii)>.
    let mut uses: HashMap<u32, Vec<(usize, usize)>> = HashMap::default();
    for (bi, b) in fn_ir.blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            let _ = visit_value_uses((iw[0] & 0xffff) as u16, &iw[1..], |id| {
                uses.entry(id).or_default().push((bi, ii));
            });
        }
    }

    // Check that all users of `id` in `in_ranges` or in `e1.bi` after `w0_load_ii` are only
    // safe removable bookkeeping ops (not live outside the exchange).
    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut fused_drop: HashMap<usize, HashSet<usize>> = HashMap::default();
    let mut dead_bk_ids: HashSet<u32> = HashSet::default();
    let mut insert_before_store: HashMap<(usize, usize), Vec<Vec<u32>>> = HashMap::default();
    let mut replace_store_val: HashMap<(usize, usize), u32> = HashMap::default();
    let mut insert_after_win: HashMap<(usize, usize), Vec<Vec<u32>>> = HashMap::default();
    // Group consecutive fusable exchanges `[group_start..=group_end]` into `exs[group_end]`.
    let mut i = 0usize;
    while i < exs.len() {
        let mut grp_end = i;
        let mut grp_slots = exs[i].packed.len();
        let mut grp_sink_bc: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let mut step_ranges_by_m: Vec<Vec<(usize, usize, usize)>> = Vec::new();
        let e_first = &exs[i];
        while grp_end + 1 < exs.len() {
            let e_next = &exs[grp_end + 1];
            let tid_var = |id: u32| defs.get(&id).and_then(|d| d.get(3).copied());
            if e_first.wg_var != e_next.wg_var
                || e_first.pred != e_next.pred
                || tid_var(e_first.tid) != tid_var(e_next.tid)
                || e_first.u32_ty != e_next.u32_ty
                || e_first.wg_ptr_ty != e_next.wg_ptr_ty
            {
                break;
            }
            if grp_slots + e_next.packed.len() >= BANK_SLOTS as usize {
                break;
            }
            // Every step between adjacent members must be a safe reconvergent spine.
            // Intermediate members themselves only access `%wg` via their own removable exchange,
            // so we accumulate per-step safe ranges instead of re-checking across `exs[i+1..grp_end]`.
            let Some(step_ranges) = spine_safe(fn_ir, &cfg, meta, &exs[grp_end], e_next) else {
                break;
            };
            // Verify every earlier member's loads/bookkeeping are unused before `e_next`'s barrier
            // and all real users are dominated by `e_next.bi`.
            let mut ok = true;
            let mut new_sinks: Vec<(usize, usize, Vec<u32>)> = Vec::new();
            'check_members: for m in i..=grp_end {
                let em = &exs[m];
                let in_r = |bi: usize, ii: usize| -> bool {
                    step_ranges.iter().any(|&(rb, lo, hi)| rb == bi && ii >= lo && ii < hi)
                        || step_ranges_by_m[m - i..]
                            .iter()
                            .flatten()
                            .any(|&(rb, lo, hi)| rb == bi && ii >= lo && ii < hi)
                        || (bi == e_next.bi && ii <= e_next.barrier_ii)
                };
                let before_e_next = |bi: usize, ii: usize| -> bool {
                    in_r(bi, ii) || !cfg.dom.contains(e_next.bi, bi)
                };
                for &(_, _, rid) in &em.loads {
                    for &(ubi, uii) in uses.get(&rid).into_iter().flatten() {
                        if !before_e_next(ubi, uii) {
                            continue;
                        }
                        if in_r(ubi, uii) {
                            let uiw = &fn_ir.blocks[ubi].insts[uii];
                            if (uiw[0] & 0xffff) == OP_BITCAST
                                && let Some(bc_id) = inst_def(uiw)
                            {
                                let bc_ok = uses.get(&bc_id).into_iter().flatten().all(|&(bbi, bii)| {
                                    !in_r(bbi, bii) && cfg.dom.contains(e_next.bi, bbi)
                                });
                                if bc_ok {
                                    new_sinks.push((ubi, uii, uiw.clone()));
                                    continue;
                                }
                            }
                        }
                        ok = false;
                        break 'check_members;
                    }
                }
                // Check bookkeeping (w0, w0_nz, win) isn't used anywhere except inside em's own
                // removable chain (w0 -> w0_nz -> win -> iadd -> access_chain -> em.loads).
                let em_load_iis: HashSet<usize> = em.loads.iter().map(|l| l.1).collect();
                let bk_ok = |id: u32| -> bool {
                    for &(ubi, uii) in uses.get(&id).into_iter().flatten() {
                        let uiw = &fn_ir.blocks[ubi].insts[uii];
                        let udef = inst_def(uiw);
                        if udef == Some(em.w0_nz_id) || udef == Some(em.win_id) {
                            continue;
                        }
                        if (uiw[0] & 0xffff) == OP_IADD
                            && let Some(add_id) = udef
                        {
                            let only_em_ac = uses.get(&add_id).into_iter().flatten().all(|&(abi, aii)| {
                                let aiw = &fn_ir.blocks[abi].insts[aii];
                                let aop = aiw[0] & 0xffff;
                                if matches!(aop, OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC)
                                    && let Some(ac_id) = inst_def(aiw)
                                {
                                    uses.get(&ac_id).into_iter().flatten().all(|&(lbi, lii)| {
                                        lbi == em.bi && em_load_iis.contains(&lii)
                                    })
                                } else {
                                    matches!(aop, OP_IADD) && uses.get(&inst_def(aiw).unwrap_or(0)).into_iter().flatten().all(|&(abi2, aii2)| {
                                        let aiw2 = &fn_ir.blocks[abi2].insts[aii2];
                                        matches!(aiw2[0] & 0xffff, OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC)
                                            && uses.get(&inst_def(aiw2).unwrap_or(0)).into_iter().flatten().all(|&(lbi, lii)| {
                                                lbi == em.bi && em_load_iis.contains(&lii)
                                            })
                                    })
                                }
                            });
                            if only_em_ac {
                                continue;
                            }
                        }
                        return false;
                    }
                    true
                };
                if !bk_ok(em.w0_id) || !bk_ok(em.w0_nz_id) || !bk_ok(em.win_id) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            // Wait: avoid duplicate sink entries when extending a group across 3+ exchanges.
            for s in new_sinks {
                if !grp_sink_bc.iter().any(|x| x.0 == s.0 && x.1 == s.1) {
                    grp_sink_bc.push(s);
                }
            }
            step_ranges_by_m.push(step_ranges);
            grp_slots += e_next.packed.len();
            grp_end += 1;
        }

        // 2-bank ping-pong: only fuse odd-sized groups (`3->1`, `5->1`, ...) so `e_first` and
        // `e_last` share the exact same bank parity (strictly WAR-race-free).
        if !(grp_end - i).is_multiple_of(2) {
            grp_end -= 1;
        }
        if grp_end > i {
            let e_last = &exs[grp_end];
            let e_first = &exs[i];
            let mut cur_pack = fn_ir.blocks[e_last.bi].insts[e_last.store_ii][2];
            let mut pre_store = Vec::new();
            let mut post_win = Vec::new();
            let bool_ty = meta.bool_ty;
            let win_def_ii = fn_ir.blocks[e_last.bi]
                .insts
                .iter()
                .position(|iw| inst_def(iw) == Some(e_last.win_id))
                .unwrap_or(e_last.w0_load_ii);
            let mut next_slot = e_last.packed.len() as u32 + 1;
            for (m, em) in exs.iter().enumerate().take(grp_end).skip(i) {
                let mut slot_by_orig: HashMap<u32, u32> = HashMap::default();
                for &(orig_slot, bits_id) in &em.packed {
                    let new_slot = next_slot;
                    next_slot += 1;
                    slot_by_orig.insert(orig_slot, new_slot);
                    let slot_c = ensure_u32_const(meta, bound, extra, e_last.u32_ty, new_slot);
                    let eq_id = *bound;
                    *bound += 1;
                    pre_store.push(encode_inst(OP_IEQUAL, &[bool_ty, eq_id, e_last.lane_in_32, slot_c]));
                    let sel_id = *bound;
                    *bound += 1;
                    pre_store.push(encode_inst(OP_SELECT, &[e_last.u32_ty, sel_id, eq_id, bits_id, cur_pack]));
                    cur_pack = sel_id;
                }
                for &(orig_slot, ld_ii, rid) in &em.loads {
                    let Some(&new_slot) = slot_by_orig.get(&orig_slot) else { continue };
                    let slot_c = ensure_u32_const(meta, bound, extra, e_last.u32_ty, new_slot);
                    let off_id = *bound;
                    *bound += 1;
                    post_win.push(encode_inst(OP_IADD, &[e_last.u32_ty, off_id, e_last.win_id, slot_c]));
                    let idx_id = if e_last.bank_base == 0 {
                        off_id
                    } else {
                        let id2 = *bound;
                        *bound += 1;
                        post_win.push(encode_inst(OP_IADD, &[e_last.u32_ty, id2, e_last.bank_base, off_id]));
                        id2
                    };
                    let ptr_id = *bound;
                    *bound += 1;
                    post_win.push(encode_inst(OP_ACCESS_CHAIN, &[e_last.wg_ptr_ty, ptr_id, e_last.wg_var, idx_id]));
                    post_win.push(encode_inst(OP_LOAD, &[e_last.u32_ty, rid, ptr_id]));
                    // Note: fused-away `em.w0_id` etc. only belong to `em`'s old chain.
                    fused_drop.entry(em.bi).or_default().insert(ld_ii);
                }
                let dm = fused_drop.entry(em.bi).or_default();
                dm.insert(em.store_ii);
                dm.insert(em.barrier_ii);
                dm.insert(em.w0_load_ii);
                dead_bk_ids.insert(em.w0_id);
                dead_bk_ids.insert(em.w0_nz_id);
                dead_bk_ids.insert(em.win_id);
                if m > i {
                    alias.insert(em.b0, e_first.b0);
                    alias.insert(em.nz, e_first.nz);
                    alias.insert(em.lsb, e_first.lsb);
                    alias.insert(em.lane, e_first.lane);
                    stats.ballot_reused += 1;
                }
                stats.barriers_fused += 1;
            }
            alias.insert(e_last.b0, e_first.b0);
            alias.insert(e_last.nz, e_first.nz);
            alias.insert(e_last.lsb, e_first.lsb);
            alias.insert(e_last.lane, e_first.lane);
            stats.ballot_reused += 1;
            for (sbi, sii, bc_iw) in grp_sink_bc {
                post_win.push(bc_iw);
                fused_drop.entry(sbi).or_default().insert(sii);
            }
            insert_before_store.entry((e_last.bi, e_last.store_ii)).or_default().extend(pre_store);
            replace_store_val.insert((e_last.bi, e_last.store_ii), cur_pack);
            insert_after_win.entry((e_last.bi, win_def_ii)).or_default().extend(post_win);
            i = grp_end + 1;
            continue;
        }

        // Not fusable: still reuse ballot/lsb/lane if next exchange shares the same pred on a
        // reconvergent spine!
        if i + 1 < exs.len() {
            let (e1, e2) = (&exs[i], &exs[i + 1]);
            let tid_var = |id: u32| defs.get(&id).and_then(|d| d.get(3).copied());
            if e1.pred == e2.pred
                && tid_var(e1.tid) == tid_var(e2.tid)
                && e1.u32_ty == e2.u32_ty
                && spine_safe(fn_ir, &cfg, meta, e1, e2).is_some()
            {
                alias.insert(e2.b0, e1.b0);
                alias.insert(e2.nz, e1.nz);
                alias.insert(e2.lsb, e1.lsb);
                alias.insert(e2.lane, e1.lane);
                stats.ballot_reused += 1;
            }
        }
        i += 1;
    }

    if !stats.any() && alias.is_empty() {
        return stats;
    }

    // Materialize edits per block.
    for (bi, b) in fn_ir.blocks.iter_mut().enumerate() {
        let drops = fused_drop.get(&bi);
        let mut out: Vec<Vec<u32>> = Vec::with_capacity(b.insts.len() + 8);
        for (ii, mut iw) in b.insts.drain(..).enumerate() {
            if drops.is_some_and(|d| d.contains(&ii)) {
                continue;
            }
            if let Some(pre) = insert_before_store.remove(&(bi, ii)) {
                out.extend(pre);
            }
            if let Some(&new_val) = replace_store_val.get(&(bi, ii)) {
                iw[2] = new_val;
            }
            out.push(iw);
            if let Some(post) = insert_after_win.remove(&(bi, ii)) {
                out.extend(post);
            }
        }
        b.insts = out;
    }
    apply_alias_fn(fn_ir, &alias);
    // Drop dead bookkeeping chains (`w0_nz -> win -> iadd -> access_chain`) left behind by
    // fused-away `w0_load_ii` instructions so no dangling reference to dropped `w0_id` remains.
    // Only drop an instruction when its operand is dead AND it has zero remaining live uses.
    if !dead_bk_ids.is_empty() {
        let mut changed = true;
        while changed {
            changed = false;
            let mut use_cnt: HashMap<u32, usize> = HashMap::default();
            for b in &fn_ir.blocks {
                for iw in &b.insts {
                    let _ = visit_value_uses((iw[0] & 0xffff) as u16, &iw[1..], |id| {
                        *use_cnt.entry(id).or_default() += 1;
                    });
                }
            }
            for b in &mut fn_ir.blocks {
                let before = b.insts.len();
                b.insts.retain(|iw| {
                    let op = iw[0] & 0xffff;
                    if !matches!(
                        op,
                        super::ir::OP_INOT_EQ
                            | OP_SELECT
                            | OP_IADD
                            | OP_ACCESS_CHAIN
                            | OP_IN_BOUNDS_AC
                    ) {
                        return true;
                    }
                    let Some(d) = inst_def(iw) else { return true };
                    let mut hit = false;
                    let _ = visit_value_uses(op as u16, &iw[1..], |id| {
                        if dead_bk_ids.contains(&id) {
                            hit = true;
                        }
                    });
                    if hit && (dead_bk_ids.contains(&d) || use_cnt.get(&d).copied().unwrap_or(0) == 0) {
                        dead_bk_ids.insert(d);
                        return false;
                    }
                    true
                });
                if b.insts.len() != before {
                    changed = true;
                }
            }
        }
    }
    stats
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, BarrierStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let fns = find_functions(&insts);
    let mut bound = w[3];
    let mut extra_consts: Vec<Vec<u32>> = Vec::new();
    let mut total = BarrierStats::default();
    let mut repl = Vec::new();
    for (fstart, fend) in fns {
        let Some(mut fn_ir) = split_fn(&w, &insts, fstart, fend) else { continue };
        let st = optimize_fn(&mut fn_ir, &mut meta, &mut bound, &mut extra_consts);
        if st.any() {
            total.wave_base_folded += st.wave_base_folded;
            total.ballot_reused += st.ballot_reused;
            total.barriers_fused += st.barriers_fused;
            repl.push((fstart, fend, serialize_fn(&fn_ir)));
        }
    }
    if !total.any() || repl.is_empty() {
        return None;
    }
    let _ = Op::ControlBarrier;
    let empty_set = HashSet::default();
    let out = rebuild_module(&w, &insts, bound, &extra_consts, meta.first_const, &repl, &empty_set);
    (out != bytes).then_some((out, total))
}
