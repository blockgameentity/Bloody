//! Downstream wave64-on-wave32 split-half barrier & LDS optimization pass
//! (`VICTORY_WAVE_SPLIT_V3`, default OFF, keyed, `Stage::Compute`).
//!
//! Runs strictly downstream of `wave_barrier_opt` and `wave_split_slim` without modifying them,
//! and safely handles functions containing bare/title `OpControlBarrier`s, `OpFunctionCall`s, or
//! unmatched `Workgroup` array accesses by isolating re-banked exchanges onto a dedicated
//! double-buffered `Workgroup` array whenever any unmatched `wg_array` op exists.
//!
//! Rules (all strictly race-free on wave32 and wave64):
//! 1. **Dead back-to-back barriers**: removes consecutive `OpControlBarrier`s in the same block
//!    with no intervening shared/global/image/atomic write or call.
//! 2. **Same-block reuse & self-read elimination**: eliminates self-lane-only exchanges, duplicate
//!    `Ballot(pred)` / `FF1(pred)` exchanges, and identical SSA `store_val` exchanges within a
//!    basic block when no hazard sits between them.
//! 3. **Two-barrier wave64 reduction broadcast collapse**: collapses
//!    `store wg[b0+li], v; barrier; p = load wg[b0+base+k]; r = op(p, v); store wg[b1+li]; barrier; res = load wg[b1+base]`
//!    into a single barrier by loading `self0 = wg[b0+base]` alongside `p` and computing `op(p, self0)`
//!    directly with exact operand order.
//! 4. **Same-block independent exchange fusion**: fuses independent exchanges in the same block
//!    (allowing read-only unmodified `Function`-var loads and subgroup ops) into a single barrier.
//! 5. **Across-diamond / straight-line fusion**: fuses independent exchanges across clean acyclic
//!    single-entry single-exit regions (subgroup ops only across unconditional edges or exact
//!    structured `OpSelectionMerge` targets).

use std::collections::BTreeMap;

use victory_spirv::det::{HashMap, HashSet};

use super::cfg_dom::idom as compute_idom;
use super::cfg_graph::{reachable_from_entry, reachable_preds};
use super::guard_spv::{is_id_annotation, rewrite_values};
use super::wave_split_v3_fuse::fuse_exchanges;
use super::wave_split_v3_ir::*;
use super::wave_split_v3_live::peak_live_dwords;
use super::wave_split_v3_match::{eliminate_dead_barriers, eliminate_same_block_dups, match_exchanges};
use super::wave_split_v3_reduce::collapse_two_barrier_reductions;
use crate::module::Stage;

const EXTRA_ARRAY_PLACEHOLDER: u32 = u32::MAX - 2;

/// Summary metrics reported by [`run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) barriers_before: usize,
    pub(crate) barriers_after: usize,
    pub(crate) wg_loads_before: usize,
    pub(crate) wg_loads_after: usize,
    pub(crate) wg_stores_before: usize,
    pub(crate) wg_stores_after: usize,
    pub(crate) dead_barriers: usize,
    pub(crate) dup_ballots: usize,
    pub(crate) self_reads: usize,
    pub(crate) collapsed_reductions: usize,
    pub(crate) fused_same_block: usize,
    pub(crate) fused_across_diamond: usize,
    pub(crate) max_slots: usize,
    pub(crate) peak_live_before: usize,
    pub(crate) peak_live_after: usize,
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_mode<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_FORCE.with(|c| c.set(self.0));
        }
    }
    let _r = Restore(TEST_FORCE.with(|c| c.replace(Some(on))));
    f()
}

/// Whether `VICTORY_WAVE_SPLIT_V3` is enabled (default OFF; `1`, `on`, `true` = on).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_FORCE.with(|c| c.get()) {
        return forced;
    }
    std::env::var_os("VICTORY_WAVE_SPLIT_V3")
        .and_then(|v| v.into_string().ok())
        .is_some_and(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
        })
}

/// Applies `wave_split_v3` in place on compute modules when [`enabled`].
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if !enabled() || stage != Stage::Compute {
        return;
    }
    if let Some((out, stats)) = run(spirv) {
        tracing::debug!(?stats, "wave_split_v3 finished");
        *spirv = out;
    }
}

/// Counts `(OpControlBarrier, wg OpLoad, wg OpStore)` in `insts`.
fn count_ops(insts: &[Inst], wg_vars: &HashSet<u32>) -> (usize, usize, usize) {
    let mut wg_acs: HashSet<u32> = HashSet::default();
    let (mut bars, mut loads, mut stores) = (0, 0, 0);
    for i in insts {
        match i.op {
            OP_ACCESS_CHAIN if i.ops.len() >= 3 && wg_vars.contains(&i.ops[2]) => {
                wg_acs.insert(i.ops[1]);
            }
            OP_CONTROL_BARRIER => bars += 1,
            OP_LOAD if i.ops.len() >= 3 && (wg_acs.contains(&i.ops[2]) || wg_vars.contains(&i.ops[2])) => {
                loads += 1;
            }
            OP_STORE if !i.ops.is_empty() && (wg_acs.contains(&i.ops[0]) || wg_vars.contains(&i.ops[0])) => {
                stores += 1;
            }
            _ => {}
        }
    }
    (bars, loads, stores)
}

/// Runs `wave_split_v3` on `spirv`. Returns `None` if no barrier/exchange was eliminated or ineligible.
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_inner(spirv).ok()
}

fn run_inner(spirv: &[u8]) -> Result<(Vec<u8>, Stats), String> {
    let (header, insts) = parse_module(spirv).ok_or("parse failed")?;
    let mut ctx = scan_ctx(&insts, header[3]).map_err(str::to_owned)?;
    let (bars_before, ld_before, st_before) = count_ops(&insts, &ctx.wg_vars);
    let mut out_insts = Vec::with_capacity(insts.len() + 64);
    let mut stats = Stats {
        barriers_before: bars_before,
        wg_loads_before: ld_before,
        wg_stores_before: st_before,
        ..Stats::default()
    };
    let mut deleted_ids: HashSet<u32> = HashSet::default();
    let mut at = 0;
    let mut max_extra_slots = 0usize;
    let mut changed_any = false;
    let mut last_skip = "no eligible fn".to_owned();

    while at < insts.len() {
        if insts[at].op != OP_FUNCTION {
            out_insts.push(insts[at].clone());
            at += 1;
            continue;
        }
        let mut end = at;
        while end < insts.len() && insts[end].op != OP_FUNCTION_END {
            end += 1;
        }
        if end >= insts.len() {
            return Err("unclosed fn".into());
        }
        let fn_head = &insts[at..end + 1];
        match optimize_fn(fn_head, &mut ctx, &mut deleted_ids) {
            Ok((new_fn, fn_stats, extra_slots)) => {
                changed_any = true;
                max_extra_slots = max_extra_slots.max(extra_slots);
                stats.dead_barriers += fn_stats.dead_barriers;
                stats.dup_ballots += fn_stats.dup_ballots;
                stats.self_reads += fn_stats.self_reads;
                stats.collapsed_reductions += fn_stats.collapsed_reductions;
                stats.fused_same_block += fn_stats.fused_same_block;
                stats.fused_across_diamond += fn_stats.fused_across_diamond;
                stats.peak_live_before = stats.peak_live_before.max(fn_stats.peak_live_before);
                stats.peak_live_after = stats.peak_live_after.max(fn_stats.peak_live_after);
                out_insts.extend(new_fn);
            }
            Err(why) => {
                if fn_head.iter().any(|i| i.op == OP_CONTROL_BARRIER) {
                    last_skip = why;
                }
                out_insts.extend_from_slice(fn_head);
            }
        }
        at = end + 1;
    }
    if !changed_any {
        return Err(last_skip);
    }
    stats.max_slots = max_extra_slots;

    let mut extra_var = None;
    if max_extra_slots > 0 {
        let len_id = ctx.u32_const((max_extra_slots as u32) * 2 * ctx.bank_size);
        let arr_ty = ctx.next_id();
        ctx.new_decls.push(Inst {
            op: OP_TYPE_ARRAY,
            ops: vec![arr_ty, ctx.u32_ty, len_id],
        });
        let ptr_ty = ctx.next_id();
        ctx.new_decls.push(Inst {
            op: OP_TYPE_POINTER,
            ops: vec![ptr_ty, SC_WORKGROUP, arr_ty],
        });
        let var_id = ctx.next_id();
        ctx.new_decls.push(Inst {
            op: OP_VARIABLE,
            ops: vec![ptr_ty, var_id, SC_WORKGROUP],
        });
        ctx.wg_vars.insert(var_id);
        extra_var = Some(var_id);
        for i in &mut out_insts {
            if i.op == OP_ACCESS_CHAIN && i.ops.get(2) == Some(&EXTRA_ARRAY_PLACEHOLDER) {
                i.ops[2] = var_id;
            }
        }
    }
    if !ctx.new_decls.is_empty() {
        let pos = out_insts.iter().position(|i| i.op == OP_FUNCTION).ok_or("no fn")?;
        let decls = std::mem::take(&mut ctx.new_decls);
        out_insts.splice(pos..pos, decls);
    }
    if let Some(ev) = extra_var
        && header[1] >= 0x0001_0400
    {
        for i in &mut out_insts {
            if i.op == OP_ENTRY_POINT {
                i.ops.push(ev);
            }
        }
    }
    if !deleted_ids.is_empty() {
        out_insts.retain(|i| {
            !(is_id_annotation(i.op) && i.ops.first().is_some_and(|id| deleted_ids.contains(id)))
        });
    }
    let (bars_after, ld_after, st_after) = count_ops(&out_insts, &ctx.wg_vars);
    stats.barriers_after = bars_after;
    stats.wg_loads_after = ld_after;
    stats.wg_stores_after = st_after;
    Ok((encode_module(header, &out_insts, ctx.bound), stats))
}

type SplitBlocks = (Vec<Vec<Inst>>, HashMap<u32, usize>);

fn split_blocks(body: &[Inst]) -> Result<SplitBlocks, String> {
    let mut blocks: Vec<Vec<Inst>> = Vec::new();
    let mut lbl_to_idx: HashMap<u32, usize> = HashMap::default();
    for inst in body {
        if inst.op == OP_LABEL {
            lbl_to_idx.insert(inst.ops[0], blocks.len());
            blocks.push(vec![inst.clone()]);
        } else if let Some(b) = blocks.last_mut() {
            b.push(inst.clone());
        } else {
            return Err("inst before label".into());
        }
    }
    Ok((blocks, lbl_to_idx))
}

fn optimize_fn(
    fn_insts: &[Inst],
    ctx: &mut Ctx,
    deleted_ids: &mut HashSet<u32>,
) -> Result<(Vec<Inst>, Stats, usize), String> {
    let first_lbl = fn_insts.iter().position(|i| i.op == OP_LABEL).ok_or("no label")?;
    let (prefix, body) = (&fn_insts[..first_lbl], &fn_insts[first_lbl..fn_insts.len() - 1]);
    if !body.iter().any(|i| i.op == OP_CONTROL_BARRIER) {
        return Err("no barrier".into());
    }
    let (blocks, lbl_to_idx) = split_blocks(body)?;
    let succs = block_succs(&blocks, &lbl_to_idx);
    let reach = reachable_from_entry(&succs);
    let preds = reachable_preds(&succs, &reach);

    let mut defs: HashMap<u32, &Inst> = HashMap::default();
    let mut wg_acs: HashMap<u32, u32> = HashMap::default();
    for b in &blocks {
        for i in b {
            if let Some(d) = i.def() {
                defs.insert(d, i);
            }
            if i.op == OP_ACCESS_CHAIN && i.ops.get(2) == Some(&ctx.wg_array) && i.ops.len() == 4 {
                wg_acs.insert(i.ops[1], i.ops[3]);
            }
        }
    }

    let mut stats = Stats::default();
    let mut remove_ops: HashSet<(usize, usize)> = HashSet::default();
    let mut reps: HashMap<u32, u32> = HashMap::default();
    let mut extra_before_store: BTreeMap<(usize, usize), Vec<Inst>> = BTreeMap::new();
    let mut fuse_children: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    // Rule 1: back-to-back dead barriers (works even with no wg_array exchanges).
    stats.dead_barriers = eliminate_dead_barriers(&blocks, &wg_acs, ctx, &mut remove_ops);

    let matched = match_exchanges(&blocks, &defs, &wg_acs, ctx);
    let mut xchgs = matched.xchgs;
    let isolate_slot0 = matched.has_unmatched_wg;
    let mut extra_slots_used = 0usize;

    if !xchgs.is_empty() && xchgs.iter().all(|x| reach[x.blk]) {
        let (dups, selfs) = eliminate_same_block_dups(
            &mut xchgs,
            &defs,
            &matched.hazards,
            ctx,
            &mut reps,
            &mut extra_before_store,
        );
        stats.dup_ballots = dups;
        stats.self_reads = selfs;

        stats.collapsed_reductions =
            collapse_two_barrier_reductions(&mut xchgs, &blocks, &defs, &matched.hazards, ctx, &mut reps);

        let mut dom: Vec<Vec<u64>> = vec![Vec::new(); blocks.len()];
        if xchgs.len() >= 2 {
            let idom = compute_idom(&reach, &preds);
            for x in &xchgs {
                if dom[x.blk].is_empty() && idom[x.blk] != usize::MAX {
                    dom[x.blk] = super::wave_split_slim::dom_bitset_of(&idom, x.blk);
                }
            }
        }
        let rule_a_replaced: HashSet<u32> = reps.keys().copied().collect();
        let (fused_same, fused_diam, max_fused_extra) = fuse_exchanges(
            &mut xchgs,
            &blocks,
            &succs,
            &preds,
            &reach,
            &dom,
            &matched.hazards,
            &wg_acs,
            ctx,
            &rule_a_replaced,
            &mut extra_before_store,
            &mut remove_ops,
            &mut fuse_children,
        );
        stats.fused_same_block = fused_same;
        stats.fused_across_diamond = fused_diam;
        extra_slots_used = if isolate_slot0 {
            max_fused_extra + 1
        } else {
            max_fused_extra
        };
    }

    let total_hits = stats.dead_barriers
        + stats.dup_ballots
        + stats.self_reads
        + stats.collapsed_reductions
        + stats.fused_same_block
        + stats.fused_across_diamond;
    if total_hits == 0 {
        return Err(format!("0 hits across {} xchgs", xchgs.len()));
    }

    stats.peak_live_before = peak_live_dwords(&blocks, &succs);

    let rebank_hits = stats.dup_ballots
        + stats.self_reads
        + stats.collapsed_reductions
        + stats.fused_same_block
        + stats.fused_across_diamond;
    let rebank_xchgs = !xchgs.is_empty() && rebank_hits > 0;
    // Do not inject a second Function phase counter (`xphase_new`) + Workgroup
    // scratch array across dozens of surviving exchanges for a tiny (<6.25% and <4)
    // barrier reduction (e.g. `c5860430`: 1 hit / 72 xchgs added +11 KB, +75 stores,
    // +148 loads, +512 B LDS).
    if rebank_xchgs && rebank_hits < 4 && rebank_hits * 16 < xchgs.len() {
        return Err(format!(
            "unprofitable rebank: {rebank_hits} hits across {} xchgs",
            xchgs.len()
        ));
    }
    if rebank_xchgs && isolate_slot0 && extra_slots_used == 0 {
        extra_slots_used = 1;
    }

    let mut final_fn = Vec::with_capacity(fn_insts.len() + 64);
    final_fn.extend_from_slice(prefix);

    if !rebank_xchgs {
        // Rule 1 only: emit blocks verbatim minus `remove_ops`.
        let mut out_blocks = Vec::with_capacity(blocks.len());
        for (bi, b) in blocks.iter().enumerate() {
            let nb: Vec<Inst> = b
                .iter()
                .enumerate()
                .filter(|&(ki, _)| !remove_ops.contains(&(bi, ki)))
                .map(|(_, i)| i.clone())
                .collect();
            out_blocks.push(nb);
        }
        stats.peak_live_after = peak_live_dwords(&out_blocks, &succs);
        for nb in out_blocks {
            final_fn.extend(nb);
        }
        final_fn.push(fn_insts.last().unwrap().clone());
        return Ok((final_fn, stats, 0));
    }

    let xphase_new = ctx.next_id();
    let (c0, c1, c_bank, c_stride) = (
        ctx.u32_const(0),
        ctx.u32_const(1),
        ctx.u32_const(ctx.bank_size),
        ctx.u32_const(2 * ctx.bank_size),
    );
    let by_store: HashMap<(usize, usize), usize> = xchgs
        .iter()
        .enumerate()
        .map(|(i, x)| ((x.blk, x.store_at), i))
        .collect();
    let by_barrier: HashMap<(usize, usize), usize> = xchgs
        .iter()
        .enumerate()
        .map(|(i, x)| ((x.blk, x.barrier_at), i))
        .collect();
    let mut load_at_map: HashMap<(usize, usize), usize> = HashMap::default();
    for (i, x) in xchgs.iter().enumerate() {
        for l in &x.loads {
            load_at_map.insert((x.blk, l.at), i);
        }
    }
    let slot0_arr = if isolate_slot0 {
        EXTRA_ARRAY_PLACEHOLDER
    } else {
        ctx.wg_array
    };
    let slot_extra_index = |slot: usize| -> u32 {
        if isolate_slot0 {
            slot as u32
        } else {
            (slot - 1) as u32
        }
    };

    let mut cur_bank: HashMap<usize, u32> = HashMap::default();
    let mut out_blocks = Vec::with_capacity(blocks.len());
    for (bi, b) in blocks.iter().enumerate() {
        let mut entry_init_done = bi != 0;
        let mut out = Vec::with_capacity(b.len() + 16);
        for (ki, inst) in b.iter().enumerate() {
            if bi == 0 && !entry_init_done && inst.op != OP_LABEL && inst.op != OP_VARIABLE {
                out.push(Inst {
                    op: OP_VARIABLE,
                    ops: vec![ctx.ptr_fn_u32, xphase_new, SC_FUNCTION],
                });
                out.push(Inst {
                    op: OP_STORE,
                    ops: vec![xphase_new, c0],
                });
                entry_init_done = true;
            }
            if remove_ops.contains(&(bi, ki)) {
                continue;
            }
            if let Some(extra) = extra_before_store.get(&(bi, ki)) {
                out.extend_from_slice(extra);
            }
            if let Some(&xi) = by_store.get(&(bi, ki)) {
                if xchgs[xi].deleted {
                    continue;
                }
                let (p, i_p) = ctx.emit(OP_LOAD, ctx.u32_ty, &[xphase_new]);
                let (pn, i_pn) = ctx.emit(OP_IADD, ctx.u32_ty, &[p, c1]);
                let i_pst = Inst {
                    op: OP_STORE,
                    ops: vec![xphase_new, pn],
                };
                let (par, i_par) = ctx.emit(OP_BITWISE_AND, ctx.u32_ty, &[p, c1]);
                let (bank, i_bk) = ctx.emit(OP_IMUL, ctx.u32_ty, &[par, c_bank]);
                let (li, i_li) = ctx.emit(OP_LOAD, ctx.u32_ty, &[ctx.local_idx_var]);
                let (slot, i_sl) = ctx.emit(OP_IADD, ctx.u32_ty, &[bank, li]);
                let (ptr, i_ptr) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[slot0_arr, slot]);
                let i_st = Inst {
                    op: OP_STORE,
                    ops: vec![ptr, xchgs[xi].store_val],
                };
                out.extend([i_p, i_pn, i_pst, i_par, i_bk, i_li, i_sl, i_ptr, i_st]);
                if let Some(children) = fuse_children.get(&xi) {
                    for &ci in children {
                        let ch = &xchgs[ci];
                        let s_off = ctx.u32_const(slot_extra_index(ch.slot));
                        let (sb, i_sb) = ctx.emit(OP_IMUL, ctx.u32_ty, &[s_off, c_stride]);
                        let (bk2, i_b2) = ctx.emit(OP_IADD, ctx.u32_ty, &[sb, bank]);
                        let (sl2, i_s2) = ctx.emit(OP_IADD, ctx.u32_ty, &[bk2, li]);
                        let (pt2, i_p2) =
                            ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[EXTRA_ARRAY_PLACEHOLDER, sl2]);
                        let i_st2 = Inst {
                            op: OP_STORE,
                            ops: vec![pt2, ch.store_val],
                        };
                        out.extend([i_sb, i_b2, i_s2, i_p2, i_st2]);
                        cur_bank.insert(ci, bk2);
                    }
                }
                cur_bank.insert(xi, bank);
                continue;
            }
            if let Some(&xi) = by_barrier.get(&(bi, ki)) {
                if xchgs[xi].deleted {
                    continue;
                }
                out.push(inst.clone());
                let bank0 = cur_bank[&xi];
                for &(res_id, ln) in &xchgs[xi].extra_loads {
                    let (sl, i_sl) = ctx.emit(OP_IADD, ctx.u32_ty, &[bank0, ln]);
                    let (pt, i_pt) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[slot0_arr, sl]);
                    out.extend([i_sl, i_pt, Inst { op: OP_LOAD, ops: vec![ctx.u32_ty, res_id, pt] }]);
                }
                if let Some(children) = fuse_children.get(&xi) {
                    for &ci in children {
                        let ch = &xchgs[ci];
                        let bk2 = cur_bank[&ci];
                        for l in &ch.loads {
                            let (ln_id, ln_inst) = l.lane.emit_lane(ctx);
                            if let Some(i_add) = ln_inst {
                                out.push(i_add);
                            }
                            let (sl, i_sl) = ctx.emit(OP_IADD, ctx.u32_ty, &[bk2, ln_id]);
                            let (pt, i_pt) =
                                ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[EXTRA_ARRAY_PLACEHOLDER, sl]);
                            out.extend([i_sl, i_pt, Inst { op: OP_LOAD, ops: vec![ctx.u32_ty, l.res, pt] }]);
                        }
                        for &(res_id, ln) in &ch.extra_loads {
                            let (sl, i_sl) = ctx.emit(OP_IADD, ctx.u32_ty, &[bk2, ln]);
                            let (pt, i_pt) =
                                ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[EXTRA_ARRAY_PLACEHOLDER, sl]);
                            out.extend([i_sl, i_pt, Inst { op: OP_LOAD, ops: vec![ctx.u32_ty, res_id, pt] }]);
                        }
                        if !ch.after_loads.is_empty() {
                            out.extend_from_slice(&ch.after_loads);
                        }
                    }
                }
                continue;
            }
            if let Some(&xi) = load_at_map.get(&(bi, ki)) {
                if xchgs[xi].deleted {
                    continue;
                }
                let l = xchgs[xi].loads.iter().find(|l| l.at == ki).unwrap();
                let (ln_id, ln_inst) = l.lane.emit_lane(ctx);
                if let Some(i_add) = ln_inst {
                    out.push(i_add);
                }
                let (sl, i_sl) = ctx.emit(OP_IADD, ctx.u32_ty, &[cur_bank[&xi], ln_id]);
                let (pt, i_pt) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[slot0_arr, sl]);
                out.extend([i_sl, i_pt, Inst { op: OP_LOAD, ops: vec![ctx.u32_ty, l.res, pt] }]);
                let last_at = xchgs[xi].loads.iter().map(|ld| ld.at).max().unwrap_or(ki);
                if ki == last_at && !xchgs[xi].after_loads.is_empty() {
                    out.extend_from_slice(&xchgs[xi].after_loads);
                }
                continue;
            }
            if inst.op == OP_ACCESS_CHAIN
                && inst.ops.get(2) == Some(&ctx.wg_array)
                && matched.matched_acs.contains(&inst.ops[1])
            {
                deleted_ids.insert(inst.ops[1]);
                continue;
            }
            out.push(inst.clone());
        }
        for i in &mut out {
            if !reps.is_empty()
                && !rewrite_values(i.op, &mut i.ops, |id| {
                    let mut cur = id;
                    while let Some(&n) = reps.get(&cur) {
                        if n == cur {
                            break;
                        }
                        cur = n;
                    }
                    cur
                })
            {
                return Err("rewrite_values failed".into());
            }
        }
        out_blocks.push(out);
    }
    stats.peak_live_after = peak_live_dwords(&out_blocks, &succs);
    deleted_ids.extend(reps.keys().copied());
    for nb in out_blocks {
        final_fn.extend(nb);
    }
    final_fn.push(fn_insts.last().unwrap().clone());
    Ok((final_fn, stats, extra_slots_used))
}

#[cfg(test)]
#[path = "tests_wave_split_v3.rs"]
mod tests;
