//! Wave64-on-Wave32 split-half optimization pass (`VICTORY_WAVE_SPLIT_SLIM`, default OFF, keyed).
//!
//! Targets redundant `OpControlBarrier(Workgroup, Workgroup, AcqRel|Workgroup)` barriers and LDS
//! round-trips emitted by `lane_exact` on 32-lane hosts (e.g. RTX 4090) in compute shaders:
//!
//! 1. **Rule A — Constant/dominating wave64 ballot reuse**:
//!    - `Ballot(true)` at a uniform `lane_exact` barrier in a demote/kill-free compute shader
//!      yields `0xffff_ffff` for both halves with no barrier or LDS traffic.
//!    - When a dominating `Ballot(pred)` exchange makes `(own_ballot, peer_ballot)` available,
//!      any dominated `Ballot(pred)` or `FF1(Ballot(pred))` peer exchange reuses it directly
//!      with no second barrier.
//! 2. **Rule B — Same-block independent exchange fusion**:
//!    - Multiple independent `wg_array` exchanges within the same basic block share a single
//!      `OpControlBarrier` using extra Workgroup slots (`extra[(slot - 1) * 2 * bank_size + bank + lane]`).
//! 3. **Rule C — Across-diamond independent exchange fusion**:
//!    - When an exchange ends block `A` and an exchange starts block `B` across a small acyclic,
//!      side-effect-free (Function-var only) single-entry single-exit region `R` (and `B` has no
//!      incoming edge from outside `{A} U R`), `B`'s exchange is hoisted into `A`'s barrier if its
//!      stored value and read-lane offsets depend only on values dominating `A` and `LocalInvocationIndex`.
//!
//! Whenever any exchange is eliminated or fused in a function, **every** surviving exchange gets
//! fresh `OpAccessChain`s re-banked with a fresh `Function` variable `%xphase_new` (initialized to
//! `0` at entry; `p = load; store p + 1; bank = (p & 1) * bank_size`).

use std::collections::BTreeMap;

use victory_spirv::det::{HashMap, HashSet};

use super::cfg_dom::Intervals;
use super::cfg_graph::{reachable_from_entry, reachable_preds, set_bit};
use super::guard_spv::{is_id_annotation, rewrite_values};
use super::wave_split_slim_ir::*;
use crate::module::Stage;

pub(super) fn dom_bitset_of(idom: &[usize], node: usize) -> Vec<u64> {
    let mut bits = vec![0u64; idom.len().div_ceil(64)];
    let mut cur = node;
    while cur != usize::MAX {
        set_bit(&mut bits, cur);
        let next = idom[cur];
        if next == cur {
            break;
        }
        cur = next;
    }
    bits
}

const EXTRA_ARRAY_PLACEHOLDER: u32 = u32::MAX - 1;

/// Summary statistics returned by [`run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) barriers_before: usize,
    pub(crate) barriers_after: usize,
    pub(crate) const_ballots: usize,
    pub(crate) dup_ballots: usize,
    pub(crate) fused_same_block: usize,
    pub(crate) fused_across_diamond: usize,
    pub(crate) max_slots: usize,
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_mode<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) { TEST_FORCE.with(|c| c.set(self.0)); }
    }
    let _r = Restore(TEST_FORCE.with(|c| c.replace(Some(on))));
    f()
}

/// Whether `VICTORY_WAVE_SPLIT_SLIM` is enabled (default off; `1`, `on`, `true` = on).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_FORCE.with(|c| c.get()) {
        return forced;
    }
    std::env::var_os("VICTORY_WAVE_SPLIT_SLIM")
        .and_then(|v| v.into_string().ok())
        .is_some_and(|v| matches!(v.trim(), "1" | "on" | "ON" | "true" | "TRUE"))
}

/// Applies `wave_split_slim` in place on compute modules when [`enabled`].
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if !enabled() || stage != Stage::Compute {
        return;
    }
    if let Some((out, stats)) = run(spirv) {
        tracing::debug!(?stats, "wave_split_slim finished");
        *spirv = out;
    }
}

#[derive(Clone, Debug)]
struct XchgLoad {
    at: usize,
    res: u32,
    lane: Option<u32>,
}

#[derive(Clone, Debug)]
struct Xchg {
    blk: usize,
    store_at: usize,
    barrier_at: usize,
    store_val: u32,
    loads: Vec<XchgLoad>,
    slot: usize,
    deleted: bool,
    kind: BallotKind,
}

/// Runs `wave_split_slim` on `spirv`. Returns `None` if no barrier was removed or module is ineligible.
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_inner(spirv).ok()
}

fn run_inner(spirv: &[u8]) -> Result<(Vec<u8>, Stats), String> {
    let (header, insts) = parse_module(spirv).ok_or("parse failed")?;
    let mut ctx = scan_ctx(&insts, header[3]).map_err(str::to_owned)?;
    let mut out_insts = Vec::with_capacity(insts.len() + 64);
    let mut stats = Stats::default();
    let mut deleted_ids: HashSet<u32> = HashSet::default();
    let mut at = 0;
    let mut max_extra_slots = 0usize;
    let mut changed_any = false;
    let mut last_skip = "no wg_array fn".to_owned();

    while at < insts.len() {
        if insts[at].op != OP_FUNCTION {
            out_insts.push(insts[at].clone());
            at += 1;
            continue;
        }
        let mut end = at;
        while end < insts.len() && insts[end].op != OP_FUNCTION_END { end += 1; }
        if end >= insts.len() { return Err("unclosed fn".into()); }
        let fn_head = &insts[at..end + 1];
        let bar_cnt = fn_head.iter().filter(|i| i.op == OP_CONTROL_BARRIER).count();
        stats.barriers_before += bar_cnt;
        match optimize_fn(fn_head, &mut ctx, &mut deleted_ids) {
            Ok((new_fn, fn_stats, extra_slots)) => {
                changed_any = true;
                max_extra_slots = max_extra_slots.max(extra_slots);
                stats.const_ballots += fn_stats.const_ballots;
                stats.dup_ballots += fn_stats.dup_ballots;
                stats.fused_same_block += fn_stats.fused_same_block;
                stats.fused_across_diamond += fn_stats.fused_across_diamond;
                stats.barriers_after += new_fn.iter().filter(|i| i.op == OP_CONTROL_BARRIER).count();
                out_insts.extend(new_fn);
            }
            Err(why) => {
                if bar_cnt > 0 { last_skip = why; }
                stats.barriers_after += bar_cnt;
                out_insts.extend_from_slice(fn_head);
            }
        }
        at = end + 1;
    }
    if !changed_any { return Err(last_skip); }
    stats.max_slots = max_extra_slots + 1;

    let mut extra_var = None;
    if max_extra_slots > 0 {
        let len_id = ctx.u32_const((max_extra_slots as u32) * 2 * ctx.bank_size);
        let arr_ty = ctx.next_id();
        ctx.new_decls.push(Inst { op: OP_TYPE_ARRAY, ops: vec![arr_ty, ctx.u32_ty, len_id] });
        let ptr_ty = ctx.next_id();
        ctx.new_decls.push(Inst { op: OP_TYPE_POINTER, ops: vec![ptr_ty, SC_WORKGROUP, arr_ty] });
        let var_id = ctx.next_id();
        ctx.new_decls.push(Inst { op: OP_VARIABLE, ops: vec![ptr_ty, var_id, SC_WORKGROUP] });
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
    if let Some(ev) = extra_var && header[1] >= 0x0001_0400 {
        for i in &mut out_insts {
            if i.op == OP_ENTRY_POINT { i.ops.push(ev); }
        }
    }
    if !deleted_ids.is_empty() {
        out_insts.retain(|i| !(is_id_annotation(i.op) && i.ops.first().is_some_and(|id| deleted_ids.contains(id))));
    }
    Ok((encode_module(header, &out_insts, ctx.bound), stats))
}

fn match_exchanges(
    blocks: &[Vec<Inst>],
    defs: &HashMap<u32, &Inst>,
    wg_acs: &HashMap<u32, u32>,
    ctx: &Ctx,
) -> Result<Vec<Xchg>, String> {
    let mut xchgs = Vec::new();
    let mut matched_ops: HashSet<(usize, usize)> = HashSet::default();
    for (bi, b) in blocks.iter().enumerate() {
        let mut k = 0;
        while k < b.len() {
            if b[k].op == OP_STORE && let Some(&st_idx) = wg_acs.get(&b[k].ops[0]) {
                let (banked, _) = peel_bank(st_idx, defs, ctx);
                if !banked { return Err(format!("unbanked store at blk {bi}:{k}")); }
                let mut bat = k + 1;
                while bat < b.len() && !ctx.is_wg_barrier(&b[bat]) {
                    if b[bat].op == OP_CONTROL_BARRIER || b[bat].op == OP_FUNCTION_CALL
                        || (b[bat].op == OP_STORE && wg_acs.contains_key(&b[bat].ops[0]))
                        || (b[bat].op == OP_LOAD && b[bat].ops.len() >= 3 && wg_acs.contains_key(&b[bat].ops[2]))
                    {
                        return Err(format!("interrupt before barrier at blk {bi}:{bat}"));
                    }
                    bat += 1;
                }
                if bat >= b.len() { return Err(format!("no barrier after store at blk {bi}:{k}")); }
                let mut lat = bat + 1;
                let mut loads = Vec::new();
                while lat < b.len() && !ctx.is_wg_barrier(&b[lat]) && b[lat].op != OP_FUNCTION_CALL
                    && !(b[lat].op == OP_STORE && wg_acs.contains_key(&b[lat].ops[0]))
                {
                    if b[lat].op == OP_LOAD && b[lat].ops.len() >= 3
                        && let Some(&ld_idx) = wg_acs.get(&b[lat].ops[2])
                    {
                        let (b_ok, lane) = peel_bank(ld_idx, defs, ctx);
                        if !b_ok { return Err(format!("unbanked load at blk {bi}:{lat}")); }
                        loads.push(XchgLoad { at: lat, res: b[lat].ops[1], lane });
                        matched_ops.insert((bi, lat));
                    }
                    lat += 1;
                }
                if loads.is_empty() { return Err(format!("no loads after barrier at blk {bi}:{bat}")); }
                matched_ops.insert((bi, k));
                matched_ops.insert((bi, bat));
                let st_val = b[k].ops[1];
                xchgs.push(Xchg {
                    blk: bi, store_at: k, barrier_at: bat, store_val: st_val,
                    loads, slot: 0, deleted: false, kind: classify_ballot(st_val, defs, ctx),
                });
                k = lat;
                continue;
            }
            k += 1;
        }
    }
    for (bi, b) in blocks.iter().enumerate() {
        for (ki, i) in b.iter().enumerate() {
            if matched_ops.contains(&(bi, ki)) { continue; }
            if (i.op == OP_STORE && wg_acs.contains_key(&i.ops[0]))
                || (i.op == OP_LOAD && i.ops.len() >= 3 && wg_acs.contains_key(&i.ops[2]))
            {
                return Err(format!("unmatched wg op {} at blk {bi}:{ki}", i.op));
            }
        }
    }
    Ok(xchgs)
}

fn optimize_fn(fn_insts: &[Inst], ctx: &mut Ctx, deleted_ids: &mut HashSet<u32>) -> Result<(Vec<Inst>, Stats, usize), String> {
    let first_lbl = fn_insts.iter().position(|i| i.op == OP_LABEL).ok_or("no label")?;
    let (prefix, body) = (&fn_insts[..first_lbl], &fn_insts[first_lbl..fn_insts.len() - 1]);
    if !body.iter().any(|i| i.op == OP_ACCESS_CHAIN && i.ops.get(2) == Some(&ctx.wg_array)) {
        return Err("no wg_array access".into());
    }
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
    let mut defs: HashMap<u32, &Inst> = HashMap::default();
    let mut wg_acs: HashMap<u32, u32> = HashMap::default();
    for b in &blocks {
        for i in b {
            if let Some(d) = i.def() { defs.insert(d, i); }
            if i.op == OP_ACCESS_CHAIN && i.ops.get(2) == Some(&ctx.wg_array) {
                if i.ops.len() != 4 { return Err("bad wg_array access chain".into()); }
                wg_acs.insert(i.ops[1], i.ops[3]);
            } else if i.ops.contains(&ctx.wg_array) {
                return Err("non-ac wg_array use".into());
            }
        }
    }
    for b in &blocks {
        for i in b {
            if i.op == OP_STORE && wg_acs.contains_key(&i.ops[0]) { continue; }
            if i.op == OP_LOAD && i.ops.len() >= 3 && wg_acs.contains_key(&i.ops[2]) { continue; }
            if i.value_operands().iter().any(|x| wg_acs.contains_key(x)) {
                return Err("non-ld/st wg_ac use".into());
            }
        }
    }
    let mut xchgs = match_exchanges(&blocks, &defs, &wg_acs, ctx)?;
    let succs = block_succs(&blocks, &lbl_to_idx);
    let reach = reachable_from_entry(&succs);
    let preds = reachable_preds(&succs, &reach);
    let (dom, idom) = Intervals::build_with_idom(&reach, &preds);
    if xchgs.iter().any(|x| !reach[x.blk]) { return Err("unreachable xchg".into()); }

    let mut stats = Stats::default();
    let mut reps: HashMap<u32, u32> = HashMap::default();
    let mut extra_before_store: BTreeMap<(usize, usize), Vec<Inst>> = BTreeMap::new();
    let mut remove_ops: HashSet<(usize, usize)> = HashSet::default();
    let mut fuse_children: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut extra_slots_used = 0usize;

    // Rule A: constant Ballot(true) and dominating Ballot(pred) / FF1(Ballot(pred)) reuse.
    let mut dom_raw: HashMap<u32, Vec<(usize, u32)>> = HashMap::default();
    let mut dom_ff1: HashMap<u32, Vec<(usize, u32)>> = HashMap::default();
    for (xi, x) in xchgs.iter().enumerate() {
        if x.loads.len() == 1 && x.loads.iter().all(|l| is_peer_lane(l.lane, &defs, ctx)) {
            match x.kind {
                BallotKind::Raw(p) if !ctx.const_true.contains(&p) => dom_raw.entry(p).or_default().push((xi, x.loads[0].res)),
                BallotKind::Ff1(p) => dom_ff1.entry(p).or_default().push((xi, x.loads[0].res)),
                _ => {}
            }
        }
    }
    for xi in 0..xchgs.len() {
        if !xchgs[xi].loads.iter().all(|l| is_peer_lane(l.lane, &defs, ctx)) { continue; }
        // Soundness: `OpGroupNonUniformBallot` returns the *currently active* subgroup lane mask,
        // so cross-block reuse across divergent control flow or replacing `Ballot(true)` with
        // `u32::MAX` is unsound (caused 16x16 black hair tiles + 9x loop slowdown in `0c9f3d9e`).
        // Restrict Rule A strictly to same-block reuse where the active lane mask cannot change.
        let same_block_before = |p: usize| {
            p != xi && !xchgs[p].deleted && xchgs[p].blk == xchgs[xi].blk && xchgs[p].barrier_at < xchgs[xi].store_at
        };
        match xchgs[xi].kind.clone() {
            BallotKind::Raw(pred) if !ctx.const_true.contains(&pred) => {
                if let Some(&(_, peer)) = dom_raw.get(&pred).and_then(|c| c.iter().find(|&&(p, _)| same_block_before(p))) {
                    for l in &xchgs[xi].loads { reps.insert(l.res, peer); }
                    xchgs[xi].deleted = true;
                    stats.dup_ballots += 1;
                }
            }
            BallotKind::Ff1(pred) => {
                if let Some(&(_, peer)) = dom_ff1.get(&pred).and_then(|c| c.iter().find(|&&(p, _)| same_block_before(p))) {
                    for l in &xchgs[xi].loads { reps.insert(l.res, peer); }
                    xchgs[xi].deleted = true;
                    stats.dup_ballots += 1;
                } else if let Some(&(_, pb)) = dom_raw.get(&pred).and_then(|c| c.iter().find(|&&(p, _)| same_block_before(p))) {
                    let (c0, c32, cmax) = (ctx.u32_const(0), ctx.u32_const(32), ctx.u32_const(u32::MAX));
                    let (li, i_li) = ctx.emit(OP_LOAD, ctx.u32_ty, &[ctx.local_idx_var]);
                    let (hbit, i_hb) = ctx.emit(OP_BITWISE_AND, ctx.u32_ty, &[li, c32]);
                    let (is_h0, i_h0) = ctx.emit(OP_IEQUAL, ctx.bool_ty, &[hbit, c0]);
                    let (poff, i_po) = ctx.emit(OP_SELECT, ctx.u32_ty, &[is_h0, c32, c0]);
                    let (pbi, i_bi) = ctx.emit(OP_BITCAST, ctx.i32_ty, &[pb]);
                    let (plsb, i_lsb) = ctx.emit(OP_EXT_INST, ctx.i32_ty, &[ctx.glsl_ext, GLSL_FIND_ILSB, pbi]);
                    let (pu, i_pu) = ctx.emit(OP_BITCAST, ctx.u32_ty, &[plsb]);
                    let (padd, i_pa) = ctx.emit(OP_IADD, ctx.u32_ty, &[pu, poff]);
                    let (pz, i_pz) = ctx.emit(OP_IEQUAL, ctx.bool_ty, &[pb, c0]);
                    let (pff1, i_pf) = ctx.emit(OP_SELECT, ctx.u32_ty, &[pz, cmax, padd]);
                    extra_before_store.entry((xchgs[xi].blk, xchgs[xi].store_at)).or_default()
                        .extend([i_li, i_hb, i_h0, i_po, i_bi, i_lsb, i_pu, i_pa, i_pz, i_pf]);
                    for l in &xchgs[xi].loads { reps.insert(l.res, pff1); }
                    xchgs[xi].deleted = true;
                    stats.dup_ballots += 1;
                }
            }
            BallotKind::None | BallotKind::Raw(_) => {}
        }
    }

    // Rule B (same-block fusion) and Rule C (across-diamond fusion).
    let blk_slices: Vec<&[Inst]> = blocks.iter().map(Vec::as_slice).collect();
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    for (bi, b) in blocks.iter().enumerate() {
        for (ki, i) in b.iter().enumerate() {
            if let Some(d) = i.def() { def_loc.insert(d, (bi, ki)); }
        }
    }
    let rule_a_replaced: HashSet<u32> = reps.keys().copied().collect();
    let mut forbidden: HashMap<usize, HashSet<u32>> = HashMap::default();
    for (xi, x) in xchgs.iter().enumerate() {
        if x.deleted { continue; }
        let mut s: HashSet<u32> = x.loads.iter().map(|l| l.res).collect();
        s.extend(rule_a_replaced.iter().copied());
        forbidden.insert(xi, s);
    }
    let mut prev_by_blk: HashMap<usize, usize> = HashMap::default();
    let mut last_surviving: HashMap<usize, usize> = HashMap::default();
    for (xi, x) in xchgs.iter().enumerate() {
        if !x.deleted { last_surviving.insert(x.blk, xi); }
    }
    for xi in 0..xchgs.len() {
        if xchgs[xi].deleted { continue; }
        let bi = xchgs[xi].blk;
        let mut roots = vec![xchgs[xi].store_val];
        for l in &xchgs[xi].loads { if let Some(ln) = l.lane { roots.push(ln); } }
        let parent_blk = if let Some(&pi) = prev_by_blk.get(&bi) {
            Some((bi, pi, true))
        } else {
            (0..blocks.len())
                .find(|&a| a != bi && reach[a] && dom.contains(a, bi) && last_surviving.contains_key(&a) && clean_diamond(a, bi, &succs, &preds, &blocks, ctx))
                .map(|a| (a, last_surviving[&a], false))
        };
        let mut fused = false;
        if let Some((a, pi, same_blk)) = parent_blk && !xchgs[pi].deleted
            && let Some(slice) = collect_hoist_slice(&roots, &blk_slices, &def_loc, ctx, &dom_bitset_of(&idom, a), a, xchgs[pi].barrier_at, &forbidden[&pi]) {
                let slot = fuse_children.get(&pi).map_or(1, |v| v.len() + 1);
                xchgs[xi].slot = slot;
                extra_slots_used = extra_slots_used.max(slot);
                for (mb, mk) in slice {
                    if remove_ops.insert((mb, mk)) {
                        extra_before_store.entry((a, xchgs[pi].store_at)).or_default().push(blocks[mb][mk].clone());
                    }
                }
                fuse_children.entry(pi).or_default().push(xi);
                let mut cf = forbidden.remove(&xi).unwrap_or_default();
                for l in &xchgs[xi].loads { cf.insert(l.res); }
                forbidden.get_mut(&pi).unwrap().extend(cf);
                xchgs[xi].deleted = true;
                if same_blk {
                    stats.fused_same_block += 1;
                    if last_surviving.get(&bi) == Some(&xi) { last_surviving.insert(bi, pi); }
                } else {
                    stats.fused_across_diamond += 1;
                }
                fused = true;
            }
        if !fused { prev_by_blk.insert(bi, xi); }
    }

    let hits = stats.const_ballots + stats.dup_ballots + stats.fused_same_block + stats.fused_across_diamond;
    if hits == 0 {
        return Err(format!("0 hits across {} xchgs", xchgs.len()));
    }
    // Re-banking adds a second `xphase` Function variable + second Workgroup bank across every
    // surviving exchange; skip when eliminating < 4 barriers and < 1/16 of exchanges (e.g. c5860430).
    if hits < 4 && hits * 16 < xchgs.len() {
        return Err(format!("unprofitable rebank: {hits} hits across {} xchgs", xchgs.len()));
    }

    let xphase_new = ctx.next_id();
    let (c0, c1, c_bank, c_stride) = (ctx.u32_const(0), ctx.u32_const(1), ctx.u32_const(ctx.bank_size), ctx.u32_const(2 * ctx.bank_size));
    let by_store: HashMap<(usize, usize), usize> = xchgs.iter().enumerate().map(|(i, x)| ((x.blk, x.store_at), i)).collect();
    let by_barrier: HashMap<(usize, usize), usize> = xchgs.iter().enumerate().map(|(i, x)| ((x.blk, x.barrier_at), i)).collect();
    let mut load_at_map: HashMap<(usize, usize), usize> = HashMap::default();
    for (i, x) in xchgs.iter().enumerate() {
        for l in &x.loads { load_at_map.insert((x.blk, l.at), i); }
    }
    let mut cur_bank: HashMap<usize, u32> = HashMap::default();
    let mut final_fn = Vec::with_capacity(fn_insts.len() + 64);
    final_fn.extend_from_slice(prefix);
    for (bi, b) in blocks.iter().enumerate() {
        let mut entry_init_done = bi != 0;
        let mut out = Vec::with_capacity(b.len() + 16);
        for (ki, inst) in b.iter().enumerate() {
            if bi == 0 && !entry_init_done && inst.op != OP_LABEL && inst.op != OP_VARIABLE {
                out.push(Inst { op: OP_VARIABLE, ops: vec![ctx.ptr_fn_u32, xphase_new, SC_FUNCTION] });
                out.push(Inst { op: OP_STORE, ops: vec![xphase_new, c0] });
                entry_init_done = true;
            }
            if remove_ops.contains(&(bi, ki)) { continue; }
            if let Some(extra) = extra_before_store.get(&(bi, ki)) { out.extend_from_slice(extra); }
            if let Some(&xi) = by_store.get(&(bi, ki)) {
                if xchgs[xi].deleted { continue; }
                let (p, i_p) = ctx.emit(OP_LOAD, ctx.u32_ty, &[xphase_new]);
                let (pn, i_pn) = ctx.emit(OP_IADD, ctx.u32_ty, &[p, c1]);
                let i_pst = Inst { op: OP_STORE, ops: vec![xphase_new, pn] };
                let (par, i_par) = ctx.emit(OP_BITWISE_AND, ctx.u32_ty, &[p, c1]);
                let (bank, i_bk) = ctx.emit(OP_IMUL, ctx.u32_ty, &[par, c_bank]);
                let (li, i_li) = ctx.emit(OP_LOAD, ctx.u32_ty, &[ctx.local_idx_var]);
                let (slot, i_sl) = ctx.emit(OP_IADD, ctx.u32_ty, &[bank, li]);
                let (ptr, i_ptr) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[ctx.wg_array, slot]);
                let i_st = Inst { op: OP_STORE, ops: vec![ptr, xchgs[xi].store_val] };
                out.extend([i_p, i_pn, i_pst, i_par, i_bk, i_li, i_sl, i_ptr, i_st]);
                if let Some(children) = fuse_children.get(&xi) {
                    for &ci in children {
                        let ch = &xchgs[ci];
                        let s_off = ctx.u32_const((ch.slot - 1) as u32);
                        let (sb, i_sb) = ctx.emit(OP_IMUL, ctx.u32_ty, &[s_off, c_stride]);
                        let (bk2, i_b2) = ctx.emit(OP_IADD, ctx.u32_ty, &[sb, bank]);
                        let (sl2, i_s2) = ctx.emit(OP_IADD, ctx.u32_ty, &[bk2, li]);
                        let (pt2, i_p2) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[EXTRA_ARRAY_PLACEHOLDER, sl2]);
                        let i_st2 = Inst { op: OP_STORE, ops: vec![pt2, ch.store_val] };
                        out.extend([i_sb, i_b2, i_s2, i_p2, i_st2]);
                        cur_bank.insert(ci, bk2);
                    }
                }
                cur_bank.insert(xi, bank);
                continue;
            }
            if let Some(&xi) = by_barrier.get(&(bi, ki)) {
                if xchgs[xi].deleted { continue; }
                out.push(inst.clone());
                if let Some(children) = fuse_children.get(&xi) {
                    for &ci in children {
                        let ch = &xchgs[ci];
                        let bk2 = cur_bank[&ci];
                        for l in &ch.loads {
                            let (sl, i_sl) = ctx.emit(OP_IADD, ctx.u32_ty, &[bk2, l.lane.unwrap_or(c0)]);
                            let (pt, i_pt) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[EXTRA_ARRAY_PLACEHOLDER, sl]);
                            out.extend([i_sl, i_pt, Inst { op: OP_LOAD, ops: vec![ctx.u32_ty, l.res, pt] }]);
                        }
                    }
                }
                continue;
            }
            if let Some(&xi) = load_at_map.get(&(bi, ki)) {
                if xchgs[xi].deleted { continue; }
                let l = xchgs[xi].loads.iter().find(|l| l.at == ki).unwrap();
                let (sl, i_sl) = ctx.emit(OP_IADD, ctx.u32_ty, &[cur_bank[&xi], l.lane.unwrap_or(c0)]);
                let (pt, i_pt) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[ctx.wg_array, sl]);
                out.extend([i_sl, i_pt, Inst { op: OP_LOAD, ops: vec![ctx.u32_ty, l.res, pt] }]);
                continue;
            }
            if inst.op == OP_ACCESS_CHAIN && inst.ops.get(2) == Some(&ctx.wg_array) {
                deleted_ids.insert(inst.ops[1]);
                continue;
            }
            out.push(inst.clone());
        }
        for mut i in out {
            if !reps.is_empty() && !rewrite_values(i.op, &mut i.ops, |id| {
                let mut cur = id;
                while let Some(&n) = reps.get(&cur) { if n == cur { break; } cur = n; }
                cur
            }) {
                return Err("rewrite_values failed".into());
            }
            final_fn.push(i);
        }
    }
    deleted_ids.extend(reps.keys().copied());
    final_fn.push(fn_insts.last().unwrap().clone());
    Ok((final_fn, stats, extra_slots_used))
}

#[cfg(test)]
#[path = "tests_wave_split_slim.rs"]
mod tests;
