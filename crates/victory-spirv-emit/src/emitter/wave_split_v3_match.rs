//! Exchange matching, Rule 1 (dead back-to-back barriers), and Rule 2 (same-block
//! ballot/broadcast/self-read reuse) for [`super::wave_split_v3`].

use std::collections::BTreeMap;

use victory_spirv::det::{HashMap, HashSet};

use super::wave_split_v3_ir::*;
use super::wave_split_v3_pat::*;

#[derive(Clone, Debug)]
pub(super) struct XchgLoad {
    pub(super) at: usize,
    pub(super) res: u32,
    pub(super) lane: LaneOff,
}

#[derive(Clone, Debug)]
pub(super) struct Xchg {
    pub(super) blk: usize,
    pub(super) store_at: usize,
    pub(super) barrier_at: usize,
    pub(super) store_val: u32,
    pub(super) loads: Vec<XchgLoad>,
    pub(super) slot: usize,
    pub(super) deleted: bool,
    pub(super) kind: BallotKind,
    /// Extra loads of this exchange's bank added by Rule 3 (`(res_id, lane_id)`).
    pub(super) extra_loads: Vec<(u32, u32)>,
    /// Instructions emitted immediately after this exchange's last load (Rule 3 cloned ops).
    pub(super) after_loads: Vec<Inst>,
}

pub(super) struct Matched {
    pub(super) xchgs: Vec<Xchg>,
    /// `true` when any `wg_array` op in the function could NOT be paired with a matched exchange.
    /// When `true`, all matched exchanges are moved onto a fresh `v3_extra` array (zero aliasing).
    pub(super) has_unmatched_wg: bool,
    /// `OpAccessChain` IDs pointing into `wg_array` that are ONLY used by matched exchanges.
    pub(super) matched_acs: HashSet<u32>,
    /// Instruction indices `(blk, idx)` of bare barriers or hazards that cannot be crossed.
    pub(super) hazards: HashSet<(usize, usize)>,
}

/// Pairs `OpStore wg[idx]` + `OpControlBarrier` + `OpLoad wg[idx]` exchanges across all blocks
/// without rejecting the function if bare barriers, `OpFunctionCall`s, or unmatched `wg_array`
/// ops exist elsewhere.
pub(super) fn match_exchanges(
    blocks: &[Vec<Inst>],
    defs: &HashMap<u32, &Inst>,
    wg_acs: &HashMap<u32, u32>,
    ctx: &Ctx,
) -> Matched {
    let mut xchgs = Vec::new();
    let mut matched_ops: HashSet<(usize, usize)> = HashSet::default();
    let mut hazards: HashSet<(usize, usize)> = HashSet::default();
    let mut used_ac_by_matched: HashSet<u32> = HashSet::default();
    let mut used_ac_by_unmatched: HashSet<u32> = HashSet::default();

    for (bi, b) in blocks.iter().enumerate() {
        let mut k = 0;
        while k < b.len() {
            let inst = &b[k];
            if inst.op == OP_STORE
                && inst.ops.len() >= 2
                && let Some(&st_idx) = wg_acs.get(&inst.ops[0])
            {
                if peel_bank(st_idx, defs, ctx).is_none() {
                    hazards.insert((bi, k));
                    used_ac_by_unmatched.insert(inst.ops[0]);
                    k += 1;
                    continue;
                }
                let mut bat = k + 1;
                let mut ok = true;
                while bat < b.len() && !ctx.is_wg_barrier(&b[bat]) {
                    if is_side_effect_hazard(&b[bat], &ctx.fn_vars, wg_acs)
                        || (b[bat].op == OP_STORE && wg_acs.contains_key(&b[bat].ops[0]))
                        || (b[bat].op == OP_LOAD && b[bat].ops.len() >= 3 && wg_acs.contains_key(&b[bat].ops[2]))
                    {
                        ok = false;
                        break;
                    }
                    bat += 1;
                }
                if !ok || bat >= b.len() {
                    hazards.insert((bi, k));
                    used_ac_by_unmatched.insert(inst.ops[0]);
                    k += 1;
                    continue;
                }
                let mut lat = bat + 1;
                let mut loads = Vec::new();
                let mut load_acs = Vec::new();
                let mut load_ok = true;
                while lat < b.len()
                    && !is_side_effect_hazard(&b[lat], &ctx.fn_vars, wg_acs)
                    && !(b[lat].op == OP_STORE && wg_acs.contains_key(&b[lat].ops[0]))
                {
                    if b[lat].op == OP_LOAD
                        && b[lat].ops.len() >= 3
                        && let Some(&ld_idx) = wg_acs.get(&b[lat].ops[2])
                    {
                        let Some(lane) = peel_bank(ld_idx, defs, ctx) else {
                            load_ok = false;
                            break;
                        };
                        loads.push(XchgLoad { at: lat, res: b[lat].ops[1], lane });
                        load_acs.push(b[lat].ops[2]);
                        matched_ops.insert((bi, lat));
                    }
                    lat += 1;
                }
                if !load_ok || loads.is_empty() {
                    for l in &loads {
                        matched_ops.remove(&(bi, l.at));
                    }
                    hazards.insert((bi, k));
                    hazards.insert((bi, bat));
                    used_ac_by_unmatched.insert(inst.ops[0]);
                    for ac in load_acs {
                        used_ac_by_unmatched.insert(ac);
                    }
                    k += 1;
                    continue;
                }
                matched_ops.insert((bi, k));
                matched_ops.insert((bi, bat));
                used_ac_by_matched.insert(inst.ops[0]);
                for ac in load_acs {
                    used_ac_by_matched.insert(ac);
                }
                let st_val = inst.ops[1];
                xchgs.push(Xchg {
                    blk: bi,
                    store_at: k,
                    barrier_at: bat,
                    store_val: st_val,
                    loads,
                    slot: 0,
                    deleted: false,
                    kind: classify_ballot(st_val, defs, ctx),
                    extra_loads: Vec::new(),
                    after_loads: Vec::new(),
                });
                k = lat;
                continue;
            }
            if is_side_effect_hazard(inst, &ctx.fn_vars, wg_acs) {
                hazards.insert((bi, k));
            }
            k += 1;
        }
    }

    let mut has_unmatched_wg = !used_ac_by_unmatched.is_empty();
    for (bi, b) in blocks.iter().enumerate() {
        for (ki, i) in b.iter().enumerate() {
            if matched_ops.contains(&(bi, ki)) {
                continue;
            }
            if i.op == OP_STORE && !i.ops.is_empty() && wg_acs.contains_key(&i.ops[0]) {
                has_unmatched_wg = true;
                hazards.insert((bi, ki));
                used_ac_by_unmatched.insert(i.ops[0]);
            } else if i.op == OP_LOAD && i.ops.len() >= 3 && wg_acs.contains_key(&i.ops[2]) {
                has_unmatched_wg = true;
                hazards.insert((bi, ki));
                used_ac_by_unmatched.insert(i.ops[2]);
            } else if i.value_operands().iter().any(|x| wg_acs.contains_key(x)) {
                has_unmatched_wg = true;
                for &x in i.value_operands() {
                    if wg_acs.contains_key(&x) {
                        used_ac_by_unmatched.insert(x);
                    }
                }
            } else if i.op != OP_ACCESS_CHAIN && i.ops.contains(&ctx.wg_array) {
                has_unmatched_wg = true;
                hazards.insert((bi, ki));
            }
        }
    }
    used_ac_by_matched.retain(|ac| !used_ac_by_unmatched.contains(ac));
    Matched { xchgs, has_unmatched_wg, matched_acs: used_ac_by_matched, hazards }
}

/// Returns `true` if any hazard sits in block `bi` strictly between `lo` and `hi` (`lo < k < hi`).
pub(super) fn has_hazard_between(hazards: &HashSet<(usize, usize)>, bi: usize, lo: usize, hi: usize) -> bool {
    (lo + 1..hi).any(|k| hazards.contains(&(bi, k)))
}

/// Rule 1: removes redundant back-to-back `OpControlBarrier`s inside a single basic block when
/// no WG write, non-Function write, `OpAtomic*`, `OpImageWrite`, `OpMemoryBarrier`, or
/// `OpFunctionCall` occurs between them and the first barrier subsumes the second.
pub(super) fn eliminate_dead_barriers(
    blocks: &[Vec<Inst>],
    wg_acs: &HashMap<u32, u32>,
    ctx: &Ctx,
    remove_ops: &mut HashSet<(usize, usize)>,
) -> usize {
    let mut removed = 0usize;
    for (bi, b) in blocks.iter().enumerate() {
        let mut last_bar: Option<usize> = None;
        for (ki, inst) in b.iter().enumerate() {
            if remove_ops.contains(&(bi, ki)) {
                continue;
            }
            if inst.op == OP_CONTROL_BARRIER {
                if let Some(prev) = last_bar
                    && ctx.barrier_subsumes(&b[prev], inst)
                {
                    remove_ops.insert((bi, ki));
                    removed += 1;
                    continue;
                }
                last_bar = Some(ki);
            } else if inst.op == OP_MEMORY_BARRIER
                || inst.op == OP_FUNCTION_CALL
                || inst.op == OP_IMAGE_WRITE
                || matches!(inst.op, OP_ATOMIC_EXCHANGE..=OP_ATOMIC_END)
                || (inst.op == OP_STORE
                    && !inst.ops.is_empty()
                    && (wg_acs.contains_key(&inst.ops[0]) || !ctx.fn_vars.contains(&inst.ops[0])))
            {
                last_bar = None;
            }
        }
    }
    removed
}

/// Rule 2: same-block self-read elimination, duplicate `Raw`/`Ff1` ballot reuse, and identical
/// pure `store_val` reuse (only when no hazard sits between the two exchanges).
pub(super) fn eliminate_same_block_dups(
    xchgs: &mut [Xchg],
    defs: &HashMap<u32, &Inst>,
    hazards: &HashSet<(usize, usize)>,
    ctx: &mut Ctx,
    reps: &mut HashMap<u32, u32>,
    extra_before_store: &mut BTreeMap<(usize, usize), Vec<Inst>>,
) -> (usize, usize) {
    let (mut dup_ballots, mut self_reads) = (0usize, 0usize);
    for x in xchgs.iter_mut() {
        if !x.deleted && x.loads.iter().all(|l| l.lane.as_id().is_some_and(|ln| is_li(ln, defs, ctx))) {
            for l in &x.loads {
                reps.insert(l.res, x.store_val);
            }
            x.deleted = true;
            self_reads += 1;
        }
    }

    type PrevValEntry = (usize, u32, LaneOff);
    let mut prev_raw: HashMap<(usize, u32), (usize, u32)> = HashMap::default();
    let mut prev_ff1: HashMap<(usize, u32), (usize, u32)> = HashMap::default();
    let mut prev_val: HashMap<(usize, u32), Vec<PrevValEntry>> = HashMap::default();

    for xi in 0..xchgs.len() {
        if xchgs[xi].deleted {
            continue;
        }
        let (bi, store_at, st_val, kind) =
            (xchgs[xi].blk, xchgs[xi].store_at, xchgs[xi].store_val, xchgs[xi].kind.clone());
        let all_peer = xchgs[xi].loads.iter().all(|l| is_peer_lane(l.lane, defs, ctx));
        let clean_from = |p: usize| {
            p != xi
                && !xchgs[p].deleted
                && xchgs[p].blk == bi
                && xchgs[p].barrier_at < store_at
                && !has_hazard_between(hazards, bi, xchgs[p].barrier_at, store_at)
        };

        if all_peer {
            match kind {
                BallotKind::Raw(pred) if !ctx.const_true.contains(&pred) => {
                    if let Some(&(p, peer)) = prev_raw.get(&(bi, pred))
                        && clean_from(p)
                    {
                        for l in &xchgs[xi].loads {
                            reps.insert(l.res, peer);
                        }
                        xchgs[xi].deleted = true;
                        dup_ballots += 1;
                        continue;
                    }
                    if xchgs[xi].loads.len() == 1 {
                        prev_raw.insert((bi, pred), (xi, xchgs[xi].loads[0].res));
                    }
                }
                BallotKind::Ff1(pred) => {
                    if let Some(&(p, peer)) = prev_ff1.get(&(bi, pred))
                        && clean_from(p)
                    {
                        for l in &xchgs[xi].loads {
                            reps.insert(l.res, peer);
                        }
                        xchgs[xi].deleted = true;
                        dup_ballots += 1;
                        continue;
                    }
                    if let Some(&(p, pb)) = prev_raw.get(&(bi, pred))
                        && clean_from(p)
                    {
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
                        extra_before_store
                            .entry((bi, store_at))
                            .or_default()
                            .extend([i_li, i_hb, i_h0, i_po, i_bi, i_lsb, i_pu, i_pa, i_pz, i_pf]);
                        for l in &xchgs[xi].loads {
                            reps.insert(l.res, pff1);
                        }
                        xchgs[xi].deleted = true;
                        dup_ballots += 1;
                        continue;
                    }
                    if xchgs[xi].loads.len() == 1 {
                        prev_ff1.insert((bi, pred), (xi, xchgs[xi].loads[0].res));
                    }
                }
                _ => {}
            }
        }

        let mut reuse_map = Vec::new();
        if let Some(entries) = prev_val.get(&(bi, st_val)) {
            let mut all_hit = true;
            for l in &xchgs[xi].loads {
                if l.lane.as_id().is_some_and(|ln| is_li(ln, defs, ctx)) {
                    reuse_map.push((l.res, st_val));
                } else if let Some(&(_, res_id, _)) =
                    entries.iter().find(|&&(p, _, ln)| clean_from(p) && ln == l.lane)
                {
                    reuse_map.push((l.res, res_id));
                } else {
                    all_hit = false;
                    break;
                }
            }
            if all_hit && !reuse_map.is_empty() {
                for (old, new) in reuse_map {
                    reps.insert(old, new);
                }
                xchgs[xi].deleted = true;
                dup_ballots += 1;
                continue;
            }
        }
        let ent = prev_val.entry((bi, st_val)).or_default();
        for l in &xchgs[xi].loads {
            ent.push((xi, l.res, l.lane));
        }
    }
    (dup_ballots, self_reads)
}
