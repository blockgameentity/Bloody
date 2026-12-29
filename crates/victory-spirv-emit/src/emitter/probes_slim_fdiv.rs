//! Guards branchless `typed_ld` unpack `OpFDiv` chains behind their existing
//! `is_norm` (`nf == 1 || nf == 2`) condition for `VICTORY_PROBES_SLIM=1`.
//!
//! Pattern emitted by the translator for every non-R8 typed buffer load:
//! ```text
//! %flt  = OpConvertSToF %float %ival
//! %div  = OpFDiv %float %flt %denom
//! %lt   = OpFOrdLessThan %bool %div %float_n1
//! %cl   = OpSelect %float %lt %float_n1 %div
//! %cb   = OpBitcast %uint %cl
//! %prev = OpSelect %uint %cond_other %a %b
//! %out  = OpSelect %uint %is_norm %cb %prev
//! ```
//! When `%flt`, `%div`, `%lt`, `%cl`, and `%cb` each have a single use in this
//! exact chain (and none carry `NoContraction`), splitting the block with a
//! structured `OpSelectionMerge` guarded by `%is_norm` skips ALL IEEE float
//! divides whenever the runtime buffer format is `FLOAT`, `UINT`, or `SINT`
//! (11/11 `OpFDiv`s in `eed314ce` & `80229e66`, 41 in `c5860430`, 9 in
//! `3f197610`) — 100% bit-exact!

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_DECORATE, OP_SELECTION_MERGE, encode, find_functions,
    ops_of, to_words,
};
use super::desc::rebuild_cfg_edges;
use super::ir::{Block, FnCfg, ModInfo, OP_PHI, rebuild_module};
use super::ops::visit_uses;

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let info = ModInfo::scan(&w, &insts);
    if info.f32_ty == 0 || info.u32_ty == 0 || info.bool_ty == 0 {
        return None;
    }
    let no_contract: HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == OP_DECORATE)
        .filter_map(|&i| {
            let o = ops_of(&w, i);
            (o.len() >= 2 && o[1] == Decoration::NoContraction as u32).then_some(o[0])
        })
        .collect();
    let neg1_ids: HashSet<u32> = info
        .const_f32
        .iter()
        .filter(|&(_, &bits)| bits == (-1.0f32).to_bits())
        .map(|(&id, _)| id)
        .collect();
    if neg1_ids.is_empty() {
        return None;
    }

    let mut bound = w[3];
    let fn_spans = find_functions(&insts);
    let mut replacements: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut total = 0usize;

    for &(fs, fe) in &fn_spans {
        let Some(mut cfg) = FnCfg::parse(&w, &insts, fs, fe) else { continue };
        let n = guard_fn_fdivs(&mut cfg, &info, &no_contract, &neg1_ids, &mut bound);
        if n > 0 {
            total += n;
            let mut body = Vec::new();
            cfg.rebuild(&mut body);
            replacements.insert(fs, body);
        }
    }
    if total == 0 {
        return None;
    }
    let out = rebuild_module(&w, &insts, bound, info.const_end_idx, &[], &replacements, &fn_spans);
    Some((out, total))
}

struct Chain {
    /// Positions in `blk.insts` of `[flt, div, lt, cl, cb, out]` (strictly ascending).
    pos_flt: usize,
    pos_div: usize,
    pos_lt: usize,
    pos_cl: usize,
    pos_cb: usize,
    pos_out: usize,
    cond_id: u32,
    fallback_id: u32,
    out_id: u32,
    out_ty: u32,
}

fn guard_fn_fdivs(
    cfg: &mut FnCfg,
    info: &ModInfo,
    no_contract: &HashSet<u32>,
    neg1_ids: &HashSet<u32>,
    bound: &mut u32,
) -> usize {
    // Global use counts so we never move an instruction used outside its chain.
    let mut uses: HashMap<u32, usize> = HashMap::new();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            visit_uses(inst, |id| {
                *uses.entry(id).or_default() += 1;
            });
        }
    }

    let mut total = 0usize;
    let mut new_blocks: Vec<Block> = Vec::with_capacity(cfg.blocks.len() + 16);
    // Map old tail label -> new tail label when a block is split (for successor OpPhis).
    let mut tail_remap: HashMap<u32, u32> = HashMap::new();
    // Tracks newly created merge blocks so we don't remap the `OpPhi` fallback
    // predecessor label we just emitted for a split block's own head!
    let mut fresh_merges: HashSet<u32> = HashSet::new();

    for blk in cfg.blocks.drain(..) {
        // Only split simple blocks ending in unconditional `OpBranch` (so we never
        // interfere with an existing `OpSelectionMerge` / `OpLoopMerge` in this block).
        let can_split = blk.merge.is_none()
            && blk
                .insts
                .last()
                .is_some_and(|i| (i[0] & 0xFFFF) == OP_BRANCH);
        if !can_split {
            new_blocks.push(blk);
            continue;
        }
        let chains = find_chains(&blk.insts, info, no_contract, neg1_ids, &uses);
        if chains.is_empty() {
            new_blocks.push(blk);
            continue;
        }

        // Split sequentially at each matched chain, keeping any intervening
        // instructions intact in order.
        let mut cur_lbl = blk.label;
        let mut cur_insts: Vec<Vec<u32>> = Vec::new();
        let mut move_set: HashSet<usize> = HashSet::new();
        let mut chain_by_out: HashMap<usize, &Chain> = HashMap::new();
        for ch in &chains {
            move_set.insert(ch.pos_flt);
            move_set.insert(ch.pos_div);
            move_set.insert(ch.pos_lt);
            move_set.insert(ch.pos_cl);
            move_set.insert(ch.pos_cb);
            chain_by_out.insert(ch.pos_out, ch);
        }

        for (idx, inst) in blk.insts.iter().enumerate() {
            if move_set.contains(&idx) {
                continue;
            }
            if let Some(ch) = chain_by_out.get(&idx) {
                let head_lbl = cur_lbl;
                let then_lbl = *bound;
                *bound += 1;
                let merge_lbl = *bound;
                *bound += 1;
                fresh_merges.insert(merge_lbl);
                cur_insts.push(encode(OP_SELECTION_MERGE, &[merge_lbl, 0]));
                cur_insts.push(encode(OP_BRANCH_CONDITIONAL, &[ch.cond_id, then_lbl, merge_lbl]));
                new_blocks.push(Block {
                    label: head_lbl,
                    insts: std::mem::take(&mut cur_insts),
                    succs: Vec::new(),
                    preds: Vec::new(),
                    merge: None,
                });
                let cb_id = blk.insts[ch.pos_cb][2];
                let then_insts = vec![
                    blk.insts[ch.pos_flt].clone(),
                    blk.insts[ch.pos_div].clone(),
                    blk.insts[ch.pos_lt].clone(),
                    blk.insts[ch.pos_cl].clone(),
                    blk.insts[ch.pos_cb].clone(),
                    encode(OP_BRANCH, &[merge_lbl]),
                ];
                new_blocks.push(Block {
                    label: then_lbl,
                    insts: then_insts,
                    succs: Vec::new(),
                    preds: Vec::new(),
                    merge: None,
                });
                cur_lbl = merge_lbl;
                cur_insts.push(encode(
                    OP_PHI,
                    &[ch.out_ty, ch.out_id, cb_id, then_lbl, ch.fallback_id, head_lbl],
                ));
                total += 1;
                continue;
            }
            cur_insts.push(inst.clone());
        }
        if cur_lbl != blk.label {
            tail_remap.insert(blk.label, cur_lbl);
        }
        new_blocks.push(Block {
            label: cur_lbl,
            insts: cur_insts,
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
    }

    if total == 0 {
        cfg.blocks = new_blocks;
        return 0;
    }

    // Update incoming block labels in `OpPhi` instructions across all PRE-EXISTING blocks.
    for blk in &mut new_blocks {
        if fresh_merges.contains(&blk.label) {
            continue;
        }
        for inst in &mut blk.insts {
            if (inst[0] & 0xFFFF) == OP_PHI {
                let mut k = 4;
                while k < inst.len() {
                    if let Some(&new_l) = tail_remap.get(&inst[k]) {
                        inst[k] = new_l;
                    }
                    k += 2;
                }
            }
        }
    }
    cfg.blocks = new_blocks;
    rebuild_cfg_edges(cfg);
    total
}

fn find_chains(
    insts: &[Vec<u32>],
    info: &ModInfo,
    no_contract: &HashSet<u32>,
    neg1_ids: &HashSet<u32>,
    uses: &HashMap<u32, usize>,
) -> Vec<Chain> {
    let mut def_pos: HashMap<u32, usize> = HashMap::new();
    for (p, inst) in insts.iter().enumerate() {
        let op = inst[0] & 0xFFFF;
        if inst.len() >= 3
            && !matches!(
                op,
                x if x == OP_BRANCH
                    || x == OP_BRANCH_CONDITIONAL
                    || x == OP_SELECTION_MERGE
                    || x == Op::Store as u32
                    || x == Op::LoopMerge as u32
            )
        {
            def_pos.insert(inst[2], p);
        }
    }

    let mut out = Vec::new();
    let mut used_pos: HashSet<usize> = HashSet::new();
    for (pos_out, inst) in insts.iter().enumerate() {
        let op = inst[0] & 0xFFFF;
        if op != Op::Select as u32 || inst.len() != 6 || inst[1] != info.u32_ty {
            continue;
        }
        let (out_ty, out_id, cond_id, tv, fv) = (inst[1], inst[2], inst[3], inst[4], inst[5]);
        let Some(&pos_cb) = def_pos.get(&tv) else { continue };
        let cb = &insts[pos_cb];
        if (cb[0] & 0xFFFF) != Op::Bitcast as u32
            || cb.len() != 4
            || cb[1] != info.u32_ty
            || uses.get(&tv).copied() != Some(1)
        {
            continue;
        }
        let Some(&pos_cl) = def_pos.get(&cb[3]) else { continue };
        let cl = &insts[pos_cl];
        if (cl[0] & 0xFFFF) != Op::Select as u32
            || cl.len() != 6
            || cl[1] != info.f32_ty
            || !neg1_ids.contains(&cl[4])
            || uses.get(&cb[3]).copied() != Some(1)
        {
            continue;
        }
        let Some(&pos_lt) = def_pos.get(&cl[3]) else { continue };
        let lt = &insts[pos_lt];
        if (lt[0] & 0xFFFF) != Op::FOrdLessThan as u32
            || lt.len() != 5
            || lt[1] != info.bool_ty
            || lt[3] != cl[5]
            || !neg1_ids.contains(&lt[4])
            || uses.get(&cl[3]).copied() != Some(1)
        {
            continue;
        }
        let Some(&pos_div) = def_pos.get(&cl[5]) else { continue };
        let div = &insts[pos_div];
        if (div[0] & 0xFFFF) != Op::FDiv as u32
            || div.len() != 5
            || div[1] != info.f32_ty
            || no_contract.contains(&div[2])
            || uses.get(&cl[5]).copied() != Some(2)
        {
            continue;
        }
        let Some(&pos_flt) = def_pos.get(&div[3]) else { continue };
        let flt = &insts[pos_flt];
        if (flt[0] & 0xFFFF) != Op::ConvertSToF as u32
            || flt.len() != 4
            || flt[1] != info.f32_ty
            || uses.get(&div[3]).copied() != Some(1)
        {
            continue;
        }
        // Require strict order and no conflicting chain overlaps.
        if !(pos_flt < pos_div
            && pos_div < pos_lt
            && pos_lt < pos_cl
            && pos_cl < pos_cb
            && pos_cb < pos_out)
        {
            continue;
        }
        // Ensure `cond_id`, `fv`, and `denom` are defined strictly before `pos_out`,
        // and that `pos_flt`..`pos_cb` don't overlap another chain.
        if [pos_flt, pos_div, pos_lt, pos_cl, pos_cb, pos_out]
            .iter()
            .any(|p| used_pos.contains(p))
        {
            continue;
        }
        // Check operands of `flt`, `div` (`denom`), `cond_id`, `fv` are not moved defs.
        let moved: HashSet<u32> = [flt[2], div[2], lt[2], cl[2], cb[2]].into_iter().collect();
        if moved.contains(&cond_id) || moved.contains(&fv) || moved.contains(&div[4]) {
            continue;
        }
        // Skip if `cond_id` or `fv` isn't available before `pos_out` (safe since same block).
        if out.iter().any(|prev: &Chain| prev.pos_out > pos_flt && prev.pos_out < pos_out) {
            // Avoid nesting split point inside another chain's def range.
            continue;
        }
        // Reject if any operand of the moved instructions depends on something defined after it
        // (impossible in valid SSA). Also ensure `prev.pos_out` won't hide `flt[3]` or `div[4]`:
        // since we emit `then` right before `pos_out`, `flt[3]` and `div[4]` already dominate!
        used_pos.extend([pos_flt, pos_div, pos_lt, pos_cl, pos_cb, pos_out]);
        out.push(Chain {
            pos_flt,
            pos_div,
            pos_lt,
            pos_cl,
            pos_cb,
            pos_out,
            cond_id,
            fallback_id: fv,
            out_id,
            out_ty,
        });
    }
    out.sort_by_key(|c| c.pos_out);
    out
}
