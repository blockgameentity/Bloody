//! Ray-query-specific optimizations for [`super::rt_gi_slim`]:
//! hit-diamond collapse, mutation-checked `OpRayQueryGet*KHR` & AS conversion CSE,
//! and double-branch `cap`-break merging inside `OpRayQueryProceedKHR` loops.

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, encode};
use super::ir::{
    Blk, ModInfo, OP_CONVERT_U_TO_AS, OP_IEQUAL, OP_INOT_EQUAL, OP_PHI, OP_RQ_GET_TYPE,
    OP_RQ_TERM, OP_STORE, apply_aliases, build_cfg, compute_blk_muts, def_id_w, inst_uses,
    is_ray_query_get, merge_targets, query_unmutated, redirect_phi_pred, resolve,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HitDiamondKey {
    cond: u32,
    query: u32,
    inter_kind: u32,
    cmp_op: u32,
    cmp_rhs: u32,
    fb_val: u32,
}

struct HitDiamond {
    h: usize,
    t: usize,
    m: usize,
    res_id: u32,
    key: HitDiamondKey,
}

/// Recognizes single-arm `if (cond) { ty = GetType(q, kind); hit = (ty == c); } -> phi(hit, fb)`
/// diamonds emitted by `rt_steps::hit`, and collapses dominated duplicates where `q` is not
/// mutated along any path between the earlier and later diamond.
pub(super) fn collapse_redundant_hit_diamonds(
    blocks: &mut [Blk],
    info: &ModInfo,
    deleted: &mut HashSet<u32>,
) -> usize {
    let mut removed = 0usize;
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let cfg = build_cfg(blocks);
    let mt = merge_targets(blocks);
    let muts_info = compute_blk_muts(blocks);

    let mut diamonds: Vec<HitDiamond> = Vec::new();
    for h in 0..blocks.len() {
        if blocks[h].dead || !cfg.reachable[h] {
            continue;
        }
        let Some((m_lbl, _ctrl, cond, t_lbl, f_lbl)) = blocks[h].selection_hdr() else {
            continue;
        };
        if f_lbl != m_lbl || t_lbl == m_lbl {
            continue;
        }
        let (Some(&t), Some(&m)) = (cfg.label_to_bi.get(&t_lbl), cfg.label_to_bi.get(&m_lbl)) else {
            continue;
        };
        if t == h || m == h || t == m || blocks[t].dead || blocks[m].dead {
            continue;
        }
        if cfg.preds[t].len() != 1 || cfg.preds[t][0] != h || !blocks[t].is_branch_to(m_lbl) {
            continue;
        }
        if cfg.preds[m].len() != 2 || !cfg.preds[m].contains(&h) || !cfg.preds[m].contains(&t) {
            continue;
        }
        if blocks[t].insts.len() != 3 {
            continue;
        }
        let i0 = &blocks[t].insts[0];
        let i1 = &blocks[t].insts[1];
        if (i0[0] & 0xffff) != OP_RQ_GET_TYPE || i0.len() != 5 {
            continue;
        }
        let cmp_op = i1[0] & 0xffff;
        if !matches!(cmp_op, OP_IEQUAL | OP_INOT_EQUAL) || i1.len() != 5 || i1[1] != info.bool_ty {
            continue;
        }
        let cmp_rhs = if i1[3] == i0[2] && info.const_int.contains_key(&i1[4]) {
            i1[4]
        } else if i1[4] == i0[2] && info.const_int.contains_key(&i1[3]) {
            i1[3]
        } else {
            continue;
        };
        if blocks[m].insts.first().is_none_or(|iw| (iw[0] & 0xffff) != OP_PHI || iw.len() != 7) {
            continue;
        }
        if blocks[m].insts.get(1).is_some_and(|iw| (iw[0] & 0xffff) == OP_PHI) {
            continue;
        }
        let phi = &blocks[m].insts[0];
        let h_lbl = blocks[h].label;
        let fb_val = if phi[4] == t_lbl && phi[3] == i1[2] && phi[6] == h_lbl {
            phi[5]
        } else if phi[6] == t_lbl && phi[5] == i1[2] && phi[4] == h_lbl {
            phi[3]
        } else {
            continue;
        };
        if !info.const_bool.contains_key(&fb_val) {
            continue;
        }
        diamonds.push(HitDiamond {
            h,
            t,
            m,
            res_id: phi[2],
            key: HitDiamondKey { cond, query: i0[3], inter_kind: i0[4], cmp_op, cmp_rhs, fb_val },
        });
    }

    let mut external_use = HashSet::new();
    let t_set: HashMap<u32, usize> = diamonds
        .iter()
        .enumerate()
        .flat_map(|(di, d)| {
            let mut v = Vec::with_capacity(2);
            if let Some(id) = def_id_w(&blocks[d.t].insts[0]) {
                v.push((id, di));
            }
            if let Some(id) = def_id_w(&blocks[d.t].insts[1]) {
                v.push((id, di));
            }
            v
        })
        .collect();
    let mut buf = Vec::new();
    for (bi, b) in blocks.iter().enumerate() {
        if b.dead {
            continue;
        }
        for (ii, iw) in b.insts.iter().enumerate() {
            buf.clear();
            inst_uses(iw, &mut buf);
            for &u in &buf {
                if let Some(&di) = t_set.get(&u) {
                    let d = &diamonds[di];
                    if bi != d.t && !(bi == d.m && ii == 0) {
                        external_use.insert(di);
                    }
                }
            }
        }
    }

    let mut kept: HashMap<HitDiamondKey, Vec<(usize, u32)>> = HashMap::new();
    let mut order: Vec<usize> = (0..diamonds.len()).collect();
    order.sort_by_key(|&i| diamonds[i].m);
    for di in order {
        let d = &diamonds[di];
        if blocks[d.h].dead || blocks[d.t].dead || blocks[d.m].dead {
            continue;
        }
        let mut reused = None;
        if !external_use.contains(&di)
            && mt.get(&blocks[d.m].label).copied().unwrap_or(0) == 1
            && let Some(prevs) = kept.get(&d.key)
        {
            for &(pm, pres) in prevs {
                if !blocks[pm].dead
                    && cfg.iv.contains(pm, d.h)
                    && query_unmutated(blocks, &cfg, &muts_info, d.key.query, (pm, 0), (d.h, blocks[d.h].insts.len()))
                {
                    reused = Some(pres);
                    break;
                }
            }
        }
        if let Some(pres) = reused {
            let pres = resolve(&alias, pres);
            alias.insert(d.res_id, pres);
            let h_len = blocks[d.h].insts.len();
            let m_lbl = blocks[d.m].label;
            let t_lbl = blocks[d.t].label;
            blocks[d.h].insts.truncate(h_len - 2);
            blocks[d.h].insts.push(encode(OP_BRANCH, &[m_lbl]));
            blocks[d.m].insts.remove(0);
            blocks[d.t].dead = true;
            deleted.insert(t_lbl);
            removed += 1;
        } else {
            kept.entry(d.key).or_default().push((d.m, d.res_id));
        }
    }
    apply_aliases(blocks, &alias);
    if removed > 0 {
        merge_trampoline_blocks(blocks, deleted);
    }
    removed
}

fn merge_trampoline_blocks(blocks: &mut [Blk], deleted: &mut HashSet<u32>) {
    loop {
        let cfg = build_cfg(blocks);
        let mt = merge_targets(blocks);
        let mut merged_one = false;
        for h in 0..blocks.len() {
            if blocks[h].dead || !cfg.reachable[h] {
                continue;
            }
            let Some(last) = blocks[h].insts.last() else { continue };
            if (last[0] & 0xffff) != OP_BRANCH || last.len() != 2 {
                continue;
            }
            if blocks[h].insts.len() >= 2
                && (blocks[h].insts[blocks[h].insts.len() - 2][0] & 0xffff)
                    == victory_spirv::ops::Op::LoopMerge as u32
            {
                continue;
            }
            let m_lbl = last[1];
            let Some(&m) = cfg.label_to_bi.get(&m_lbl) else { continue };
            if m == h || blocks[m].dead || m == 0 {
                continue;
            }
            if cfg.preds[m].len() != 1 || cfg.preds[m][0] != h {
                continue;
            }
            if mt.get(&m_lbl).copied().unwrap_or(0) != 0 {
                continue;
            }
            if blocks[m].insts.iter().any(|iw| (iw[0] & 0xffff) == OP_PHI) {
                continue;
            }
            let h_lbl = blocks[h].label;
            let m_succs = cfg.succs[m].clone();
            let mut m_insts = std::mem::take(&mut blocks[m].insts);
            blocks[h].insts.pop();
            blocks[h].insts.append(&mut m_insts);
            blocks[m].dead = true;
            deleted.insert(m_lbl);
            redirect_phi_pred(blocks, &m_succs, m_lbl, h_lbl);
            merged_one = true;
            break;
        }
        if !merged_one {
            break;
        }
    }
}

type DefLoc = (usize, usize, u32);

/// Dominator-aware, mutation-checked CSE for `OpRayQueryGet*KHR` and
/// `OpConvertUToAccelerationStructureKHR`.
pub(super) fn cse_ray_query_gets(blocks: &mut [Blk]) -> usize {
    let cfg = build_cfg(blocks);
    let muts_info = compute_blk_muts(blocks);
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut seen_rq: HashMap<(u32, u32, u32, u32), Vec<DefLoc>> = HashMap::new();
    let mut seen_as: HashMap<(u32, u32), Vec<DefLoc>> = HashMap::new();
    let mut hits = 0usize;

    let n = blocks.len();
    let mut dom_children = vec![Vec::new(); n];
    for (bi, &p) in cfg.idom.iter().enumerate() {
        if cfg.reachable[bi] && p != usize::MAX && p != bi {
            dom_children[p].push(bi);
        }
    }
    if n == 0 || blocks[0].dead {
        return 0;
    }
    let mut stack = vec![0usize];
    while let Some(bi) = stack.pop() {
        if blocks[bi].dead {
            continue;
        }
        for ii in 0..blocks[bi].insts.len() {
            let iw = &blocks[bi].insts[ii];
            let op = iw[0] & 0xffff;
            if op == OP_CONVERT_U_TO_AS && iw.len() == 4 {
                let key = (iw[1], resolve(&alias, iw[3]));
                if let Some(prevs) = seen_as.get(&key)
                    && let Some(&(_, _, pid)) = prevs
                        .iter()
                        .find(|&&(pb, pi, _)| (pb == bi && pi < ii) || cfg.iv.contains(pb, bi))
                {
                    alias.insert(iw[2], resolve(&alias, pid));
                    hits += 1;
                    continue;
                }
                seen_as.entry(key).or_default().push((bi, ii, iw[2]));
            } else if is_ray_query_get(op) && (iw.len() == 4 || iw.len() == 5) {
                let q = resolve(&alias, iw[3]);
                let inter = if iw.len() == 5 { resolve(&alias, iw[4]) } else { u32::MAX };
                let key = (op, iw[1], q, inter);
                let mut found = None;
                if let Some(prevs) = seen_rq.get(&key) {
                    for &(pb, pi, pid) in prevs {
                        let dom_ok = (pb == bi && pi < ii) || (pb != bi && cfg.iv.contains(pb, bi));
                        if dom_ok && query_unmutated(blocks, &cfg, &muts_info, q, (pb, pi), (bi, ii)) {
                            found = Some(resolve(&alias, pid));
                            break;
                        }
                    }
                }
                if let Some(pid) = found {
                    alias.insert(iw[2], pid);
                    hits += 1;
                } else {
                    seen_rq.entry(key).or_default().push((bi, ii, iw[2]));
                }
            }
        }
        for &c in dom_children[bi].iter().rev() {
            stack.push(c);
        }
    }
    apply_aliases(blocks, &alias);
    hits
}

/// Folds the double-branch `cap` guard emitted by `rt_steps::proceed`:
/// `if (past) { terminate; [done=true]; } if (past) { break; }`
/// into a single `if (past) { terminate; [done=true]; break to %after }`.
pub(super) fn merge_cap_break_diamonds(
    blocks: &mut [Blk],
    deleted: &mut HashSet<u32>,
) -> usize {
    let cfg = build_cfg(blocks);
    let mt = merge_targets(blocks);
    let mut merged = 0usize;
    for b0 in 0..blocks.len() {
        if blocks[b0].dead || !cfg.reachable[b0] {
            continue;
        }
        let Some((b2_lbl, ctrl0, past, b1_lbl, f0_lbl)) = blocks[b0].selection_hdr() else {
            continue;
        };
        if f0_lbl != b2_lbl || b1_lbl == b2_lbl {
            continue;
        }
        let (Some(&b1), Some(&b2)) = (cfg.label_to_bi.get(&b1_lbl), cfg.label_to_bi.get(&b2_lbl)) else {
            continue;
        };
        if blocks[b1].dead || blocks[b2].dead || b1 == b0 || b2 == b0 || b1 == b2 {
            continue;
        }
        if cfg.preds[b1].len() != 1 || cfg.preds[b1][0] != b0 || !blocks[b1].is_branch_to(b2_lbl) {
            continue;
        }
        if cfg.preds[b2].len() != 2 || mt.get(&b2_lbl).copied().unwrap_or(0) != 1 {
            continue;
        }
        let b1_body = &blocks[b1].insts[..blocks[b1].insts.len() - 1];
        if b1_body.is_empty()
            || !b1_body
                .iter()
                .all(|iw| matches!(iw[0] & 0xffff, OP_RQ_TERM | OP_STORE))
        {
            continue;
        }
        if blocks[b2].insts.len() != 2 {
            continue;
        }
        let Some((b4_lbl, ctrl2, past2, b3_lbl, f2_lbl)) = blocks[b2].selection_hdr() else {
            continue;
        };
        if past2 != past || f2_lbl != b4_lbl || b3_lbl == b4_lbl {
            continue;
        }
        let Some(&b3) = cfg.label_to_bi.get(&b3_lbl) else { continue };
        if blocks[b3].dead || cfg.preds[b3].len() != 1 || cfg.preds[b3][0] != b2 {
            continue;
        }
        if blocks[b3].insts.len() != 1 || (blocks[b3].insts[0][0] & 0xffff) != OP_BRANCH {
            continue;
        }
        let after_lbl = blocks[b3].insts[0][1];
        if after_lbl == b4_lbl || after_lbl == b2_lbl || after_lbl == b3_lbl {
            continue;
        }
        let b0_len = blocks[b0].insts.len();
        blocks[b0].insts.truncate(b0_len - 2);
        blocks[b0]
            .insts
            .push(encode(OP_SELECTION_MERGE, &[b4_lbl, ctrl0 | ctrl2]));
        blocks[b0]
            .insts
            .push(encode(OP_BRANCH_CONDITIONAL, &[past, b1_lbl, b4_lbl]));
        let b1_len = blocks[b1].insts.len();
        blocks[b1].insts[b1_len - 1] = encode(OP_BRANCH, &[after_lbl]);
        if let Some(&after_bi) = cfg.label_to_bi.get(&after_lbl) {
            redirect_phi_pred(blocks, &[after_bi], b3_lbl, b1_lbl);
        }
        blocks[b2].dead = true;
        blocks[b3].dead = true;
        deleted.insert(b2_lbl);
        deleted.insert(b3_lbl);
        merged += 1;
    }
    merged
}
