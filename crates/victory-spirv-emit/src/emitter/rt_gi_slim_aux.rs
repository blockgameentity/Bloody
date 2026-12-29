//! Auxiliary pure/ALU/DCE sub-passes for [`super::rt_gi_slim`]:
//! `OpIMul`+`OpUMulExtended` pairing, shared `OpLogicalAnd` tail factoring,
//! and RT-aware mark-and-sweep pure DCE.

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::encode;
use super::ir::{
    Blk, ModInfo, OP_COMPOSITE_EXTRACT, OP_IMUL, OP_LOGICAL_AND, OP_UMUL_EXT, build_cfg, def_id_w,
    inst_uses, is_pure_movable, is_ray_query_pure_read,
};

/// Pairs same-block `OpIMul(a, b)` with a following `OpUMulExtended(a, b)` (hoisting the pure
/// `OpUMulExtended` to `OpIMul` and extracting `.0`), or reuses an earlier `OpUMulExtended(a, b)`.
pub(super) fn pair_imul_umul(blocks: &mut [Blk], info: &ModInfo) -> usize {
    let mut paired = 0usize;
    for b in blocks.iter_mut() {
        if b.dead {
            continue;
        }
        let mut mul_pos: HashMap<(u32, u32, u32), usize> = HashMap::new();
        let mut hoist_at: HashMap<usize, (Vec<u32>, Vec<u32>)> = HashMap::new();
        let mut drop_ui: HashSet<usize> = HashSet::new();
        for (ii, iw) in b.insts.iter().enumerate() {
            let op = iw[0] & 0xffff;
            if op == OP_IMUL && iw.len() == 5 && info.int_width.get(&iw[1]) == Some(&32) {
                mul_pos
                    .entry((iw[1], iw[3].min(iw[4]), iw[3].max(iw[4])))
                    .or_insert(ii);
            } else if op == OP_UMUL_EXT
                && iw.len() == 5
                && let Some(mems) = info.struct_members.get(&iw[1])
                && mems.len() == 2
                && mems[0] == mems[1]
                && info.int_width.get(&mems[0]) == Some(&32)
                && let Some(mi) = mul_pos.remove(&(mems[0], iw[3].min(iw[4]), iw[3].max(iw[4])))
                && !info.dec_other.contains(&b.insts[mi][2])
            {
                let ext_lo = encode(OP_COMPOSITE_EXTRACT, &[mems[0], b.insts[mi][2], iw[2], 0]);
                hoist_at.insert(mi, (iw.clone(), ext_lo));
                drop_ui.insert(ii);
                paired += 1;
            }
        }
        if !hoist_at.is_empty() {
            let mut rebuilt = Vec::with_capacity(b.insts.len());
            for (ii, iw) in b.insts.drain(..).enumerate() {
                if drop_ui.contains(&ii) {
                    continue;
                }
                if let Some((ext_iw, ext_lo)) = hoist_at.remove(&ii) {
                    rebuilt.push(ext_iw);
                    rebuilt.push(ext_lo);
                } else {
                    rebuilt.push(iw);
                }
            }
            b.insts = rebuilt;
        }
        let mut umul_seen: HashMap<(u32, u32, u32), u32> = HashMap::new();
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            if op == OP_UMUL_EXT
                && iw.len() == 5
                && let Some(mems) = info.struct_members.get(&iw[1])
                && mems.len() == 2
                && mems[0] == mems[1]
                && info.int_width.get(&mems[0]) == Some(&32)
            {
                umul_seen.insert((mems[0], iw[3].min(iw[4]), iw[3].max(iw[4])), iw[2]);
            } else if op == OP_IMUL
                && iw.len() == 5
                && info.int_width.get(&iw[1]) == Some(&32)
                && let Some(&ext) = umul_seen.get(&(iw[1], iw[3].min(iw[4]), iw[3].max(iw[4])))
            {
                *iw = encode(OP_COMPOSITE_EXTRACT, &[iw[1], iw[2], ext, 0]);
                paired += 1;
            }
        }
    }
    paired
}

type Chain = (u32, usize, usize, Vec<u32>);

/// Factors identical trailing `OpLogicalAnd` chains (such as repeated ray origin/direction
/// finiteness checks `!(isnan||isinf)` across multiple ray-query walks) into one shared ID.
pub(super) fn factor_shared_and_tails(
    blocks: &mut [Blk],
    info: &ModInfo,
    bound: &mut u32,
) -> usize {
    if info.bool_ty == 0 {
        return 0;
    }
    let cfg = build_cfg(blocks);
    let mut defs: HashMap<u32, (usize, usize, u32, u32)> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        if b.dead {
            continue;
        }
        for (ii, iw) in b.insts.iter().enumerate() {
            if (iw[0] & 0xffff) == OP_LOGICAL_AND && iw.len() == 5 && iw[1] == info.bool_ty {
                defs.insert(iw[2], (bi, ii, iw[3], iw[4]));
            }
        }
    }
    let mut use_cnt: HashMap<u32, usize> = HashMap::new();
    let mut buf = Vec::new();
    for b in blocks.iter() {
        if b.dead {
            continue;
        }
        for iw in &b.insts {
            buf.clear();
            inst_uses(iw, &mut buf);
            for &u in &buf {
                if defs.contains_key(&u) {
                    *use_cnt.entry(u).or_insert(0) += 1;
                }
            }
        }
    }
    let mut chains: Vec<Chain> = Vec::new();
    for (&id, &(bi, ii, lhs, rhs)) in &defs {
        if !cfg.reachable[bi] {
            continue;
        }
        let mut tail = Vec::new();
        let mut l_cur = lhs;
        let mut r_cur = rhs;
        loop {
            tail.push(r_cur);
            if use_cnt.get(&l_cur).copied().unwrap_or(0) == 1
                && let Some(&(_, _, nl, nr)) = defs.get(&l_cur)
            {
                l_cur = nl;
                r_cur = nr;
            } else {
                break;
            }
        }
        if tail.len() >= 3 {
            tail.reverse();
            chains.push((id, bi, ii, tail));
        }
    }
    let mut by_suffix: HashMap<Vec<u32>, Vec<Chain>> = HashMap::new();
    for ch in chains {
        let len = ch.3.len();
        for start in 0..=len.saturating_sub(3) {
            by_suffix.entry(ch.3[start..].to_vec()).or_default().push(ch.clone());
        }
    }
    let mut best: Option<(Vec<u32>, Vec<Chain>)> = None;
    for (suf, mut list) in by_suffix {
        list.sort_by_key(|c| (c.1, c.2));
        list.dedup_by_key(|c| c.0);
        if list.len() < 2 {
            continue;
        }
        let first_bi = list[0].1;
        let dom_list: Vec<_> = list
            .into_iter()
            .filter(|c| c.1 == first_bi || cfg.iv.contains(first_bi, c.1))
            .collect();
        if dom_list.len() >= 2 && best.as_ref().is_none_or(|(bs, _)| suf.len() > bs.len()) {
            best = Some((suf, dom_list));
        }
    }
    let Some((suf, list)) = best else { return 0 };
    let mut replacements: Vec<(usize, usize, u32, u32)> = Vec::new();
    for &(id, bi, ii, _) in &list {
        let mut p = id;
        for _ in 0..suf.len() {
            let Some(&(_, _, pl, _)) = defs.get(&p) else { return 0 };
            p = pl;
        }
        if suf.contains(&p) {
            return 0;
        }
        replacements.push((bi, ii, id, p));
    }
    let insert_bi = list[0].1;
    let insert_ii = list[0].2;
    let first_prefix = replacements[0].3;
    if let Some(&(db, di, _, _)) = defs.get(&first_prefix)
        && db == insert_bi
        && di >= insert_ii
    {
        return 0;
    }
    for &a in &suf {
        if let Some(&(db, di, _, _)) = defs.get(&a)
            && ((db == insert_bi && di >= insert_ii) || (db != insert_bi && !cfg.iv.contains(db, insert_bi)))
        {
            return 0;
        }
    }
    let mut new_insts = Vec::with_capacity(suf.len() - 1);
    let mut acc = suf[0];
    for &atom in &suf[1..] {
        let nid = *bound;
        *bound += 1;
        new_insts.push(encode(OP_LOGICAL_AND, &[info.bool_ty, nid, acc, atom]));
        acc = nid;
    }
    for (bi, ii, id, p) in &replacements {
        blocks[*bi].insts[*ii] = encode(OP_LOGICAL_AND, &[info.bool_ty, *id, *p, acc]);
    }
    let b_insts = &mut blocks[insert_bi].insts;
    let tail_part = b_insts.split_off(insert_ii);
    b_insts.extend(new_insts);
    b_insts.extend(tail_part);
    (replacements.len() - 1) * (suf.len() - 1)
}

/// Mark-and-sweep DCE over pure instructions INCLUDING pure `OpRayQueryGet*KHR` and
/// `OpConvertUToAccelerationStructureKHR` (never removing `Initialize`/`Proceed`/`Confirm`/`Terminate`).
pub(super) fn pure_dce_rt(blocks: &mut [Blk], info: &ModInfo) -> usize {
    let is_removable = |iw: &[u32]| -> bool {
        let op = iw[0] & 0xffff;
        let Some(id) = def_id_w(iw) else { return false };
        if info.dec_other.contains(&id) {
            return false;
        }
        is_pure_movable(op) || is_ray_query_pure_read(op)
    };
    let mut defs: HashMap<u32, (usize, usize)> = HashMap::new();
    let mut live: HashSet<u32> = HashSet::new();
    let mut work: Vec<u32> = Vec::new();
    let mut buf = Vec::new();
    for (bi, b) in blocks.iter().enumerate() {
        if b.dead {
            continue;
        }
        for (ii, iw) in b.insts.iter().enumerate() {
            if let Some(d) = def_id_w(iw) {
                defs.insert(d, (bi, ii));
            }
            if !is_removable(iw) {
                buf.clear();
                inst_uses(iw, &mut buf);
                for &u in &buf {
                    if live.insert(u) {
                        work.push(u);
                    }
                }
            }
        }
    }
    while let Some(id) = work.pop() {
        if let Some(&(bi, ii)) = defs.get(&id) {
            buf.clear();
            inst_uses(&blocks[bi].insts[ii], &mut buf);
            for &u in &buf {
                if live.insert(u) {
                    work.push(u);
                }
            }
        }
    }
    let mut removed = 0usize;
    for b in blocks.iter_mut() {
        if b.dead {
            continue;
        }
        let before = b.insts.len();
        b.insts.retain(|iw| {
            if !is_removable(iw) {
                return true;
            }
            def_id_w(iw).is_none_or(|d| live.contains(&d))
        });
        removed += before - b.insts.len();
    }
    removed
}
