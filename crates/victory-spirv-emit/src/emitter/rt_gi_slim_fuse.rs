//! Single-arm selection diamond fusion and duplicate `OpPhi` collapsing for
//! [`super::rt_gi_slim`].

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, encode, rewrite_values,
};
use super::ir::{
    Blk, OP_PHI, apply_aliases, build_cfg, def_id_w, inst_uses, is_pure_movable, merge_targets,
    resolve,
};

/// Fuses consecutive single-arm structured selections on the exact same boolean condition:
/// ```text
/// H:  if c { T } else { M }
/// M:  phis1; pure_mid; if c { T2 } else { M2 }
/// M2: phis2; tail
/// ```
/// into a single selection `if c { T; T2 } else { M2 }`, sinking pure `M` instructions
/// only used after `M2` into `M2` (after the phis) and hoisting `T2`/phi2-needed pure
/// instructions that do not depend on `phis1` into `H`.
pub(super) fn fuse_single_arm_diamonds(
    blocks: &mut [Blk],
    deleted: &mut HashSet<u32>,
) -> usize {
    let mut fused = 0usize;
    loop {
        let cfg = build_cfg(blocks);
        let mt = merge_targets(blocks);
        let mut did = false;
        for h in 0..blocks.len() {
            if blocks[h].dead || !cfg.reachable[h] {
                continue;
            }
            if try_fuse_at(h, blocks, &cfg, &mt, deleted) {
                fused += 1;
                did = true;
                break;
            }
        }
        if !did {
            break;
        }
    }
    fused
}

fn try_fuse_at(
    h: usize,
    blocks: &mut [Blk],
    cfg: &super::ir::Cfg,
    mt: &HashMap<u32, usize>,
    deleted: &mut HashSet<u32>,
) -> bool {
    let Some((m_lbl, h_ctrl, c1, t1_lbl, f1_lbl)) = blocks[h].selection_hdr() else {
        return false;
    };
    if f1_lbl != m_lbl || t1_lbl == m_lbl {
        return false;
    }
    let (Some(&t1), Some(&m)) = (cfg.label_to_bi.get(&t1_lbl), cfg.label_to_bi.get(&m_lbl)) else {
        return false;
    };
    if t1 == h || m == h || t1 == m || blocks[t1].dead || blocks[m].dead {
        return false;
    }
    if cfg.preds[t1].len() != 1 || cfg.preds[t1][0] != h || !blocks[t1].is_branch_to(m_lbl) {
        return false;
    }
    if cfg.preds[m].len() != 2 || !cfg.preds[m].contains(&h) || !cfg.preds[m].contains(&t1) {
        return false;
    }
    // `M` must only be the merge target of `H`.
    if mt.get(&m_lbl).copied().unwrap_or(0) != 1 {
        return false;
    }

    let Some((m2_lbl, m_ctrl, c2, t2_lbl, f2_lbl)) = blocks[m].selection_hdr() else {
        return false;
    };
    if c2 != c1 || f2_lbl != m2_lbl || t2_lbl == m2_lbl {
        return false;
    }
    let (Some(&t2), Some(&m2)) = (cfg.label_to_bi.get(&t2_lbl), cfg.label_to_bi.get(&m2_lbl)) else {
        return false;
    };
    if [h, t1, m].contains(&t2) || [h, t1, m].contains(&m2) || t2 == m2 {
        return false;
    }
    if blocks[t2].dead || blocks[m2].dead {
        return false;
    }
    if cfg.preds[t2].len() != 1 || cfg.preds[t2][0] != m || !blocks[t2].is_branch_to(m2_lbl) {
        return false;
    }
    if cfg.preds[m2].len() != 2 || !cfg.preds[m2].contains(&m) || !cfg.preds[m2].contains(&t2) {
        return false;
    }
    // Reject if T1 or T2 has internal structured control flow or phis (must be single plain block).
    if blocks[t1].insts.iter().any(|iw| (iw[0] & 0xffff) == OP_PHI)
        || blocks[t2].insts.iter().any(|iw| (iw[0] & 0xffff) == OP_PHI)
    {
        return false;
    }
    // Split `M` into phis1 and mid (must be strictly pure movable instructions).
    let m_len = blocks[m].insts.len();
    let phi1_end = blocks[m]
        .insts
        .iter()
        .position(|iw| (iw[0] & 0xffff) != OP_PHI)
        .unwrap_or(0);
    if phi1_end + 2 > m_len {
        return false;
    }
    let mid_end = m_len - 2;
    let mid = &blocks[m].insts[phi1_end..mid_end];
    if mid.len() > 32 || !mid.iter().all(|iw| is_pure_movable(iw[0] & 0xffff)) {
        return false;
    }

    // Parse phis1: each must be 2-input (from t1 and from h).
    let mut phi1_map: HashMap<u32, (u32, u32)> = HashMap::new(); // phi_id -> (from_t1, from_h)
    let mut phi1_insts: Vec<Vec<u32>> = Vec::with_capacity(phi1_end);
    for iw in &blocks[m].insts[..phi1_end] {
        if iw.len() != 7 {
            return false;
        }
        let (v_t1, v_h) = if iw[4] == t1_lbl && iw[6] == blocks[h].label {
            (iw[3], iw[5])
        } else if iw[6] == t1_lbl && iw[4] == blocks[h].label {
            (iw[5], iw[3])
        } else {
            return false;
        };
        phi1_map.insert(iw[2], (v_t1, v_h));
        phi1_insts.push(iw.clone());
    }

    // Collect uses in T2 and in M2's phis.
    let mut t2_uses = HashSet::new();
    let mut uses_buf = Vec::new();
    for iw in &blocks[t2].insts {
        uses_buf.clear();
        inst_uses(iw, &mut uses_buf);
        t2_uses.extend(uses_buf.iter().copied());
    }
    let phi2_end = blocks[m2]
        .insts
        .iter()
        .position(|iw| (iw[0] & 0xffff) != OP_PHI)
        .unwrap_or(0);
    let mut phi2_m_uses = HashSet::new();
    for iw in &blocks[m2].insts[..phi2_end] {
        if iw.len() != 7 {
            return false;
        }
        let v_m = if iw[4] == m_lbl {
            iw[3]
        } else if iw[6] == m_lbl {
            iw[5]
        } else {
            return false;
        };
        phi2_m_uses.insert(v_m);
        let v_t2 = if iw[4] == t2_lbl { iw[3] } else { iw[5] };
        t2_uses.insert(v_t2);
    }

    // Partition `mid` into:
    // - `hoist_to_h`: needed by T2 or phi2's `from_m` edge and independent of `phi1_map`
    // - `sink_to_m2`: not needed by T2 or phi2's `from_m` edge (keep after M2 phis)
    // Backwards dependency closure over `mid`.
    let mut mid_defs: HashMap<u32, usize> = HashMap::new();
    for (idx, iw) in mid.iter().enumerate() {
        if let Some(d) = def_id_w(iw) {
            mid_defs.insert(d, idx);
        }
    }
    let mut need_early = vec![false; mid.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (idx, iw) in mid.iter().enumerate() {
        if let Some(d) = def_id_w(iw)
            && (t2_uses.contains(&d) || phi2_m_uses.contains(&d))
        {
            need_early[idx] = true;
            stack.push(idx);
        }
    }
    while let Some(idx) = stack.pop() {
        uses_buf.clear();
        inst_uses(&mid[idx], &mut uses_buf);
        for u in &uses_buf {
            if phi1_map.contains_key(u) {
                // Depends on a phi1 result: cannot hoist to H.
                return false;
            }
            if let Some(&di) = mid_defs.get(u)
                && !need_early[di]
            {
                need_early[di] = true;
                stack.push(di);
            }
        }
    }

    let h_lbl = blocks[h].label;
    let mut hoist_to_h = Vec::new();
    let mut sink_to_m2 = Vec::new();
    for (idx, iw) in mid.iter().enumerate() {
        if need_early[idx] {
            hoist_to_h.push(iw.clone());
        } else {
            sink_to_m2.push(iw.clone());
        }
    }

    // Rewrite H: insert hoisted mid ops before SelectionMerge, target M2 directly.
    let h_len = blocks[h].insts.len();
    blocks[h].insts.truncate(h_len - 2);
    blocks[h].insts.extend(hoist_to_h);
    let ctrl = h_ctrl | m_ctrl;
    blocks[h].insts.push(encode(OP_SELECTION_MERGE, &[m2_lbl, ctrl]));
    blocks[h]
        .insts
        .push(encode(OP_BRANCH_CONDITIONAL, &[c1, t1_lbl, m2_lbl]));

    // Rewrite T1: append T2 body (replacing phi1 uses with their `from_t1` values), branch to M2.
    let t1_len = blocks[t1].insts.len();
    blocks[t1].insts.truncate(t1_len - 1); // drop OpBranch %m_lbl
    let mut t2_body: Vec<Vec<u32>> = blocks[t2].insts[..blocks[t2].insts.len() - 1].to_vec();
    for iw in &mut t2_body {
        let op = iw[0] & 0xffff;
        rewrite_values(op, &mut iw[1..], |id| {
            phi1_map.get(&id).map_or(id, |&(v_t1, _)| v_t1)
        });
    }
    blocks[t1].insts.extend(t2_body);
    blocks[t1].insts.push(encode(OP_BRANCH, &[m2_lbl]));

    // Rewrite M2 phis: remap (t2_lbl -> t1_lbl, phi1 -> v_t1) and (m_lbl -> h_lbl, phi1 -> v_h).
    let mut new_m2_phis = Vec::with_capacity(phi1_insts.len() + phi2_end);
    new_m2_phis.extend(phi1_insts);
    for iw in &blocks[m2].insts[..phi2_end] {
        let mut p = iw.clone();
        let mut k = 3;
        while k + 1 < p.len() {
            if p[k + 1] == t2_lbl {
                p[k + 1] = t1_lbl;
                if let Some(&(v_t1, _)) = phi1_map.get(&p[k]) {
                    p[k] = v_t1;
                }
            } else if p[k + 1] == m_lbl {
                p[k + 1] = h_lbl;
                if let Some(&(_, v_h)) = phi1_map.get(&p[k]) {
                    p[k] = v_h;
                }
            }
            k += 2;
        }
        new_m2_phis.push(p);
    }
    let m2_tail = blocks[m2].insts[phi2_end..].to_vec();
    blocks[m2].insts = new_m2_phis;
    blocks[m2].insts.extend(sink_to_m2);
    blocks[m2].insts.extend(m2_tail);

    // Mark M and T2 dead and strip their label annotations.
    blocks[m].dead = true;
    blocks[t2].dead = true;
    deleted.insert(m_lbl);
    deleted.insert(t2_lbl);
    true
}

/// Deduplicates identical `OpPhi` instructions within each block (normalized by `(pred, val)` pairs).
pub(super) fn collapse_duplicate_phis(blocks: &mut [Blk]) -> usize {
    let mut alias: HashMap<u32, u32> = HashMap::new();
    for b in blocks.iter() {
        if b.dead {
            continue;
        }
        let mut seen: HashMap<(u32, Vec<(u32, u32)>), u32> = HashMap::new();
        for iw in &b.insts {
            if (iw[0] & 0xffff) != OP_PHI {
                break;
            }
            if iw.len() < 5 || (iw.len() - 3) % 2 != 0 {
                continue;
            }
            let mut pairs: Vec<(u32, u32)> = iw[3..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| (c[1], resolve(&alias, c[0])))
                .collect();
            pairs.sort_unstable();
            let key = (iw[1], pairs);
            if let Some(&prev) = seen.get(&key) {
                alias.insert(iw[2], prev);
            } else {
                seen.insert(key, iw[2]);
            }
        }
    }
    let n = alias.len();
    apply_aliases(blocks, &alias);
    n
}
