//! Condition-matched and 2-level nested `OpImageQuerySizeLod`/`OpImageQueryLevels` `OpPhi`
//! reuse for [`super::super::scattering_slim`].
//!
//! Eliminates redundant dimension queries from matching `if (cond)` arms (including
//! `30c0886e`'s shadow-raymarch inner loops guarded by `if (%33780) { if (!%33784) ... }`).

use std::collections::{HashMap, HashSet};

use super::super::super::guard_spv::rewrite_values;
use super::super::super::hoist_gate::Widths;
use super::super::ir::{
    Block, Cfg, ModMeta, OP_ACCESS_CHAIN, OP_IMAGE, OP_IMAGE_QUERY_LEVELS,
    OP_IMAGE_QUERY_SIZE_LOD, OP_IN_BOUNDS_AC, OP_LOAD, OP_PHI, build_cfg, fn_peak_dwords,
};
use super::{Diamond, match_outer_diamond, match_simple_diamond};

#[derive(Clone, PartialEq, Eq, Hash)]
struct QueryKey {
    op: u32,
    ty: u32,
    var: u32,
    idx: Vec<u32>,
    lod: u32,
}

/// Canonical symbolic key for an immutable `UniformConstant` image handle.
fn build_sym_img_map(blocks: &[Block], meta: &ModMeta) -> HashMap<u32, (u32, Vec<u32>)> {
    let mut ac_map: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    let mut ld_map: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    let mut img_map: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    for b in blocks {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            match op {
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC if o.len() >= 4 && meta.uc_vars.contains(&o[2]) => {
                    ac_map.insert(o[1], (o[2], o[3..].to_vec()));
                }
                OP_LOAD if o.len() >= 3 && ac_map.contains_key(&o[2]) => {
                    let (var, idx) = ac_map[&o[2]].clone();
                    ld_map.insert(o[1], (var, idx));
                }
                OP_IMAGE if o.len() == 3 && ld_map.contains_key(&o[2]) => {
                    img_map.insert(o[1], ld_map[&o[2]].clone());
                }
                _ => {}
            }
        }
    }
    img_map
}

fn match_query(iw: &[u32], img_map: &HashMap<u32, (u32, Vec<u32>)>) -> Option<(u32, QueryKey)> {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    if !((op == OP_IMAGE_QUERY_SIZE_LOD && o.len() == 4)
        || (op == OP_IMAGE_QUERY_LEVELS && o.len() == 3))
    {
        return None;
    }
    let lod = if op == OP_IMAGE_QUERY_SIZE_LOD { o[3] } else { 0 };
    let (var, idx) = img_map.get(&o[2])?;
    Some((o[1], QueryKey { op, ty: o[0], var: *var, idx: idx.clone(), lod }))
}

fn apply_alias_removals(
    blocks: &mut [Block],
    alias: &HashMap<u32, u32>,
    remove: &HashSet<(usize, usize)>,
) {
    for (bi, b) in blocks.iter_mut().enumerate() {
        let mut ii = 0usize;
        b.insts.retain(|_| {
            let keep = !remove.contains(&(bi, ii));
            ii += 1;
            keep
        });
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            rewrite_values(op, &mut iw[1..], |id| *alias.get(&id).unwrap_or(&id));
        }
    }
}

pub(super) fn reuse_guarded_image_queries(
    blocks: &mut [Block],
    meta: &mut ModMeta,
    widths: &Widths,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
) -> usize {
    let base_peak = fn_peak_dwords(widths, blocks, &build_cfg(blocks));
    let mut total = 0usize;

    let snap_b: Vec<Vec<Vec<u32>>> = blocks.iter().map(|b| b.insts.clone()).collect();
    let (snap_bound, snap_clen) = (*bound, new_consts.len());
    let flat = reuse_flat_image_queries(blocks, meta, bound, new_consts);
    if flat > 0 {
        if fn_peak_dwords(widths, blocks, &build_cfg(blocks)) <= base_peak {
            total += flat;
        } else {
            for (b, saved) in blocks.iter_mut().zip(snap_b) {
                b.insts = saved;
            }
            *bound = snap_bound;
            new_consts.truncate(snap_clen);
        }
    }

    let snap_b: Vec<Vec<Vec<u32>>> = blocks.iter().map(|b| b.insts.clone()).collect();
    let (snap_bound, snap_clen) = (*bound, new_consts.len());
    let nested = reuse_nested_image_queries(blocks, meta, bound, new_consts);
    if nested > 0 {
        if fn_peak_dwords(widths, blocks, &build_cfg(blocks)) <= base_peak {
            total += nested;
        } else {
            for (b, saved) in blocks.iter_mut().zip(snap_b) {
                b.insts = saved;
            }
            *bound = snap_bound;
            new_consts.truncate(snap_clen);
        }
    }
    total
}

fn reuse_flat_image_queries(
    blocks: &mut [Block],
    meta: &mut ModMeta,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
) -> usize {
    let cfg = build_cfg(blocks);
    let img_map = build_sym_img_map(blocks, meta);
    if img_map.is_empty() {
        return 0;
    }

    // Pre-index diamond arms by `(cond, pol, query_key)` so consumer lookup is O(1).
    type QueryArmSite = (usize, usize, usize, u32);
    type QueryProducer = (u32, bool, usize, usize, u32, u32, QueryKey);
    let mut producers: Vec<QueryProducer> = Vec::new();
    let mut by_key: HashMap<(u32, bool, QueryKey), Vec<QueryArmSite>> = HashMap::new();
    for hi in 0..blocks.len() {
        if !cfg.reachable[hi] {
            continue;
        }
        let Some(d) = match_simple_diamond(blocks, &cfg, hi) else { continue };
        for (arm_bi, pol) in [(d.t_blk, true), (d.e_blk, false)] {
            for (ii, iw) in blocks[arm_bi].insts.iter().enumerate() {
                if let Some((res, key)) = match_query(iw, &img_map) {
                    let other_bi = if pol { d.e_blk } else { d.t_blk };
                    producers.push((
                        d.cond,
                        pol,
                        d.merge,
                        arm_bi,
                        blocks[other_bi].label,
                        res,
                        key.clone(),
                    ));
                    if !meta.other_dec.contains(&res) {
                        by_key.entry((d.cond, pol, key)).or_default().push((hi, arm_bi, ii, res));
                    }
                }
            }
        }
    }

    let mut phi_for: HashMap<(usize, QueryKey), u32> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut remove: HashSet<(usize, usize)> = HashSet::new();
    let mut reused = 0usize;

    for (cond, pol, merge_bi, prod_arm, other_lbl, prod_res, key) in producers {
        let Some(cands) = by_key.get(&(cond, pol, key.clone())) else {
            continue;
        };
        let mut hits: Vec<(usize, usize, u32)> = Vec::new();
        for &(hi, arm_bi, ii, res) in cands {
            if arm_bi != prod_arm && cfg.iv.contains(merge_bi, hi) {
                hits.push((arm_bi, ii, res));
            }
        }
        if hits.is_empty() {
            continue;
        }
        let phi_id = *phi_for.entry((merge_bi, key.clone())).or_insert_with(|| {
            let undef = meta.get_or_mint_undef(key.ty, bound, new_consts);
            let id = *bound;
            *bound += 1;
            let prod_lbl = blocks[prod_arm].label;
            let phi_inst = vec![(7 << 16) | OP_PHI, key.ty, id, prod_res, prod_lbl, undef, other_lbl];
            blocks[merge_bi].insts.insert(0, phi_inst);
            meta.type_of.insert(id, key.ty);
            id
        });
        for (bi, ii, old_id) in hits {
            if remove.insert((bi, ii)) {
                alias.insert(old_id, phi_id);
                reused += 1;
            }
        }
    }

    if reused > 0 {
        apply_alias_removals(blocks, &alias, &remove);
    }
    reused
}

fn find_inner_diamond(blocks: &[Block], cfg: &Cfg, arm_out: usize) -> Option<Diamond> {
    if let Some(d) = match_simple_diamond(blocks, cfg, arm_out) {
        return Some(d);
    }
    if cfg.succs[arm_out].len() == 1 && cfg.preds[cfg.succs[arm_out][0]].len() == 1 {
        return match_simple_diamond(blocks, cfg, cfg.succs[arm_out][0]);
    }
    None
}

fn reuse_nested_image_queries(
    blocks: &mut [Block],
    meta: &mut ModMeta,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
) -> usize {
    let cfg = build_cfg(blocks);
    let img_map = build_sym_img_map(blocks, meta);
    if img_map.is_empty() {
        return 0;
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    struct NestedKey {
        c_out: u32,
        p_out: bool,
        c_in: u32,
        p_in: bool,
        q: QueryKey,
    }

    struct Site {
        key: NestedKey,
        m_out: usize,
        arm_out_exit: usize,
        other_out_exit: usize,
        d_in_merge: usize,
        prod_arm: usize,
        other_in_lbl: u32,
        blk: usize,
        ii: usize,
        res: u32,
    }

    let mut sites: Vec<Site> = Vec::new();
    for hi in 0..blocks.len() {
        if !cfg.reachable[hi] {
            continue;
        }
        let Some((c_out, t_out, e_out, m_out, t_exit, e_exit)) =
            match_outer_diamond(blocks, &cfg, hi)
        else {
            continue;
        };
        for (arm_out, p_out, out_exit, other_exit) in [
            (t_out, true, t_exit, e_exit),
            (e_out, false, e_exit, t_exit),
        ] {
            let Some(d_in) = find_inner_diamond(blocks, &cfg, arm_out) else { continue };
            if !cfg.iv.contains(d_in.merge, out_exit) {
                continue;
            }
            for (arm_in, p_in, other_in) in [
                (d_in.t_blk, true, d_in.e_blk),
                (d_in.e_blk, false, d_in.t_blk),
            ] {
                for (ii, iw) in blocks[arm_in].insts.iter().enumerate() {
                    if let Some((res, q)) = match_query(iw, &img_map) {
                        sites.push(Site {
                            key: NestedKey { c_out, p_out, c_in: d_in.cond, p_in, q },
                            m_out,
                            arm_out_exit: out_exit,
                            other_out_exit: other_exit,
                            d_in_merge: d_in.merge,
                            prod_arm: arm_in,
                            other_in_lbl: blocks[other_in].label,
                            blk: arm_in,
                            ii,
                            res,
                        });
                    }
                }
            }
        }
    }

    let mut by_nkey: HashMap<&NestedKey, Vec<usize>> = HashMap::new();
    for (idx, s) in sites.iter().enumerate() {
        by_nkey.entry(&s.key).or_default().push(idx);
    }
    let mut chosen: HashMap<NestedKey, (u32, usize)> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut remove: HashSet<(usize, usize)> = HashSet::new();
    let mut reused = 0usize;

    for s in &sites {
        if meta.other_dec.contains(&s.res) {
            continue;
        }
        if let Some(&(phi_out, m_out)) = chosen.get(&s.key)
            && cfg.iv.contains(m_out, s.blk)
        {
            if remove.insert((s.blk, s.ii)) {
                alias.insert(s.res, phi_out);
                reused += 1;
            }
            continue;
        }
        let has_consumer = by_nkey.get(&s.key).is_some_and(|idxs| {
            idxs.iter().any(|&idx| {
                let o = &sites[idx];
                o.blk != s.blk && cfg.iv.contains(s.m_out, o.blk) && !meta.other_dec.contains(&o.res)
            })
        });
        if !has_consumer {
            continue;
        }
        let undef = meta.get_or_mint_undef(s.key.q.ty, bound, new_consts);
        let phi_in = *bound;
        *bound += 1;
        blocks[s.d_in_merge].insts.insert(
            0,
            vec![
                (7 << 16) | OP_PHI,
                s.key.q.ty,
                phi_in,
                s.res,
                blocks[s.prod_arm].label,
                undef,
                s.other_in_lbl,
            ],
        );
        meta.type_of.insert(phi_in, s.key.q.ty);

        let phi_out = *bound;
        *bound += 1;
        blocks[s.m_out].insts.insert(
            0,
            vec![
                (7 << 16) | OP_PHI,
                s.key.q.ty,
                phi_out,
                phi_in,
                blocks[s.arm_out_exit].label,
                undef,
                blocks[s.other_out_exit].label,
            ],
        );
        meta.type_of.insert(phi_out, s.key.q.ty);
        chosen.insert(s.key.clone(), (phi_out, s.m_out));
    }

    if reused > 0 {
        apply_alias_removals(blocks, &alias, &remove);
    }
    reused
}
