//! Descriptor/branch structure optimizations for [`super::scattering_slim`]:
//! 1. **Same-condition structured 2-way diamond fusion**: fuses consecutive
//!    `if (c) { T1 } else { E1 } merge M1; <pure ops>; if (c) { T2 } else { E2 } merge M2`
//!    (`4de1ae26` `CS_ApplyCombinedDeferred` repeats identical tap guards), exposing
//!    duplicate `OpAccessChain`/`UniformConstant OpLoad`/`OpImage`/`OpSampledImage` to GVN.
//! 2. **Non-speculative both-arms hoisting**: hoists identical pure or immutable
//!    `UniformConstant` descriptor ops from both arms of a 2-way diamond into its header.
//! 3. **Condition-matched & 2-level nested `OpImageQuerySizeLod`/`OpImageQueryLevels`
//!    `OpPhi` reuse** ([`query::reuse_guarded_image_queries`]).

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_FUNCTION, OP_LOOP_MERGE, OP_SELECTION_MERGE,
    find_functions, rewrite_values, to_words,
};
use super::super::hoist_gate::Widths;
use super::ir::{
    Block, Cfg, ModMeta, OP_LOAD, OP_PHI, build_cfg, fn_peak_dwords, inst_value_operands,
    is_pure_gvn, is_pure_hoistable, rebuild_module, serialize_fn, split_fn,
};

#[path = "scattering_slim_query.rs"]
mod query;

#[derive(Clone, Copy, Default)]
pub(super) struct DescStats {
    pub(super) fused: usize,
    pub(super) both_arms: usize,
    pub(super) query_reused: usize,
}

impl DescStats {
    pub(super) fn any(self) -> bool {
        self.fused + self.both_arms + self.query_reused > 0
    }
}

pub(super) struct Diamond {
    pub(super) header: usize,
    pub(super) cond: u32,
    pub(super) t_blk: usize,
    pub(super) e_blk: usize,
    pub(super) merge: usize,
}

pub(super) fn match_simple_diamond(blocks: &[Block], cfg: &Cfg, hi: usize) -> Option<Diamond> {
    let b = &blocks[hi];
    let n = b.insts.len();
    if n < 2 {
        return None;
    }
    let (sm, bc) = (&b.insts[n - 2], &b.insts[n - 1]);
    if (sm[0] & 0xffff) != OP_SELECTION_MERGE || sm.len() < 3 {
        return None;
    }
    if (bc[0] & 0xffff) != OP_BRANCH_CONDITIONAL || bc.len() < 4 {
        return None;
    }
    let merge = *cfg.label_to_idx.get(&sm[1])?;
    let t_blk = *cfg.label_to_idx.get(&bc[2])?;
    let e_blk = *cfg.label_to_idx.get(&bc[3])?;
    if t_blk == e_blk || t_blk == merge || e_blk == merge {
        return None;
    }
    let (t_term, e_term) = (blocks[t_blk].insts.last()?, blocks[e_blk].insts.last()?);
    if (t_term[0] & 0xffff) != OP_BRANCH || t_term[1] != blocks[merge].label {
        return None;
    }
    if (e_term[0] & 0xffff) != OP_BRANCH || e_term[1] != blocks[merge].label {
        return None;
    }
    if cfg.preds[t_blk].len() != 1 || cfg.preds[e_blk].len() != 1 || cfg.preds[merge].len() != 2 {
        return None;
    }
    Some(Diamond { header: hi, cond: bc[1], t_blk, e_blk, merge })
}

pub(super) fn match_outer_diamond(
    blocks: &[Block],
    cfg: &Cfg,
    hi: usize,
) -> Option<(u32, usize, usize, usize, usize, usize)> {
    let b = &blocks[hi];
    let n = b.insts.len();
    if n < 2 {
        return None;
    }
    let (sm, bc) = (&b.insts[n - 2], &b.insts[n - 1]);
    if (sm[0] & 0xffff) != OP_SELECTION_MERGE || sm.len() < 3 {
        return None;
    }
    if (bc[0] & 0xffff) != OP_BRANCH_CONDITIONAL || bc.len() < 4 {
        return None;
    }
    let merge = *cfg.label_to_idx.get(&sm[1])?;
    let t_blk = *cfg.label_to_idx.get(&bc[2])?;
    let e_blk = *cfg.label_to_idx.get(&bc[3])?;
    if t_blk == e_blk
        || cfg.preds[merge].len() != 2
        || cfg.preds[t_blk].len() != 1
        || cfg.preds[e_blk].len() != 1
    {
        return None;
    }
    let (p0, p1) = (cfg.preds[merge][0], cfg.preds[merge][1]);
    let (t_exit, e_exit) = if cfg.iv.contains(t_blk, p0) && cfg.iv.contains(e_blk, p1) {
        (p0, p1)
    } else if cfg.iv.contains(t_blk, p1) && cfg.iv.contains(e_blk, p0) {
        (p1, p0)
    } else {
        return None;
    };
    Some((bc[1], t_blk, e_blk, merge, t_exit, e_exit))
}

fn is_safe_in_fused_arm(iw: &[u32], glsl_id: u32) -> bool {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    if op == OP_BRANCH {
        return true;
    }
    if o.len() >= 2 && is_pure_gvn(op, &o[2..], glsl_id) {
        return true;
    }
    op == OP_LOAD
        || op == Op::ImageSampleImplicitLod as u32
        || op == Op::ImageSampleExplicitLod as u32
        || op == Op::ImageSampleDrefImplicitLod as u32
        || op == Op::ImageSampleDrefExplicitLod as u32
        || op == Op::ImageFetch as u32
        || op == Op::ImageGather as u32
        || op == 97 // OpImageDrefGather
        || op == Op::ImageQuerySizeLod as u32
        || op == Op::ImageQueryLevels as u32
}

fn arm_is_read_only(b: &Block, meta: &ModMeta, glsl_id: u32) -> bool {
    b.insts.iter().all(|iw| {
        let (op, o) = (iw[0] & 0xffff, &iw[1..]);
        if op == OP_LOAD {
            return o.len() >= 3
                && meta.type_of.get(&o[2]).is_some_and(|&pt| meta.is_uc_ptr_ty(pt))
                && (if o.len() >= 4 { o[3] } else { 0 } & 0x1) == 0;
        }
        is_safe_in_fused_arm(iw, glsl_id)
    })
}

fn fuse_consecutive_diamonds(
    blocks: &mut [Block],
    meta: &ModMeta,
    widths: &Widths,
) -> (usize, HashSet<usize>) {
    let mut cfg_cur = build_cfg(blocks);
    let base_peak = fn_peak_dwords(widths, blocks, &cfg_cur);
    let mut fused = 0usize;
    let mut dead_blks: HashSet<usize> = HashSet::new();
    let mut hi = 0usize;

    while hi < blocks.len() {
        if dead_blks.contains(&hi) || !cfg_cur.reachable[hi] {
            hi += 1;
            continue;
        }
        let Some(d1) = match_simple_diamond(blocks, &cfg_cur, hi) else {
            hi += 1;
            continue;
        };
        if dead_blks.contains(&d1.t_blk)
            || dead_blks.contains(&d1.e_blk)
            || dead_blks.contains(&d1.merge)
        {
            hi += 1;
            continue;
        }
        let Some(d2) = match_simple_diamond(blocks, &cfg_cur, d1.merge) else {
            hi += 1;
            continue;
        };
        if d1.cond != d2.cond
            || d2.header != d1.merge
            || dead_blks.contains(&d2.t_blk)
            || dead_blks.contains(&d2.e_blk)
            || dead_blks.contains(&d2.merge)
            || !arm_is_read_only(&blocks[d1.t_blk], meta, meta.glsl_id)
            || !arm_is_read_only(&blocks[d1.e_blk], meta, meta.glsl_id)
            || !arm_is_read_only(&blocks[d2.t_blk], meta, meta.glsl_id)
            || !arm_is_read_only(&blocks[d2.e_blk], meta, meta.glsl_id)
        {
            hi += 1;
            continue;
        }

        let m1_len = blocks[d1.merge].insts.len();
        if m1_len < 2 {
            hi += 1;
            continue;
        }
        let mut phis_m1: Vec<Vec<u32>> = Vec::new();
        let mut phi_ids: HashSet<u32> = HashSet::new();
        let mut mid_pure: Vec<Vec<u32>> = Vec::new();
        let mut ok = true;
        for iw in &blocks[d1.merge].insts[..m1_len - 2] {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_PHI {
                if o.len() >= 2 {
                    phi_ids.insert(o[1]);
                    phis_m1.push(iw.clone());
                } else {
                    ok = false;
                    break;
                }
            } else if o.len() >= 2
                && is_pure_hoistable(op, &o[2..], meta.glsl_id)
                && !inst_value_operands(iw).iter().any(|id| phi_ids.contains(id))
            {
                mid_pure.push(iw.clone());
            } else {
                ok = false;
                break;
            }
        }
        let (t1_lbl, e1_lbl) = (blocks[d1.t_blk].label, blocks[d1.e_blk].label);
        let mut arm_map: HashMap<u32, (u32, u32)> = HashMap::new();
        for phi in &phis_m1 {
            if phi.len() != 7 {
                ok = false;
                break;
            }
            let (pid, v1, l1, v2, l2) = (phi[2], phi[3], phi[4], phi[5], phi[6]);
            if l1 == t1_lbl && l2 == e1_lbl {
                arm_map.insert(pid, (v1, v2));
            } else if l1 == e1_lbl && l2 == t1_lbl {
                arm_map.insert(pid, (v2, v1));
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            hi += 1;
            continue;
        }

        let old_h = blocks[d1.header].insts.clone();
        let old_t1 = blocks[d1.t_blk].insts.clone();
        let old_e1 = blocks[d1.e_blk].insts.clone();
        let old_m1 = blocks[d1.merge].insts.clone();
        let old_t2 = blocks[d2.t_blk].insts.clone();
        let old_e2 = blocks[d2.e_blk].insts.clone();
        let old_m2 = blocks[d2.merge].insts.clone();

        let bc = blocks[d1.header].insts.pop().unwrap();
        let mut sm = blocks[d1.header].insts.pop().unwrap();
        sm[1] = blocks[d2.merge].label;
        blocks[d1.header].insts.extend(mid_pure);
        blocks[d1.header].insts.push(sm);
        blocks[d1.header].insts.push(bc);

        blocks[d1.t_blk].insts.pop();
        for mut iw in blocks[d2.t_blk].insts.clone() {
            let op = iw[0] & 0xffff;
            rewrite_values(op, &mut iw[1..], |id| arm_map.get(&id).map_or(id, |p| p.0));
            blocks[d1.t_blk].insts.push(iw);
        }
        blocks[d1.e_blk].insts.pop();
        for mut iw in blocks[d2.e_blk].insts.clone() {
            let op = iw[0] & 0xffff;
            rewrite_values(op, &mut iw[1..], |id| arm_map.get(&id).map_or(id, |p| p.1));
            blocks[d1.e_blk].insts.push(iw);
        }

        let (t2_lbl, e2_lbl) = (blocks[d2.t_blk].label, blocks[d2.e_blk].label);
        for iw in &mut blocks[d2.merge].insts {
            if (iw[0] & 0xffff) == OP_PHI {
                for pair in iw[3..].as_chunks_mut::<2>().0 {
                    if pair[1] == t2_lbl {
                        pair[1] = t1_lbl;
                        if let Some(&(tv, _)) = arm_map.get(&pair[0]) {
                            pair[0] = tv;
                        }
                    } else if pair[1] == e2_lbl {
                        pair[1] = e1_lbl;
                        if let Some(&(_, ev)) = arm_map.get(&pair[0]) {
                            pair[0] = ev;
                        }
                    }
                }
            }
        }
        let mut new_m2 = phis_m1;
        new_m2.append(&mut blocks[d2.merge].insts);
        blocks[d2.merge].insts = new_m2;

        blocks[d1.merge].insts = vec![vec![(1 << 16) | (Op::Unreachable as u32)]];
        blocks[d2.t_blk].insts = vec![vec![(1 << 16) | (Op::Unreachable as u32)]];
        blocks[d2.e_blk].insts = vec![vec![(1 << 16) | (Op::Unreachable as u32)]];

        let new_cfg = build_cfg(blocks);
        if fn_peak_dwords(widths, blocks, &new_cfg) <= base_peak {
            cfg_cur = new_cfg;
            dead_blks.insert(d1.merge);
            dead_blks.insert(d2.t_blk);
            dead_blks.insert(d2.e_blk);
            fused += 1;
            continue;
        }
        blocks[d1.header].insts = old_h;
        blocks[d1.t_blk].insts = old_t1;
        blocks[d1.e_blk].insts = old_e1;
        blocks[d1.merge].insts = old_m1;
        blocks[d2.t_blk].insts = old_t2;
        blocks[d2.e_blk].insts = old_e2;
        blocks[d2.merge].insts = old_m2;
        hi += 1;
    }
    (fused, dead_blks)
}

fn hoist_both_arms(blocks: &mut [Block], meta: &ModMeta, widths: &Widths) -> usize {
    let cfg = build_cfg(blocks);
    let base_peak = fn_peak_dwords(widths, blocks, &cfg);
    let mut hoisted = 0usize;
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut saved: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    for hi in 0..blocks.len() {
        if !cfg.reachable[hi] {
            continue;
        }
        let Some(d) = match_simple_diamond(blocks, &cfg, hi) else { continue };
        let Some(t0) = blocks[d.t_blk].insts.first().cloned() else { continue };
        let Some(e0) = blocks[d.e_blk].insts.first().cloned() else { continue };
        let (top, to) = (t0[0] & 0xffff, &t0[1..]);
        let (eop, eo) = (e0[0] & 0xffff, &e0[1..]);
        if top != eop || to.len() != eo.len() || to.len() < 3 {
            continue;
        }
        if !matches!(defined_id_index(top as u16), Some(Some(1))) || to[0] != eo[0] || to[2..] != eo[2..] {
            continue;
        }
        let is_uc_load = top == OP_LOAD
            && meta.type_of.get(&to[2]).is_some_and(|&pt| meta.is_uc_ptr_ty(pt))
            && (if to.len() >= 4 { to[3] } else { 0 } & 0x1) == 0;
        if !is_uc_load && !is_pure_gvn(top, &to[2..], meta.glsl_id) {
            continue;
        }
        let (keep, drop_id) = (to[1], eo[1]);
        if meta.other_dec.contains(&keep) || meta.other_dec.contains(&drop_id) {
            continue;
        }
        saved.entry(d.header).or_insert_with(|| blocks[d.header].insts.clone());
        saved.entry(d.t_blk).or_insert_with(|| blocks[d.t_blk].insts.clone());
        saved.entry(d.e_blk).or_insert_with(|| blocks[d.e_blk].insts.clone());
        let bc = blocks[d.header].insts.pop().unwrap();
        let sm = blocks[d.header].insts.pop().unwrap();
        blocks[d.header].insts.push(t0);
        blocks[d.header].insts.push(sm);
        blocks[d.header].insts.push(bc);
        blocks[d.t_blk].insts.remove(0);
        blocks[d.e_blk].insts.remove(0);
        alias.insert(drop_id, keep);
        hoisted += 1;
    }
    if hoisted == 0 {
        return 0;
    }
    // Single peak check for the entire batch (reverts cleanly if peak grew).
    if fn_peak_dwords(widths, blocks, &cfg) > base_peak {
        for (bi, old) in saved {
            blocks[bi].insts = old;
        }
        return 0;
    }
    for b in blocks.iter_mut() {
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            rewrite_values(op, &mut iw[1..], |id| {
                let mut cur = id;
                for _ in 0..16 {
                    match alias.get(&cur) {
                        Some(&n) if n != cur => cur = n,
                        _ => break,
                    }
                }
                cur
            });
        }
    }
    hoisted
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, DescStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    let widths = Widths::of(&w, &insts);
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let funcs = find_functions(&insts);
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    let mut total = DescStats::default();

    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };
        let (f, dead_blks) = fuse_consecutive_diamonds(&mut fd.blocks, &meta, &widths);
        if f > 0 {
            let live_labels: HashSet<u32> = fd
                .blocks
                .iter()
                .enumerate()
                .filter(|(bi, _)| !dead_blks.contains(bi))
                .flat_map(|(_, b)| {
                    b.insts.iter().flat_map(|iw| {
                        let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                        match op {
                            OP_SELECTION_MERGE if !o.is_empty() => vec![o[0]],
                            OP_LOOP_MERGE if o.len() >= 2 => vec![o[0], o[1]],
                            _ => Vec::new(),
                        }
                    })
                })
                .collect();
            fd.blocks = fd
                .blocks
                .into_iter()
                .enumerate()
                .filter(|(bi, b)| !dead_blks.contains(bi) || live_labels.contains(&b.label))
                .map(|(_, b)| b)
                .collect();
        }
        let b = hoist_both_arms(&mut fd.blocks, &meta, &widths);
        let q = query::reuse_guarded_image_queries(
            &mut fd.blocks,
            &mut meta,
            &widths,
            &mut bound,
            &mut new_consts,
        );
        if f + b + q > 0 {
            total.fused += f;
            total.both_arms += b;
            total.query_reused += q;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if !total.any() {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, bound, &new_consts, &fn_out);
    (out != bytes).then_some((out, total))
}
