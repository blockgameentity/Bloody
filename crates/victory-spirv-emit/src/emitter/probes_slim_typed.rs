//! Splat `typed_st(base, off, len, fmt, v, v, v, v)` fast-path specialization for
//! `VICTORY_PROBES_SLIM=1`.
//!
//! In `eed314ce` (`CS_Primary_GatherCopy`, 1.93 ms/f) 9/9 `typed_st` calls pass
//! four identical components `(v, v, v, v)`, and in `c5860430` 2/2 do. For
//! uniform-width 8-bit (`width_code == 0 && num_fmt != 0`) and 16-bit
//! (`width_code == 1`) formats, every component encodes to the exact same
//! scalar `%e`, so a single `typed_enc` call replicated across `ncomp = 1..=4`
//! is 100% bit-exact and skips 3 redundant `OpSwitch` encoder calls.

use std::collections::HashMap;

use victory_spirv::ops::Op;

use super::super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, encode};
use super::ir::{Block, FnCfg, ModInfo, OP_FUNCTION_CALL};
use super::ops::{apply_subst_to_fn, subst_uses};

pub(super) fn specialize_typed_st_splat(
    cfg: &mut FnCfg,
    info: &mut ModInfo,
    typed_enc_id: u32,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> Option<usize> {
    let mut params = Vec::new();
    for h in &cfg.header {
        if (h[0] & 0xFFFF) == Op::FunctionParameter as u32 && h.len() >= 3 {
            params.push((h[1], h[2]));
        }
    }
    if params.len() != 8 {
        return None;
    }
    let (fmt_id, v0, v1, v2, v3) = (params[3].1, params[4].1, params[5].1, params[6].1, params[7].1);

    let mut call_site = None;
    for (b, blk) in cfg.blocks.iter().enumerate() {
        for (p, inst) in blk.insts.iter().enumerate() {
            if (inst[0] & 0xFFFF) == OP_FUNCTION_CALL
                && inst.len() == 9
                && inst[3] == typed_enc_id
                && inst[4] == fmt_id
                && inst[5] == v0
                && inst[6] == v0
            {
                call_site = Some((b, p, inst[1], inst[7], inst[8]));
                break;
            }
        }
        if call_site.is_some() {
            break;
        }
    }
    let (call_b, call_pos, v4u_ty, c_zero, null_v4) = call_site?;
    let merge_pos = cfg.blocks[call_b]
        .insts
        .iter()
        .enumerate()
        .skip(call_pos + 1)
        .find(|(_, i)| (i[0] & 0xFFFF) == OP_SELECTION_MERGE)
        .map(|(p, _)| p)?;
    let orig_merge_lbl = cfg.blocks[call_b].insts[merge_pos][1];
    let orig_merge_idx = *cfg.label_to_blk.get(&orig_merge_lbl)?;
    let first_phi_idx = cfg.blocks[orig_merge_idx]
        .insts
        .iter()
        .position(|i| (i[0] & 0xFFFF) == Op::Phi as u32 && i[1] == v4u_ty)?;
    let orig_phi_id = cfg.blocks[orig_merge_idx].insts[first_phi_idx][2];
    let orig_call_id = cfg.blocks[call_b].insts[call_pos][2];

    // Bail if `orig_merge_idx` does anything other than straight-line extract + branch.
    let mut orig_merge_phis = Vec::new();
    let mut merge_tail = Vec::new();
    for inst in &cfg.blocks[orig_merge_idx].insts {
        if (inst[0] & 0xFFFF) == Op::Phi as u32 {
            orig_merge_phis.push(inst.clone());
        } else {
            merge_tail.push(inst.clone());
        }
    }
    if merge_tail.last().is_none_or(|i| (i[0] & 0xFFFF) != OP_BRANCH) {
        return None;
    }

    let bool_ty = info.bool_ty;
    let u32_ty = info.u32_ty;
    let c0 = info.get_or_add_u32_const(u32_ty, 0, bound, extra_consts);
    let c1 = info.get_or_add_u32_const(u32_ty, 1, bound, extra_consts);
    let c2 = info.get_or_add_u32_const(u32_ty, 2, bound, extra_consts);
    let c3 = info.get_or_add_u32_const(u32_ty, 3, bound, extra_consts);
    let c4 = info.get_or_add_u32_const(u32_ty, 4, bound, extra_consts);
    let c_ff = info.get_or_add_u32_const(u32_ty, 0xFF, bound, extra_consts);
    let c_ffff = info.get_or_add_u32_const(u32_ty, 0xFFFF, bound, extra_consts);
    let c_m8_3 = info.get_or_add_u32_const(u32_ty, 0x00FF_FFFF, bound, extra_consts);
    let c_all = info.get_or_add_u32_const(u32_ty, 0xFFFF_FFFF, bound, extra_consts);
    let c_rep8_2 = info.get_or_add_u32_const(u32_ty, 0x0000_0101, bound, extra_consts);
    let c_rep8_3 = info.get_or_add_u32_const(u32_ty, 0x0001_0101, bound, extra_consts);
    let c_rep8_4 = info.get_or_add_u32_const(u32_ty, 0x0101_0101, bound, extra_consts);
    let c_rep16_2 = info.get_or_add_u32_const(u32_ty, 0x0001_0001, bound, extra_consts);
    let mut fresh = || {
        let id = *bound;
        *bound += 1;
        id
    };

    let enc_one_id = fresh();
    let (eq01, eq02, eq03, eq12, all_eq) = (fresh(), fresh(), fresh(), fresh(), fresh());
    let (wc, nf, wc0, wc1, nf_nz, wc0_ok, fmt_ok, is_splat) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (lbl_splat, lbl_normal, lbl_join) = (fresh(), fresh(), fresh());

    let mut pre = cfg.blocks[call_b].insts[..call_pos].to_vec();
    let rest = cfg.blocks[call_b].insts[call_pos..].to_vec();
    pre.push(encode(
        OP_FUNCTION_CALL,
        &[v4u_ty, enc_one_id, typed_enc_id, fmt_id, v0, v0, c_zero, null_v4],
    ));
    pre.push(encode(Op::IEqual as u32, &[bool_ty, eq01, v0, v1]));
    pre.push(encode(Op::IEqual as u32, &[bool_ty, eq02, v0, v2]));
    pre.push(encode(Op::IEqual as u32, &[bool_ty, eq03, v0, v3]));
    pre.push(encode(Op::LogicalAnd as u32, &[bool_ty, eq12, eq01, eq02]));
    pre.push(encode(Op::LogicalAnd as u32, &[bool_ty, all_eq, eq12, eq03]));
    pre.push(encode(Op::BitFieldUExtract as u32, &[u32_ty, wc, fmt_id, c2, c2]));
    pre.push(encode(Op::BitFieldUExtract as u32, &[u32_ty, nf, fmt_id, c4, c3]));
    pre.push(encode(Op::IEqual as u32, &[bool_ty, wc0, wc, c0]));
    pre.push(encode(Op::IEqual as u32, &[bool_ty, wc1, wc, c1]));
    pre.push(encode(Op::INotEqual as u32, &[bool_ty, nf_nz, nf, c0]));
    pre.push(encode(Op::LogicalAnd as u32, &[bool_ty, wc0_ok, wc0, nf_nz]));
    pre.push(encode(Op::LogicalOr as u32, &[bool_ty, fmt_ok, wc0_ok, wc1]));
    pre.push(encode(Op::LogicalAnd as u32, &[bool_ty, is_splat, all_eq, fmt_ok]));
    pre.push(encode(OP_SELECTION_MERGE, &[lbl_join, 0]));
    pre.push(encode(OP_BRANCH_CONDITIONAL, &[is_splat, lbl_splat, lbl_normal]));

    let (e0, ncomp_m1, ge2, ge3, ge4) = (fresh(), fresh(), fresh(), fresh(), fresh());
    let (m8_2, m8_3, m8, r8_2, r8_3, r8, w8) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (w16_pair, w16_lo, m16_lo, w16_hi, w16_hi_g, m16_hi_2, m16_hi) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (w0_out, m0_out, w1_out, m1_out, splat_vec) =
        (fresh(), fresh(), fresh(), fresh(), fresh());
    let splat_insts = vec![
        encode(Op::CompositeExtract as u32, &[u32_ty, e0, enc_one_id, 0]),
        encode(Op::BitwiseAnd as u32, &[u32_ty, ncomp_m1, fmt_id, c3]),
        encode(Op::UGreaterThanEqual as u32, &[bool_ty, ge2, ncomp_m1, c1]),
        encode(Op::UGreaterThanEqual as u32, &[bool_ty, ge3, ncomp_m1, c2]),
        encode(Op::UGreaterThanEqual as u32, &[bool_ty, ge4, ncomp_m1, c3]),
        encode(Op::Select as u32, &[u32_ty, m8_2, ge2, c_ffff, c_ff]),
        encode(Op::Select as u32, &[u32_ty, m8_3, ge3, c_m8_3, m8_2]),
        encode(Op::Select as u32, &[u32_ty, m8, ge4, c_all, m8_3]),
        encode(Op::Select as u32, &[u32_ty, r8_2, ge2, c_rep8_2, c1]),
        encode(Op::Select as u32, &[u32_ty, r8_3, ge3, c_rep8_3, r8_2]),
        encode(Op::Select as u32, &[u32_ty, r8, ge4, c_rep8_4, r8_3]),
        encode(Op::IMul as u32, &[u32_ty, w8, e0, r8]),
        encode(Op::IMul as u32, &[u32_ty, w16_pair, e0, c_rep16_2]),
        encode(Op::Select as u32, &[u32_ty, w16_lo, ge2, w16_pair, e0]),
        encode(Op::Select as u32, &[u32_ty, m16_lo, ge2, c_all, c_ffff]),
        encode(Op::Select as u32, &[u32_ty, w16_hi, ge4, w16_pair, e0]),
        encode(Op::Select as u32, &[u32_ty, w16_hi_g, ge3, w16_hi, c0]),
        encode(Op::Select as u32, &[u32_ty, m16_hi_2, ge4, c_all, c_ffff]),
        encode(Op::Select as u32, &[u32_ty, m16_hi, ge3, m16_hi_2, c0]),
        encode(Op::Select as u32, &[u32_ty, w0_out, wc0, w8, w16_lo]),
        encode(Op::Select as u32, &[u32_ty, m0_out, wc0, m8, m16_lo]),
        encode(Op::Select as u32, &[u32_ty, w1_out, wc0, c0, w16_hi_g]),
        encode(Op::Select as u32, &[u32_ty, m1_out, wc0, c0, m16_hi]),
        encode(
            Op::CompositeConstruct as u32,
            &[v4u_ty, splat_vec, w0_out, m0_out, w1_out, m1_out],
        ),
        encode(OP_BRANCH, &[lbl_join]),
    ];

    let norm_subst = HashMap::from([(orig_call_id, enc_one_id)]);
    let mut normal_insts = Vec::with_capacity(rest.len());
    for mut inst in rest.into_iter().skip(1) {
        subst_uses(&mut inst, &norm_subst);
        normal_insts.push(inst);
    }

    let old_call_lbl = cfg.blocks[call_b].label;
    for inst in &mut orig_merge_phis {
        let mut k = 4;
        while k < inst.len() {
            if inst[k] == old_call_lbl {
                inst[k] = lbl_normal;
            }
            if inst[k - 1] == orig_call_id {
                inst[k - 1] = enc_one_id;
            }
            k += 2;
        }
    }
    orig_merge_phis.push(encode(OP_BRANCH, &[lbl_join]));
    cfg.blocks[orig_merge_idx].insts = orig_merge_phis;

    let join_succ_lbl = merge_tail.last()?[1];
    let join_succ_idx = *cfg.label_to_blk.get(&join_succ_lbl)?;
    for inst in &mut cfg.blocks[join_succ_idx].insts {
        if (inst[0] & 0xFFFF) == Op::Phi as u32 {
            let mut k = 4;
            while k < inst.len() {
                if inst[k] == orig_merge_lbl {
                    inst[k] = lbl_join;
                }
                k += 2;
            }
        }
    }
    let join_phi = fresh();
    let phi_subst = HashMap::from([(orig_phi_id, join_phi)]);
    for inst in &mut merge_tail {
        subst_uses(inst, &phi_subst);
    }
    let mut join_insts = Vec::with_capacity(merge_tail.len() + 1);
    join_insts.push(encode(
        Op::Phi as u32,
        &[v4u_ty, join_phi, splat_vec, lbl_splat, orig_phi_id, orig_merge_lbl],
    ));
    join_insts.extend(merge_tail);

    cfg.blocks[call_b].insts = pre;
    let mut new_blocks = Vec::with_capacity(cfg.blocks.len() + 3);
    for (idx, blk) in cfg.blocks.drain(..).enumerate() {
        new_blocks.push(blk);
        if idx == call_b {
            new_blocks.push(Block {
                label: lbl_splat,
                insts: splat_insts.clone(),
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
            new_blocks.push(Block {
                label: lbl_normal,
                insts: normal_insts.clone(),
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
        } else if idx == orig_merge_idx {
            new_blocks.push(Block {
                label: lbl_join,
                insts: join_insts.clone(),
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
        }
    }
    cfg.blocks = new_blocks;
    apply_subst_to_fn(cfg, &norm_subst);
    Some(1)
}

/// Splits an `OpImageWrite`-only tail (guarded by `outer_cond` and choosing
/// between `ac_a` / `ac_b` via `inner_cond`) into two straight branches:
/// `if (outer_cond) { if (inner_cond) { load ac_a; writes_a } else { load ac_b; writes_b } }`.
/// Eliminates all duplicate `UniformConstant` image descriptor loads AND all
/// duplicate `outer_cond` / `inner_cond` branches with zero opaque `OpPhi`!
#[allow(clippy::too_many_arguments)]
pub(super) fn hoist_inner_img_loads(
    cfg: &mut FnCfg,
    info: &ModInfo,
    first_b: usize,
    mut first_prefix: Vec<Vec<u32>>,
    orig_then_lbl: u32,
    ret_idx: usize,
    reach_end: &[usize],
    outer_cond: u32,
    inner_cond: u32,
    ac_a: u32,
    ac_b: u32,
    bound: &mut u32,
) -> Option<usize> {
    use super::ir::{OP_IMAGE_WRITE, OP_LOAD};
    use std::collections::HashSet;

    let reach_set: HashSet<usize> = reach_end.iter().copied().collect();
    // Collect `ty_a`, `ty_b` from the first `orig_then_lbl` diamond.
    let orig_then_idx = *cfg.label_to_blk.get(&orig_then_lbl)?;
    let it = cfg.blocks[orig_then_idx].insts.last()?;
    if (it[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL || it[1] != inner_cond {
        return None;
    }
    let ty_a = cfg.blocks[*cfg.label_to_blk.get(&it[2])?].insts[0][1];
    let ty_b = cfg.blocks[*cfg.label_to_blk.get(&it[3])?].insts[0][1];
    if !info.opaque_tys.contains(&ty_a) || !info.opaque_tys.contains(&ty_b) {
        return None;
    }

    // Collect every block in `reach_end` excluding `first_b` and `ret_idx` in strict RPO order
    // so every dominator is emitted before the blocks it dominates in SPIR-V binary order.
    let sub_set: HashSet<usize> = reach_end
        .iter()
        .copied()
        .filter(|&u| u != first_b && u != ret_idx)
        .collect();
    let sub_blocks: Vec<usize> = cfg.rpo.iter().copied().filter(|u| sub_set.contains(u)).collect();
    if sub_blocks.len() != sub_set.len() || sub_blocks.len() > 80 {
        return None;
    }
    let sub_lbls: HashSet<u32> = sub_blocks.iter().map(|&u| cfg.blocks[u].label).collect();
    for (i, blk) in cfg.blocks.iter().enumerate() {
        if i == first_b || sub_set.contains(&i) {
            continue;
        }
        for inst in &blk.insts {
            if (matches!(
                inst[0] & 0xFFFF,
                OP_SELECTION_MERGE | OP_BRANCH | OP_BRANCH_CONDITIONAL
            ) || (inst[0] & 0xFFFF) == Op::LoopMerge as u32
                || (inst[0] & 0xFFFF) == Op::Switch as u32)
                && inst[1..].iter().any(|w| sub_lbls.contains(w))
            {
                return None;
            }
        }
    }
    // Check that every `OpLoad` in `sub_blocks` is strictly `ac_a` or `ac_b`, and
    // count how many image-write diamonds match `(outer_cond, inner_cond, ac_a, ac_b)`.
    let mut inner_headers: HashMap<usize, (usize, usize, usize)> = HashMap::new();
    let mut outer_headers: HashMap<usize, usize> = HashMap::new();
    let mut total_loads = 0usize;
    for &u in &sub_blocks {
        let blk = &cfg.blocks[u];
        let len = blk.insts.len();
        if len >= 2
            && (blk.insts[len - 2][0] & 0xFFFF) == OP_SELECTION_MERGE
            && (blk.insts[len - 1][0] & 0xFFFF) == OP_BRANCH_CONDITIONAL
        {
            let cond = blk.insts[len - 1][1];
            let t_lbl = blk.insts[len - 1][2];
            if cond == outer_cond {
                outer_headers.insert(u, *cfg.label_to_blk.get(&t_lbl)?);
            } else if cond == inner_cond {
                let ti = *cfg.label_to_blk.get(&t_lbl)?;
                let fi = *cfg.label_to_blk.get(&blk.insts[len - 1][3])?;
                let mi = *cfg.label_to_blk.get(&blk.insts[len - 2][1])?;
                if cfg.blocks[ti].insts.len() != 3
                    || cfg.blocks[fi].insts.len() != 3
                    || (cfg.blocks[ti].insts[0][0] & 0xFFFF) != OP_LOAD
                    || cfg.blocks[ti].insts[0][3] != ac_a
                    || (cfg.blocks[ti].insts[1][0] & 0xFFFF) != OP_IMAGE_WRITE
                    || (cfg.blocks[fi].insts[0][0] & 0xFFFF) != OP_LOAD
                    || cfg.blocks[fi].insts[0][3] != ac_b
                    || (cfg.blocks[fi].insts[1][0] & 0xFFFF) != OP_IMAGE_WRITE
                {
                    return None;
                }
                inner_headers.insert(u, (ti, fi, mi));
            }
        }
        for inst in &blk.insts {
            if (inst[0] & 0xFFFF) == OP_LOAD {
                if inst.len() != 4 || (inst[3] != ac_a && inst[3] != ac_b) {
                    return None;
                }
                total_loads += 1;
            }
        }
    }
    if total_loads < 6 || inner_headers.len() < 3 {
        return None;
    }

    // Build two clean copies of `sub_blocks`:
    //   side=0 (`then_u`): loads `img_a = OpLoad %ty_a %ac_a` once, keeps only `ti` writes!
    //   side=1 (`then_f`): loads `img_b = OpLoad %ty_b %ac_b` once, keeps only `fi` writes!
    let mut fresh = || {
        let id = *bound;
        *bound += 1;
        id
    };
    let enter_lbl = fresh();
    let then_u_lbl = fresh();
    let then_f_lbl = fresh();
    let inner_merge_lbl = fresh();
    let outer_merge_lbl = fresh();
    let img_a_id = fresh();
    let img_b_id = fresh();
    let ret_lbl = cfg.blocks[ret_idx].label;

    let build_side = |side: usize,
                      img_id: u32,
                      fresh: &mut dyn FnMut() -> u32|
     -> Option<Vec<Block>> {
        let mut lbl_map: HashMap<u32, u32> = HashMap::new();
        let mut id_map: HashMap<u32, u32> = HashMap::new();
        let side_ret_lbl = fresh();
        // Skip dead branch blocks from the other side.
        let mut skip: HashSet<usize> = HashSet::new();
        for &(ti, fi, _) in inner_headers.values() {
            skip.insert(if side == 0 { fi } else { ti });
        }
        for &u in &sub_blocks {
            if !skip.contains(&u) {
                lbl_map.insert(cfg.blocks[u].label, fresh());
            }
        }
        lbl_map.insert(ret_lbl, side_ret_lbl);
        // Reserve fresh result IDs for every instruction defined inside `sub_blocks`.
        for &u in &sub_blocks {
            if skip.contains(&u) {
                continue;
            }
            for inst in &cfg.blocks[u].insts {
                let op = inst[0] & 0xFFFF;
                if op != OP_LOAD && op != OP_IMAGE_WRITE && op != OP_BRANCH
                    && op != OP_BRANCH_CONDITIONAL && op != OP_SELECTION_MERGE
                    && inst.len() >= 3
                {
                    id_map.insert(inst[2], fresh());
                }
            }
        }
        let mut out_blocks = Vec::new();
        for &u in &sub_blocks {
            if skip.contains(&u) {
                continue;
            }
            let blk = &cfg.blocks[u];
            let new_lbl = lbl_map[&blk.label];
            let mut new_insts = Vec::with_capacity(blk.insts.len());
            if let Some(&t_idx) = outer_headers.get(&u) {
                let len = blk.insts.len();
                for inst in &blk.insts[..len - 2] {
                    let mut c = inst.clone();
                    if let Some(&nid) = id_map.get(&c[2]) {
                        c[2] = nid;
                    }
                    subst_uses(&mut c, &id_map);
                    new_insts.push(c);
                }
                new_insts.push(encode(OP_BRANCH, &[*lbl_map.get(&cfg.blocks[t_idx].label)?]));
            } else if let Some(&(ti, fi, mi)) = inner_headers.get(&u) {
                let len = blk.insts.len();
                for inst in &blk.insts[..len - 2] {
                    let mut c = inst.clone();
                    if let Some(&nid) = id_map.get(&c[2]) {
                        c[2] = nid;
                    }
                    subst_uses(&mut c, &id_map);
                    new_insts.push(c);
                }
                let chosen = if side == 0 { ti } else { fi };
                let _ = mi;
                new_insts.push(encode(OP_BRANCH, &[*lbl_map.get(&cfg.blocks[chosen].label)?]));
            } else {
                for inst in &blk.insts {
                    let op = inst[0] & 0xFFFF;
                    if op == OP_LOAD {
                        continue; // hoisted!
                    }
                    if op == OP_IMAGE_WRITE {
                        let mut c = inst.clone();
                        c[1] = img_id;
                        subst_uses(&mut c, &id_map);
                        new_insts.push(c);
                        continue;
                    }
                    if op == OP_BRANCH {
                        new_insts.push(encode(OP_BRANCH, &[*lbl_map.get(&inst[1])?]));
                        continue;
                    }
                    if op == OP_SELECTION_MERGE {
                        new_insts.push(encode(OP_SELECTION_MERGE, &[*lbl_map.get(&inst[1])?, inst[2]]));
                        continue;
                    }
                    if op == OP_BRANCH_CONDITIONAL {
                        let mut c = inst.clone();
                        if let Some(&nc) = id_map.get(&c[1]) {
                            c[1] = nc;
                        }
                        c[2] = *lbl_map.get(&c[2])?;
                        c[3] = *lbl_map.get(&c[3])?;
                        new_insts.push(c);
                        continue;
                    }
                    let mut c = inst.clone();
                    if c.len() >= 3
                        && let Some(&nid) = id_map.get(&c[2])
                    {
                        c[2] = nid;
                    }
                    subst_uses(&mut c, &id_map);
                    new_insts.push(c);
                }
            }
            out_blocks.push(Block {
                label: new_lbl,
                insts: new_insts,
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
        }
        // Entry block for this side loads the image handle once and jumps to `orig_then_lbl`.
        let entry_target = lbl_map[&orig_then_lbl];
        let mut entry_vec = vec![Block {
            label: if side == 0 { then_u_lbl } else { then_f_lbl },
            insts: vec![
                encode(OP_LOAD, &[if side == 0 { ty_a } else { ty_b }, img_id, if side == 0 { ac_a } else { ac_b }]),
                encode(OP_BRANCH, &[entry_target]),
            ],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        }];
        entry_vec.extend(out_blocks);
        entry_vec.push(Block {
            label: lbl_map[&ret_lbl],
            insts: vec![encode(OP_BRANCH, &[inner_merge_lbl])],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        Some(entry_vec)
    };

    // Guard against any block outside `reach_set` branching into the interior of `sub_blocks`.
    for (i, blk) in cfg.blocks.iter().enumerate() {
        if !reach_set.contains(&i)
            && blk.succs.iter().any(|s| *s != first_b && *s != ret_idx && reach_set.contains(s))
        {
            return None;
        }
    }
    let mut side_a = Some(build_side(0, img_a_id, &mut fresh)?);
    let mut side_b = Some(build_side(1, img_b_id, &mut fresh)?);

    first_prefix.push(encode(OP_SELECTION_MERGE, &[outer_merge_lbl, 0]));
    first_prefix.push(encode(OP_BRANCH_CONDITIONAL, &[outer_cond, enter_lbl, outer_merge_lbl]));
    cfg.blocks[first_b].insts = first_prefix;

    let drop_set: HashSet<usize> = sub_blocks.into_iter().collect();
    let mut new_blocks = Vec::with_capacity(cfg.blocks.len() + 64);
    for (i, blk) in cfg.blocks.drain(..).enumerate() {
        if drop_set.contains(&i) {
            continue;
        }
        if i == ret_idx {
            new_blocks.push(Block {
                label: inner_merge_lbl,
                insts: vec![encode(OP_BRANCH, &[outer_merge_lbl])],
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
            new_blocks.push(Block {
                label: outer_merge_lbl,
                insts: vec![encode(OP_BRANCH, &[ret_lbl])],
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
            new_blocks.push(blk);
            continue;
        }
        new_blocks.push(blk);
        if i == first_b {
            new_blocks.push(Block {
                label: enter_lbl,
                insts: vec![
                    encode(OP_SELECTION_MERGE, &[inner_merge_lbl, 0]),
                    encode(OP_BRANCH_CONDITIONAL, &[inner_cond, then_u_lbl, then_f_lbl]),
                ],
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
            if let Some(sa) = side_a.take() {
                new_blocks.extend(sa);
            }
            if let Some(sb) = side_b.take() {
                new_blocks.extend(sb);
            }
        }
    }
    cfg.blocks = new_blocks;
    super::desc::rebuild_cfg_edges(cfg);
    Some(total_loads - 2)
}
