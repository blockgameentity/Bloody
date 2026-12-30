//! Complementary-branch fusion, common-head load-diamond hoisting, and
//! common-tail store-diamond sinking for `VICTORY_PROBES_SLIM=1`.
//!
//! Targets duplicated branch arms such as `fa264909039d99a6`
//! (`deferred_tiled:CS_ComputeDerivedLightClusters`, #1 hottest shader):
//! 1. **Complementary branch fusion**: `if (c) T; M1:[phis]; if (c) M2 else E; M2`
//!    -> `if (c) T else E; M2` (substituting `M1`'s phis in `E` with their `H1`
//!    incoming values when used only in `E`).
//! 2. **Common-head pure-read hoisting**: `if (c) { P; D; T' } else { P; D; E' }`
//!    -> `P; D; if (c) T' else E'` (deletes duplicate `typed_ld` + `OpLoad` +
//!    guarded `OpFDiv` and removes warp divergence).
//! 3. **Common-tail store sinking**: `if (c) { T'; S(vt) } else { E'; S(ve) }`
//!    -> `if (c) T' else E'; v=phi(vt,ve); S(v)` (deletes duplicate
//!    `typed_st_splat` + 90-line raw 4-dword store diamond).

use victory_spirv::enums::Decoration;
use victory_spirv::det::{HashMap, HashSet};

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_DECORATE, OP_SELECTION_MERGE, encode, find_functions,
    ops_of, to_words,
};
use super::desc::rebuild_cfg_edges;
use super::ir::{Block, FnCfg, ModInfo, OP_PHI, rebuild_module};
use super::ops::{apply_subst_to_fn, subst_uses};

#[path = "probes_slim_branch_eq.rs"]
mod eq;
#[path = "probes_slim_branch_sink.rs"]
mod sink;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BranchStats {
    pub(super) comp_fused: usize,
    pub(super) head_hoisted: usize,
    pub(super) tail_sunk: usize,
}

impl BranchStats {
    pub(super) fn any(self) -> bool {
        self.comp_fused > 0 || self.head_hoisted > 0 || self.tail_sunk > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.comp_fused += o.comp_fused;
        self.head_hoisted += o.head_hoisted;
        self.tail_sunk += o.tail_sunk;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, BranchStats)> {
    let (w, insts) = to_words(bytes)?;
    let info = ModInfo::scan(&w, &insts);
    let no_contract: HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == OP_DECORATE)
        .filter_map(|&i| {
            let o = ops_of(&w, i);
            (o.len() >= 2 && o[1] == Decoration::NoContraction as u32).then_some(o[0])
        })
        .collect();
    let mut bound = w[3];
    let fn_spans = find_functions(&insts);
    let mut replacements: std::collections::HashMap<usize, Vec<Vec<u32>>> =
        std::collections::HashMap::new();
    let mut total = BranchStats::default();

    for &(fs, fe) in &fn_spans {
        let Some(mut cfg) = FnCfg::parse(&w, &insts, fs, fe) else { continue };
        let mut st = BranchStats::default();
        if fuse_complementary(&mut cfg) {
            st.comp_fused += 1;
        }
        let mut rounds = 0;
        while rounds < 4 && hoist_common_head(&mut cfg, &no_contract, &mut bound) {
            st.head_hoisted += 1;
            rounds += 1;
        }
        let mut srounds = 0;
        while srounds < 4 && sink::sink_common_tail(&mut cfg, &no_contract, &mut bound) {
            st.tail_sunk += 1;
            srounds += 1;
        }
        if st.any() {
            total.add(st);
            let mut body = Vec::new();
            cfg.rebuild(&mut body);
            replacements.insert(fs, body);
        }
    }
    if !total.any() {
        return None;
    }
    let out = rebuild_module(&w, &insts, bound, info.const_end_idx, &[], &replacements, &fn_spans);
    Some((out, total))
}

/// Fuses `H1: if (c) T1 -> M1; M1:[phis]; if (c) M2 else E1; M2:` into `H1: if (c) T1 else E1; M2:`.
fn fuse_complementary(cfg: &mut FnCfg) -> bool {
    let mut fused = false;
    let n = cfg.blocks.len();
    for h1 in 0..n {
        if h1 >= cfg.blocks.len() {
            break;
        }
        let h1_len = cfg.blocks[h1].insts.len();
        if h1_len < 2 {
            continue;
        }
        let (sm1, bc1) = (&cfg.blocks[h1].insts[h1_len - 2], &cfg.blocks[h1].insts[h1_len - 1]);
        if (sm1[0] & 0xFFFF) != OP_SELECTION_MERGE
            || (bc1[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL
            || bc1.len() < 4
            || bc1[3] != sm1[1]
            || bc1[2] == bc1[3]
        {
            continue;
        }
        let cond = bc1[1];
        let Some(&t1) = cfg.label_to_blk.get(&bc1[2]) else { continue };
        let Some(&m1) = cfg.label_to_blk.get(&sm1[1]) else { continue };
        let m1_len = cfg.blocks[m1].insts.len();
        if m1_len < 2 {
            continue;
        }
        let (sm2, bc2) = (&cfg.blocks[m1].insts[m1_len - 2], &cfg.blocks[m1].insts[m1_len - 1]);
        if (sm2[0] & 0xFFFF) != OP_SELECTION_MERGE
            || (bc2[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL
            || bc2.len() < 4
            || bc2[1] != cond
            || bc2[2] != sm2[1]
            || bc2[3] == sm2[1]
        {
            continue;
        }
        if !cfg.blocks[m1].insts[..m1_len - 2]
            .iter()
            .all(|i| (i[0] & 0xFFFF) == OP_PHI)
        {
            continue;
        }
        let Some(&e1) = cfg.label_to_blk.get(&bc2[3]) else { continue };
        let Some(&m2) = cfg.label_to_blk.get(&sm2[1]) else { continue };
        let Some(t_sub) = eq::collect_sese(cfg, t1, m1) else { continue };
        let Some(e_sub) = eq::collect_sese(cfg, e1, m2) else { continue };
        let t_set: HashSet<usize> = t_sub.iter().copied().collect();
        let e_set: HashSet<usize> = e_sub.iter().copied().collect();
        if t_set.iter().any(|u| e_set.contains(u)) || t_set.contains(&m1) || e_set.contains(&m1) {
            continue;
        }
        let Some(t_end) = eq::unique_exit_in(cfg, &t_sub, m1) else { continue };
        if cfg.blocks[m1].preds.len() != 2
            || !cfg.blocks[m1].preds.contains(&h1)
            || !cfg.blocks[m1].preds.contains(&t_end)
            || h1 == t_end
        {
            continue;
        }
        let h1_lbl = cfg.blocks[h1].label;
        let m1_lbl = cfg.blocks[m1].label;
        let m2_lbl = cfg.blocks[m2].label;
        let t_end_lbl = cfg.blocks[t_end].label;
        if cfg.blocks.iter().enumerate().any(|(bi, blk)| {
            (bi != h1 && blk.merge.is_some_and(|(_, ml)| ml == m1_lbl))
                || (bi != m2
                    && bi != e1
                    && blk.insts.iter().any(|inst| {
                        (inst[0] & 0xFFFF) == OP_PHI
                            && inst.iter().skip(4).step_by(2).any(|&lbl| lbl == m1_lbl)
                    }))
        }) {
            continue;
        }
        // Verify every OpPhi in M1 has incoming value from H1 and is used ONLY inside `e_set`.
        let mut phi_subst: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        let mut phi_ids: HashSet<u32> = HashSet::default();
        let mut ok = true;
        for phi in &cfg.blocks[m1].insts[..m1_len - 2] {
            if phi.len() != 7 {
                ok = false;
                break;
            }
            let h1_val = if phi[4] == h1_lbl {
                phi[3]
            } else if phi[6] == h1_lbl {
                phi[5]
            } else {
                ok = false;
                break;
            };
            phi_ids.insert(phi[2]);
            phi_subst.insert(phi[2], h1_val);
        }
        if !ok {
            continue;
        }
        if !phi_ids.is_empty() {
            for (bi, blk) in cfg.blocks.iter().enumerate() {
                if e_set.contains(&bi) || bi == m1 {
                    continue;
                }
                for inst in &blk.insts {
                    let mut used = false;
                    super::ops::visit_uses(inst, |id| {
                        if phi_ids.contains(&id) {
                            used = true;
                        }
                    });
                    if used {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        // Perform fusion!
        let e1_lbl = cfg.blocks[e1].label;
        let t1_lbl = cfg.blocks[t1].label;
        cfg.blocks[h1].insts[h1_len - 2] = encode(OP_SELECTION_MERGE, &[m2_lbl, sm2[2]]);
        cfg.blocks[h1].insts[h1_len - 1] = encode(OP_BRANCH_CONDITIONAL, &[cond, t1_lbl, e1_lbl]);
        cfg.blocks[t_end].insts.last_mut().unwrap()[1] = m2_lbl;
        for &eb in &e_sub {
            for inst in &mut cfg.blocks[eb].insts {
                subst_uses(inst, &phi_subst);
            }
        }
        for inst in &mut cfg.blocks[e1].insts {
            if (inst[0] & 0xFFFF) == OP_PHI {
                let mut k = 4;
                while k < inst.len() {
                    if inst[k] == m1_lbl {
                        inst[k] = h1_lbl;
                    }
                    k += 2;
                }
            }
        }
        for inst in &mut cfg.blocks[m2].insts {
            if (inst[0] & 0xFFFF) == OP_PHI {
                let mut k = 4;
                while k < inst.len() {
                    if inst[k] == m1_lbl {
                        inst[k] = t_end_lbl;
                    }
                    k += 2;
                }
            }
        }
        cfg.blocks.remove(m1);
        rebuild_cfg_edges(cfg);
        fused = true;
    }
    fused
}

/// Hoists a matching pure-read prefix + `OpSelectionMerge` diamond from both arms
/// of `H: if (c) T else E; M:` into `H`.
fn hoist_common_head(
    cfg: &mut FnCfg,
    no_contract: &HashSet<u32>,
    bound: &mut u32,
) -> bool {
    let val_tys = eq::collect_val_types(cfg);
    let n = cfg.blocks.len();
    for h in 0..n {
        let h_len = cfg.blocks[h].insts.len();
        if h_len < 2 {
            continue;
        }
        let (sm, bc) = (&cfg.blocks[h].insts[h_len - 2], &cfg.blocks[h].insts[h_len - 1]);
        if (sm[0] & 0xFFFF) != OP_SELECTION_MERGE
            || (bc[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL
            || bc.len() < 4
            || bc[2] == sm[1]
            || bc[3] == sm[1]
            || bc[2] == bc[3]
        {
            continue;
        }
        let cond = bc[1];
        let merge_flags = sm[2];
        let m_lbl = sm[1];
        let Some(&t) = cfg.label_to_blk.get(&bc[2]) else { continue };
        let Some(&e) = cfg.label_to_blk.get(&bc[3]) else { continue };
        let Some(&m) = cfg.label_to_blk.get(&m_lbl) else { continue };
        if cfg.blocks[t].preds.len() != 1 || cfg.blocks[e].preds.len() != 1 {
            continue;
        }
        let tl = cfg.blocks[t].insts.len();
        let el = cfg.blocks[e].insts.len();
        if tl < 2 || el < 2 {
            continue;
        }
        let (t_sm, t_bc) = (&cfg.blocks[t].insts[tl - 2], &cfg.blocks[t].insts[tl - 1]);
        let (e_sm, e_bc) = (&cfg.blocks[e].insts[el - 2], &cfg.blocks[e].insts[el - 1]);
        if (t_sm[0] & 0xFFFF) != OP_SELECTION_MERGE
            || (t_bc[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL
            || (e_sm[0] & 0xFFFF) != OP_SELECTION_MERGE
            || (e_bc[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL
        {
            continue;
        }
        // Match the trailing pure straight-line prefix in `t` and `e` (tolerating
        // independent leading instructions in `e`, such as an unused-yet address add).
        let t_pre_len = tl - 2;
        let e_pre_len = el - 2;
        let common_pre = t_pre_len.min(e_pre_len);
        let (t_pre_start, e_pre_start) = (t_pre_len - common_pre, e_pre_len - common_pre);
        if t_pre_start > 0 {
            continue;
        }
        let mut id_map: HashMap<u32, u32> = HashMap::default();
        let mut ok = true;
        for (ti, ei) in cfg.blocks[t].insts[t_pre_start..t_pre_len]
            .iter()
            .zip(&cfg.blocks[e].insts[e_pre_start..e_pre_len])
        {
            if eq::is_side_effect_inst(ti)
                || !eq::match_inst_alpha(ti, ei, &mut id_map, &HashMap::default(), &val_tys, no_contract, None)
            {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Ensure any skipped leading instructions in `e` are pure and unused by the matched prefix/diamond.
        let mut e_skipped_defs: HashSet<u32> = HashSet::default();
        for ei in &cfg.blocks[e].insts[..e_pre_start] {
            if eq::is_side_effect_inst(ei) {
                ok = false;
                break;
            }
            if eq::has_result_at_2(ei) {
                e_skipped_defs.insert(ei[2]);
            }
        }
        if !ok {
            continue;
        }
        if !e_skipped_defs.is_empty() {
            for ei in &cfg.blocks[e].insts[e_pre_start..] {
                super::ops::visit_uses(ei, |id| {
                    if e_skipped_defs.contains(&id) {
                        ok = false;
                    }
                });
            }
        }
        if !ok {
            continue;
        }
        let Some(&t_join) = cfg.label_to_blk.get(&t_sm[1]) else { continue };
        let Some(&e_join) = cfg.label_to_blk.get(&e_sm[1]) else { continue };
        if t_join == m || e_join == m || t_join == e_join {
            continue;
        }
        let Some(t_sub) = eq::collect_sese(cfg, t, t_join) else { continue };
        let Some(e_sub) = eq::collect_sese(cfg, e, e_join) else { continue };
        let t_sub_set: HashSet<usize> = t_sub.iter().copied().collect();
        let e_sub_set: HashSet<usize> = e_sub.iter().copied().collect();
        if cfg.blocks[t_join].preds.is_empty()
            || cfg.blocks[e_join].preds.is_empty()
            || cfg.blocks[t_join].preds.iter().any(|p| !t_sub_set.contains(p))
            || cfg.blocks[e_join].preds.iter().any(|p| !e_sub_set.contains(p))
            || t_join >= m
            || (e_join < t_join && cfg.blocks[e_join].succs.as_slice() != [m])
        {
            continue;
        }
        if !e_skipped_defs.is_empty() {
            for &eb in &e_sub[1..] {
                for ei in &cfg.blocks[eb].insts {
                    super::ops::visit_uses(ei, |id| {
                        if e_skipped_defs.contains(&id) {
                            ok = false;
                        }
                    });
                }
            }
            if !ok {
                continue;
            }
        }
        // Match the `t`/`e` terminators + interior blocks of the diamond.
        let mut lbl_map_init: HashMap<u32, u32> = HashMap::default();
        for (&tb, &eb) in t_sub.iter().zip(&e_sub) {
            lbl_map_init.insert(cfg.blocks[eb].label, cfg.blocks[tb].label);
        }
        lbl_map_init.insert(cfg.blocks[e_join].label, cfg.blocks[t_join].label);
        let mut sub_map = id_map.clone();
        for (ti, ei) in cfg.blocks[t].insts[t_pre_len..]
            .iter()
            .zip(&cfg.blocks[e].insts[e_pre_len..])
        {
            if !eq::match_inst_alpha(ti, ei, &mut sub_map, &lbl_map_init, &val_tys, no_contract, None) {
                ok = false;
                break;
            }
        }
        if !ok || t_sub.len() != e_sub.len() {
            continue;
        }
        if t_sub.len() > 1
            && !eq::match_sub_cfg(
                cfg,
                &t_sub[1..],
                t_join,
                &e_sub[1..],
                e_join,
                false,
                &val_tys,
                no_contract,
                &mut sub_map,
                None,
            )
        {
            continue;
        }
        // Match leading `OpPhi`s of `t_join` and `e_join`.
        let t_phi_end = cfg.blocks[t_join]
            .insts
            .iter()
            .take_while(|i| (i[0] & 0xFFFF) == OP_PHI)
            .count();
        let e_phi_end = cfg.blocks[e_join]
            .insts
            .iter()
            .take_while(|i| (i[0] & 0xFFFF) == OP_PHI)
            .count();
        if t_phi_end != e_phi_end {
            continue;
        }
        for (tp, ep) in cfg.blocks[t_join].insts[..t_phi_end]
            .iter()
            .zip(&cfg.blocks[e_join].insts[..e_phi_end])
        {
            if !eq::match_inst_alpha(tp, ep, &mut sub_map, &lbl_map_init, &val_tys, no_contract, None) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Hoist! `H` jumps unconditionally to `t` (prefix + diamond -> `t_join`).
        // Any skipped leading pure instructions from `e` move to the top of `e_after`.
        let t_lbl = cfg.blocks[t].label;
        let t_join_lbl = cfg.blocks[t_join].label;
        let e_join_lbl = cfg.blocks[e_join].label;
        let t_after_lbl = *bound;
        *bound += 1;
        let e_after_lbl = *bound;
        *bound += 1;

        let e_skipped: Vec<Vec<u32>> = cfg.blocks[e].insts[..e_pre_start].to_vec();
        cfg.blocks[h].insts.truncate(h_len - 2);
        cfg.blocks[h].insts.push(encode(OP_BRANCH, &[t_lbl]));

        let t_join_rest = cfg.blocks[t_join].insts.split_off(t_phi_end);
        cfg.blocks[t_join].insts.push(encode(OP_SELECTION_MERGE, &[m_lbl, merge_flags]));
        cfg.blocks[t_join]
            .insts
            .push(encode(OP_BRANCH_CONDITIONAL, &[cond, t_after_lbl, e_after_lbl]));
        let mut e_join_rest = e_skipped;
        e_join_rest.extend(cfg.blocks[e_join].insts.split_off(e_phi_end));

        // Update every `OpPhi` in the function (including nested merges reached from
        // `t_join_rest`/`e_join_rest`, not only `m`) that named `t_join` or `e_join`.
        for blk in &mut cfg.blocks {
            for inst in &mut blk.insts {
                if (inst[0] & 0xFFFF) == OP_PHI {
                    let mut k = 4;
                    while k < inst.len() {
                        if inst[k] == t_join_lbl {
                            inst[k] = t_after_lbl;
                        } else if inst[k] == e_join_lbl {
                            inst[k] = e_after_lbl;
                        }
                        k += 2;
                    }
                }
            }
        }

        let drop_set: HashSet<usize> = e_sub.into_iter().chain(std::iter::once(e_join)).collect();
        let mut new_blocks = Vec::with_capacity(cfg.blocks.len() + 2);
        for (i, blk) in cfg.blocks.drain(..).enumerate() {
            if drop_set.contains(&i) {
                continue;
            }
            new_blocks.push(blk);
            if i == t_join {
                new_blocks.push(Block {
                    label: t_after_lbl,
                    insts: t_join_rest.clone(),
                    succs: Vec::new(),
                    preds: Vec::new(),
                    merge: None,
                });
                new_blocks.push(Block {
                    label: e_after_lbl,
                    insts: e_join_rest.clone(),
                    succs: Vec::new(),
                    preds: Vec::new(),
                    merge: None,
                });
            }
        }
        cfg.blocks = new_blocks;
        let subst: std::collections::HashMap<u32, u32> =
            sub_map.into_iter().filter(|&(k, v)| k != v).collect();
        apply_subst_to_fn(cfg, &subst);
        rebuild_cfg_edges(cfg);
        return true;
    }
    false
}
