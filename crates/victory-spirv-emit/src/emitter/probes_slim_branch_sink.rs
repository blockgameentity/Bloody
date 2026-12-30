//! Common-tail store-diamond sinking for [`super::branch`] (`probes_slim_branch.rs`).

use victory_spirv::det::{HashMap, HashSet};

use super::super::super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, encode};
use super::super::desc::rebuild_cfg_edges;
use super::eq;
use super::super::ir::{Block, FnCfg, OP_PHI};
use super::super::ops::subst_uses;

/// Sinks a matching `OpSelectionMerge` tail diamond (e.g. `typed_st_splat` +
/// raw store fallback) from both arms of `H: if (c) T else E; M:` into a new
/// merge block, merging up to `MAX_TAIL_PARAMS` differing leaf operands via `OpPhi`.
pub(super) fn sink_common_tail(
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
        {
            continue;
        }
        let m_lbl = sm[1];
        let Some(&m) = cfg.label_to_blk.get(&m_lbl) else { continue };
        if cfg.blocks[m].preds.len() != 2
            || cfg.blocks[m].insts.iter().any(|i| (i[0] & 0xFFFF) == OP_PHI)
        {
            continue;
        }
        let Some(&t) = cfg.label_to_blk.get(&bc[2]) else { continue };
        let Some(&e) = cfg.label_to_blk.get(&bc[3]) else { continue };
        let Some(t_arm) = eq::collect_sese(cfg, t, m) else { continue };
        let Some(e_arm) = eq::collect_sese(cfg, e, m) else { continue };
        let Some(t_end) = eq::unique_exit_in(cfg, &t_arm, m) else { continue };
        let Some(e_end) = eq::unique_exit_in(cfg, &e_arm, m) else { continue };
        if t_end == e_end
            || cfg.blocks[t_end].insts.len() != 1
            || cfg.blocks[e_end].insts.len() != 1
        {
            continue;
        }
        let t_tail_hdr = t_arm.iter().copied().find(|&u| {
            cfg.blocks[u].merge == Some((OP_SELECTION_MERGE, cfg.blocks[t_end].label))
        });
        let e_tail_hdr = e_arm.iter().copied().find(|&u| {
            cfg.blocks[u].merge == Some((OP_SELECTION_MERGE, cfg.blocks[e_end].label))
        });
        let (Some(th), Some(eh)) = (t_tail_hdr, e_tail_hdr) else { continue };
        if th == h || eh == h || th == eh {
            continue;
        }
        let Some(t_tail) = eq::collect_sese(cfg, th, t_end) else { continue };
        let Some(e_tail) = eq::collect_sese(cfg, eh, e_end) else { continue };
        if t_tail.len() != e_tail.len() {
            continue;
        }
        let th_len = cfg.blocks[th].insts.len();
        let eh_len = cfg.blocks[eh].insts.len();
        if th_len < 2 || eh_len < 2 {
            continue;
        }
        let mut id_map: HashMap<u32, u32> = HashMap::default();
        let mut diff_params: Vec<(u32, u32, u32)> = Vec::new();
        let t_setup_max = cfg.blocks[th].insts[..th_len - 2]
            .iter()
            .rev()
            .take_while(|i| (i[0] & 0xFFFF) != OP_PHI && !eq::is_side_effect_inst(i))
            .count();
        let e_setup_max = cfg.blocks[eh].insts[..eh_len - 2]
            .iter()
            .rev()
            .take_while(|i| (i[0] & 0xFFFF) != OP_PHI && !eq::is_side_effect_inst(i))
            .count();
        let setup_k = t_setup_max.min(e_setup_max);
        let t_setup_start = th_len - 2 - setup_k;
        let e_setup_start = eh_len - 2 - setup_k;
        let mut matched_prefix = 0usize;
        for (ti, ei) in cfg.blocks[th].insts[t_setup_start..th_len - 2]
            .iter()
            .zip(&cfg.blocks[eh].insts[e_setup_start..eh_len - 2])
        {
            if eq::match_inst_alpha(
                ti,
                ei,
                &mut id_map,
                &HashMap::default(),
                &val_tys,
                no_contract,
                Some(&mut diff_params),
            ) {
                matched_prefix += 1;
            } else {
                break;
            }
        }
        let (t_cut, e_cut) = if matched_prefix == setup_k {
            (t_setup_start, e_setup_start)
        } else {
            id_map.clear();
            diff_params.clear();
            (th_len - 2, eh_len - 2)
        };
        let mut lbl_map: HashMap<u32, u32> = HashMap::default();
        for (&tb, &eb) in t_tail.iter().zip(&e_tail) {
            lbl_map.insert(cfg.blocks[eb].label, cfg.blocks[tb].label);
        }
        lbl_map.insert(cfg.blocks[e_end].label, cfg.blocks[t_end].label);
        let mut ok = true;
        for (ti, ei) in cfg.blocks[th].insts[th_len - 2..]
            .iter()
            .zip(&cfg.blocks[eh].insts[eh_len - 2..])
        {
            if !eq::match_inst_alpha(
                ti,
                ei,
                &mut id_map,
                &lbl_map,
                &val_tys,
                no_contract,
                Some(&mut diff_params),
            ) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        if t_tail.len() > 1
            && !eq::match_sub_cfg(
                cfg,
                &t_tail[1..],
                t_end,
                &e_tail[1..],
                e_end,
                true,
                &val_tys,
                no_contract,
                &mut id_map,
                Some(&mut diff_params),
            )
        {
            continue;
        }
        let mut sunk_defs: HashSet<u32> = HashSet::default();
        for inst in &cfg.blocks[th].insts[t_cut..] {
            if eq::has_result_at_2(inst) {
                sunk_defs.insert(inst[2]);
            }
        }
        for &tb in &t_tail[1..] {
            for inst in &cfg.blocks[tb].insts {
                if eq::has_result_at_2(inst) {
                    sunk_defs.insert(inst[2]);
                }
            }
        }
        let t_tail_set: HashSet<usize> = t_tail.iter().copied().collect();
        let e_tail_set: HashSet<usize> = e_tail.iter().copied().collect();
        let mut e_sunk_defs: HashSet<u32> = HashSet::default();
        for inst in &cfg.blocks[eh].insts[e_cut..] {
            if eq::has_result_at_2(inst) {
                e_sunk_defs.insert(inst[2]);
            }
        }
        for &eb in &e_tail[1..] {
            for inst in &cfg.blocks[eb].insts {
                if eq::has_result_at_2(inst) {
                    e_sunk_defs.insert(inst[2]);
                }
            }
        }
        let mut outside_uses = 0usize;
        for (bi, blk) in cfg.blocks.iter().enumerate() {
            let t_start =
                if bi == th { t_cut } else if t_tail_set.contains(&bi) { 0 } else { usize::MAX };
            let e_start =
                if bi == eh { e_cut } else if e_tail_set.contains(&bi) { 0 } else { usize::MAX };
            for (ii, inst) in blk.insts.iter().enumerate() {
                let out_t = t_start == usize::MAX || ii < t_start;
                let out_e = e_start == usize::MAX || ii < e_start;
                if out_t || out_e {
                    super::super::ops::visit_uses(inst, |id| {
                        if (out_t && sunk_defs.contains(&id))
                            || (out_e && e_sunk_defs.contains(&id))
                        {
                            outside_uses += 1;
                        }
                    });
                }
            }
        }
        if outside_uses > 0
            || diff_params.iter().any(|&(tv, ev, _)| {
                sunk_defs.contains(&tv) || e_sunk_defs.contains(&ev) || id_map.contains_key(&ev)
            })
        {
            continue;
        }
        let new_merge_lbl = *bound;
        *bound += 1;
        let th_lbl = cfg.blocks[th].label;
        let eh_lbl = cfg.blocks[eh].label;
        let mut phi_insts = Vec::with_capacity(diff_params.len());
        let mut param_subst: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::new();
        for (tv, ev, ty) in diff_params {
            let pid = *bound;
            *bound += 1;
            phi_insts.push(encode(OP_PHI, &[ty, pid, tv, th_lbl, ev, eh_lbl]));
            param_subst.insert(tv, pid);
        }
        let mut sunk_head = cfg.blocks[th].insts.split_off(t_cut);
        cfg.blocks[th].insts.push(encode(OP_BRANCH, &[new_merge_lbl]));
        cfg.blocks[eh].insts.truncate(e_cut);
        cfg.blocks[eh].insts.push(encode(OP_BRANCH, &[new_merge_lbl]));
        for inst in &mut sunk_head {
            subst_uses(inst, &param_subst);
        }
        phi_insts.extend(sunk_head);
        let mut new_tail_blocks = Vec::with_capacity(t_tail.len() + 2);
        new_tail_blocks.push(Block {
            label: new_merge_lbl,
            insts: phi_insts,
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        for &tb in &t_tail[1..] {
            let mut insts = cfg.blocks[tb].insts.clone();
            for inst in &mut insts {
                if (inst[0] & 0xFFFF) == OP_PHI {
                    let mut k = 4;
                    while k < inst.len() {
                        if inst[k] == th_lbl {
                            inst[k] = new_merge_lbl;
                        }
                        k += 2;
                    }
                }
                subst_uses(inst, &param_subst);
            }
            new_tail_blocks.push(Block {
                label: cfg.blocks[tb].label,
                insts,
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
        }
        new_tail_blocks.push(Block {
            label: cfg.blocks[t_end].label,
            insts: vec![encode(OP_BRANCH, &[m_lbl])],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        cfg.blocks[h].insts[h_len - 2][1] = new_merge_lbl;
        let drop_set: HashSet<usize> = t_tail[1..]
            .iter()
            .copied()
            .chain(e_tail[1..].iter().copied())
            .chain([t_end, e_end])
            .collect();
        let mut new_blocks = Vec::with_capacity(cfg.blocks.len() + 2);
        for (i, blk) in cfg.blocks.drain(..).enumerate() {
            if drop_set.contains(&i) {
                continue;
            }
            if i == m {
                new_blocks.append(&mut new_tail_blocks);
            }
            new_blocks.push(blk);
        }
        cfg.blocks = new_blocks;
        rebuild_cfg_edges(cfg);
        return true;
    }
    false
}
