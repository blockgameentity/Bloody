//! Structured loop-invariant `if` unswitching for [`super::loop_opt`]:
//! finds a compact loop containing a loop-invariant `OpSelectionMerge` diamond whose
//! arms execute `UniformConstant` descriptor loads or `OpImageQuery*` ops, duplicates
//! the loop under `if (cond) { true_loop } else { false_loop }` (omitting each dead arm),
//! and commits only if peak live dwords do not exceed `global_cap`.

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::opt::defined_id_index;

use super::super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, rewrite_values,
};
use super::super::super::hoist_gate::Widths;
use super::super::ir::{
    Block, Cfg, LoopInfo, ModMeta, OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD, OP_LOAD, OP_PHI,
    OP_STORE, build_cfg, collect_local_vars, find_loops, fn_peak_dwords, inst_value_operands,
    is_cross_lane_or_barrier,
};

const MAX_UNSWITCH_BLOCKS: usize = 128;
const MAX_UNSWITCH_INSTS: usize = 1600;

pub(super) fn unswitch_one(
    blocks: &mut Vec<Block>,
    meta: &mut ModMeta,
    widths: &Widths,
    bound: &mut u32,
    global_cap: u32,
) -> Option<usize> {
    let (fn_vars, priv_vars) = collect_local_vars(blocks, meta);
    let local_vars: HashSet<u32> = fn_vars.union(&priv_vars).copied().collect();
    let cfg = build_cfg(blocks);
    let loops = find_loops(blocks, &cfg);
    let mut def_block: HashMap<u32, usize> = HashMap::default();
    for (bi, b) in blocks.iter().enumerate() {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                def_block.insert(o[1], bi);
            }
        }
    }

    for lp in &loops {
        if lp.body.len() > MAX_UNSWITCH_BLOCKS {
            continue;
        }
        let ninsts: usize = lp.body.iter().map(|&bi| blocks[bi].insts.len()).sum();
        if ninsts > MAX_UNSWITCH_INSTS {
            continue;
        }
        let has_switch = lp.body.iter().any(|&bi| {
            blocks[bi].insts.last().is_some_and(|iw| (iw[0] & 0xffff) == OP_SWITCH)
        });
        if has_switch {
            continue;
        }
        let safe = lp.body.iter().all(|&bi| {
            blocks[bi].insts.iter().all(|iw| {
                let op = iw[0] & 0xffff;
                !is_cross_lane_or_barrier(op)
                    && !(op == OP_STORE && iw.len() >= 2 && !local_vars.contains(&iw[1]))
            })
        });
        if !safe {
            continue;
        }
        let merge_ok = cfg.preds[lp.merge]
            .iter()
            .all(|&p| !cfg.reachable[p] || lp.body.contains(&p));
        if !merge_ok || cfg.preds[lp.merge].is_empty() {
            continue;
        }
        // Every OpSelectionMerge inside `lp.body` must have its merge block inside `lp.body`
        // (otherwise cloning would create a second header sharing an external merge block).
        let merges_internal = lp.body.iter().all(|&bi| {
            blocks[bi].insts.iter().all(|iw| {
                let op = iw[0] & 0xffff;
                if op == OP_SELECTION_MERGE && iw.len() >= 2 {
                    cfg.label_to_idx.get(&iw[1]).is_some_and(|m| lp.body.contains(m))
                } else {
                    true
                }
            })
        });
        if !merges_internal {
            continue;
        }
        let Some((db, dm, t_bi, f_bi, cond)) = find_inv_diamond(blocks, lp, &cfg, &def_block, meta)
        else {
            continue;
        };
        let Some((t_region, f_region)) = collect_disjoint_regions(lp, &cfg, db, t_bi, f_bi, dm)
        else {
            continue;
        };
        // Collect values defined in `lp.body` that are used outside `lp.body` (excluding
        // `lp.merge`'s own leading OpPhis). If any exist, we join `(orig, true_merge)` and
        // `(clone, false_merge)` via a new `OpPhi` in `lp.merge` — keeping every outside
        // consumer (including trampoline-merge `OpPhi`s like `30c0886e` `%34064`) valid.
        let outside_live = collect_outside_live_defs(blocks, lp, &cfg);
        // Only hoist a live-out value into `lp.merge` if it is defined in a block that
        // dominates `lp.merge` (so it is strictly defined on every exit path).
        if !outside_live.iter().all(|&(id, db)| {
            !t_region.contains(&db) && !f_region.contains(&db) && cfg.iv.contains(db, lp.merge) && id != 0
        }) {
            continue;
        }
        if !region_only_local(blocks, &t_region, dm) || !region_only_local(blocks, &f_region, dm) {
            continue;
        }

        let saved_blocks = blocks.clone();
        let saved_bound = *bound;

        let mut id_map: HashMap<u32, u32> = HashMap::default();
        for &bi in &lp.body_sorted {
            let nl = *bound;
            *bound += 1;
            id_map.insert(blocks[bi].label, nl);
            for iw in &blocks[bi].insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                    let nid = *bound;
                    *bound += 1;
                    id_map.insert(o[1], nid);
                    meta.type_of.insert(nid, o[0]);
                }
            }
        }
        let true_pre_lbl = *bound;
        *bound += 1;
        let false_pre_lbl = *bound;
        *bound += 1;
        let true_merge_lbl = *bound;
        *bound += 1;
        let false_merge_lbl = *bound;
        *bound += 1;
        let orig_merge_lbl = blocks[lp.merge].label;
        let orig_header_lbl = blocks[lp.header].label;
        let orig_pre_lbl = blocks[lp.preheader].label;
        let clone_header_lbl = id_map[&orig_header_lbl];
        let t_lbl = blocks[t_bi].label;
        let f_lbl = blocks[f_bi].label;
        let t_drop_lbls: HashSet<u32> = t_region.iter().map(|&bi| blocks[bi].label).collect();
        let f_drop_lbls: HashSet<u32> = f_region.iter().map(|&bi| blocks[bi].label).collect();
        let t_drop_cloned: HashSet<u32> = t_drop_lbls.iter().map(|l| id_map[l]).collect();

        // Build cloned false-loop blocks with `db -> f_bi` specialized (omitting dead `t_region`).
        let mut false_blocks: Vec<Block> = Vec::with_capacity(lp.body_sorted.len());
        for &bi in &lp.body_sorted {
            if t_region.contains(&bi) {
                continue;
            }
            let nl = id_map[&blocks[bi].label];
            let mut insts = Vec::with_capacity(blocks[bi].insts.len());
            for iw in &blocks[bi].insts {
                let op = iw[0] & 0xffff;
                if bi == db && op == OP_SELECTION_MERGE {
                    continue;
                }
                if bi == db && op == OP_BRANCH_CONDITIONAL {
                    insts.push(vec![(2 << 16) | OP_BRANCH, id_map[&f_lbl]]);
                    continue;
                }
                let mut c = iw.clone();
                if op == OP_PHI && c.len() >= 5 {
                    c[2] = id_map.get(&c[2]).copied().unwrap_or(c[2]);
                    for ch in c[3..].as_chunks_mut::<2>().0 {
                        if bi == lp.header && ch[1] == orig_pre_lbl {
                            ch[1] = false_pre_lbl;
                        } else {
                            ch[0] = id_map.get(&ch[0]).copied().unwrap_or(ch[0]);
                            ch[1] = id_map.get(&ch[1]).copied().unwrap_or(ch[1]);
                        }
                    }
                    insts.push(c);
                    continue;
                }
                if op == OP_LOOP_MERGE && c.len() >= 3 {
                    c[1] = false_merge_lbl;
                    c[2] = id_map.get(&c[2]).copied().unwrap_or(c[2]);
                    insts.push(c);
                    continue;
                }
                if op == OP_SELECTION_MERGE && c.len() >= 2 {
                    c[1] = id_map.get(&c[1]).copied().unwrap_or(c[1]);
                    insts.push(c);
                    continue;
                }
                if op == OP_BRANCH && c.len() >= 2 {
                    c[1] = if c[1] == orig_merge_lbl {
                        false_merge_lbl
                    } else {
                        id_map.get(&c[1]).copied().unwrap_or(c[1])
                    };
                    insts.push(c);
                    continue;
                }
                if op == OP_BRANCH_CONDITIONAL && c.len() >= 4 {
                    c[1] = id_map.get(&c[1]).copied().unwrap_or(c[1]);
                    for t in &mut c[2..4] {
                        *t = if *t == orig_merge_lbl {
                            false_merge_lbl
                        } else {
                            id_map.get(t).copied().unwrap_or(*t)
                        };
                    }
                    insts.push(c);
                    continue;
                }
                if let Some(Some(1)) = defined_id_index(op as u16)
                    && c.len() >= 3
                {
                    c[2] = id_map.get(&c[2]).copied().unwrap_or(c[2]);
                }
                rewrite_values(op, &mut c[1..], |id| id_map.get(&id).copied().unwrap_or(id));
                insts.push(c);
            }
            let mut blk = Block { label: nl, label_words: vec![(2 << 16) | 248, nl], insts };
            if bi == dm {
                collapse_diamond_phi(&mut blk, &t_drop_cloned);
            }
            false_blocks.push(blk);
        }

        // Specialize original true-loop blocks (`db -> t_bi`).
        blocks[db].insts.retain(|iw| (iw[0] & 0xffff) != OP_SELECTION_MERGE);
        if let Some(last) = blocks[db].insts.last_mut() {
            *last = vec![(2 << 16) | OP_BRANCH, t_lbl];
        }
        collapse_diamond_phi(&mut blocks[dm], &f_drop_lbls);
        for &bi in &lp.body_sorted {
            for iw in &mut blocks[bi].insts {
                let op = iw[0] & 0xffff;
                if bi == lp.header && op == OP_PHI && iw.len() >= 5 {
                    for ch in iw[3..].as_chunks_mut::<2>().0 {
                        if ch[1] == orig_pre_lbl {
                            ch[1] = true_pre_lbl;
                        }
                    }
                } else if (op == OP_LOOP_MERGE && iw.len() >= 3 && iw[1] == orig_merge_lbl)
                    || (op == OP_BRANCH && iw.len() >= 2 && iw[1] == orig_merge_lbl)
                {
                    iw[1] = true_merge_lbl;
                } else if op == OP_BRANCH_CONDITIONAL && iw.len() >= 4 {
                    for t in &mut iw[2..4] {
                        if *t == orig_merge_lbl {
                            *t = true_merge_lbl;
                        }
                    }
                }
            }
        }

        // Split `lp.merge` leading OpPhis into `true_merge` / `false_merge` and join in `lp.merge`.
        let mut true_merge_insts = Vec::new();
        let mut false_merge_insts = Vec::new();
        let mut joined_phis = Vec::new();
        let mut rest_merge_insts = Vec::new();
        for iw in std::mem::take(&mut blocks[lp.merge].insts) {
            if (iw[0] & 0xffff) == OP_PHI && iw.len() >= 5 {
                let (ty, orig_res) = (iw[1], iw[2]);
                let t_phi_id = *bound;
                *bound += 1;
                let f_phi_id = *bound;
                *bound += 1;
                meta.type_of.insert(t_phi_id, ty);
                meta.type_of.insert(f_phi_id, ty);
                let mut t_w = vec![iw[0], ty, t_phi_id];
                let mut f_w = vec![iw[0], ty, f_phi_id];
                for ch in iw[3..].as_chunks::<2>().0 {
                    t_w.push(ch[0]);
                    t_w.push(ch[1]);
                    f_w.push(id_map.get(&ch[0]).copied().unwrap_or(ch[0]));
                    f_w.push(id_map.get(&ch[1]).copied().unwrap_or(ch[1]));
                }
                true_merge_insts.push(t_w);
                false_merge_insts.push(f_w);
                joined_phis.push(vec![
                    (7 << 16) | OP_PHI,
                    ty,
                    orig_res,
                    t_phi_id,
                    true_merge_lbl,
                    f_phi_id,
                    false_merge_lbl,
                ]);
            } else {
                rest_merge_insts.push(iw);
            }
        }
        true_merge_insts.push(vec![(2 << 16) | OP_BRANCH, orig_merge_lbl]);
        false_merge_insts.push(vec![(2 << 16) | OP_BRANCH, orig_merge_lbl]);
        // Add join OpPhis in `lp.merge` for any `outside_live` values defined in `lp.body`
        // and rewrite ONLY outside uses to the new join OpPhi IDs.
        if !outside_live.is_empty() {
            let mut out_map: HashMap<u32, u32> = HashMap::default();
            for &(orig_id, _) in &outside_live {
                let Some(&ty) = meta.type_of.get(&orig_id) else {
                    continue;
                };
                let joined_id = *bound;
                *bound += 1;
                meta.type_of.insert(joined_id, ty);
                let clone_id = id_map[&orig_id];
                joined_phis.push(vec![
                    (7 << 16) | OP_PHI,
                    ty,
                    joined_id,
                    orig_id,
                    true_merge_lbl,
                    clone_id,
                    false_merge_lbl,
                ]);
                out_map.insert(orig_id, joined_id);
            }
            for (bi, b) in blocks.iter_mut().enumerate() {
                if lp.body.contains(&bi) || bi == lp.merge {
                    continue;
                }
                for iw in &mut b.insts {
                    let op = iw[0] & 0xffff;
                    rewrite_values(op, &mut iw[1..], |id| out_map.get(&id).copied().unwrap_or(id));
                }
            }
        }
        joined_phis.extend(rest_merge_insts);
        blocks[lp.merge].insts = joined_phis;

        let pre_insts = &mut blocks[lp.preheader].insts;
        pre_insts.pop();
        pre_insts.push(vec![(3 << 16) | OP_SELECTION_MERGE, orig_merge_lbl, 0]);
        pre_insts.push(vec![(4 << 16) | OP_BRANCH_CONDITIONAL, cond, true_pre_lbl, false_pre_lbl]);

        let true_pre = Block {
            label: true_pre_lbl,
            label_words: vec![(2 << 16) | 248, true_pre_lbl],
            insts: vec![vec![(2 << 16) | OP_BRANCH, orig_header_lbl]],
        };
        let false_pre = Block {
            label: false_pre_lbl,
            label_words: vec![(2 << 16) | 248, false_pre_lbl],
            insts: vec![vec![(2 << 16) | OP_BRANCH, clone_header_lbl]],
        };
        let true_merge = Block {
            label: true_merge_lbl,
            label_words: vec![(2 << 16) | 248, true_merge_lbl],
            insts: true_merge_insts,
        };
        let false_merge = Block {
            label: false_merge_lbl,
            label_words: vec![(2 << 16) | 248, false_merge_lbl],
            insts: false_merge_insts,
        };

        let mut insert_pos = lp.merge;
        blocks.insert(lp.preheader + 1, true_pre);
        if insert_pos > lp.preheader {
            insert_pos += 1;
        }
        let mut tail = Vec::with_capacity(false_blocks.len() + 3);
        tail.push(true_merge);
        tail.push(false_pre);
        tail.extend(false_blocks);
        tail.push(false_merge);
        blocks.splice(insert_pos..insert_pos, tail);
        blocks.retain(|b| !f_drop_lbls.contains(&b.label));

        let new_cfg = build_cfg(blocks);
        if fn_peak_dwords(widths, blocks, &new_cfg) <= global_cap {
            return Some(1);
        }
        *blocks = saved_blocks;
        *bound = saved_bound;
    }
    None
}

fn collect_outside_live_defs(blocks: &[Block], lp: &LoopInfo, cfg: &Cfg) -> Vec<(u32, usize)> {
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    for &bi in &lp.body {
        for iw in &blocks[bi].insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                def_blk.insert(o[1], bi);
            }
        }
    }
    let mut seen: HashSet<u32> = HashSet::default();
    let mut out: Vec<(u32, usize)> = Vec::new();
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] || lp.body.contains(&bi) {
            continue;
        }
        for iw in &b.insts {
            if bi == lp.merge && (iw[0] & 0xffff) == OP_PHI {
                continue;
            }
            for id in inst_value_operands(iw) {
                if let Some(&db) = def_blk.get(&id)
                    && seen.insert(id)
                {
                    out.push((id, db));
                }
            }
        }
    }
    out
}

fn collapse_diamond_phi(blk: &mut Block, drop_lbls: &HashSet<u32>) {
    for iw in &mut blk.insts {
        if (iw[0] & 0xffff) != OP_PHI || iw.len() < 5 {
            continue;
        }
        let pairs: Vec<(u32, u32)> = iw[3..]
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|ch| !drop_lbls.contains(&ch[1]))
            .map(|ch| (ch[0], ch[1]))
            .collect();
        if !pairs.is_empty() {
            let mut nw = vec![(((3 + pairs.len() * 2) as u32) << 16) | OP_PHI, iw[1], iw[2]];
            for (v, l) in pairs {
                nw.push(v);
                nw.push(l);
            }
            *iw = nw;
        }
    }
}

fn collect_disjoint_regions(
    lp: &LoopInfo,
    cfg: &Cfg,
    db: usize,
    t_bi: usize,
    f_bi: usize,
    dm: usize,
) -> Option<(HashSet<usize>, HashSet<usize>)> {
    let walk = |entry: usize| -> Option<HashSet<usize>> {
        if cfg.preds[entry] != [db] || !lp.body.contains(&entry) {
            return None;
        }
        let mut reg = HashSet::default();
        let mut stack = vec![entry];
        reg.insert(entry);
        while let Some(u) = stack.pop() {
            for &v in &cfg.succs[u] {
                if v == dm {
                    continue;
                }
                if !lp.body.contains(&v) || !cfg.iv.contains(entry, v) {
                    return None;
                }
                if reg.insert(v) {
                    stack.push(v);
                }
            }
        }
        Some(reg)
    };
    let t_reg = walk(t_bi)?;
    let f_reg = walk(f_bi)?;
    if !t_reg.is_disjoint(&f_reg) || t_reg.contains(&dm) || f_reg.contains(&dm) {
        return None;
    }
    // Every predecessor of any interior block must stay inside its region (or `db` for entry).
    let closed = |entry: usize, reg: &HashSet<usize>| {
        reg.iter().all(|&u| {
            cfg.preds[u]
                .iter()
                .all(|&p| !cfg.reachable[p] || (u == entry && p == db) || reg.contains(&p))
        })
    };
    if !closed(t_bi, &t_reg) || !closed(f_bi, &f_reg) {
        return None;
    }
    Some((t_reg, f_reg))
}

fn region_only_local(blocks: &[Block], region: &HashSet<usize>, dm: usize) -> bool {
    let rdefs: HashSet<u32> = region
        .iter()
        .flat_map(|&bi| blocks[bi].insts.iter())
        .filter_map(|iw| {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            (o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1)))).then(|| o[1])
        })
        .collect();
    blocks.iter().enumerate().all(|(bi, b)| {
        region.contains(&bi)
            || b.insts.iter().all(|iw| {
                (bi == dm && (iw[0] & 0xffff) == OP_PHI)
                    || inst_value_operands(iw).iter().all(|id| !rdefs.contains(id))
            })
    })
}

fn find_inv_diamond(
    blocks: &[Block],
    lp: &LoopInfo,
    cfg: &Cfg,
    def_block: &HashMap<u32, usize>,
    meta: &ModMeta,
) -> Option<(usize, usize, usize, usize, u32)> {
    for &bi in &lp.body_sorted {
        let insts = &blocks[bi].insts;
        if insts.len() < 2 {
            continue;
        }
        let sm = &insts[insts.len() - 2];
        let br = &insts[insts.len() - 1];
        if (sm[0] & 0xffff) != OP_SELECTION_MERGE || (br[0] & 0xffff) != OP_BRANCH_CONDITIONAL {
            continue;
        }
        if sm.len() < 2 || br.len() < 4 {
            continue;
        }
        let cond = br[1];
        let cond_inv = match def_block.get(&cond) {
            Some(&db) => !lp.body.contains(&db) && cfg.iv.contains(db, lp.preheader),
            None => true,
        };
        if !cond_inv {
            continue;
        }
        let (Some(&dm), Some(&t_bi), Some(&f_bi)) = (
            cfg.label_to_idx.get(&sm[1]),
            cfg.label_to_idx.get(&br[2]),
            cfg.label_to_idx.get(&br[3]),
        ) else {
            continue;
        };
        if t_bi == f_bi || t_bi == dm || f_bi == dm || !lp.body.contains(&dm) {
            continue;
        }
        let Some((t_reg, f_reg)) = collect_disjoint_regions(lp, cfg, bi, t_bi, f_bi, dm) else {
            continue;
        };
        let has_uc_or_query = t_reg.iter().chain(f_reg.iter()).any(|&arm| {
            blocks[arm].insts.iter().any(|iw| {
                let op = iw[0] & 0xffff;
                matches!(op, OP_IMAGE_QUERY_LEVELS | OP_IMAGE_QUERY_SIZE_LOD)
                    || (op == OP_LOAD
                        && iw.len() >= 4
                        && meta.is_uc_ptr_ty(meta.type_of.get(&iw[3]).copied().unwrap_or(0)))
            })
        });
        if has_uc_or_query {
            return Some((bi, dm, t_bi, f_bi, cond));
        }
    }
    None
}
