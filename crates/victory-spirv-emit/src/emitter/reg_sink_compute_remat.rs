//! Exact-priced depth-bounded pure tree rematerialization for `reg_sink_compute`.

use std::collections::{HashMap, HashSet};

use super::guard_spv::rewrite_values;
use super::hoist_gate::Widths;
use super::reg_sink_compute::Meta;
use super::reg_sink_compute_live::{
    FnIr, OP_PHI, PHI_END, first_non_phi_at, merge_insert_at, uses_vec,
};
use super::reg_sink_compute_sink::{HIGH_PRESSURE, SinkStats, Tier, classify_pure};

/// Focus rematerialization on values live at blocks within this window of the current global peak.
const PEAK_WINDOW: u32 = 64;
/// Maximum ancestor tree depth when rematerializing a cheap pure expression chain.
const MAX_REMAT_DEPTH: usize = 3;
/// Maximum distinct cloned pure nodes per candidate expression tree (per use block).
const MAX_TREE_NODES: usize = 8;
/// Maximum distinct use blocks allowed when rematerializing a ZeroCost/const-address op.
const MAX_USES_ZERO: usize = 256;
/// Maximum distinct use blocks allowed when rematerializing a CheapAlu/HeavyPure op.
const MAX_USES_ALU: usize = 48;
/// Maximum rematerialization rounds per function.
const MAX_REMAT_ROUNDS: usize = 24;

/// Phase 2: exact-priced depth-bounded rematerialization of cheap pure expression trees.
pub(super) fn remat_pure(
    fi: &mut FnIr,
    meta: &mut Meta,
    widths: &Widths,
    bound: &mut u32,
    new_no_contraction: &mut Vec<u32>,
    deleted: &mut HashSet<u32>,
    op_budget: usize,
) -> SinkStats {
    let mut stats = SinkStats::default();
    let mut net_added = 0usize;
    for _round in 0..MAX_REMAT_ROUNDS {
        let gpeak = fi.max_peak();
        if gpeak <= HIGH_PRESSURE {
            break;
        }
        let hot_floor = HIGH_PRESSURE.max(gpeak.saturating_sub(PEAK_WINDOW));
        let mut hot_blocks_of: HashMap<u32, u32> = HashMap::new();
        for b in 0..fi.blocks.len() {
            if fi.peak_dw[b] >= hot_floor {
                for &id in fi.live_top[b].iter().chain(fi.live_end[b].iter()) {
                    let e = hot_blocks_of.entry(id).or_insert(0);
                    *e = (*e).max(fi.peak_dw[b]);
                }
            }
        }
        let mut cands: Vec<(u32, u32, u32, Tier, usize)> = Vec::new();
        for (id, max_pk) in hot_blocks_of {
            let Some(&(db, dk)) = fi.def_pos.get(&id) else { continue };
            let w = fi.def_w.get(&id).copied().unwrap_or(0);
            if w == 0 {
                continue;
            }
            let Some(tier) = classify_pure(&fi.blocks[db].insts[dk], meta) else { continue };
            let Some(ulist) = fi.uses.get(&id) else { continue };
            let use_blocks: HashSet<usize> = ulist.iter().map(|&(ub, _)| ub).collect();
            let cap = if tier == Tier::ZeroCost { MAX_USES_ZERO } else { MAX_USES_ALU };
            if use_blocks.is_empty() || use_blocks.len() > cap {
                continue;
            }
            cands.push((max_pk, w, id, tier, use_blocks.len()));
        }
        cands.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut progressed = 0usize;
        let mut banned: HashSet<u32> = HashSet::new();
        for (_, w, root, _, _) in cands {
            if net_added >= op_budget {
                break;
            }
            if banned.contains(&root) {
                continue;
            }
            let Some(&(root_db, _)) = fi.def_pos.get(&root) else { continue };
            let Some(root_uses) = fi.uses.get(&root).cloned() else { continue };
            if root_uses.is_empty() {
                continue;
            }
            let use_blocks: Vec<usize> = {
                let mut v: Vec<usize> = root_uses.iter().map(|&(ub, _)| ub).collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            if !use_blocks.iter().any(|&ub| ub != root_db) {
                continue;
            }
            let (r_top, r_end) = fi.live_blocks(root_db, root_uses.iter().copied());
            if r_top.is_empty() && r_end.is_empty() {
                continue;
            }
            let cur_gpeak = fi.max_peak();
            let cur_hot_floor = HIGH_PRESSURE.max(cur_gpeak.saturating_sub(PEAK_WINDOW));
            let peak_span = r_top.iter().chain(r_end.iter()).map(|&b| fi.peak_dw[b]).max().unwrap_or(0);
            if peak_span < cur_hot_floor {
                continue;
            }
            let Some((tree, new_leaves)) = build_remat_tree(fi, meta, root, &use_blocks, peak_span) else {
                banned.insert(root);
                continue;
            };
            let tree_cost = tree.len() * use_blocks.len();
            if net_added + tree_cost > op_budget + 64 {
                banned.insert(root);
                continue;
            }
            if !price_remat(fi, w, &r_top, &r_end, &new_leaves, &use_blocks, &root_uses, cur_gpeak, cur_hot_floor) {
                banned.insert(root);
                continue;
            }
            let clones_emitted =
                emit_clones(fi, meta, root, root_db, &tree, &use_blocks, &root_uses, bound, new_no_contraction);
            stats.remat += 1;
            stats.clones += clones_emitted;
            net_added += clones_emitted;
            progressed += 1;
            fi.rebuild_defs_uses(widths);
            if fi.uses.get(&root).is_none_or(|u| u.is_empty())
                && let Some((db, dk)) = fi.def_pos.remove(&root)
            {
                deleted.insert(root);
                fi.blocks[db].insts.remove(dk);
                fi.rebuild_defs_uses(widths);
                net_added = net_added.saturating_sub(1);
            }
            fi.rebuild_all_live();
        }
        if progressed == 0 {
            break;
        }
    }
    stats
}

#[allow(clippy::too_many_arguments)]
fn price_remat(
    fi: &FnIr,
    w: u32,
    r_top: &HashSet<usize>,
    r_end: &HashSet<usize>,
    new_leaves: &[u32],
    use_blocks: &[usize],
    root_uses: &[(usize, usize)],
    cur_gpeak: u32,
    cur_hot_floor: u32,
) -> bool {
    let mut delta_top: HashMap<usize, i64> = HashMap::new();
    let mut delta_end: HashMap<usize, i64> = HashMap::new();
    for &b in r_top {
        *delta_top.entry(b).or_default() -= i64::from(w);
    }
    for &b in r_end {
        *delta_end.entry(b).or_default() -= i64::from(w);
    }
    for &leaf in new_leaves {
        let lw = fi.def_w.get(&leaf).copied().unwrap_or(0);
        if lw == 0 {
            continue;
        }
        let ldb = fi.def_pos[&leaf].0;
        let (l_top, l_end) = fi.live_blocks(
            ldb,
            use_blocks.iter().map(|&ub| {
                let has_phi = root_uses.iter().any(|&(u_b, u_k)| u_b == ub && u_k == PHI_END);
                (ub, if has_phi { PHI_END } else { 0 })
            }),
        );
        for b in l_top {
            if !fi.live_top[b].contains(&leaf) {
                *delta_top.entry(b).or_default() += i64::from(lw);
            }
        }
        for b in l_end {
            if !fi.live_end[b].contains(&leaf) {
                *delta_end.entry(b).or_default() += i64::from(lw);
            }
        }
    }
    let mut touched: HashSet<usize> = delta_top.keys().copied().collect();
    touched.extend(delta_end.keys().copied());
    let mut improved_peak = false;
    for &b in &touched {
        let dt = delta_top.get(&b).copied().unwrap_or(0);
        let de = delta_end.get(&b).copied().unwrap_or(0);
        let through = dt.min(de);
        let nt = i64::from(fi.top_dw[b]) + dt;
        let ne = i64::from(fi.end_dw[b]) + de;
        let new_est = (i64::from(fi.peak_dw[b]) + through).max(nt).max(ne);
        if (dt > 0 || de > 0)
            && (new_est >= i64::from(cur_gpeak)
                || (fi.peak_dw[b] >= cur_hot_floor && new_est > i64::from(fi.peak_dw[b])))
        {
            return false;
        }
        if fi.peak_dw[b] >= cur_hot_floor && through < 0 {
            improved_peak = true;
        }
    }
    improved_peak
}

#[allow(clippy::too_many_arguments)]
fn emit_clones(
    fi: &mut FnIr,
    meta: &mut Meta,
    root: u32,
    root_db: usize,
    tree: &[u32],
    use_blocks: &[usize],
    root_uses: &[(usize, usize)],
    bound: &mut u32,
    new_no_contraction: &mut Vec<u32>,
) -> usize {
    let tree_insts: Vec<(u32, Vec<u32>)> = tree
        .iter()
        .map(|&tid| {
            let (tb, tk) = fi.def_pos[&tid];
            (tid, fi.blocks[tb].insts[tk].clone())
        })
        .collect();
    let mut clones_emitted = 0usize;
    for &ub in use_blocks {
        if ub == root_db {
            continue;
        }
        let blk_len = fi.blocks[ub].insts.len();
        let mut first_non_phi: Option<usize> = None;
        let mut has_phi_end = false;
        for &(u_b, u_k) in root_uses {
            if u_b != ub {
                continue;
            }
            if u_k == PHI_END {
                has_phi_end = true;
            } else if u_k < blk_len {
                first_non_phi = Some(first_non_phi.map_or(u_k, |m| m.min(u_k)));
            }
        }
        let insert_at = if let Some(k) = first_non_phi {
            k.clamp(first_non_phi_at(&fi.blocks[ub].insts), merge_insert_at(&fi.blocks[ub].insts))
        } else if has_phi_end {
            merge_insert_at(&fi.blocks[ub].insts)
        } else {
            continue;
        };
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut emitted: Vec<Vec<u32>> = Vec::with_capacity(tree_insts.len());
        for (orig_id, mut words) in tree_insts.iter().cloned() {
            let op = words[0] & 0xffff;
            let mut ops = words[1..].to_vec();
            let _ = rewrite_values(op, &mut ops, |id| remap.get(&id).copied().unwrap_or(id));
            words[1..].copy_from_slice(&ops);
            // Per-block dedup: reuse an already-existing identical instruction before `insert_at`.
            let want_nc = meta.no_contraction.contains(&orig_id);
            let same_inst = |x: &Vec<u32>| {
                if x.len() == words.len()
                    && x[0] == words[0]
                    && x[1] == words[1]
                    && x[3..] == words[3..]
                    && meta.no_contraction.contains(&x[2]) == want_nc
                {
                    Some(x[2])
                } else {
                    None
                }
            };
            let existing = fi.blocks[ub].insts[..insert_at]
                .iter()
                .find_map(same_inst)
                .or_else(|| emitted.iter().find_map(same_inst));
            if let Some(prev_id) = existing {
                remap.insert(orig_id, prev_id);
                continue;
            }
            let new_id = *bound;
            *bound += 1;
            if let Some(at) = victory_spirv::opt::defined_id_index(op as u16).flatten() {
                words[1 + at] = new_id;
            }
            if meta.no_contraction.contains(&orig_id) {
                meta.no_contraction.insert(new_id);
                new_no_contraction.push(new_id);
            }
            remap.insert(orig_id, new_id);
            emitted.push(words);
            clones_emitted += 1;
        }
        let new_root = remap[&root];
        for inst in &mut fi.blocks[ub].insts[insert_at..] {
            let op = inst[0] & 0xffff;
            if op == OP_PHI {
                continue;
            }
            let mut ops = inst[1..].to_vec();
            if rewrite_values(op, &mut ops, |id| if id == root { new_root } else { id }) {
                inst[1..].copy_from_slice(&ops);
            }
        }
        let ub_lbl = fi.blocks[ub].label;
        let succs = fi.succs[ub].clone();
        for sb in succs {
            for inst in &mut fi.blocks[sb].insts {
                if (inst[0] & 0xffff) != OP_PHI {
                    break;
                }
                for pair in inst[3..].as_chunks_mut::<2>().0.iter_mut() {
                    if pair[0] == root && pair[1] == ub_lbl {
                        pair[0] = new_root;
                    }
                }
            }
        }
        fi.blocks[ub].insts.splice(insert_at..insert_at, emitted);
    }
    clones_emitted
}

fn build_remat_tree(
    fi: &FnIr,
    meta: &Meta,
    root: u32,
    use_blocks: &[usize],
    peak_span: u32,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let root_w = fi.def_w.get(&root).copied().unwrap_or(0);
    let root_db = fi.def_pos[&root].0;
    let max_use_loop = use_blocks.iter().map(|&ub| fi.loop_depth[ub]).max().unwrap_or(0);
    let mut ctx = TreeCtx {
        fi,
        meta,
        root_db,
        use_blocks,
        max_use_loop,
        peak_span,
        budget_w: root_w,
        in_tree: HashSet::new(),
        order: Vec::new(),
        new_leaves: Vec::new(),
        seen_leaf: HashSet::new(),
        added_leaf_dw: 0,
    };
    ctx.visit(root, 0).then_some((ctx.order, ctx.new_leaves))
}

struct TreeCtx<'a> {
    fi: &'a FnIr,
    meta: &'a Meta,
    root_db: usize,
    use_blocks: &'a [usize],
    max_use_loop: usize,
    peak_span: u32,
    budget_w: u32,
    in_tree: HashSet<u32>,
    order: Vec<u32>,
    new_leaves: Vec<u32>,
    seen_leaf: HashSet<u32>,
    added_leaf_dw: u32,
}

impl TreeCtx<'_> {
    fn visit(&mut self, id: u32, depth: usize) -> bool {
        if self.in_tree.contains(&id) || self.meta.const_ids.contains(&id) {
            return true;
        }
        let Some(&(db, dk)) = self.fi.def_pos.get(&id) else {
            return true;
        };
        if depth > 0 {
            let live_everywhere = self
                .use_blocks
                .iter()
                .all(|&ub| ub == self.root_db || self.fi.live_top[ub].contains(&id));
            if live_everywhere {
                return true;
            }
            if !self.use_blocks.iter().all(|&ub| ub == self.root_db || self.fi.dominates(db, ub)) {
                return false;
            }
        }
        let inst = &self.fi.blocks[db].insts[dk];
        let can_clone_here = match classify_pure(inst, self.meta) {
            Some(Tier::ZeroCost) => true,
            Some(Tier::CheapAlu) => self.max_use_loop <= self.fi.loop_depth[db] || self.peak_span >= 128,
            Some(Tier::HeavyPure) => self.max_use_loop <= self.fi.loop_depth[db],
            None => false,
        };
        if depth > 0 {
            let lw = self.fi.def_w.get(&id).copied().unwrap_or(0);
            if !can_clone_here || depth > MAX_REMAT_DEPTH || self.in_tree.len() >= MAX_TREE_NODES {
                if self.seen_leaf.insert(id) {
                    self.added_leaf_dw += lw;
                    // Let `price_remat` decide with exact CFG liveness; only cut off clearly bloated trees.
                    if self.added_leaf_dw > self.budget_w.saturating_add(4) {
                        return false;
                    }
                    self.new_leaves.push(id);
                }
                return true;
            }
        } else if !can_clone_here {
            return false;
        }
        if self.in_tree.len() >= MAX_TREE_NODES {
            return false;
        }
        for a in uses_vec(inst) {
            if !self.visit(a, depth + 1) {
                return false;
            }
        }
        if self.in_tree.insert(id) {
            self.order.push(id);
        }
        true
    }
}
