//! Candidate scoring, exact post-order CSE slice construction, and shared-slice bundling for
//! [`super::reg_sink_mesh`].

use std::collections::{HashMap, HashSet};

use super::guard_spv::rewrite_values;
use super::reg_sink_mesh_live::{Block, Cfg, END, Liveness, UseSite, choose_targets, split_uses};
use super::reg_sink_mesh_meta::{CseKey, ModMeta, PtrInfo, is_remat_op, operands_of};

/// Maximum dominator clusters to clone a single value into.
const MAX_CLUSTERS: usize = 4;
/// Maximum newly emitted instructions for a single target clone.
const MAX_SLICE_PURE: usize = 20;
const MAX_SLICE_RO: usize = 64;
/// Safety ceiling on visited DAG nodes per slice.
const MAX_SLICE_NODES: usize = 128;
/// Maximum newly emitted instructions allowed per freed dword at the peak block.
const MAX_OPS_PER_DW: usize = 22;

pub(super) struct TaggedUse {
    pub(super) vid: u32,
    pub(super) eff_inst: usize,
    pub(super) inst_blk: usize,
    pub(super) inst_idx: usize,
    pub(super) phi_pred_lbl: u32,
}

pub(super) struct SlicePlan {
    pub(super) tgt: usize,
    pub(super) uses: Vec<TaggedUse>,
    pub(super) insert_at: usize,
    pub(super) order: Vec<u32>,
    pub(super) pre_mapped: HashMap<u32, u32>,
}

pub(super) struct Plan {
    pub(super) vids: Vec<u32>,
    pub(super) eff_new: usize,
    pub(super) is_move: bool,
    pub(super) slices: Vec<SlicePlan>,
}

fn tag_uses(vid: u32, us: &[UseSite]) -> Vec<TaggedUse> {
    us.iter()
        .map(|u| TaggedUse {
            vid,
            eff_inst: u.eff_inst,
            inst_blk: u.inst_blk,
            inst_idx: u.inst_idx,
            phi_pred_lbl: u.phi_pred_lbl,
        })
        .collect()
}

pub(super) fn cse_key_nc(iw: &[u32], nc_state: &HashMap<u32, u8>, id: u32) -> CseKey {
    CseKey {
        op: iw[0] & 0xffff,
        ty: iw[1],
        dec: nc_state.get(&id).copied().unwrap_or(0),
        args: iw[3..].to_vec(),
    }
}

pub(super) fn build_cse_prefix(
    blk: &Block,
    start: usize,
    end: usize,
    nc_state: &HashMap<u32, u8>,
) -> HashMap<CseKey, u32> {
    let mut map = HashMap::new();
    for iw in &blk.insts[start.min(blk.insts.len())..end.min(blk.insts.len())] {
        if iw.len() >= 3 {
            map.insert(cse_key_nc(iw, nc_state, iw[2]), iw[2]);
        }
    }
    map
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pick_best(
    peak_b: usize,
    pk: u32,
    blocks: &[Block],
    cfg: &Cfg,
    live: &Liveness,
    live_at_peak: &HashSet<u32>,
    pi: &PtrInfo,
    meta: &ModMeta,
    has_kill: &[bool],
    top_start: &[usize],
    ins_cursor: &[usize],
    nc_state: &HashMap<u32, u8>,
    stalled_at: &HashSet<u32>,
    budget_left: usize,
) -> Option<Plan> {
    let mut best: Option<(u64, usize, u32, u32, Plan)> = None;
    #[allow(clippy::type_complexity)] let mut by_tgts: HashMap<Vec<usize>, Vec<(u32, u32, Vec<(usize, Vec<UseSite>)>)>> =
        HashMap::new();
    for &vid in &live.live_top[peak_b] {
        if stalled_at.contains(&vid) {
            continue;
        }
        let Some(&(def_b, def_i)) = live.def_pos.get(&vid) else { continue };
        if def_b == peak_b || !is_remat_op(&blocks[def_b].insts[def_i], meta, pi) {
            continue;
        }
        let w_dw = live.width.get(&vid).copied().unwrap_or(0);
        if w_dw == 0 {
            continue;
        }
        let Some(ulist) = live.uses.get(&vid) else { continue };
        let (early, late) = split_uses(cfg, def_b, peak_b, ulist);
        let Some(targets) = choose_targets(cfg, def_b, peak_b, &late, MAX_CLUSTERS) else {
            continue;
        };
        if targets
            .iter()
            .any(|(t, _)| live.peak[*t] + w_dw >= pk || reaches_peak_free(cfg, *t, peak_b, def_b))
        {
            continue;
        }
        let tkey: Vec<usize> = targets.iter().map(|(t, _)| *t).collect();
        by_tgts.entry(tkey).or_default().push((vid, w_dw, targets.clone()));
        let mut plan_slices = Vec::with_capacity(targets.len());
        let (mut total_new, mut ok) = (0usize, true);
        for (tgt, us) in &targets {
            let earliest_local = us
                .iter()
                .filter(|u| u.inst_blk == *tgt && u.eff_inst != END)
                .map(|u| u.inst_idx)
                .min()
                .unwrap_or(usize::MAX);
            let insert_at = ins_cursor[*tgt].min(earliest_local).max(top_start[*tgt]);
            let cse_tgt = build_cse_prefix(&blocks[*tgt], top_start[*tgt], insert_at, nc_state);
            let mut ctx = SliceCtx {
                roots: &[vid], tgt: *tgt, blocks, cfg, live, live_at_peak, pi, meta, has_kill,
                cse_tgt: &cse_tgt, nc_state, visited: HashSet::new(), order: Vec::new(),
                mapped: HashMap::new(), new_ops: 0, has_ro_load: false,
            };
            if !ctx.visit(vid) {
                ok = false;
                break;
            }
            total_new += ctx.new_ops;
            plan_slices.push(SlicePlan {
                tgt: *tgt,
                uses: tag_uses(vid, us),
                insert_at,
                order: ctx.order,
                pre_mapped: ctx.mapped,
            });
        }
        if !ok {
            continue;
        }
        let is_move = early.is_empty() && targets.len() == 1 && total_new == 1;
        let eff_new = if is_move { 0 } else { total_new };
        if eff_new > budget_left || (!is_move && eff_new > MAX_OPS_PER_DW * w_dw as usize) {
            continue;
        }
        let score = (eff_new as u64 * 100) / u64::from(w_dw);
        let key = (score, eff_new, u32::MAX - w_dw, vid);
        let better = best.as_ref().is_none_or(|b| {
            let bk = (b.0, b.1, b.2, b.3);
            (is_move & !b.4.is_move) || (is_move == b.4.is_move && key < bk)
        });
        if better {
            best = Some((key.0, key.1, key.2, key.3, Plan {
                vids: vec![vid],
                eff_new,
                is_move,
                slices: plan_slices,
            }));
        }
    }
    if let Some((_, _, _, _, plan)) = best {
        return Some(plan);
    }
    pick_bundle(
        pk, blocks, cfg, live, live_at_peak, pi, meta, has_kill, top_start, ins_cursor, nc_state,
        by_tgts, budget_left,
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)] fn pick_bundle(
    pk: u32,
    blocks: &[Block],
    cfg: &Cfg,
    live: &Liveness,
    live_at_peak: &HashSet<u32>,
    pi: &PtrInfo,
    meta: &ModMeta,
    has_kill: &[bool],
    top_start: &[usize],
    ins_cursor: &[usize],
    nc_state: &HashMap<u32, u8>,
    by_tgts: HashMap<Vec<usize>, Vec<(u32, u32, Vec<(usize, Vec<UseSite>)>)>>,
    budget_left: usize,
) -> Option<Plan> {
    let mut best: Option<(u64, usize, Plan)> = None;
    let mut tkeys: Vec<Vec<usize>> = by_tgts.keys().cloned().collect();
    tkeys.sort_unstable();
    for tk in tkeys {
        let group = &by_tgts[&tk];
        if group.len() < 2 {
            continue;
        }
        let total_dw: u32 = group.iter().map(|g| g.1).sum();
        let vids: Vec<u32> = group.iter().map(|g| g.0).collect();
        let mut plan_slices = Vec::with_capacity(tk.len());
        let (mut total_new, mut ok) = (0usize, true);
        for (ti, &tgt) in tk.iter().enumerate() {
            if live.peak[tgt] + total_dw >= pk {
                ok = false;
                break;
            }
            let mut tagged = Vec::new();
            let mut earliest_local = usize::MAX;
            for (vid, _, tgts) in group {
                let us = &tgts[ti].1;
                earliest_local = earliest_local.min(
                    us.iter()
                        .filter(|u| u.inst_blk == tgt && u.eff_inst != END)
                        .map(|u| u.inst_idx)
                        .min()
                        .unwrap_or(usize::MAX),
                );
                tagged.extend(tag_uses(*vid, us));
            }
            let insert_at = ins_cursor[tgt].min(earliest_local).max(top_start[tgt]);
            let cse_tgt = build_cse_prefix(&blocks[tgt], top_start[tgt], insert_at, nc_state);
            let mut ctx = SliceCtx {
                roots: &vids, tgt, blocks, cfg, live, live_at_peak, pi, meta, has_kill,
                cse_tgt: &cse_tgt, nc_state, visited: HashSet::new(), order: Vec::new(),
                mapped: HashMap::new(), new_ops: 0, has_ro_load: false,
            };
            for &vid in &vids {
                if !ctx.visit(vid) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            total_new += ctx.new_ops;
            plan_slices.push(SlicePlan {
                tgt,
                uses: tagged,
                insert_at,
                order: ctx.order,
                pre_mapped: ctx.mapped,
            });
        }
        if !ok || total_new > budget_left || total_new > MAX_OPS_PER_DW * total_dw as usize {
            continue;
        }
        let score = (total_new as u64 * 100) / u64::from(total_dw);
        if best.as_ref().is_none_or(|b| (score, total_new) < (b.0, b.1)) {
            best = Some((score, total_new, Plan {
                vids,
                eff_new: total_new,
                is_move: false,
                slices: plan_slices,
            }));
        }
    }
    best.map(|(_, _, p)| p)
}

struct SliceCtx<'a> {
    roots: &'a [u32],
    tgt: usize,
    blocks: &'a [Block],
    cfg: &'a Cfg,
    live: &'a Liveness,
    live_at_peak: &'a HashSet<u32>,
    pi: &'a PtrInfo,
    meta: &'a ModMeta,
    has_kill: &'a [bool],
    cse_tgt: &'a HashMap<CseKey, u32>,
    nc_state: &'a HashMap<u32, u8>,
    visited: HashSet<u32>,
    order: Vec<u32>,
    mapped: HashMap<u32, u32>,
    new_ops: usize,
    has_ro_load: bool,
}

impl SliceCtx<'_> {
    fn visit(&mut self, x: u32) -> bool {
        if self.visited.contains(&x) {
            return true;
        }
        let Some(&(sb, si)) = self.live.def_pos.get(&x) else { return true };
        let is_root = self.roots.contains(&x);
        if !is_root && self.live_at_peak.contains(&x) && self.cfg.dominates(sb, self.tgt) {
            return true;
        }
        let iw = &self.blocks[sb].insts[si];
        if !is_remat_op(iw, self.meta, self.pi)
            || !self.cfg.dominates(sb, self.tgt)
            || self.cfg.nests[self.tgt].iter().any(|h| !self.cfg.nests[sb].contains(h))
        {
            return false;
        }
        if self.pi.is_psb_ro_load(iw) {
            self.has_ro_load = true;
            let kill_after =
                self.blocks[sb].insts[si + 1..].iter().any(|j| self.pi.is_psb_kill(j, self.meta));
            if !self.cfg.path_kill_free(sb, self.tgt, self.has_kill, kill_after) {
                return false;
            }
        } else if self.pi.is_immutable_load(iw) {
            self.has_ro_load = true;
        }
        if self.visited.len() >= MAX_SLICE_NODES * self.roots.len() {
            return false;
        }
        self.visited.insert(x);
        for arg in operands_of(iw) {
            if !self.visit(arg) {
                return false;
            }
        }
        let mut rw = iw.clone();
        rewrite_values(rw[0] & 0xffff, &mut rw[1..], |id| {
            self.mapped.get(&id).copied().unwrap_or(id)
        });
        if let Some(&hit) = self.cse_tgt.get(&cse_key_nc(&rw, self.nc_state, x)) {
            self.mapped.insert(x, hit);
            return true;
        }
        self.new_ops += 1;
        let cap = if self.has_ro_load { MAX_SLICE_RO } else { MAX_SLICE_PURE } * self.roots.len();
        if self.new_ops > cap {
            return false;
        }
        self.order.push(x);
        true
    }
}

fn reaches_peak_free(cfg: &Cfg, start: usize, peak_b: usize, def_b: usize) -> bool {
    let mut seen = vec![false; cfg.preds.len()];
    let mut stack = vec![start];
    seen[start] = true;
    while let Some(u) = stack.pop() {
        if u == peak_b {
            return true;
        }
        if u == def_b {
            continue;
        }
        for &v in &cfg.succs[u] {
            if cfg.reachable[v] && !seen[v] {
                seen[v] = true;
                stack.push(v);
            }
        }
    }
    false
}
