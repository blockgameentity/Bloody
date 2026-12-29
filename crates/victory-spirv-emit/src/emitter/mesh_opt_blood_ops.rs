//! Hot sub-pass drivers for [`super::mesh_opt_blood`], backed by `victory_blood::spirv_opt_v5`.

use std::collections::{HashMap, HashSet};

use victory_blood::spirv_opt_v5::{self, LicmLoopScratch, MeshLcaScratch};

use super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE};
use super::late_gvn::is_literal_tail;
use super::lca_load_hoist_gate::NONE_U32;
use super::mesh_opt::Cfg;
use super::mesh_opt_blood::{FlatFn, insert_pos_idx};

const MAX_LCA_ROUNDS: usize = 40;
const MAX_LICM_ROUNDS: usize = 16;

impl FlatFn {
    pub(super) fn hoist_lca_deep(
        &mut self,
        lca_sc: &mut MeshLcaScratch,
        deleted: &mut HashSet<u32>,
    ) -> Option<(usize, usize)> {
        let ni = self.inst_op.len();
        let (mut elim, mut hoisted) = (0usize, 0usize);
        let mut list_buf: Vec<(usize, usize, u32)> = Vec::with_capacity(16);
        let mut insert_buf: HashMap<usize, Vec<u32>> = HashMap::new();
        let mut dirty_any = false;

        for _ in 0..MAX_LCA_ROUNDS {
            let n_dup = spirv_opt_v5::lca_groups(
                ni, self.nb, &self.inst_op, &self.inst_ty, &self.inst_dec, &self.inst_flags,
                &self.inst_blk, &self.inst_pos, &self.inst_arg_off, &self.inst_args,
                &self.alias, &self.idom_u32, &self.span_s, &self.span_e, &self.nest_id, lca_sc,
            )?;
            if n_dup == 0 {
                break;
            }
            if dirty_any && !self.rebuild_gate(Some(self.cap)) {
                return None;
            }
            dirty_any = false;
            insert_buf.clear();
            let (mut r_elim, mut r_hoist) = (0usize, 0usize);

            for g in 0..n_dup {
                let gs = lca_sc.out_off[g] as usize;
                let ge = lca_sc.out_off[g + 1] as usize;
                let cur = lca_sc.out_lca[g] as usize;
                let rep = lca_sc.out_inst[gs] as usize;
                let op = self.inst_op[rep];
                let a_s = self.inst_arg_off[rep] as usize;
                let a_e = self.inst_arg_off[rep + 1] as usize;
                let args = &lca_sc.canon_args[a_s..a_e];

                let ok = args.iter().enumerate().all(|(p, &a)| {
                    is_literal_tail(op, p) || {
                        let au = a as usize;
                        au >= self.id_len || self.def_blk[au] == NONE_U32 || {
                            let db = self.def_blk[au] as usize;
                            self.span_s[db] != NONE_U32
                                && self.span_s[cur] != NONE_U32
                                && self.span_s[cur] >= self.span_s[db]
                                && self.span_s[cur] < self.span_e[db]
                        }
                    }
                });
                if !ok {
                    continue;
                }
                let chosen = lca_sc.out_chosen[g] as usize;
                let chosen_idx = lca_sc.out_inst[gs + chosen] as usize;
                let (cbi, cid) = (self.inst_blk[chosen_idx] as usize, self.inst_res[chosen_idx]);
                if cbi != cur && (self.inst_flags[chosen_idx] & 16) != 0 {
                    continue;
                }
                list_buf.clear();
                for &ii_u in &lca_sc.out_inst[gs..ge] {
                    let ii = ii_u as usize;
                    list_buf.push((self.inst_blk[ii] as usize, self.inst_pos[ii] as usize, self.inst_res[ii]));
                }
                if !self.gate.admit(&self.id_to_idx, cur, (cbi == cur).then_some(cid), &list_buf, args) {
                    continue;
                }
                if cbi != cur {
                    self.inst_alive[chosen_idx] = 0;
                    self.inst_flags[chosen_idx] &= !1;
                    insert_buf.entry(cur).or_default().push(chosen_idx as u32);
                    if (cid as usize) < self.id_len {
                        self.def_blk[cid as usize] = cur as u32;
                    }
                    r_hoist += 1;
                }
                for (k, &(_, _, res)) in list_buf.iter().enumerate() {
                    if k != chosen {
                        let di = lca_sc.out_inst[gs + k] as usize;
                        self.inst_alive[di] = 0;
                        self.inst_flags[di] &= !1;
                        if (res as usize) < self.id_len {
                            self.alias[res as usize] = cid;
                        }
                        deleted.insert(res);
                        r_elim += 1;
                    }
                }
            }
            if r_elim == 0 {
                break;
            }
            elim += r_elim;
            hoisted += r_hoist;
            dirty_any = true;
            for list in &mut self.blk_insts {
                list.retain(|&idx| self.inst_alive[idx as usize] != 0);
            }
            for (bi, list) in self.blk_insts.iter_mut().enumerate() {
                if let Some(h) = insert_buf.remove(&bi) {
                    let pos = insert_pos_idx(list, &self.inst_op);
                    for &idx in &h {
                        self.inst_alive[idx as usize] = 1;
                        self.inst_flags[idx as usize] |= 1;
                        self.inst_blk[idx as usize] = bi as u32;
                        let dv = self.inst_def_val[idx as usize];
                        if dv != NONE_U32 {
                            self.gate.val_def[dv as usize] = bi as u32;
                        }
                    }
                    list.splice(pos..pos, h);
                }
                for (p, &idx) in list.iter().enumerate() {
                    self.inst_pos[idx as usize] = p as u32;
                }
            }
            if let Some(chg) = spirv_opt_v5::rewrite_ids(self.inst_use_raw_id.len(), &self.alias, &mut self.inst_use_raw_id)
                && chg > 0
            {
                for (k, &rid) in self.inst_use_raw_id.iter().enumerate() {
                    self.inst_use_val[k] = self.id_to_idx.get(rid as usize).copied().unwrap_or(NONE_U32);
                }
            }
            let _ = spirv_opt_v5::rewrite_ids(self.inst_args.len(), &self.alias, &mut self.inst_args);
        }
        if dirty_any && !self.rebuild_gate(Some(self.cap)) {
            return None;
        }
        Some((elim, hoisted))
    }

    pub(super) fn hoist_pure_licm(&mut self, cfg: &Cfg, loop_sc: &mut LicmLoopScratch) -> Option<usize> {
        let mut loop_after = vec![NONE_U32; self.nb];
        let mut pre_br_tgt = vec![NONE_U32; self.nb];
        let mut blk_term_kind = vec![0u8; self.nb];
        let mut blk_term_merge = vec![NONE_U32; self.nb];
        for b in 0..self.nb {
            let list = &self.blk_insts[b];
            for &idx in list {
                if self.inst_op[idx as usize] == OP_LOOP_MERGE {
                    let w = &self.words_flat[idx as usize];
                    let after = w.get(1).copied().and_then(|l| cfg.lbl_to_bi.get(&l).copied()).filter(|&a| cfg.reachable[a]);
                    loop_after[b] = after.map_or(NONE_U32 - 1, |a| a as u32);
                    break;
                }
            }
            if let Some(&last) = list.last() {
                let lw = &self.words_flat[last as usize];
                let lop = lw[0] & 0xffff;
                if lop == OP_BRANCH && lw.len() >= 2 {
                    if let Some(&t) = cfg.lbl_to_bi.get(&lw[1]) {
                        pre_br_tgt[b] = t as u32;
                        blk_term_kind[b] = 1;
                        blk_term_merge[b] = t as u32;
                    }
                } else if lop == OP_BRANCH_CONDITIONAL && list.len() >= 2 {
                    let mg = &self.words_flat[list[list.len() - 2] as usize];
                    if (mg[0] & 0xffff) == OP_SELECTION_MERGE && let Some(&m) = mg.get(1).and_then(|l| cfg.lbl_to_bi.get(l)) {
                        blk_term_kind[b] = 2;
                        blk_term_merge[b] = m as u32;
                    }
                }
            }
        }
        let n_loops = spirv_opt_v5::licm_loop_scan(
            self.nb, &self.pred_off, &self.pred_dst, &self.succ_off, &self.succ_dst,
            &self.idom_u32, &self.reachable, &self.span_s, &self.span_e, &self.euler_blk,
            &loop_after, &pre_br_tgt, &blk_term_kind, &blk_term_merge, loop_sc,
        )?;
        if n_loops == 0 {
            return Some(0);
        }

        let ni = self.inst_op.len();
        let mut loop_def_mark = vec![0u32; self.id_len];
        let mut inv_mark = vec![0u32; self.id_len];
        let mut real_inv = vec![0u32; self.id_len];
        let mut skip_mark = vec![0u32; ni];
        let mut cands = Vec::with_capacity(256);
        let mut ep = 0u32;
        let mut moved = 0usize;
        let mut gate_dirty = false;
        let mut hoists: Vec<u32> = Vec::with_capacity(32);

        for _ in 0..MAX_LICM_ROUNDS {
            let mut r_moved = 0usize;
            for l in 0..n_loops {
                let pre = loop_sc.out_pre[l] as usize;
                let lb = &loop_sc.out_lb_dst[loop_sc.out_lb_off[l] as usize..loop_sc.out_lb_off[l + 1] as usize];
                let gb = &loop_sc.out_gb_dst[loop_sc.out_gb_off[l] as usize..loop_sc.out_gb_off[l + 1] as usize];
                ep = ep.wrapping_add(1);
                if ep == 0 {
                    loop_def_mark.fill(0);
                    inv_mark.fill(0);
                    real_inv.fill(0);
                    skip_mark.fill(0);
                    ep = 1;
                }
                self.sync_blk_flat();
                if !spirv_opt_v5::licm_mark_defs(lb, &self.blk_inst_off, &self.blk_insts_flat, &self.inst_def_id, ep, &mut loop_def_mark) {
                    return None;
                }
                let gb_insts: usize = gb.iter().map(|&b| self.blk_insts[b as usize].len()).sum();
                if cands.len() < gb_insts {
                    cands.resize(gb_insts, 0);
                }
                hoists.clear();
                let mut inv_ep = ep;
                loop {
                    let nc = spirv_opt_v5::licm_collect_cands(
                        gb, &self.blk_inst_off, &self.blk_insts_flat,
                        &self.inst_alive, &self.inst_flags, &self.inst_def_id,
                        &self.inst_arg_off, &self.inst_args,
                        &self.def_blk, &self.span_s, &self.span_e, pre as u32,
                        &loop_def_mark, ep, &mut inv_mark, inv_ep, &skip_mark, ep, &mut cands,
                    )?;
                    if nc == 0 {
                        break;
                    }
                    let mut added = false;
                    let mut rejected_any = false;
                    for &idx_u in &cands[..nc] {
                        let idx = idx_u as usize;
                        let op = self.inst_op[idx];
                        if rejected_any {
                            let args = &self.inst_args[self.inst_arg_off[idx] as usize..self.inst_arg_off[idx + 1] as usize];
                            let ok = args.iter().enumerate().all(|(p, &a)| {
                                is_literal_tail(op, p) || {
                                    let au = a as usize;
                                    au >= self.id_len
                                        || real_inv[au] == ep
                                        || (loop_def_mark[au] != ep && {
                                            let db = self.def_blk[au];
                                            db == NONE_U32 || {
                                                let du = db as usize;
                                                self.span_s[du] != NONE_U32
                                                    && self.span_s[pre] != NONE_U32
                                                    && self.span_s[pre] >= self.span_s[du]
                                                    && self.span_s[pre] < self.span_e[du]
                                            }
                                        })
                                }
                            });
                            if !ok {
                                continue;
                            }
                        }
                        if gate_dirty {
                            if !self.rebuild_gate(Some(self.cap)) {
                                return None;
                            }
                            gate_dirty = false;
                        }
                        let (bi, ii, res) = (self.inst_blk[idx] as usize, self.inst_pos[idx] as usize, self.inst_res[idx]);
                        let args = &self.inst_args[self.inst_arg_off[idx] as usize..self.inst_arg_off[idx + 1] as usize];
                        if self.gate.admit(&self.id_to_idx, pre, None, &[(bi, ii, res)], args) {
                            if (res as usize) < self.id_len {
                                real_inv[res as usize] = ep;
                            }
                            skip_mark[idx] = ep;
                            self.inst_alive[idx] = 0;
                            hoists.push(idx_u);
                            added = true;
                        } else {
                            skip_mark[idx] = ep;
                            rejected_any = true;
                        }
                    }
                    if !added {
                        break;
                    }
                    if rejected_any {
                        inv_ep = inv_ep.wrapping_add(1);
                        if inv_ep == 0 {
                            inv_mark.fill(0);
                            inv_ep = 1;
                        }
                        for &h_u in &hoists {
                            let did = self.inst_def_id[h_u as usize];
                            if did != NONE_U32 && (did as usize) < self.id_len {
                                inv_mark[did as usize] = inv_ep;
                            }
                        }
                    }
                }
                if !hoists.is_empty() {
                    r_moved += hoists.len();
                    for &bi_u in gb {
                        let bi = bi_u as usize;
                        self.blk_insts[bi].retain(|&idx| self.inst_alive[idx as usize] != 0);
                        for (p, &idx) in self.blk_insts[bi].iter().enumerate() {
                            self.inst_pos[idx as usize] = p as u32;
                        }
                    }
                    let pos = insert_pos_idx(&self.blk_insts[pre], &self.inst_op);
                    for &idx_u in &hoists {
                        let idx = idx_u as usize;
                        self.inst_alive[idx] = 1;
                        self.inst_blk[idx] = pre as u32;
                        let did = self.inst_def_id[idx];
                        if did != NONE_U32 && (did as usize) < self.id_len {
                            self.def_blk[did as usize] = pre as u32;
                        }
                        let dv = self.inst_def_val[idx];
                        if dv != NONE_U32 {
                            self.gate.val_def[dv as usize] = pre as u32;
                        }
                    }
                    self.blk_insts[pre].splice(pos..pos, hoists.iter().copied());
                    for (p, &idx) in self.blk_insts[pre].iter().enumerate() {
                        self.inst_pos[idx as usize] = p as u32;
                    }
                    gate_dirty = true;
                }
            }
            if r_moved == 0 {
                break;
            }
            moved += r_moved;
        }
        if gate_dirty && !self.rebuild_gate(Some(self.cap)) {
            return None;
        }
        Some(moved)
    }

    pub(super) fn sink_pure_into_branch(&mut self, cfg: &Cfg) -> Option<usize> {
        let ni = self.inst_op.len();
        let total_u = self.inst_use_raw_id.len();
        let mut use_off = vec![0u32; self.id_len + 1];
        let mut cursor = vec![0u32; self.id_len];
        let mut use_bi = vec![0u32; total_u];
        let mut inst_use_slot = vec![NONE_U32; total_u];
        spirv_opt_v5::sink_build_uses(
            ni, self.id_len, &self.inst_alive, &self.inst_blk, &self.inst_use_off,
            &self.inst_use_raw_id, &mut use_off, &mut cursor, &mut use_bi, &mut inst_use_slot,
        )?;
        let mut sunk = 0usize;
        let mut prepend: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for bi in 0..self.nb {
            let len = self.blk_insts[bi].len();
            if self.reachable[bi] == 0 || len < 2 {
                continue;
            }
            let (mg, br) = (&self.words_flat[self.blk_insts[bi][len - 2] as usize], &self.words_flat[self.blk_insts[bi][len - 1] as usize]);
            if (mg[0] & 0xffff) != OP_SELECTION_MERGE || (br[0] & 0xffff) != OP_BRANCH_CONDITIONAL {
                continue;
            }
            let (Some(&m_bi), Some(&t_bi), Some(&f_bi)) = (mg.get(1).and_then(|l| cfg.lbl_to_bi.get(l)), br.get(2).and_then(|l| cfg.lbl_to_bi.get(l)), br.get(3).and_then(|l| cfg.lbl_to_bi.get(l))) else {
                continue;
            };
            if t_bi == f_bi {
                continue;
            }
            let c0 = (t_bi != m_bi && cfg.preds[t_bi].len() == 1).then_some(t_bi as u32);
            let c1 = (f_bi != m_bi && cfg.preds[f_bi].len() == 1).then_some(f_bi as u32);
            let (cand0, cand1) = match (c0, c1) {
                (Some(a), Some(b)) => (a, b),
                (Some(a), None) => (a, NONE_U32),
                (None, Some(b)) => (b, NONE_U32),
                (None, None) => continue,
            };
            prepend[0].clear();
            prepend[1].clear();
            let mut removed_any = false;
            for ii in (0..len - 2).rev() {
                let idx = self.blk_insts[bi][ii] as usize;
                if (self.inst_flags[idx] & 1) == 0 {
                    continue;
                }
                let res = self.inst_res[idx];
                let Some(tgt) = spirv_opt_v5::sink_check_uses(
                    res, bi as u32, cand0, cand1, &use_off, &use_bi, &self.span_s, &self.span_e,
                ) else {
                    continue;
                };
                let args = &self.inst_args[self.inst_arg_off[idx] as usize..self.inst_arg_off[idx + 1] as usize];
                if !self.gate.admit(&self.id_to_idx, tgt as usize, None, &[(bi, ii, res)], args) {
                    continue;
                }
                self.inst_alive[idx] = 0;
                removed_any = true;
                let slot_i = usize::from(tgt == cand1);
                prepend[slot_i].push(idx as u32);
                let (us, ue) = (self.inst_use_off[idx] as usize, self.inst_use_off[idx + 1] as usize);
                for &slot in &inst_use_slot[us..ue] {
                    if slot != NONE_U32 {
                        use_bi[slot as usize] = tgt;
                    }
                }
                sunk += 1;
            }
            if removed_any {
                self.blk_insts[bi].retain(|&idx| self.inst_alive[idx as usize] != 0);
                for (slot_i, tgt_u) in [(0, cand0), (1, cand1)] {
                    if !prepend[slot_i].is_empty() {
                        prepend[slot_i].reverse();
                        let tgt = tgt_u as usize;
                        for &idx_u in &prepend[slot_i] {
                            self.inst_alive[idx_u as usize] = 1;
                            self.inst_blk[idx_u as usize] = tgt_u;
                        }
                        self.blk_insts[tgt].splice(0..0, prepend[slot_i].drain(..));
                    }
                }
            }
        }
        Some(sunk)
    }
}
