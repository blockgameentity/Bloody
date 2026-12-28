//! CFG liveness, dominance-based target clustering, and kill-free path checks for
//! [`super::reg_sink_mesh`].

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;

use super::cfg_dom::{Intervals, dom_children};
use super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, rewrite_values,
};
use super::hoist_gate::Widths;

pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
/// Sentinel `inst` index for a use by an `OpPhi` incoming edge (live at end of predecessor block).
pub(super) const END: usize = usize::MAX;

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) label_words: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
}

impl Block {
    /// Index where non-phi, non-variable instructions can be inserted at the top of this block
    /// (always strictly before any `OpSelectionMerge`/`OpLoopMerge` and terminator).
    pub(super) fn top_insert_pos(&self) -> usize {
        let mut p = 0usize;
        while p < self.insts.len() {
            let op = self.insts[p][0] & 0xffff;
            if op == OP_PHI || op == OP_VARIABLE {
                p += 1;
            } else {
                break;
            }
        }
        p.min(self.merge_or_term_pos())
    }

    pub(super) fn merge_or_term_pos(&self) -> usize {
        let mut pos = self.insts.len().saturating_sub(1);
        if pos > 0 && matches!(self.insts[pos - 1][0] & 0xffff, OP_SELECTION_MERGE | OP_LOOP_MERGE) {
            pos -= 1;
        }
        pos
    }
}

pub(super) struct Cfg {
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>,
    pub(super) iv: Intervals,
    pub(super) idom: Vec<usize>,
    pub(super) dom_depth: Vec<usize>,
    pub(super) nests: Vec<Vec<usize>>,
    pub(super) rpreds: Vec<Vec<usize>>,
}

impl Cfg {
    pub(super) fn build(blocks: &[Block]) -> Cfg {
        let n = blocks.len();
        let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
        let (mut preds, mut succs) = (vec![Vec::new(); n], vec![Vec::new(); n]);
        for (k, b) in blocks.iter().enumerate() {
            let Some(t) = b.insts.last() else { continue };
            let mut add = |lbl: u32| {
                if let Some(&to) = lbl_to_bi.get(&lbl) {
                    succs[k].push(to);
                    preds[to].push(k);
                }
            };
            match t[0] & 0xffff {
                OP_BRANCH if t.len() >= 2 => add(t[1]),
                OP_BRANCH_CONDITIONAL if t.len() >= 4 => {
                    add(t[2]);
                    add(t[3]);
                }
                OP_SWITCH if t.len() >= 3 => {
                    add(t[2]);
                    for p in t[3..].as_chunks::<2>().0.iter() {
                        add(p[1]);
                    }
                }
                _ => {}
            }
        }
        let mut reachable = vec![false; n];
        let mut q = VecDeque::from([0usize]);
        reachable[0] = true;
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    q.push_back(v);
                }
            }
        }
        let rpreds: Vec<Vec<usize>> = (0..n)
            .map(|b| preds[b].iter().copied().filter(|&p| reachable[p]).collect())
            .collect();
        let (iv, _, idom) = Intervals::build(&reachable, &preds);
        let children = dom_children(&idom);
        let mut dom_depth = vec![0usize; n];
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            for &c in &children[u] {
                dom_depth[c] = dom_depth[u] + 1;
                stack.push(c);
            }
        }
        let mut nests: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (h, b) in blocks.iter().enumerate() {
            if !reachable[h] || idom[h] == usize::MAX {
                continue;
            }
            let Some(m) = b.insts.iter().find(|i| (i[0] & 0xffff) == OP_LOOP_MERGE) else {
                continue;
            };
            let after = lbl_to_bi.get(&m[1]).copied().filter(|&a| idom[a] != usize::MAX);
            for (bi, nest) in nests.iter_mut().enumerate() {
                if reachable[bi] && iv.contains(h, bi) && !after.is_some_and(|a| iv.contains(a, bi)) {
                    nest.push(h);
                }
            }
        }
        Cfg { preds, succs, reachable, iv, idom, dom_depth, nests, rpreds }
    }

    #[inline]
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        self.reachable[a] && self.reachable[b] && self.iv.contains(a, b)
    }

    pub(super) fn lca(&self, mut a: usize, mut b: usize) -> usize {
        if !self.reachable[a] {
            return b;
        }
        if !self.reachable[b] {
            return a;
        }
        while self.dom_depth[a] > self.dom_depth[b] {
            a = self.idom[a];
        }
        while self.dom_depth[b] > self.dom_depth[a] {
            b = self.idom[b];
        }
        while a != b {
            let pa = self.idom[a];
            let pb = self.idom[b];
            if pa == usize::MAX || pb == usize::MAX {
                return 0;
            }
            a = pa;
            b = pb;
        }
        a
    }

    /// Walks up `idom` from `tgt` until `nests[tgt]` is a subset of `nests[def_b]`,
    /// guaranteeing we never sink/clone from outside a loop into a deeper loop body.
    pub(super) fn clamp_to_depth(&self, def_b: usize, mut tgt: usize) -> usize {
        while let Some(&extra) = self.nests[tgt].iter().find(|h| !self.nests[def_b].contains(h)) {
            let p = self.idom[extra];
            if p == usize::MAX || p == extra {
                return def_b;
            }
            tgt = p;
        }
        if !self.dominates(def_b, tgt) {
            return def_b;
        }
        tgt
    }

    /// Returns `true` iff every path from the end of `def_b` (after `def_pos`) to the top of `tgt`
    /// is free of `has_kill` blocks (requires `dominates(def_b, tgt)` and `def_b != tgt`).
    pub(super) fn path_kill_free(&self, def_b: usize, tgt: usize, has_kill: &[bool], kill_after: bool) -> bool {
        if def_b == tgt {
            return true;
        }
        if kill_after || !self.dominates(def_b, tgt) {
            return false;
        }
        let mut seen = vec![false; self.preds.len()];
        let mut stack = Vec::new();
        for &p in &self.rpreds[tgt] {
            if p != def_b && !seen[p] {
                seen[p] = true;
                stack.push(p);
            }
        }
        while let Some(u) = stack.pop() {
            if has_kill[u] {
                return false;
            }
            if u == 0 {
                return false;
            }
            for &p in &self.rpreds[u] {
                if p != def_b && !seen[p] {
                    seen[p] = true;
                    stack.push(p);
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct UseSite {
    /// Block where value is effectively live (for `OpPhi`, the predecessor block).
    pub(super) eff_blk: usize,
    /// Instruction index in `eff_blk`, or `END` for an `OpPhi` incoming edge.
    pub(super) eff_inst: usize,
    /// Block actually holding the instruction to rewrite.
    pub(super) inst_blk: usize,
    /// Index of the instruction in `inst_blk`.
    pub(super) inst_idx: usize,
    /// For `OpPhi` uses, the predecessor label whose incoming operand is rewritten; 0 otherwise.
    pub(super) phi_pred_lbl: u32,
}

pub(super) struct Liveness {
    pub(super) def_pos: HashMap<u32, (usize, usize)>,
    pub(super) width: HashMap<u32, u32>,
    pub(super) uses: HashMap<u32, Vec<UseSite>>,
    #[allow(dead_code)] pub(super) top: Vec<u32>,
    #[allow(dead_code)] pub(super) end: Vec<u32>,
    pub(super) peak: Vec<u32>,
    pub(super) live_top: Vec<Vec<u32>>,
}

impl Liveness {
    pub(super) fn compute(blocks: &[Block], cfg: &Cfg, widths: &Widths) -> Liveness {
        let n = blocks.len();
        let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
        let mut def_pos: HashMap<u32, (usize, usize)> = HashMap::new();
        let mut width: HashMap<u32, u32> = HashMap::new();
        let mut order: Vec<u32> = Vec::new();
        for (bi, b) in blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for (ii, iw) in b.insts.iter().enumerate() {
                let op = iw[0] & 0xffff;
                if op == OP_VARIABLE || op == super::guard_spv::OP_LABEL {
                    continue;
                }
                if let Some(id) = super::cull_mesh_slim::def_id_w(iw)
                    && iw.len() >= 2
                {
                    let w = widths_get(widths, iw[1]);
                    def_pos.insert(id, (bi, ii));
                    width.insert(id, w);
                    if w > 0 {
                        order.push(id);
                    }
                }
            }
        }
        let mut uses: HashMap<u32, Vec<UseSite>> = HashMap::new();
        for (bi, b) in blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for (ii, iw) in b.insts.iter().enumerate() {
                if (iw[0] & 0xffff) == OP_PHI {
                    for pair in iw[3..].as_chunks::<2>().0.iter() {
                        let (val, plbl) = (pair[0], pair[1]);
                        if def_pos.contains_key(&val)
                            && let Some(&pb) = lbl_to_bi.get(&plbl)
                            && cfg.reachable[pb]
                        {
                            uses.entry(val).or_default().push(UseSite {
                                eff_blk: pb,
                                eff_inst: END,
                                inst_blk: bi,
                                inst_idx: ii,
                                phi_pred_lbl: plbl,
                            });
                        }
                    }
                } else {
                    let mut tmp = iw[1..].to_vec();
                    let ok = rewrite_values(iw[0] & 0xffff, &mut tmp, |id| {
                        if def_pos.contains_key(&id) {
                            uses.entry(id).or_default().push(UseSite {
                                eff_blk: bi,
                                eff_inst: ii,
                                inst_blk: bi,
                                inst_idx: ii,
                                phi_pred_lbl: 0,
                            });
                        }
                        id
                    });
                    if !ok {
                        for &id in &iw[1..] {
                            if def_pos.contains_key(&id) {
                                uses.entry(id).or_default().push(UseSite {
                                    eff_blk: bi,
                                    eff_inst: ii,
                                    inst_blk: bi,
                                    inst_idx: ii,
                                    phi_pred_lbl: 0,
                                });
                            }
                        }
                    }
                }
            }
        }
        let mut top = vec![0u32; n];
        let mut end = vec![0u32; n];
        let mut live_top: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut live_end: Vec<HashSet<u32>> = vec![HashSet::new(); n];
        let mut seen_top = vec![false; n];
        let mut seen_end = vec![false; n];
        let mut touched_t = Vec::new();
        let mut touched_e = Vec::new();
        let mut stack = Vec::new();
        for &id in &order {
            let Some(ulist) = uses.get(&id) else { continue };
            let w = width[&id];
            let d = def_pos[&id].0;
            for u in ulist {
                if u.eff_inst == END && !seen_end[u.eff_blk] {
                    seen_end[u.eff_blk] = true;
                    touched_e.push(u.eff_blk);
                }
                if u.eff_blk != d && !seen_top[u.eff_blk] {
                    seen_top[u.eff_blk] = true;
                    touched_t.push(u.eff_blk);
                    stack.push(u.eff_blk);
                }
            }
            while let Some(cb) = stack.pop() {
                for &p in &cfg.rpreds[cb] {
                    if !seen_end[p] {
                        seen_end[p] = true;
                        touched_e.push(p);
                    }
                    if p != d && !seen_top[p] {
                        seen_top[p] = true;
                        touched_t.push(p);
                        stack.push(p);
                    }
                }
            }
            for &b in &touched_t {
                top[b] += w;
                live_top[b].push(id);
                seen_top[b] = false;
            }
            for &b in &touched_e {
                end[b] += w;
                live_end[b].insert(id);
                seen_end[b] = false;
            }
            touched_t.clear();
            touched_e.clear();
        }
        let mut peak = vec![0u32; n];
        for (b, blk) in blocks.iter().enumerate() {
            if !cfg.reachable[b] {
                continue;
            }
            let mut now = end[b];
            let mut set = std::mem::take(&mut live_end[b]);
            let mut pk = now;
            for iw in blk.insts.iter().rev() {
                let op = iw[0] & 0xffff;
                if op == OP_PHI {
                    continue;
                }
                if let Some(id) = super::cull_mesh_slim::def_id_w(iw)
                    && set.remove(&id)
                {
                    now -= width.get(&id).copied().unwrap_or(0);
                }
                let mut tmp = iw[1..].to_vec();
                let mut visit = |id: u32| {
                    if let Some(&w) = width.get(&id).filter(|&&w| w > 0)
                        && set.insert(id)
                    {
                        now += w;
                    }
                    id
                };
                if !rewrite_values(op, &mut tmp, &mut visit) {
                    for &id in &iw[1..] {
                        visit(id);
                    }
                }
                pk = pk.max(now);
            }
            peak[b] = pk.max(top[b]);
        }
        Liveness { def_pos, width, uses, top, end, peak, live_top }
    }

    pub(super) fn max_peak(&self, cfg: &Cfg) -> (usize, u32) {
        let mut best_b = 0usize;
        let mut best_p = 0u32;
        for (b, &p) in self.peak.iter().enumerate() {
            if cfg.reachable[b] && p > best_p {
                best_p = p;
                best_b = b;
            }
        }
        (best_b, best_p)
    }
}

fn widths_get(widths: &Widths, ty: u32) -> u32 {
    widths.word_of(ty)
}

/// Partitions `uses` into `(early, late)`: a use is `late` if `peak_b` lies on some
/// `def_b`-free path to `use.eff_blk` (so keeping `v` alive across `peak_b` serves `late`).
pub(super) fn split_uses(cfg: &Cfg, def_b: usize, peak_b: usize, uses: &[UseSite]) -> (Vec<UseSite>, Vec<UseSite>) {
    let mut early = Vec::new();
    let mut late = Vec::new();
    let mut seen = vec![false; cfg.preds.len()];
    let mut stack = Vec::new();
    let mut touched = Vec::new();
    for &u in uses {
        let mut is_late = u.eff_blk == peak_b;
        if !is_late {
            seen[u.eff_blk] = true;
            touched.push(u.eff_blk);
            stack.push(u.eff_blk);
            while let Some(c) = stack.pop() {
                if c == peak_b {
                    is_late = true;
                    break;
                }
                if c == def_b {
                    continue;
                }
                for &p in &cfg.rpreds[c] {
                    if !seen[p] {
                        seen[p] = true;
                        touched.push(p);
                        stack.push(p);
                    }
                }
            }
            stack.clear();
            for t in touched.drain(..) {
                seen[t] = false;
            }
        }
        if is_late {
            late.push(u);
        } else {
            early.push(u);
        }
    }
    (early, late)
}

/// Computes target block cluster(s) for `late` uses: returns a single clamped LCA if it removes
/// `v` from `peak_b`, otherwise maximal-dominator clusters (up to `max_clusters`).
pub(super) fn choose_targets(
    cfg: &Cfg,
    def_b: usize,
    peak_b: usize,
    late: &[UseSite],
    max_clusters: usize,
) -> Option<Vec<(usize, Vec<UseSite>)>> {
    if late.is_empty() {
        return None;
    }
    let mut lca_b = late[0].eff_blk;
    for u in &late[1..] {
        lca_b = cfg.lca(lca_b, u.eff_blk);
    }
    let clamped = cfg.clamp_to_depth(def_b, lca_b);
    if clamped != def_b && !cfg.dominates(clamped, peak_b) {
        return Some(vec![(clamped, late.to_vec())]);
    }
    // Fall back to maximal-dominator clusters of clamped use blocks.
    let mut uniq: Vec<usize> = late.iter().map(|u| cfg.clamp_to_depth(def_b, u.eff_blk)).collect();
    uniq.sort_unstable();
    uniq.dedup();
    if uniq.iter().any(|&c| c == def_b || cfg.dominates(c, peak_b)) {
        return None;
    }
    // Keep only roots that are not strictly dominated by another candidate in `uniq`.
    let roots: Vec<usize> = uniq
        .iter()
        .copied()
        .filter(|&c| !uniq.iter().any(|&o| o != c && cfg.dominates(o, c)))
        .collect();
    if roots.is_empty() || roots.len() > max_clusters {
        return None;
    }
    let mut groups: Vec<(usize, Vec<UseSite>)> = roots.into_iter().map(|r| (r, Vec::new())).collect();
    for &u in late {
        let cu = cfg.clamp_to_depth(def_b, u.eff_blk);
        // Assign to the first root dominating `cu` (roots are mutually non-dominating).
        let g = groups.iter_mut().find(|(r, _)| cfg.dominates(*r, cu))?;
        g.1.push(u);
    }
    groups.retain(|(_, us)| !us.is_empty());
    Some(groups)
}
