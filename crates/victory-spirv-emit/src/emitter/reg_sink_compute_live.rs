//! CFG, dominators, loop nests, and exact `hoist_gate`-matching liveness for `reg_sink_compute`.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::Intervals;
use super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH,
    rewrite_values,
};
use super::hoist_gate::Widths;

pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
/// Sentinel position indicating a value is read by an `OpPhi` at the end of a predecessor block.
pub(super) const PHI_END: usize = usize::MAX;

/// Parsed single function with CFG, dominance intervals, loop depth, and exact SSA liveness.
pub(super) struct FnIr {
    pub(super) header: Vec<Vec<u32>>,
    pub(super) blocks: Vec<Block>,
    pub(super) label_to_b: HashMap<u32, usize>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>,
    pub(super) idom: Vec<usize>,
    pub(super) dom_depth: Vec<usize>,
    pub(super) iv: Intervals,
    pub(super) loop_depth: Vec<usize>,
    /// Result id -> `(block, inst_idx)` for non-variable, non-label defs inside this function.
    pub(super) def_pos: HashMap<u32, (usize, usize)>,
    /// Result id -> dword width (matches `hoist_gate::Widths`).
    pub(super) def_w: HashMap<u32, u32>,
    /// Result id -> list of `(use_block, use_inst_idx_or_PHI_END)` (deduplicated per site only when queried).
    pub(super) uses: HashMap<u32, Vec<(usize, usize)>>,
    pub(super) live_top: Vec<HashSet<u32>>,
    pub(super) live_end: Vec<HashSet<u32>>,
    pub(super) top_dw: Vec<u32>,
    pub(super) end_dw: Vec<u32>,
    pub(super) peak_dw: Vec<u32>,
}

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) label_words: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
}

#[inline]
pub(super) fn def_of(words: &[u32]) -> Option<u32> {
    let at = defined_id_index((words[0] & 0xffff) as u16)??;
    words.get(1 + at).copied()
}

pub(super) fn for_each_use(words: &[u32], mut f: impl FnMut(u32)) {
    let op = words[0] & 0xffff;
    if op == OP_PHI {
        for pair in words[3..].chunks_exact(2) {
            f(pair[0]);
        }
        return;
    }
    let mut ops = words[1..].to_vec();
    if !rewrite_values(op, &mut ops, |id| {
        f(id);
        id
    }) {
        for &id in &words[1..] {
            f(id);
        }
    }
}

pub(super) fn uses_vec(words: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(words.len().saturating_sub(2));
    for_each_use(words, |id| out.push(id));
    out
}

pub(super) fn merge_insert_at(insts: &[Vec<u32>]) -> usize {
    let mut pos = insts.len().saturating_sub(1);
    if pos > 0 && matches!(insts[pos - 1][0] & 0xffff, OP_SELECTION_MERGE | OP_LOOP_MERGE) {
        pos -= 1;
    }
    pos
}

/// First valid insertion position in block `b` after all `OpPhi` and `OpVariable` instructions.
pub(super) fn first_non_phi_at(insts: &[Vec<u32>]) -> usize {
    insts
        .iter()
        .position(|i| !matches!(i[0] & 0xffff, OP_PHI | OP_VARIABLE))
        .unwrap_or_else(|| insts.len().saturating_sub(1))
}

impl FnIr {
    pub(super) fn parse(fn_insts: &[Vec<u32>], widths: &Widths) -> Option<FnIr> {
        let mut header = Vec::new();
        let mut blocks: Vec<Block> = Vec::new();
        let mut label_to_b = HashMap::new();
        let mut i = 0;
        while i < fn_insts.len() && (fn_insts[i][0] & 0xffff) != OP_LABEL {
            header.push(fn_insts[i].clone());
            i += 1;
        }
        while i < fn_insts.len() {
            let op = fn_insts[i][0] & 0xffff;
            if op == Op::FunctionEnd as u32 {
                break;
            }
            if op != OP_LABEL {
                return None;
            }
            let lbl = fn_insts[i][1];
            let lw = fn_insts[i].clone();
            i += 1;
            let mut insts = Vec::new();
            while i < fn_insts.len() {
                let nop = fn_insts[i][0] & 0xffff;
                if nop == OP_LABEL || nop == Op::FunctionEnd as u32 {
                    break;
                }
                insts.push(fn_insts[i].clone());
                i += 1;
            }
            label_to_b.insert(lbl, blocks.len());
            blocks.push(Block { label: lbl, label_words: lw, insts });
        }
        if blocks.is_empty() {
            return None;
        }
        let n = blocks.len();
        let mut succs = vec![Vec::new(); n];
        let mut preds_all = vec![Vec::new(); n];
        for (b, blk) in blocks.iter().enumerate() {
            let Some(term) = blk.insts.last() else { continue };
            let mut targets = Vec::new();
            match term[0] & 0xffff {
                OP_BRANCH => {
                    if term.len() >= 2 {
                        targets.push(term[1]);
                    }
                }
                OP_BRANCH_CONDITIONAL => {
                    if term.len() >= 4 {
                        targets.push(term[2]);
                        targets.push(term[3]);
                    }
                }
                OP_SWITCH => {
                    if term.len() >= 3 {
                        targets.push(term[2]);
                        let mut k = 4;
                        while k < term.len() {
                            targets.push(term[k]);
                            k += 2;
                        }
                    }
                }
                _ => {}
            }
            for tg in targets {
                if let Some(&tb) = label_to_b.get(&tg)
                    && !succs[b].contains(&tb)
                {
                    succs[b].push(tb);
                    preds_all[tb].push(b);
                }
            }
        }
        let mut reachable = vec![false; n];
        let mut q = VecDeque::new();
        reachable[0] = true;
        q.push_back(0);
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    q.push_back(v);
                }
            }
        }
        let preds: Vec<Vec<usize>> = preds_all
            .into_iter()
            .enumerate()
            .map(|(b, ps)| {
                if reachable[b] {
                    ps.into_iter().filter(|&p| reachable[p]).collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let (iv, children, idom) = Intervals::build(&reachable, &preds);
        let mut dom_depth = vec![0usize; n];
        let mut stk = vec![0usize];
        while let Some(u) = stk.pop() {
            for &c in &children[u] {
                dom_depth[c] = dom_depth[u] + 1;
                stk.push(c);
            }
        }
        // Loop depth per block (number of enclosing structured loops).
        let mut loop_depth = vec![0usize; n];
        for (h, blk) in blocks.iter().enumerate() {
            if !reachable[h] || idom[h] == usize::MAX {
                continue;
            }
            let Some(m) = blk.insts.iter().find(|i| (i[0] & 0xffff) == OP_LOOP_MERGE) else {
                continue;
            };
            let after = label_to_b.get(&m[1]).copied().filter(|&a| idom[a] != usize::MAX);
            for (b, ld) in loop_depth.iter_mut().enumerate() {
                if reachable[b]
                    && idom[b] != usize::MAX
                    && iv.contains(h, b)
                    && !after.is_some_and(|a| iv.contains(a, b))
                {
                    *ld += 1;
                }
            }
        }
        let mut fi = FnIr {
            header,
            blocks,
            label_to_b,
            preds,
            succs,
            reachable,
            idom,
            dom_depth,
            iv,
            loop_depth,
            def_pos: HashMap::new(),
            def_w: HashMap::new(),
            uses: HashMap::new(),
            live_top: vec![HashSet::new(); n],
            live_end: vec![HashSet::new(); n],
            top_dw: vec![0; n],
            end_dw: vec![0; n],
            peak_dw: vec![0; n],
        };
        fi.rebuild_defs_uses(widths);
        fi.rebuild_all_live();
        Some(fi)
    }

    pub(super) fn rebuild_defs_uses(&mut self, widths: &Widths) {
        self.def_pos.clear();
        self.def_w.clear();
        self.uses.clear();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !self.reachable[b] {
                continue;
            }
            for (k, inst) in blk.insts.iter().enumerate() {
                let op = inst[0] & 0xffff;
                if op != OP_VARIABLE
                    && let Some(id) = def_of(inst)
                {
                    self.def_pos.insert(id, (b, k));
                    self.def_w.insert(id, widths.type_width(inst[1]));
                }
            }
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if !self.reachable[b] {
                continue;
            }
            for (k, inst) in blk.insts.iter().enumerate() {
                if (inst[0] & 0xffff) == OP_PHI {
                    for pair in inst[3..].chunks_exact(2) {
                        if self.def_pos.contains_key(&pair[0])
                            && let Some(&p) = self.label_to_b.get(&pair[1])
                            && self.reachable[p]
                        {
                            self.uses.entry(pair[0]).or_default().push((p, PHI_END));
                        }
                    }
                } else {
                    for_each_use(inst, |id| {
                        if self.def_pos.contains_key(&id) {
                            self.uses.entry(id).or_default().push((b, k));
                        }
                    });
                }
            }
        }
    }

    /// Computes `(live_top_blocks, live_end_blocks)` for `id` defined in `def_b` with `use_sites`.
    pub(super) fn live_blocks(
        &self,
        def_b: usize,
        use_sites: impl Iterator<Item = (usize, usize)>,
    ) -> (HashSet<usize>, HashSet<usize>) {
        let mut top = HashSet::new();
        let mut end = HashSet::new();
        let mut todo = Vec::new();
        for (b, at) in use_sites {
            if !self.reachable[b] {
                continue;
            }
            if at == PHI_END {
                end.insert(b);
            }
            if b != def_b && top.insert(b) {
                todo.push(b);
            }
        }
        while let Some(b) = todo.pop() {
            for &p in &self.preds[b] {
                end.insert(p);
                if p != def_b && top.insert(p) {
                    todo.push(p);
                }
            }
        }
        (top, end)
    }

    pub(super) fn rebuild_all_live(&mut self) {
        let n = self.blocks.len();
        self.live_top = vec![HashSet::new(); n];
        self.live_end = vec![HashSet::new(); n];
        self.top_dw = vec![0; n];
        self.end_dw = vec![0; n];
        for (&id, ulist) in &self.uses {
            let w = self.def_w.get(&id).copied().unwrap_or(0);
            if w == 0 {
                continue;
            }
            let d = self.def_pos[&id].0;
            let (top, end) = self.live_blocks(d, ulist.iter().copied());
            for b in top {
                if self.live_top[b].insert(id) {
                    self.top_dw[b] += w;
                }
            }
            for b in end {
                if self.live_end[b].insert(id) {
                    self.end_dw[b] += w;
                }
            }
        }
        for b in 0..n {
            self.recompute_block_peak(b);
        }
    }

    pub(super) fn recompute_block_peak(&mut self, b: usize) {
        if !self.reachable[b] {
            self.peak_dw[b] = 0;
            return;
        }
        let mut cur = self.end_dw[b];
        let mut set = self.live_end[b].clone();
        let mut peak = cur;
        for inst in self.blocks[b].insts.iter().rev() {
            if (inst[0] & 0xffff) == OP_PHI {
                continue;
            }
            if let Some(id) = def_of(inst)
                && set.remove(&id)
            {
                cur -= self.def_w.get(&id).copied().unwrap_or(0);
            }
            for_each_use(inst, |id| {
                if let Some(&w) = self.def_w.get(&id).filter(|&&w| w > 0)
                    && set.insert(id)
                {
                    cur += w;
                }
            });
            peak = peak.max(cur);
        }
        self.peak_dw[b] = peak.max(self.top_dw[b]);
    }

    /// Dominator-tree LCA of `a` and `b`.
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
            a = self.idom[a];
            b = self.idom[b];
        }
        a
    }

    #[inline]
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        self.reachable[a] && self.reachable[b] && self.iv.contains(a, b)
    }

    pub(super) fn max_peak(&self) -> u32 {
        self.peak_dw.iter().copied().max().unwrap_or(0)
    }

    /// Removes `id` from `live_top`/`live_end` across `top`/`end`.
    pub(super) fn unbook_live(&mut self, id: u32, w: u32, top: &HashSet<usize>, end: &HashSet<usize>) {
        if w == 0 {
            return;
        }
        for &b in top {
            if self.live_top[b].remove(&id) {
                self.top_dw[b] -= w;
            }
        }
        for &b in end {
            if self.live_end[b].remove(&id) {
                self.end_dw[b] -= w;
            }
        }
    }

    /// Adds `id` into `live_top`/`live_end` across `top`/`end`.
    pub(super) fn book_live(&mut self, id: u32, w: u32, top: &HashSet<usize>, end: &HashSet<usize>) {
        if w == 0 {
            return;
        }
        for &b in top {
            if self.live_top[b].insert(id) {
                self.top_dw[b] += w;
            }
        }
        for &b in end {
            if self.live_end[b].insert(id) {
                self.end_dw[b] += w;
            }
        }
    }

    /// Recomputes `uses` entries for all instructions in block `b` only? No: for a single rewritten block,
    /// callers keep `def_pos`/`def_w`/`uses` in sync with explicit updates or call `rebuild_defs_uses`.
    pub(super) fn emit_words(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for h in &self.header {
            out.extend_from_slice(h);
        }
        for blk in &self.blocks {
            out.extend_from_slice(&blk.label_words);
            for inst in &blk.insts {
                out.extend_from_slice(inst);
            }
        }
        out.push((1u32 << 16) | (Op::FunctionEnd as u32));
        out
    }

    pub(super) fn inst_count(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }
}
