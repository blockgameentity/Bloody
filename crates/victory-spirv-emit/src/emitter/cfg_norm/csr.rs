//! Reusable flat-CSR CFG, dominator tree, post-dominator tree, and natural-loop
//! scratch buffers for [`super::NormCfg`] and [`super::sink`].
//!
//! Eliminates all per-iteration `Vec<Vec<usize>>`, `BTreeSet`, and `HashSet`
//! allocations while preserving exact node ordering and tie-breaking.

use super::NormNode;

pub(super) const NONE: u32 = u32::MAX;

#[derive(Default)]
pub(super) struct CsrCfg {
    pub n: usize,
    pub succ_off: Vec<u32>,
    pub succ_dst: Vec<u32>,
    pub reach: Vec<bool>,
    pub pred_cnt: Vec<u32>,
    pub pred_off: Vec<u32>,
    pub pred_dst: Vec<u32>,
    pred_cur: Vec<u32>,
    last_pred: Vec<u32>,
    last_pred_epoch: Vec<u32>,
    epoch: u32,
    queue: Vec<u32>,
}

impl CsrCfg {
    pub fn rebuild(&mut self, nodes: &[NormNode]) {
        let n = nodes.len();
        self.n = n;
        self.succ_off.clear();
        self.succ_off.reserve(n + 1);
        self.succ_dst.clear();
        self.succ_off.push(0);
        for node in nodes {
            for &s in &node.succs {
                self.succ_dst.push(s as u32);
            }
            self.succ_off.push(self.succ_dst.len() as u32);
        }

        // Reachability BFS from node 0 using a flat queue.
        self.reach.clear();
        self.reach.resize(n, false);
        if n == 0 {
            self.pred_off.clear();
            self.pred_off.push(0);
            self.pred_dst.clear();
            return;
        }
        self.queue.clear();
        self.reach[0] = true;
        self.queue.push(0);
        let mut head = 0usize;
        while head < self.queue.len() {
            let u = self.queue[head] as usize;
            head += 1;
            let s = self.succ_off[u] as usize;
            let e = self.succ_off[u + 1] as usize;
            for &vu in &self.succ_dst[s..e] {
                let v = vu as usize;
                if v < n && !self.reach[v] {
                    self.reach[v] = true;
                    self.queue.push(vu);
                }
            }
        }

        // Deduplicated reachable predecessors in ascending `u` order (O(V+E)).
        self.pred_cnt.clear();
        self.pred_cnt.resize(n, 0);
        if self.last_pred.len() < n {
            self.last_pred.resize(n, NONE);
            self.last_pred_epoch.resize(n, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.last_pred_epoch[..n].fill(0);
            self.epoch = 1;
        }
        let ep = self.epoch;
        for u in 0..n {
            if !self.reach[u] {
                continue;
            }
            let u32_ = u as u32;
            let s = self.succ_off[u] as usize;
            let e = self.succ_off[u + 1] as usize;
            for &vu in &self.succ_dst[s..e] {
                let v = vu as usize;
                if self.reach[v] && (self.last_pred_epoch[v] != ep || self.last_pred[v] != u32_) {
                    self.last_pred_epoch[v] = ep;
                    self.last_pred[v] = u32_;
                    self.pred_cnt[v] += 1;
                }
            }
        }
        self.pred_off.clear();
        self.pred_off.reserve(n + 1);
        self.pred_off.push(0);
        for v in 0..n {
            self.pred_off.push(self.pred_off[v] + self.pred_cnt[v]);
        }
        let ne = self.pred_off[n] as usize;
        self.pred_dst.resize(ne, 0);
        self.pred_cur.clear();
        self.pred_cur.extend_from_slice(&self.pred_off[..n]);
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.last_pred_epoch[..n].fill(0);
            self.epoch = 1;
        }
        let ep = self.epoch;
        for u in 0..n {
            if !self.reach[u] {
                continue;
            }
            let u32_ = u as u32;
            let s = self.succ_off[u] as usize;
            let e = self.succ_off[u + 1] as usize;
            for &vu in &self.succ_dst[s..e] {
                let v = vu as usize;
                if self.reach[v] && (self.last_pred_epoch[v] != ep || self.last_pred[v] != u32_) {
                    self.last_pred_epoch[v] = ep;
                    self.last_pred[v] = u32_;
                    let pos = self.pred_cur[v] as usize;
                    self.pred_cur[v] += 1;
                    self.pred_dst[pos] = u32_;
                }
            }
        }
    }

    #[inline]
    pub fn succs(&self, u: usize) -> &[u32] {
        &self.succ_dst[self.succ_off[u] as usize..self.succ_off[u + 1] as usize]
    }

    #[inline]
    pub fn preds(&self, u: usize) -> &[u32] {
        &self.pred_dst[self.pred_off[u] as usize..self.pred_off[u + 1] as usize]
    }

    pub fn is_reducible(&self, dom: &DomCsr, state: &mut Vec<u8>, stack: &mut Vec<(u32, u32)>) -> bool {
        let n = self.n;
        if n == 0 {
            return true;
        }
        state.clear();
        state.resize(n, 0);
        stack.clear();
        state[0] = 1;
        stack.push((0, self.succ_off[0]));
        while let Some(top) = stack.last_mut() {
            let u = top.0 as usize;
            let end = self.succ_off[u + 1];
            if top.1 < end {
                let cur = top.1 as usize;
                top.1 = (cur + 1) as u32;
                let v = self.succ_dst[cur] as usize;
                if !self.reach[v] || dom.contains(v, u) {
                    continue;
                }
                if state[v] == 1 {
                    return false;
                }
                if state[v] == 0 {
                    state[v] = 1;
                    stack.push((v as u32, self.succ_off[v]));
                }
            } else {
                state[u] = 2;
                stack.pop();
            }
        }
        true
    }
}

#[derive(Default)]
pub(super) struct DomCsr {
    pub idom: Vec<u32>,
    spans: Vec<(u32, u32)>,
    child_cnt: Vec<u32>,
    pub child_off: Vec<u32>,
    child_cur: Vec<u32>,
    pub child_dst: Vec<u32>,
    fwd_cnt: Vec<u32>,
    fwd_off: Vec<u32>,
    fwd_cur: Vec<u32>,
    fwd_dst: Vec<u32>,
    seen: Vec<u32>,
    seen_epoch: u32,
    stack: Vec<(u32, u32)>,
    order: Vec<u32>,
    rpo: Vec<u32>,
    dfs: Vec<(u32, bool)>,
}

impl DomCsr {
    pub fn build(&mut self, cfg: &CsrCfg) {
        let n = cfg.n;
        self.idom.clear();
        self.spans.clear();
        self.child_off.clear();
        self.child_dst.clear();
        if n == 0 {
            self.child_off.push(0);
            return;
        }
        // Build forward edges from reachable preds (ignoring edges into entry 0).
        self.fwd_cnt.clear();
        self.fwd_cnt.resize(n, 0);
        for v in 1..n {
            if !cfg.reach[v] {
                continue;
            }
            for &pu in cfg.preds(v) {
                self.fwd_cnt[pu as usize] += 1;
            }
        }
        self.fwd_off.clear();
        self.fwd_off.reserve(n + 1);
        self.fwd_off.push(0);
        for i in 0..n {
            self.fwd_off.push(self.fwd_off[i] + self.fwd_cnt[i]);
        }
        self.fwd_cur.clear();
        self.fwd_cur.extend_from_slice(&self.fwd_off[..n]);
        self.fwd_dst.resize(self.fwd_off[n] as usize, 0);
        for v in 1..n {
            if !cfg.reach[v] {
                continue;
            }
            let v32 = v as u32;
            for &pu in cfg.preds(v) {
                let p = pu as usize;
                let pos = self.fwd_cur[p] as usize;
                self.fwd_cur[p] += 1;
                self.fwd_dst[pos] = v32;
            }
        }

        // Iterative RPO from 0.
        if self.seen.len() < n {
            self.seen.resize(n, 0);
        }
        self.seen_epoch = self.seen_epoch.wrapping_add(1);
        if self.seen_epoch == 0 {
            self.seen[..n].fill(0);
            self.seen_epoch = 1;
        }
        let ep = self.seen_epoch;
        self.order.clear();
        self.stack.clear();
        self.seen[0] = ep;
        self.stack.push((0, self.fwd_off[0]));
        while let Some(top) = self.stack.last_mut() {
            let u = top.0 as usize;
            let end = self.fwd_off[u + 1];
            if top.1 < end {
                let cur = top.1 as usize;
                top.1 = (cur + 1) as u32;
                let v = self.fwd_dst[cur];
                if self.seen[v as usize] != ep {
                    self.seen[v as usize] = ep;
                    self.stack.push((v, self.fwd_off[v as usize]));
                }
            } else {
                self.order.push(top.0);
                self.stack.pop();
            }
        }
        self.order.reverse();

        self.rpo.clear();
        self.rpo.resize(n, NONE);
        for (k, &u) in self.order.iter().enumerate() {
            self.rpo[u as usize] = k as u32;
        }
        self.idom.resize(n, NONE);
        self.idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &vu in self.order.iter().skip(1) {
                let v = vu as usize;
                let mut new = NONE;
                for &pu in cfg.preds(v) {
                    if self.idom[pu as usize] == NONE {
                        continue;
                    }
                    new = if new == NONE {
                        pu
                    } else {
                        intersect(&self.idom, &self.rpo, pu, new)
                    };
                }
                if new != NONE && self.idom[v] != new {
                    self.idom[v] = new;
                    changed = true;
                }
            }
        }

        // CSR dominator tree children + Euler-tour intervals.
        build_csr_children(n, &self.idom, &mut self.child_cnt, &mut self.child_off, &mut self.child_cur, &mut self.child_dst);
        build_spans(n, 0, &self.child_off, &self.child_dst, &mut self.spans, &mut self.dfs);
    }

    #[inline]
    pub fn contains(&self, h: usize, u: usize) -> bool {
        let (s, e) = self.spans[h];
        let us = self.spans[u].0;
        us >= s && us < e
    }

    #[inline]
    pub fn children(&self, u: usize) -> &[u32] {
        &self.child_dst[self.child_off[u] as usize..self.child_off[u + 1] as usize]
    }

    pub fn dominated_by(&self, h: usize, out: &mut Vec<usize>, sort: bool) {
        out.clear();
        out.push(h);
        let mut i = 0usize;
        while i < out.len() {
            let u = out[i];
            i += 1;
            for &cu in self.children(u) {
                out.push(cu as usize);
            }
        }
        if sort {
            out.sort_unstable();
        }
    }
}

#[inline]
pub(super) fn intersect(idom: &[u32], rpo: &[u32], mut a: u32, mut b: u32) -> u32 {
    while a != b {
        while rpo[a as usize] > rpo[b as usize] {
            a = idom[a as usize];
        }
        while rpo[b as usize] > rpo[a as usize] {
            b = idom[b as usize];
        }
    }
    a
}

fn build_csr_children(
    n: usize,
    idom: &[u32],
    child_cnt: &mut Vec<u32>,
    child_off: &mut Vec<u32>,
    child_cur: &mut Vec<u32>,
    child_dst: &mut Vec<u32>,
) {
    child_cnt.clear();
    child_cnt.resize(n, 0);
    for (v, &d) in idom.iter().enumerate().skip(1) {
        if d != NONE {
            child_cnt[d as usize] += 1;
        }
        let _ = v;
    }
    child_off.clear();
    child_off.reserve(n + 1);
    child_off.push(0);
    for i in 0..n {
        child_off.push(child_off[i] + child_cnt[i]);
    }
    child_cur.clear();
    child_cur.extend_from_slice(&child_off[..n]);
    child_dst.resize(child_off[n] as usize, 0);
    for (v, &d) in idom.iter().enumerate().skip(1) {
        if d != NONE {
            let dp = d as usize;
            let pos = child_cur[dp] as usize;
            child_cur[dp] += 1;
            child_dst[pos] = v as u32;
        }
    }
}

pub(super) fn build_spans(
    n: usize,
    root: usize,
    child_off: &[u32],
    child_dst: &[u32],
    spans: &mut Vec<(u32, u32)>,
    stack: &mut Vec<(u32, bool)>,
) {
    spans.clear();
    spans.resize(n, (NONE, NONE));
    stack.clear();
    if n != 0 {
        stack.push((root as u32, false));
    }
    let mut next = 0u32;
    while let Some((u, closing)) = stack.pop() {
        if closing {
            spans[u as usize].1 = next;
        } else {
            spans[u as usize].0 = next;
            next += 1;
            stack.push((u, true));
            let s = child_off[u as usize] as usize;
            let e = child_off[u as usize + 1] as usize;
            for &v in &child_dst[s..e] {
                stack.push((v, false));
            }
        }
    }
}
