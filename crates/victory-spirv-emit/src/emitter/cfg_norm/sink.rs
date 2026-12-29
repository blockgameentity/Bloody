//! Transform 4 (extended retry only): sink a shared tail behind a flag.
//!
//! Uses flat CSR CFG/dominator/post-dominator/loop analyses and generation-
//! stamped scratch buffers reused across all iterations so even a 125-round
//! sink over a 15,000-block shader performs virtually zero heap allocations.

use victory_spirv::det::{HashMap, HashSet};

use super::csr::{CsrCfg, DomCsr};
use super::csr_post::{LoopCsr, PostCsr};
use super::{NormCfg, NormKind, NormNode};

const NONE: u32 = u32::MAX;

#[derive(Default)]
struct SinkScratch {
    merges: Vec<u32>,
    merge_epoch: u32,
    touched: Vec<u32>,
    touch_epoch: u32,
    owner_g: Vec<u32>,
    owner_k: Vec<u32>,
    mark: Vec<u32>,
    mark_epoch: u32,
    inside: Vec<u32>,
    inside_epoch: u32,
    groups: HashMap<(usize, usize), usize>,
    pending: Vec<(usize, usize, Vec<usize>)>,
    no_join: HashSet<(usize, usize)>,
    visited: Vec<usize>,
    stack: Vec<usize>,
    region: Vec<usize>,
    free_ts: Vec<Vec<usize>>,
}

impl SinkScratch {
    fn reset_round(&mut self, n: usize) {
        if self.merges.len() < n {
            self.merges.resize(n, 0);
            self.touched.resize(n, 0);
            self.owner_g.resize(n, NONE);
            self.owner_k.resize(n, 0);
            self.mark.resize(n, 0);
            self.inside.resize(n, 0);
        }
        self.merge_epoch = self.merge_epoch.wrapping_add(1);
        if self.merge_epoch == 0 {
            self.merges[..n].fill(0);
            self.merge_epoch = 1;
        }
        self.touch_epoch = self.touch_epoch.wrapping_add(1);
        if self.touch_epoch == 0 {
            self.touched[..n].fill(0);
            self.touch_epoch = 1;
        }
        self.owner_g[..n].fill(NONE);
        self.groups.clear();
        for (_, _, ts) in self.pending.drain(..) {
            self.free_ts.push(ts);
        }
        self.no_join.clear();
    }

    #[inline]
    fn next_mark(&mut self, n: usize) -> u32 {
        self.mark_epoch = self.mark_epoch.wrapping_add(1);
        if self.mark_epoch == 0 {
            self.mark[..n].fill(0);
            self.mark_epoch = 1;
        }
        self.mark_epoch
    }

    #[inline]
    fn next_inside(&mut self, n: usize) -> u32 {
        self.inside_epoch = self.inside_epoch.wrapping_add(1);
        if self.inside_epoch == 0 {
            self.inside[..n].fill(0);
            self.inside_epoch = 1;
        }
        self.inside_epoch
    }
}

impl NormCfg {
    /// Sinks cross-arm joins behind a flag (see the module docs).
    pub(super) fn sink_shared_tails(
        &mut self,
        csr: &mut CsrCfg,
        dom: &mut DomCsr,
        post: &mut PostCsr,
        loops: &mut LoopCsr,
        red_state: &mut Vec<u8>,
        red_stack: &mut Vec<(u32, u32)>,
    ) {
        let mut sc = SinkScratch::default();
        for _ in 0..self.passes {
            if !self.sink_one(csr, dom, post, loops, red_state, red_stack, &mut sc) {
                return;
            }
        }
    }

    /// One batched pass; `false` when there was nothing (left) to sink.
    #[allow(clippy::too_many_arguments)]
    fn sink_one(
        &mut self,
        csr: &mut CsrCfg,
        dom: &mut DomCsr,
        post: &mut PostCsr,
        loops: &mut LoopCsr,
        red_state: &mut Vec<u8>,
        red_stack: &mut Vec<(u32, u32)>,
        sc: &mut SinkScratch,
    ) -> bool {
        csr.rebuild(&self.nodes);
        let n = csr.n;
        dom.build(csr);
        if !csr.is_reducible(dom, red_state, red_stack) {
            return false;
        }
        post.build(csr);
        loops.build(csr, dom, false);
        sc.reset_round(n);
        let mep = sc.merge_epoch;
        let tep = sc.touch_epoch;

        // A join that is some selection's own merge nests already.
        for h in 0..n {
            if csr.reach[h]
                && csr.succs(h).len() >= 2
                && let Some(m) = post.parent(h)
                && h != m
                && dom.contains(h, m)
            {
                sc.merges[m] = mep;
            }
        }

        let mut changed = false;
        for t in 1..n {
            if !csr.reach[t]
                || csr.preds(t).len() < 2
                || loops.contains_header(t)
                || sc.merges[t] == mep
                || (self.nodes[t].has_barrier && !self.sink_barriers)
            {
                continue;
            }
            let d = dom.idom[t] as usize;
            let Some(p) = post.parent(d) else {
                continue;
            };
            if p == t || !post.contains(p, t) {
                continue;
            }
            let grouped = sc.groups.contains_key(&(d, p));
            if !grouped && (sc.touched[p] == tep || sc.touched[t] == tep) {
                continue;
            }
            if d == p || !dom.contains(d, p) {
                if sc.no_join.contains(&(d, p)) {
                    continue;
                }
                if self.join_before(d, p, dom, loops, sc) {
                    sc.touched[p] = tep;
                    changed = true;
                } else {
                    sc.no_join.insert((d, p));
                }
                continue;
            }
            let lp = loops.inner[d];
            if loops.inner[t] != lp || loops.inner[p] != lp {
                continue;
            }
            // The tail's own region (from `t` up to `p`) must be `t`'s alone.
            let mk = sc.next_mark(n);
            sc.visited.clear();
            sc.stack.clear();
            sc.stack.push(t);
            let mut closed = true;
            while let Some(u) = sc.stack.pop() {
                if sc.mark[u] == mk {
                    continue;
                }
                sc.mark[u] = mk;
                sc.visited.push(u);
                if sc.owner_g[u] != NONE || (u != t && !dom.contains(t, u)) {
                    closed = false;
                    break;
                }
                for &su in csr.succs(u) {
                    let s = su as usize;
                    if s != p && sc.mark[s] != mk {
                        sc.stack.push(s);
                    }
                }
            }
            if !closed || self.nodes.len() + csr.preds(t).len() + 2 > self.cap {
                continue;
            }
            let g = match sc.groups.get(&(d, p)) {
                Some(&g) => g,
                None => {
                    let g = sc.pending.len();
                    let ts = sc.free_ts.pop().unwrap_or_default();
                    sc.pending.push((d, p, ts));
                    sc.groups.insert((d, p), g);
                    g
                }
            };
            let k = sc.pending[g].2.len() as u32;
            sc.pending[g].2.push(t);
            let g32 = g as u32;
            for &u in &sc.visited {
                sc.owner_g[u] = g32;
                sc.owner_k[u] = k;
            }
            sc.touched[p] = tep;
            sc.touched[t] = tep;
            changed = true;
        }
        for g in 0..sc.pending.len() {
            let d = sc.pending[g].0;
            let p = sc.pending[g].1;
            let ts = std::mem::take(&mut sc.pending[g].2);
            let g32 = g as u32;
            dom.dominated_by(d, &mut sc.region, true);
            self.sink(&ts, &sc.region, p, g32, &sc.owner_g, &sc.owner_k);
            sc.pending[g].2 = ts;
            sc.pending[g].2.clear();
        }
        changed
    }

    /// Routes every edge of `d`'s dominated region into `p` through a fresh
    /// join node that `d` dominates; `false` when not allowed or no-op.
    fn join_before(
        &mut self,
        d: usize,
        p: usize,
        dom: &DomCsr,
        loops: &LoopCsr,
        sc: &mut SinkScratch,
    ) -> bool {
        if loops.contains_header(p) || loops.inner[d] != loops.inner[p] || self.nodes.len() + 1 > self.cap {
            return false;
        }
        dom.dominated_by(d, &mut sc.region, false);
        if !sc.region.iter().any(|&u| self.nodes[u].succs.contains(&p)) {
            return false;
        }
        let iep = sc.next_inside(dom.idom.len());
        for &u in &sc.region {
            if u < sc.inside.len() {
                sc.inside[u] = iep;
            }
        }
        if sc.region.iter().any(|&u| {
            self.nodes[u]
                .succs
                .iter()
                .any(|&s| s != p && (s >= sc.inside.len() || sc.inside[s] != iep))
        }) {
            return false;
        }
        let join = self.nodes.len();
        let var_idx = self.num_exit_vars;
        self.num_exit_vars += 1;
        self.nodes.push(NormNode {
            kind: NormKind::SetExitVar { var_idx, val: 0 },
            succs: vec![p],
            inst_cost: 1,
            has_barrier: false,
        });
        for &u in &sc.region {
            for s in self.nodes[u].succs.iter_mut() {
                if *s == p {
                    *s = join;
                }
            }
        }
        true
    }

    /// Rewrites the graph for the cross-arm joins `ts` of one region head `d`
    /// and merge `p`.
    fn sink(
        &mut self,
        ts: &[usize],
        region: &[usize],
        p: usize,
        g32: u32,
        owner_g: &[u32],
        owner_k: &[u32],
    ) {
        let node = |kind, succs| NormNode {
            kind,
            succs,
            inst_cost: 1,
            has_barrier: false,
        };
        let base = self.num_exit_vars;
        self.num_exit_vars += 1;
        let tests = self.nodes.len();
        for k in 0..ts.len() {
            let reset = tests + ts.len() + k;
            let next = if k + 1 < ts.len() { tests + k + 1 } else { p };
            self.nodes.push(node(
                NormKind::TestExitVar {
                    var_idx: base,
                    val: (k + 1) as i32,
                },
                vec![reset, next],
            ));
        }
        for &t in ts {
            self.nodes.push(node(NormKind::SetExitVar { var_idx: base, val: 0 }, vec![t]));
        }
        let tail_of = |u: usize| -> Option<usize> {
            (u < owner_g.len() && owner_g[u] == g32).then(|| owner_k[u] as usize)
        };
        for &u in region {
            if let Some(k) = tail_of(u) {
                if k + 1 < ts.len() {
                    for s in self.nodes[u].succs.iter_mut().filter(|s| **s == p) {
                        *s = tests + k + 1;
                    }
                }
                continue;
            }
            for slot in 0..self.nodes[u].succs.len() {
                let s = self.nodes[u].succs[slot];
                if s == p {
                    self.nodes[u].succs[slot] = tests;
                } else if let Some(k) = tail_of(s).filter(|&k| ts[k] == s) {
                    let set = self.nodes.len();
                    self.nodes.push(node(
                        NormKind::SetExitVar {
                            var_idx: base,
                            val: (k + 1) as i32,
                        },
                        vec![tests],
                    ));
                    self.nodes[u].succs[slot] = set;
                }
            }
        }
    }
}

impl NormCfg {
    /// Gives every predecessor of an exit-variable setter a copy of its own.
    pub(super) fn unshare_setters(&mut self, csr: &mut CsrCfg) {
        csr.rebuild(&self.nodes);
        for t in 0..csr.n {
            if !csr.reach[t]
                || csr.preds(t).len() < 2
                || !matches!(self.nodes[t].kind, NormKind::SetExitVar { .. })
            {
                continue;
            }
            for &pu in csr.preds(t).iter().skip(1) {
                if self.nodes.len() >= self.cap {
                    return;
                }
                let p = pu as usize;
                let copy = self.nodes.len();
                self.nodes.push(self.nodes[t].clone());
                for slot in 0..self.nodes[p].succs.len() {
                    if self.nodes[p].succs[slot] == t {
                        self.nodes[p].succs[slot] = copy;
                    }
                }
            }
        }
    }
}
