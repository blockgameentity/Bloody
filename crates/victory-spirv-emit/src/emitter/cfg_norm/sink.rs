//! Transform 4 (extended retry only): sink a shared tail behind a flag.
//!
//! A *cross-arm join* `t` is entered from arms of different selections and is
//! the merge of none of them (`if (a) { if (b) goto t; } else { if (c) goto t;
//! } ... t: tail; p:`). Transform 3 clones `t` per arm, but only up to
//! [`super::MAX_SPLIT_REGION_INSTS`]: a tail that is most of a pixel shader
//! (`PS_VehicleLiveryOffOnlyDeferred`, `PS_PropFoliageDeferredTo_GBuffer`) is
//! left, `spirv-val` refuses the nesting ("exits the selection ... not via a
//! structured exit") and the program runs as the per-lane state machine.
//!
//! Instead, with `d = idom(t)` and `p = ipdom(d)`: every edge `u -> t` becomes
//! `u -> set(flag = 1) -> test`, every other edge from `d`'s region into `p`
//! becomes `-> test`, and `test` is `if flag { flag = 0; t } else { p }`. The
//! tail then hangs off `test`, which `d`'s region merges into, and flows on to
//! `p` as before. Nothing is duplicated, and each path runs the same blocks in
//! the same order.

use std::collections::{BTreeSet};
use victory_spirv::det::{HashMap};

use super::{NormCfg, NormKind, NormNode};
use crate::emitter::cfg_graph::{
    dominated_by, reducible_by, loops_by,
    reachable_from_entry, reachable_preds,
};

/// For every node below `n`, the header of the innermost natural loop holding it (one table per pass: asking the
/// loop map per node was a scan of every loop body, thousands of times a pass).
fn innermost_table(loops: &HashMap<usize, BTreeSet<usize>>, n: usize) -> Vec<Option<usize>> {
    let mut order: Vec<(usize, usize)> = loops.iter().map(|(&h, body)| (body.len(), h)).collect();
    order.sort_unstable();
    let mut out = vec![None; n];
    for (_, h) in order {
        for &x in &loops[&h] {
            if x < n && out[x].is_none() {
                out[x] = Some(h);
            }
        }
    }
    out
}

impl NormCfg {
    /// Sinks cross-arm joins behind a flag (see the module docs). A pass analyses the graph once and applies every sink whose tail node `t` and merge `p` no earlier sink of the pass used (nested regions are independent: a sink only rewrites edges into its own `p` and `t`), so the passes needed follow the nesting of shared merges, not the number of joins.
    pub(super) fn sink_shared_tails(&mut self) {
        for _ in 0..self.passes {
            if !self.sink_one() {
                return;
            }
        }
    }

    /// One batched pass; `false` when there was nothing (left) to sink.
    fn sink_one(&mut self) -> bool {
        let succs = self.succs_vec();
        let n = succs.len();
        let reach = reachable_from_entry(&succs);
        let preds = reachable_preds(&succs, &reach);
        let (dom, children, idoms) = crate::emitter::cfg_dom::Intervals::build(&reach, &preds);
        if !reducible_by(&succs, &reach, |h, u| dom.contains(h, u)) {
            return false;
        }
        let (post, parents) = crate::emitter::cfg_dom::Post::build(&succs, &reach);
        let loops = loops_by(&succs, &reach, &preds, |h, u| dom.contains(h, u));
        // A join that is some selection's own merge nests already.
        let merges: BTreeSet<usize> = (0..n)
            .filter(|&h| reach[h] && succs[h].len() >= 2)
            .filter_map(|h| parents[h].filter(|&m| h != m && dom.contains(h, m)))
            .collect();
        let mut touched = vec![false; n];
        // Sinks of one pass that share a region head and merge have disjoint tails: they are applied together (one test chain, so a
        // tail still flows straight to `p`). A region holds hundreds of them in a big shader.
        let mut groups: HashMap<(usize, usize), usize> = HashMap::default();
        let mut pending: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        // Keep the group and selector of each accepted tail. The closure
        // walk below already visits every node of the tail up to p.
        let mut owner = vec![(usize::MAX, 0usize); n];
        let inner = innermost_table(&loops, n);
        let mut mark = vec![usize::MAX; n];
        let mut no_join: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
        let mut changed = false;
        for t in 0..n {
            if !reach[t]
                || preds[t].len() < 2
                || loops.contains_key(&t)
                || merges.contains(&t)
                || (self.nodes[t].has_barrier && !self.sink_barriers)
            {
                continue;
            }
            if t == 0 {
                continue;
            }
            let d = idoms[t];
            let Some(p) = parents[d] else {
                continue;
            };
            if p == t || !post.contains(p, t) {
                continue;
            }
            let grouped = groups.contains_key(&(d, p));
            if !grouped && (touched[p] || touched[t]) {
                continue;
            }
            if d == p || !dom.contains(d, p) {
                // `p` also has predecessors outside `d`'s region: give the region
                // a join of its own to merge at (next pass sinks behind it).
                if no_join.contains(&(d, p)) {
                    continue;
                }
                if self.join_before(d, p, &children, &loops, &inner) {
                    touched[p] = true;
                    changed = true;
                } else {
                    // The answer depends on (d, p) alone (and the cap): asking again per tail rebuilt the region each time.
                    no_join.insert((d, p));
                }
                continue;
            }
            let lp = inner[d];
            if inner[t] != lp || inner[p] != lp {
                continue;
            }
            // The tail's own region (from `t` up to `p`) must be `t`'s alone:
            // a block it shares with the rest of `d`'s region would then be
            // reached both before and after `test`.
            let mut visited: Vec<usize> = Vec::new();
            let mut stack = vec![t];
            let mut closed = true;
            while let Some(u) = stack.pop() {
                if mark[u] == t {
                    continue;
                }
                mark[u] = t;
                visited.push(u);
                if owner[u].0 != usize::MAX || (u != t && !dom.contains(t, u)) {
                    closed = false;
                    break;
                }
                for &s in &succs[u] {
                    if s != p && mark[s] != t {
                        stack.push(s);
                    }
                }
            }
            if !closed || self.nodes.len() + preds[t].len() + 2 > self.cap {
                continue;
            }
            let g = *groups.entry((d, p)).or_insert_with(|| {
                pending.push((d, p, Vec::new()));
                pending.len() - 1
            });
            let k = pending[g].2.len();
            pending[g].2.push(t);
            for &u in &visited {
                owner[u] = (g, k);
            }
            touched[p] = true;
            touched[t] = true;
            changed = true;
        }
        for (g, (d, p, ts)) in pending.into_iter().enumerate() {
            let tail_of = |u: usize| owner.get(u).and_then(|&(group, k)| (group == g).then_some(k));
            self.sink(&ts, &dominated_by(&children, d), p, tail_of);
        }
        changed
    }

    /// `p` is the merge of `d`'s region but has predecessors outside it, so
    /// `d` does not dominate it (a SPIR-V header must dominate its merge).
    /// Routes every edge of `region` (`d` and what it dominates) into `p`
    /// through a fresh node that `d` does dominate; `false` when that changes
    /// nothing or is not allowed.
    fn join_before(
        &mut self,
        d: usize,
        p: usize,
        children: &[Vec<usize>],
        loops: &HashMap<usize, BTreeSet<usize>>,
        inner: &[Option<usize>],
    ) -> bool {
        if loops.contains_key(&p) || inner[d] != inner[p] || self.nodes.len() + 1 > self.cap {
            return false;
        }
        let region = dominated_by(children, d);
        if !region.iter().any(|&u| self.nodes[u].succs.contains(&p)) {
            return false;
        }
        // A region that also leaves through other nodes is not closed on `p`: a join before `p` would not make it a
        // construct, and the next pass would only add another.
        let inside: BTreeSet<usize> = region.iter().copied().collect();
        if region.iter().any(|&u| self.nodes[u].succs.iter().any(|s| *s != p && !inside.contains(s))) {
            return false;
        }
        let join = self.nodes.len();
        // A jump is a store to a variable nobody reads.
        let var_idx = self.num_exit_vars;
        self.num_exit_vars += 1;
        self.nodes.push(NormNode { kind: NormKind::SetExitVar { var_idx, val: 0 }, succs: vec![p], inst_cost: 1, has_barrier: false });
        for u in region {
            for s in self.nodes[u].succs.iter_mut() {
                if *s == p {
                    *s = join;
                }
            }
        }
        true
    }

    /// Rewrites the graph for the cross-arm joins `ts` of one region head `d`
    /// and merge `p` (checked by [`Self::sink_one`]; their tails are disjoint
    /// and each flows only into itself or `p`, so a path runs at most one).
    /// One selector per group suffices: every incoming edge selects at
    /// most one disjoint tail. Zero means no tail. Clear the selector
    /// before entering the selected tail so the next trip starts at zero.
    fn sink(&mut self, ts: &[usize], region: &[usize], p: usize, tail_of: impl Fn(usize) -> Option<usize>) {
        let node = |kind, succs| NormNode { kind, succs, inst_cost: 1, has_barrier: false };
        let base = self.num_exit_vars;
        self.num_exit_vars += 1;
        // test_k = tests + k; the chain ends at `p`.
        let tests = self.nodes.len();
        for k in 0..ts.len() {
            let reset = tests + ts.len() + k;
            let next = if k + 1 < ts.len() { tests + k + 1 } else { p };
            self.nodes.push(node(NormKind::TestExitVar { var_idx: base, val: (k + 1) as i32 }, vec![reset, next]));
        }
        // The reset nodes follow the tests.
        for &t in ts {
            self.nodes.push(node(NormKind::SetExitVar { var_idx: base, val: 0 }, vec![t]));
        }
        for &u in region {
            if let Some(k) = tail_of(u) {
                // A tail ends in the tests after its own, so each test is an `if` that merges at the next.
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
                    self.nodes.push(node(NormKind::SetExitVar { var_idx: base, val: (k + 1) as i32 }, vec![tests]));
                    self.nodes[u].succs[slot] = set;
                }
            }
        }
    }
}

impl NormCfg {
    /// Gives every predecessor of an exit-variable setter a copy of its own.
    ///
    /// A setter is the first block of a break: the selection that breaks must
    /// contain it, which a setter reached from two places (an arm and the clone
    /// of that arm made by the join splitting) is not dominated by either.
    pub(super) fn unshare_setters(&mut self) {
        let succs = self.succs_vec();
        let reach = reachable_from_entry(&succs);
        let preds = reachable_preds(&succs, &reach);
        for t in 0..succs.len() {
            if !reach[t]
                || preds[t].len() < 2
                || !matches!(self.nodes[t].kind, NormKind::SetExitVar { .. })
            {
                continue;
            }
            for &p in preds[t].iter().skip(1) {
                if self.nodes.len() >= self.cap {
                    return;
                }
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
