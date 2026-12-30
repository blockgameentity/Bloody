//! Dominator sets by immediate dominators (Cooper-Harvey-Kennedy), not by the
//! greatest fixpoint over bitsets.
//!
//! The fixpoint re-ANDed every node's predecessors' full bitsets, in node
//! order, until nothing moved: with a ~14,000-node graph (and up to 4x that
//! once `cfg_norm` has added its exit setters) each round is 10^8 word
//! operations and the number of rounds follows the graph's depth in index
//! order. `cfg_norm::normalize_multi_exit_loops` redoes it for every loop it
//! normalizes (up to 512 times), which made one compute shader
//! (`CS_ScreenProbes_ActivateRays`) spend minutes here. The dominator sets are
//! the same either way (the fixpoint is the unique maximal solution); this
//! finds each node's idom in near-linear time and then fills the sets in
//! reverse post-order, one copy per node.

use super::cfg_graph::set_bit;

/// Dominator bitsets over the reachable nodes of the graph whose reachable
/// predecessor lists are `preds` (entry node `0`). Unreachable nodes get an
/// empty set; node `0` dominates itself only.
#[cfg(test)]
pub(crate) fn dominators(reachable: &[bool], preds: &[Vec<usize>]) -> Vec<Vec<u64>> {
    dominators_with_idom(reachable, preds).0
}

/// [`dominators`] and each reachable node's immediate dominator (`usize::MAX`
/// for unreachable nodes; the entry is its own).
pub(crate) fn dominators_with_idom(
    reachable: &[bool],
    preds: &[Vec<usize>],
) -> (Vec<Vec<u64>>, Vec<usize>) {
    let (idom, order) = forward_tree(reachable, preds);
    let n = reachable.len();
    let words = n.div_ceil(64);
    let mut dom: Vec<Vec<u64>> = vec![Vec::new(); n];
    if n == 0 { return (dom, idom); }
    let mut entry = vec![0u64; words];
    set_bit(&mut entry, 0);
    dom[0] = entry;
    for &v in order.iter().skip(1) {
        let mut s = dom[idom[v]].clone();
        set_bit(&mut s, v);
        dom[v] = s;
    }
    for (i, d) in dom.iter_mut().enumerate() {
        if !reachable[i] || d.is_empty() {
            *d = vec![0u64; words];
        }
    }
    (dom, idom)
}

#[derive(Default)]
struct ForwardScratch {
    succ_cnt: Vec<u32>,
    succ_off: Vec<u32>,
    succ_cur: Vec<u32>,
    succ_dst: Vec<u32>,
    seen: Vec<u32>,
    seen_epoch: u32,
    stack: Vec<(usize, u32)>,
    rpo: Vec<usize>,
}

thread_local! {
    static FWD_SCRATCH: std::cell::RefCell<ForwardScratch> = std::cell::RefCell::new(ForwardScratch::default());
}

fn forward_tree(reachable: &[bool], preds: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
    let n = reachable.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    FWD_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.succ_cnt.clear();
        sc.succ_cnt.resize(n, 0);
        for (v, ps) in preds.iter().enumerate().skip(1) {
            if !reachable[v] {
                continue;
            }
            for &p in ps {
                sc.succ_cnt[p] += 1;
            }
        }
        sc.succ_off.clear();
        sc.succ_off.reserve(n + 1);
        sc.succ_off.push(0);
        for i in 0..n {
            sc.succ_off.push(sc.succ_off[i] + sc.succ_cnt[i]);
        }
        sc.succ_cur.clear();
        sc.succ_cur.extend_from_slice(&sc.succ_off[..n]);
        sc.succ_dst.resize(sc.succ_off[n] as usize, 0);
        for (v, ps) in preds.iter().enumerate().skip(1) {
            if !reachable[v] {
                continue;
            }
            let v32 = v as u32;
            for &p in ps {
                let pos = sc.succ_cur[p] as usize;
                sc.succ_cur[p] += 1;
                sc.succ_dst[pos] = v32;
            }
        }
        if sc.seen.len() < n {
            sc.seen.resize(n, 0);
        }
        sc.seen_epoch = sc.seen_epoch.wrapping_add(1);
        if sc.seen_epoch == 0 {
            sc.seen[..n].fill(0);
            sc.seen_epoch = 1;
        }
        let ep = sc.seen_epoch;
        let mut order: Vec<usize> = Vec::with_capacity(n);
        sc.stack.clear();
        sc.seen[0] = ep;
        sc.stack.push((0, sc.succ_off[0]));
        while let Some(top) = sc.stack.last_mut() {
            let (u, cur) = *top;
            if cur < sc.succ_off[u + 1] {
                top.1 = cur + 1;
                let v = sc.succ_dst[cur as usize] as usize;
                if sc.seen[v] != ep {
                    sc.seen[v] = ep;
                    sc.stack.push((v, sc.succ_off[v]));
                }
            } else {
                order.push(u);
                sc.stack.pop();
            }
        }
        order.reverse();
        sc.rpo.clear();
        sc.rpo.resize(n, usize::MAX);
        for (k, &u) in order.iter().enumerate() {
            sc.rpo[u] = k;
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &v in order.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[v] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        intersect(&idom, &sc.rpo, p, new)
                    };
                }
                if new != usize::MAX && idom[v] != new {
                    idom[v] = new;
                    changed = true;
                }
            }
        }
        (idom, order)
    })
}

/// Immediate dominator of each reachable node (`usize::MAX` for unreachable;
/// entry `0` is its own), without building `O(n^2)` dominator bitsets.
pub(crate) fn idom(reachable: &[bool], preds: &[Vec<usize>]) -> Vec<usize> {
    forward_tree(reachable, preds).0
}

/// Half-open DFS intervals represent an entire dominance relation in O(n)
/// space (`u32` timestamps, 8 bytes/node). Split retries only query membership.
pub(crate) struct Intervals(Vec<(u32, u32)>);

impl Intervals {
    pub(crate) fn build(reach: &[bool], preds: &[Vec<usize>]) -> (Self, Vec<Vec<usize>>, Vec<usize>) {
        let (iv, idom) = Self::build_with_idom(reach, preds);
        let children = dom_children(&idom);
        (iv, children, idom)
    }

    /// [`Self::build`] without allocating per-node `dom_children` vectors.
    pub(crate) fn build_with_idom(reach: &[bool], preds: &[Vec<usize>]) -> (Self, Vec<usize>) {
        if let Some((spans, idom)) = super::hoist_gate_blood::cfg_dom_intervals(reach, preds) {
            return (Self::from_usize_spans(spans), idom);
        }
        let (idom, _) = forward_tree(reach, preds);
        let iv = Self::from_idom(&idom, 0);
        (iv, idom)
    }

    #[cfg(test)]
    pub(super) fn build_slow(reach: &[bool], preds: &[Vec<usize>]) -> (Self, Vec<Vec<usize>>, Vec<usize>) {
        let (idom, _) = forward_tree(reach, preds);
        let iv = Self::from_idom(&idom, 0);
        let children = dom_children(&idom);
        (iv, children, idom)
    }

    fn from_usize_spans(spans: Vec<(usize, usize)>) -> Self {
        Self(
            spans
                .into_iter()
                .map(|(s, e)| if s == usize::MAX { (u32::MAX, u32::MAX) } else { (s as u32, e as u32) })
                .collect(),
        )
    }

    /// Builds Euler-tour intervals using flat CSR children and an iterative DFS.
    fn from_idom(idom: &[usize], root: usize) -> Self {
        let n = idom.len();
        let mut spans = vec![(u32::MAX, u32::MAX); n];
        if n == 0 || idom[root] == usize::MAX {
            return Self(spans);
        }
        FWD_SCRATCH.with(|cell| {
            let sc = &mut *cell.borrow_mut();
            sc.succ_cnt.clear();
            sc.succ_cnt.resize(n, 0);
            for (v, &d) in idom.iter().enumerate() {
                if v != root && d != usize::MAX {
                    sc.succ_cnt[d] += 1;
                }
            }
            sc.succ_off.clear();
            sc.succ_off.reserve(n + 1);
            sc.succ_off.push(0);
            for i in 0..n {
                sc.succ_off.push(sc.succ_off[i] + sc.succ_cnt[i]);
            }
            sc.succ_cur.clear();
            sc.succ_cur.extend_from_slice(&sc.succ_off[..n]);
            sc.succ_dst.resize(sc.succ_off[n] as usize, 0);
            for (v, &d) in idom.iter().enumerate() {
                if v != root && d != usize::MAX {
                    let pos = sc.succ_cur[d] as usize;
                    sc.succ_cur[d] += 1;
                    sc.succ_dst[pos] = v as u32;
                }
            }
            sc.stack.clear();
            let mut next = 1u32;
            spans[root].0 = 0;
            sc.stack.push((root, sc.succ_off[root]));
            while let Some(top) = sc.stack.last_mut() {
                let (u, cur) = *top;
                if cur < sc.succ_off[u + 1] {
                    top.1 = cur + 1;
                    let v = sc.succ_dst[cur as usize] as usize;
                    spans[v].0 = next;
                    next += 1;
                    sc.stack.push((v, sc.succ_off[v]));
                } else {
                    spans[u].1 = next;
                    sc.stack.pop();
                }
            }
        });
        Self(spans)
    }

    #[inline]
    pub(crate) fn contains(&self, h: usize, u: usize) -> bool {
        let (start, end) = self.0[h];
        let x = self.0[u].0;
        x >= start && x < end
    }

    #[inline]
    pub(crate) fn span(&self, u: usize) -> (usize, usize) {
        let (s, e) = self.0[u];
        if s == u32::MAX { (usize::MAX, usize::MAX) } else { (s as usize, e as usize) }
    }
}

/// The dominator tree's child lists, from [`dominators_with_idom`]'s `idom`.
pub(crate) fn dom_children(idom: &[usize]) -> Vec<Vec<usize>> {
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); idom.len()];
    for (v, &d) in idom.iter().enumerate() {
        if v != 0 && d != usize::MAX {
            children[d].push(v);
        }
    }
    children
}

/// Every node `h` dominates (itself included), ascending: the `u` with
/// `reach[u] && bit_is_set(&dom[u], h)`, without scanning all nodes.
#[cfg(test)]
pub(crate) fn dominated_by(children: &[Vec<usize>], h: usize) -> Vec<usize> {
    let mut out = vec![h];
    let mut i = 0;
    while i < out.len() {
        out.extend_from_slice(&children[out[i]]);
        i += 1;
    }
    out.sort_unstable();
    out
}

fn intersect(idom: &[usize], rpo: &[usize], mut a: usize, mut b: usize) -> usize {
    while a != b {
        while rpo[a] > rpo[b] {
            a = idom[a];
        }
        while rpo[b] > rpo[a] {
            b = idom[b];
        }
    }
    a
}

/// Standard post-dominators over reachable blocks using virtual exit `n`, by
/// immediate post-dominators of the reverse graph. A reachable block that
/// cannot reach the exit (an endless loop) has no such tree, so a graph with
/// one takes the greatest fixpoint ([`super::cfg_graph::post_dominators_fixpoint`]).
pub(crate) fn post_dominators(succs: &[Vec<usize>], reachable: &[bool]) -> Vec<Vec<u64>> {
    post_with_parents(succs, reachable).0
}

/// Keep the reverse tree for direct merge queries. Scanning a whole
/// post-dominator set for every branch is quadratic on long chains.
pub(crate) fn post_with_parents(
    succs: &[Vec<usize>], reachable: &[bool],
) -> (Vec<Vec<u64>>, Vec<Option<usize>>) {
    reverse_tree(succs, reachable, true)
}

#[cfg(test)]
pub(crate) fn merge_parents(succs: &[Vec<usize>], reachable: &[bool]) -> Vec<Option<usize>> {
    reverse_tree(succs, reachable, false).1
}

/// A non-terminating region has no reverse tree. Keep its exact fixpoint
/// sets rather than treating an endless loop as a path to the virtual exit.
#[cfg(test)]
pub(crate) enum Post {
    Tree(Intervals),
    Sets(Vec<Vec<u64>>),
}

#[cfg(test)]
impl Post {
    pub(crate) fn build(succs: &[Vec<usize>], reach: &[bool]) -> (Self, Vec<Option<usize>>) {
        let (sets, parents) = reverse_tree(succs, reach, false);
        if !sets.is_empty() { return (Self::Sets(sets), parents); }
        let exit = parents.len();
        let m = exit + 1;
        let mut child_cnt = vec![0u32; m];
        for (u, parent) in parents.iter().enumerate() {
            if reach[u] {
                child_cnt[parent.unwrap_or(exit)] += 1;
            }
        }
        let mut child_off = vec![0u32; m + 1];
        for i in 0..m {
            child_off[i + 1] = child_off[i] + child_cnt[i];
        }
        let mut child_cur = child_off[..m].to_vec();
        let mut child_dst = vec![0u32; child_off[m] as usize];
        for (u, parent) in parents.iter().enumerate() {
            if reach[u] {
                let p = parent.unwrap_or(exit);
                let pos = child_cur[p] as usize;
                child_cur[p] += 1;
                child_dst[pos] = u as u32;
            }
        }
        let mut spans = vec![(u32::MAX, u32::MAX); m];
        let mut stack = vec![(exit, false)];
        let mut next = 0u32;
        while let Some((u, closing)) = stack.pop() {
            if closing {
                spans[u].1 = next;
            } else {
                spans[u].0 = next;
                next += 1;
                stack.push((u, true));
                for &v in &child_dst[child_off[u] as usize..child_off[u + 1] as usize] {
                    stack.push((v as usize, false));
                }
            }
        }
        (Self::Tree(Intervals(spans)), parents)
    }

    pub(crate) fn contains(&self, h: usize, u: usize) -> bool {
        match self {
            Self::Tree(tree) => tree.contains(h, u),
            Self::Sets(sets) => super::cfg_graph::bit_is_set(&sets[u], h),
        }
    }
}

fn reverse_tree(succs: &[Vec<usize>], reachable: &[bool], sets_needed: bool) -> (Vec<Vec<u64>>, Vec<Option<usize>>) {
    let n = succs.len();
    let words = (n + 1).div_ceil(64);
    // Reverse-graph CSR DFS from the exit: its successors are forward predecessors.
    let m = n + 1;
    let mut rev_cnt = vec![0u32; m];
    let mut last_rev = vec![usize::MAX; m];
    for u in (0..n).filter(|&u| reachable[u]) {
        if succs[u].is_empty() && last_rev[n] != u {
            last_rev[n] = u;
            rev_cnt[n] += 1;
        }
        for &t in &succs[u] {
            if last_rev[t] != u {
                last_rev[t] = u;
                rev_cnt[t] += 1;
            }
        }
    }
    let mut rev_off = vec![0u32; m + 1];
    for i in 0..m {
        rev_off[i + 1] = rev_off[i] + rev_cnt[i];
    }
    let mut rev_cur = rev_off[..m].to_vec();
    let mut rev_dst = vec![0u32; rev_off[m] as usize];
    last_rev.fill(usize::MAX);
    for u in (0..n).filter(|&u| reachable[u]) {
        if succs[u].is_empty() && last_rev[n] != u {
            last_rev[n] = u;
            let pos = rev_cur[n] as usize;
            rev_cur[n] += 1;
            rev_dst[pos] = u as u32;
        }
        for &t in &succs[u] {
            if last_rev[t] != u {
                last_rev[t] = u;
                let pos = rev_cur[t] as usize;
                rev_cur[t] += 1;
                rev_dst[pos] = u as u32;
            }
        }
    }
    let mut order: Vec<usize> = Vec::with_capacity(m);
    let mut seen = vec![false; m];
    let mut stack: Vec<(usize, u32)> = vec![(n, rev_off[n])];
    seen[n] = true;
    while let Some(top) = stack.last_mut() {
        let (u, cur) = *top;
        if cur < rev_off[u + 1] {
            top.1 = cur + 1;
            let v = rev_dst[cur as usize] as usize;
            if !seen[v] {
                seen[v] = true;
                stack.push((v, rev_off[v]));
            }
        } else {
            order.push(u);
            stack.pop();
        }
    }
    // SAFETY: `bool` is guaranteed 1-byte `0`/`1` representation matching `u8`.
    let has_unseen = if victory_blood::spirv_opt_v11::enabled() {
        let (r_u8, s_u8) = unsafe { (std::slice::from_raw_parts(reachable.as_ptr().cast::<u8>(), n), std::slice::from_raw_parts(seen.as_ptr().cast::<u8>(), n)) };
        victory_blood::spirv_opt_v11::dom_any_unseen_reach(r_u8, s_u8).unwrap_or_else(|| (0..n).any(|i| reachable[i] && !seen[i]))
    } else { (0..n).any(|i| reachable[i] && !seen[i]) };
    if has_unseen {
        let post = super::cfg_graph::post_dominators_fixpoint(succs, reachable);
        let parents = (0..n).map(|i| {
            if reachable[i] { super::cfg_graph::immediate_postdom(&post, i, None) } else { None }
        }).collect();
        return (post, parents);
    }
    order.reverse();
    let mut rpo = vec![usize::MAX; n + 1];
    for (k, &u) in order.iter().enumerate() {
        rpo[u] = k;
    }
    // The reverse graph's predecessors of `v` are its forward successors (or
    // the exit for a block with none).
    let mut ipdom = vec![usize::MAX; n + 1];
    ipdom[n] = n;
    let mut changed = true;
    while changed {
        changed = false;
        for &v in order.iter().skip(1) {
            let mut new = usize::MAX;
            let exit_only = [n];
            let ps: &[usize] = if succs[v].is_empty() { &exit_only } else { &succs[v] };
            for &p in ps {
                if ipdom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX { p } else { intersect(&ipdom, &rpo, p, new) };
            }
            if new != usize::MAX && ipdom[v] != new {
                ipdom[v] = new;
                changed = true;
            }
        }
    }
    let parents = ipdom[..n].iter().map(|&p| (p < n).then_some(p)).collect();
    if !sets_needed { return (Vec::new(), parents); }
    let mut all = vec![u64::MAX; words];
    let spare = words * 64 - (n + 1);
    if spare > 0 {
        *all.last_mut().expect("one word") &= u64::MAX >> spare;
    }
    let mut post: Vec<Vec<u64>> = vec![Vec::new(); n];
    let mut exit = vec![0u64; words];
    set_bit(&mut exit, n);
    let sets: Vec<Vec<u64>> = vec![exit];
    let get = |post: &Vec<Vec<u64>>, sets: &Vec<Vec<u64>>, v: usize| -> Vec<u64> {
        if v == n { sets[0].clone() } else { post[v].clone() }
    };
    for &v in order.iter().skip(1) {
        let mut s = get(&post, &sets, ipdom[v]);
        set_bit(&mut s, v);
        post[v] = s;
    }
    for (i, p) in post.iter_mut().enumerate() {
        if !reachable[i] {
            *p = all.clone();
        }
    }
    (post, parents)
}

#[cfg(test)]
mod tests {
    use super::super::cfg_graph::{
        dominators_fixpoint, immediate_postdom, immediate_postdom_by_size, post_dominators_fixpoint,
        reachable_from_entry, reachable_preds,
    };
    use std::collections::BTreeSet;

    /// A small xorshift, so the graphs are the same on every run.
    fn next(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn matches_the_fixpoint_on_random_graphs() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..2000 {
            let n = 1 + (next(&mut seed) % 90) as usize;
            let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
            #[allow(clippy::needless_range_loop)] for u in 0..n {
                for _ in 0..(next(&mut seed) % 3) {
                    // Back edges, entry edges, self loops and unreachable
                    // nodes all occur; `round % 4` thins the graph out.
                    if round % 4 != 0 || next(&mut seed) % 2 == 0 {
                        succs[u].push((next(&mut seed) % n as u64) as usize);
                    }
                }
            }
            let reach = reachable_from_entry(&succs);
            let preds = reachable_preds(&succs, &reach);
            assert_eq!(
                super::dominators(&reach, &preds),
                dominators_fixpoint(&reach, &preds),
                "round {round}, n {n}"
            );
            let (dom, idom) = super::dominators_with_idom(&reach, &preds);
            let children = super::dom_children(&idom);
            let (intervals, _, _) = super::Intervals::build(&reach, &preds);
            for (u, bits) in dom.iter().enumerate() {
                for h in 0..n {
                    assert_eq!(intervals.contains(h, u), super::super::cfg_graph::bit_is_set(bits, h));
                }
            }
            for h in (0..n).filter(|&h| reach[h]) {
                let old: Vec<usize> = (0..n).filter(|&u| reach[u] && super::super::cfg_graph::bit_is_set(&dom[u], h)).collect();
                assert_eq!(super::dominated_by(&children, h), old, "subtree round {round}, n {n}, h {h}");
            }
            let post = post_dominators_fixpoint(&succs, &reach);
            assert_eq!(
                super::post_dominators(&succs, &reach),
                post,
                "post round {round}, n {n}"
            );
            let (_, parents) = super::post_with_parents(&succs, &reach);
            assert_eq!(parents, super::merge_parents(&succs, &reach));
            let (tree, _) = super::Post::build(&succs, &reach);
            for u in (0..n).filter(|&u| reach[u]) {
                for h in 0..n {
                    assert_eq!(tree.contains(h, u), super::super::cfg_graph::bit_is_set(&post[u], h));
                }
            }
            for i in (0..n).filter(|&i| reach[i]) {
                assert_eq!(parents[i], immediate_postdom(&post, i, None), "round {round}, node {i}");
                let excl: BTreeSet<usize> = (0..n).filter(|_| next(&mut seed) % 7 == 0).collect();
                for ex in [None, Some(&excl)] {
                    assert_eq!(
                        immediate_postdom(&post, i, ex),
                        immediate_postdom_by_size(&post, i, ex),
                        "ipdom round {round}, n {n}, i {i}"
                    );
                }
            }
        }
    }
}
