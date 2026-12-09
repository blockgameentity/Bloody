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
pub(crate) fn dominators(reachable: &[bool], preds: &[Vec<usize>]) -> Vec<Vec<u64>> {
    dominators_with_idom(reachable, preds).0
}

/// [`dominators`] and each reachable node's immediate dominator (`usize::MAX`
/// for unreachable nodes; the entry is its own).
pub(crate) fn dominators_with_idom(
    reachable: &[bool],
    preds: &[Vec<usize>],
) -> (Vec<Vec<u64>>, Vec<usize>) {
    let n = reachable.len();
    let words = n.div_ceil(64);
    let mut dom: Vec<Vec<u64>> = vec![Vec::new(); n];
    if n == 0 {
        return (dom, Vec::new());
    }
    // Successors of the reachable subgraph, from the predecessor lists.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (v, ps) in preds.iter().enumerate() {
        if v == 0 || !reachable[v] {
            continue;
        }
        for &p in ps {
            succs[p].push(v);
        }
    }
    // Reverse post-order by an iterative DFS from the entry. (An edge into
    // node 0 is ignored: the fixpoint never visits the entry either.)
    let mut order: Vec<usize> = Vec::new();
    let mut seen = vec![false; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (u, i) = *top;
        if i < succs[u].len() {
            top.1 += 1;
            let v = succs[u][i];
            if !seen[v] {
                seen[v] = true;
                stack.push((v, 0));
            }
        } else {
            order.push(u);
            stack.pop();
        }
    }
    order.reverse();
    let mut rpo = vec![usize::MAX; n];
    for (k, &u) in order.iter().enumerate() {
        rpo[u] = k;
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
                    intersect(&idom, &rpo, p, new)
                };
            }
            if new != usize::MAX && idom[v] != new {
                idom[v] = new;
                changed = true;
            }
        }
    }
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
    let n = succs.len();
    let words = (n + 1).div_ceil(64);
    // Reverse-graph DFS from the exit: its successors are forward predecessors.
    let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for u in (0..n).filter(|&u| reachable[u]) {
        if succs[u].is_empty() {
            rev[n].push(u);
        }
        for &t in &succs[u] {
            if !rev[t].contains(&u) {
                rev[t].push(u);
            }
        }
    }
    let mut order: Vec<usize> = Vec::new();
    let mut seen = vec![false; n + 1];
    let mut stack: Vec<(usize, usize)> = vec![(n, 0)];
    seen[n] = true;
    while let Some(top) = stack.last_mut() {
        let (u, i) = *top;
        if i < rev[u].len() {
            top.1 += 1;
            let v = rev[u][i];
            if !seen[v] {
                seen[v] = true;
                stack.push((v, 0));
            }
        } else {
            order.push(u);
            stack.pop();
        }
    }
    if (0..n).any(|i| reachable[i] && !seen[i]) {
        return super::cfg_graph::post_dominators_fixpoint(succs, reachable);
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
    let mut all = vec![u64::MAX; words];
    let spare = words * 64 - (n + 1);
    if spare > 0 {
        *all.last_mut().expect("one word") &= u64::MAX >> spare;
    }
    let mut post: Vec<Vec<u64>> = vec![Vec::new(); n];
    let mut exit = vec![0u64; words];
    set_bit(&mut exit, n);
    let mut sets: Vec<Vec<u64>> = Vec::new();
    // `sets` holds the exit's set at the position of node `n`; the rest go
    // straight into `post`.
    sets.push(exit);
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
    post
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
            for u in 0..n {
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
            for i in (0..n).filter(|&i| reach[i]) {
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
