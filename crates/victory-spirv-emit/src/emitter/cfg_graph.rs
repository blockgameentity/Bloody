//! Shared bitset-based CFG graph analyses used by [`super::cfg_norm`] and
//! [`super::structure`]: reachability, greatest-fixpoint dominators,
//! reducibility, natural loops, and post-dominators.

use std::collections::{BTreeSet, VecDeque};
use victory_spirv::det::{HashMap};

#[inline]
pub(crate) fn bit_is_set(bits: &[u64], idx: usize) -> bool {
    (bits[idx / 64] >> (idx % 64)) & 1 != 0
}

#[inline]
pub(crate) fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx / 64] |= 1u64 << (idx % 64);
}

#[inline]
pub(crate) fn popcount(bits: &[u64]) -> usize {
    bits.iter().map(|w| w.count_ones() as usize).sum()
}

#[inline]
pub(crate) fn strictly_dom(dom: &[Vec<u64>], a: usize, b: usize) -> bool {
    a != b && bit_is_set(&dom[b], a)
}

/// Reachability from entry node `0`.
pub(crate) fn reachable_from_entry(succs: &[Vec<usize>]) -> Vec<bool> {
    let n = succs.len();
    let mut seen = vec![false; n];
    if n == 0 {
        return seen;
    }
    let mut q = Vec::with_capacity(n.min(256));
    seen[0] = true;
    q.push(0usize);
    let mut head = 0usize;
    while head < q.len() {
        let u = q[head];
        head += 1;
        for &v in &succs[u] {
            if v < n && !seen[v] {
                seen[v] = true;
                q.push(v);
            }
        }
    }
    seen
}

/// Predecessor lists restricted to reachable edges.
pub(crate) fn reachable_preds(succs: &[Vec<usize>], reachable: &[bool]) -> Vec<Vec<usize>> {
    let n = succs.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut last = vec![usize::MAX; n];
    for (u, targets) in succs.iter().enumerate() {
        if !reachable[u] {
            continue;
        }
        for &v in targets {
            if reachable[v] && last[v] != u {
                last[v] = u;
                preds[v].push(u);
            }
        }
    }
    preds
}

pub(crate) use super::cfg_dom::{dom_children, dominators_with_idom};

/// Greatest-fixpoint dominator bitsets over reachable blocks: the definition
/// [`dominators`] is checked against.
#[cfg(test)]
pub(crate) fn dominators_fixpoint(reachable: &[bool], preds: &[Vec<usize>]) -> Vec<Vec<u64>> {
    let n = reachable.len();
    let words = n.div_ceil(64);
    let mut all_reach = vec![0u64; words];
    for (i, &r) in reachable.iter().enumerate() {
        if r {
            set_bit(&mut all_reach, i);
        }
    }
    let mut dom: Vec<Vec<u64>> = (0..n)
        .map(|i| {
            if i == 0 {
                let mut s = vec![0u64; words];
                set_bit(&mut s, 0);
                s
            } else if reachable[i] {
                all_reach.clone()
            } else {
                vec![0u64; words]
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for i in 1..n {
            if !reachable[i] || preds[i].is_empty() {
                continue;
            }
            let mut next = all_reach.clone();
            for &p in &preds[i] {
                for (w, v) in next.iter_mut().zip(&dom[p]) {
                    *w &= *v;
                }
            }
            set_bit(&mut next, i);
            if next != dom[i] {
                dom[i] = next;
                changed = true;
            }
        }
    }
    dom
}

/// Returns `true` iff the reachable CFG is reducible (acyclic once dominating
/// back-edges are removed).
#[cfg(test)]
pub(crate) fn reducible_by(succs: &[Vec<usize>], reachable: &[bool], dominates: impl Fn(usize, usize) -> bool) -> bool {
    let n = succs.len();
    if n == 0 {
        return true;
    }
    let mut state = vec![0u8; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    state[0] = 1;
    while let Some((u, idx)) = stack.last_mut() {
        let uv = *u;
        if *idx < succs[uv].len() {
            let v = succs[uv][*idx];
            *idx += 1;
            if !reachable[v] || dominates(v, uv) {
                continue;
            }
            if state[v] == 1 {
                return false;
            }
            if state[v] == 0 {
                state[v] = 1;
                stack.push((v, 0));
            }
        } else {
            state[uv] = 2;
            stack.pop();
        }
    }
    true
}

/// Natural loop bodies keyed by loop header (dominating back-edge target).
pub(crate) fn natural_loops(
    succs: &[Vec<usize>],
    reachable: &[bool],
    preds: &[Vec<usize>],
    dom: &[Vec<u64>],
) -> HashMap<usize, BTreeSet<usize>> {
    loops_by(succs, reachable, preds, |h, u| bit_is_set(&dom[u], h))
}

pub(crate) fn loops_by(
    succs: &[Vec<usize>], reachable: &[bool], preds: &[Vec<usize>],
    dominates: impl Fn(usize, usize) -> bool,
) -> HashMap<usize, BTreeSet<usize>> {
    let mut back: HashMap<usize, Vec<usize>> = HashMap::default();
    for (u, targets) in succs.iter().enumerate() {
        if !reachable[u] {
            continue;
        }
        for &v in targets {
            if reachable[v] && dominates(v, u) {
                back.entry(v).or_default().push(u);
            }
        }
    }
    let mut out = HashMap::default();
    let n = succs.len();
    let mut seen = vec![0u32; n];
    let mut epoch = 0u32;
    let mut body_vec = Vec::new();
    let mut stack = Vec::new();
    for (header, latches) in back {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            seen.fill(0);
            epoch = 1;
        }
        body_vec.clear();
        stack.clear();
        seen[header] = epoch;
        body_vec.push(header);
        for l in latches {
            if seen[l] != epoch {
                seen[l] = epoch;
                body_vec.push(l);
                stack.push(l);
            }
        }
        while let Some(u) = stack.pop() {
            for &p in &preds[u] {
                if seen[p] != epoch {
                    seen[p] = epoch;
                    body_vec.push(p);
                    stack.push(p);
                }
            }
        }
        out.insert(header, body_vec.iter().copied().collect());
    }
    out
}

pub(crate) use super::cfg_dom::post_dominators;

/// Post-dominators by the greatest fixpoint (the definition, and the answer
/// for a graph with a block that cannot reach the exit).
pub(crate) fn post_dominators_fixpoint(succs: &[Vec<usize>], reachable: &[bool]) -> Vec<Vec<u64>> {
    let n = succs.len();
    let words = (n + 1).div_ceil(64);
    let mut all = vec![u64::MAX; words];
    let spare = words * 64 - (n + 1);
    if spare > 0 {
        *all.last_mut().expect("one word") &= u64::MAX >> spare;
    }
    let mut exit = vec![0u64; words];
    set_bit(&mut exit, n);

    let mut post: Vec<Vec<u64>> = vec![all.clone(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..n {
            if !reachable[i] {
                continue;
            }
            let mut next = if succs[i].is_empty() {
                exit.clone()
            } else {
                let mut acc = all.clone();
                for &t in &succs[i] {
                    for (w, v) in acc.iter_mut().zip(&post[t]) {
                        *w &= *v;
                    }
                }
                acc
            };
            set_bit(&mut next, i);
            if next != post[i] {
                post[i] = next;
                changed = true;
            }
        }
    }
    post
}

/// Immediate post-dominator of `i`, optionally excluding nodes in `exclude`.
///
/// The post-dominators of a block form a chain, and the nearest is the one the
/// others post-dominate, so one bit test per candidate finds it (the old
/// "largest set" rule popcounted every candidate: `O(n)` words each, for every
/// branch of a 14,000-block shader, on every `cfg_norm` iteration). A set that
/// is not a chain (a block that cannot reach the exit keeps the fixpoint's
/// everything-set) takes the size rule.
pub(crate) fn immediate_postdom(
    post: &[Vec<u64>],
    i: usize,
    exclude: Option<&BTreeSet<usize>>,
) -> Option<usize> {
    let n = post.len();
    let set = post.get(i)?;
    let mut best: Option<usize> = None;
    for (w, &word) in set.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let cand = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if cand >= n {
                break;
            }
            if cand == i || exclude.is_some_and(|ex| ex.contains(&cand)) {
                continue;
            }
            let Some(b) = best else {
                best = Some(cand);
                continue;
            };
            match (bit_is_set(&post[b], cand), bit_is_set(&post[cand], b)) {
                // `cand` post-dominates `best`: `best` is nearer.
                (true, false) => {}
                (false, true) => best = Some(cand),
                _ => return immediate_postdom_by_size(post, i, exclude),
            }
        }
    }
    best
}

/// [`immediate_postdom`] by the size of each candidate's set.
pub(crate) fn immediate_postdom_by_size(
    post: &[Vec<u64>],
    i: usize,
    exclude: Option<&BTreeSet<usize>>,
) -> Option<usize> {
    let n = post.len();
    let set = post.get(i)?;
    let mut best: Option<(usize, usize)> = None;
    #[allow(clippy::needless_range_loop)] for cand in 0..n {
        if cand == i
            || exclude.is_some_and(|ex| ex.contains(&cand))
            || !bit_is_set(set, cand)
        {
            continue;
        }
        let size = popcount(&post[cand]);
        if best.is_none_or(|(b, _)| size > b) {
            best = Some((size, cand));
        }
    }
    best.map(|(_, cand)| cand)
}

/// Nearest common post-dominator of a non-empty node set.
pub(crate) fn common_postdom(post: &[Vec<u64>], nodes: &BTreeSet<usize>) -> Option<usize> {
    let n = post.len();
    let mut iter = nodes.iter().copied();
    let first = iter.next()?;
    let mut acc = post[first].clone();
    for u in iter {
        for (w, v) in acc.iter_mut().zip(&post[u]) {
            *w &= *v;
        }
    }
    let mut best: Option<(usize, usize)> = None;
    #[allow(clippy::needless_range_loop)] for cand in 0..n {
        if !bit_is_set(&acc, cand) {
            continue;
        }
        let size = popcount(&post[cand]);
        if best.is_none_or(|(b, _)| size > b) {
            best = Some((size, cand));
        }
    }
    best.map(|(_, cand)| cand)
}

/// All targets outside `dom_subtree(h)` reached from inside `dom_subtree(h)`,
/// excluding structured exits of `enc_loop` (if any).
pub(crate) fn dom_subtree_exits(
    h: usize,
    children: &[Vec<usize>],
    dom: &[Vec<u64>],
    succs: &[Vec<usize>],
    enc_loop: Option<usize>,
    loop_bodies: &HashMap<usize, BTreeSet<usize>>,
) -> BTreeSet<usize> {
    let mut exits = BTreeSet::new();
    let mut stack = vec![h];
    while let Some(u) = stack.pop() {
        stack.extend_from_slice(&children[u]);
        for &t in &succs[u] {
            if bit_is_set(&dom[t], h) {
                continue;
            }
            if let Some(lh) = enc_loop
                && (t == lh || !loop_bodies[&lh].contains(&t))
            {
                continue;
            }
            exits.insert(t);
        }
    }
    exits
}

/// True iff every path starting at `arm` stays inside `dom_subtree(arm)` and
/// terminates without leaving `dom_subtree(header)`.
pub(crate) fn subtree_only_returns(
    arm: usize,
    header: usize,
    reachable: &[bool],
    dom: &[Vec<u64>],
    succs: &[Vec<usize>],
) -> bool {
    if !strictly_dom(dom, header, arm) {
        return false;
    }
    let mut seen = vec![false; succs.len()];
    let mut q = VecDeque::new();
    seen[arm] = true;
    q.push_back(arm);
    while let Some(u) = q.pop_front() {
        for &t in &succs[u] {
            if !reachable[t] {
                continue;
            }
            if !bit_is_set(&dom[t], arm) {
                return false;
            }
            if !seen[t] {
                seen[t] = true;
                q.push_back(t);
            }
        }
    }
    true
}
