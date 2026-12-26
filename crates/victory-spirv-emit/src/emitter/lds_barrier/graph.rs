//! Control-flow queries for the wave-splitting passes.
use std::collections::VecDeque;

pub(in crate::emitter) fn reachable_from_entry(n: usize, successors: &[Vec<usize>]) -> Vec<bool> {
    let mut seen = vec![false; n];
    let mut q = VecDeque::new();
    seen[0] = true;
    q.push_back(0);
    while let Some(u) = q.pop_front() {
        for &t in &successors[u] {
            if t < n && !seen[t] {
                seen[t] = true;
                q.push_back(t);
            }
        }
    }
    seen
}

/// Post-dominators of entry block `0`, treating any block with a guarded early
/// exit (`s_endpgm`/`s_trap` under a lane guard) as also having an edge to the
/// virtual exit `n`.
pub(in crate::emitter) fn post_dominates_entry(
    n: usize,
    successors: &[Vec<usize>],
    guarded_early_exit: &[bool],
) -> Vec<bool> {
    let words = (n + 1).div_ceil(64);
    let mut all = vec![u64::MAX; words];
    let spare = words * 64 - (n + 1);
    if spare > 0 {
        *all.last_mut().expect("at least one word") &= u64::MAX >> spare;
    }
    let mut post = vec![all.clone(); n];
    let mut exit = vec![0u64; words];
    exit[n / 64] |= 1 << (n % 64);

    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..n {
            let mut next = if successors[i].is_empty() {
                exit.clone()
            } else {
                let mut acc = if guarded_early_exit[i] {
                    exit.clone()
                } else {
                    all.clone()
                };
                for &target in &successors[i] {
                    for (w, v) in acc.iter_mut().zip(&post[target]) {
                        *w &= *v;
                    }
                }
                acc
            };
            next[i / 64] |= 1 << (i % 64);
            if next != post[i] {
                post[i] = next;
                changed = true;
            }
        }
    }
    // Entry must be able to reach the virtual exit `n`.
    if (post[0][n / 64] >> (n % 64)) & 1 == 0 {
        return vec![false; n];
    }
    (0..n)
        .map(|b| (post[0][b / 64] >> (b % 64)) & 1 != 0)
        .collect()
}

/// Returns `true` for each block `b` that can reach itself in >= 1 CFG edges.
pub(crate) fn blocks_in_cycles(n: usize, successors: &[Vec<usize>]) -> Vec<bool> {
    let mut in_cycle = vec![false; n];
    let mut seen = vec![false; n];
    let mut q = VecDeque::new();
    for start in 0..n {
        seen.fill(false);
        q.clear();
        for &t in &successors[start] {
            if t < n && !seen[t] {
                seen[t] = true;
                q.push_back(t);
            }
        }
        while let Some(u) = q.pop_front() {
            if u == start {
                in_cycle[start] = true;
                break;
            }
            for &t in &successors[u] {
                if t < n && !seen[t] {
                    seen[t] = true;
                    q.push_back(t);
                }
            }
        }
    }
    in_cycle
}
