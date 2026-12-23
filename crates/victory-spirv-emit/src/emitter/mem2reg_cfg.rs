//! Control-flow graph, dominator tree and dominance frontiers of one function, for [`super::mem2reg`].

use rspirv::dr::Function;
use victory_spirv::det::HashMap;

pub(super) struct Cfg {
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>,
    /// Blocks an unreachable block branches to (`preds` lists reachable ones only).
    pub(super) unreachable_pred: Vec<bool>,
    pub(super) rpo: Vec<usize>,
    pub(super) idom: Vec<usize>,
    pub(super) dom_children: Vec<Vec<usize>>,
    pub(super) df: Vec<Vec<usize>>,
}

pub(super) fn build_cfg(f: &Function) -> Option<Cfg> {
    let nb = f.blocks.len();
    if nb == 0 { return None; }
    let mut labels = HashMap::default();
    for (b, block) in f.blocks.iter().enumerate() {
        labels.insert(block.label.as_ref()?.result_id?, b);
    }
    let (mut succs, mut preds, mut reachable, mut work) =
        (vec![vec![]; nb], vec![vec![]; nb], vec![false; nb], vec![0usize]);
    while let Some(b) = work.pop() {
        if reachable[b] { continue; }
        reachable[b] = true;
        let term = f.blocks[b].instructions.last()?;
        // Typed references exclude switch case literals, even for 64-bit selectors.
        for t in super::mem2reg::refs(term).filter_map(|id| labels.get(&id).copied()) {
            if !succs[b].contains(&t) {
                succs[b].push(t);
                preds[t].push(b);
                if !reachable[t] { work.push(t); }
            }
        }
    }
    let mut unreachable_pred = vec![false; nb];
    for (block, _) in f.blocks.iter().zip(&reachable).filter(|(_, live)| !**live) {
        for t in super::mem2reg::refs(block.instructions.last()?).filter_map(|id| labels.get(&id).copied()) {
            unreachable_pred[t] = true;
        }
    }
    // Reverse post-order + Cooper-Harvey-Kennedy idoms.
    let (mut vis, mut rpo, mut stack) = (vec![false; nb], Vec::with_capacity(nb), vec![(0usize, 0usize)]);
    while let Some((u, ci)) = stack.last_mut() {
        let node = *u;
        if *ci == 0 {
            if vis[node] { stack.pop(); continue; }
            vis[node] = true;
        }
        if *ci < succs[node].len() {
            let nxt = succs[node][*ci];
            *ci += 1;
            if !vis[nxt] { stack.push((nxt, 0)); }
        } else {
            rpo.push(node);
            stack.pop();
        }
    }
    rpo.reverse();
    let mut rpo_pos = vec![usize::MAX; nb];
    for (pos, &b) in rpo.iter().enumerate() { rpo_pos[b] = pos; }
    let mut idom = vec![usize::MAX; nb];
    idom[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
        while a != b {
            while rpo_pos[a] > rpo_pos[b] { a = idom[a]; }
            while rpo_pos[b] > rpo_pos[a] { b = idom[b]; }
        }
        a
    };
    let mut chg = true;
    while chg {
        chg = false;
        for &b in rpo.iter().skip(1) {
            let mut ni = usize::MAX;
            for &p in &preds[b] {
                if idom[p] != usize::MAX {
                    ni = if ni == usize::MAX { p } else { intersect(p, ni, &idom) };
                }
            }
            if ni != usize::MAX && idom[b] != ni {
                idom[b] = ni;
                chg = true;
            }
        }
    }
    let mut dom_children = vec![vec![]; nb];
    for &b in rpo.iter().skip(1) {
        if idom[b] != usize::MAX { dom_children[idom[b]].push(b); }
    }
    let mut df = vec![vec![]; nb];
    for &b in &rpo {
        if preds[b].len() < 2 { continue; }
        for &p in &preds[b] {
            if idom[p] == usize::MAX { continue; }
            let mut runner = p;
            while runner != idom[b] {
                if !df[runner].contains(&b) { df[runner].push(b); }
                if runner == idom[runner] { break; }
                runner = idom[runner];
            }
        }
    }
    Some(Cfg { succs, preds, reachable, unreachable_pred, rpo, idom, dom_children, df })
}

