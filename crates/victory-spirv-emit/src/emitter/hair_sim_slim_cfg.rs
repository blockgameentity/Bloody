//! Control-flow graph, Cooper-Harvey-Kennedy dominator tree, and instruction
//! remapping/insertion helpers for [`super::ir`].

use std::collections::{HashMap, HashSet};

use victory_spirv::opt::rewrite_uses;

use super::ir::{
    BlockIr, FuncIr, OP_BRANCH, OP_BRANCH_COND, OP_LOOP_MERGE, OP_PHI, OP_SELECTION_MERGE,
    OP_SWITCH, OP_VARIABLE, inst_op, is_terminator, term_succs,
};

pub(super) struct Cfg {
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) idom: Vec<usize>,
    pub(super) dom_children: Vec<Vec<usize>>,
    pub(super) rpo: Vec<usize>,
}

impl Cfg {
    pub(super) fn build(blocks: &[BlockIr]) -> Self {
        let n = blocks.len();
        let l2i: HashMap<u32, usize> =
            blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];
        for (bi, b) in blocks.iter().enumerate() {
            let Some(term) = b.insts.last() else { continue };
            for t in term_succs(term) {
                if let Some(&ti) = l2i.get(&t)
                    && !succs[bi].contains(&ti)
                {
                    succs[bi].push(ti);
                    preds[ti].push(bi);
                }
            }
        }
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        if n > 0 {
            let mut stack = vec![(0usize, 0usize)];
            visited[0] = true;
            while let Some((u, si)) = stack.last_mut() {
                if *si < succs[*u].len() {
                    let v = succs[*u][*si];
                    *si += 1;
                    if !visited[v] {
                        visited[v] = true;
                        stack.push((v, 0));
                    }
                } else {
                    post.push(*u);
                    stack.pop();
                }
            }
        }
        let mut rpo = Vec::with_capacity(post.len());
        let mut rpo_idx = vec![usize::MAX; n];
        for (k, &b) in post.iter().rev().enumerate() {
            rpo.push(b);
            rpo_idx[b] = k;
        }
        let mut idom = vec![usize::MAX; n];
        if n > 0 {
            idom[0] = 0;
        }
        let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
            while a != b {
                while rpo_idx[a] > rpo_idx[b] {
                    a = idom[a];
                }
                while rpo_idx[b] > rpo_idx[a] {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut ni = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    ni = if ni == usize::MAX {
                        p
                    } else {
                        intersect(ni, p, &idom)
                    };
                }
                if ni != usize::MAX && idom[b] != ni {
                    idom[b] = ni;
                    changed = true;
                }
            }
        }
        let mut dom_children = vec![Vec::new(); n];
        for (b, &d) in idom.iter().enumerate().skip(1) {
            if d != usize::MAX {
                dom_children[d].push(b);
            }
        }
        Self {
            preds,
            succs,
            idom,
            dom_children,
            rpo,
        }
    }

    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a >= self.idom.len() || b >= self.idom.len() {
            return false;
        }
        if self.idom[a] == usize::MAX || self.idom[b] == usize::MAX {
            return false;
        }
        while b != a {
            let p = self.idom[b];
            if p == b || p == usize::MAX {
                return false;
            }
            b = p;
        }
        true
    }

    pub(super) fn common_dom(&self, a: usize, b: usize) -> Option<usize> {
        if a >= self.idom.len() || b >= self.idom.len() {
            return None;
        }
        if self.idom[a] == usize::MAX || self.idom[b] == usize::MAX {
            return None;
        }
        let mut ancs = HashSet::new();
        let mut cur = a;
        loop {
            ancs.insert(cur);
            if self.idom[cur] == cur || self.idom[cur] == usize::MAX {
                break;
            }
            cur = self.idom[cur];
        }
        let mut cur = b;
        loop {
            if ancs.contains(&cur) {
                return Some(cur);
            }
            if self.idom[cur] == cur || self.idom[cur] == usize::MAX {
                return None;
            }
            cur = self.idom[cur];
        }
    }
}

pub(super) fn remap_func(f: &mut FuncIr, remap: &HashMap<u32, u32>) {
    if remap.is_empty() {
        return;
    }
    let flat: HashMap<u32, u32> = remap
        .keys()
        .map(|&k| {
            let mut cur = k;
            for _ in 0..remap.len() {
                match remap.get(&cur) {
                    Some(&n) if n != cur => cur = n,
                    _ => break,
                }
            }
            (k, cur)
        })
        .collect();
    for b in &mut f.blocks {
        for inst in &mut b.insts {
            let op = inst_op(inst);
            if op == OP_SWITCH && inst.len() >= 2 {
                if let Some(&n) = flat.get(&inst[1]) {
                    inst[1] = n;
                }
            } else if op == OP_PHI {
                for pair in inst[3..].as_chunks_mut::<2>().0 {
                    if let Some(&n) = flat.get(&pair[0]) {
                        pair[0] = n;
                    }
                }
            } else if op == OP_BRANCH_COND && inst.len() >= 2 {
                if let Some(&n) = flat.get(&inst[1]) {
                    inst[1] = n;
                }
            } else if !matches!(op, OP_BRANCH | OP_SELECTION_MERGE | OP_LOOP_MERGE) {
                let _ = rewrite_uses(op as u16, &mut inst[1..], |id| {
                    flat.get(&id).copied().unwrap_or(id)
                });
            }
        }
    }
}

/// Position in `block.insts` immediately before `OpSelectionMerge`/`OpLoopMerge`/terminator.
pub(super) fn before_term(block: &BlockIr) -> usize {
    let mut pos = block.insts.len();
    if pos > 0 && is_terminator(inst_op(&block.insts[pos - 1])) {
        pos -= 1;
    }
    if pos > 0 && matches!(inst_op(&block.insts[pos - 1]), OP_SELECTION_MERGE | OP_LOOP_MERGE) {
        pos -= 1;
    }
    pos
}

/// Position in `block.insts` immediately after leading `OpVariable` and `OpPhi` instructions.
pub(super) fn after_phis(block: &BlockIr) -> usize {
    let mut pos = 0;
    while pos < block.insts.len() && matches!(inst_op(&block.insts[pos]), OP_VARIABLE | OP_PHI) {
        pos += 1;
    }
    pos
}
