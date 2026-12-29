//! CFG, dominators, dominance frontiers, natural loop depths, SSA remapping,
//! and pure dead-code pruning for [`super::hair_v2`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::rewrite_uses;

use super::ir::{
    Block, FuncIr, OP_ACCESS_CHAIN, OP_BRANCH, OP_BRANCH_COND, OP_IN_BOUNDS_ACCESS_CHAIN,
    OP_LOOP_MERGE, OP_PHI, OP_SELECTION_MERGE, OP_SWITCH, def_id, inst_op, is_pure_op,
};

pub(super) fn after_phis(b: &Block) -> usize {
    b.insts.iter().take_while(|i| inst_op(i) == OP_PHI).count()
}

pub(super) fn before_term(b: &Block) -> usize {
    let n = b.insts.len();
    if n == 0 {
        return 0;
    }
    if n >= 2 && matches!(inst_op(&b.insts[n - 2]), OP_LOOP_MERGE | OP_SELECTION_MERGE) {
        n - 2
    } else {
        n - 1
    }
}

pub(super) fn remap_func(f: &mut FuncIr, remap: &HashMap<u32, u32>) -> usize {
    if remap.is_empty() {
        return 0;
    }
    let resolve = |mut id: u32| -> u32 {
        let mut steps = 0;
        while let Some(&n) = remap.get(&id) {
            if n == id || steps >= 64 {
                break;
            }
            id = n;
            steps += 1;
        }
        id
    };
    let mut changed = 0usize;
    for b in &mut f.blocks {
        for inst in &mut b.insts {
            let op = inst_op(inst);
            if op == OP_PHI {
                let mut i = 3;
                while i + 1 < inst.len() {
                    let r = resolve(inst[i]);
                    if r != inst[i] {
                        inst[i] = r;
                        changed += 1;
                    }
                    i += 2;
                }
                continue;
            }
            if op == OP_SWITCH && inst.len() >= 2 {
                let r = resolve(inst[1]);
                if r != inst[1] {
                    inst[1] = r;
                    changed += 1;
                }
                continue;
            }
            let _ = rewrite_uses(op as u16, &mut inst[1..], |u| {
                let r = resolve(u);
                if r != u {
                    changed += 1;
                }
                r
            });
        }
    }
    changed
}

pub(super) fn prune_dead_pure(f: &mut FuncIr) -> usize {
    let mut uses: HashMap<u32, usize> = HashMap::default();
    let mut defs: HashMap<u32, (usize, usize)> = HashMap::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            if let Some(d) = def_id(inst) {
                defs.insert(d, (bi, ii));
            }
            visit_operands(inst, op, |u| {
                *uses.entry(u).or_insert(0) += 1;
            });
        }
    }
    let mut dead: HashSet<(usize, usize)> = HashSet::default();
    let mut work: Vec<u32> = Vec::new();
    for (&d, &(bi, ii)) in &defs {
        if uses.get(&d).copied().unwrap_or(0) == 0
            && is_dce_removable(inst_op(&f.blocks[bi].insts[ii]))
        {
            work.push(d);
        }
    }
    while let Some(d) = work.pop() {
        let Some(&(bi, ii)) = defs.get(&d) else {
            continue;
        };
        if !dead.insert((bi, ii)) {
            continue;
        }
        let inst = &f.blocks[bi].insts[ii];
        visit_operands(inst, inst_op(inst), |u| {
            if let Some(c) = uses.get_mut(&u) {
                *c = c.saturating_sub(1);
                if *c == 0
                    && let Some(&(ubi, uii)) = defs.get(&u)
                    && is_dce_removable(inst_op(&f.blocks[ubi].insts[uii]))
                {
                    work.push(u);
                }
            }
        });
    }
    if dead.is_empty() {
        return 0;
    }
    let removed = dead.len();
    for (bi, b) in f.blocks.iter_mut().enumerate() {
        let mut ii = 0usize;
        b.insts.retain(|_| {
            let keep = !dead.contains(&(bi, ii));
            ii += 1;
            keep
        });
    }
    removed
}

fn is_dce_removable(op: u32) -> bool {
    is_pure_op(op) || op == OP_PHI || op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN
}

pub(super) fn visit_operands(inst: &[u32], op: u32, mut f: impl FnMut(u32)) {
    if inst.len() <= 1 {
        return;
    }
    if op == OP_PHI {
        let mut i = 3;
        while i + 1 < inst.len() {
            f(inst[i]);
            i += 2;
        }
        return;
    }
    if op == OP_SWITCH && inst.len() >= 2 {
        f(inst[1]);
        return;
    }
    let mut copy = inst[1..].to_vec();
    rewrite_uses(op as u16, &mut copy, |u| {
        f(u);
        u
    });
}

pub(super) struct Cfg {
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) rpo: Vec<usize>,
    pub(super) rpo_idx: Vec<usize>,
    pub(super) idom: Vec<usize>,
    pub(super) dom_children: Vec<Vec<usize>>,
    pub(super) df: Vec<Vec<usize>>,
    pub(super) loop_depth: Vec<u32>,
}

impl Cfg {
    pub(super) fn build(f: &FuncIr) -> Self {
        let n = f.blocks.len();
        let lbl_to_idx: HashMap<u32, usize> =
            f.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];
        for (i, b) in f.blocks.iter().enumerate() {
            if let Some(term) = b.insts.last() {
                let mut add = |lbl: u32| {
                    if let Some(&s) = lbl_to_idx.get(&lbl)
                        && !succs[i].contains(&s)
                    {
                        succs[i].push(s);
                        preds[s].push(i);
                    }
                };
                match inst_op(term) {
                    OP_BRANCH if term.len() >= 2 => add(term[1]),
                    OP_BRANCH_COND if term.len() >= 4 => {
                        add(term[2]);
                        add(term[3]);
                    }
                    OP_SWITCH if term.len() >= 3 => {
                        add(term[2]);
                        let mut k = 3;
                        while k + 1 < term.len() {
                            add(term[k + 1]);
                            k += 2;
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        if n > 0 {
            let mut stack = vec![(0usize, 0usize)];
            visited[0] = true;
            while let Some((u, ci)) = stack.last_mut() {
                if *ci < succs[*u].len() {
                    let v = succs[*u][*ci];
                    *ci += 1;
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
        post.reverse();
        let rpo = post;
        let mut rpo_idx = vec![usize::MAX; n];
        for (k, &b) in rpo.iter().enumerate() {
            rpo_idx[b] = k;
        }
        let mut idom = vec![usize::MAX; n];
        if !rpo.is_empty() {
            idom[0] = 0;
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
                for &b in &rpo[1..] {
                    let mut new_idom = usize::MAX;
                    for &p in &preds[b] {
                        if idom[p] == usize::MAX {
                            continue;
                        }
                        new_idom = if new_idom == usize::MAX {
                            p
                        } else {
                            intersect(p, new_idom, &idom)
                        };
                    }
                    if new_idom != usize::MAX && idom[b] != new_idom {
                        idom[b] = new_idom;
                        changed = true;
                    }
                }
            }
        }
        let mut dom_children = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            if idom[b] != usize::MAX && idom[b] != b {
                dom_children[idom[b]].push(b);
            }
        }
        let mut df = vec![Vec::new(); n];
        for &b in &rpo {
            if preds[b].len() >= 2 {
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    let mut runner = p;
                    while runner != idom[b] && runner != usize::MAX {
                        if !df[runner].contains(&b) {
                            df[runner].push(b);
                        }
                        if runner == idom[runner] {
                            break;
                        }
                        runner = idom[runner];
                    }
                }
            }
        }
        let mut cfg = Self {
            succs,
            preds,
            rpo,
            rpo_idx,
            idom,
            dom_children,
            df,
            loop_depth: vec![0; n],
        };
        for b in 0..n {
            if cfg.rpo_idx[b] == usize::MAX {
                continue;
            }
            for &s in &cfg.succs[b] {
                if cfg.dominates(s, b) {
                    let mut work = vec![b];
                    let mut in_loop = HashSet::default();
                    in_loop.insert(s);
                    while let Some(u) = work.pop() {
                        if in_loop.insert(u) {
                            for &p in &cfg.preds[u] {
                                if cfg.rpo_idx[p] != usize::MAX {
                                    work.push(p);
                                }
                            }
                        }
                    }
                    for &u in &in_loop {
                        cfg.loop_depth[u] += 1;
                    }
                }
            }
        }
        cfg
    }

    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.idom[a] == usize::MAX || self.idom[b] == usize::MAX {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            let p = self.idom[b];
            if p == b || p == usize::MAX {
                return false;
            }
            b = p;
        }
    }

    pub(super) fn lca(&self, mut a: usize, mut b: usize) -> usize {
        if a == usize::MAX {
            return b;
        }
        if b == usize::MAX {
            return a;
        }
        while a != b {
            let ra = self.rpo_idx[a];
            let rb = self.rpo_idx[b];
            if ra == usize::MAX || rb == usize::MAX {
                return 0;
            }
            if ra > rb {
                a = self.idom[a];
            } else {
                b = self.idom[b];
            }
        }
        a
    }
}
