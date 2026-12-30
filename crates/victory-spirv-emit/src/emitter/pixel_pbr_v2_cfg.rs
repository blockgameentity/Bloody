//! CFG, dominator-tree, and module-rebuild helpers for [`super::pixel_pbr_v2`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::Decoration;
use victory_spirv::opt::defined_id_index;

use super::super::super::guard_spv::{Inst, ops_of, rewrite_values, to_bytes, to_words};
use super::{
    FnBlock, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_DECORATE, OP_FUNCTION, OP_SWITCH,
};

pub(super) fn block_succs(b: &FnBlock, idx: &HashMap<u32, usize>) -> Vec<usize> {
    let Some(last) = b.insts.last() else {
        return Vec::new();
    };
    let op = last[0] & 0xffff;
    let mut out = Vec::new();
    match op {
        OP_BRANCH if last.len() == 2 => {
            if let Some(&t) = idx.get(&last[1]) {
                out.push(t);
            }
        }
        OP_BRANCH_CONDITIONAL if last.len() >= 4 => {
            if let Some(&t) = idx.get(&last[2]) {
                out.push(t);
            }
            if let Some(&f) = idx.get(&last[3])
                && !out.contains(&f)
            {
                out.push(f);
            }
        }
        OP_SWITCH if last.len() >= 3 => {
            if let Some(&d) = idx.get(&last[2]) {
                out.push(d);
            }
            for &lbl in last[4..].iter().step_by(2) {
                if let Some(&t) = idx.get(&lbl)
                    && !out.contains(&t)
                {
                    out.push(t);
                }
            }
        }
        _ => {}
    }
    out
}

pub(in super::super) struct Cfg {
    pub(in super::super) idx: HashMap<u32, usize>,
    pub(in super::super) succs: Vec<Vec<usize>>,
    pub(in super::super) preds: Vec<Vec<usize>>,
    pub(in super::super) rpo: Vec<usize>,
    pub(in super::super) idom: Vec<usize>,
    pub(in super::super) depth: Vec<u32>,
    pub(in super::super) children: Vec<Vec<usize>>,
    pub(in super::super) tin: Vec<u32>,
    pub(in super::super) tout: Vec<u32>,
}

impl Cfg {
    pub(in super::super) fn dominates(&self, a: usize, b: usize) -> bool {
        self.tin[a] != 0 && self.tin[a] <= self.tin[b] && self.tout[b] <= self.tout[a]
    }

    pub(in super::super) fn lca(&self, mut a: usize, mut b: usize) -> Option<usize> {
        if a >= self.idom.len() || b >= self.idom.len() {
            return None;
        }
        if self.tin[a] == 0 || self.tin[b] == 0 {
            return None;
        }
        while self.depth[a] > self.depth[b] {
            a = self.idom[a];
        }
        while self.depth[b] > self.depth[a] {
            b = self.idom[b];
        }
        while a != b {
            let pa = self.idom[a];
            let pb = self.idom[b];
            if pa == usize::MAX || pb == usize::MAX || (pa == a && pb == b) {
                return None;
            }
            a = pa;
            b = pb;
        }
        Some(a)
    }
}

pub(in super::super) fn build_cfg(blocks: &[FnBlock]) -> Cfg {
    let n = blocks.len();
    let mut idx = HashMap::default();
    for (i, b) in blocks.iter().enumerate() {
        idx.insert(b.label, i);
    }
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (i, b) in blocks.iter().enumerate() {
        let s = block_succs(b, &idx);
        for &j in &s {
            preds[j].push(i);
        }
        succs[i] = s;
    }
    // Iterative DFS for RPO.
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    if n > 0 {
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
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
    post.reverse();
    let rpo = post;
    let mut rpo_pos = vec![usize::MAX; n];
    for (p, &b) in rpo.iter().enumerate() {
        rpo_pos[b] = p;
    }
    // Cooper-Harvey-Kennedy immediate dominators.
    let mut idom = vec![usize::MAX; n];
    if n > 0 {
        idom[0] = 0;
        let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
            while a != b {
                while rpo_pos[a] > rpo_pos[b] {
                    a = idom[a];
                }
                while rpo_pos[b] > rpo_pos[a] {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] != usize::MAX {
                        new_idom = if new_idom == usize::MAX {
                            p
                        } else {
                            intersect(p, new_idom, &idom)
                        };
                    }
                }
                if new_idom != usize::MAX && new_idom != idom[b] {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
    }
    let mut children = vec![Vec::new(); n];
    for &b in rpo.iter().skip(1) {
        if idom[b] != usize::MAX {
            children[idom[b]].push(b);
        }
    }
    // Euler tour + dominator depth for O(1) dominance queries and fast LCA.
    let mut tin = vec![0u32; n];
    let mut tout = vec![0u32; n];
    let mut depth = vec![0u32; n];
    if n > 0 {
        let mut timer = 0u32;
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        timer += 1;
        tin[0] = timer;
        while let Some((u, ci)) = stack.last_mut() {
            if *ci < children[*u].len() {
                let v = children[*u][*ci];
                *ci += 1;
                timer += 1;
                tin[v] = timer;
                depth[v] = depth[*u] + 1;
                stack.push((v, 0));
            } else {
                tout[*u] = timer;
                stack.pop();
            }
        }
    }
    Cfg { idx, succs, preds, rpo, idom, depth, children, tin, tout }
}

pub(in super::super) fn def_id_of(ins: &[u32]) -> Option<u32> {
    let op = (ins[0] & 0xffff) as u16;
    let idx = defined_id_index(op)??;
    ins.get(1 + idx).copied()
}

pub(in super::super) fn rewrite_inst(ins: &mut [u32], repl: &HashMap<u32, u32>) {
    if ins.len() <= 1 {
        return;
    }
    let op = ins[0] & 0xffff;
    rewrite_values(op, &mut ins[1..], |id| {
        let mut cur = id;
        for _ in 0..8 {
            match repl.get(&cur) {
                Some(&next) if next != cur => cur = next,
                _ => break,
            }
        }
        cur
    });
}

/// Rebuilds a SPIR-V module from modified function word buffers, pruning ONLY
/// `OpName`/`OpDecorate`/`OpDecorateId`/`OpDecorateString` targeting IDs that
/// were defined inside the old function section and removed by rewriting
/// (notably dangling `OpDecorate %id NoContraction`). Never drops decorations
/// on global types, structs, buffers, or interface variables.
pub(in super::super) fn rebuild_module(
    w: &[u32],
    insts: &[Inst],
    first_fn: usize,
    fns: &[(usize, usize)],
    fn_words: &[Vec<u32>],
    bound: u32,
) -> Vec<u8> {
    let mut old_fn_defs: HashSet<u32> = HashSet::default();
    for &inst in &insts[first_fn..] {
        if let Some(id) = def_id_of(&w[inst.at..inst.at + inst.len]) {
            old_fn_defs.insert(id);
        }
    }
    let mut new_fn_defs: HashSet<u32> = HashSet::default();
    for fw in fn_words {
        let mut at = 0usize;
        while at < fw.len() {
            let len = (fw[at] >> 16) as usize;
            if len == 0 || at + len > fw.len() {
                break;
            }
            if let Some(id) = def_id_of(&fw[at..at + len]) {
                new_fn_defs.insert(id);
            }
            at += len;
        }
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    out[3] = out[3].max(bound);
    for &inst in &insts[..first_fn] {
        let slice = &w[inst.at..inst.at + inst.len];
        if super::super::super::guard_spv::is_id_annotation(inst.op)
            && let Some(&target) = slice.get(1)
            && old_fn_defs.contains(&target)
            && !new_fn_defs.contains(&target)
        {
            continue;
        }
        out.extend_from_slice(slice);
    }
    let _ = fns;
    for fw in fn_words {
        out.extend_from_slice(fw);
    }
    to_bytes(&out)
}

/// Strips any dangling `OpDecorate %id NoContraction` targeting an ID not
/// defined anywhere in the function bodies (safe after `pure_dce`).
pub(in super::super) fn prune_dangling_decorations(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut fn_defs: HashSet<u32> = HashSet::default();
    for &inst in &insts[first_fn..] {
        if let Some(id) = def_id_of(&w[inst.at..inst.at + inst.len]) {
            fn_defs.insert(id);
        }
    }
    let is_dangling_nc = |inst: Inst| -> bool {
        if inst.op == OP_DECORATE && inst.len >= 3 {
            let o = ops_of(&w, inst);
            o[1] == Decoration::NoContraction as u32 && !fn_defs.contains(&o[0])
        } else {
            false
        }
    };
    if !insts[..first_fn].iter().any(|&i| is_dangling_nc(i)) {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for &inst in &insts {
        if inst.op == OP_DECORATE && inst.len >= 3 && is_dangling_nc(inst) {
            continue;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
    }
    Some(to_bytes(&out))
}


