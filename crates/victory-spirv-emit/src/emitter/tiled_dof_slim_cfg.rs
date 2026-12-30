//! CFG, dominator tree, alias rewriting, pure/subgroup DCE, and
//! `may_have_psb_write` reachability for [`super::super::tiled_dof_slim`].

use victory_spirv::det::HashMap;

use super::super::super::compute_opt::visit_value_uses;
use super::super::super::guard_spv::rewrite_values;
use super::{Block, FuncIr, ModIr};
use super::ops::{
    NO_DOM, OP_ACCESS_CHAIN, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COPY_MEMORY,
    OP_COPY_MEMORY_SIZED, OP_FUNCTION_CALL, OP_IN_BOUNDS_AC, OP_PHI, OP_STORE, OP_SWITCH,
    SC_FUNCTION, SC_PRIVATE, SC_WORKGROUP, SCOPE_WORKGROUP, def_id, inst_op, is_atomic_op,
    is_dce_removable,
};

pub(in crate::emitter::tiled_dof_slim) fn succ_labels(term: &[u32]) -> Vec<u32> {
    match inst_op(term) {
        OP_BRANCH if term.len() >= 2 => vec![term[1]],
        OP_BRANCH_CONDITIONAL if term.len() >= 4 => vec![term[2], term[3]],
        OP_SWITCH if term.len() >= 3 => {
            let mut v = vec![term[2]];
            let mut k = 3;
            while k + 1 < term.len() {
                v.push(term[k + 1]);
                k += 2;
            }
            v
        }
        _ => Vec::new(),
    }
}

pub(in crate::emitter::tiled_dof_slim) struct Cfg {
    pub(in crate::emitter::tiled_dof_slim) label_to_idx: HashMap<u32, usize>,
    pub(in crate::emitter::tiled_dof_slim) preds: Vec<Vec<usize>>,
    pub(in crate::emitter::tiled_dof_slim) succs: Vec<Vec<usize>>,
    pub(in crate::emitter::tiled_dof_slim) rpo: Vec<usize>,
    pub(in crate::emitter::tiled_dof_slim) idom: Vec<usize>,
    pub(in crate::emitter::tiled_dof_slim) dom_children: Vec<Vec<usize>>,
    pub(in crate::emitter::tiled_dof_slim) reachable: Vec<bool>,
}

impl Cfg {
    pub(in crate::emitter::tiled_dof_slim) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if !self.reachable[a] || !self.reachable[b] {
            return false;
        }
        loop {
            if b == a {
                return true;
            }
            let p = self.idom[b];
            if p == NO_DOM || p == b {
                return false;
            }
            b = p;
        }
    }
}

pub(in crate::emitter::tiled_dof_slim) fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let label_to_idx: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (i, b) in blocks.iter().enumerate() {
        if let Some(term) = b.insts.last() {
            for lbl in succ_labels(term) {
                if let Some(&s) = label_to_idx.get(&lbl)
                    && !succs[i].contains(&s)
                {
                    succs[i].push(s);
                    preds[s].push(i);
                }
            }
        }
    }
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    if n > 0 {
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((u, k)) = stack.last_mut() {
            if *k < succs[*u].len() {
                let s = succs[*u][*k];
                *k += 1;
                if !visited[s] {
                    visited[s] = true;
                    stack.push((s, 0));
                }
            } else {
                let u = *u;
                stack.pop();
                post.push(u);
            }
        }
    }
    post.reverse();
    let rpo = post;
    let mut rpo_pos = vec![usize::MAX; n];
    for (p, &b) in rpo.iter().enumerate() {
        rpo_pos[b] = p;
    }
    let mut idom = vec![NO_DOM; n];
    if n > 0 && visited[0] {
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
                let mut new_idom = NO_DOM;
                for &p in &preds[b] {
                    if !visited[p] || idom[p] == NO_DOM {
                        continue;
                    }
                    new_idom = if new_idom == NO_DOM { p } else { intersect(p, new_idom, &idom) };
                }
                if new_idom != NO_DOM && idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
    }
    let mut dom_children = vec![Vec::new(); n];
    for b in 1..n {
        if visited[b] && idom[b] != NO_DOM && idom[b] != b {
            dom_children[idom[b]].push(b);
        }
    }
    Cfg { label_to_idx, preds, succs, rpo, idom, dom_children, reachable: visited }
}

pub(in crate::emitter::tiled_dof_slim) fn resolve_alias(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..64 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

pub(in crate::emitter::tiled_dof_slim) fn apply_replacements(m: &mut ModIr, repl: &HashMap<u32, u32>) {
    if repl.is_empty() {
        return;
    }
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for iw in &mut b.insts {
                let op = inst_op(iw);
                if op == OP_PHI {
                    let mut k = 3;
                    while k < iw.len() {
                        iw[k] = resolve_alias(repl, iw[k]);
                        k += 2;
                    }
                } else {
                    let mut ops = iw[1..].to_vec();
                    if rewrite_values(op, &mut ops, |id| resolve_alias(repl, id)) {
                        iw[1..].copy_from_slice(&ops);
                    }
                }
            }
        }
    }
}

/// Iterative pure + dead-subgroup-read DCE across all functions.
pub(in crate::emitter::tiled_dof_slim) fn pure_dce(m: &mut ModIr) -> usize {
    let mut removed = 0usize;
    for f in &mut m.funcs {
        loop {
            let mut use_cnt: HashMap<u32, usize> = HashMap::default();
            for b in &f.blocks {
                for iw in &b.insts {
                    let op = inst_op(iw);
                    if op == OP_PHI {
                        let mut k = 3;
                        while k < iw.len() {
                            *use_cnt.entry(iw[k]).or_default() += 1;
                            k += 2;
                        }
                    } else {
                        let _ = visit_value_uses(op as u16, &iw[1..], |id| {
                            *use_cnt.entry(id).or_default() += 1;
                        });
                    }
                }
            }
            let mut step = 0usize;
            for b in &mut f.blocks {
                b.insts.retain(|iw| {
                    if let Some(d) = def_id(iw)
                        && use_cnt.get(&d).copied().unwrap_or(0) == 0
                        && is_dce_removable(iw, m.glsl_id, &m.const_int)
                    {
                        step += 1;
                        return false;
                    }
                    true
                });
            }
            if step == 0 {
                break;
            }
            removed += step;
        }
    }
    removed
}

/// Computes whether a global PSB write (`OpStore` to PSB/SB, non-Workgroup atomic,
/// or non-readonly call) is reachable along ANY path from entry to each block.
pub(in crate::emitter::tiled_dof_slim) fn may_have_psb_write(m: &ModIr, f: &FuncIr, cfg: &Cfg) -> Vec<bool> {
    let n = f.blocks.len();
    let mut ac_map: HashMap<u32, (u32, Vec<u32>)> = HashMap::default();
    for b in &f.blocks {
        for iw in &b.insts {
            let op = inst_op(iw);
            if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC) && iw.len() >= 4 {
                ac_map.insert(iw[2], (iw[3], iw[4..].to_vec()));
            }
        }
    }
    let mut writes_blk = vec![false; n];
    for (bi, b) in f.blocks.iter().enumerate() {
        for iw in &b.insts {
            let op = inst_op(iw);
            if op == OP_STORE && iw.len() >= 2 {
                let sc = m
                    .type_of
                    .get(&iw[1])
                    .and_then(|t| m.ptr_sc.get(t))
                    .copied()
                    .or_else(|| m.var_sc.get(&iw[1]).copied());
                if !matches!(sc, Some(SC_FUNCTION | SC_PRIVATE | SC_WORKGROUP)) {
                    writes_blk[bi] = true;
                    break;
                }
            } else if op == OP_COPY_MEMORY || op == OP_COPY_MEMORY_SIZED {
                writes_blk[bi] = true;
                break;
            } else if is_atomic_op(op) {
                let ptr = iw.get(3).copied().unwrap_or(0);
                let is_wg_ptr = m.var_sc.get(&ptr) == Some(&SC_WORKGROUP)
                    || ac_map
                        .get(&ptr)
                        .is_some_and(|(base, _)| m.var_sc.get(base) == Some(&SC_WORKGROUP));
                let scope_ok = iw.get(4).is_some_and(|s| {
                    m.const_int
                        .get(s)
                        .is_some_and(|&(_, v)| v == SCOPE_WORKGROUP as u64)
                });
                if !(is_wg_ptr && scope_ok) {
                    writes_blk[bi] = true;
                    break;
                }
            } else if op == OP_FUNCTION_CALL && iw.len() >= 4 && !m.readonly_fns.contains(&iw[3]) {
                writes_blk[bi] = true;
                break;
            }
        }
    }
    let mut may_exit = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for &bi in &cfg.rpo {
            let entry_w = cfg.preds[bi].iter().any(|&p| may_exit[p]);
            let ex = entry_w || writes_blk[bi];
            if ex != may_exit[bi] {
                may_exit[bi] = ex;
                changed = true;
            }
        }
    }
    may_exit
}
