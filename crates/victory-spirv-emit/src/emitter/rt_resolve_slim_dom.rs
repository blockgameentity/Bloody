//! CFG, dominator-tree, pure DCE, and dangling `OpDecorate NoContraction`
//! pruning helpers for [`super::rt_resolve_slim`].

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{OP_DECORATE, to_words};
use super::ir::{
    DEC_NO_CONTRACTION, ModIr, inst_def, is_pure_inst, term_succs, visit_inst_values,
};

pub(super) fn build_cfg(blocks: &[(u32, Vec<Vec<u32>>)]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = blocks.len();
    let l2i: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (bi, (_, body)) in blocks.iter().enumerate() {
        let Some(term) = body.last() else { continue };
        for t in term_succs(term) {
            if let Some(&ti) = l2i.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
                preds[ti].push(bi);
            }
        }
    }
    (succs, preds)
}

pub(super) fn compute_idom(blocks: &[(u32, Vec<Vec<u32>>)]) -> (Vec<Option<usize>>, Vec<Vec<usize>>) {
    let n = blocks.len();
    let (succs, preds) = build_cfg(blocks);
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    if n > 0 {
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some((u, next)) = stack.last_mut() {
            if *next < succs[*u].len() {
                let v = succs[*u][*next];
                *next += 1;
                if !seen[v] {
                    seen[v] = true;
                    stack.push((v, 0));
                }
            } else {
                order.push(*u);
                stack.pop();
            }
        }
    }
    order.reverse();
    let mut rpo = vec![usize::MAX; n];
    for (p, &b) in order.iter().enumerate() {
        rpo[b] = p;
    }
    let mut idom = vec![None; n];
    if n > 0 {
        idom[0] = Some(0);
    }
    let intersect = |mut a: usize, mut b: usize, idom: &[Option<usize>], rpo: &[usize]| {
        while a != b {
            while rpo[a] > rpo[b] {
                a = idom[a].unwrap_or(0);
            }
            while rpo[b] > rpo[a] {
                b = idom[b].unwrap_or(0);
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new_idom = None;
            for &p in &preds[b] {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => intersect(cur, p, &idom, &rpo),
                });
            }
            if new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    let mut children = vec![Vec::new(); n];
    for (b, &dom) in idom.iter().enumerate().take(n).skip(1) {
        if let Some(p) = dom
            && p != b
        {
            children[p].push(b);
        }
    }
    (idom, children)
}

pub(super) fn pure_dce_and_prune(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut m = ModIr::parse(bytes)?;
    let glsl = m.glsl_ext;
    let mut removed = 0usize;
    for f in &mut m.funcs {
        let mut uses: HashMap<u32, u32> = HashMap::default();
        let mut defs: HashMap<u32, (usize, usize)> = HashMap::default();
        for (bi, (_, body)) in f.blocks.iter().enumerate() {
            for (ii, inst) in body.iter().enumerate() {
                if let Some(d) = inst_def(inst) {
                    defs.insert(d, (bi, ii));
                }
                visit_inst_values(inst, |u| *uses.entry(u).or_insert(0) += 1);
            }
        }
        let mut dead_insts: HashSet<(usize, usize)> = HashSet::default();
        let mut work = VecDeque::new();
        for (&d, &(bi, ii)) in &defs {
            if uses.get(&d).copied().unwrap_or(0) == 0 && is_pure_inst(&f.blocks[bi].1[ii], glsl) {
                work.push_back((bi, ii, d));
            }
        }
        while let Some((bi, ii, _)) = work.pop_front() {
            if !dead_insts.insert((bi, ii)) {
                continue;
            }
            removed += 1;
            visit_inst_values(&f.blocks[bi].1[ii], |u| {
                if let Some(c) = uses.get_mut(&u) {
                    *c = c.saturating_sub(1);
                    if *c == 0
                        && let Some(&(dbi, dii)) = defs.get(&u)
                        && is_pure_inst(&f.blocks[dbi].1[dii], glsl)
                    {
                        work.push_back((dbi, dii, u));
                    }
                }
            });
        }
        if !dead_insts.is_empty() {
            for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
                let mut ii = 0usize;
                body.retain(|_| {
                    let keep = !dead_insts.contains(&(bi, ii));
                    ii += 1;
                    keep
                });
            }
        }
    }
    let out = m.finish();
    (removed > 0 || out != bytes).then_some(out)
}

#[allow(dead_code)]
pub(super) fn count_dangling_nc(bytes: &[u8]) -> usize {
    let Some((w, insts)) = to_words(bytes) else { return 0 };
    let mut defs = HashSet::default();
    let mut ncs = Vec::new();
    for &i in &insts {
        if i.op == OP_DECORATE && i.len >= 3 && w[i.at + 2] == DEC_NO_CONTRACTION {
            ncs.push(w[i.at + 1]);
            continue;
        }
        if let Some(idx) = defined_id_index(i.op as u16).flatten()
            && i.at + 1 + idx < w.len()
        {
            defs.insert(w[i.at + 1 + idx]);
        }
    }
    ncs.into_iter().filter(|id| !defs.contains(id)).count()
}
