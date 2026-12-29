//! Exact boolean identity simplification and monotone mask-tree factoring for
//! [`super::hair_sim_slim`].

use std::collections::{HashMap, HashSet};

use super::bool_tree::{EmitCtx, find_dom_id, match_mask_chain, ord2, place_mask_blk};
use super::ir::{
    Cfg, FuncIr, ModuleIr, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_SELECT, before_term,
    def_id, enc, inst_op, remap_func,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BoolStats {
    pub(crate) identities: usize,
    pub(crate) factored: usize,
    pub(crate) hoisted_masks: usize,
}

impl BoolStats {
    pub(crate) fn any(self) -> bool {
        self.identities > 0 || self.factored > 0 || self.hoisted_masks > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.identities += o.identities;
        self.factored += o.factored;
        self.hoisted_masks += o.hoisted_masks;
    }
}

#[derive(Clone, Copy)]
pub(super) enum BExpr {
    And(u32, u32),
    Or(u32, u32),
    Not(u32),
    Sel(u32, u32, u32),
}

pub(super) fn run(m: &mut ModuleIr) -> BoolStats {
    let mut stats = BoolStats::default();
    if m.bool_ty == 0 {
        return stats;
    }
    let bool_ty = m.bool_ty;
    let true_id = m.ensure_bool(true);
    let false_id = m.ensure_bool(false);
    let mut next_id = m.word_header[3];
    for f in &mut m.funcs {
        stats.add(run_func(f, bool_ty, true_id, false_id, &m.const_bool, &mut next_id));
    }
    m.word_header[3] = next_id;
    stats
}

fn run_func(
    f: &mut FuncIr,
    bool_ty: u32,
    true_id: u32,
    false_id: u32,
    const_bool: &HashMap<u32, bool>,
    next_id: &mut u32,
) -> BoolStats {
    let mut st = BoolStats::default();
    let cfg = Cfg::build(&f.blocks);
    let mut defs: HashMap<u32, BExpr> = HashMap::new();
    let mut def_blk: HashMap<u32, usize> = HashMap::new();
    let mut def_pos: HashMap<u32, (usize, usize)> = HashMap::new();

    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(id) = def_id(inst) {
                def_blk.insert(id, bi);
                def_pos.insert(id, (bi, ii));
            }
            if inst.len() >= 2 && inst[1] == bool_ty {
                match inst_op(inst) {
                    OP_LOGICAL_AND if inst.len() == 5 => {
                        defs.insert(inst[2], BExpr::And(inst[3], inst[4]));
                    }
                    OP_LOGICAL_OR if inst.len() == 5 => {
                        defs.insert(inst[2], BExpr::Or(inst[3], inst[4]));
                    }
                    OP_LOGICAL_NOT if inst.len() == 4 => {
                        defs.insert(inst[2], BExpr::Not(inst[3]));
                    }
                    OP_SELECT if inst.len() == 6 => {
                        defs.insert(inst[2], BExpr::Sel(inst[3], inst[4], inst[5]));
                    }
                    _ => {}
                }
            }
        }
    }

    // 1. Exact local boolean identities.
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut drop_at: Vec<(usize, usize)> = Vec::new();
    let resolve = |mut id: u32, rm: &HashMap<u32, u32>| {
        for _ in 0..8 {
            match rm.get(&id) {
                Some(&n) if n != id => id = n,
                _ => break,
            }
        }
        id
    };
    let is_c = |id: u32| -> Option<bool> { const_bool.get(&id).copied() };

    for (bi, b) in f.blocks.iter_mut().enumerate() {
        for (ii, inst) in b.insts.iter_mut().enumerate() {
            if inst.len() < 3 || inst[1] != bool_ty {
                continue;
            }
            let (op, res) = (inst_op(inst), inst[2]);
            match op {
                OP_LOGICAL_NOT if inst.len() == 4 => {
                    let a = resolve(inst[3], &remap);
                    if let Some(cv) = is_c(a) {
                        remap.insert(res, if cv { false_id } else { true_id });
                        drop_at.push((bi, ii));
                        st.identities += 1;
                    } else if let Some(BExpr::Not(inner)) = defs.get(&a).copied() {
                        remap.insert(res, resolve(inner, &remap));
                        drop_at.push((bi, ii));
                        st.identities += 1;
                    }
                }
                OP_LOGICAL_AND if inst.len() == 5 => {
                    let (a, b_) = (resolve(inst[3], &remap), resolve(inst[4], &remap));
                    let repl = if a == b_ {
                        Some(a)
                    } else if is_c(a) == Some(false) || is_c(b_) == Some(false) {
                        Some(false_id)
                    } else if is_c(a) == Some(true) {
                        Some(b_)
                    } else if is_c(b_) == Some(true) {
                        Some(a)
                    } else if matches!(defs.get(&a), Some(BExpr::Not(x)) if resolve(*x, &remap) == b_)
                        || matches!(defs.get(&b_), Some(BExpr::Not(x)) if resolve(*x, &remap) == a)
                    {
                        Some(false_id)
                    } else {
                        None
                    };
                    if let Some(r) = repl {
                        remap.insert(res, r);
                        drop_at.push((bi, ii));
                        st.identities += 1;
                    }
                }
                OP_LOGICAL_OR if inst.len() == 5 => {
                    let (a, b_) = (resolve(inst[3], &remap), resolve(inst[4], &remap));
                    let repl = if a == b_ {
                        Some(a)
                    } else if is_c(a) == Some(true) || is_c(b_) == Some(true) {
                        Some(true_id)
                    } else if is_c(a) == Some(false) {
                        Some(b_)
                    } else if is_c(b_) == Some(false) {
                        Some(a)
                    } else if matches!(defs.get(&a), Some(BExpr::Not(x)) if resolve(*x, &remap) == b_)
                        || matches!(defs.get(&b_), Some(BExpr::Not(x)) if resolve(*x, &remap) == a)
                    {
                        Some(true_id)
                    } else {
                        None
                    };
                    if let Some(r) = repl {
                        remap.insert(res, r);
                        drop_at.push((bi, ii));
                        st.identities += 1;
                    }
                }
                OP_SELECT if inst.len() == 6 => {
                    let (c, t, fv) = (
                        resolve(inst[3], &remap),
                        resolve(inst[4], &remap),
                        resolve(inst[5], &remap),
                    );
                    if t == fv {
                        remap.insert(res, t);
                        drop_at.push((bi, ii));
                        st.identities += 1;
                    } else if let Some(cv) = is_c(c) {
                        remap.insert(res, if cv { t } else { fv });
                        drop_at.push((bi, ii));
                        st.identities += 1;
                    } else if is_c(t) == Some(true) && is_c(fv) == Some(false) {
                        remap.insert(res, c);
                        drop_at.push((bi, ii));
                        st.identities += 1;
                    } else if is_c(t) == Some(false) && is_c(fv) == Some(true) {
                        *inst = enc(OP_LOGICAL_NOT, &[bool_ty, res, c]);
                        defs.insert(res, BExpr::Not(c));
                        st.identities += 1;
                    } else if is_c(t) == Some(true) {
                        *inst = enc(OP_LOGICAL_OR, &[bool_ty, res, c, fv]);
                        defs.insert(res, BExpr::Or(c, fv));
                        st.identities += 1;
                    } else if is_c(fv) == Some(false) {
                        *inst = enc(OP_LOGICAL_AND, &[bool_ty, res, c, t]);
                        defs.insert(res, BExpr::And(c, t));
                        st.identities += 1;
                    } else if let Some(BExpr::Not(nc)) = defs.get(&c).copied() {
                        let nc = resolve(nc, &remap);
                        *inst = enc(OP_SELECT, &[bool_ty, res, nc, fv, t]);
                        defs.insert(res, BExpr::Sel(nc, fv, t));
                        st.identities += 1;
                    }
                }
                _ => {}
            }
        }
    }
    if !remap.is_empty() {
        remap_func(f, &remap);
        for (bi, ii) in drop_at.into_iter().rev() {
            f.blocks[bi].insts.remove(ii);
        }
        return st;
    }

    // 2. Monotone mask-tree factoring with dominance-checked CSE.
    let mut existing_not: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut existing_and: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    let mut existing_or: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    let mut existing_sel: HashMap<(u32, u32, u32), Vec<u32>> = HashMap::new();
    for (&id, &e) in &defs {
        match e {
            BExpr::Not(a) => existing_not.entry(a).or_default().push(id),
            BExpr::And(a, b) => existing_and.entry(ord2(a, b)).or_default().push(id),
            BExpr::Or(a, b) => existing_or.entry(ord2(a, b)).or_default().push(id),
            BExpr::Sel(c, t, fv) => existing_sel.entry((c, t, fv)).or_default().push(id),
        }
    }
    let mut ctx = EmitCtx {
        bool_ty,
        defs: &defs,
        cfg: &cfg,
        next_id,
        existing_not,
        existing_and,
        existing_or,
        existing_sel,
        def_blk,
        def_pos,
    };
    let mut mask_cache: HashMap<(u32, u32, u32, u32), Vec<u32>> = HashMap::new();
    let mut pending_at_use: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut pending_inserts: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut replacements: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut seen_inner: HashSet<u32> = HashSet::new();

    for &bi in &cfg.rpo {
        let blk_insts = &f.blocks[bi].insts;
        for (ii, inst) in blk_insts.iter().enumerate() {
            if inst_op(inst) != OP_SELECT || inst.len() != 6 || inst[1] != bool_ty {
                continue;
            }
            let root = inst[2];
            if seen_inner.contains(&root) {
                continue;
            }
            let Some((kind_or, leaf, mut layers)) = match_mask_chain(root, &defs) else {
                continue;
            };
            for l in &mut layers {
                if l.1 == 0 {
                    l.1 = false_id;
                } else if l.1 == u32::MAX {
                    l.1 = true_id;
                }
                if l.2 == 0 {
                    l.2 = false_id;
                } else if l.2 == u32::MAX {
                    l.2 = true_id;
                }
            }
            let valid_deps = layers.iter().all(|&(c, m1, m2)| {
                c != leaf
                    && m1 != leaf
                    && m2 != leaf
                    && ctx.def_blk.get(&c).is_none_or(|&db| cfg.dominates(db, bi))
                    && ctx.def_blk.get(&m1).is_none_or(|&db| cfg.dominates(db, bi))
                    && ctx.def_blk.get(&m2).is_none_or(|&db| cfg.dominates(db, bi))
            });
            if !valid_deps {
                continue;
            }
            let is_single_cheap = layers.len() == 1 && {
                let (c, m1, m2) = layers[0];
                if kind_or {
                    m2 == false_id
                        && (matches!(defs.get(&c), Some(BExpr::Not(_)))
                            || find_dom_id(&ctx.existing_not, &c, &cfg, &ctx.def_blk, bi, ii, &ctx.def_pos).is_some())
                } else {
                    m2 == true_id
                        && (m1 == true_id
                            || find_dom_id(&ctx.existing_or, &ord2(c, m1), &cfg, &ctx.def_blk, bi, ii, &ctx.def_pos).is_some())
                }
            };
            if layers.len() < 2 && !is_single_cheap {
                let k = (u32::from(kind_or), layers[0].0, layers[0].1, layers[0].2);
                if find_dom_id(&mask_cache, &k, &cfg, &ctx.def_blk, bi, ii, &ctx.def_pos).is_none() {
                    continue;
                }
            }
            let identity = if kind_or { false_id } else { true_id };
            let mut cur_k = identity;
            let mut local_pre: Vec<Vec<u32>> = Vec::new();
            for &(c, m1, m2) in &layers {
                let key = (u32::from(kind_or), c, m1, m2);
                let layer_k = if let Some(cached) =
                    find_dom_id(&mask_cache, &key, &cfg, &ctx.def_blk, bi, ii, &ctx.def_pos)
                {
                    cached
                } else {
                    let place_blk = place_mask_blk(&cfg, &ctx.def_blk, bi, &[c, m1, m2]);
                    let mut tmp = Vec::new();
                    let target = if place_blk == bi { &mut local_pre } else { &mut tmp };
                    let emitted = if kind_or {
                        if m2 == false_id {
                            let nc = ctx.emit_not(c, place_blk, bi, ii, target);
                            ctx.emit_and(nc, m1, place_blk, bi, ii, target)
                        } else {
                            ctx.emit_sel(c, m2, m1, place_blk, bi, ii, target)
                        }
                    } else if m2 == true_id {
                        ctx.emit_or(c, m1, place_blk, bi, ii, target)
                    } else {
                        ctx.emit_sel(c, m2, m1, place_blk, bi, ii, target)
                    };
                    if place_blk != bi {
                        for inst in tmp {
                            pending_inserts.push((place_blk, inst));
                        }
                    }
                    mask_cache.entry(key).or_default().push(emitted);
                    st.hoisted_masks += 1;
                    emitted
                };
                if cur_k == identity {
                    cur_k = layer_k;
                } else {
                    let place_blk = place_mask_blk(&cfg, &ctx.def_blk, bi, &[cur_k, layer_k]);
                    let mut tmp = Vec::new();
                    let target = if place_blk == bi { &mut local_pre } else { &mut tmp };
                    cur_k = if kind_or {
                        ctx.emit_or(cur_k, layer_k, place_blk, bi, ii, target)
                    } else {
                        ctx.emit_and(cur_k, layer_k, place_blk, bi, ii, target)
                    };
                    if place_blk != bi {
                        for inst in tmp {
                            pending_inserts.push((place_blk, inst));
                        }
                    }
                }
            }
            for inst in local_pre {
                pending_at_use.push((bi, ii, inst));
            }
            let op = if kind_or { OP_LOGICAL_OR } else { OP_LOGICAL_AND };
            replacements.push((bi, ii, enc(op, &[bool_ty, root, leaf, cur_k])));
            st.factored += layers.len();
            seen_inner.insert(root);
        }
    }

    for (bi, ii, new_inst) in replacements {
        f.blocks[bi].insts[ii] = new_inst;
    }
    if !pending_at_use.is_empty() {
        type SiteEdits = Vec<((usize, usize), Vec<Vec<u32>>)>;
        let mut by_site: HashMap<(usize, usize), Vec<Vec<u32>>> = HashMap::new();
        for (bi, ii, inst) in pending_at_use {
            by_site.entry((bi, ii)).or_default().push(inst);
        }
        let mut sites: SiteEdits = by_site.into_iter().collect();
        sites.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
        for ((bi, ii), insts) in sites {
            f.blocks[bi].insts.splice(ii..ii, insts);
        }
    }
    if !pending_inserts.is_empty() {
        let mut by_blk: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
        for (bi, inst) in pending_inserts {
            by_blk.entry(bi).or_default().push(inst);
        }
        for (bi, insts) in by_blk {
            let pos = before_term(&f.blocks[bi]);
            f.blocks[bi].insts.splice(pos..pos, insts);
        }
    }
    st
}
