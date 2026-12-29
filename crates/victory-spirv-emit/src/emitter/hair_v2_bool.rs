//! Boolean simplification, `FUnord* -> !FOrd*` canonicalization,
//! `Or`/`And`-over-`Select` distributive factoring, and dominator-tree
//! edge-fact propagation for [`super::hair_v2`].

use victory_spirv::det::{HashMap, HashSet};

use super::bool_dom::propagate_dom_facts;
use super::ir::{
    Cfg, FuncIr, OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_FORD_NE,
    OP_FUNORD_EQ, OP_FUNORD_GE, OP_FUNORD_GT, OP_FUNORD_LE, OP_FUNORD_LT, OP_FUNORD_NE,
    OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_SELECT, ModuleIr, def_id, enc, inst_op,
    prune_dead_pure, remap_func,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BoolStats {
    pub(crate) funord_not: usize,
    pub(crate) factored: usize,
    pub(crate) identities: usize,
    pub(crate) dom_facts: usize,
}

impl BoolStats {
    pub(crate) fn any(self) -> bool {
        self.funord_not > 0 || self.factored > 0 || self.identities > 0 || self.dom_facts > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.funord_not += o.funord_not;
        self.factored += o.factored;
        self.identities += o.identities;
        self.dom_facts += o.dom_facts;
    }
}

/// `funord_mode`: 0 = off, 1 = same-block, 2 = cross-block.
pub(super) fn run(m: &mut ModuleIr, factor_select: bool, funord_mode: u8) -> BoolStats {
    let mut stats = BoolStats::default();
    if m.bool_ty == 0 {
        return stats;
    }
    let true_id = m.get_or_add_bool(true);
    let false_id = m.get_or_add_bool(false);
    let bool_ty = m.bool_ty;
    let mut next_id = m.word_header[3];

    for f in &mut m.funcs {
        let cfg = Cfg::build(f);
        if funord_mode > 0 {
            stats.funord_not += canon_funord(f, &cfg, bool_ty, funord_mode == 2, &mut next_id);
        }
        stats.identities += fold_identities(f, bool_ty, true_id, false_id);
        stats.dom_facts += propagate_dom_facts(f, &cfg, true_id, false_id);
        if factor_select {
            stats.factored += factor_select_trees(f, bool_ty, true_id, false_id, &mut next_id);
            stats.identities += fold_identities(f, bool_ty, true_id, false_id);
            stats.dom_facts += propagate_dom_facts(f, &cfg, true_id, false_id);
        }
        prune_dead_pure(f);
    }
    m.word_header[3] = next_id;
    stats
}

fn funord_opposite(op: u32) -> Option<u32> {
    match op {
        OP_FUNORD_GE => Some(OP_FORD_LT),
        OP_FUNORD_GT => Some(OP_FORD_LE),
        OP_FUNORD_LE => Some(OP_FORD_GT),
        OP_FUNORD_LT => Some(OP_FORD_GE),
        OP_FUNORD_EQ => Some(OP_FORD_NE),
        OP_FUNORD_NE => Some(OP_FORD_EQ),
        _ => None,
    }
}

fn canon_funord(
    f: &mut FuncIr,
    cfg: &Cfg,
    bool_ty: u32,
    cross_block: bool,
    next_id: &mut u32,
) -> usize {
    let mut scoped: HashMap<(u32, u32, u32), u32> = HashMap::default();
    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut inserts: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut count = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn visit(
        bi: usize,
        f: &FuncIr,
        cfg: &Cfg,
        bool_ty: u32,
        cross_block: bool,
        next_id: &mut u32,
        scoped: &mut HashMap<(u32, u32, u32), u32>,
        remap: &mut HashMap<u32, u32>,
        inserts: &mut Vec<(usize, usize, Vec<u32>)>,
        count: &mut usize,
    ) {
        if !cross_block {
            scoped.clear();
        }
        let mut pushed = Vec::new();
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            let op = inst_op(inst);
            if matches!(
                op,
                OP_FORD_EQ | OP_FORD_NE | OP_FORD_LT | OP_FORD_GT | OP_FORD_LE | OP_FORD_GE
            ) && inst.len() == 5
                && inst[1] == bool_ty
            {
                let key = (op, inst[3], inst[4]);
                if let std::collections::hash_map::Entry::Vacant(e) = scoped.entry(key) {
                    e.insert(inst[2]);
                    pushed.push(key);
                }
            } else if let Some(opp) = funord_opposite(op)
                && inst.len() == 5
                && inst[1] == bool_ty
            {
                let (a, b) = (inst[3], inst[4]);
                let found = scoped.get(&(opp, a, b)).copied().or_else(|| {
                    let sym = match opp {
                        OP_FORD_LT => Some(OP_FORD_GT),
                        OP_FORD_GT => Some(OP_FORD_LT),
                        OP_FORD_LE => Some(OP_FORD_GE),
                        OP_FORD_GE => Some(OP_FORD_LE),
                        OP_FORD_EQ => Some(OP_FORD_EQ),
                        OP_FORD_NE => Some(OP_FORD_NE),
                        _ => None,
                    }?;
                    scoped.get(&(sym, b, a)).copied()
                });
                if let Some(ford_id) = found {
                    let nid = *next_id;
                    *next_id += 1;
                    inserts.push((bi, ii, enc(OP_LOGICAL_NOT, &[bool_ty, nid, ford_id])));
                    remap.insert(inst[2], nid);
                    *count += 1;
                }
            }
        }
        for &c in &cfg.dom_children[bi] {
            visit(c, f, cfg, bool_ty, cross_block, next_id, scoped, remap, inserts, count);
        }
        if cross_block {
            for k in pushed {
                scoped.remove(&k);
            }
        }
    }

    if !f.blocks.is_empty() {
        visit(0, f, cfg, bool_ty, cross_block, next_id, &mut scoped, &mut remap, &mut inserts, &mut count);
    }
    if count > 0 {
        for (bi, ii, inst) in inserts.into_iter().rev() {
            f.blocks[bi].insts[ii] = inst;
        }
        remap_func(f, &remap);
    }
    count
}

fn fold_identities(f: &mut FuncIr, bool_ty: u32, true_id: u32, false_id: u32) -> usize {
    let mut total = 0usize;
    for _ in 0..4 {
        let mut not_of: HashMap<u32, u32> = HashMap::default();
        let mut bin_of: HashMap<u32, (u32, u32, u32)> = HashMap::default();
        let mut remap: HashMap<u32, u32> = HashMap::default();
        let mut changed = 0usize;

        let res = |id: u32, remap: &HashMap<u32, u32>| -> u32 {
            let mut x = id;
            let mut s = 0;
            while let Some(&n) = remap.get(&x) {
                if n == x || s >= 32 {
                    break;
                }
                x = n;
                s += 1;
            }
            x
        };

        for b in &mut f.blocks {
            for inst in &mut b.insts {
                let op = inst_op(inst);
                if inst.len() < 4 || inst[1] != bool_ty {
                    // Still handle non-bool Select(c, x, x) and Select(true/false, a, b).
                    if op == OP_SELECT && inst.len() == 6 {
                        let c = res(inst[3], &remap);
                        let t = res(inst[4], &remap);
                        let e = res(inst[5], &remap);
                        if t == e || c == true_id {
                            remap.insert(inst[2], t);
                            changed += 1;
                        } else if c == false_id {
                            remap.insert(inst[2], e);
                            changed += 1;
                        } else if let Some(&nc) = not_of.get(&c) {
                            inst[3] = nc;
                            inst[4] = e;
                            inst[5] = t;
                            changed += 1;
                        }
                    }
                    continue;
                }
                let id = inst[2];
                match op {
                    OP_LOGICAL_NOT if inst.len() == 4 => {
                        let a = res(inst[3], &remap);
                        if a == true_id {
                            remap.insert(id, false_id);
                            changed += 1;
                        } else if a == false_id {
                            remap.insert(id, true_id);
                            changed += 1;
                        } else if let Some(&x) = not_of.get(&a) {
                            remap.insert(id, x);
                            changed += 1;
                        } else {
                            not_of.insert(id, a);
                        }
                    }
                    OP_LOGICAL_OR if inst.len() == 5 => {
                        let a = res(inst[3], &remap);
                        let e = res(inst[4], &remap);
                        if a == true_id || e == true_id {
                            remap.insert(id, true_id);
                            changed += 1;
                        } else if a == false_id {
                            remap.insert(id, e);
                            changed += 1;
                        } else if e == false_id || a == e {
                            remap.insert(id, a);
                            changed += 1;
                        } else if is_neg(&not_of, a, e) {
                            remap.insert(id, true_id);
                            changed += 1;
                        } else if let Some(s) = absorb(OP_LOGICAL_OR, OP_LOGICAL_AND, a, e, &bin_of, &not_of) {
                            match s {
                                Absorb::Id(x) => {
                                    remap.insert(id, x);
                                    changed += 1;
                                }
                                Absorb::Pair(x, y) => {
                                    *inst = enc(OP_LOGICAL_OR, &[bool_ty, id, x, y]);
                                    bin_of.insert(id, (OP_LOGICAL_OR, x, y));
                                    changed += 1;
                                }
                            }
                        } else {
                            bin_of.insert(id, (OP_LOGICAL_OR, a, e));
                        }
                    }
                    OP_LOGICAL_AND if inst.len() == 5 => {
                        let a = res(inst[3], &remap);
                        let e = res(inst[4], &remap);
                        if a == false_id || e == false_id {
                            remap.insert(id, false_id);
                            changed += 1;
                        } else if a == true_id {
                            remap.insert(id, e);
                            changed += 1;
                        } else if e == true_id || a == e {
                            remap.insert(id, a);
                            changed += 1;
                        } else if is_neg(&not_of, a, e) {
                            remap.insert(id, false_id);
                            changed += 1;
                        } else if let Some(s) = absorb(OP_LOGICAL_AND, OP_LOGICAL_OR, a, e, &bin_of, &not_of) {
                            match s {
                                Absorb::Id(x) => {
                                    remap.insert(id, x);
                                    changed += 1;
                                }
                                Absorb::Pair(x, y) => {
                                    *inst = enc(OP_LOGICAL_AND, &[bool_ty, id, x, y]);
                                    bin_of.insert(id, (OP_LOGICAL_AND, x, y));
                                    changed += 1;
                                }
                            }
                        } else {
                            bin_of.insert(id, (OP_LOGICAL_AND, a, e));
                        }
                    }
                    OP_SELECT if inst.len() == 6 => {
                        let c = res(inst[3], &remap);
                        let t = res(inst[4], &remap);
                        let e = res(inst[5], &remap);
                        if t == e || c == true_id {
                            remap.insert(id, t);
                            changed += 1;
                        } else if c == false_id {
                            remap.insert(id, e);
                            changed += 1;
                        } else if t == true_id && e == false_id {
                            remap.insert(id, c);
                            changed += 1;
                        } else if t == false_id && e == true_id {
                            *inst = enc(OP_LOGICAL_NOT, &[bool_ty, id, c]);
                            not_of.insert(id, c);
                            changed += 1;
                        } else if t == true_id || c == t {
                            *inst = enc(OP_LOGICAL_OR, &[bool_ty, id, c, e]);
                            bin_of.insert(id, (OP_LOGICAL_OR, c, e));
                            changed += 1;
                        } else if e == false_id || c == e {
                            *inst = enc(OP_LOGICAL_AND, &[bool_ty, id, c, t]);
                            bin_of.insert(id, (OP_LOGICAL_AND, c, t));
                            changed += 1;
                        } else if let Some(&nc) = not_of.get(&c) {
                            inst[3] = nc;
                            inst[4] = e;
                            inst[5] = t;
                            changed += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        if changed == 0 {
            break;
        }
        total += changed;
        remap_func(f, &remap);
    }
    total
}

fn is_neg(not_of: &HashMap<u32, u32>, a: u32, b: u32) -> bool {
    not_of.get(&a) == Some(&b) || not_of.get(&b) == Some(&a)
}

enum Absorb {
    Id(u32),
    Pair(u32, u32),
}

fn absorb(
    outer: u32,
    inner: u32,
    a: u32,
    b: u32,
    bin_of: &HashMap<u32, (u32, u32, u32)>,
    not_of: &HashMap<u32, u32>,
) -> Option<Absorb> {
    for (x, y) in [(a, b), (b, a)] {
        if let Some(&(op, p, q)) = bin_of.get(&y) {
            if op == inner {
                if p == x || q == x {
                    return Some(Absorb::Id(x));
                }
                if is_neg(not_of, x, p) {
                    return Some(Absorb::Pair(x, q));
                }
                if is_neg(not_of, x, q) {
                    return Some(Absorb::Pair(x, p));
                }
            } else if op == outer && (p == x || q == x) {
                return Some(Absorb::Id(y));
            }
        }
    }
    None
}

fn flatten_tree(
    id: u32,
    op: u32,
    defs: &HashMap<u32, &[u32]>,
    depth: u32,
    out: &mut Vec<u32>,
    seen: &mut HashSet<u32>,
) {
    if depth > 0
        && let Some(&inst) = defs.get(&id)
        && inst_op(inst) == op
        && inst.len() == 5
    {
        flatten_tree(inst[3], op, defs, depth - 1, out, seen);
        flatten_tree(inst[4], op, defs, depth - 1, out, seen);
        return;
    }
    if seen.insert(id) {
        out.push(id);
    }
}

fn factor_select_trees(
    f: &mut FuncIr,
    bool_ty: u32,
    true_id: u32,
    false_id: u32,
    next_id: &mut u32,
) -> usize {
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(d) = def_id(inst)
                && matches!(inst_op(inst), OP_LOGICAL_OR | OP_LOGICAL_AND | OP_SELECT)
            {
                defs.insert(d, inst.clone());
            }
        }
    }
    let defs_ref: HashMap<u32, &[u32]> = defs.iter().map(|(&k, v)| (k, v.as_slice())).collect();

    // Only factor Select(p, t, e) when the extracted common set is non-empty AND
    // the new residual Select(p, t_rem, e_rem) either shrinks or exposes invariance.
    let mut replacements: Vec<(usize, usize, Vec<Vec<u32>>)> = Vec::new();
    let mut count = 0usize;
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst_op(inst) != OP_SELECT || inst.len() != 6 || inst[1] != bool_ty {
                continue;
            }
            let (id, p, t, e) = (inst[2], inst[3], inst[4], inst[5]);
            let mut matched = false;
            for (op, identity) in [(OP_LOGICAL_OR, false_id), (OP_LOGICAL_AND, true_id)] {
                let mut ts = Vec::new();
                let mut es = Vec::new();
                let mut ts_set = HashSet::default();
                let mut es_set = HashSet::default();
                flatten_tree(t, op, &defs_ref, 5, &mut ts, &mut ts_set);
                flatten_tree(e, op, &defs_ref, 5, &mut es, &mut es_set);
                if ts.len() == 1 && es.len() == 1 {
                    continue;
                }
                let common: Vec<u32> = ts.iter().copied().filter(|x| es_set.contains(x)).collect();
                if common.is_empty() {
                    continue;
                }
                let common_set: HashSet<u32> = common.iter().copied().collect();
                let t_rem: Vec<u32> = ts.into_iter().filter(|x| !common_set.contains(x)).collect();
                let e_rem: Vec<u32> = es.into_iter().filter(|x| !common_set.contains(x)).collect();
                let mut seq = Vec::new();
                let mut emit_chain = |elems: &[u32]| -> u32 {
                    if elems.is_empty() {
                        return identity;
                    }
                    let mut acc = elems[0];
                    for &x in &elems[1..] {
                        let nid = *next_id;
                        *next_id += 1;
                        seq.push(enc(op, &[bool_ty, nid, acc, x]));
                        acc = nid;
                    }
                    acc
                };
                let t_id = emit_chain(&t_rem);
                let e_id = emit_chain(&e_rem);
                // Residual Select.
                let mut chain = common;
                if t_id != e_id {
                    let sel_id = *next_id;
                    *next_id += 1;
                    seq.push(enc(OP_SELECT, &[bool_ty, sel_id, p, t_id, e_id]));
                    chain.push(sel_id);
                } else if t_id != identity {
                    chain.push(t_id);
                }
                // Combine common atoms + residual Select using `op`, ending in original `id`.
                let mut acc = chain[0];
                if chain.len() == 1 {
                    seq.push(enc(OP_LOGICAL_OR, &[bool_ty, id, acc, acc]));
                } else {
                    for (idx, &x) in chain[1..].iter().enumerate() {
                        let dst = if idx + 2 == chain.len() {
                            id
                        } else {
                            let nid = *next_id;
                            *next_id += 1;
                            nid
                        };
                        seq.push(enc(op, &[bool_ty, dst, acc, x]));
                        acc = dst;
                    }
                }
                replacements.push((bi, ii, seq));
                count += 1;
                matched = true;
                break;
            }
            let _ = matched;
        }
    }
    if count > 0 {
        for (bi, ii, seq) in replacements.into_iter().rev() {
            let b = &mut f.blocks[bi];
            b.insts.remove(ii);
            for (k, inst) in seq.into_iter().enumerate() {
                b.insts.insert(ii + k, inst);
            }
        }
    }
    count
}
