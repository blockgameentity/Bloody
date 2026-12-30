//! Descriptor-guard & constant-range simplifications for [`super::hair_v2`]:
//! - `Select(IEqual(Select(c, x, 0), 0), K, Select(c, x, 0))` -> `Select(c && x != 0, x, K)`
//!   (merges duplicate descriptor stride fallbacks like `%450` and `%941` in `aae719f5`).
//! - Constant-threshold implication for `SGreaterThanEqual`/`UGreaterThanEqual`/`ULessThan`
//!   inside `LogicalAnd`/`LogicalOr` and across dominated blocks (`%690 >= 1084` implies `>= 700`).
//! - Guarded `Select(outer, expr(Select(p, a, b)), def)` -> reuses dominating `Select(outer && p, a, b)`.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::ir::{
    Cfg, FuncIr, ModuleIr, OP_BRANCH_COND, OP_IEQUAL, OP_INOT_EQUAL, OP_LOGICAL_AND,
    OP_LOGICAL_OR, OP_PHI, OP_SELECT, def_id, inst_op, prune_dead_pure, remap_func,
    visit_operands,
};

const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UGE: u32 = Op::UGreaterThanEqual as u32;
const OP_ULT: u32 = Op::ULessThan as u32;
const OP_ULE: u32 = Op::ULessThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DescStats {
    pub(crate) stride_canon: usize,
    pub(crate) range_impl: usize,
    pub(crate) guarded_sel: usize,
}

impl DescStats {
    pub(crate) fn any(self) -> bool {
        self.stride_canon > 0 || self.range_impl > 0 || self.guarded_sel > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.stride_canon += o.stride_canon;
        self.range_impl += o.range_impl;
        self.guarded_sel += o.guarded_sel;
    }
}

pub(super) fn run(m: &mut ModuleIr) -> DescStats {
    let mut stats = DescStats::default();
    let bool_ty = m.bool_ty;
    if bool_ty == 0 {
        return stats;
    }
    let true_id = m.get_or_add_bool(true);
    let false_id = m.get_or_add_bool(false);
    let const_u32 = m.const_u32.clone();
    let mut next_id = m.word_header[3];

    for f in &mut m.funcs {
        stats.stride_canon += canon_stride_fallback(f, bool_ty, &const_u32, &mut next_id);
        stats.range_impl += simplify_range_logic(f, bool_ty, true_id, false_id, &const_u32);
        stats.guarded_sel += reuse_guarded_select(f, bool_ty);
        prune_dead_pure(f);
    }
    m.word_header[3] = next_id;
    stats
}

/// Rewrites `Select(IEqual(Select(c, x, 0), 0), K, Select(c, x, 0))` (where `K != 0`)
/// into `Select(LogicalAnd(c, INotEqual(x, 0)), x, K)` ONLY when a matching
/// `Select(cond, x, K)` already exists (so it strictly merges and never adds net ops).
fn canon_stride_fallback(
    f: &mut FuncIr,
    bool_ty: u32,
    const_u32: &HashMap<u32, u32>,
    next_id: &mut u32,
) -> usize {
    if f.blocks.is_empty() {
        return 0;
    }
    let cfg = Cfg::build(f);
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(d) = def_id(inst) {
                defs.insert(d, inst.clone());
                def_loc.insert(d, (bi, ii));
            }
        }
    }
    let collect_and_set = |root: u32| -> HashSet<u32> {
        let mut set = HashSet::default();
        let mut work = vec![(root, 0u32)];
        while let Some((cur, depth)) = work.pop() {
            if depth > 6 {
                continue;
            }
            if let Some(di) = defs.get(&cur)
                && inst_op(di) == OP_LOGICAL_AND
                && di.len() == 5
            {
                work.push((di[3], depth + 1));
                work.push((di[4], depth + 1));
            } else {
                set.insert(cur);
            }
        }
        set
    };
    // Index existing `Select(cond, x, K)` candidates where `cond` is a LogicalAnd containing `x != 0`.
    type StrideCand = (u32, HashSet<u32>, u32);
    let mut existing: HashMap<(u32, u32), Vec<StrideCand>> = HashMap::default();
    for (&id, inst) in &defs {
        if inst_op(inst) == OP_SELECT
            && inst.len() == 6
            && let Some(&kv) = const_u32.get(&inst[5])
            && kv != 0
        {
            let atoms = collect_and_set(inst[3]);
            for &a in &atoms {
                if let Some(ai) = defs.get(&a)
                    && inst_op(ai) == OP_INOT_EQUAL
                    && ai.len() == 5
                    && ((ai[3] == inst[4] && const_u32.get(&ai[4]) == Some(&0))
                        || (ai[4] == inst[4] && const_u32.get(&ai[3]) == Some(&0)))
                {
                    existing
                        .entry((inst[4], kv))
                        .or_default()
                        .push((id, atoms.clone(), a));
                }
            }
        }
    }
    if existing.is_empty() {
        return 0;
    }
    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut count = 0usize;
    let _ = (bool_ty, next_id);
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst_op(inst) != OP_SELECT || inst.len() != 6 {
                continue;
            }
            let (id, eq_id, k_id, t_id) = (inst[2], inst[3], inst[4], inst[5]);
            let Some(&k_val) = const_u32.get(&k_id) else {
                continue;
            };
            if k_val == 0 {
                continue;
            }
            let Some(eq_inst) = defs.get(&eq_id) else {
                continue;
            };
            if inst_op(eq_inst) != OP_IEQUAL || eq_inst.len() != 5 {
                continue;
            }
            let zero_id = if eq_inst[3] == t_id && const_u32.get(&eq_inst[4]) == Some(&0) {
                eq_inst[4]
            } else if eq_inst[4] == t_id && const_u32.get(&eq_inst[3]) == Some(&0) {
                eq_inst[3]
            } else {
                continue;
            };
            let Some(t_inst) = defs.get(&t_id) else {
                continue;
            };
            if inst_op(t_inst) != OP_SELECT || t_inst.len() != 6 || t_inst[5] != zero_id {
                continue;
            }
            let (c, x) = (t_inst[3], t_inst[4]);
            let c_atoms = collect_and_set(c);
            if let Some(cands) = existing.get(&(x, k_val))
                && let Some(&(target_id, _, _)) = cands.iter().find(|(tid, atoms, nz_id)| {
                    *tid != id
                        && atoms.len() == c_atoms.len() + 1
                        && atoms.contains(nz_id)
                        && c_atoms.iter().all(|ca| atoms.contains(ca))
                        && def_loc.get(tid).is_some_and(|&(tbi, tii)| {
                            if tbi == bi {
                                tii < ii
                            } else {
                                cfg.dominates(tbi, bi)
                            }
                        })
                })
            {
                remap.insert(id, target_id);
                count += 1;
            }
        }
    }
    if !remap.is_empty() {
        remap_func(f, &remap);
    }
    count
}

#[derive(Clone, Copy, Debug)]
struct Range {
    ulo: u32,
    uhi: u32,
    slo: i32,
    shi: i32,
}

impl Default for Range {
    fn default() -> Self {
        Self { ulo: 0, uhi: u32::MAX, slo: i32::MIN, shi: i32::MAX }
    }
}

impl Range {
    fn apply(&mut self, op: u32, c: u32, truth: bool) {
        let eff = if truth { op } else { negate_cmp(op) };
        match eff {
            OP_UGE => self.ulo = self.ulo.max(c),
            OP_UGT => self.ulo = self.ulo.max(c.saturating_add(1)),
            OP_ULE => self.uhi = self.uhi.min(c),
            OP_ULT => self.uhi = self.uhi.min(c.saturating_sub(1)),
            OP_SGE => self.slo = self.slo.max(c as i32),
            OP_SGT => self.slo = self.slo.max((c as i32).saturating_add(1)),
            OP_SLE => self.shi = self.shi.min(c as i32),
            OP_SLT => self.shi = self.shi.min((c as i32).saturating_sub(1)),
            _ => {}
        }
    }

    fn eval(&self, op: u32, c: u32) -> Option<bool> {
        let cs = c as i32;
        match op {
            OP_UGE if self.ulo >= c => Some(true),
            OP_UGE if self.uhi < c => Some(false),
            OP_UGT if self.ulo > c => Some(true),
            OP_UGT if self.uhi <= c => Some(false),
            OP_ULE if self.uhi <= c => Some(true),
            OP_ULE if self.ulo > c => Some(false),
            OP_ULT if self.uhi < c => Some(true),
            OP_ULT if self.ulo >= c => Some(false),
            OP_SGE if self.slo >= cs => Some(true),
            OP_SGE if self.shi < cs => Some(false),
            OP_SGT if self.slo > cs => Some(true),
            OP_SGT if self.shi <= cs => Some(false),
            OP_SLE if self.shi <= cs => Some(true),
            OP_SLE if self.slo > cs => Some(false),
            OP_SLT if self.shi < cs => Some(true),
            OP_SLT if self.slo >= cs => Some(false),
            _ => None,
        }
    }
}

fn negate_cmp(op: u32) -> u32 {
    match op {
        OP_UGE => OP_ULT, OP_UGT => OP_ULE, OP_ULE => OP_UGT, OP_ULT => OP_UGE,
        OP_SGE => OP_SLT, OP_SGT => OP_SLE, OP_SLE => OP_SGT, OP_SLT => OP_SGE,
        _ => op,
    }
}

fn flip_cmp(op: u32) -> u32 {
    match op {
        OP_UGE => OP_ULE, OP_UGT => OP_ULT, OP_ULE => OP_UGE, OP_ULT => OP_UGT,
        OP_SGE => OP_SLE, OP_SGT => OP_SLT, OP_SLE => OP_SGE, OP_SLT => OP_SGT,
        _ => op,
    }
}

fn extract_cmp(inst: &[u32], const_u32: &HashMap<u32, u32>) -> Option<(u32, u32, u32)> {
    let op = inst_op(inst);
    if !matches!(op, OP_UGT | OP_UGE | OP_ULT | OP_ULE | OP_SGT | OP_SGE | OP_SLT | OP_SLE)
        || inst.len() != 5
    {
        return None;
    }
    if let Some(&c) = const_u32.get(&inst[4]) {
        Some((op, inst[3], c))
    } else if let Some(&c) = const_u32.get(&inst[3]) {
        Some((flip_cmp(op), inst[4], c))
    } else {
        None
    }
}

fn collect_and_facts(
    id: u32,
    defs: &HashMap<u32, Vec<u32>>,
    const_u32: &HashMap<u32, u32>,
    out: &mut HashMap<u32, Range>,
    depth: u32,
) {
    if depth > 6 {
        return;
    }
    let Some(inst) = defs.get(&id) else {
        return;
    };
    if inst_op(inst) == OP_LOGICAL_AND && inst.len() == 5 {
        collect_and_facts(inst[3], defs, const_u32, out, depth + 1);
        collect_and_facts(inst[4], defs, const_u32, out, depth + 1);
    } else if let Some((op, var, c)) = extract_cmp(inst, const_u32) {
        out.entry(var).or_default().apply(op, c, true);
    }
}

fn simplify_range_logic(
    f: &mut FuncIr,
    bool_ty: u32,
    true_id: u32,
    false_id: u32,
    const_u32: &HashMap<u32, u32>,
) -> usize {
    if f.blocks.is_empty() {
        return 0;
    }
    let cfg = Cfg::build(f);
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(d) = def_id(inst) {
                defs.insert(d, inst.clone());
            }
        }
    }
    let mut count = 0usize;
    let mut remap: HashMap<u32, u32> = HashMap::default();

    // 1. Local `LogicalAnd` / `LogicalOr` implication folding.
    for b in &f.blocks {
        for inst in &b.insts {
            let op = inst_op(inst);
            if inst.len() != 5 || inst[1] != bool_ty {
                continue;
            }
            if op == OP_LOGICAL_AND {
                let mut f3 = HashMap::default();
                let mut f4 = HashMap::default();
                collect_and_facts(inst[3], &defs, const_u32, &mut f3, 0);
                collect_and_facts(inst[4], &defs, const_u32, &mut f4, 0);
                if let Some((cop, var, c)) = defs.get(&inst[4]).and_then(|d| extract_cmp(d, const_u32))
                    && let Some(r) = f3.get(&var)
                    && let Some(ans) = r.eval(cop, c)
                {
                    remap.insert(inst[2], if ans { inst[3] } else { false_id });
                    count += 1;
                    continue;
                }
                if let Some((cop, var, c)) = defs.get(&inst[3]).and_then(|d| extract_cmp(d, const_u32))
                    && let Some(r) = f4.get(&var)
                    && let Some(ans) = r.eval(cop, c)
                {
                    remap.insert(inst[2], if ans { inst[4] } else { false_id });
                    count += 1;
                }
            } else if op == OP_LOGICAL_OR
                && let (Some((op1, v1, c1)), Some((op2, v2, c2))) = (
                    defs.get(&inst[3]).and_then(|d| extract_cmp(d, const_u32)),
                    defs.get(&inst[4]).and_then(|d| extract_cmp(d, const_u32)),
                )
                && v1 == v2
            {
                let mut r1 = Range::default();
                r1.apply(op1, c1, false);
                if r1.eval(op2, c2) == Some(true) {
                    remap.insert(inst[2], inst[4]);
                    count += 1;
                } else {
                    let mut r2 = Range::default();
                    r2.apply(op2, c2, false);
                    if r2.eval(op1, c1) == Some(true) {
                        remap.insert(inst[2], inst[3]);
                        count += 1;
                    }
                }
            }
        }
    }

    // 2. Dominator-tree edge-range propagation.
    let mut known: HashMap<u32, Range> = HashMap::default();
    #[allow(clippy::too_many_arguments)]
    fn visit(
        bi: usize,
        f: &mut FuncIr,
        cfg: &Cfg,
        defs: &HashMap<u32, Vec<u32>>,
        const_u32: &HashMap<u32, u32>,
        true_id: u32,
        false_id: u32,
        known: &mut HashMap<u32, Range>,
        remap: &mut HashMap<u32, u32>,
        count: &mut usize,
    ) {
        let mut saved: Vec<(u32, Option<Range>)> = Vec::new();
        if cfg.preds[bi].len() == 1 {
            let p = cfg.preds[bi][0];
            if let Some(term) = f.blocks[p].insts.last()
                && inst_op(term) == OP_BRANCH_COND
                && term.len() >= 4
                && term[2] != term[3]
            {
                let truth = if f.blocks[bi].label == term[2] {
                    Some(true)
                } else if f.blocks[bi].label == term[3] {
                    Some(false)
                } else {
                    None
                };
                if let Some(t) = truth {
                    if t {
                        let mut delta = HashMap::default();
                        collect_and_facts(term[1], defs, const_u32, &mut delta, 0);
                        for (v, dr) in delta {
                            let prev = known.get(&v).copied();
                            saved.push((v, prev));
                            let e = known.entry(v).or_default();
                            e.ulo = e.ulo.max(dr.ulo);
                            e.uhi = e.uhi.min(dr.uhi);
                            e.slo = e.slo.max(dr.slo);
                            e.shi = e.shi.min(dr.shi);
                        }
                    } else if let Some((op, v, c)) = defs.get(&term[1]).and_then(|d| extract_cmp(d, const_u32)) {
                        let prev = known.get(&v).copied();
                        saved.push((v, prev));
                        known.entry(v).or_default().apply(op, c, false);
                    }
                }
            }
        }
        if !known.is_empty() {
            for inst in &f.blocks[bi].insts {
                if let Some((op, v, c)) = extract_cmp(inst, const_u32)
                    && let Some(r) = known.get(&v)
                    && let Some(ans) = r.eval(op, c)
                    && !remap.contains_key(&inst[2])
                {
                    remap.insert(inst[2], if ans { true_id } else { false_id });
                    *count += 1;
                }
            }
        }
        let children = cfg.dom_children[bi].clone();
        for ch in children {
            visit(ch, f, cfg, defs, const_u32, true_id, false_id, known, remap, count);
        }
        for (v, prev) in saved.into_iter().rev() {
            match prev {
                Some(r) => {
                    known.insert(v, r);
                }
                None => {
                    known.remove(&v);
                }
            }
        }
    }
    visit(0, f, &cfg, &defs, const_u32, true_id, false_id, &mut known, &mut remap, &mut count);

    if !remap.is_empty() {
        remap_func(f, &remap);
    }
    count
}

/// If `s_inner = Select(p, a, b)` is ONLY used inside pure single-use chains feeding
/// `s_outer = Select(outer, ..., _)` (on the true arm), and a dominating
/// `s_guarded = Select(outer && p, a, b)` exists, replace `s_inner` with `s_guarded`.
fn reuse_guarded_select(f: &mut FuncIr, _bool_ty: u32) -> usize {
    if f.blocks.is_empty() {
        return 0;
    }
    let cfg = Cfg::build(f);
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    let mut uses: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut non_def_uses: HashSet<u32> = HashSet::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            let d = def_id(inst);
            if let Some(id) = d {
                defs.insert(id, inst.clone());
                def_loc.insert(id, (bi, ii));
            }
            if op == OP_PHI {
                let mut k = 3;
                while k + 1 < inst.len() {
                    non_def_uses.insert(inst[k]);
                    k += 2;
                }
            } else {
                visit_operands(inst, op, |u| {
                    if let Some(id) = d {
                        uses.entry(u).or_default().push(id);
                    } else {
                        non_def_uses.insert(u);
                    }
                });
            }
        }
    }

    // Index `Select(and_cond, a, b)` -> `(outer, p, guarded_id)`.
    let mut guarded_map: HashMap<(u32, u32, u32, u32), u32> = HashMap::default();
    for (&id, inst) in &defs {
        if inst_op(inst) == OP_SELECT
            && inst.len() == 6
            && let Some(ci) = defs.get(&inst[3])
            && inst_op(ci) == OP_LOGICAL_AND
            && ci.len() == 5
        {
            guarded_map.insert((ci[3], ci[4], inst[4], inst[5]), id);
            guarded_map.insert((ci[4], ci[3], inst[4], inst[5]), id);
        }
    }
    if guarded_map.is_empty() {
        return 0;
    }

    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut count = 0usize;
    for (&id, inst) in &defs {
        if inst_op(inst) != OP_SELECT || inst.len() != 6 || non_def_uses.contains(&id) {
            continue;
        }
        let (p, a, b) = (inst[3], inst[4], inst[5]);
        // Check if every use flows solely into the true arm of a `Select(outer, ..., _)`
        // sharing the same `outer`.
        let mut outer_found: Option<u32> = None;
        let mut ok = true;
        let mut work = vec![id];
        let mut seen = HashSet::default();
        while let Some(cur) = work.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if non_def_uses.contains(&cur) {
                ok = false;
                break;
            }
            let Some(us) = uses.get(&cur) else {
                continue;
            };
            for &u in us {
                let Some(ui) = defs.get(&u) else {
                    ok = false;
                    break;
                };
                if inst_op(ui) == OP_SELECT && ui.len() == 6 && ui[4] == cur && ui[3] != cur && ui[5] != cur {
                    let o = ui[3];
                    match outer_found {
                        None => outer_found = Some(o),
                        Some(prev) if prev == o => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                } else if matches!(inst_op(ui), OP_PHI) {
                    ok = false;
                    break;
                } else {
                    work.push(u);
                }
            }
            if !ok {
                break;
            }
        }
        if ok
            && let Some(outer) = outer_found
            && let Some(&guarded_id) = guarded_map.get(&(outer, p, a, b))
            && guarded_id != id
            && let Some(&(gbi, gii)) = def_loc.get(&guarded_id)
            && uses.get(&id).is_some_and(|us| {
                !us.is_empty()
                    && us.iter().all(|u| {
                    def_loc.get(u).is_some_and(|&(ubi, uii)| {
                        if gbi == ubi {
                            gii < uii
                        } else {
                            cfg.dominates(gbi, ubi)
                        }
                    })
                })
            })
        {
            remap.insert(id, guarded_id);
            count += 1;
        }
    }
    if !remap.is_empty() {
        remap_func(f, &remap);
    }
    count
}
