//! Dominator-edge branch facts, unsigned guard-range implication folding,
//! pure dominator-tree GVN (including `OpConvertUToPtr` / `OpAccessChain`),
//! and non-speculative same-loop-nest sibling LCA hoisting for
//! [`super::mesh_gbuf_4k_slim`].

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::OP_BRANCH_CONDITIONAL;
use super::super::hoist_gate::Gate;
use super::super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};
use super::{
    Block, Cfg, GLSL_FABS, GLSL_FMA, GLSL_SMAX, GLSL_SMIN, GLSL_UMAX, GLSL_UMIN, ModMeta,
    OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_COMPOSITE_EXTRACT, OP_CONVERT_U_TO_PTR, OP_EXT_INST, OP_IADD, OP_IN_BOUNDS_AC, OP_ISUB,
    OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_PHI, OP_SELECT, OP_SHL, OP_SHR_L,
    OP_UCONVERT, OP_UGE, OP_UGT, OP_ULE, OP_ULT, Stats, apply_remove, def_id_w, lca, rewrite_all,
};

const OP_FMUL: u32 = victory_spirv::ops::Op::FMul as u32;
const OP_FADD: u32 = victory_spirv::ops::Op::FAdd as u32;
const OP_IEQUAL: u32 = victory_spirv::ops::Op::IEqual as u32;
const OP_INOT_EQ: u32 = victory_spirv::ops::Op::INotEqual as u32;
const OP_FORD_EQ: u32 = victory_spirv::ops::Op::FOrdEqual as u32;
const OP_FORD_NE: u32 = victory_spirv::ops::Op::FOrdNotEqual as u32;
const OP_LOGICAL_EQ: u32 = victory_spirv::ops::Op::LogicalEqual as u32;
const OP_LOGICAL_NE: u32 = victory_spirv::ops::Op::LogicalNotEqual as u32;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    op: u32,
    ty: u32,
    nc: bool,
    args: Vec<u32>,
}

/// Unsigned range bounds on an SSA integer value along the current dominator path:
/// `lo <= x <= hi`.
#[derive(Clone, Copy)]
struct URange {
    lo: u64,
    hi: u64,
}

impl URange {
    const fn top() -> Self {
        Self { lo: 0, hi: u64::MAX }
    }
}

pub(super) fn fold_guard_facts(
    blocks: &mut [Block],
    cfg: &Cfg,
    meta: &mut ModMeta,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
    deleted: &mut HashSet<u32>,
    st: &mut Stats,
) -> bool {
    let mut bool_defs: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    for b in blocks.iter() {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if meta.bool_ty != 0 && o.len() >= 2 && o[0] == meta.bool_ty {
                bool_defs.insert(o[1], (op, o[2..].to_vec()));
            }
        }
    }
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut remove: HashSet<(usize, usize)> = HashSet::new();
    let mut facts: HashMap<u32, bool> = HashMap::new();
    let mut ranges: HashMap<u32, URange> = HashMap::new();
    let mut trail_b: Vec<(u32, Option<bool>)> = Vec::new();
    let mut trail_r: Vec<(u32, Option<URange>)> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn visit(
        bi: usize,
        blocks: &mut [Block],
        cfg: &Cfg,
        meta: &mut ModMeta,
        bound: &mut u32,
        new_consts: &mut Vec<Vec<u32>>,
        bool_defs: &HashMap<u32, (u32, Vec<u32>)>,
        facts: &mut HashMap<u32, bool>,
        ranges: &mut HashMap<u32, URange>,
        trail_b: &mut Vec<(u32, Option<bool>)>,
        trail_r: &mut Vec<(u32, Option<URange>)>,
        alias: &mut HashMap<u32, u32>,
        remove: &mut HashSet<(usize, usize)>,
        deleted: &mut HashSet<u32>,
        st: &mut Stats,
    ) {
        let tb_mark = trail_b.len();
        let tr_mark = trail_r.len();

        // Single-predecessor branch edge: guaranteed condition truth value.
        if cfg.preds[bi].len() == 1 {
            let pred = cfg.preds[bi][0];
            if let Some(term) = blocks[pred].insts.last()
                && (term[0] & 0xffff) == OP_BRANCH_CONDITIONAL
                && term.len() >= 4
                && term[2] != term[3]
            {
                let lbl = blocks[bi].label;
                if lbl == term[2] {
                    assert_fact(term[1], true, bool_defs, meta, facts, ranges, trail_b, trail_r);
                } else if lbl == term[3] {
                    assert_fact(term[1], false, bool_defs, meta, facts, ranges, trail_b, trail_r);
                }
            }
        }

        for (ii, iw) in blocks[bi].insts.iter().enumerate() {
            let (op, ty, res, args) = {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if o.len() < 2 {
                    continue;
                }
                (op, o[0], o[1], o[2..].to_vec())
            };
            if meta.dec_state.get(&res).copied().unwrap_or(0) != 0 {
                continue;
            }
            if op == OP_PHI {
                continue;
            }
            // Fold boolean comparisons implied by dominating unsigned ranges or branch facts.
            if meta.bool_ty != 0 && ty == meta.bool_ty {
                let known = facts.get(&res).copied().or_else(|| {
                    eval_ucmp_from_ranges(op, &args, meta, ranges)
                });
                if let Some(val) = known
                    && let Some(cid) = meta.ensure_bool_const(val, bound, new_consts)
                {
                    alias.insert(res, cid);
                    deleted.insert(res);
                    remove.insert((bi, ii));
                    st.guard_folded += 1;
                    continue;
                }
                if op == OP_LOGICAL_NOT
                    && args.len() == 1
                    && let Some(&v) = facts.get(&args[0])
                    && let Some(cid) = meta.ensure_bool_const(!v, bound, new_consts)
                {
                    alias.insert(res, cid);
                    deleted.insert(res);
                    remove.insert((bi, ii));
                    st.guard_folded += 1;
                    continue;
                }
                if matches!(op, OP_LOGICAL_AND | OP_LOGICAL_OR) && args.len() == 2 {
                    let fa = facts.get(&args[0]).copied();
                    let fb = facts.get(&args[1]).copied();
                    let target = if op == OP_LOGICAL_AND {
                        match (fa, fb) {
                            (Some(false), _) | (_, Some(false)) => {
                                meta.ensure_bool_const(false, bound, new_consts)
                            }
                            (Some(true), _) => Some(args[1]),
                            (_, Some(true)) => Some(args[0]),
                            _ => None,
                        }
                    } else {
                        match (fa, fb) {
                            (Some(true), _) | (_, Some(true)) => {
                                meta.ensure_bool_const(true, bound, new_consts)
                            }
                            (Some(false), _) => Some(args[1]),
                            (_, Some(false)) => Some(args[0]),
                            _ => None,
                        }
                    };
                    if let Some(t) = target {
                        alias.insert(res, t);
                        deleted.insert(res);
                        remove.insert((bi, ii));
                        st.guard_folded += 1;
                        continue;
                    }
                }
            }
            if op == OP_SELECT
                && args.len() == 3
                && let Some(&v) = facts.get(&args[0])
            {
                let t = if v { args[1] } else { args[2] };
                alias.insert(res, t);
                deleted.insert(res);
                remove.insert((bi, ii));
                st.guard_folded += 1;
            }
        }

        let children = cfg.children[bi].clone();
        for ch in children {
            visit(ch, blocks, cfg, meta, bound, new_consts, bool_defs, facts, ranges, trail_b, trail_r, alias, remove, deleted, st);
        }
        while trail_b.len() > tb_mark {
            let (id, prev) = trail_b.pop().unwrap();
            match prev { Some(v) => facts.insert(id, v), None => facts.remove(&id) };
        }
        while trail_r.len() > tr_mark {
            let (id, prev) = trail_r.pop().unwrap();
            match prev { Some(v) => ranges.insert(id, v), None => ranges.remove(&id) };
        }
    }

    visit(0, blocks, cfg, meta, bound, new_consts, &bool_defs, &mut facts, &mut ranges, &mut trail_b, &mut trail_r, &mut alias, &mut remove, deleted, st);
    if alias.is_empty() && remove.is_empty() {
        return false;
    }
    rewrite_all(blocks, &alias);
    apply_remove(blocks, &remove);
    true
}

#[allow(clippy::too_many_arguments)]
fn assert_fact(
    id: u32,
    val: bool,
    bool_defs: &HashMap<u32, (u32, Vec<u32>)>,
    meta: &ModMeta,
    facts: &mut HashMap<u32, bool>,
    ranges: &mut HashMap<u32, URange>,
    trail_b: &mut Vec<(u32, Option<bool>)>,
    trail_r: &mut Vec<(u32, Option<URange>)>,
) {
    if facts.get(&id) == Some(&val) {
        return;
    }
    let prev = facts.insert(id, val);
    trail_b.push((id, prev));
    let Some((op, args)) = bool_defs.get(&id) else { return };
    match (*op, val) {
        (OP_LOGICAL_NOT, _) if args.len() == 1 => {
            assert_fact(args[0], !val, bool_defs, meta, facts, ranges, trail_b, trail_r);
        }
        (OP_LOGICAL_AND, true) if args.len() == 2 => {
            assert_fact(args[0], true, bool_defs, meta, facts, ranges, trail_b, trail_r);
            assert_fact(args[1], true, bool_defs, meta, facts, ranges, trail_b, trail_r);
        }
        (OP_LOGICAL_OR, false) if args.len() == 2 => {
            assert_fact(args[0], false, bool_defs, meta, facts, ranges, trail_b, trail_r);
            assert_fact(args[1], false, bool_defs, meta, facts, ranges, trail_b, trail_r);
        }
        (OP_ULE | OP_ULT | OP_UGE | OP_UGT, _) if args.len() == 2 => {
            record_ucmp_range(*op, args[0], args[1], val, meta, ranges, trail_r);
        }
        _ => {}
    }
}

fn record_ucmp_range(
    op: u32,
    a: u32,
    b: u32,
    val: bool,
    meta: &ModMeta,
    ranges: &mut HashMap<u32, URange>,
    trail_r: &mut Vec<(u32, Option<URange>)>,
) {
    let tighten = |x: u32, lo: u64, hi: u64, ranges: &mut HashMap<u32, URange>, trail_r: &mut Vec<(u32, Option<URange>)>| {
        let cur = ranges.get(&x).copied().unwrap_or_else(URange::top);
        let next = URange { lo: cur.lo.max(lo), hi: cur.hi.min(hi) };
        if next.lo <= next.hi && (next.lo != cur.lo || next.hi != cur.hi) {
            let prev = ranges.insert(x, next);
            trail_r.push((x, prev));
        }
    };
    if let Some(&(_, c)) = meta.const_u64.get(&a) {
        // c op b
        match (op, val) {
            (OP_ULE, true) => tighten(b, c, u64::MAX, ranges, trail_r),
            (OP_ULE, false) if c > 0 => tighten(b, 0, c - 1, ranges, trail_r),
            (OP_ULT, true) if c < u64::MAX => tighten(b, c + 1, u64::MAX, ranges, trail_r),
            (OP_ULT, false) => tighten(b, 0, c, ranges, trail_r),
            (OP_UGE, true) => tighten(b, 0, c, ranges, trail_r),
            (OP_UGE, false) if c < u64::MAX => tighten(b, c + 1, u64::MAX, ranges, trail_r),
            (OP_UGT, true) if c > 0 => tighten(b, 0, c - 1, ranges, trail_r),
            (OP_UGT, false) => tighten(b, c, u64::MAX, ranges, trail_r),
            _ => {}
        }
    } else if let Some(&(_, c)) = meta.const_u64.get(&b) {
        // a op c
        match (op, val) {
            (OP_UGE, true) => tighten(a, c, u64::MAX, ranges, trail_r),
            (OP_UGE, false) if c > 0 => tighten(a, 0, c - 1, ranges, trail_r),
            (OP_UGT, true) if c < u64::MAX => tighten(a, c + 1, u64::MAX, ranges, trail_r),
            (OP_UGT, false) => tighten(a, 0, c, ranges, trail_r),
            (OP_ULE, true) => tighten(a, 0, c, ranges, trail_r),
            (OP_ULE, false) if c < u64::MAX => tighten(a, c + 1, u64::MAX, ranges, trail_r),
            (OP_ULT, true) if c > 0 => tighten(a, 0, c - 1, ranges, trail_r),
            (OP_ULT, false) => tighten(a, c, u64::MAX, ranges, trail_r),
            _ => {}
        }
    }
}

fn eval_ucmp_from_ranges(
    op: u32,
    args: &[u32],
    meta: &ModMeta,
    ranges: &HashMap<u32, URange>,
) -> Option<bool> {
    if args.len() != 2 || !matches!(op, OP_ULT | OP_ULE | OP_UGT | OP_UGE) {
        return None;
    }
    let ra = meta
        .const_u64
        .get(&args[0])
        .map(|&(_, c)| URange { lo: c, hi: c })
        .or_else(|| ranges.get(&args[0]).copied())?;
    let rb = meta
        .const_u64
        .get(&args[1])
        .map(|&(_, c)| URange { lo: c, hi: c })
        .or_else(|| ranges.get(&args[1]).copied())?;
    match op {
        OP_ULE if ra.hi <= rb.lo => Some(true),
        OP_ULE if ra.lo > rb.hi => Some(false),
        OP_ULT if ra.hi < rb.lo => Some(true),
        OP_ULT if ra.lo >= rb.hi => Some(false),
        OP_UGE if ra.lo >= rb.hi => Some(true),
        OP_UGE if ra.hi < rb.lo => Some(false),
        OP_UGT if ra.lo > rb.hi => Some(true),
        OP_UGT if ra.hi <= rb.lo => Some(false),
        _ => None,
    }
}

fn is_ext_pure(meta: &ModMeta, o: &[u32]) -> bool {
    o.len() >= 4
        && o[2] == meta.glsl_id
        && matches!(
            o[3],
            GLSL_FABS | GLSL_UMIN | GLSL_SMIN | GLSL_UMAX | GLSL_SMAX | GLSL_NMIN | GLSL_NMAX
                | GLSL_FMIN | GLSL_FMAX | GLSL_FMA | 31 | 32 | 62 | 58 | 6 | 7 | 8 | 9 | 10 | 27 | 28 | 73 | 74 | 75
        )
}

fn make_key(iw: &[u32], meta: &ModMeta) -> Option<(Key, u32)> {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    if o.len() < 2 {
        return None;
    }
    let (ty, res) = (o[0], o[1]);
    let dec = meta.dec_state.get(&res).copied().unwrap_or(0);
    if dec > 1 {
        return None;
    }
    let eligible = match op {
        OP_CONVERT_U_TO_PTR if o.len() == 3 => true,
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC if o.len() >= 4 => true,
        OP_EXT_INST => is_ext_pure(meta, o),
        OP_IADD | OP_ISUB | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_SHL | OP_SHR_L
        | OP_UCONVERT | OP_BITCAST | OP_SELECT | OP_COMPOSITE_EXTRACT | OP_LOGICAL_AND
        | OP_LOGICAL_OR | OP_LOGICAL_NOT | OP_ULT | OP_ULE | OP_UGT | OP_UGE => true,
        _ => is_cse_eligible(op, &o[2..], meta.glsl_id),
    };
    if !eligible {
        return None;
    }
    let mut args = o[2..].to_vec();
    let comm_ext = op == OP_EXT_INST
        && o.len() == 6
        && o[2] == meta.glsl_id
        && matches!(o[3], GLSL_SMAX | GLSL_SMIN | GLSL_UMAX | GLSL_UMIN | GLSL_NMIN | GLSL_NMAX | GLSL_FMIN | GLSL_FMAX);
    if args.len() == 2
        && !is_literal_tail(op, 0)
        && !is_literal_tail(op, 1)
        && (is_commutative_exact(op)
            || matches!(
                op,
                OP_FMUL | OP_FADD | OP_IEQUAL | OP_INOT_EQ | OP_FORD_EQ | OP_FORD_NE
                    | OP_LOGICAL_EQ | OP_LOGICAL_NE
            ))
    {
        if args[0] > args[1] {
            args.swap(0, 1);
        }
    } else if comm_ext && args[2] > args[3] {
        args.swap(2, 3);
    }
    Some((Key { op, ty, nc: dec == 1, args }, res))
}

pub(super) fn dom_gvn(
    blocks: &mut [Block],
    cfg: &Cfg,
    meta: &ModMeta,
    deleted: &mut HashSet<u32>,
    st: &mut Stats,
) -> bool {
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut remove: HashSet<(usize, usize)> = HashSet::new();
    let mut table: HashMap<Key, u32> = HashMap::new();
    let mut trail: Vec<Key> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn visit(
        bi: usize,
        blocks: &[Block],
        cfg: &Cfg,
        meta: &ModMeta,
        table: &mut HashMap<Key, u32>,
        trail: &mut Vec<Key>,
        alias: &mut HashMap<u32, u32>,
        remove: &mut HashSet<(usize, usize)>,
        deleted: &mut HashSet<u32>,
        st: &mut Stats,
    ) {
        let mark = trail.len();
        for (ii, iw) in blocks[bi].insts.iter().enumerate() {
            let Some((key, res)) = make_key(iw, meta) else { continue };
            if let Some(&canon) = table.get(&key) {
                alias.insert(res, canon);
                deleted.insert(res);
                remove.insert((bi, ii));
                st.gvn_elim += 1;
            } else {
                table.insert(key.clone(), res);
                trail.push(key);
            }
        }
        for &ch in &cfg.children[bi] {
            visit(ch, blocks, cfg, meta, table, trail, alias, remove, deleted, st);
        }
        while trail.len() > mark {
            table.remove(&trail.pop().unwrap());
        }
    }

    visit(0, blocks, cfg, meta, &mut table, &mut trail, &mut alias, &mut remove, deleted, st);
    if alias.is_empty() {
        return false;
    }
    rewrite_all(blocks, &alias);
    apply_remove(blocks, &remove);
    true
}

/// Non-speculative same-loop-nest sibling LCA hoisting of exact duplicate pure
/// instructions (`OpConvertUToPtr`, `OpIAdd`, bounds checks, `OpAccessChain`,
/// etc.). Only hoists when all operands dominate the LCA, the LCA is in the
/// same (or outer) loop nest, and `Gate` accepts the live-dword delta.
pub(super) fn sibling_lca_hoist(
    blocks: &mut [Block],
    cfg: &Cfg,
    meta: &ModMeta,
    cap: u32,
    deleted: &mut HashSet<u32>,
    st: &mut Stats,
) -> bool {
    let mut def_blk: HashMap<u32, usize> = HashMap::new();
    type Occ = (usize, usize, u32);
    let mut groups: HashMap<Key, Vec<Occ>> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        for (ii, iw) in b.insts.iter().enumerate() {
            if let Some(id) = def_id_w(iw) {
                def_blk.insert(id, bi);
            }
            let Some((key, res)) = make_key(iw, meta) else { continue };
            // Skip OpExtInst / float ops inside sibling hoist to avoid speculating expensive math.
            if key.op == OP_EXT_INST || matches!(key.op, OP_FMUL | OP_FADD) {
                continue;
            }
            groups.entry(key).or_default().push((bi, ii, res));
        }
    }
    let views: Vec<(u32, _)> = blocks
        .iter()
        .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
        .collect();
    let mut gate = Gate::new(&meta.widths, &views, cfg.preds.clone(), Some(cap));

    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut remove: HashSet<(usize, usize)> = HashSet::new();
    let mut insert_at: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut hoisted_ids: HashSet<u32> = HashSet::new();

    // Process largest duplicate groups first so high-impact hoists get first claim on headroom.
    let mut ordered: Vec<(Key, Vec<Occ>)> =
        groups.into_iter().filter(|(_, o)| o.len() >= 2).collect();
    ordered.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.1[0].0.cmp(&b.1[0].0)));

    for (key, occs) in ordered {
        // Require at least two distinct blocks.
        let mut target = occs[0].0;
        let mut distinct = false;
        for &(bi, _, _) in &occs[1..] {
            if bi != occs[0].0 {
                distinct = true;
            }
            target = lca(cfg, target, bi);
        }
        if !distinct || !cfg.reachable[target] {
            continue;
        }
        // Do not hoist into a strictly deeper loop nest; only same or shallower.
        let tgt_depth = cfg.nests[target].len();
        if occs.iter().any(|&(bi, _, _)| cfg.nests[bi].len() < tgt_depth) {
            continue;
        }
        // Prefer an occurrence already inside `target` as canonical to avoid moving it.
        let canon = occs
            .iter()
            .copied()
            .find(|&(bi, _, _)| bi == target)
            .unwrap_or(occs[0]);
        let (b0, i0, r0) = canon;
        let in_target = b0 == target;
        let op = key.op;
        let proto = blocks[b0].insts[i0].clone();
        // Every value operand must dominate `target` (and not be another instruction hoisted this round).
        let mut args = Vec::with_capacity(proto.len().saturating_sub(3));
        let ops_ok = proto[3..].iter().enumerate().all(|(k, &id)| {
            if is_literal_tail(op, k) {
                return true;
            }
            if hoisted_ids.contains(&id) || alias.contains_key(&id) {
                return false;
            }
            args.push(id);
            def_blk.get(&id).is_none_or(|&db| cfg.iv.contains(db, target))
        });
        if !ops_ok {
            continue;
        }
        // Only hoist non-speculatively when `target` is itself one of the occurrences,
        // OR the key is zero-cost address/pointer-cast work duplicated >= 3 times
        // or present in both immediate arms of `target`'s branch.
        let both_arms = if let Some(term) = blocks[target].insts.last()
            && (term[0] & 0xffff) == OP_BRANCH_CONDITIONAL
            && cfg.succs[target].len() == 2
        {
            let (s0, s1) = (cfg.succs[target][0], cfg.succs[target][1]);
            occs.iter().any(|&(bi, _, _)| cfg.iv.contains(s0, bi))
                && occs.iter().any(|&(bi, _, _)| cfg.iv.contains(s1, bi))
        } else {
            false
        };
        let is_cheap_dup = matches!(op, OP_CONVERT_U_TO_PTR | OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC)
            && occs.len() >= 3;
        if !in_target && !both_arms && !is_cheap_dup {
            continue;
        }
        if !gate.admit(target, in_target.then_some(r0), &occs, &args) {
            continue;
        }
        if !in_target {
            hoisted_ids.insert(r0);
            insert_at.entry(target).or_default().push(proto);
            remove.insert((b0, i0));
        }
        for &(bi, ii, r) in &occs {
            if r != r0 {
                alias.insert(r, r0);
                deleted.insert(r);
                remove.insert((bi, ii));
                st.hoisted += 1;
            }
        }
    }
    if remove.is_empty() && insert_at.is_empty() {
        return false;
    }
    for (bi, insts) in insert_at {
        // Insert just before the block terminator (and any OpSelectionMerge/OpLoopMerge).
        let mut pos = blocks[bi].insts.len().saturating_sub(1);
        if pos > 0 && matches!(blocks[bi].insts[pos - 1][0] & 0xffff, 246 | 247) {
            pos -= 1;
        }
        for inst in insts {
            blocks[bi].insts.insert(pos, inst);
            pos += 1;
        }
    }
    rewrite_all(blocks, &alias);
    apply_remove(blocks, &remove);
    true
}
