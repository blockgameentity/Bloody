//! Dominator-tree rewrites for [`super::ftz_slim`]:
//! - `FOrdLt(FAbs(x), FLT_MIN) -> FOrdEqual(x, +0.0)` and `FOrdGe -> FOrdNotEqual`.
//! - Canonical zero / `FLT_MIN` compares + dominator-tree CSE & branch-fact folding.
//! - Redundant `FAbs` elimination (strict & compare-only) and `BitAnd(x, 0x7fffffff)`.
//! - Delegates `NMin`/`NMax`/`FMin`/`FMax` and algebraic folds to [`super::alg`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::super::cfg_dom::dominators_with_idom;
use super::super::cfg_graph::{reachable_from_entry, reachable_preds};
use super::super::guard_spv::{
    Inst, OP_BITCAST, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COPY_OBJECT, OP_EXT_INST, OP_FNEGATE,
    OP_FORD_LT, OP_LABEL, OP_SWITCH, encode, ops_of,
};
use super::ConstPool;
use super::alg::{try_algebraic, try_minmax};
use super::dom::{Analysis, GLSL_FABS, ModInfo};

pub(super) const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
pub(super) const OP_FORD_NE: u32 = Op::FOrdNotEqual as u32;
pub(super) const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
pub(super) const OP_FORD_LE: u32 = Op::FOrdLessThanEqual as u32;
pub(super) const OP_FORD_GE: u32 = Op::FOrdGreaterThanEqual as u32;
const OP_FUNORD_EQ: u32 = Op::FUnordEqual as u32;
const OP_FUNORD_NE: u32 = Op::FUnordNotEqual as u32;
const OP_FUNORD_LT: u32 = Op::FUnordLessThan as u32;
const OP_FUNORD_GT: u32 = Op::FUnordGreaterThan as u32;
const OP_FUNORD_LE: u32 = Op::FUnordLessThanEqual as u32;
const OP_FUNORD_GE: u32 = Op::FUnordGreaterThanEqual as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_RETURN: u32 = Op::Return as u32;
const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
const OP_KILL: u32 = Op::Kill as u32;

const FLT_MIN_BITS: u32 = f32::MIN_POSITIVE.to_bits();
const POS_ZERO_BITS: u32 = 0x0000_0000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RewriteStats {
    pub(crate) flt_min_to_eq0: usize,
    pub(crate) guard_cse: usize,
    pub(crate) guard_branch_fold: usize,
    pub(crate) fabs_elim: usize,
    pub(crate) nmm_fold: usize,
    pub(crate) alg_fold: usize,
    pub(crate) bitand_drop: usize,
}

impl RewriteStats {
    pub(super) fn any(self) -> bool {
        self.flt_min_to_eq0 > 0
            || self.guard_cse > 0
            || self.guard_branch_fold > 0
            || self.fabs_elim > 0
            || self.nmm_fold > 0
            || self.alg_fold > 0
            || self.bitand_drop > 0
    }
}

pub(super) struct FnBlocks {
    pub(super) blocks: Vec<(usize, usize)>,
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) dom_children: Vec<Vec<usize>>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) lbl_to_bi: HashMap<u32, usize>,
}

pub(super) fn build_cfg(w: &[u32], insts: &[Inst], (fstart, fend): (usize, usize)) -> FnBlocks {
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut lbl_to_bi: HashMap<u32, usize> = HashMap::default();
    let mut cur_start: Option<usize> = None;
    for (idx, &inst) in insts.iter().enumerate().take(fend).skip(fstart + 1) {
        if inst.op == OP_LABEL {
            if let Some(s) = cur_start {
                blocks.push((s, idx));
            }
            let bi = blocks.len();
            let o = ops_of(w, inst);
            if !o.is_empty() {
                lbl_to_bi.insert(o[0], bi);
            }
            cur_start = Some(idx);
        } else if matches!(
            inst.op,
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN | OP_RETURN_VALUE
                | OP_UNREACHABLE | OP_KILL
        ) && let Some(s) = cur_start.take()
        {
            blocks.push((s, idx + 1));
        }
    }
    if let Some(s) = cur_start {
        blocks.push((s, fend));
    }

    let n = blocks.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, &(_, e)) in blocks.iter().enumerate() {
        if e == 0 {
            continue;
        }
        let term = insts[e - 1];
        let o = ops_of(w, term);
        match term.op {
            OP_BRANCH if !o.is_empty() => {
                if let Some(&t) = lbl_to_bi.get(&o[0]) {
                    succs[bi].push(t);
                }
            }
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                if let Some(&t) = lbl_to_bi.get(&o[1]) {
                    succs[bi].push(t);
                }
                if let Some(&f) = lbl_to_bi.get(&o[2])
                    && !succs[bi].contains(&f)
                {
                    succs[bi].push(f);
                }
            }
            OP_SWITCH if o.len() >= 2 => {
                if let Some(&d) = lbl_to_bi.get(&o[1]) {
                    succs[bi].push(d);
                }
                for pair in o[2..].chunks(2) {
                    if pair.len() == 2
                        && let Some(&t) = lbl_to_bi.get(&pair[1])
                        && !succs[bi].contains(&t)
                    {
                        succs[bi].push(t);
                    }
                }
            }
            _ => {}
        }
    }
    let reach = reachable_from_entry(&succs);
    let preds = reachable_preds(&succs, &reach);
    let (_, idom) = dominators_with_idom(&reach, &preds);
    let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, &p) in idom.iter().enumerate() {
        if b != 0 && p < n {
            dom_children[p].push(b);
        }
    }
    FnBlocks { blocks, succs, dom_children, preds, lbl_to_bi }
}

pub(super) struct RewriteOut {
    pub(super) remap: HashMap<u32, u32>,
    pub(super) dropped: HashSet<usize>,
    pub(super) replaced: HashMap<usize, Vec<u32>>,
    pub(super) strip_nc: HashSet<u32>,
    pub(super) stats: RewriteStats,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GuardKey {
    LtFltMin(u32),
    GeFltMin(u32),
    EqZero(u32),
    NeZero(u32),
    Fabs(u32),
}

#[inline]
pub(super) fn resolve_id(remap: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..8 {
        match remap.get(&id) {
            Some(&n) => id = n,
            None => break,
        }
    }
    id
}

#[inline]
pub(super) fn glsl_of(inst: Inst, o: &[u32], glsl_id: u32) -> Option<u32> {
    (inst.op == OP_EXT_INST && o.len() >= 5 && o[2] == glsl_id).then(|| o[3])
}

#[inline]
pub(super) fn lookup_const(id: u32, const_f32: &HashMap<u32, u32>) -> Option<u32> {
    const_f32.get(&id).copied()
}

#[inline]
pub(super) fn is_zero_bits(bits: u32) -> bool {
    (bits & 0x7fff_ffff) == 0
}

#[inline]
fn is_cmp_op(op: u32) -> bool {
    matches!(
        op,
        OP_FORD_EQ | OP_FORD_NE | OP_FORD_LT | OP_FORD_GT | OP_FORD_LE | OP_FORD_GE
            | OP_FUNORD_EQ | OP_FUNORD_NE | OP_FUNORD_LT | OP_FUNORD_GT | OP_FUNORD_LE
            | OP_FUNORD_GE
    )
}

#[inline]
fn is_cmp_only(id: u32, users: &HashMap<u32, Vec<usize>>, insts: &[Inst]) -> bool {
    users.get(&id).is_some_and(|us| !us.is_empty() && us.iter().all(|&u| is_cmp_op(insts[u].op)))
}

#[inline]
fn strip_neg_abs(mut x: u32, def_map: &HashMap<u32, usize>, w: &[u32], insts: &[Inst], glsl_id: u32) -> u32 {
    for _ in 0..8 {
        let Some(&di) = def_map.get(&x) else { break };
        let (inst, o) = (insts[di], ops_of(w, insts[di]));
        if inst.op == OP_FNEGATE && o.len() == 3 {
            x = o[2];
        } else if glsl_of(inst, o, glsl_id) == Some(GLSL_FABS) && o.len() == 5 {
            x = o[4];
        } else if inst.op == OP_COPY_OBJECT && o.len() == 3 {
            x = o[2];
        } else {
            break;
        }
    }
    x
}

#[inline]
fn match_fabs_arg(id: u32, def_map: &HashMap<u32, usize>, w: &[u32], insts: &[Inst], glsl_id: u32) -> Option<u32> {
    let &di = def_map.get(&id)?;
    let (inst, o) = (insts[di], ops_of(w, insts[di]));
    (glsl_of(inst, o, glsl_id) == Some(GLSL_FABS) && o.len() == 5).then(|| o[4])
}

#[inline]
fn match_flt_min_cmp(
    op: u32,
    o: &[u32],
    def_map: &HashMap<u32, usize>,
    w: &[u32],
    insts: &[Inst],
    info: &ModInfo<'_>,
) -> Option<(u32, bool)> {
    if o.len() != 4 {
        return None;
    }
    let (lhs, is_lt) = match op {
        OP_FORD_LT if lookup_const(o[3], info.const_f32) == Some(FLT_MIN_BITS) => (o[2], true),
        OP_FORD_GT if lookup_const(o[2], info.const_f32) == Some(FLT_MIN_BITS) => (o[3], true),
        OP_FORD_GE if lookup_const(o[3], info.const_f32) == Some(FLT_MIN_BITS) => (o[2], false),
        OP_FORD_LE if lookup_const(o[2], info.const_f32) == Some(FLT_MIN_BITS) => (o[3], false),
        _ => return None,
    };
    Some((match_fabs_arg(lhs, def_map, w, insts, info.glsl_id)?, is_lt))
}

#[inline]
fn match_zero_cmp(op: u32, o: &[u32], info: &ModInfo<'_>) -> Option<(u32, bool)> {
    if o.len() != 4 || !matches!(op, OP_FORD_EQ | OP_FORD_NE) {
        return None;
    }
    let is_eq = op == OP_FORD_EQ;
    if lookup_const(o[3], info.const_f32).is_some_and(is_zero_bits) {
        Some((o[2], is_eq))
    } else if lookup_const(o[2], info.const_f32).is_some_and(is_zero_bits) {
        Some((o[3], is_eq))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn inherit_branch_fact(
    bi: usize,
    w: &[u32],
    insts: &[Inst],
    cfg: &FnBlocks,
    def_map: &HashMap<u32, usize>,
    analysis: &Analysis,
    info: &ModInfo<'_>,
    remap: &HashMap<u32, u32>,
    known_zero: &mut HashMap<u32, bool>,
    known_eq0: &mut HashMap<u32, bool>,
    undo_zero: &mut Vec<(u32, Option<bool>)>,
    undo_eq0: &mut Vec<(u32, Option<bool>)>,
) {
    if cfg.preds[bi].len() != 1 {
        return;
    }
    let pe = cfg.blocks[cfg.preds[bi][0]].1;
    if pe == 0 {
        return;
    }
    let term = insts[pe - 1];
    let to = ops_of(w, term);
    if term.op != OP_BRANCH_CONDITIONAL || to.len() < 3 || to[1] == to[2] {
        return;
    }
    let is_true = cfg.lbl_to_bi.get(&to[1]).copied() == Some(bi);
    let is_false = cfg.lbl_to_bi.get(&to[2]).copied() == Some(bi);
    if !(is_true ^ is_false) {
        return;
    }
    let Some(&ci) = def_map.get(&to[0]) else { return };
    let (cinst, co) = (insts[ci], ops_of(w, insts[ci]));
    if let Some((arg, is_lt)) = match_flt_min_cmp(cinst.op, co, def_map, w, insts, info) {
        let mag = strip_neg_abs(resolve_id(remap, arg), def_map, w, insts, info.glsl_id);
        let val = if is_lt { is_true } else { is_false };
        undo_zero.push((mag, known_zero.insert(mag, val)));
        if val {
            undo_eq0.push((mag, known_eq0.insert(mag, true)));
        }
    } else if let Some((arg, is_eq)) = match_zero_cmp(cinst.op, co, info) {
        let mag = strip_neg_abs(resolve_id(remap, arg), def_map, w, insts, info.glsl_id);
        let val = if is_eq { is_true } else { is_false };
        undo_eq0.push((mag, known_eq0.insert(mag, val)));
        if val {
            undo_zero.push((mag, known_zero.insert(mag, true)));
        } else if info.ftz32 || analysis.ftz_ns.contains(&mag) {
            undo_zero.push((mag, known_zero.insert(mag, false)));
        }
    } else if co.len() == 4 {
        let a0 = lookup_const(co[2], info.const_f32).is_some_and(is_zero_bits);
        let b0 = lookup_const(co[3], info.const_f32).is_some_and(is_zero_bits);
        let nz_arg = match (cinst.op, is_true, a0, b0) {
            (OP_FORD_GT, true, false, true) | (OP_FORD_LT, true, true, false)
            | (OP_FORD_LT, true, false, true) | (OP_FORD_GT, true, true, false)
            | (OP_FORD_LE, false, false, true) | (OP_FORD_GE, false, true, false)
            | (OP_FORD_GE, false, false, true) | (OP_FORD_LE, false, true, false) => {
                Some(if b0 { co[2] } else { co[3] })
            }
            _ => None,
        };
        if let Some(arg) = nz_arg {
            let mag = strip_neg_abs(resolve_id(remap, arg), def_map, w, insts, info.glsl_id);
            undo_eq0.push((mag, known_eq0.insert(mag, false)));
            if info.ftz32 || analysis.ftz_ns.contains(&mag) {
                undo_zero.push((mag, known_zero.insert(mag, false)));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rewrite_func(
    w: &[u32],
    insts: &[Inst],
    cfg: &FnBlocks,
    def_map: &HashMap<u32, usize>,
    users: &HashMap<u32, Vec<usize>>,
    other_dec: &HashSet<u32>,
    nc_ids: &HashSet<u32>,
    analysis: &Analysis,
    info: &ModInfo<'_>,
    pool: &mut ConstPool<'_>,
    allow_xblock: bool,
) -> RewriteOut {
    let mut out = RewriteOut {
        remap: HashMap::default(),
        dropped: HashSet::default(),
        replaced: HashMap::default(),
        strip_nc: HashSet::default(),
        stats: RewriteStats::default(),
    };
    if cfg.blocks.is_empty() {
        return out;
    }

    let mut guard_avail: HashMap<GuardKey, (u32, usize)> = HashMap::default();
    let mut known_zero: HashMap<u32, bool> = HashMap::default();
    let mut known_eq0: HashMap<u32, bool> = HashMap::default();
    struct Frame {
        bi: usize,
        exit: bool,
        undo_guard: Vec<GuardKey>,
        undo_zero: Vec<(u32, Option<bool>)>,
        undo_eq0: Vec<(u32, Option<bool>)>,
    }
    let mut stack = vec![Frame {
        bi: 0,
        exit: false,
        undo_guard: Vec::new(),
        undo_zero: Vec::new(),
        undo_eq0: Vec::new(),
    }];

    while let Some(frame) = stack.pop() {
        if frame.exit {
            for k in frame.undo_guard { guard_avail.remove(&k); }
            for (k, prev) in frame.undo_zero {
                match prev {
                    Some(v) => { known_zero.insert(k, v); }
                    None => { known_zero.remove(&k); }
                }
            }
            for (k, prev) in frame.undo_eq0 {
                match prev {
                    Some(v) => { known_eq0.insert(k, v); }
                    None => { known_eq0.remove(&k); }
                }
            }
            continue;
        }

        let bi = frame.bi;
        let (s, e) = cfg.blocks[bi];
        let (mut undo_guard, mut undo_zero, mut undo_eq0) = (Vec::new(), Vec::new(), Vec::new());
        inherit_branch_fact(
            bi, w, insts, cfg, def_map, analysis, info, &out.remap,
            &mut known_zero, &mut known_eq0, &mut undo_zero, &mut undo_eq0,
        );

        for (idx, &inst) in insts.iter().enumerate().take(e).skip(s) {
            let o = ops_of(w, inst);
            if o.len() < 2 || other_dec.contains(&o[1]) {
                continue;
            }
            let res = o[1];
            let has_nc = nc_ids.contains(&res);
            let cmp_only = is_cmp_only(res, users, insts);

            if o[0] == info.bool_ty
                && let Some((raw_arg, is_lt)) = match_flt_min_cmp(inst.op, o, def_map, w, insts, info)
            {
                let arg = resolve_id(&out.remap, raw_arg);
                let mag = if allow_xblock {
                    strip_neg_abs(arg, def_map, w, insts, info.glsl_id)
                } else {
                    arg
                };
                let d_mag = analysis.domain(mag, info.const_f32);
                if let Some(&kv) = known_zero.get(&mag)
                    && let Some(ans) = if kv { Some(is_lt) } else if is_lt || !d_mag.may_nan { Some(!is_lt) } else { None }
                {
                    out.remap.insert(res, pool.bool_const(ans));
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.guard_branch_fold += 1;
                    continue;
                }
                if d_mag.has_non_nan() && !d_mag.may_zero_or_denorm {
                    out.remap.insert(res, pool.bool_const(!is_lt));
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.guard_branch_fold += 1;
                    continue;
                }
                let can_eq0 = info.ftz32 || analysis.strict_ns.contains(&mag) || analysis.ftz_ns.contains(&mag);
                let key = match (can_eq0, is_lt) {
                    (true, true) => GuardKey::EqZero(mag),
                    (true, false) => GuardKey::NeZero(mag),
                    (false, true) => GuardKey::LtFltMin(mag),
                    (false, false) => GuardKey::GeFltMin(mag),
                };
                if let Some(&(prev, pbi)) = guard_avail.get(&key)
                    && (allow_xblock || pbi == bi)
                {
                    out.remap.insert(res, prev);
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.guard_cse += 1;
                    continue;
                }
                if can_eq0 {
                    let zid = pool.zero_f32();
                    let new_op = if is_lt { OP_FORD_EQ } else { OP_FORD_NE };
                    out.replaced.insert(idx, encode(new_op, &[info.bool_ty, res, mag, zid]));
                    out.stats.flt_min_to_eq0 += 1;
                }
                guard_avail.insert(key, (res, bi));
                undo_guard.push(key);
                continue;
            }

            if o[0] == info.bool_ty
                && let Some((raw_arg, is_eq)) = match_zero_cmp(inst.op, o, info)
            {
                let arg = resolve_id(&out.remap, raw_arg);
                let mag = if allow_xblock {
                    strip_neg_abs(arg, def_map, w, insts, info.glsl_id)
                } else {
                    arg
                };
                let d_mag = analysis.domain(mag, info.const_f32);
                if let Some(&kv) = known_eq0.get(&mag)
                    && let Some(ans) = if kv { Some(is_eq) } else if is_eq || !d_mag.may_nan { Some(!is_eq) } else { None }
                {
                    out.remap.insert(res, pool.bool_const(ans));
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.guard_branch_fold += 1;
                    continue;
                }
                if !d_mag.may_nan && d_mag.has_non_nan() && !d_mag.may_zero_or_denorm {
                    out.remap.insert(res, pool.bool_const(!is_eq));
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.guard_branch_fold += 1;
                    continue;
                }
                let key = if is_eq { GuardKey::EqZero(mag) } else { GuardKey::NeZero(mag) };
                if let Some(&(prev, pbi)) = guard_avail.get(&key)
                    && (allow_xblock || pbi == bi)
                {
                    out.remap.insert(res, prev);
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.guard_cse += 1;
                    continue;
                }
                if mag != arg || lookup_const(o[3], info.const_f32) != Some(POS_ZERO_BITS) {
                    let zid = pool.zero_f32();
                    let new_op = if is_eq { OP_FORD_EQ } else { OP_FORD_NE };
                    out.replaced.insert(idx, encode(new_op, &[info.bool_ty, res, mag, zid]));
                    out.stats.alg_fold += 1;
                }
                guard_avail.insert(key, (res, bi));
                undo_guard.push(key);
                continue;
            }

            if glsl_of(inst, o, info.glsl_id) == Some(GLSL_FABS) && o.len() == 5 && o[0] == info.f32_ty {
                let x = resolve_id(&out.remap, o[4]);
                let d = analysis.domain(x, info.const_f32);
                let nonneg_strict = d.has_non_nan() && d.lo >= 0.0 && !d.may_neg_zero && !d.may_nan;
                if nonneg_strict || (d.lo >= 0.0 && cmp_only) {
                    out.remap.insert(res, x);
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.fabs_elim += 1;
                    continue;
                }
                let mag = if allow_xblock {
                    strip_neg_abs(x, def_map, w, insts, info.glsl_id)
                } else {
                    x
                };
                let key = GuardKey::Fabs(mag);
                if let Some(&(prev, pbi)) = guard_avail.get(&key)
                    && (allow_xblock || pbi == bi)
                {
                    out.remap.insert(res, prev);
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.fabs_elim += 1;
                    continue;
                }
                if mag != x {
                    out.replaced.insert(idx, encode(OP_EXT_INST, &[info.f32_ty, res, info.glsl_id, GLSL_FABS, mag]));
                    out.stats.fabs_elim += 1;
                }
                guard_avail.insert(key, (res, bi));
                undo_guard.push(key);
                continue;
            }

            if inst.op == OP_BITWISE_AND && o.len() == 4 {
                let check = |mask: u32, val: u32| -> Option<u32> {
                    if info.const_int.get(&mask).copied() != Some(0x7fff_ffff) {
                        return None;
                    }
                    let &di = def_map.get(&val)?;
                    let (bi_inst, bo) = (insts[di], ops_of(w, insts[di]));
                    if bi_inst.op == OP_BITCAST && bo.len() == 3 && info.type_of.get(&bo[2]).copied() == Some(info.f32_ty) {
                        let d = analysis.domain(resolve_id(&out.remap, bo[2]), info.const_f32);
                        if d.has_non_nan() && d.lo >= 0.0 && !d.may_neg_zero && !d.may_nan {
                            return Some(val);
                        }
                    }
                    None
                };
                if let Some(src) = check(o[2], o[3]).or_else(|| check(o[3], o[2])) {
                    out.remap.insert(res, src);
                    out.dropped.insert(idx);
                    if has_nc { out.strip_nc.insert(res); }
                    out.stats.bitand_drop += 1;
                    continue;
                }
            }

            if try_minmax(w, insts, idx, o, res, has_nc, def_map, analysis, info, &mut out, pool) {
                continue;
            }
            try_algebraic(w, insts, idx, o, res, has_nc, cmp_only, def_map, analysis, info, &mut out, pool);
        }

        stack.push(Frame { bi, exit: true, undo_guard, undo_zero, undo_eq0 });
        for &child in cfg.dom_children[bi].iter().rev() {
            stack.push(Frame {
                bi: child, exit: false, undo_guard: Vec::new(), undo_zero: Vec::new(), undo_eq0: Vec::new(),
            });
        }
    }
    out
}
