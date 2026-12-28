//! Enhanced IEEE-754 / `v_mul_legacy_f32` finiteness and comparison pass for
//! [`super::pbr_slim`] (`VICTORY_PBR_SLIM=1`).
//!
//! Uses [`super::pbr_slim_dom`] (bidirectional `f32 <-> i32/u32` sign-bit flow
//! and same-operand `Fma(x, x, c)` non-negativity) plus:
//! - Exact Newton-Raphson identity `legacy_mul(x^2, fma(-x, x, K))` ->
//!   `fma(x^2, fma(-x, x, K), +0.0)` (for finite `K` with `|K| <= 1e30` and
//!   `K == 0.0 || |K| >= f32::MIN_POSITIVE`).
//! - Redundant `FAbs(x)` elimination inside `OpFOrdLessThan(FAbs(x), c)` (for
//!   finite `c > 0`) whenever `d.lo >= 0.0` (sound even with `may_nan` or
//!   `may_neg_zero`!), and standalone `FAbs(x)` when `!may_nan && lo >= 0 && !may_neg_zero`.
//! - `v_cvt_i32_f32` NaN-check (`x == x` / `x != x`) and range-clamp folding
//!   when the float domain rules out `NaN` or out-of-range values.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

use super::super::compute_opt::visit_value_uses;
use super::super::finite_flow::Domain;
use super::super::finite_flow_spv::drop_dead_fabs;
use super::super::guard_spv::{
    OP_BITCAST, OP_CONSTANT, OP_COPY_OBJECT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_EXT_INST, OP_FNEGATE, OP_FORD_LT, OP_SELECT, OP_SWITCH, def_id, encode, find_functions,
    in_order, ops_of, scan_meta, to_bytes, to_words,
};
use super::super::legacy_mul_finite::matcher::{Ctx, GLSL_FMA, LegacyProduct};
use super::dom::{ModFacts, analyze};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_FMUL: u32 = Op::FMul as u32;
const OP_FSUB: u32 = Op::FSub as u32;
const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
const OP_FUNORD_NE: u32 = Op::FUnordNotEqual as u32;
const OP_FORD_LTE: u32 = Op::FOrdLessThanEqual as u32;
const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const OP_FORD_GTE: u32 = Op::FOrdGreaterThanEqual as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const GLSL_FABS: u32 = 4;
const GLSL_UNPACK_HALF2X16: u32 = 62;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FiniteStats {
    pub(crate) legacy_folded: usize,
    pub(crate) legacy_nr: usize,
    pub(crate) legacy_half: usize,
    pub(crate) zero_test_folded: usize,
    pub(crate) fabs_dropped: usize,
    pub(crate) cmp_folded: usize,
}

impl FiniteStats {
    pub(crate) fn any(self) -> bool {
        self.legacy_folded + self.legacy_nr + self.legacy_half
            + self.zero_test_folded + self.fabs_dropped + self.cmp_folded > 0
    }
}

/// Checks whether `(a, b)` is `(x*x, fma(-x, x, K))` or `(x*x, K - x*x)`
/// for a safe finite constant `K`.
fn is_nr_square_pair(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    def: &HashMap<u32, usize>,
    glsl_id: u32,
    const_f32: &HashMap<u32, u32>,
    a: u32,
    b: u32,
) -> bool {
    let check_dir = |sq_id: u32, sub_id: u32| -> bool {
        let Some(&sq_k) = def.get(&sq_id) else { return false };
        let (sqi, sqo) = (insts[sq_k], ops_of(w, insts[sq_k]));
        if sqi.op != OP_FMUL || sqo.len() != 4 || sqo[2] != sqo[3] {
            return false;
        }
        let x = sqo[2];
        let Some(&sub_k) = def.get(&sub_id) else { return false };
        let (si, so) = (insts[sub_k], ops_of(w, insts[sub_k]));
        let safe_k = |kid: u32| -> bool {
            const_f32.get(&kid).is_some_and(|&bits| {
                let k = f32::from_bits(bits);
                k.is_finite() && k.abs() <= 1.0e30 && (k == 0.0 || k.abs() >= f32::MIN_POSITIVE)
            })
        };
        if si.op == OP_FSUB && so.len() == 4 {
            return so[3] == sq_id && safe_k(so[2]);
        }
        if si.op == OP_EXT_INST && so.len() == 7 && so[2] == glsl_id && so[3] == GLSL_FMA && safe_k(so[6]) {
            let is_neg_x = |id: u32| -> bool {
                def.get(&id).is_some_and(|&nk| {
                    let (ni, no) = (insts[nk], ops_of(w, insts[nk]));
                    ni.op == OP_FNEGATE && no.len() == 3 && no[2] == x
                })
            };
            return (so[4] == x && is_neg_x(so[5])) || (so[5] == x && is_neg_x(so[4]));
        }
        false
    };
    check_dir(a, b) || check_dir(b, a)
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FiniteStats)> {
    let (mut w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.glsl_id == 0 || meta.first_fn_inst >= insts.len() {
        return None;
    }
    let (mut f32_ty, mut u32_ty, mut i32_ty) = (0u32, 0u32, 0u32);
    let (mut true_id, mut zero_f32_id, mut min_pos_f32_id) = (0u32, 0u32, 0u32);
    let mut vec_f32_len: HashMap<u32, u8> = HashMap::new();
    let mut type_of: HashMap<u32, u32> = HashMap::new();
    let mut const_f32: HashMap<u32, u32> = HashMap::new();
    let mut const_int: HashMap<u32, u32> = HashMap::new();
    let mut bc_src: HashMap<u32, u32> = HashMap::new();
    let mut copy_src: HashMap<u32, u32> = HashMap::new();
    let mut fabs_src: HashMap<u32, u32> = HashMap::new();
    let mut unpack_half: HashMap<u32, u32> = HashMap::new();
    let mut other_dec: HashSet<u32> = HashSet::new();

    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => f32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => i32_ty = o[0],
            OP_TYPE_VECTOR if o.len() == 3 && f32_ty != 0 && o[1] == f32_ty && (2..=4).contains(&o[2]) => {
                vec_f32_len.insert(o[0], o[2] as u8);
            }
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == meta.bool_ty => true_id = o[1],
            OP_DECORATE if o.len() >= 2 && o[1] != Decoration::NoContraction as u32 => {
                other_dec.insert(o[0]);
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                other_dec.insert(o[0]);
            }
            _ => {}
        }
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
            type_of.insert(o[1], o[0]);
        }
    }
    if f32_ty == 0 {
        return None;
    }
    const_int.extend(&meta.const_u32);
    const_int.extend(&meta.const_i32_bits);
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT if o.len() == 3 && o[0] == f32_ty => {
                type_of.insert(o[1], f32_ty);
                const_f32.insert(o[1], o[2]);
                if o[2] == 0 && zero_f32_id == 0 {
                    zero_f32_id = o[1];
                }
                if o[2] == f32::MIN_POSITIVE.to_bits() && min_pos_f32_id == 0 {
                    min_pos_f32_id = o[1];
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 && o[0] == f32_ty => {
                type_of.insert(o[1], f32_ty);
                const_f32.insert(o[1], 0);
                if zero_f32_id == 0 {
                    zero_f32_id = o[1];
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 && ((u32_ty != 0 && o[0] == u32_ty) || (i32_ty != 0 && o[0] == i32_ty)) => {
                type_of.insert(o[1], o[0]);
                const_int.insert(o[1], 0);
            }
            OP_COPY_OBJECT if o.len() == 3 => _ = copy_src.insert(o[1], o[2]),
            OP_BITCAST if o.len() == 3 => _ = bc_src.insert(o[1], o[2]),
            OP_EXT_INST if o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_FABS && o[0] == f32_ty => {
                fabs_src.insert(o[1], o[4]);
            }
            OP_EXT_INST if o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_UNPACK_HALF2X16 => {
                unpack_half.insert(o[1], o[4]);
            }
            _ => {}
        }
    }

    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let facts = ModFacts {
        f32_ty, u32_ty, i32_ty, glsl_id: meta.glsl_id, true_id, false_id: meta.false_id,
        vec_f32_len: &vec_f32_len, type_of: &type_of, const_f32: &const_f32, const_int: &const_int,
        copy_src: &copy_src, bc_src: &bc_src, unpack_half: &unpack_half,
    };

    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut strip_nc_ids: HashSet<u32> = HashSet::new();
    let mut stats = FiniteStats::default();
    let bool_ty = meta.bool_ty;
    let mut ensure_true = |bound: &mut u32, new_consts: &mut Vec<Vec<u32>>| -> u32 {
        if true_id == 0 {
            true_id = *bound;
            *bound += 1;
            new_consts.push(encode(OP_CONSTANT_TRUE, &[bool_ty, true_id]));
        }
        true_id
    };
    let mut ensure_zero_f32 = |bound: &mut u32, new_consts: &mut Vec<Vec<u32>>| -> u32 {
        if zero_f32_id == 0 {
            zero_f32_id = *bound;
            *bound += 1;
            new_consts.push(encode(OP_CONSTANT, &[f32_ty, zero_f32_id, 0]));
        }
        zero_f32_id
    };
    let mut ensure_min_pos_f32 = |bound: &mut u32, new_consts: &mut Vec<Vec<u32>>| -> u32 {
        if min_pos_f32_id == 0 {
            min_pos_f32_id = *bound;
            *bound += 1;
            new_consts.push(encode(OP_CONSTANT, &[f32_ty, min_pos_f32_id, f32::MIN_POSITIVE.to_bits()]));
        }
        min_pos_f32_id
    };

    for (fstart, fend) in fns {
        if !insts[fstart..=fend]
            .iter()
            .all(|i| i.op == OP_SWITCH || defined_id_index(i.op as u16).is_some())
        {
            continue;
        }
        let mut def: HashMap<u32, usize> = HashMap::new();
        let mut users: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut ok_uses = true;
        for (k, &i) in insts.iter().enumerate().take(fend).skip(fstart) {
            let o = ops_of(&w, i);
            if !visit_value_uses(i.op as u16, o, |x| users.entry(x).or_default().push(k)) {
                ok_uses = false;
                break;
            }
            if let Some(id) = def_id(&w, i) {
                def.insert(id, k);
            }
        }
        if !ok_uses {
            continue;
        }
        let Some(analysis) = analyze(&w, &insts, (fstart, fend), &facts) else { continue };
        let get_d = |id: u32| -> Domain {
            if let Some(&b) = const_f32.get(&id) {
                return Domain::from_bits(b);
            }
            let r = facts.resolve_f32(id);
            const_f32
                .get(&r)
                .map_or_else(|| analysis.dom.get(&r).copied().unwrap_or(Domain::TOP), |&b| Domain::from_bits(b))
        };

        let cx = Ctx {
            w: &w, insts: &insts, f32_ty, bool_ty: meta.bool_ty, glsl_id: meta.glsl_id,
            const_f32: &const_f32, def: &def, users: &users,
        };
        let mut products: HashMap<u32, LegacyProduct> = HashMap::new();
        #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
            let (i, o) = (insts[idx], ops_of(&w, insts[idx]));
            if i.op == OP_SELECT && o.len() == 5 && o[0] == f32_ty && !other_dec.contains(&o[1])
                && let Some(p) = cx.match_product(i, o)
            {
                products.insert(o[1], p);
            }
        }

        let mut floored_cache: HashMap<u32, bool> = HashMap::new();
        let mut fn_remap: HashMap<u32, u32> = HashMap::new();
        let mut dropped_prods: HashSet<u32> = HashSet::new();

        // 1. Legacy-mul products (including NR x^2 * (K - x^2) and stronger domains).
        for (&id, p) in in_order(&products) {
            let k = def[&id];
            let (da, db) = (get_d(p.factors[0]), get_d(p.factors[1]));
            let emit_fma = |res_id: u32| {
                encode(OP_EXT_INST, &[f32_ty, res_id, meta.glsl_id, GLSL_FMA, p.factors[0], p.factors[1], p.zero])
            };
            if !da.may_zero_or_denorm && !db.may_zero_or_denorm {
                if p.prod_is_fmul {
                    drop_inst.insert(k);
                    fn_remap.insert(id, p.prod_id);
                } else {
                    replaced.insert(k, emit_fma(id));
                }
                stats.legacy_folded += 1;
                continue;
            }
            let nr = is_nr_square_pair(&w, &insts, &def, meta.glsl_id, &const_f32, p.factors[0], p.factors[1]);
            let one_sure = (da.is_finite() && !da.may_zero_or_denorm) || (db.is_finite() && !db.may_zero_or_denorm);
            if nr || (da.is_finite() && db.is_finite()) || one_sure
                || cx.floored(id, &products, &get_d, &mut floored_cache)
            {
                replaced.insert(k, emit_fma(id));
                if p.prod_is_fmul {
                    dropped_prods.insert(p.prod_id);
                }
                if nr { stats.legacy_nr += 1; } else { stats.legacy_folded += 1; }
                continue;
            }
            let [ma, mc] = p.factors.map(|x| cx.magnitude(x));
            let find_test = |x: u32| p.tests.iter().find(|t| t.0 == x).map(|t| t.1);
            let sides = [(ma, mc), (mc, ma)].map(|(x, y)| (get_d(x), find_test(x), find_test(y), x));
            if let Some((_, Some(own_cond), Some(_), own_mag)) =
                sides.iter().copied().find(|(d, own, other, _)| ma != mc && d.is_finite() && own.is_some() && other.is_some())
            {
                let mut words = Vec::new();
                let test_id = match cx.select_zero_test(own_mag, &get_d, |x| facts.is_zero_const(x)) {
                    Some((cond, false)) => cond,
                    Some((cond, true)) => {
                        let nid = bound; bound += 1;
                        words.extend(encode(OP_LOGICAL_NOT, &[meta.bool_ty, nid, cond]));
                        nid
                    }
                    None if analysis.no_subnorm.contains(&own_mag) => {
                        let tid = bound; bound += 1;
                        let zid = ensure_zero_f32(&mut bound, &mut new_consts);
                        words.extend(encode(OP_FORD_EQ, &[meta.bool_ty, tid, own_mag, zid]));
                        tid
                    }
                    None if get_d(own_mag).lo >= 0.0 => {
                        let tid = bound; bound += 1;
                        let cid = ensure_min_pos_f32(&mut bound, &mut new_consts);
                        words.extend(encode(OP_FORD_LT, &[meta.bool_ty, tid, own_mag, cid]));
                        stats.fabs_dropped += 1;
                        tid
                    }
                    None => own_cond,
                };
                let fid = bound; bound += 1;
                words.extend(emit_fma(fid));
                words.extend(encode(OP_SELECT, &[f32_ty, id, test_id, p.zero, fid]));
                replaced.insert(k, words);
                if p.prod_is_fmul {
                    dropped_prods.insert(p.prod_id);
                }
                stats.legacy_half += 1;
            }
        }

        // 2. Standalone FAbs(x) where !may_nan && lo >= 0.0 && !may_neg_zero.
        #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
            if drop_inst.contains(&idx) || replaced.contains_key(&idx) {
                continue;
            }
            let (i, o) = (insts[idx], ops_of(&w, insts[idx]));
            if i.op == OP_EXT_INST && o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_FABS
                && o[0] == f32_ty && !meta.decorated.contains(&o[1])
            {
                let d = get_d(o[4]);
                if !d.may_nan && d.lo >= 0.0 && !d.may_neg_zero && d.has_non_nan() {
                    drop_inst.insert(idx);
                    fn_remap.insert(o[1], o[4]);
                    stats.fabs_dropped += 1;
                }
            }
        }

        // 3. Standalone zero tests + redundant FAbs inside FOrdLT(FAbs(x), c>0) + cvt_i32_f32 NaN/range folds.
        #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
            if drop_inst.contains(&idx) || replaced.contains_key(&idx) {
                continue;
            }
            let (i, o) = (insts[idx], ops_of(&w, insts[idx]));
            if o.len() != 4 || o[0] != meta.bool_ty || meta.decorated.contains(&o[1]) {
                continue;
            }
            // Self-comparison NaN tests (`x == x` / `x != x`).
            if i.op == OP_FORD_EQ && o[2] == o[3] && !get_d(o[2]).may_nan {
                drop_inst.insert(idx);
                fn_remap.insert(o[1], ensure_true(&mut bound, &mut new_consts));
                stats.cmp_folded += 1;
                continue;
            }
            if i.op == OP_FUNORD_NE && o[2] == o[3] && !get_d(o[2]).may_nan {
                drop_inst.insert(idx);
                fn_remap.insert(o[1], meta.bool_false(&mut bound, &mut new_consts));
                stats.cmp_folded += 1;
                continue;
            }
            // Range-proved float comparisons against finite constants (RHS or LHS).
            if matches!(i.op, OP_FORD_LT | OP_FORD_LTE | OP_FORD_GT | OP_FORD_GTE) {
                let c3 = const_f32.get(&o[3]).map(|&b| f32::from_bits(b)).filter(|c| c.is_finite());
                let c2 = const_f32.get(&o[2]).map(|&b| f32::from_bits(b)).filter(|c| c.is_finite());
                let cmp = if let Some(c) = c3 {
                    Some((get_d(o[2]), c, i.op))
                } else if let Some(c) = c2 {
                    let flip = match i.op {
                        OP_FORD_LT => OP_FORD_GT,
                        OP_FORD_LTE => OP_FORD_GTE,
                        OP_FORD_GT => OP_FORD_LT,
                        _ => OP_FORD_LTE,
                    };
                    Some((get_d(o[3]), c, flip))
                } else {
                    None
                };
                if let Some((d, c, op)) = cmp && !d.may_nan && d.has_non_nan() {
                    let res = match op {
                        OP_FORD_LT if d.lo >= c => Some(false),
                        OP_FORD_LT if d.hi < c => Some(true),
                        OP_FORD_LTE if d.lo > c => Some(false),
                        OP_FORD_LTE if d.hi <= c => Some(true),
                        OP_FORD_GT if d.hi <= c => Some(false),
                        OP_FORD_GT if d.lo > c => Some(true),
                        OP_FORD_GTE if d.hi < c => Some(false),
                        OP_FORD_GTE if d.lo >= c => Some(true),
                        _ => None,
                    };
                    if let Some(b) = res {
                        drop_inst.insert(idx);
                        fn_remap.insert(o[1], if b { ensure_true(&mut bound, &mut new_consts) } else { meta.bool_false(&mut bound, &mut new_consts) });
                        stats.cmp_folded += 1;
                        continue;
                    }
                }
            }
            // Zero tests (`|x| < 2^-126` or `x == 0.0`).
            if matches!(i.op, OP_FORD_LT | OP_FORD_EQ) {
                let plain_lt_nonneg = i.op == OP_FORD_LT
                    && const_f32.get(&o[3]) == Some(&f32::MIN_POSITIVE.to_bits())
                    && !fabs_src.contains_key(&o[2])
                    && get_d(o[2]).lo >= 0.0;
                if let Some(arg) = cx.zero_test_arg(i, o, &fabs_src).or_else(|| plain_lt_nonneg.then_some(o[2])) {
                    if !get_d(arg).may_zero_or_denorm {
                        drop_inst.insert(idx);
                        fn_remap.insert(o[1], meta.bool_false(&mut bound, &mut new_consts));
                        stats.zero_test_folded += 1;
                        continue;
                    } else if let Some((cond, negate)) = cx.select_zero_test(arg, &get_d, |x| facts.is_zero_const(x)) {
                        if !negate {
                            drop_inst.insert(idx);
                            fn_remap.insert(o[1], cond);
                        } else {
                            replaced.insert(idx, encode(OP_LOGICAL_NOT, &[meta.bool_ty, o[1], cond]));
                        }
                        stats.zero_test_folded += 1;
                        continue;
                    } else if i.op == OP_FORD_LT && analysis.no_subnorm.contains(&arg) {
                        let zid = ensure_zero_f32(&mut bound, &mut new_consts);
                        replaced.insert(idx, encode(OP_FORD_EQ, &[meta.bool_ty, o[1], arg, zid]));
                        stats.zero_test_folded += 1;
                        continue;
                    }
                }
                // Drop FAbs(x) in `FOrdLessThan(FAbs(x), c)` for any finite c > 0 when x >= -0.0 or NaN.
                if i.op == OP_FORD_LT
                    && const_f32.get(&o[3]).is_some_and(|&b| { let c = f32::from_bits(b); c.is_finite() && c > 0.0 })
                    && let Some(&x) = fabs_src.get(&o[2])
                    && get_d(x).lo >= 0.0
                {
                    replaced.insert(idx, encode(OP_FORD_LT, &[meta.bool_ty, o[1], x, o[3]]));
                    stats.fabs_dropped += 1;
                }
            }
        }

        for mid in dropped_prods {
            if !other_dec.contains(&mid) && users.get(&mid).is_some_and(|u| u.len() == 1) {
                strip_nc_ids.insert(mid);
            }
        }
        if !fn_remap.is_empty() {
            let flat: HashMap<u32, u32> = fn_remap.keys().map(|&k| {
                let mut cur = k;
                for _ in 0..fn_remap.len() {
                    match fn_remap.get(&cur) {
                        Some(&n) => cur = n,
                        None => break,
                    }
                }
                (k, cur)
            }).collect();
            for &i in &insts[fstart..=fend] {
                let ops = &mut w[i.at + 1..i.at + i.len];
                if i.op == OP_SWITCH && !ops.is_empty() {
                    if let Some(&c) = flat.get(&ops[0]) { ops[0] = c; }
                } else {
                    let _ = rewrite_uses(i.op as u16, ops, |id| flat.get(&id).copied().unwrap_or(id));
                }
            }
        }
    }

    if !stats.any() {
        return None;
    }
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == meta.first_fn_inst {
            for c in &new_consts { out.extend_from_slice(c); }
        }
        let o = ops_of(&w, i);
        if i.op == OP_DECORATE && o.len() >= 2 && o[1] == Decoration::NoContraction as u32 && strip_nc_ids.contains(&o[0]) {
            continue;
        }
        if let Some(words) = replaced.get(&idx) {
            out.extend_from_slice(words);
        } else if !drop_inst.contains(&idx) {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    let mut cur = to_bytes(&out);
    if let Some(cleaned) = drop_dead_fabs(&cur) {
        cur = cleaned;
    }
    if let Some(cleaned) = super::super::guard_coalesce::pure_dce(&cur) {
        cur = cleaned;
    }
    Some((cur, stats))
}
