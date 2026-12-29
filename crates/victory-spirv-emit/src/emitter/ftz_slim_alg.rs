//! `NMin`/`NMax`/`FMin`/`FMax` and `NoContraction`-safe algebraic rewrite rules
//! for [`super::ftz_slim`].

use victory_spirv::det::HashMap;

use super::super::guard_spv::{
    Inst, OP_EXT_INST, OP_FNEGATE, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, encode, ops_of,
};
use super::ConstPool;
use super::dom::{
    Analysis, GLSL_FMA, GLSL_FMAX, GLSL_FMIN, GLSL_NMAX, GLSL_NMIN, ModInfo, OP_FADD, OP_FDIV,
    OP_FMUL, OP_FSUB,
};
use super::rewrites::{OP_LOGICAL_NOT, RewriteOut, glsl_of, is_zero_bits, lookup_const, resolve_id};

const ONE_BITS: u32 = 1.0f32.to_bits();
const NEG_ONE_BITS: u32 = (-1.0f32).to_bits();
const POS_ZERO_BITS: u32 = 0x0000_0000;
const NEG_ZERO_BITS: u32 = 0x8000_0000;

/// Attempts `NMin`/`NMax`/`FMin`/`FMax` idempotence, nesting collapse, constant
/// fold, or domain-proven bound drop on instruction `idx`. Returns `true` if rewritten.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_minmax(
    w: &[u32],
    insts: &[Inst],
    idx: usize,
    o: &[u32],
    res: u32,
    has_nc: bool,
    def_map: &HashMap<u32, usize>,
    analysis: &Analysis,
    info: &ModInfo<'_>,
    out: &mut RewriteOut,
    pool: &mut ConstPool<'_>,
) -> bool {
    let inst = insts[idx];
    let Some(g) = glsl_of(inst, o, info.glsl_id) else { return false };
    if !matches!(g, GLSL_NMIN | GLSL_NMAX | GLSL_FMIN | GLSL_FMAX)
        || o.len() != 6
        || o[0] != info.f32_ty
    {
        return false;
    }
    let a = resolve_id(&out.remap, o[4]);
    let b = resolve_id(&out.remap, o[5]);
    let is_num = matches!(g, GLSL_NMIN | GLSL_NMAX);
    let is_max = matches!(g, GLSL_NMAX | GLSL_FMAX);

    if a == b && (is_num || !analysis.domain(a, info.const_f32).may_nan) {
        out.remap.insert(res, a);
        out.dropped.insert(idx);
        if has_nc { out.strip_nc.insert(res); }
        out.stats.nmm_fold += 1;
        return true;
    }
    if let (Some(ba), Some(bb)) = (lookup_const(a, info.const_f32), lookup_const(b, info.const_f32))
        && is_num
    {
        let (fa, fb) = (f32::from_bits(ba), f32::from_bits(bb));
        let chosen = match (fa.is_nan(), fb.is_nan()) {
            (true, true) => ba,
            (true, false) => bb,
            (false, true) => ba,
            (false, false) => if is_max {
                if fa > fb || (fa == fb && ba == POS_ZERO_BITS) { ba } else { bb }
            } else if fa < fb || (fa == fb && ba == NEG_ZERO_BITS) { ba } else { bb },
        };
        let cid = pool.f32_bits(chosen);
        out.remap.insert(res, cid);
        out.dropped.insert(idx);
        if has_nc { out.strip_nc.insert(res); }
        out.stats.nmm_fold += 1;
        return true;
    }
    // Nested same-op idempotence & constant folding.
    for (side, other) in [(a, b), (b, a)] {
        let Some(&si) = def_map.get(&side) else { continue };
        let (sinst, so) = (insts[si], ops_of(w, insts[si]));
        if glsl_of(sinst, so, info.glsl_id) == Some(g) && so.len() == 6 {
            let sa = resolve_id(&out.remap, so[4]);
            let sb = resolve_id(&out.remap, so[5]);
            if sa == other || sb == other {
                out.remap.insert(res, side);
                out.dropped.insert(idx);
                if has_nc { out.strip_nc.insert(res); }
                out.stats.nmm_fold += 1;
                return true;
            }
            if is_num && let Some(bo) = lookup_const(other, info.const_f32) {
                let fo = f32::from_bits(bo);
                if !fo.is_nan() {
                    for (inner_x, inner_c) in [(sa, sb), (sb, sa)] {
                        if let Some(bc) = lookup_const(inner_c, info.const_f32) {
                            let fc = f32::from_bits(bc);
                            if !fc.is_nan() {
                                let pick = if is_max {
                                    if fo > fc || (fo == fc && bo == POS_ZERO_BITS) { bo } else { bc }
                                } else if fo < fc || (fo == fc && bo == NEG_ZERO_BITS) { bo } else { bc };
                                let cid = pool.f32_bits(pick);
                                out.replaced.insert(
                                    idx,
                                    encode(OP_EXT_INST, &[info.f32_ty, res, info.glsl_id, g, inner_x, cid]),
                                );
                                out.stats.nmm_fold += 1;
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    // Domain-proven redundancy for NMin/NMax.
    if is_num {
        let da = analysis.domain(a, info.const_f32);
        let db = analysis.domain(b, info.const_f32);
        let drop_b = if is_max {
            !da.may_nan && !db.may_nan && da.has_non_nan() && db.has_non_nan() && da.lo > db.hi
        } else {
            !da.may_nan && !db.may_nan && da.has_non_nan() && db.has_non_nan() && da.hi < db.lo
        };
        let drop_a = if is_max {
            !da.may_nan && !db.may_nan && da.has_non_nan() && db.has_non_nan() && db.lo > da.hi
        } else {
            !da.may_nan && !db.may_nan && da.has_non_nan() && db.has_non_nan() && db.hi < da.lo
        };
        if drop_b || drop_a {
            out.remap.insert(res, if drop_b { a } else { b });
            out.dropped.insert(idx);
            if has_nc { out.strip_nc.insert(res); }
            out.stats.nmm_fold += 1;
            return true;
        }
    }
    false
}

/// Attempts `NoContraction`-safe algebraic identities on instruction `idx`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_algebraic(
    w: &[u32],
    insts: &[Inst],
    idx: usize,
    o: &[u32],
    res: u32,
    has_nc: bool,
    cmp_only: bool,
    def_map: &HashMap<u32, usize>,
    analysis: &Analysis,
    info: &ModInfo<'_>,
    out: &mut RewriteOut,
    pool: &mut ConstPool<'_>,
) {
    let inst = insts[idx];
    if inst.op == OP_FNEGATE && o.len() == 3 && o[0] == info.f32_ty {
        let x = resolve_id(&out.remap, o[2]);
        if let Some(&xi) = def_map.get(&x) {
            let (xinst, xo) = (insts[xi], ops_of(w, insts[xi]));
            if xinst.op == OP_FNEGATE && xo.len() == 3 {
                out.remap.insert(res, resolve_id(&out.remap, xo[2]));
                out.dropped.insert(idx);
                if has_nc { out.strip_nc.insert(res); }
                out.stats.alg_fold += 1;
            }
        }
    } else if glsl_of(inst, o, info.glsl_id) == Some(GLSL_FMA) && o.len() == 7 && o[0] == info.f32_ty {
        let a = resolve_id(&out.remap, o[4]);
        let b = resolve_id(&out.remap, o[5]);
        let c = resolve_id(&out.remap, o[6]);
        let (ba, bb) = (lookup_const(a, info.const_f32), lookup_const(b, info.const_f32));
        if ba == Some(ONE_BITS) {
            out.replaced.insert(idx, encode(OP_FADD, &[info.f32_ty, res, b, c]));
            out.stats.alg_fold += 1;
            return;
        }
        if bb == Some(ONE_BITS) {
            out.replaced.insert(idx, encode(OP_FADD, &[info.f32_ty, res, a, c]));
            out.stats.alg_fold += 1;
            return;
        }
        if ba == Some(NEG_ONE_BITS) {
            out.replaced.insert(idx, encode(OP_FSUB, &[info.f32_ty, res, c, b]));
            out.stats.alg_fold += 1;
            return;
        }
        if bb == Some(NEG_ONE_BITS) {
            out.replaced.insert(idx, encode(OP_FSUB, &[info.f32_ty, res, c, a]));
            out.stats.alg_fold += 1;
            return;
        }
        let dc = analysis.domain(c, info.const_f32);
        let safe_c = (!dc.may_neg_zero || cmp_only) && (!info.ftz32 || analysis.ftz_ns.contains(&c));
        if (ba.is_some_and(is_zero_bits) && analysis.domain(b, info.const_f32).is_finite() && safe_c)
            || (bb.is_some_and(is_zero_bits) && analysis.domain(a, info.const_f32).is_finite() && safe_c)
        {
            out.remap.insert(res, c);
            out.dropped.insert(idx);
            if has_nc { out.strip_nc.insert(res); }
            out.stats.alg_fold += 1;
        }
    } else if inst.op == OP_FSUB && o.len() == 4 && o[0] == info.f32_ty {
        let a = resolve_id(&out.remap, o[2]);
        let b = resolve_id(&out.remap, o[3]);
        let (ba, bb) = (lookup_const(a, info.const_f32), lookup_const(b, info.const_f32));
        let db = analysis.domain(b, info.const_f32);
        if ba == Some(NEG_ZERO_BITS)
            || (ba == Some(POS_ZERO_BITS) && (cmp_only || (!db.may_zero_or_denorm && db.has_non_nan())))
        {
            out.replaced.insert(idx, encode(OP_FNEGATE, &[info.f32_ty, res, b]));
            out.stats.alg_fold += 1;
            return;
        }
        if bb == Some(POS_ZERO_BITS)
            && (analysis.strict_ns.contains(&a)
                || (!info.ftz32 && !analysis.domain(a, info.const_f32).may_zero_or_denorm))
        {
            out.remap.insert(res, a);
            out.dropped.insert(idx);
            if has_nc { out.strip_nc.insert(res); }
            out.stats.alg_fold += 1;
        }
    } else if inst.op == OP_FADD && o.len() == 4 && o[0] == info.f32_ty {
        let a = resolve_id(&out.remap, o[2]);
        let b = resolve_id(&out.remap, o[3]);
        for (x, z) in [(a, b), (b, a)] {
            let bz = lookup_const(z, info.const_f32);
            let dx = analysis.domain(x, info.const_f32);
            let ok_negz = bz == Some(NEG_ZERO_BITS) && (!info.ftz32 || analysis.ftz_ns.contains(&x));
            let ok_posz = bz == Some(POS_ZERO_BITS)
                && (cmp_only || !dx.may_neg_zero)
                && (analysis.strict_ns.contains(&x) || !dx.may_zero_or_denorm);
            if ok_negz || ok_posz {
                out.remap.insert(res, x);
                out.dropped.insert(idx);
                if has_nc { out.strip_nc.insert(res); }
                out.stats.alg_fold += 1;
                break;
            }
        }
    } else if inst.op == OP_FMUL && o.len() == 4 && o[0] == info.f32_ty {
        let a = resolve_id(&out.remap, o[2]);
        let b = resolve_id(&out.remap, o[3]);
        for (x, k) in [(a, b), (b, a)] {
            if lookup_const(k, info.const_f32) == Some(ONE_BITS)
                && (analysis.strict_ns.contains(&x)
                    || (!info.ftz32 && !analysis.domain(x, info.const_f32).may_zero_or_denorm))
            {
                out.remap.insert(res, x);
                out.dropped.insert(idx);
                if has_nc { out.strip_nc.insert(res); }
                out.stats.alg_fold += 1;
                break;
            }
        }
    } else if inst.op == OP_FDIV && o.len() == 4 && o[0] == info.f32_ty {
        let a = resolve_id(&out.remap, o[2]);
        let b = resolve_id(&out.remap, o[3]);
        if lookup_const(b, info.const_f32) == Some(ONE_BITS)
            && (analysis.strict_ns.contains(&a)
                || (!info.ftz32 && !analysis.domain(a, info.const_f32).may_zero_or_denorm))
        {
            out.remap.insert(res, a);
            out.dropped.insert(idx);
            if has_nc { out.strip_nc.insert(res); }
            out.stats.alg_fold += 1;
        }
    } else if inst.op == OP_SELECT && o.len() == 5 {
        try_select(w, insts, idx, o, res, has_nc, def_map, info, out);
    } else if matches!(inst.op, OP_LOGICAL_OR | OP_LOGICAL_AND) && o.len() == 4 && o[0] == info.bool_ty {
        let a = resolve_id(&out.remap, o[2]);
        let b = resolve_id(&out.remap, o[3]);
        let is_or = inst.op == OP_LOGICAL_OR;
        if a == b {
            out.remap.insert(res, a);
            out.dropped.insert(idx);
            out.stats.alg_fold += 1;
            return;
        }
        let absorb = if is_or { info.true_id } else { info.false_id };
        let ident = if is_or { info.false_id } else { info.true_id };
        if absorb != 0 && (a == absorb || b == absorb) {
            out.remap.insert(res, absorb);
            out.dropped.insert(idx);
            out.stats.alg_fold += 1;
        } else if ident != 0 && (a == ident || b == ident) {
            out.remap.insert(res, if a == ident { b } else { a });
            out.dropped.insert(idx);
            out.stats.alg_fold += 1;
        }
    } else if inst.op == OP_LOGICAL_NOT && o.len() == 3 && o[0] == info.bool_ty {
        let x = resolve_id(&out.remap, o[2]);
        if info.true_id != 0 && x == info.true_id {
            out.remap.insert(res, pool.bool_const(false));
            out.dropped.insert(idx);
            out.stats.alg_fold += 1;
        } else if info.false_id != 0 && x == info.false_id {
            out.remap.insert(res, pool.bool_const(true));
            out.dropped.insert(idx);
            out.stats.alg_fold += 1;
        } else if let Some(&xi) = def_map.get(&x) {
            let (xinst, xo) = (insts[xi], ops_of(w, insts[xi]));
            if xinst.op == OP_LOGICAL_NOT && xo.len() == 3 {
                out.remap.insert(res, resolve_id(&out.remap, xo[2]));
                out.dropped.insert(idx);
                out.stats.alg_fold += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_select(
    w: &[u32],
    insts: &[Inst],
    idx: usize,
    o: &[u32],
    res: u32,
    has_nc: bool,
    def_map: &HashMap<u32, usize>,
    info: &ModInfo<'_>,
    out: &mut RewriteOut,
) {
    let c = resolve_id(&out.remap, o[2]);
    let t = resolve_id(&out.remap, o[3]);
    let f = resolve_id(&out.remap, o[4]);
    if t == f {
        out.remap.insert(res, t);
        out.dropped.insert(idx);
        if has_nc { out.strip_nc.insert(res); }
        out.stats.alg_fold += 1;
        return;
    }
    if info.true_id != 0 && c == info.true_id {
        out.remap.insert(res, t);
        out.dropped.insert(idx);
        if has_nc { out.strip_nc.insert(res); }
        out.stats.alg_fold += 1;
        return;
    }
    if info.false_id != 0 && c == info.false_id {
        out.remap.insert(res, f);
        out.dropped.insert(idx);
        if has_nc { out.strip_nc.insert(res); }
        out.stats.alg_fold += 1;
        return;
    }
    if let Some(&ci) = def_map.get(&c) {
        let (cinst, co) = (insts[ci], ops_of(w, insts[ci]));
        if cinst.op == OP_LOGICAL_NOT && co.len() == 3 {
            out.replaced.insert(idx, encode(OP_SELECT, &[o[0], res, resolve_id(&out.remap, co[2]), f, t]));
            out.stats.alg_fold += 1;
            return;
        }
    }
    if let Some(&fi) = def_map.get(&f) {
        let (finst, fo) = (insts[fi], ops_of(w, insts[fi]));
        if finst.op == OP_SELECT && fo.len() == 5 && resolve_id(&out.remap, fo[2]) == c {
            out.replaced.insert(idx, encode(OP_SELECT, &[o[0], res, c, t, resolve_id(&out.remap, fo[4])]));
            out.stats.alg_fold += 1;
            return;
        }
    }
    if let Some(&ti) = def_map.get(&t) {
        let (tinst, to) = (insts[ti], ops_of(w, insts[ti]));
        if tinst.op == OP_SELECT && to.len() == 5 && resolve_id(&out.remap, to[2]) == c {
            out.replaced.insert(idx, encode(OP_SELECT, &[o[0], res, c, resolve_id(&out.remap, to[3]), f]));
            out.stats.alg_fold += 1;
        }
    }
}
