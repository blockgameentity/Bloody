//! 7-op signed `med3`/`SClamp` select-chain collapse for [`super::alg`].
//!
//! Recognizes both dual forms (for all `i32` values `x, lo, hi`):
//! - Form A: `SMax(SMin(x, lo), SMin(SMax(x, lo), hi))`
//! - Form B: `SMin(SMax(x, lo), SMax(SMin(x, lo), hi))`
//!
//! When `lo <= hi` (Form A) or `hi <= lo` (Form B) is proven (constants or
//! `lo == 0` with non-negative `hi`), lowers 7 ops directly to 2 ops
//! (`SMin`+`SMax`); otherwise lowers to 4 `GLSL.std.450` `SMin`/`SMax` ops.

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    GLSL_SMAX, GLSL_SMIN, ModIr, OP_EXT_INST, OP_SELECT, OP_SGE, OP_SGT, OP_SLE, OP_SLT, enc,
    inst_op,
};

#[derive(Clone, Copy)]
enum SCmp {
    Lt,
    Le,
    Gt,
    Ge,
}

fn as_scmp(inst: &[u32]) -> Option<(SCmp, u32, u32)> {
    if inst.len() != 5 {
        return None;
    }
    let kind = match inst_op(inst) {
        OP_SLT => SCmp::Lt,
        OP_SLE => SCmp::Le,
        OP_SGT => SCmp::Gt,
        OP_SGE => SCmp::Ge,
        _ => return None,
    };
    Some((kind, inst[3], inst[4]))
}

/// If `sel` computes signed `min(a, b)` or `max(a, b)` via `Select(cmp, t, f)`,
/// returns `(is_min, cmp_id, a, b)`.
fn as_sminmax_sel(inst: &[u32], defs: &HashMap<u32, Vec<u32>>) -> Option<(bool, u32, u32, u32)> {
    if inst_op(inst) != OP_SELECT || inst.len() != 6 {
        return None;
    }
    let (c, t, f) = (inst[3], inst[4], inst[5]);
    let (kind, a, b) = as_scmp(defs.get(&c)?)?;
    if !((a == t && b == f) || (a == f && b == t)) {
        return None;
    }
    let t_is_a = t == a;
    let is_min = match (kind, t_is_a) {
        (SCmp::Lt | SCmp::Le, true) | (SCmp::Gt | SCmp::Ge, false) => true,
        (SCmp::Gt | SCmp::Ge, true) | (SCmp::Lt | SCmp::Le, false) => false,
    };
    Some((is_min, c, a, b))
}

pub(super) struct Med3Ctx<'a> {
    pub(super) glsl: u32,
    pub(super) defs: &'a HashMap<u32, Vec<u32>>,
    pub(super) nonneg_ids: &'a HashSet<u32>,
}

pub(super) fn try_fold_med3(
    inst: &mut Vec<u32>,
    rid: u32,
    ty: u32,
    ctx: &Med3Ctx<'_>,
    m: &mut ModIr,
    prefix: &mut Vec<Vec<u32>>,
) -> bool {
    let (glsl, defs, nonneg_ids) = (ctx.glsl, ctx.defs, ctx.nonneg_ids);
    if glsl == 0 || !m.int_tys.get(&ty).is_some_and(|&(w, _)| w == 32) {
        return false;
    }
    let Some((outer_is_min, _, u, v)) = as_sminmax_sel(inst, defs) else {
        return false;
    };
    let inner_is_min = !outer_is_min;
    let match_pair = |a: &Vec<u32>, b: &Vec<u32>| {
        let (Some((im1, c1, x, lo)), Some((im2, _, t2, hi))) =
            (as_sminmax_sel(a, defs), as_sminmax_sel(b, defs))
        else {
            return None;
        };
        if im1 != inner_is_min || im2 != inner_is_min {
            return None;
        }
        let (om2, c2, a2, b2) = as_sminmax_sel(defs.get(&t2)?, defs)?;
        (om2 == outer_is_min && c2 == c1 && ((a2 == x && b2 == lo) || (a2 == lo && b2 == x)))
            .then_some((x, lo, hi))
    };
    let matched = match (defs.get(&u), defs.get(&v)) {
        (Some(du), Some(dv)) => match_pair(du, dv).or_else(|| match_pair(dv, du)),
        _ => None,
    };
    let Some((x, lo, hi)) = matched else {
        return false;
    };
    let lo_c = m.const_u64.get(&lo).map(|&(_, vv)| vv as i32);
    let hi_c = m.const_u64.get(&hi).map(|&(_, vv)| vv as i32);
    let ordered = match (outer_is_min, lo_c, hi_c) {
        (false, Some(lc), Some(hc)) => lc <= hc,
        (false, Some(0), None) => nonneg_ids.contains(&hi),
        (true, Some(lc), Some(hc)) => hc <= lc,
        _ => false,
    };
    let (inner_op, outer_op) = if outer_is_min {
        (GLSL_SMAX, GLSL_SMIN)
    } else {
        (GLSL_SMIN, GLSL_SMAX)
    };
    if ordered {
        let tmp = m.fresh_id();
        prefix.push(enc(OP_EXT_INST, &[ty, tmp, glsl, inner_op, x, hi]));
        *inst = enc(OP_EXT_INST, &[ty, rid, glsl, outer_op, tmp, lo]);
    } else {
        let t_xl_in = m.fresh_id();
        let t_xl_out = m.fresh_id();
        let t_mh = m.fresh_id();
        prefix.push(enc(OP_EXT_INST, &[ty, t_xl_in, glsl, inner_op, x, lo]));
        prefix.push(enc(OP_EXT_INST, &[ty, t_xl_out, glsl, outer_op, x, lo]));
        prefix.push(enc(OP_EXT_INST, &[ty, t_mh, glsl, inner_op, t_xl_out, hi]));
        *inst = enc(OP_EXT_INST, &[ty, rid, glsl, outer_op, t_xl_in, t_mh]);
    }
    true
}
