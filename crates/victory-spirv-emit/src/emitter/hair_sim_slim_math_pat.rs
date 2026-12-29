//! Pattern matchers for NaN-preserving constant clamps and `PackHalf2x16`
//! pair merges used by [`super::math`].

use std::collections::HashMap;

use super::ir::{
    GLSL_NMAX, GLSL_NMIN, GLSL_PACK_HALF2X16, OP_BITWISE_AND, OP_COMPOSITE_CONSTRUCT, OP_EXT_INST,
    OP_IS_NAN, OP_SHIFT_LEFT_LOGICAL, inst_op,
};

/// Matches the 7-op NaN-preserving clamp emitted by `v_med3_f32(x, lo, hi)`:
/// ```text
/// t1 = NMin(x, lo)
/// t2 = NMax(x, lo)
/// t3 = NMin(t2, hi)
/// t4 = NMax(t1, t3)
/// n  = IsNan(x)
/// t5 = NMin(t1, hi)
/// r  = Select(n, t5, t4)
/// ```
/// Sound and bit-exact for ALL 2^32 f32 bit patterns when `lo, hi` are finite
/// non-zero constants with `lo < hi`.
pub(super) fn match_nan_clamp(
    sel: &[u32],
    defs: &HashMap<u32, Vec<u32>>,
    glsl_id: u32,
    const_f: impl Fn(u32) -> Option<f32>,
) -> Option<(u32, u32, u32)> {
    let (n, t5, t4) = (sel[3], sel[4], sel[5]);
    let ni = defs.get(&n)?;
    if inst_op(ni) != OP_IS_NAN || ni.len() != 4 {
        return None;
    }
    let x = ni[3];
    let is_ext2 = |id: u32, ext_op: u32| -> Option<(u32, u32)> {
        let i = defs.get(&id)?;
        (inst_op(i) == OP_EXT_INST && i.len() == 7 && i[3] == glsl_id && i[4] == ext_op)
            .then_some((i[5], i[6]))
    };
    let (t5a, t5b) = is_ext2(t5, GLSL_NMIN)?;
    let (t4a, t4b) = is_ext2(t4, GLSL_NMAX)?;
    let try_match = |t1: u32, hi: u32| -> Option<(u32, u32, u32)> {
        let t3 = if t4a == t1 {
            t4b
        } else if t4b == t1 {
            t4a
        } else {
            return None;
        };
        let (t1a, t1b) = is_ext2(t1, GLSL_NMIN)?;
        let lo = if t1a == x {
            t1b
        } else if t1b == x {
            t1a
        } else {
            return None;
        };
        let (t3a, t3b) = is_ext2(t3, GLSL_NMIN)?;
        let t2 = if t3a == hi {
            t3b
        } else if t3b == hi {
            t3a
        } else {
            return None;
        };
        let (t2a, t2b) = is_ext2(t2, GLSL_NMAX)?;
        if !((t2a == x && t2b == lo) || (t2a == lo && t2b == x)) {
            return None;
        }
        let (lov, hiv) = (const_f(lo)?, const_f(hi)?);
        if !lov.is_finite() || !hiv.is_finite() || lov >= hiv || lov == 0.0 || hiv == 0.0 {
            return None;
        }
        Some((x, lo, hi))
    };
    try_match(t5a, t5b).or_else(|| try_match(t5b, t5a))
}

pub(super) fn match_pack_half_pair(
    a: u32,
    b: u32,
    defs: &HashMap<u32, Vec<u32>>,
    glsl_id: u32,
    const_u: impl Fn(u32) -> Option<u32>,
    is_zero_f: impl Fn(u32) -> bool,
) -> Option<(u32, u32)> {
    let unwrap_lo = |id: u32| -> Option<u32> {
        let i = defs.get(&id)?;
        if inst_op(i) != OP_BITWISE_AND || i.len() != 5 {
            return None;
        }
        let pk_id = if const_u(i[4]) == Some(0xffff) {
            i[3]
        } else if const_u(i[3]) == Some(0xffff) {
            i[4]
        } else {
            return None;
        };
        let pk = defs.get(&pk_id)?;
        if inst_op(pk) != OP_EXT_INST
            || pk.len() != 6
            || pk[3] != glsl_id
            || pk[4] != GLSL_PACK_HALF2X16
        {
            return None;
        }
        let vc = defs.get(&pk[5])?;
        if inst_op(vc) != OP_COMPOSITE_CONSTRUCT || vc.len() != 5 || !is_zero_f(vc[4]) {
            return None;
        }
        Some(vc[3])
    };
    let unwrap_hi = |id: u32| -> Option<u32> {
        let i = defs.get(&id)?;
        if inst_op(i) != OP_SHIFT_LEFT_LOGICAL || i.len() != 5 || const_u(i[4]) != Some(16) {
            return None;
        }
        unwrap_lo(i[3])
    };
    if let (Some(hi), Some(lo)) = (unwrap_hi(a), unwrap_lo(b)) {
        return Some((lo, hi));
    }
    if let (Some(hi), Some(lo)) = (unwrap_hi(b), unwrap_lo(a)) {
        return Some((lo, hi));
    }
    None
}
