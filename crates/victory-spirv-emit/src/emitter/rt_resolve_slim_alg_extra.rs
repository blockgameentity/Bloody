//! Extra strictly bit-exact, `NoContraction`-safe integer/bitfield/composite
//! algebraic folds split out of [`super::alg`] to keep both files under 600
//! lines.

use victory_spirv::det::HashMap;

use super::super::ir::{
    GLSL_SMAX, GLSL_SMIN, ModIr, OP_BITWISE_AND, OP_BITWISE_OR, OP_COMPOSITE_EXTRACT,
    OP_EXT_INST, OP_IMUL, OP_ISUB, OP_LOG_AND, OP_LOG_OR, OP_SHL, OP_SHR_A, OP_SHR_L, enc,
    inst_op, resolve_id,
};

const OP_COMPOSITE_CONSTRUCT: u32 = victory_spirv::ops::Op::CompositeConstruct as u32;
const GLSL_UMIN: u32 = 38;
const GLSL_UMAX: u32 = 41;

/// Returns `Some(replacement_id)` or mutates `inst` in place and returns `true`
/// when a strictly bit-exact rewrite applies.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_fold_extra(
    inst: &mut Vec<u32>,
    rid: u32,
    ty: u32,
    glsl: u32,
    defs: &HashMap<u32, Vec<u32>>,
    use_cnt: &HashMap<u32, u32>,
    remap: &mut HashMap<u32, u32>,
    m: &mut ModIr,
    prefix: &mut Vec<Vec<u32>>,
) -> bool {
    let op = inst_op(inst);
    match op {
        // `((x >> s1) & mask) << s2` (s1 >= s2) -> `(x >> (s1 - s2)) & ((mask << s2) & all)`
        // (108 sites in `0f82c700`: descriptor-format nibble pack).
        OP_SHL if inst.len() == 5 => {
            let a = resolve_id(remap, inst[3]);
            let s2_id = resolve_id(remap, inst[4]);
            let Some(&(_, s2)) = m.const_u64.get(&s2_id) else { return false };
            let Some(&(w, _)) = m.int_tys.get(&ty) else { return false };
            if s2 == 0 {
                remap.insert(rid, a);
                return true;
            }
            if s2 >= w as u64 {
                return false;
            }
            let all = if w == 32 { 0xffff_ffff } else { u64::MAX };
            let Some(and_def) = defs.get(&a) else { return false };
            if inst_op(and_def) != OP_BITWISE_AND || and_def.len() != 5 || and_def[1] != ty {
                return false;
            }
            let aa = resolve_id(remap, and_def[3]);
            let ab = resolve_id(remap, and_def[4]);
            for (shr_id, mask_id) in [(aa, ab), (ab, aa)] {
                let Some(&(_, mask)) = m.const_u64.get(&mask_id) else { continue };
                let Some(shr_def) = defs.get(&shr_id) else { continue };
                if inst_op(shr_def) != OP_SHR_L || shr_def.len() != 5 || shr_def[1] != ty {
                    continue;
                }
                let x = resolve_id(remap, shr_def[3]);
                let s1_id = resolve_id(remap, shr_def[4]);
                let Some(&(_, s1)) = m.const_u64.get(&s1_id) else { continue };
                if s1 >= s2 && s1 < w as u64 {
                    let new_shift = s1 - s2;
                    let new_mask = (mask.wrapping_shl(s2 as u32)) & all;
                    let Some(m_id) = m.ensure_int_const(ty, new_mask) else { continue };
                    if new_shift == 0 {
                        *inst = enc(OP_BITWISE_AND, &[ty, rid, x, m_id]);
                        return true;
                    }
                    // Only split into `(x >> (s1 - s2)) & (mask << s2)` when `and_def` is single-use
                    // (strictly 3 -> 2 ops) or `shr_def` is single-use.
                    if use_cnt.get(&a).copied().unwrap_or(0) > 1
                        && use_cnt.get(&shr_id).copied().unwrap_or(0) > 1
                    {
                        continue;
                    }
                    let Some(sh_ty) = m.const_u64.get(&s1_id).map(|&(t, _)| t) else { continue };
                    let Some(sh_id) = m.ensure_int_const(sh_ty, new_shift) else { continue };
                    let tmp = m.fresh_id();
                    prefix.push(enc(OP_SHR_L, &[ty, tmp, x, sh_id]));
                    *inst = enc(OP_BITWISE_AND, &[ty, rid, tmp, m_id]);
                    return true;
                }
            }
            false
        }
        OP_SHR_L | OP_SHR_A if inst.len() == 5 => {
            let a = resolve_id(remap, inst[3]);
            let b = resolve_id(remap, inst[4]);
            if m.const_u64.get(&b).is_some_and(|&(_, v)| v == 0) {
                remap.insert(rid, a);
                return true;
            }
            false
        }
        OP_IMUL if inst.len() == 5 => {
            let a = resolve_id(remap, inst[3]);
            let b = resolve_id(remap, inst[4]);
            if m.const_u64.get(&a).is_some_and(|&(_, v)| v == 0) {
                remap.insert(rid, a);
                return true;
            }
            if m.const_u64.get(&b).is_some_and(|&(_, v)| v == 0) {
                remap.insert(rid, b);
                return true;
            }
            if m.const_u64.get(&a).is_some_and(|&(_, v)| v == 1) {
                remap.insert(rid, b);
                return true;
            }
            if m.const_u64.get(&b).is_some_and(|&(_, v)| v == 1) {
                remap.insert(rid, a);
                return true;
            }
            false
        }
        OP_ISUB if inst.len() == 5 => {
            let a = resolve_id(remap, inst[3]);
            let b = resolve_id(remap, inst[4]);
            if a == b
                && let Some(z) = m.ensure_int_const(ty, 0)
            {
                remap.insert(rid, z);
                return true;
            }
            false
        }
        OP_COMPOSITE_EXTRACT if inst.len() == 5 => {
            let comp = resolve_id(remap, inst[3]);
            let idx = inst[4] as usize;
            if let Some(cdef) = defs.get(&comp)
                && inst_op(cdef) == OP_COMPOSITE_CONSTRUCT
                && 3 + idx < cdef.len()
            {
                let elem = resolve_id(remap, cdef[3 + idx]);
                remap.insert(rid, elem);
                return true;
            }
            false
        }
        OP_BITWISE_AND | OP_BITWISE_OR if inst.len() == 5 => {
            let a = resolve_id(remap, inst[3]);
            let b = resolve_id(remap, inst[4]);
            if op == OP_BITWISE_AND && a == b {
                remap.insert(rid, a);
                return true;
            }
            // Absorption: `(x & y) & x -> x & y`, `(x | y) | x -> x | y`.
            for (inner_id, other) in [(a, b), (b, a)] {
                if let Some(ind) = defs.get(&inner_id)
                    && inst_op(ind) == op
                    && ind.len() == 5
                {
                    let ia = resolve_id(remap, ind[3]);
                    let ib = resolve_id(remap, ind[4]);
                    if ia == other || ib == other {
                        remap.insert(rid, inner_id);
                        return true;
                    }
                    // Mask merge for `BitwiseOr(BitwiseOr(x, c1), c2)`.
                    if op == OP_BITWISE_OR
                        && let Some(&(_, c2)) = m.const_u64.get(&other)
                    {
                        for (ix, ic) in [(ia, ib), (ib, ia)] {
                            if let Some(&(_, c1)) = m.const_u64.get(&ic)
                                && let Some(mc) = m.ensure_int_const(ty, c1 | c2)
                            {
                                inst[3] = ix;
                                inst[4] = mc;
                                return true;
                            }
                        }
                    }
                }
            }
            false
        }
        OP_LOG_AND | OP_LOG_OR if inst.len() == 5 => {
            let a = resolve_id(remap, inst[3]);
            let b = resolve_id(remap, inst[4]);
            for (inner_id, other) in [(a, b), (b, a)] {
                if let Some(ind) = defs.get(&inner_id)
                    && inst_op(ind) == op
                    && ind.len() == 5
                {
                    let ia = resolve_id(remap, ind[3]);
                    let ib = resolve_id(remap, ind[4]);
                    if ia == other || ib == other {
                        remap.insert(rid, inner_id);
                        return true;
                    }
                }
            }
            false
        }
        OP_EXT_INST if inst.len() == 7 && glsl != 0 && inst[3] == glsl => {
            let ext = inst[4];
            if !matches!(ext, GLSL_SMAX | GLSL_SMIN | GLSL_UMAX | GLSL_UMIN) {
                return false;
            }
            let a = resolve_id(remap, inst[5]);
            let b = resolve_id(remap, inst[6]);
            if a == b {
                remap.insert(rid, a);
                return true;
            }
            if !m.int_tys.get(&ty).is_some_and(|&(w, _)| w == 32) {
                return false;
            }
            for (inner_id, c2_id) in [(a, b), (b, a)] {
                let Some(&(_, c2)) = m.const_u64.get(&c2_id) else { continue };
                let Some(ind) = defs.get(&inner_id) else { continue };
                if inst_op(ind) != OP_EXT_INST
                    || ind.len() != 7
                    || ind[3] != glsl
                    || ind[4] != ext
                    || ind[1] != ty
                {
                    continue;
                }
                let ia = resolve_id(remap, ind[5]);
                let ib = resolve_id(remap, ind[6]);
                for (x, c1_id) in [(ia, ib), (ib, ia)] {
                    let Some(&(_, c1)) = m.const_u64.get(&c1_id) else { continue };
                    let folded = match ext {
                        GLSL_SMAX => (c1 as i32).max(c2 as i32) as u32 as u64,
                        GLSL_SMIN => (c1 as i32).min(c2 as i32) as u32 as u64,
                        GLSL_UMAX => (c1 as u32).max(c2 as u32) as u64,
                        GLSL_UMIN => (c1 as u32).min(c2 as u32) as u64,
                        _ => unreachable!(),
                    };
                    if let Some(cid) = m.ensure_int_const(ty, folded) {
                        inst[5] = x;
                        inst[6] = cid;
                        return true;
                    }
                }
            }
            false
        }
        _ => false,
    }
}
