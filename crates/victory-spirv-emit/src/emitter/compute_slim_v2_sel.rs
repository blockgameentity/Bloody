//! `OpSelect(c, v, 0)` zero-test / conjunction-atom canonicalization and `OpUConvert(32 -> 64)`
//! compare narrowing helpers for [`super::compute_slim_v2`].

use std::collections::HashMap;

use super::ModInfo;
use crate::emitter::cfg_dom::Intervals;
use crate::emitter::guard_spv::{OP_LOGICAL_AND, OP_SELECT, OP_ULE, OP_ULT, encode};

const OP_IEQUAL: u32 = victory_spirv::ops::Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = victory_spirv::ops::Op::INotEqual as u32;
const OP_UGT: u32 = victory_spirv::ops::Op::UGreaterThan as u32;
const OP_UGT_EQ: u32 = victory_spirv::ops::Op::UGreaterThanEqual as u32;

pub(super) struct NarrowRep {
    pub(super) inst: Option<Vec<u32>>,
    pub(super) strip_alias: Option<u32>,
}

pub(super) fn collect_and_atoms(
    id: u32,
    defs: &HashMap<u32, (usize, Vec<u32>)>,
    cache: &mut HashMap<u32, Vec<u32>>,
    out: &mut Vec<u32>,
    depth: usize,
) {
    if depth > 8 {
        out.push(id);
        return;
    }
    if let Some(cached) = cache.get(&id) {
        out.extend_from_slice(cached);
        return;
    }
    if let Some(&(_, ref iw)) = defs.get(&id)
        && (iw[0] & 0xffff) == OP_LOGICAL_AND
        && iw.len() == 5
    {
        collect_and_atoms(iw[3], defs, cache, out, depth + 1);
        collect_and_atoms(iw[4], defs, cache, out, depth + 1);
        return;
    }
    out.push(id);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn find_sel_nonzero_cond(
    c: u32,
    v: u32,
    bi: usize,
    defs: &HashMap<u32, (usize, Vec<u32>)>,
    info: &ModInfo,
    iv: &Intervals,
    atoms_cache: &HashMap<u32, Vec<u32>>,
    neq_zero_by_val: &HashMap<u32, Vec<(usize, u32)>>,
    find_dom: &impl Fn(&HashMap<u32, Vec<(usize, u32)>>, u32, usize) -> Option<u32>,
    find_and: &impl Fn(&[u32], usize) -> Option<u32>,
) -> Option<u32> {
    if info.const_int.get(&v).is_some_and(|&(_, k)| k != 0) {
        return defs.get(&c).is_some_and(|&(db, _)| iv.contains(db, bi)).then_some(c);
    }
    let vne = find_dom(neq_zero_by_val, v, bi)?;
    let mut atoms = Vec::new();
    if let Some(cached) = atoms_cache.get(&c) {
        atoms.extend_from_slice(cached);
    } else {
        atoms.push(c);
    }
    atoms.push(vne);
    atoms.sort_unstable();
    atoms.dedup();
    find_and(&atoms, bi)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn match_sel_zero_fallback(
    cond: u32,
    t_val: u32,
    f_val: u32,
    bi: usize,
    defs: &HashMap<u32, (usize, Vec<u32>)>,
    info: &ModInfo,
    iv: &Intervals,
    atoms_cache: &HashMap<u32, Vec<u32>>,
    neq_zero_by_val: &HashMap<u32, Vec<(usize, u32)>>,
    find_dom: &impl Fn(&HashMap<u32, Vec<(usize, u32)>>, u32, usize) -> Option<u32>,
    find_and: &impl Fn(&[u32], usize) -> Option<u32>,
) -> Option<(u32, u32, u32)> {
    let &(_, ref cw) = defs.get(&cond)?;
    let cop = cw[0] & 0xffff;
    if cw.len() != 5 || !matches!(cop, OP_IEQUAL | OP_INOT_EQUAL) {
        return None;
    }
    let (s, k) = if cop == OP_IEQUAL { (f_val, t_val) } else { (t_val, f_val) };
    let cmp_s = if info.is_int_zero(cw[4]) {
        cw[3]
    } else if info.is_int_zero(cw[3]) {
        cw[4]
    } else {
        return None;
    };
    if cmp_s != s {
        return None;
    }
    let &(_, ref sw) = defs.get(&s)?;
    if (sw[0] & 0xffff) != OP_SELECT || sw.len() != 6 || !info.is_int_zero(sw[5]) {
        return None;
    }
    let (c, v) = (sw[3], sw[4]);
    let d = find_sel_nonzero_cond(c, v, bi, defs, info, iv, atoms_cache, neq_zero_by_val, find_dom, find_and)?;
    if !defs.get(&v).is_some_and(|&(db, _)| iv.contains(db, bi)) {
        return None;
    }
    Some((d, v, k))
}

pub(super) fn try_narrow_u64_cmp(
    iw: &[u32],
    op: u32,
    u2l_src: &HashMap<u32, (u32, u32)>,
    info: &mut ModInfo,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
) -> Option<NarrowRep> {
    let (a, b) = (iw[3], iw[4]);
    if let (Some(&(sa, ta)), Some(&(sb, tb))) = (u2l_src.get(&a), u2l_src.get(&b))
        && ta == tb
    {
        return Some(NarrowRep {
            inst: Some(encode(op, &[iw[1], iw[2], sa, sb])),
            strip_alias: None,
        });
    }
    let (src_id, src_ty, k, src_left) =
        if let (Some(&(sa, ta)), Some(&(_, kv))) = (u2l_src.get(&a), info.const_int.get(&b)) {
            (sa, ta, kv, true)
        } else if let (Some(&(_, kv)), Some(&(sb, tb))) = (info.const_int.get(&a), u2l_src.get(&b)) {
            (sb, tb, kv, false)
        } else {
            return None;
        };
    if k > u32::MAX as u64 {
        let val = matches!(
            (op, src_left),
            (OP_ULT, true)
                | (OP_ULE, true)
                | (OP_UGT, false)
                | (OP_UGT_EQ, false)
                | (OP_INOT_EQUAL, _)
        );
        return info.const_bool(val).map(|cid| NarrowRep { inst: None, strip_alias: Some(cid) });
    }
    let k32 = info.ensure_int(src_ty, k, bound, new_consts)?;
    let (lhs, rhs) = if src_left { (src_id, k32) } else { (k32, src_id) };
    Some(NarrowRep {
        inst: Some(encode(op, &[iw[1], iw[2], lhs, rhs])),
        strip_alias: None,
    })
}
