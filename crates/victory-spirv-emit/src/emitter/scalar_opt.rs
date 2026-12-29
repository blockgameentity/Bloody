//! Exact, zero-`OpPhi` scalar integer/bit/shift/bitfield constant folding, algebraic
//! reassociation, and `OpCompositeExtract` / `OpCompositeConstruct` / `OpVectorShuffle`
//! forwarding, followed by the post-`bitcast_opt` cleanup cascade.
//!
//! Runs after `bitcast_opt::apply` under `VICTORY_GUARD_COALESCE`. Every rule is
//! bit-for-bit exact on scalar `bool`, 32/64-bit integer, and composite element types,
//! never touches floating-point arithmetic or NaN payloads, never introduces `OpPhi`,
//! and skips decorated result IDs.

use victory_spirv::det::HashMap;
use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

#[path = "scalar_opt_meta.rs"]
mod meta;
use meta::{Bufs, Meta, sign_ext, width_mask};

use super::guard_spv::{
    Inst, OP_ISUB, OP_SWITCH, OP_UGT_EQ, OP_ULE, OP_ULT, def_id, encode, find_functions, ops_of,
    to_bytes, to_words,
};

const OP_VECTOR_SHUFFLE: u32 = Op::VectorShuffle as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_SCONVERT: u32 = Op::SConvert as u32;
const OP_SNEGATE: u32 = Op::SNegate as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_NOT: u32 = Op::Not as u32;
const OP_BITFIELD_INSERT: u32 = Op::BitFieldInsert as u32;
const OP_BITFIELD_SEXTRACT: u32 = Op::BitFieldSExtract as u32;
const OP_BITFIELD_UEXTRACT: u32 = Op::BitFieldUExtract as u32;
const OP_BIT_REVERSE: u32 = Op::BitReverse as u32;
const OP_BIT_COUNT: u32 = Op::BitCount as u32;
const OP_PHI: u32 = Op::Phi as u32;
const MAX_ROUNDS: usize = 4;

enum Action {
    Alias(u32),
    Replace(Vec<u32>),
}

#[allow(clippy::too_many_arguments)]
fn try_simplify(
    idx: usize,
    i: Inst,
    o: &[u32],
    w: &[u32],
    insts: &[Inst],
    defs: &[u32],
    uses: &[u32],
    meta: &mut Meta,
) -> Option<Action> {
    let ty = *o.first()?;
    let res = *o.get(1)?;
    if meta.is_decorated(res) {
        return None;
    }
    let def_op = |id: u32| -> Option<(u32, &[u32])> {
        let di = *defs.get(id as usize)?;
        if di == u32::MAX { return None; }
        let inst = insts[di as usize];
        Some((inst.op, ops_of(w, inst)))
    };
    let cint = |id: u32, expect_ty: u32, mask: u64| -> Option<u64> {
        let (t, v) = meta.const_int_of(id)?;
        (t == expect_ty).then_some(v & mask)
    };

    match i.op {
        OP_PHI if o.len() >= 4 && (o.len() - 2).is_multiple_of(2) => {
            let v0 = o[2];
            if v0 == res || !meta.same_ty(v0, ty) { return None; }
            if !o[2..].as_chunks::<2>().0.iter().all(|p| p[0] == v0) { return None; }
            let dp = defs.get(v0 as usize).copied().unwrap_or(u32::MAX);
            (dp == u32::MAX || (dp as usize) < idx).then_some(Action::Alias(v0))
        }
        OP_COMPOSITE_EXTRACT if o.len() == 4 => {
            let (comp, eidx) = (o[2], o[3] as usize);
            if let Some(elems) = meta.const_comp_of(comp) {
                return elems.get(eidx).copied().filter(|&e| meta.same_ty(e, ty)).map(Action::Alias);
            }
            let comp_ty = meta.type_of_id(comp);
            if meta.is_null_of(comp_ty, comp) && meta.is_composite_ty(comp_ty) {
                return meta.null_const(ty).map(Action::Alias);
            }
            let (dop, dops) = def_op(comp)?;
            match dop {
                OP_COMPOSITE_CONSTRUCT if dops.len() >= 3 => {
                    let elem = *dops.get(2 + eidx)?;
                    meta.same_ty(elem, ty).then_some(Action::Alias(elem))
                }
                OP_VECTOR_SHUFFLE if dops.len() >= 5 => {
                    let lane = *dops.get(4 + eidx)?;
                    if lane == u32::MAX { return None; }
                    let (v1, v2) = (dops[2], dops[3]);
                    let (e1, len1) = meta.vec_of(meta.type_of_id(v1))?;
                    if lane < len1 {
                        return (e1 == ty).then(|| Action::Replace(encode(OP_COMPOSITE_EXTRACT, &[ty, res, v1, lane])));
                    }
                    let (e2, len2) = meta.vec_of(meta.type_of_id(v2))?;
                    let l2 = lane - len1;
                    (l2 < len2 && e2 == ty).then(|| Action::Replace(encode(OP_COMPOSITE_EXTRACT, &[ty, res, v2, l2])))
                }
                _ => None,
            }
        }
        OP_COMPOSITE_CONSTRUCT if o.len() >= 4 => {
            let elems = &o[2..];
            if meta.comp_len(ty) != Some(elems.len()) { return None; }
            let (OP_COMPOSITE_EXTRACT, e0) = def_op(elems[0])? else { return None };
            if e0.len() != 4 || e0[3] != 0 { return None; }
            let base = e0[2];
            if !meta.same_ty(base, ty) { return None; }
            for (k, &el) in elems.iter().enumerate().skip(1) {
                let Some((OP_COMPOSITE_EXTRACT, ek)) = def_op(el) else { return None };
                if ek.len() != 4 || ek[2] != base || ek[3] as usize != k { return None; }
            }
            Some(Action::Alias(base))
        }
        OP_UCONVERT | OP_SCONVERT if o.len() == 3 => {
            let x = o[2];
            if meta.same_ty(x, ty) { return Some(Action::Alias(x)); }
            let dw = meta.int_width(ty)?;
            let (st, sv) = meta.const_int_of(x)?;
            let sw = meta.int_width_any(st)?;
            let out = if i.op == OP_UCONVERT {
                (sv & width_mask(sw)) & width_mask(dw)
            } else {
                (sign_ext(sv, sw) as u64) & width_mask(dw)
            };
            meta.int_const(ty, out).map(Action::Alias)
        }
        OP_NOT | OP_SNEGATE | OP_BIT_REVERSE | OP_BIT_COUNT if o.len() == 3 => {
            let width = meta.int_width(ty)?;
            let mask = width_mask(width);
            let x = o[2];
            if let Some(xv) = cint(x, ty, u64::MAX) {
                let out = match i.op {
                    OP_NOT => (!xv) & mask,
                    OP_SNEGATE => 0u64.wrapping_sub(xv) & mask,
                    OP_BIT_REVERSE => if width == 32 { u64::from((xv as u32).reverse_bits()) } else { xv.reverse_bits() },
                    OP_BIT_COUNT => u64::from((xv & mask).count_ones()),
                    _ => unreachable!(),
                };
                return meta.int_const(ty, out).map(Action::Alias);
            }
            if i.op == OP_BIT_REVERSE
                && let Some((OP_BIT_REVERSE, xo)) = def_op(x)
                && xo.len() == 3 && xo[0] == ty && meta.same_ty(xo[2], ty)
            {
                return Some(Action::Alias(xo[2]));
            }
            None
        }
        OP_IEQUAL | OP_INOT_EQUAL | OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ | OP_SLT | OP_SLE
        | OP_SGT | OP_SGE
            if o.len() == 4 && ty == meta.bool_ty =>
        {
            let (Some((at, av)), Some((bt, bv))) = (meta.const_int_of(o[2]), meta.const_int_of(o[3])) else { return None };
            if at != bt { return None; }
            let width = meta.int_width(at)?;
            let mask = width_mask(width);
            let (au, bu) = (av & mask, bv & mask);
            let (asg, bsg) = (sign_ext(au, width), sign_ext(bu, width));
            let res_bool = match i.op {
                OP_IEQUAL => au == bu, OP_INOT_EQUAL => au != bu,
                OP_ULT => au < bu, OP_ULE => au <= bu, OP_UGT => au > bu, OP_UGT_EQ => au >= bu,
                OP_SLT => asg < bsg, OP_SLE => asg <= bsg, OP_SGT => asg > bsg, OP_SGE => asg >= bsg,
                _ => unreachable!(),
            };
            meta.bool_const(res_bool).map(Action::Alias)
        }
        OP_BITFIELD_UEXTRACT | OP_BITFIELD_SEXTRACT if o.len() == 5 => {
            if meta.int_width(ty)? != 32 { return None; }
            let (base, off_id, cnt_id) = (o[2], o[3], o[4]);
            let (Some((_, off)), Some((_, cnt))) = (meta.const_int_of(off_id), meta.const_int_of(cnt_id)) else { return None };
            if off > 32 || cnt > 32 || off + cnt > 32 { return None; }
            if cnt == 0 { return meta.int_const(ty, 0).map(Action::Alias); }
            if cnt == 32 && off == 0 && meta.same_ty(base, ty) { return Some(Action::Alias(base)); }
            let bv = cint(base, ty, u64::MAX)? as u32;
            let out = if i.op == OP_BITFIELD_UEXTRACT {
                let m = if cnt == 32 { u32::MAX } else { (1u32 << cnt) - 1 };
                (bv >> off) & m
            } else {
                let sh = (32 - cnt) as u32;
                ((bv.wrapping_shl(sh - off as u32)) as i32 >> sh) as u32
            };
            meta.int_const(ty, u64::from(out)).map(Action::Alias)
        }
        OP_BITFIELD_INSERT if o.len() == 6 => {
            if meta.int_width(ty)? != 32 { return None; }
            let (base, ins, off_id, cnt_id) = (o[2], o[3], o[4], o[5]);
            let (Some((_, off)), Some((_, cnt))) = (meta.const_int_of(off_id), meta.const_int_of(cnt_id)) else { return None };
            if off > 32 || cnt > 32 || off + cnt > 32 { return None; }
            if cnt == 0 && meta.same_ty(base, ty) { return Some(Action::Alias(base)); }
            if cnt == 32 && off == 0 && meta.same_ty(ins, ty) { return Some(Action::Alias(ins)); }
            let (Some(bv), Some(iv)) = (cint(base, ty, u64::MAX), cint(ins, ty, u64::MAX)) else { return None };
            let m = ((1u32 << cnt) - 1) << off;
            let out = ((bv as u32) & !m) | (((iv as u32) << off) & m);
            meta.int_const(ty, u64::from(out)).map(Action::Alias)
        }
        OP_IADD | OP_ISUB | OP_IMUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR if o.len() == 4 => {
            let width = meta.int_width(ty)?;
            let mask = width_mask(width);
            let (a, b) = (o[2], o[3]);
            let ca = cint(a, ty, mask);
            let cb = cint(b, ty, mask);
            if let (Some(av), Some(bv)) = (ca, cb) {
                let out = match i.op {
                    OP_IADD => av.wrapping_add(bv), OP_ISUB => av.wrapping_sub(bv), OP_IMUL => av.wrapping_mul(bv),
                    OP_BITWISE_AND => av & bv, OP_BITWISE_OR => av | bv, OP_BITWISE_XOR => av ^ bv,
                    _ => unreachable!(),
                };
                return meta.int_const(ty, out & mask).map(Action::Alias);
            }
            if a == b {
                return match i.op {
                    OP_ISUB | OP_BITWISE_XOR => meta.int_const(ty, 0).map(Action::Alias),
                    OP_BITWISE_AND | OP_BITWISE_OR if meta.same_ty(a, ty) => Some(Action::Alias(a)),
                    _ => None,
                };
            }
            match i.op {
                OP_IADD | OP_BITWISE_XOR => {
                    if ca == Some(0) && meta.same_ty(b, ty) { return Some(Action::Alias(b)); }
                    if cb == Some(0) && meta.same_ty(a, ty) { return Some(Action::Alias(a)); }
                }
                OP_ISUB if cb == Some(0) && meta.same_ty(a, ty) => return Some(Action::Alias(a)),
                OP_IMUL => {
                    if ca == Some(0) { return Some(Action::Alias(a)); }
                    if cb == Some(0) { return Some(Action::Alias(b)); }
                    if ca == Some(1) && meta.same_ty(b, ty) { return Some(Action::Alias(b)); }
                    if cb == Some(1) && meta.same_ty(a, ty) { return Some(Action::Alias(a)); }
                }
                OP_BITWISE_OR => {
                    if ca == Some(0) && meta.same_ty(b, ty) { return Some(Action::Alias(b)); }
                    if cb == Some(0) && meta.same_ty(a, ty) { return Some(Action::Alias(a)); }
                    if ca == Some(mask) { return Some(Action::Alias(a)); }
                    if cb == Some(mask) { return Some(Action::Alias(b)); }
                }
                OP_BITWISE_AND => {
                    if ca == Some(0) { return Some(Action::Alias(a)); }
                    if cb == Some(0) { return Some(Action::Alias(b)); }
                    if ca == Some(mask) && meta.same_ty(b, ty) { return Some(Action::Alias(b)); }
                    if cb == Some(mask) && meta.same_ty(a, ty) { return Some(Action::Alias(a)); }
                    let (x, mv) = if let Some(v) = cb { (a, v) } else { (b, ca?) };
                    if let Some((dop, dops)) = def_op(x) && dops.len() == 4 && dops[0] == ty {
                        if let Some((_, sv)) = meta.const_int_of(dops[3]) && sv > 0 && sv < u64::from(width) {
                            if dop == OP_SHR_L && (mv & (mask >> sv)) == (mask >> sv) { return Some(Action::Alias(x)); }
                            if dop == OP_SHL {
                                let kept = (mask << sv) & mask;
                                if (mv & kept) == kept { return Some(Action::Alias(x)); }
                            }
                        }
                        if dop == OP_BITWISE_AND {
                            let dc0 = cint(dops[2], ty, mask);
                            let dc1 = cint(dops[3], ty, mask);
                            if let Some((y, c1)) = dc1.map(|c| (dops[2], c)).or_else(|| dc0.map(|c| (dops[3], c))) && meta.same_ty(y, ty) {
                                let nc = c1 & mv;
                                if nc == 0 { return meta.int_const(ty, 0).map(Action::Alias); }
                                if nc == c1 { return Some(Action::Alias(x)); }
                                if nc != mv {
                                    let cid = meta.int_const(ty, nc)?;
                                    return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, y, cid])));
                                }
                            }
                        }
                    }
                    return None;
                }
                _ => {}
            }
            if matches!(i.op, OP_IADD | OP_BITWISE_OR | OP_BITWISE_XOR) {
                let (x, c2) = if let Some(v) = cb { (a, v) } else { (b, ca?) };
                let (dop, dops) = def_op(x)?;
                if dops.len() != 4 || dops[0] != ty { return None; }
                let dc0 = cint(dops[2], ty, mask);
                let dc1 = cint(dops[3], ty, mask);
                if dop == i.op
                    && let Some((y, c1)) = dc1.map(|c| (dops[2], c)).or_else(|| dc0.map(|c| (dops[3], c)))
                    && meta.same_ty(y, ty)
                {
                    let nc = match i.op { OP_IADD => c1.wrapping_add(c2) & mask, OP_BITWISE_OR => c1 | c2, OP_BITWISE_XOR => c1 ^ c2, _ => unreachable!() };
                    if nc == 0 && matches!(i.op, OP_IADD | OP_BITWISE_XOR) { return Some(Action::Alias(y)); }
                    let cid = meta.int_const(ty, nc)?;
                    return Some(Action::Replace(encode(i.op, &[ty, res, y, cid])));
                }
                if i.op == OP_IADD && dop == OP_ISUB && let Some(c1) = dc1 && meta.same_ty(dops[2], ty) {
                    let nc = c2.wrapping_sub(c1) & mask;
                    if nc == 0 { return Some(Action::Alias(dops[2])); }
                    let cid = meta.int_const(ty, nc)?;
                    return Some(Action::Replace(encode(OP_IADD, &[ty, res, dops[2], cid])));
                }
                return None;
            }
            if i.op == OP_ISUB && let Some(c2) = cb {
                let (dop, dops) = def_op(a)?;
                if dops.len() != 4 || dops[0] != ty { return None; }
                let dc0 = cint(dops[2], ty, mask);
                let dc1 = cint(dops[3], ty, mask);
                if dop == OP_ISUB && let Some(c1) = dc1 && meta.same_ty(dops[2], ty) {
                    let nc = c1.wrapping_add(c2) & mask;
                    if nc == 0 { return Some(Action::Alias(dops[2])); }
                    let cid = meta.int_const(ty, nc)?;
                    return Some(Action::Replace(encode(OP_ISUB, &[ty, res, dops[2], cid])));
                }
                if dop == OP_IADD
                    && let Some((y, c1)) = dc1.map(|c| (dops[2], c)).or_else(|| dc0.map(|c| (dops[3], c)))
                    && meta.same_ty(y, ty)
                {
                    let nc = c1.wrapping_sub(c2) & mask;
                    if nc == 0 { return Some(Action::Alias(y)); }
                    let cid = meta.int_const(ty, nc)?;
                    return Some(Action::Replace(encode(OP_IADD, &[ty, res, y, cid])));
                }
            }
            None
        }
        OP_SHL | OP_SHR_L | OP_SHR_A if o.len() == 4 => {
            let width = meta.int_width(ty)?;
            let mask = width_mask(width);
            let (a, b) = (o[2], o[3]);
            let (st, sv) = meta.const_int_of(b)?;
            if sv >= u64::from(width) { return None; }
            if sv == 0 && meta.same_ty(a, ty) { return Some(Action::Alias(a)); }
            if let Some(av) = cint(a, ty, mask) {
                let out = match i.op {
                    OP_SHL => (av << sv) & mask,
                    OP_SHR_L => av >> sv,
                    OP_SHR_A => (sign_ext(av, width) >> sv) as u64 & mask,
                    _ => unreachable!(),
                };
                return meta.int_const(ty, out).map(Action::Alias);
            }
            let (dop, dops) = def_op(a)?;
            if dops.len() != 4 || dops[0] != ty { return None; }
            let (_, s1) = meta.const_int_of(dops[3])?;
            if s1 >= u64::from(width) || !meta.same_ty(dops[2], ty) { return None; }
            if dop == i.op {
                if i.op == OP_SHR_A {
                    let ns = (s1 + sv).min(u64::from(width) - 1);
                    let sid = meta.int_const(st, ns)?;
                    return Some(Action::Replace(encode(OP_SHR_A, &[ty, res, dops[2], sid])));
                }
                if s1 + sv < u64::from(width) {
                    let sid = meta.int_const(st, s1 + sv)?;
                    return Some(Action::Replace(encode(i.op, &[ty, res, dops[2], sid])));
                }
            } else if i.op == OP_SHR_L && dop == OP_SHL && s1 == sv && uses.get(a as usize).copied().unwrap_or(0) == 1 {
                let cid = meta.int_const(ty, mask >> sv)?;
                return Some(Action::Replace(encode(OP_BITWISE_AND, &[ty, res, dops[2], cid])));
            }
            None
        }
        _ => None,
    }
}

#[inline]
fn resolve_remap(remap: &[u32], mut id: u32) -> u32 {
    while (id as usize) < remap.len() {
        let n = remap[id as usize];
        if n == 0 || n == id { break; }
        id = n;
    }
    id
}

fn run_once(bytes: &[u8], bufs: &mut Bufs) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let bound = (w[3] as usize).max(1) + 1;
    let fns = find_functions(&insts);
    if fns.is_empty() { return None; }
    bufs.meta.refill(&w, &insts, w[3]);
    bufs.prepare(bound);

    let mut drop_inst = vec![false; insts.len()];
    let mut replace_inst: HashMap<usize, Vec<u32>> = HashMap::default();
    let mut any_change = false;

    for (fstart, fend) in fns {
        for &id in &bufs.def_touched { bufs.defs[id as usize] = u32::MAX; }
        bufs.def_touched.clear();
        for &id in &bufs.use_touched { bufs.uses[id as usize] = 0; }
        bufs.use_touched.clear();
        for &id in &bufs.remap_touched { bufs.remap[id as usize] = 0; }
        bufs.remap_touched.clear();

        for (pos, &i) in insts[fstart..=fend].iter().enumerate() {
            if let Some(id) = def_id(&w, i) && (id as usize) < bound {
                bufs.defs[id as usize] = (fstart + pos) as u32;
                bufs.def_touched.push(id);
                if !bufs.orig_fn_ids[id as usize] {
                    bufs.orig_fn_ids[id as usize] = true;
                    bufs.orig_touched.push(id);
                }
            }
            let o = ops_of(&w, i);
            let mut bump = |id: u32| {
                let u = id as usize;
                if u < bound {
                    if bufs.uses[u] == 0 { bufs.use_touched.push(id); }
                    bufs.uses[u] += 1;
                }
            };
            match i.op {
                OP_SWITCH => if let Some(&id) = o.first() { bump(id); },
                OP_VECTOR_SHUFFLE => for &id in o.iter().skip(2).take(2) { bump(id); },
                OP_COMPOSITE_EXTRACT => if let Some(&id) = o.get(2) { bump(id); },
                _ => {
                    let skip = if matches!(defined_id_index(i.op as u16), Some(Some(1))) { 2 } else { 0 };
                    for &id in o.iter().skip(skip) { bump(id); }
                }
            }
        }

        let mut has_remap = false;
        #[allow(clippy::needless_range_loop)]
        for idx in fstart..=fend {
            let i = insts[idx];
            if has_remap {
                let ops = &mut w[i.at + 1..i.at + i.len];
                if i.op == OP_SWITCH && !ops.is_empty() {
                    ops[0] = resolve_remap(&bufs.remap, ops[0]);
                } else {
                    let _ = rewrite_uses(i.op as u16, ops, |id| resolve_remap(&bufs.remap, id));
                }
            }
            let o = ops_of(&w, i);
            if let Some(action) = try_simplify(idx, i, o, &w, &insts, &bufs.defs, &bufs.uses, &mut bufs.meta) {
                any_change = true;
                match action {
                    Action::Alias(target) => {
                        let res = o[1];
                        let rt = resolve_remap(&bufs.remap, target);
                        drop_inst[idx] = true;
                        if (res as usize) < bound {
                            bufs.defs[res as usize] = u32::MAX;
                            bufs.remap[res as usize] = rt;
                            bufs.remap_touched.push(res);
                        }
                        has_remap = true;
                    }
                    Action::Replace(new_words) => {
                        if (o[1] as usize) < bound { bufs.defs[o[1] as usize] = u32::MAX; }
                        replace_inst.insert(idx, new_words);
                    }
                }
            }
        }
        if has_remap {
            #[allow(clippy::needless_range_loop)]
            for idx in fstart..=fend {
                if drop_inst[idx] { continue; }
                if let Some(rep) = replace_inst.get_mut(&idx) {
                    let op = (rep[0] & 0xffff) as u16;
                    let _ = rewrite_uses(op, &mut rep[1..], |id| resolve_remap(&bufs.remap, id));
                } else {
                    let i = insts[idx];
                    let ops = &mut w[i.at + 1..i.at + i.len];
                    if i.op == OP_SWITCH && !ops.is_empty() {
                        ops[0] = resolve_remap(&bufs.remap, ops[0]);
                    } else {
                        let _ = rewrite_uses(i.op as u16, ops, |id| resolve_remap(&bufs.remap, id));
                    }
                }
            }
        }
    }
    if !any_change { return None; }

    bufs.live_ids[..bound].fill(false);
    for (idx, &i) in insts.iter().enumerate() {
        if drop_inst[idx] { continue; }
        if let Some(rep) = replace_inst.get(&idx) {
            let op = (rep[0] & 0xffff) as u16;
            if let Some(Some(di)) = defined_id_index(op) && let Some(&id) = rep.get(1 + di) && (id as usize) < bound {
                bufs.live_ids[id as usize] = true;
            }
        } else if let Some(id) = def_id(&w, i) && (id as usize) < bound {
            bufs.live_ids[id as usize] = true;
        }
    }

    let mut out = Vec::with_capacity(w.len() + bufs.meta.new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bufs.meta.bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == bufs.meta.first_fn_inst {
            for c in &bufs.meta.new_consts { out.extend_from_slice(c); }
        }
        if drop_inst[idx] { continue; }
        if super::guard_spv::is_id_annotation(i.op) {
            let o = ops_of(&w, i);
            if let Some(&id) = o.first() && (id as usize) < bound && bufs.orig_fn_ids[id as usize] && !bufs.live_ids[id as usize] {
                continue;
            }
        }
        if let Some(rep) = replace_inst.get(&idx) { out.extend_from_slice(rep); }
        else { out.extend_from_slice(&w[i.at..i.at + i.len]); }
    }
    Some(to_bytes(&out))
}

/// Runs exact scalar/composite folding and algebraic reassociation to fixpoint.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut bufs = Bufs::new();
    let mut cur: Option<Vec<u8>> = None;
    for _ in 0..MAX_ROUNDS {
        let input = cur.as_deref().unwrap_or(bytes);
        if let Some(next) = run_once(input, &mut bufs) {
            cur = Some(next);
        } else {
            break;
        }
    }
    cur
}

/// Post-`bitcast_opt` exact cleanup cascade under `VICTORY_GUARD_COALESCE`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !super::guard_coalesce::enabled() { return; }
    let mut cur = std::mem::take(spirv);
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        if let Some(next) = run(&cur) { cur = next; changed = true; }
        if let Some(next) = super::bool_select_opt::run(&cur) { cur = next; changed = true; }
        let mut pruned_cfg = false;
        if let Some(next) = super::const_branches::fold(&cur) {
            cur = next; changed = true; pruned_cfg = true;
            if let Some(next2) = super::guard_coalesce::fold_empty_diamonds(&cur) { cur = next2; }
        }
        if let Some(next) = super::guard_view_opt::cse_pure_dom(&cur) { cur = next; changed = true; }
        if pruned_cfg && let Some(next) = super::fn_mem_opt::run(&cur) { cur = next; changed = true; }
        if let Some(next) = super::guard_coalesce::pure_dce(&cur) { cur = next; changed = true; }
        if !changed { break; }
    }
    *spirv = cur;
}
