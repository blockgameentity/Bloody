//! Constant deduplication, bit-exact constant/identity folding, and 32-bit sign-bit-zero
//! `SMax`/`SMin`/`UMin`/`UMax` folding for [`super::cull_mesh_slim`].

use std::collections::{HashMap, HashSet};

use super::cull_mesh_slim::{
    Block, ModMeta, OP_BFE_U, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_CONSTANT_COMPOSITE, OP_COPY_OBJECT, OP_IADD, OP_IMUL, OP_ISUB, OP_LOGICAL_NOT,
    OP_SCONVERT, OP_SHL, OP_SHR_A, OP_SHR_L, OP_TYPE_ARRAY, OP_UCONVERT, apply_remove, def_id_w,
    resolve, rewrite_all, GLSL_SCLAMP, GLSL_SMIN, GLSL_UCLAMP,
};
use super::guard_spv::{
    GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_EXT_INST, OP_FUNCTION, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, is_id_annotation, ops_of,
    rewrite_values, to_bytes, to_words,
};

const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;

fn width_mask(bits: u32) -> u64 { if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 } }

pub(super) fn dedup_consts(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (mut w, insts) = to_words(bytes)?;
    if insts.iter().any(|i| GROUPS.contains(&i.op)) { return None; }
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut decorated = HashSet::new();
    for &i in &insts[..first_fn] {
        if matches!(i.op, OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING)
            && let Some(&id) = ops_of(&w, i).first()
        { decorated.insert(id); }
    }
    let (mut seen, mut alias, mut drop) = (HashMap::<(u32, Vec<u32>), u32>::new(), HashMap::new(), vec![false; insts.len()]);
    for (k, &i) in insts[..first_fn].iter().enumerate() {
        if i.op != OP_CONSTANT { continue; }
        let o = ops_of(&w, i);
        if o.len() < 3 || decorated.contains(&o[1]) { continue; }
        let key = (o[0], o[2..].to_vec());
        if let Some(&canon) = seen.get(&key) { alias.insert(o[1], canon); drop[k] = true; }
        else { seen.insert(key, o[1]); }
    }
    if alias.is_empty() { return None; }
    let n = alias.len();
    for &i in &insts[..first_fn] {
        let o = &mut w[i.at + 1..i.at + i.len];
        match i.op {
            OP_TYPE_ARRAY if o.len() == 3 => o[2] = resolve(&alias, o[2]),
            OP_CONSTANT_COMPOSITE if o.len() >= 3 => for id in &mut o[2..] { *id = resolve(&alias, *id); },
            _ => {}
        }
    }
    for &i in &insts[first_fn..] {
        rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| resolve(&alias, id));
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (k, &i) in insts.iter().enumerate() {
        if drop[k] { continue; }
        if is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|t| alias.contains_key(t)) { continue; }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    Some((to_bytes(&out), n))
}

fn get_or_make_const(meta: &mut ModMeta, bound: &mut u32, new_consts: &mut Vec<Vec<u32>>, ty: u32, raw: u64) -> Option<u32> {
    let bits = meta.int_width.get(&ty).copied()?;
    let val = raw & width_mask(bits);
    if let Some(&id) = meta.const_key.get(&(ty, val)) { return Some(id); }
    let id = *bound;
    *bound += 1;
    let inst = if bits <= 32 { vec![(4u32 << 16) | OP_CONSTANT, ty, id, val as u32] }
    else { vec![(5u32 << 16) | OP_CONSTANT, ty, id, val as u32, (val >> 32) as u32] };
    new_consts.push(inst);
    meta.const_u64.insert(id, (ty, val));
    meta.const_key.insert((ty, val), id);
    Some(id)
}

pub(super) fn fold_consts(
    blocks: &mut [Block], meta: &mut ModMeta, bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>, deleted: &mut HashSet<u32>,
) -> usize {
    let mut def_ty: HashMap<u32, u32> = meta.const_u64.iter().map(|(&id, &(t, _))| (id, t)).collect();
    if meta.true_id != 0 { def_ty.insert(meta.true_id, meta.bool_ty); }
    if meta.false_id != 0 { def_ty.insert(meta.false_id, meta.bool_ty); }
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        if let Some(id) = def_id_w(iw) && iw.len() >= 2 { def_ty.insert(id, iw[1]); }
    }
    let (mut alias, mut remove) = (HashMap::new(), HashSet::new());
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() < 2 || meta.dec_state.get(&o[1]).copied().unwrap_or(0) != 0 { continue; }
            let (ty, res) = (o[0], o[1]);
            let kv = |id: u32| meta.const_u64.get(&id).copied();
            let repl = match op {
                OP_COPY_OBJECT | OP_BITCAST if o.len() == 3 && def_ty.get(&o[2]) == Some(&ty) => Some(o[2]),
                OP_UCONVERT if o.len() == 3 => {
                    let Some((st, v)) = kv(o[2]) else { continue };
                    let (Some(&sw), Some(&dw)) = (meta.int_width.get(&st), meta.int_width.get(&ty)) else { continue };
                    get_or_make_const(meta, bound, new_consts, ty, (v & width_mask(sw)) & width_mask(dw))
                }
                OP_SCONVERT if o.len() == 3 => {
                    let Some((st, v)) = kv(o[2]) else { continue };
                    let (Some(&sw), Some(&dw)) = (meta.int_width.get(&st), meta.int_width.get(&ty)) else { continue };
                    let sv = if sw == 32 { v as u32 as i32 as i64 as u64 } else { v };
                    get_or_make_const(meta, bound, new_consts, ty, sv & width_mask(dw))
                }
                OP_IADD | OP_ISUB | OP_IMUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_SHL | OP_SHR_L | OP_SHR_A if o.len() == 4 => {
                    let (Some((ta, a)), Some((tb, c))) = (kv(o[2]), kv(o[3])) else {
                        let z = |id: u32| kv(id).is_some_and(|(_, x)| x == 0);
                        let id_opt = if matches!(op, OP_IADD | OP_BITWISE_OR | OP_BITWISE_XOR) && z(o[3]) && def_ty.get(&o[2]) == Some(&ty) {
                            Some(o[2])
                        } else if matches!(op, OP_IADD | OP_BITWISE_OR | OP_BITWISE_XOR) && z(o[2]) && def_ty.get(&o[3]) == Some(&ty) {
                            Some(o[3])
                        } else if matches!(op, OP_ISUB | OP_SHL | OP_SHR_L | OP_SHR_A) && z(o[3]) && def_ty.get(&o[2]) == Some(&ty) {
                            Some(o[2])
                        } else { None };
                        if let Some(t) = id_opt { alias.insert(res, t); deleted.insert(res); remove.insert((bi, ii)); }
                        continue;
                    };
                    let Some(&dw) = meta.int_width.get(&ty) else { continue };
                    if ta != ty || (!matches!(op, OP_SHL | OP_SHR_L | OP_SHR_A) && tb != ty) { continue; }
                    let r = match op {
                        OP_IADD => a.wrapping_add(c), OP_ISUB => a.wrapping_sub(c), OP_IMUL => a.wrapping_mul(c),
                        OP_BITWISE_AND => a & c, OP_BITWISE_OR => a | c, OP_BITWISE_XOR => a ^ c,
                        OP_SHL if c < u64::from(dw) => a << c,
                        OP_SHR_L if c < u64::from(dw) => (a & width_mask(dw)) >> c,
                        OP_SHR_A if c < u64::from(dw) => if dw == 32 { ((a as u32 as i32) >> c) as u32 as u64 } else { ((a as i64) >> c) as u64 },
                        _ => continue,
                    };
                    get_or_make_const(meta, bound, new_consts, ty, r)
                }
                OP_SELECT if o.len() == 5 && def_ty.get(&o[3]) == Some(&ty) && def_ty.get(&o[4]) == Some(&ty) => {
                    if o[3] == o[4] || (meta.true_id != 0 && o[2] == meta.true_id) { Some(o[3]) }
                    else if meta.false_id != 0 && o[2] == meta.false_id { Some(o[4]) }
                    else { None }
                }
                OP_LOGICAL_AND if o.len() == 4 && ty == meta.bool_ty => {
                    if o[2] == o[3] || (meta.true_id != 0 && o[3] == meta.true_id) { Some(o[2]) }
                    else if meta.true_id != 0 && o[2] == meta.true_id { Some(o[3]) }
                    else if meta.false_id != 0 && (o[2] == meta.false_id || o[3] == meta.false_id) { Some(meta.false_id) }
                    else { None }
                }
                OP_LOGICAL_OR if o.len() == 4 && ty == meta.bool_ty => {
                    if o[2] == o[3] || (meta.false_id != 0 && o[3] == meta.false_id) { Some(o[2]) }
                    else if meta.false_id != 0 && o[2] == meta.false_id { Some(o[3]) }
                    else if meta.true_id != 0 && (o[2] == meta.true_id || o[3] == meta.true_id) { Some(meta.true_id) }
                    else { None }
                }
                OP_LOGICAL_NOT if o.len() == 3 && ty == meta.bool_ty => {
                    if meta.true_id != 0 && meta.false_id != 0 && o[2] == meta.true_id { Some(meta.false_id) }
                    else if meta.true_id != 0 && meta.false_id != 0 && o[2] == meta.false_id { Some(meta.true_id) }
                    else { None }
                }
                _ => None,
            };
            if let Some(t) = repl { alias.insert(res, t); deleted.insert(res); remove.insert((bi, ii)); }
        }
    }
    if alias.is_empty() { return 0; }
    let count = alias.len();
    apply_remove(blocks, &remove);
    rewrite_all(blocks, &alias);
    count
}

pub(super) fn fold_nonneg_minmax(blocks: &mut [Block], meta: &ModMeta, deleted: &mut HashSet<u32>) -> usize {
    let is_i32 = |t: u32| meta.int_width.get(&t) == Some(&32);
    let mut nonneg: HashSet<u32> = meta.const_u64.iter()
        .filter(|&(_, &(t, v))| is_i32(t) && v <= 0x7fff_ffff).map(|(&id, _)| id).collect();
    let mut def_ty: HashMap<u32, u32> = meta.const_u64.iter().map(|(&id, &(t, _))| (id, t)).collect();
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        if let Some(id) = def_id_w(iw) && iw.len() >= 2 { def_ty.insert(id, iw[1]); }
    }
    loop {
        let mut added = false;
        for iw in blocks.iter().flat_map(|b| &b.insts) {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() < 2 || !is_i32(o[0]) || nonneg.contains(&o[1]) { continue; }
            let ok = match op {
                OP_EXT_INST if meta.glsl_id != 0 && o.len() >= 6 && o[2] == meta.glsl_id => match o[3] {
                    GLSL_SMAX | GLSL_UMIN => nonneg.contains(&o[4]) || nonneg.contains(&o[5]),
                    GLSL_SMIN | GLSL_UMAX => nonneg.contains(&o[4]) && nonneg.contains(&o[5]),
                    GLSL_UCLAMP if o.len() >= 7 => nonneg.contains(&o[6]),
                    GLSL_SCLAMP if o.len() >= 7 => nonneg.contains(&o[5]),
                    _ => false,
                },
                OP_BITWISE_AND if o.len() == 4 => nonneg.contains(&o[2]) || nonneg.contains(&o[3]),
                OP_BITWISE_OR | OP_BITWISE_XOR if o.len() == 4 => nonneg.contains(&o[2]) && nonneg.contains(&o[3]),
                OP_SHR_L if o.len() == 4 => meta.const_u64.get(&o[3]).is_some_and(|&(_, s)| (s & 31) >= 1),
                OP_BFE_U if o.len() == 5 => meta.const_u64.get(&o[4]).is_some_and(|&(_, w)| w <= 31),
                OP_SELECT if o.len() == 5 => nonneg.contains(&o[3]) && nonneg.contains(&o[4]),
                OP_BITCAST if o.len() == 3 => nonneg.contains(&o[2]),
                OP_UCONVERT if o.len() == 3 => def_ty.get(&o[2]).is_some_and(|t| meta.narrow_u_tys.contains(t)),
                245 if o.len() >= 4 && (o.len() - 2) % 2 == 0 => o[2..].as_chunks::<2>().0.iter().all(|p| nonneg.contains(&p[0])),
                _ => false,
            };
            if ok && nonneg.insert(o[1]) { added = true; }
        }
        if !added { break; }
    }
    let cv = |id: u32, ty: u32| meta.const_u64.get(&id).filter(|&&(ct, _)| ct == ty).map(|&(_, v)| v as u32);
    let (mut alias, mut remove) = (HashMap::new(), HashSet::new());
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op != OP_EXT_INST || meta.glsl_id == 0 || o.len() < 6 || o[2] != meta.glsl_id
                || !is_i32(o[0]) || meta.dec_state.get(&o[1]).copied().unwrap_or(0) != 0
            { continue; }
            let (ty, res, ext, a, c) = (o[0], o[1], o[3], o[4], o[5]);
            let mt = |x: u32| def_ty.get(&x) == Some(&ty);
            let repl = match ext {
                GLSL_SMAX | GLSL_SMIN | GLSL_UMIN | GLSL_UMAX if a == c && mt(a) => Some(a),
                GLSL_SMAX if (cv(c, ty) == Some(0) && nonneg.contains(&a) || cv(c, ty) == Some(0x8000_0000)) && mt(a) => Some(a),
                GLSL_SMAX if (cv(a, ty) == Some(0) && nonneg.contains(&c) || cv(a, ty) == Some(0x8000_0000)) && mt(c) => Some(c),
                GLSL_SMIN if cv(c, ty) == Some(0x7fff_ffff) && mt(a) => Some(a),
                GLSL_SMIN if cv(a, ty) == Some(0x7fff_ffff) && mt(c) => Some(c),
                GLSL_UMIN if cv(c, ty) == Some(u32::MAX) && mt(a) => Some(a),
                GLSL_UMIN if cv(a, ty) == Some(u32::MAX) && mt(c) => Some(c),
                GLSL_UMIN if cv(c, ty) == Some(0) => Some(c),
                GLSL_UMIN if cv(a, ty) == Some(0) => Some(a),
                GLSL_UMAX if cv(c, ty) == Some(0) && mt(a) => Some(a),
                GLSL_UMAX if cv(a, ty) == Some(0) && mt(c) => Some(c),
                GLSL_UMAX if cv(c, ty) == Some(u32::MAX) => Some(c),
                GLSL_UMAX if cv(a, ty) == Some(u32::MAX) => Some(a),
                _ => None,
            };
            if let Some(t) = repl { alias.insert(res, t); deleted.insert(res); remove.insert((bi, ii)); }
        }
    }
    if alias.is_empty() { return 0; }
    let count = alias.len();
    apply_remove(blocks, &remove);
    rewrite_all(blocks, &alias);
    count
}
