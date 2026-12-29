//! Algebraic, non-negative bounds, bitcast-chain, `OpSelect`, `FAbs`, and
//! trivial-`OpPhi` sub-passes for [`super::mesh_gbuf_4k_slim`].

use std::collections::{HashMap, HashSet};

use super::nonneg::{
    is_nonneg_val, is_zero_const, match_smax_zero, sign_bit_of, step_nonneg, width_mask,
};
use super::{
    Block, GLSL_FABS, GLSL_FMA, GLSL_SMAX, GLSL_SMIN, GLSL_SQRT, GLSL_UMAX, GLSL_UMIN, ModMeta,
    OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_COMPOSITE_EXTRACT, OP_EXT_INST,
    OP_FMUL, OP_FORD_LT, OP_FUNCTION_CALL, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_PHI,
    OP_SELECT, OP_SHL, OP_SHR_L, Stats, apply_remove, def_id_w, rewrite_all,
};

#[inline]
fn is_all_ones_const(meta: &ModMeta, id: u32) -> bool {
    meta.const_u64.get(&id).is_some_and(|&(ty, raw)| {
        meta.int_width.get(&ty).is_some_and(|&bits| (raw & width_mask(bits)) == width_mask(bits))
    })
}

#[inline]
fn is_max_signed_const(meta: &ModMeta, ty: u32, id: u32) -> bool {
    let Some(&bits) = meta.int_width.get(&ty) else { return false };
    let max_s = sign_bit_of(bits) - 1;
    meta.const_u64.get(&id).is_some_and(|&(ct, raw)| ct == ty && (raw & width_mask(bits)) == max_s)
}

fn is_logical_not_of(id: u32, target: u32, blocks: &[Block], dm: &HashMap<u32, (usize, usize)>) -> bool {
    dm.get(&id).is_some_and(|&(bi, ii)| {
        let iw = &blocks[bi].insts[ii];
        (iw[0] & 0xffff) == OP_LOGICAL_NOT && iw.len() == 4 && iw[3] == target
    })
}

fn combine_bitwise_const(
    a: u32,
    b: u32,
    op: u32,
    blocks: &[Block],
    meta: &ModMeta,
    dm: &HashMap<u32, (usize, usize)>,
    is_and: bool,
) -> Option<(u32, u64)> {
    let (inner, c2) = if let Some(&(_, v)) = meta.const_u64.get(&b) {
        (a, v)
    } else if let Some(&(_, v)) = meta.const_u64.get(&a) {
        (b, v)
    } else {
        return None;
    };
    let &(sbi, sii) = dm.get(&inner)?;
    let siw = &blocks[sbi].insts[sii];
    if (siw[0] & 0xffff) != op || siw.len() != 5 {
        return None;
    }
    let (x, c1) = if let Some(&(_, v)) = meta.const_u64.get(&siw[4]) {
        (siw[3], v)
    } else if let Some(&(_, v)) = meta.const_u64.get(&siw[3]) {
        (siw[4], v)
    } else {
        return None;
    };
    Some((x, if is_and { c1 & c2 } else { c1 | c2 }))
}

fn is_nonneg_or_nan(id: u32, blocks: &[Block], meta: &ModMeta, dm: &HashMap<u32, (usize, usize)>) -> bool {
    let Some(&(bi, ii)) = dm.get(&id) else { return false };
    let iw = &blocks[bi].insts[ii];
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    match op {
        OP_FMUL if o.len() == 4 => o[2] == o[3],
        OP_EXT_INST if o.len() >= 5 && o[2] == meta.glsl_id => match o[3] {
            GLSL_FABS | GLSL_SQRT => true,
            GLSL_FMA if o.len() == 7 && o[4] == o[5] => meta
                .const_f32
                .get(&o[6])
                .is_some_and(|&bits| f32::from_bits(bits).is_finite() && f32::from_bits(bits) >= 0.0),
            _ => false,
        },
        _ => false,
    }
}

pub(super) fn run_fn(
    blocks: &mut [Block],
    meta: &mut ModMeta,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
    deleted: &mut HashSet<u32>,
    st: &mut Stats,
) -> bool {
    let mut def_ty: HashMap<u32, u32> = HashMap::new();
    let mut def_map: HashMap<u32, (usize, usize)> = HashMap::new();
    let mut nonneg: HashSet<u32> = HashSet::new();
    let mut call_of: HashMap<u32, u32> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if let Some(id) = def_id_w(iw)
                && !o.is_empty()
            {
                def_ty.insert(id, o[0]);
                def_map.insert(id, (bi, ii));
                if op == OP_FUNCTION_CALL && o.len() >= 3 {
                    call_of.insert(id, o[2]);
                    if meta.nonneg_scalar_ret.contains(&o[2]) {
                        nonneg.insert(id);
                    }
                }
            }
        }
    }
    for b in blocks.iter() {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_COMPOSITE_EXTRACT
                && o.len() == 4
                && let Some(&callee) = call_of.get(&o[2])
                && meta.nonneg_field_ret.get(&callee).is_some_and(|fs| fs.contains(&o[3]))
            {
                nonneg.insert(o[1]);
            }
        }
    }
    let get_ty = |id: u32| -> Option<u32> {
        meta.const_u64
            .get(&id)
            .map(|&(t, _)| t)
            .or_else(|| meta.const_f32.get(&id).map(|_| 0))
            .or_else(|| def_ty.get(&id).copied())
    };
    for _ in 0..8 {
        let before = nonneg.len();
        for b in blocks.iter() {
            for iw in &b.insts {
                if let Some(res) = step_nonneg(iw[0] & 0xffff, &iw[1..], meta, &nonneg, &get_ty) {
                    nonneg.insert(res);
                }
            }
        }
        if nonneg.len() == before {
            break;
        }
    }

    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut remove: HashSet<(usize, usize)> = HashSet::new();
    let mut changed = false;

    for bi in 0..blocks.len() {
        for ii in 0..blocks[bi].insts.len() {
            let iw = blocks[bi].insts[ii].clone();
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() < 2 {
                continue;
            }
            let (ty, res) = (o[0], o[1]);
            if meta.dec_state.get(&res).copied().unwrap_or(0) != 0 {
                continue;
            }
            let nn = |id: u32| is_nonneg_val(id, meta, &nonneg);
            let mut drop_to = |target: u32, counter: &mut usize| {
                alias.insert(res, target);
                deleted.insert(res);
                remove.insert((bi, ii));
                *counter += 1;
                changed = true;
            };

            // 1. Trivial OpPhi collapse.
            if op == OP_PHI && o.len() >= 4 && (o.len() - 2) % 2 == 0 {
                let mut only: Option<u32> = None;
                let mut same = true;
                for &[v, _] in o[2..].as_chunks::<2>().0 {
                    if v == res {
                        continue;
                    }
                    match only {
                        None => only = Some(v),
                        Some(prev) if prev != v => { same = false; break; }
                        _ => {}
                    }
                }
                if same && let Some(v) = only {
                    drop_to(v, &mut st.phi_collapsed);
                    continue;
                }
            }

            // 2. Non-negative SMax/SMin/UMin/UMax folds.
            if op == OP_EXT_INST && o.len() == 6 && o[2] == meta.glsl_id {
                let (a, b) = (o[4], o[5]);
                let folded = match o[3] {
                    GLSL_SMAX => match_smax_zero(a, b, meta)
                        .filter(|&(x, _)| nn(x))
                        .map(|(x, _)| x)
                        .or_else(|| (is_all_ones_const(meta, b) && nn(a)).then_some(a))
                        .or_else(|| (is_all_ones_const(meta, a) && nn(b)).then_some(b)),
                    GLSL_SMIN => match_smax_zero(a, b, meta).filter(|&(x, _)| nn(x)).map(|(_, z)| z),
                    GLSL_UMAX => is_zero_const(meta, b).then_some(a).or_else(|| is_zero_const(meta, a).then_some(b)),
                    GLSL_UMIN => is_zero_const(meta, b)
                        .then_some(b)
                        .or_else(|| is_zero_const(meta, a).then_some(a))
                        .or_else(|| (is_max_signed_const(meta, ty, a) && nn(b)).then_some(b))
                        .or_else(|| (is_max_signed_const(meta, ty, b) && nn(a)).then_some(a)),
                    _ => None,
                };
                if let Some(t) = folded {
                    drop_to(t, &mut st.nonneg_folded);
                    continue;
                }
            }

            // 3. Chained OpBitcast collapse & identity elimination.
            if op == OP_BITCAST && o.len() == 3 {
                let src = o[2];
                if def_ty.get(&src) == Some(&ty) && meta.is_int_or_float_ty(ty) {
                    drop_to(src, &mut st.bitcast_collapsed);
                    continue;
                }
                if let Some(&(sbi, sii)) = def_map.get(&src) {
                    let siw = &blocks[sbi].insts[sii];
                    if (siw[0] & 0xffff) == OP_BITCAST && siw.len() == 4 {
                        let inner = siw[3];
                        let it = def_ty
                            .get(&inner)
                            .copied()
                            .or_else(|| meta.const_u64.get(&inner).map(|&(t, _)| t));
                        if let Some(it) = it {
                            if it == ty && meta.is_int_or_float_ty(ty) {
                                drop_to(inner, &mut st.bitcast_collapsed);
                                continue;
                            }
                            if let (Some(bi_w), Some(bd_w)) =
                                (meta.scalar_or_vec_bits(it), meta.scalar_or_vec_bits(ty))
                                && bi_w == bd_w
                            {
                                blocks[bi].insts[ii][3] = inner;
                                st.bitcast_collapsed += 1;
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
            }

            // 4. OpSelect simplification.
            if op == OP_SELECT && o.len() == 5 {
                let (c, t, f) = (o[2], o[3], o[4]);
                let is_bool = meta.bool_ty != 0 && ty == meta.bool_ty;
                let has_b = meta.true_id != 0 && meta.false_id != 0;
                let repl = (t == f)
                    .then_some(t)
                    .or_else(|| (meta.true_id != 0 && c == meta.true_id).then_some(t))
                    .or_else(|| (meta.false_id != 0 && c == meta.false_id).then_some(f))
                    .or_else(|| (is_bool && has_b && t == meta.true_id && f == meta.false_id).then_some(c));
                if let Some(target) = repl {
                    drop_to(target, &mut st.select_folded);
                    continue;
                }
                if is_bool && has_b && t == meta.false_id && f == meta.true_id {
                    blocks[bi].insts[ii] = vec![(4u32 << 16) | OP_LOGICAL_NOT, ty, res, c];
                    st.select_folded += 1;
                    changed = true;
                    continue;
                }
                if is_bool && meta.false_id != 0 && f == meta.false_id {
                    blocks[bi].insts[ii] = vec![(5u32 << 16) | OP_LOGICAL_AND, ty, res, c, t];
                    st.select_folded += 1;
                    changed = true;
                    continue;
                }
                if is_bool && meta.true_id != 0 && t == meta.true_id {
                    blocks[bi].insts[ii] = vec![(5u32 << 16) | OP_LOGICAL_OR, ty, res, c, f];
                    st.select_folded += 1;
                    changed = true;
                    continue;
                }
                if let Some(&(tbi, tii)) = def_map.get(&t) {
                    let tiw = &blocks[tbi].insts[tii];
                    if (tiw[0] & 0xffff) == OP_SELECT && tiw.len() == 6 {
                        if tiw[3] == c {
                            blocks[bi].insts[ii][4] = tiw[4];
                            st.select_folded += 1;
                            changed = true;
                            continue;
                        }
                        if is_logical_not_of(tiw[3], c, blocks, &def_map) {
                            blocks[bi].insts[ii][4] = tiw[5];
                            st.select_folded += 1;
                            changed = true;
                            continue;
                        }
                    }
                }
                if let Some(&(fbi, fii)) = def_map.get(&f) {
                    let fiw = &blocks[fbi].insts[fii];
                    if (fiw[0] & 0xffff) == OP_SELECT && fiw.len() == 6 {
                        if fiw[3] == c {
                            blocks[bi].insts[ii][5] = fiw[5];
                            st.select_folded += 1;
                            changed = true;
                            continue;
                        }
                        if is_logical_not_of(fiw[3], c, blocks, &def_map) {
                            blocks[bi].insts[ii][5] = fiw[4];
                            st.select_folded += 1;
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // 5. Exact bitwise / shift / logical identities.
            if op == OP_BITWISE_AND && o.len() == 4 {
                if is_all_ones_const(meta, o[3]) || o[2] == o[3] || is_zero_const(meta, o[2]) {
                    drop_to(o[2], &mut st.alg_folded);
                    continue;
                }
                if is_all_ones_const(meta, o[2]) || is_zero_const(meta, o[3]) {
                    drop_to(o[3], &mut st.alg_folded);
                    continue;
                }
                if let Some((x, m)) = combine_bitwise_const(o[2], o[3], OP_BITWISE_AND, blocks, meta, &def_map, true)
                    && let Some(cid) = meta.get_or_make_int_const(ty, m, bound, new_consts)
                {
                    blocks[bi].insts[ii] = vec![(5u32 << 16) | OP_BITWISE_AND, ty, res, x, cid];
                    st.alg_folded += 1;
                    changed = true;
                    continue;
                }
            }
            if op == OP_BITWISE_OR && o.len() == 4 {
                if is_zero_const(meta, o[3]) || o[2] == o[3] {
                    drop_to(o[2], &mut st.alg_folded);
                    continue;
                }
                if is_zero_const(meta, o[2]) {
                    drop_to(o[3], &mut st.alg_folded);
                    continue;
                }
                if let Some((x, m)) = combine_bitwise_const(o[2], o[3], OP_BITWISE_OR, blocks, meta, &def_map, false)
                    && let Some(cid) = meta.get_or_make_int_const(ty, m, bound, new_consts)
                {
                    blocks[bi].insts[ii] = vec![(5u32 << 16) | OP_BITWISE_OR, ty, res, x, cid];
                    st.alg_folded += 1;
                    changed = true;
                    continue;
                }
            }
            if op == OP_BITWISE_XOR && o.len() == 4 && o[2] == o[3]
                && let Some(zid) = meta.get_or_make_int_const(ty, 0, bound, new_consts)
            {
                drop_to(zid, &mut st.alg_folded);
                continue;
            }
            if matches!(op, OP_SHL | OP_SHR_L)
                && o.len() == 4
                && let Some(&(_, s2)) = meta.const_u64.get(&o[3])
                && let Some(&bits) = meta.int_width.get(&ty)
                && let Some(&(sbi, sii)) = def_map.get(&o[2])
            {
                let siw = &blocks[sbi].insts[sii];
                if (siw[0] & 0xffff) == op
                    && siw.len() == 5
                    && siw[1] == ty
                    && let Some(&(_, s1)) = meta.const_u64.get(&siw[4])
                    && s1 + s2 < u64::from(bits)
                    && let Some(cid) = meta.get_or_make_int_const(ty, s1 + s2, bound, new_consts)
                {
                    blocks[bi].insts[ii] = vec![(5u32 << 16) | op, ty, res, siw[3], cid];
                    st.alg_folded += 1;
                    changed = true;
                    continue;
                }
            }
            if op == OP_LOGICAL_NOT && o.len() == 3
                && let Some(&(sbi, sii)) = def_map.get(&o[2])
            {
                let siw = &blocks[sbi].insts[sii];
                if (siw[0] & 0xffff) == OP_LOGICAL_NOT && siw.len() == 4 {
                    drop_to(siw[3], &mut st.alg_folded);
                    continue;
                }
            }
            if matches!(op, OP_LOGICAL_AND | OP_LOGICAL_OR) && o.len() == 4 && o[2] == o[3] {
                drop_to(o[2], &mut st.alg_folded);
                continue;
            }
            // 6. FAbs(FAbs(x)) -> FAbs(x), and FOrdLessThan(FAbs(nonneg_or_nan), c>0) drop FAbs.
            if op == OP_EXT_INST && o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_FABS
                && let Some(&(sbi, sii)) = def_map.get(&o[4])
            {
                let siw = &blocks[sbi].insts[sii];
                if (siw[0] & 0xffff) == OP_EXT_INST
                    && siw.len() == 6
                    && siw[3] == meta.glsl_id
                    && siw[4] == GLSL_FABS
                {
                    drop_to(o[4], &mut st.fabs_dropped);
                    continue;
                }
            }
            if op == OP_FORD_LT
                && o.len() == 4
                && let Some(&cbits) = meta.const_f32.get(&o[3])
                && f32::from_bits(cbits).is_finite()
                && f32::from_bits(cbits) > 0.0
                && let Some(&(fbi, fii)) = def_map.get(&o[2])
            {
                let fiw = &blocks[fbi].insts[fii];
                if (fiw[0] & 0xffff) == OP_EXT_INST
                    && fiw.len() == 6
                    && fiw[3] == meta.glsl_id
                    && fiw[4] == GLSL_FABS
                    && is_nonneg_or_nan(fiw[5], blocks, meta, &def_map)
                {
                    blocks[bi].insts[ii][3] = fiw[5];
                    st.fabs_dropped += 1;
                    changed = true;
                }
            }
        }
    }

    rewrite_all(blocks, &alias);
    apply_remove(blocks, &remove);
    changed
}
