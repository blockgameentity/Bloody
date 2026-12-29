//! Interprocedural/intraprocedural signed non-negative analysis and
//! `ULessThan(idx, SMax(Select(cond, v, 0) - k, 0))` rewrite for
//! [`super::mesh_gbuf_4k_slim`].

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::{Inst, ops_of};
use super::{
    Block, Cfg, GLSL_SCLAMP, GLSL_SMAX, GLSL_SMIN, GLSL_UCLAMP, GLSL_UMAX, GLSL_UMIN, ModMeta,
    OP_BITCAST, OP_BITWISE_AND, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_COPY_OBJECT,
    OP_EXT_INST, OP_FUNCTION_CALL, OP_ISUB, OP_LOGICAL_AND, OP_PHI, OP_RETURN_VALUE, OP_SELECT,
    OP_SHR_L, OP_UCONVERT, OP_ULT, Stats, def_id_w,
};

#[inline]
pub(super) fn sign_bit_of(bits: u32) -> u64 {
    if bits >= 64 { 1u64 << 63 } else { 1u64 << (bits - 1) }
}

#[inline]
pub(super) fn width_mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

#[inline]
pub(super) fn is_nonneg_const(meta: &ModMeta, id: u32) -> bool {
    let Some(&(ty, raw)) = meta.const_u64.get(&id) else { return false };
    let Some(&bits) = meta.int_width.get(&ty) else { return false };
    (raw & width_mask(bits)) < sign_bit_of(bits)
}

#[inline]
pub(super) fn is_zero_const(meta: &ModMeta, id: u32) -> bool {
    meta.const_u64.get(&id).is_some_and(|&(ty, raw)| {
        meta.int_width.get(&ty).is_some_and(|&bits| (raw & width_mask(bits)) == 0)
    })
}

#[inline]
pub(super) fn is_nonneg_val(id: u32, meta: &ModMeta, nonneg: &HashSet<u32>) -> bool {
    nonneg.contains(&id) || is_nonneg_const(meta, id)
}

#[inline]
pub(super) fn match_smax_zero(a: u32, b: u32, meta: &ModMeta) -> Option<(u32, u32)> {
    if is_zero_const(meta, b) {
        Some((a, b))
    } else if is_zero_const(meta, a) {
        Some((b, a))
    } else {
        None
    }
}

#[inline]
fn def_id_inst(inst: Inst, o: &[u32]) -> Option<u32> {
    let idx = victory_spirv::opt::defined_id_index(inst.op as u16)??;
    o.get(idx).copied()
}

/// Computes which functions always return a signed non-negative scalar integer
/// or a struct whose specific field index `f` is always signed non-negative
/// (including `OpPhi` merges of `OpCompositeConstruct` values).
pub(super) fn compute_nonneg_summaries(
    w: &[u32],
    insts: &[Inst],
    funcs: &[(usize, usize)],
    meta: &mut ModMeta,
) {
    let fn_ids: Vec<u32> = funcs
        .iter()
        .filter_map(|&(fs, _)| {
            let o = ops_of(w, insts[fs]);
            (o.len() >= 2).then_some(o[1])
        })
        .collect();
    if fn_ids.is_empty() {
        return;
    }
    for _ in 0..4 {
        let mut changed = false;
        for (&(fs, fe), &fid) in funcs.iter().zip(fn_ids.iter()) {
            let slice = &insts[fs..=fe];
            let mut nonneg: HashSet<u32> = HashSet::new();
            let mut def_ty: HashMap<u32, u32> = HashMap::new();
            let mut call_of: HashMap<u32, u32> = HashMap::new();
            let mut comps: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut struct_phis: Vec<(u32, Vec<u32>)> = Vec::new();
            let mut returns: Vec<u32> = Vec::new();
            for &inst in slice {
                let o = ops_of(w, inst);
                if let Some(id) = def_id_inst(inst, o)
                    && !o.is_empty()
                {
                    def_ty.insert(id, o[0]);
                    if inst.op == OP_FUNCTION_CALL && o.len() >= 3 {
                        call_of.insert(id, o[2]);
                        if meta.nonneg_scalar_ret.contains(&o[2]) {
                            nonneg.insert(id);
                        }
                    }
                }
                match inst.op {
                    OP_COMPOSITE_CONSTRUCT if o.len() >= 3 => {
                        comps.insert(o[1], o[2..].to_vec());
                    }
                    OP_PHI if o.len() >= 4 && (o.len() - 2) % 2 == 0 => {
                        let vals: Vec<u32> =
                            o[2..].as_chunks::<2>().0.iter().map(|&[v, _]| v).collect();
                        struct_phis.push((o[1], vals));
                    }
                    OP_RETURN_VALUE if !o.is_empty() => returns.push(o[0]),
                    _ => {}
                }
            }
            if returns.is_empty() {
                continue;
            }
            for &inst in slice {
                let o = ops_of(w, inst);
                if inst.op == OP_COMPOSITE_EXTRACT
                    && o.len() == 4
                    && let Some(&callee) = call_of.get(&o[2])
                    && meta.nonneg_field_ret.get(&callee).is_some_and(|fs| fs.contains(&o[3]))
                {
                    nonneg.insert(o[1]);
                }
            }
            let get_ty = |id: u32| -> Option<u32> {
                meta.const_u64.get(&id).map(|&(t, _)| t).or_else(|| def_ty.get(&id).copied())
            };
            let defs: Vec<(u32, &[u32])> = slice.iter().map(|&i| (i.op, ops_of(w, i))).collect();
            for _ in 0..8 {
                let before = nonneg.len();
                for &(op, o) in &defs {
                    if let Some(res) = step_nonneg(op, o, meta, &nonneg, &get_ty) {
                        nonneg.insert(res);
                    }
                }
                if nonneg.len() == before {
                    break;
                }
            }
            if returns.iter().all(|&r| is_nonneg_val(r, meta, &nonneg))
                && meta.nonneg_scalar_ret.insert(fid)
            {
                changed = true;
            }
            let mut field_nn: HashMap<u32, HashSet<u32>> = HashMap::new();
            for (&cid, elems) in &comps {
                let fs: HashSet<u32> = elems
                    .iter()
                    .enumerate()
                    .filter(|(_, elem)| is_nonneg_val(**elem, meta, &nonneg))
                    .map(|(f, _)| f as u32)
                    .collect();
                if !fs.is_empty() {
                    field_nn.insert(cid, fs);
                }
            }
            for _ in 0..4 {
                let mut grew = false;
                for (pid, vals) in &struct_phis {
                    let Some(first) = field_nn.get(&vals[0]) else { continue };
                    let common: HashSet<u32> = first
                        .iter()
                        .copied()
                        .filter(|f| {
                            vals[1..]
                                .iter()
                                .all(|v| field_nn.get(v).is_some_and(|s| s.contains(f)))
                        })
                        .collect();
                    if !common.is_empty() {
                        let entry = field_nn.entry(*pid).or_default();
                        let b = entry.len();
                        entry.extend(common);
                        grew |= entry.len() > b;
                    }
                }
                if !grew {
                    break;
                }
            }
            if let Some(first_fs) = field_nn.get(&returns[0]) {
                let common: HashSet<u32> = first_fs
                    .iter()
                    .copied()
                    .filter(|f| {
                        returns[1..]
                            .iter()
                            .all(|r| field_nn.get(r).is_some_and(|s| s.contains(f)))
                    })
                    .collect();
                for f in common {
                    if meta.nonneg_field_ret.entry(fid).or_default().insert(f) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

pub(super) fn step_nonneg(
    op: u32,
    o: &[u32],
    meta: &ModMeta,
    nonneg: &HashSet<u32>,
    get_ty: &impl Fn(u32) -> Option<u32>,
) -> Option<u32> {
    let nn = |id: u32| is_nonneg_val(id, meta, nonneg);
    match op {
        OP_COPY_OBJECT if o.len() == 3 && nn(o[2]) => Some(o[1]),
        OP_BITCAST if o.len() == 3 && meta.int_width.contains_key(&o[0]) => {
            let st = get_ty(o[2])?;
            (meta.int_width.get(&st) == meta.int_width.get(&o[0]) && nn(o[2])).then_some(o[1])
        }
        OP_UCONVERT if o.len() == 3 => {
            let dw = *meta.int_width.get(&o[0])?;
            let sw = *meta.int_width.get(&get_ty(o[2])?)?;
            (sw < dw || (sw == dw && nn(o[2]))).then_some(o[1])
        }
        OP_EXT_INST if o.len() >= 6 && o[2] == meta.glsl_id => match o[3] {
            GLSL_SMAX | GLSL_UMIN if o.len() == 6 && (nn(o[4]) || nn(o[5])) => Some(o[1]),
            GLSL_SMIN | GLSL_UMAX if o.len() == 6 && nn(o[4]) && nn(o[5]) => Some(o[1]),
            GLSL_SCLAMP if o.len() == 7 && nn(o[5]) => Some(o[1]),
            GLSL_UCLAMP if o.len() == 7 && nn(o[6]) => Some(o[1]),
            _ => None,
        },
        OP_SHR_L if o.len() == 4 => {
            let bits = *meta.int_width.get(&o[0])?;
            let &(_, sh) = meta.const_u64.get(&o[3])?;
            (sh >= 1 && sh < u64::from(bits)).then_some(o[1])
        }
        OP_BITWISE_AND if o.len() == 4 && (nn(o[2]) || nn(o[3])) => Some(o[1]),
        OP_SELECT if o.len() == 5 && nn(o[3]) && nn(o[4]) => Some(o[1]),
        OP_PHI if o.len() >= 4 && (o.len() - 2) % 2 == 0 => {
            o[2..].as_chunks::<2>().0.iter().all(|&[v, _]| nn(v)).then_some(o[1])
        }
        _ => None,
    }
}

/// Rewrites `ULessThan(idx, SMax(Select(cond, v, 0) - k, 0))` to
/// `LogicalAnd(cond, ULessThan(idx, dom_b))` when `dom_b = SMax(v - k, 0)` dominates.
pub(super) fn run_sel_sub_smax(
    blocks: &mut [Block],
    cfg: &Cfg,
    meta: &ModMeta,
    bound: &mut u32,
    st: &mut Stats,
) -> bool {
    let mut def_map: HashMap<u32, (usize, usize)> = HashMap::new();
    let mut smax_sub_map: HashMap<(u32, u64), Vec<(usize, u32)>> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            if let Some(id) = def_id_w(iw) {
                def_map.insert(id, (bi, ii));
            }
        }
    }
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_EXT_INST
                && o.len() == 6
                && o[2] == meta.glsl_id
                && o[3] == GLSL_SMAX
                && let Some((a, _)) = match_smax_zero(o[4], o[5], meta)
                && let Some(&(sbi, sii)) = def_map.get(&a)
            {
                let siw = &blocks[sbi].insts[sii];
                if (siw[0] & 0xffff) == OP_ISUB
                    && siw.len() == 5
                    && let Some(&(kt, k)) = meta.const_u64.get(&siw[4])
                    && let Some(&bits) = meta.int_width.get(&kt)
                {
                    smax_sub_map
                        .entry((siw[3], k & width_mask(bits)))
                        .or_default()
                        .push((bi, o[1]));
                }
            }
        }
    }
    let mut insertions: Vec<(usize, usize, Vec<u32>, Vec<u32>)> = Vec::new();
    for bi in 0..blocks.len() {
        if !cfg.reachable[bi] {
            continue;
        }
        for (ii, iw) in blocks[bi].insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_ULT
                && o.len() == 4
                && meta.dec_state.get(&o[1]).copied().unwrap_or(0) == 0
                && let Some((cond, dom_b)) =
                    match_sel_sub_smax(o[3], bi, blocks, cfg, meta, &def_map, &smax_sub_map)
                && let Some(&(cbi, _)) = def_map.get(&cond)
                && cfg.iv.contains(cbi, bi)
            {
                let cmp_id = *bound;
                *bound += 1;
                let cmp = vec![(5u32 << 16) | OP_ULT, o[0], cmp_id, o[2], dom_b];
                let and = vec![(5u32 << 16) | OP_LOGICAL_AND, o[0], o[1], cond, cmp_id];
                insertions.push((bi, ii, cmp, and));
            }
        }
    }
    if insertions.is_empty() {
        return false;
    }
    for (bi, ii, cmp, and) in insertions.into_iter().rev() {
        blocks[bi].insts[ii] = and;
        blocks[bi].insts.insert(ii, cmp);
        st.sel_sub_smax += 1;
    }
    true
}

fn match_sel_sub_smax(
    bound_id: u32,
    use_bi: usize,
    blocks: &[Block],
    cfg: &Cfg,
    meta: &ModMeta,
    def_map: &HashMap<u32, (usize, usize)>,
    smax_sub_map: &HashMap<(u32, u64), Vec<(usize, u32)>>,
) -> Option<(u32, u32)> {
    let &(bbi, bii) = def_map.get(&bound_id)?;
    let biw = &blocks[bbi].insts[bii];
    if (biw[0] & 0xffff) != OP_EXT_INST
        || biw.len() != 7
        || biw[3] != meta.glsl_id
        || biw[4] != GLSL_SMAX
    {
        return None;
    }
    let (sub_id, _) = match_smax_zero(biw[5], biw[6], meta)?;
    let &(sbi, sii) = def_map.get(&sub_id)?;
    let siw = &blocks[sbi].insts[sii];
    if (siw[0] & 0xffff) != OP_ISUB || siw.len() != 5 {
        return None;
    }
    let &(kt, k) = meta.const_u64.get(&siw[4])?;
    let bits = *meta.int_width.get(&kt)?;
    if (k & width_mask(bits)) >= sign_bit_of(bits) {
        return None;
    }
    let &(lbi, lii) = def_map.get(&siw[3])?;
    let liw = &blocks[lbi].insts[lii];
    if (liw[0] & 0xffff) != OP_SELECT || liw.len() != 6 || !is_zero_const(meta, liw[5]) {
        return None;
    }
    let (cond, v) = (liw[3], liw[4]);
    let cands = smax_sub_map.get(&(v, k & width_mask(bits)))?;
    let &(_, dom_b) =
        cands.iter().find(|&&(dbi, did)| did != bound_id && cfg.iv.contains(dbi, use_bi))?;
    Some((cond, dom_b))
}
