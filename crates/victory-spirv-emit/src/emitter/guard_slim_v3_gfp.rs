//! Greatest-fixpoint non-negativity propagation (`[0, i32::MAX]`) and signed lower-bound
//! proofs for `VICTORY_GUARD_SLIM_V3`.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::guard_spv::{
    GLSL_SMAX, GLSL_UMIN, Inst, ModMeta, OP_BITCAST, OP_COPY_OBJECT, OP_EXT_INST, OP_ISUB,
    OP_SELECT, build_cfg, def_id, ops_of,
};

const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_CONSTANT: u32 = Op::Constant as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const MAX_GFP_ITERS: usize = 12;

#[inline]
pub(super) fn is_word(meta: &ModMeta, ty: u32) -> bool {
    ty == meta.u32_ty || ty == meta.i32_ty
}

#[inline]
pub(super) fn c32_of(meta: &ModMeta, id: u32) -> Option<u32> {
    meta.const_u32
        .get(&id)
        .or_else(|| meta.const_i32_bits.get(&id))
        .copied()
}

/// Computes the greatest-fixpoint set of `u32`/`i32` SSA values provably in `[0, i32::MAX]`.
/// Propagates soundly through `SMax`, `UMin`, `BitwiseAnd`, `ShiftRightLogical`, `Select`,
/// `Bitcast`/`CopyObject` (word-to-word only), `OpPhi`, and `OpCompositeExtract` from
/// `OpConstantNull`, `OpConstantComposite`, `OpCompositeConstruct`, or single-level `OpPhi`
/// of those three.
pub(super) fn compute_nonneg_set(
    w: &[u32],
    insts: &[Inst],
    meta: &ModMeta,
    fns: &[(usize, usize)],
) -> HashSet<u32> {
    let mut defs: HashMap<u32, Inst> = HashMap::new();
    let mut const_nulls: HashSet<u32> = HashSet::new();
    let mut const_composites: HashMap<u32, &[u32]> = HashMap::new();
    let mut nn: HashSet<u32> = HashSet::new();

    for &ins in &insts[..meta.first_fn_inst] {
        let o = ops_of(w, ins);
        match ins.op {
            OP_CONSTANT if o.len() == 3 && is_word(meta, o[0]) => {
                if o[2] <= i32::MAX as u32 {
                    nn.insert(o[1]);
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                const_nulls.insert(o[1]);
                if is_word(meta, o[0]) {
                    nn.insert(o[1]);
                }
            }
            OP_CONSTANT_COMPOSITE if o.len() >= 2 => {
                const_composites.insert(o[1], &o[2..]);
            }
            _ => {}
        }
    }

    let mut cands: Vec<u32> = Vec::new();
    for &(fs, fe) in fns {
        let Some(cfg) = build_cfg(w, insts, fs, fe) else {
            continue;
        };
        for (bi, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for &ins in &insts[bs + 1..be] {
                let Some(id) = def_id(w, ins) else {
                    continue;
                };
                defs.insert(id, ins);
                let o = ops_of(w, ins);
                if o.is_empty() || !is_word(meta, o[0]) {
                    continue;
                }
                if matches!(
                    ins.op,
                    OP_EXT_INST
                        | OP_AND
                        | OP_SHR_L
                        | OP_SELECT
                        | OP_BITCAST
                        | OP_COPY_OBJECT
                        | OP_PHI
                        | OP_COMPOSITE_EXTRACT
                ) {
                    nn.insert(id);
                    cands.push(id);
                }
            }
        }
    }

    let elem_nonneg = |src: u32, idx: usize, nn: &HashSet<u32>| -> bool {
        if const_nulls.contains(&src) {
            return true;
        }
        if let Some(elems) = const_composites.get(&src) {
            return elems.get(idx).is_some_and(|e| nn.contains(e));
        }
        if let Some(&def) = defs.get(&src)
            && def.op == OP_COMPOSITE_CONSTRUCT
        {
            let elems = &ops_of(w, def)[2..];
            return elems.get(idx).is_some_and(|e| nn.contains(e));
        }
        false
    };

    for _ in 0..MAX_GFP_ITERS {
        let mut changed = false;
        for &id in &cands {
            if !nn.contains(&id) {
                continue;
            }
            let ins = defs[&id];
            let o = ops_of(w, ins);
            let ok = match (ins.op, o) {
                (OP_EXT_INST, &[_, _, set, GLSL_SMAX | GLSL_UMIN, a, b])
                    if set == meta.glsl_id =>
                {
                    nn.contains(&a) || nn.contains(&b)
                }
                (OP_AND, &[_, _, a, b]) => nn.contains(&a) || nn.contains(&b),
                (OP_SHR_L, &[_, _, _, sh]) => {
                    c32_of(meta, sh).is_some_and(|s| (1..=31).contains(&s))
                }
                (OP_SELECT, &[_, _, _, a, b]) => nn.contains(&a) && nn.contains(&b),
                (OP_BITCAST | OP_COPY_OBJECT, &[_, _, x]) => {
                    if let Some(&xd) = defs.get(&x) {
                        let xo = ops_of(w, xd);
                        !xo.is_empty() && is_word(meta, xo[0]) && nn.contains(&x)
                    } else {
                        nn.contains(&x)
                    }
                }
                (OP_PHI, _) if o.len() >= 4 && (o.len() - 2) % 2 == 0 => o[2..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|pair| nn.contains(&pair[0])),
                (OP_COMPOSITE_EXTRACT, &[_, _, src, idx]) => {
                    let i = idx as usize;
                    if elem_nonneg(src, i, &nn) {
                        true
                    } else if let Some(&sd) = defs.get(&src)
                        && sd.op == OP_PHI
                    {
                        let so = ops_of(w, sd);
                        so.len() >= 4
                            && (so.len() - 2) % 2 == 0
                            && so[2..]
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .all(|pair| elem_nonneg(pair[0], i, &nn))
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if !ok {
                nn.remove(&id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    nn
}

/// Proves that `id` (as signed `i32`) is `>= i32::MIN + margin` (`margin >= 0`).
pub(super) fn provably_above_min(
    w: &[u32],
    meta: &ModMeta,
    defs: &HashMap<u32, Inst>,
    nn: &HashSet<u32>,
    id: u32,
    margin: i64,
    depth: u32,
) -> bool {
    if margin <= 0 {
        return true;
    }
    if nn.contains(&id) {
        return 0i64 >= i64::from(i32::MIN) + margin;
    }
    if depth >= 6 {
        return false;
    }
    let Some(&ins) = defs.get(&id) else {
        return false;
    };
    let o = ops_of(w, ins);
    match (ins.op, o) {
        (OP_EXT_INST, &[_, _, set, GLSL_SMAX, a, b]) if set == meta.glsl_id => {
            c32_of(meta, b) == Some(0) || c32_of(meta, a) == Some(0)
        }
        (OP_EXT_INST, &[_, _, set, GLSL_UMIN, a, b]) if set == meta.glsl_id => {
            c32_of(meta, a).is_some_and(|v| v <= i32::MAX as u32)
                || c32_of(meta, b).is_some_and(|v| v <= i32::MAX as u32)
        }
        (OP_SELECT, &[_, _, _, a, b]) => {
            provably_above_min(w, meta, defs, nn, a, margin, depth + 1)
                && provably_above_min(w, meta, defs, nn, b, margin, depth + 1)
        }
        (OP_AND, &[_, _, a, b]) => c32_of(meta, b)
            .or_else(|| c32_of(meta, a))
            .is_some_and(|m| m <= i32::MAX as u32),
        (OP_ISUB, &[_, _, a, b]) => {
            let max_b = if let Some(v) = c32_of(meta, b) {
                i64::from(v)
            } else if let Some(&bd) = defs.get(&b)
                && bd.op == OP_AND
            {
                let bo = ops_of(w, bd);
                if bo.len() == 4
                    && let Some(mask) = c32_of(meta, bo[3]).or_else(|| c32_of(meta, bo[2]))
                {
                    i64::from(mask)
                } else {
                    return false;
                }
            } else {
                return false;
            };
            if max_b > i64::from(i32::MAX) || -max_b < i64::from(i32::MIN) + margin {
                return false;
            }
            nn.contains(&a)
        }
        _ => false,
    }
}
