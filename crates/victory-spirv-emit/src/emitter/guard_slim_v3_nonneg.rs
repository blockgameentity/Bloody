//! `SMax` simplification, `OpUGreaterThanEqual(OpSelect(cond, reach, 0), k)` decomposition
//! with dominating CSE, and nested `OpSelect` collapse for `VICTORY_GUARD_SLIM_V3`.

use std::collections::HashMap;

use victory_spirv::ops::Op;

use super::guard_slim_v3_gfp::{c32_of, compute_nonneg_set, is_word, provably_above_min};
use super::guard_spv::{
    GLSL_SMAX, Inst, ModMeta, OP_COPY_OBJECT, OP_EXT_INST, OP_FUNCTION, OP_ISUB, OP_LABEL,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_UGT_EQ, OP_ULE, OP_ULT, build_cfg, def_id,
    encode, find_functions, ops_of, rewrite_values, scan_meta, to_bytes, to_words,
};

const OP_UGT: u32 = Op::UGreaterThan as u32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NonnegStats {
    pub(super) smax_nonneg_folded: usize,
    pub(super) smax_chain_folded: usize,
    pub(super) sel_cmp_split: usize,
    pub(super) sel_cmp_cse: usize,
    pub(super) nested_sel_folded: usize,
}

impl NonnegStats {
    pub(super) fn total(self) -> usize {
        self.smax_nonneg_folded
            + self.smax_chain_folded
            + self.sel_cmp_split
            + self.sel_cmp_cse
            + self.nested_sel_folded
    }
}

/// Checks if `(op, a, b)` is a constant comparison against a `Select(cond, reach, 0)` that
/// is strictly equivalent to `cond && (reach <op> k)`.
fn match_sel_const_cmp(
    meta: &ModMeta,
    defs: &HashMap<u32, Inst>,
    w: &[u32],
    op: u32,
    a: u32,
    b: u32,
) -> Option<(u32, u32, u32)> {
    let is_zero_sel = |id: u32| -> bool {
        let Some(&ins) = defs.get(&id) else {
            return false;
        };
        if ins.op != OP_SELECT {
            return false;
        }
        let o = ops_of(w, ins);
        o.len() == 5 && is_word(meta, o[0]) && c32_of(meta, o[4]) == Some(0)
    };
    match op {
        OP_UGT_EQ if c32_of(meta, b).is_some_and(|k| k > 0) && is_zero_sel(a) => {
            Some((a, OP_UGT_EQ, b))
        }
        OP_UGT if c32_of(meta, b).is_some() && is_zero_sel(a) => Some((a, OP_UGT, b)),
        OP_ULE if c32_of(meta, a).is_some_and(|k| k > 0) && is_zero_sel(b) => {
            Some((b, OP_UGT_EQ, a))
        }
        OP_ULT if c32_of(meta, a).is_some() && is_zero_sel(b) => Some((b, OP_UGT, a)),
        _ => None,
    }
}

#[inline]
fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let mut steps = 0;
    while let Some(&n) = alias.get(&id) {
        if n == id || steps >= 1024 {
            break;
        }
        id = n;
        steps += 1;
    }
    id
}

/// Runs only GFP non-negativity `SMax` folding and nested `OpSelect` collapse.
pub(super) fn run_smax_and_nested(bytes: &[u8]) -> Option<(Vec<u8>, NonnegStats)> {
    run_mode(bytes, true, false)
}

/// Runs only `OpUGreaterThanEqual(OpSelect(c, r, 0), k)` decomposition with dominating CSE.
pub(super) fn run_sel_cmp_split(bytes: &[u8]) -> Option<(Vec<u8>, NonnegStats)> {
    run_mode(bytes, false, true)
}

fn run_mode(bytes: &[u8], do_smax_nested: bool, do_sel_split: bool) -> Option<(Vec<u8>, NonnegStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.u32_ty == 0 {
        return None;
    }
    let fns = find_functions(&insts);
    let nn = if do_smax_nested {
        compute_nonneg_set(&w, &insts, &meta, &fns)
    } else {
        Default::default()
    };

    let mut defs: HashMap<u32, Inst> = HashMap::new();
    let mut all_uses_const_cmp: HashMap<u32, bool> = HashMap::new();
    for &ins in &insts[meta.first_fn_inst..] {
        if let Some(id) = def_id(&w, ins) {
            defs.insert(id, ins);
        }
    }
    if do_sel_split {
        for &ins in &insts[meta.first_fn_inst..] {
            if matches!(ins.op, OP_FUNCTION | OP_LABEL) {
                continue;
            }
            let o = ops_of(&w, ins);
            let cmp_sel = if matches!(ins.op, OP_UGT_EQ | OP_UGT | OP_ULE | OP_ULT) && o.len() == 4
            {
                match_sel_const_cmp(&meta, &defs, &w, ins.op, o[2], o[3]).map(|x| x.0)
            } else {
                None
            };
            let mut ops = o.to_vec();
            let _ = rewrite_values(ins.op, &mut ops, |id| {
                if cmp_sel != Some(id) {
                    all_uses_const_cmp.insert(id, false);
                } else {
                    all_uses_const_cmp.entry(id).or_insert(true);
                }
                id
            });
        }
    }

    let mut repl: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut bound = w[3];
    let mut stats = NonnegStats::default();

    for &(fs, fe) in &fns {
        let Some(cfg) = build_cfg(&w, &insts, fs, fe) else {
            continue;
        };
        let mut and_seen: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut or_seen: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut cmp_seen: HashMap<(u32, u32, u32), Vec<u32>> = HashMap::new();
        type Undo = (Vec<(u32, u32)>, Vec<(u32, u32)>, Vec<(u32, u32, u32)>);
        let mut stack: Vec<(usize, Option<Undo>)> = vec![(0, None)];

        while let Some((bi, exit)) = stack.pop() {
            if let Some((ua, uo, uc)) = exit {
                for k in ua.into_iter().rev() {
                    if let Some(v) = and_seen.get_mut(&k) {
                        v.pop();
                    }
                }
                for k in uo.into_iter().rev() {
                    if let Some(v) = or_seen.get_mut(&k) {
                        v.pop();
                    }
                }
                for k in uc.into_iter().rev() {
                    if let Some(v) = cmp_seen.get_mut(&k) {
                        v.pop();
                    }
                }
                continue;
            }
            let (mut ua, mut uo, mut uc) = (Vec::new(), Vec::new(), Vec::new());
            let (_, bs, be) = cfg.blocks[bi];
            for (at, &ins) in insts.iter().enumerate().take(be).skip(bs + 1) {
                let o = ops_of(&w, ins);
                let Some(res) = def_id(&w, ins) else {
                    continue;
                };
                if meta.decorated.contains(&res) {
                    continue;
                }
                match (ins.op, o) {
                    (OP_LOGICAL_AND, &[ty, id, a, b]) if do_smax_nested && ty == meta.bool_ty => {
                        let (ra, rb) = (resolve(&alias, a), resolve(&alias, b));
                        let key = (ra.min(rb), ra.max(rb));
                        and_seen.entry(key).or_default().push(id);
                        ua.push(key);
                    }
                    (OP_LOGICAL_OR, &[ty, id, a, b]) if do_smax_nested && ty == meta.bool_ty => {
                        let (ra, rb) = (resolve(&alias, a), resolve(&alias, b));
                        let key = (ra.min(rb), ra.max(rb));
                        or_seen.entry(key).or_default().push(id);
                        uo.push(key);
                    }
                    (op @ (OP_UGT_EQ | OP_UGT | OP_ULE | OP_ULT), &[ty, id, a, b])
                        if do_sel_split && ty == meta.bool_ty =>
                    {
                        if let Some((sel_id, norm_op, k_id)) =
                            match_sel_const_cmp(&meta, &defs, &w, op, a, b)
                            && !meta.decorated.contains(&sel_id)
                            && all_uses_const_cmp.get(&sel_id).copied().unwrap_or(false)
                            && let Some(&sel_ins) = defs.get(&sel_id)
                        {
                            let so = ops_of(&w, sel_ins);
                            let cond = resolve(&alias, so[2]);
                            let reach = resolve(&alias, so[3]);
                            let rk = resolve(&alias, k_id);
                            let key = (norm_op, reach, rk);
                            if let Some(&prev_cmp) = cmp_seen.get(&key).and_then(|v| v.last()) {
                                repl.insert(at, encode(OP_LOGICAL_AND, &[ty, id, cond, prev_cmp]));
                                stats.sel_cmp_cse += 1;
                            } else {
                                let new_cmp = bound;
                                bound += 1;
                                let mut seq = encode(norm_op, &[meta.bool_ty, new_cmp, reach, rk]);
                                seq.extend(encode(OP_LOGICAL_AND, &[ty, id, cond, new_cmp]));
                                repl.insert(at, seq);
                                cmp_seen.entry(key).or_default().push(new_cmp);
                                uc.push(key);
                            }
                            stats.sel_cmp_split += 1;
                        } else if matches!(op, OP_UGT_EQ | OP_UGT) && c32_of(&meta, b).is_some() {
                            let key = (op, resolve(&alias, a), resolve(&alias, b));
                            cmp_seen.entry(key).or_default().push(id);
                            uc.push(key);
                        } else if matches!(op, OP_ULE | OP_ULT) && c32_of(&meta, a).is_some() {
                            let norm = if op == OP_ULE { OP_UGT_EQ } else { OP_UGT };
                            let key = (norm, resolve(&alias, b), resolve(&alias, a));
                            cmp_seen.entry(key).or_default().push(id);
                            uc.push(key);
                        }
                    }
                    (OP_EXT_INST, &[ty, id, set, GLSL_SMAX, a, b])
                        if do_smax_nested && set == meta.glsl_id && is_word(&meta, ty) =>
                    {
                        let inner = if c32_of(&meta, b) == Some(0) {
                            Some((a, b))
                        } else if c32_of(&meta, a) == Some(0) {
                            Some((b, a))
                        } else {
                            None
                        };
                        if let Some((x, zero_id)) = inner {
                            if nn.contains(&x) {
                                let rx = resolve(&alias, x);
                                alias.insert(id, rx);
                                repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, rx]));
                                stats.smax_nonneg_folded += 1;
                            } else if let Some(&xd) = defs.get(&x)
                                && xd.op == OP_ISUB
                                && let &[_, _, lhs, rhs] = ops_of(&w, xd)
                                && let Some(c) =
                                    c32_of(&meta, rhs).filter(|&v| v > 0 && v < i32::MAX as u32)
                                && let Some(&ld) = defs.get(&lhs)
                                && ld.op == OP_EXT_INST
                                && let &[_, _, s2, GLSL_SMAX, y, z] = ops_of(&w, ld)
                                && s2 == meta.glsl_id
                                && (c32_of(&meta, z) == Some(0) || c32_of(&meta, y) == Some(0))
                            {
                                let real_y = if c32_of(&meta, z) == Some(0) { y } else { z };
                                if provably_above_min(&w, &meta, &defs, &nn, real_y, i64::from(c), 0)
                                {
                                    let ry = resolve(&alias, real_y);
                                    let rr = resolve(&alias, rhs);
                                    let rz = resolve(&alias, zero_id);
                                    let sub_id = bound;
                                    bound += 1;
                                    let mut seq = encode(OP_ISUB, &[ty, sub_id, ry, rr]);
                                    seq.extend(encode(
                                        OP_EXT_INST,
                                        &[ty, id, set, GLSL_SMAX, sub_id, rz],
                                    ));
                                    repl.insert(at, seq);
                                    stats.smax_chain_folded += 1;
                                }
                            }
                        }
                    }
                    (OP_SELECT, &[ty, id, c1, t, f]) if do_smax_nested => {
                        let (rc1, rt, rf) = (
                            resolve(&alias, c1),
                            resolve(&alias, t),
                            resolve(&alias, f),
                        );
                        if rt == rf {
                            alias.insert(id, rt);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, rt]));
                            stats.nested_sel_folded += 1;
                            continue;
                        }
                        if let Some(&ti) = defs.get(&t)
                            && ti.op == OP_SELECT
                            && let &[_, _, c2, a, b] = ops_of(&w, ti)
                        {
                            let (rc2, ra, rb) = (
                                resolve(&alias, c2),
                                resolve(&alias, a),
                                resolve(&alias, b),
                            );
                            if rc1 == rc2 {
                                repl.insert(at, encode(OP_SELECT, &[ty, id, rc1, ra, rf]));
                                stats.nested_sel_folded += 1;
                                continue;
                            }
                            if rb == rf
                                && let Some(&and_id) = and_seen
                                    .get(&(rc1.min(rc2), rc1.max(rc2)))
                                    .and_then(|v| v.last())
                            {
                                repl.insert(at, encode(OP_SELECT, &[ty, id, and_id, ra, rf]));
                                stats.nested_sel_folded += 1;
                                continue;
                            }
                        }
                        if let Some(&fi) = defs.get(&f)
                            && fi.op == OP_SELECT
                            && let &[_, _, c2, a, b] = ops_of(&w, fi)
                        {
                            let (rc2, ra, rb) = (
                                resolve(&alias, c2),
                                resolve(&alias, a),
                                resolve(&alias, b),
                            );
                            if rc1 == rc2 {
                                repl.insert(at, encode(OP_SELECT, &[ty, id, rc1, rt, rb]));
                                stats.nested_sel_folded += 1;
                                continue;
                            }
                            if ra == rt
                                && let Some(&or_id) = or_seen
                                    .get(&(rc1.min(rc2), rc1.max(rc2)))
                                    .and_then(|v| v.last())
                            {
                                repl.insert(at, encode(OP_SELECT, &[ty, id, or_id, rt, rb]));
                                stats.nested_sel_folded += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            stack.push((bi, Some((ua, uo, uc))));
            for &ch in &cfg.children[bi] {
                stack.push((ch, None));
            }
        }
    }

    if stats.total() == 0 {
        return None;
    }
    let first = insts[meta.first_fn_inst].at;
    let mut out = Vec::with_capacity(w.len() + repl.len() * 8);
    out.extend_from_slice(&w[..first]);
    out[3] = bound;
    for (at, &ins) in insts.iter().enumerate().skip(meta.first_fn_inst) {
        if let Some(new) = repl.get(&at) {
            out.extend_from_slice(new);
        } else {
            out.extend_from_slice(&w[ins.at..ins.at + ins.len]);
        }
    }
    let (_, new_insts) = to_words(&to_bytes(&out))?;
    let mut in_fn = false;
    for ins in new_insts {
        if ins.op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if !in_fn || ins.op == OP_LABEL {
            continue;
        }
        rewrite_values(ins.op, &mut out[ins.at + 1..ins.at + ins.len], |id| {
            resolve(&alias, id)
        })
        .then_some(())?;
    }
    Some((to_bytes(&out), stats))
}
