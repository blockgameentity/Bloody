//! Exact dynamic view-guard simplification and dominating pure-ALU CSE.
//!
//! Runs inside `guard_coalesce::run` under `VICTORY_GUARD_COALESCE`:
//! 1. **Dynamic view-guard simplification (`simplify_view_guards`)**: rewrites
//!    ```spirv
//!    %c2  = OpULessThanEqual %bool %off %eff
//!    %rem = OpISub %uint %eff %off
//!    %c3  = OpUGreaterThanEqual %bool %rem %uint_W   ; constant u32 W
//!    %ok  = OpLogicalAnd %bool %c2 %c3
//!    ```
//!    and the 6-instruction form where `%eff = OpSelect %uint (OpULessThan %bool %off %len) %reach %uint_0`
//!    into hoisted, offset-independent bounds:
//!    - `W == 0`: `%ok = OpULessThanEqual %bool %off %eff`
//!    - `W == 1` (4-inst): `%ok = OpULessThan %bool %off %eff`
//!    - `W >= 2`: `%r_lim = umax(%reach, W - 1) - (W - 1)` (cached at LCA of uses)
//!    - 6-inst (`W >= 1`): `%M = umin(%len, %r_lim)` (cached at LCA), `%ok = OpULessThan %bool %off %M`
//!    Exact for all `u32` `(off, len, reach)` including `0` and `u32::MAX` (no overflow/underflow).
//! 3. **Lane-condition chains ([`bool_chains`])**: `simplify_view_guards` also shares the
//!    nested `OpLogicalAnd`/`OpLogicalOr` chains the emitter rebuilds at every level.
//! 2. **Dominating pure-ALU CSE (`cse_pure_dom`)**: dominator-tree value numbering for pure,
//!    total, undecorated ops (`FAbs`, `FOrdLessThan`, `UMin`, `UMax`, `ULessThan`,
//!    `UGreaterThanEqual`, `ULessThanEqual`, `ISub`, `LogicalOr`, `LogicalAnd`), eliminating
//!    duplicate `flushed_zero` checks (`FAbs` + `OpFOrdLessThan`) and shared guard arithmetic.

use std::collections::{HashMap, HashSet};

mod bool_chains;

use victory_spirv::opt::{defined_id_index, rewrite_uses};

use super::guard_spv::{
    GLSL_FABS, GLSL_UMAX, GLSL_UMIN, Inst, ModMeta, OP_BITCAST, OP_COMPOSITE_EXTRACT,
    OP_COPY_OBJECT, OP_EXT_INST, OP_FNEGATE, OP_FORD_LT, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_OR,
    OP_SELECT, OP_SWITCH, OP_UGT_EQ, OP_ULE, OP_ULT, build_cfg, def_id, encode, find_functions,
    in_order, lca, merge_insert_pos, ops_of, scan_meta, to_bytes,
    to_words,
};

struct GuardMatch {
    ok_inst_idx: usize,
    ok_id: u32,
    bi: usize,
    off_id: u32,
    eff_id: u32,
    /// `Some(len_id, reach_id)` for the 6-inst form, `None` for the 4-inst form.
    fused: Option<(u32, u32)>,
    width: u32,
}

fn match_guard(
    ok_inst_idx: usize,
    bi: usize,
    inst: Inst,
    w: &[u32],
    def_inst: &HashMap<u32, (usize, Inst)>,
    meta: &ModMeta,
) -> Option<GuardMatch> {
    if inst.op != OP_LOGICAL_AND {
        return None;
    }
    let o = ops_of(w, inst);
    if o.len() != 4 || o[0] != meta.bool_ty || meta.decorated.contains(&o[1]) {
        return None;
    }
    let &(b0, i0) = def_inst.get(&o[2])?;
    let &(b1, i1) = def_inst.get(&o[3])?;
    let _ = (b0, b1);
    let (ule, uge) = if i0.op == OP_ULE && i1.op == OP_UGT_EQ {
        (i0, i1)
    } else if i1.op == OP_ULE && i0.op == OP_UGT_EQ {
        (i1, i0)
    } else {
        return None;
    };
    let ule_o = ops_of(w, ule);
    let uge_o = ops_of(w, uge);
    if ule_o.len() != 4 || uge_o.len() != 4 {
        return None;
    }
    let (off_id, eff_id) = (ule_o[2], ule_o[3]);
    let (rem_id, w_id) = (uge_o[2], uge_o[3]);
    let &width = meta.const_u32.get(&w_id)?;
    let &(_, sub_i) = def_inst.get(&rem_id)?;
    if sub_i.op != OP_ISUB {
        return None;
    }
    let sub_o = ops_of(w, sub_i);
    if sub_o.len() != 4 || sub_o[0] != meta.u32_ty || sub_o[2] != eff_id || sub_o[3] != off_id {
        return None;
    }
    // Try upgrading to the 6-inst form: eff = select(off < len, reach, 0).
    let fused = def_inst.get(&eff_id).and_then(|&(_, ei)| {
        if ei.op != OP_SELECT {
            return None;
        }
        let eo = ops_of(w, ei);
        if eo.len() != 5 || eo[0] != meta.u32_ty {
            return None;
        }
        if meta.const_u32.get(&eo[4]).copied() != Some(0) {
            return None;
        }
        let &(_, ci) = def_inst.get(&eo[2])?;
        if ci.op != OP_ULT {
            return None;
        }
        let co = ops_of(w, ci);
        if co.len() == 4 && co[2] == off_id {
            Some((co[3], eo[3]))
        } else {
            None
        }
    });
    Some(GuardMatch { ok_inst_idx, ok_id: o[1], bi, off_id, eff_id, fused, width })
}

/// [`hoist_view_bounds`], then [`bool_chains::share`] over the lane conditions.
pub(crate) fn simplify_view_guards(bytes: &[u8]) -> Option<Vec<u8>> {
    let hoisted = hoist_view_bounds(bytes);
    bool_chains::share(hoisted.as_deref().unwrap_or(bytes)).or(hoisted)
}

/// Simplifies 4-instruction and 6-instruction dynamic view guards to hoisted `UMax`/`ISub`/`UMin`
/// bounds plus a single `OpULessThan %off %M` per load.
fn hoist_view_bounds(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.u32_ty == 0 {
        return None;
    }
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut replace_inst: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut insert_before: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut any_change = false;

    for (fstart, fend) in fns {
        let Some(cfg) = build_cfg(&w, &insts, fstart, fend) else { continue };
        let mut def_inst: HashMap<u32, (usize, Inst)> = HashMap::new();
        for (bi, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
            for idx in bs..be {
                if let Some(id) = def_id(&w, insts[idx]) {
                    def_inst.insert(id, (bi, insts[idx]));
                }
            }
        }
        let mut matches = Vec::new();
        for (bi, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for idx in bs..be {
                if let Some(gm) = match_guard(idx, bi, insts[idx], &w, &def_inst, &meta) {
                    matches.push(gm);
                }
            }
        }
        if matches.is_empty() {
            continue;
        }

        // Count uses of each `(reach_or_eff, width)` and `(len, reach, width)`.
        let mut rlim_uses: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
        let mut m_uses: HashMap<(u32, u32, u32), Vec<(usize, usize)>> = HashMap::new();
        for gm in &matches {
            if gm.width == 0 {
                continue;
            }
            if let Some((len_id, reach_id)) = gm.fused {
                if gm.width >= 2 {
                    rlim_uses.entry((reach_id, gm.width)).or_default().push((gm.bi, gm.ok_inst_idx));
                }
                m_uses.entry((len_id, reach_id, gm.width)).or_default().push((gm.bi, gm.ok_inst_idx));
            } else if gm.width >= 2 {
                rlim_uses.entry((gm.eff_id, gm.width)).or_default().push((gm.bi, gm.ok_inst_idx));
            }
        }

        let place_for = |uses: &[(usize, usize)]| -> (usize, usize) {
            let lca_bi = uses.iter().skip(1).fold(uses[0].0, |acc, &(bi, _)| lca(&cfg, acc, bi));
            let same_block_min = uses.iter().filter(|&&(bi, _)| bi == lca_bi).map(|&(_, idx)| idx).min();
            let pos = same_block_min.unwrap_or_else(|| {
                let (_, bs, be) = cfg.blocks[lca_bi];
                merge_insert_pos(&insts, bs, be)
            });
            (lca_bi, pos)
        };

        let mut rlim_id_map: HashMap<(u32, u32), u32> = HashMap::new();
        for (&(reach_id, width), uses) in in_order(&rlim_uses) {
            // Skip single-use 4-inst guard if GLSL.std.450 is absent (select fallback is 3+1=4).
            if meta.glsl_id == 0 && uses.len() == 1 && !m_uses.keys().any(|&(_, r, wd)| r == reach_id && wd == width) {
                continue;
            }
            if let Some(&rc) = meta.const_u32.get(&reach_id) {
                let cid = meta.u32_const(rc.saturating_sub(width - 1), &mut bound, &mut new_consts);
                rlim_id_map.insert((reach_id, width), cid);
                continue;
            }
            let (_, pos) = place_for(uses);
            let wm1 = meta.u32_const(width - 1, &mut bound, &mut new_consts);
            let r_lim = if meta.glsl_id != 0 {
                let (r_cap, lim) = (bound, bound + 1);
                bound += 2;
                let slot = insert_before.entry(pos).or_default();
                slot.push(encode(OP_EXT_INST, &[meta.u32_ty, r_cap, meta.glsl_id, GLSL_UMAX, reach_id, wm1]));
                slot.push(encode(OP_ISUB, &[meta.u32_ty, lim, r_cap, wm1]));
                lim
            } else {
                let w_c = meta.u32_const(width, &mut bound, &mut new_consts);
                let z_c = meta.u32_const(0, &mut bound, &mut new_consts);
                let (ok_r, sub_r, lim) = (bound, bound + 1, bound + 2);
                bound += 3;
                let slot = insert_before.entry(pos).or_default();
                slot.push(encode(OP_UGT_EQ, &[meta.bool_ty, ok_r, reach_id, w_c]));
                slot.push(encode(OP_ISUB, &[meta.u32_ty, sub_r, reach_id, wm1]));
                slot.push(encode(OP_SELECT, &[meta.u32_ty, lim, ok_r, sub_r, z_c]));
                lim
            };
            rlim_id_map.insert((reach_id, width), r_lim);
        }

        let mut m_id_map: HashMap<(u32, u32, u32), u32> = HashMap::new();
        for (&(len_id, reach_id, width), uses) in in_order(&m_uses) {
            let r_lim = if width == 1 {
                reach_id
            } else {
                let Some(&r) = rlim_id_map.get(&(reach_id, width)) else { continue };
                r
            };
            if let (Some(&lc), Some(&rc)) = (meta.const_u32.get(&len_id), meta.const_u32.get(&r_lim)) {
                let cid = meta.u32_const(lc.min(rc), &mut bound, &mut new_consts);
                m_id_map.insert((len_id, reach_id, width), cid);
                continue;
            }
            let (_, pos) = place_for(uses);
            let slot = insert_before.entry(pos).or_default();
            let m_id = if meta.glsl_id != 0 {
                let id = bound;
                bound += 1;
                slot.push(encode(OP_EXT_INST, &[meta.u32_ty, id, meta.glsl_id, GLSL_UMIN, len_id, r_lim]));
                id
            } else {
                let (cmp, id) = (bound, bound + 1);
                bound += 2;
                slot.push(encode(OP_ULT, &[meta.bool_ty, cmp, len_id, r_lim]));
                slot.push(encode(OP_SELECT, &[meta.u32_ty, id, cmp, len_id, r_lim]));
                id
            };
            m_id_map.insert((len_id, reach_id, width), m_id);
        }

        for gm in matches {
            let new_inst = if gm.width == 0 {
                encode(OP_ULE, &[meta.bool_ty, gm.ok_id, gm.off_id, gm.eff_id])
            } else if let Some((len_id, reach_id)) = gm.fused {
                let Some(&m_id) = m_id_map.get(&(len_id, reach_id, gm.width)) else { continue };
                if meta.const_u32.get(&m_id).copied() == Some(0) {
                    let fid = meta.bool_false(&mut bound, &mut new_consts);
                    encode(OP_COPY_OBJECT, &[meta.bool_ty, gm.ok_id, fid])
                } else {
                    encode(OP_ULT, &[meta.bool_ty, gm.ok_id, gm.off_id, m_id])
                }
            } else if gm.width == 1 {
                encode(OP_ULT, &[meta.bool_ty, gm.ok_id, gm.off_id, gm.eff_id])
            } else {
                let Some(&r_lim) = rlim_id_map.get(&(gm.eff_id, gm.width)) else { continue };
                if meta.const_u32.get(&r_lim).copied() == Some(0) {
                    let fid = meta.bool_false(&mut bound, &mut new_consts);
                    encode(OP_COPY_OBJECT, &[meta.bool_ty, gm.ok_id, fid])
                } else {
                    encode(OP_ULT, &[meta.bool_ty, gm.ok_id, gm.off_id, r_lim])
                }
            };
            replace_inst.insert(gm.ok_inst_idx, new_inst);
            any_change = true;
        }
    }

    if !any_change {
        return None;
    }
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4 + insert_before.len() * 12);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == meta.first_fn_inst {
            for c in &new_consts {
                out.extend_from_slice(c);
            }
        }
        if let Some(extra) = insert_before.get(&idx) {
            for e in extra {
                out.extend_from_slice(e);
            }
        }
        if let Some(rep) = replace_inst.get(&idx) {
            out.extend_from_slice(rep);
        } else {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some(to_bytes(&out))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CseKey {
    op: u32,
    ty: u32,
    ext_set: u32,
    ext_op: u32,
    a: u32,
    b: u32,
    c: u32,
}

const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_SMIN: u32 = 39;
const GLSL_SMAX: u32 = 42;
const GLSL_PACK_HALF2X16: u32 = 58;
const GLSL_UNPACK_HALF2X16: u32 = 62;
const GLSL_FIND_ILSB: u32 = 73;
const GLSL_FIND_SMSB: u32 = 74;
const GLSL_FIND_UMSB: u32 = 75;

#[derive(Clone, PartialEq, Eq, Hash)]
struct VarCseKey {
    op: u32,
    ty: u32,
    args: Vec<u32>,
}

fn var_cse_key(inst: Inst, o: &[u32], remap: &HashMap<u32, u32>) -> Option<(u32, VarCseKey)> {
    use victory_spirv::ops::Op;
    let r = |id: u32| remap.get(&id).copied().unwrap_or(id);
    match inst.op {
        op if (op == Op::CompositeConstruct as u32
            || op == Op::AccessChain as u32
            || op == Op::InBoundsAccessChain as u32)
            && o.len() >= 3 =>
        {
            let args = o[2..].iter().map(|&id| r(id)).collect();
            Some((o[1], VarCseKey { op, ty: o[0], args }))
        }
        op if op == Op::BitFieldInsert as u32 && o.len() == 6 => {
            let args = vec![r(o[2]), r(o[3]), r(o[4]), r(o[5])];
            Some((o[1], VarCseKey { op, ty: o[0], args }))
        }
        op if op == Op::VectorShuffle as u32 && o.len() >= 5 => {
            // Skip undef component selectors (0xFFFFFFFF).
            if o[4..].contains(&u32::MAX) {
                return None;
            }
            let mut args = Vec::with_capacity(o.len() - 2);
            args.push(r(o[2]));
            args.push(r(o[3]));
            args.extend_from_slice(&o[4..]);
            Some((o[1], VarCseKey { op, ty: o[0], args }))
        }
        _ => None,
    }
}

fn cse_key(
    inst: Inst,
    o: &[u32],
    glsl_id: u32,
    input_vars: &HashSet<u32>,
    skip_local_ids: &HashSet<u32>,
    remap: &HashMap<u32, u32>,
) -> Option<(u32, CseKey)> {
    use victory_spirv::enums::memory_access;
    use victory_spirv::ops::Op;
    let r = |id: u32| remap.get(&id).copied().unwrap_or(id);
    let comm = |x: u32, y: u32| {
        let (mut a, mut b) = (r(x), r(y));
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        (a, b)
    };
    match inst.op {
        OP_EXT_INST if o.len() >= 5 && glsl_id != 0 && o[2] == glsl_id => match o[3] {
            GLSL_UMIN | GLSL_UMAX | GLSL_SMIN | GLSL_SMAX if o.len() == 6 => {
                let (a, b) = comm(o[4], o[5]);
                Some((o[1], CseKey { op: inst.op, ty: o[0], ext_set: o[2], ext_op: o[3], a, b, c: 0 }))
            }
            GLSL_ROUND_EVEN | GLSL_TRUNC | GLSL_FLOOR | GLSL_CEIL | GLSL_PACK_HALF2X16
            | GLSL_UNPACK_HALF2X16 | GLSL_FIND_ILSB | GLSL_FIND_SMSB | GLSL_FIND_UMSB
                if o.len() == 5 =>
            {
                Some((o[1], CseKey { op: inst.op, ty: o[0], ext_set: o[2], ext_op: o[3], a: r(o[4]), b: 0, c: 0 }))
            }
            _ => None,
        },
        OP_COMPOSITE_EXTRACT if o.len() == 4 => {
            Some((o[1], CseKey { op: inst.op, ty: o[0], ext_set: 0, ext_op: 0, a: r(o[2]), b: o[3], c: 0 }))
        }
        OP_FNEGATE if o.len() == 3 => {
            Some((o[1], CseKey { op: inst.op, ty: o[0], ext_set: 0, ext_op: 0, a: r(o[2]), b: 0, c: 0 }))
        }
        OP_FORD_LT | OP_ULT | OP_UGT_EQ | OP_ULE | OP_ISUB if o.len() == 4 => {
            Some((o[1], CseKey { op: inst.op, ty: o[0], ext_set: 0, ext_op: 0, a: r(o[2]), b: r(o[3]), c: 0 }))
        }
        OP_LOGICAL_OR | OP_LOGICAL_AND if o.len() == 4 => {
            let (a, b) = comm(o[2], o[3]);
            Some((o[1], CseKey { op: inst.op, ty: o[0], ext_set: 0, ext_op: 0, a, b, c: 0 }))
        }
        op if o.len() == 3
            && (op == Op::LogicalNot as u32
                || op == Op::Not as u32
                || op == Op::SNegate as u32
                || op == Op::BitReverse as u32
                || op == Op::BitCount as u32
                || op == Op::ConvertUToPtr as u32
                || op == Op::UConvert as u32
                || op == Op::SConvert as u32) =>
        {
            Some((o[1], CseKey { op, ty: o[0], ext_set: 0, ext_op: 0, a: r(o[2]), b: 0, c: 0 }))
        }
        op if o.len() == 4
            && (op == Op::IAdd as u32
                || op == Op::IMul as u32
                || op == Op::BitwiseAnd as u32
                || op == Op::BitwiseOr as u32
                || op == Op::BitwiseXor as u32
                || op == Op::IEqual as u32
                || op == Op::INotEqual as u32) =>
        {
            if (op == Op::BitwiseAnd as u32
                || op == Op::BitwiseXor as u32
                || op == Op::IEqual as u32)
                && (skip_local_ids.contains(&o[2]) || skip_local_ids.contains(&o[3]))
            {
                return None;
            }
            let (a, b) = comm(o[2], o[3]);
            Some((o[1], CseKey { op, ty: o[0], ext_set: 0, ext_op: 0, a, b, c: 0 }))
        }
        op if o.len() == 4
            && (op == Op::ShiftLeftLogical as u32
                || op == Op::ShiftRightLogical as u32
                || op == Op::ShiftRightArithmetic as u32
                || op == Op::UGreaterThan as u32
                || op == Op::SGreaterThan as u32
                || op == Op::SLessThan as u32
                || op == Op::SGreaterThanEqual as u32
                || op == Op::SLessThanEqual as u32) =>
        {
            Some((o[1], CseKey { op, ty: o[0], ext_set: 0, ext_op: 0, a: r(o[2]), b: r(o[3]), c: 0 }))
        }
        OP_SELECT if o.len() == 5 => {
            Some((o[1], CseKey { op: OP_SELECT, ty: o[0], ext_set: 0, ext_op: 0, a: r(o[2]), b: r(o[3]), c: r(o[4]) }))
        }
        op if o.len() == 5
            && (op == Op::BitFieldUExtract as u32 || op == Op::BitFieldSExtract as u32) =>
        {
            Some((o[1], CseKey { op, ty: o[0], ext_set: 0, ext_op: 0, a: r(o[2]), b: r(o[3]), c: r(o[4]) }))
        }
        op if op == Op::Load as u32
            && o.len() >= 3
            && input_vars.contains(&r(o[2]))
            && !skip_local_ids.contains(&r(o[2]))
            && (o.len() == 3 || (o[3] & memory_access::VOLATILE) == 0) =>
        {
            Some((o[1], CseKey { op, ty: o[0], ext_set: 0, ext_op: 0, a: r(o[2]), b: 0, c: 0 }))
        }
        _ => None,
    }
}

/// Returns whether a raw SPIR-V module contains any `OpControlBarrier` instruction.
pub(crate) fn has_control_barrier(bytes: &[u8]) -> bool {
    let Some((_, insts)) = to_words(bytes) else {
        return false;
    };
    let bar = victory_spirv::ops::Op::ControlBarrier as u32;
    insts.iter().any(|i| i.op == bar)
}

/// Dominator-tree scoped CSE and bit-exact algebraic folding for pure, total, undecorated ops.
///
/// In addition to CSE for `FAbs`, `UMin`/`UMax`, comparisons, `ISub`, `IAdd`, `IMul`, bitwise
/// ops, shifts, `LogicalNot`/`LogicalOr`/`LogicalAnd`, `Select`, `BitField*Extract`,
/// `UConvert`/`SConvert`, immutable `Input` loads, `OpFNegate`, `OpBitcast`, and single-index
/// `OpCompositeExtract`, this folds:
/// - `OpCopyObject %T %x -> %x`
/// - `OpBitcast %T %x -> %x` when `type(%x) == T`
/// - `OpBitcast %T (OpBitcast %U ... %inner) -> %inner` when `type(%inner) == T`
/// - `OpFNegate %T (OpFNegate %T %x) -> %x`
/// - `GLSL FAbs %T (GLSL FAbs %T %x) -> inner`
/// - `GLSL FAbs %T (OpFNegate %T %x)` shares CSE key with `GLSL FAbs %T %x` (bit-exact for all
///   IEEE-754 values including `±0`, `±inf`, subnormals, and NaN payloads).
pub(crate) fn cse_pure_dom(bytes: &[u8]) -> Option<Vec<u8>> {
    cse_pure_dom_mode(bytes, false)
}

/// [`cse_pure_dom`], optionally leaving `BuiltIn LocalInvocationIndex` loads and their direct
/// `BitwiseAnd`/`BitwiseXor`/`IEqual` ops un-CSE'd until after `lane_batch` runs.
pub(crate) fn cse_pure_dom_mode(bytes: &[u8], preserve_local_idx: bool) -> Option<Vec<u8>> {
    use victory_spirv::ops::Op;
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let mut input_vars: HashSet<u32> = HashSet::new();
    let mut skip_local_ids: HashSet<u32> = HashSet::new();
    for &i in &insts {
        let o = ops_of(&w, i);
        if i.op == Op::Variable as u32 && o.len() >= 3 && o[2] == 1 {
            input_vars.insert(o[1]);
        }
        if preserve_local_idx
            && i.op == Op::Decorate as u32
            && o.len() >= 3
            && o[1] == victory_spirv::enums::Decoration::BuiltIn as u32
            && o[2] == 29
        {
            skip_local_ids.insert(o[0]);
        }
    }
    if preserve_local_idx && !skip_local_ids.is_empty() {
        let mut local_loads: HashSet<u32> = HashSet::new();
        for &i in &insts {
            let o = ops_of(&w, i);
            if i.op == Op::Load as u32 && o.len() >= 3 && skip_local_ids.contains(&o[2]) {
                local_loads.insert(o[1]);
            }
        }
        skip_local_ids.extend(local_loads.iter().copied());
        let mut local_masks: HashSet<u32> = HashSet::new();
        for &i in &insts {
            let o = ops_of(&w, i);
            if (i.op == Op::BitwiseAnd as u32 || i.op == Op::BitwiseXor as u32)
                && o.len() == 4
                && (local_loads.contains(&o[2]) || local_loads.contains(&o[3]))
            {
                local_masks.insert(o[1]);
            }
        }
        skip_local_ids.extend(local_masks);
    }
    let mut type_of: HashMap<u32, u32> = HashMap::new();
    for &i in &insts {
        let o = ops_of(&w, i);
        if o.len() >= 2
            && (matches!(defined_id_index(i.op as u16), Some(Some(1)))
                || matches!(
                    i.op,
                    x if x == victory_spirv::ops::Op::Constant as u32
                        || x == victory_spirv::ops::Op::ConstantNull as u32
                        || x == victory_spirv::ops::Op::ConstantTrue as u32
                        || x == victory_spirv::ops::Op::ConstantFalse as u32
                        || x == victory_spirv::ops::Op::ConstantComposite as u32
                        || x == victory_spirv::ops::Op::SpecConstant as u32
                        || x == victory_spirv::ops::Op::SpecConstantTrue as u32
                        || x == victory_spirv::ops::Op::SpecConstantFalse as u32
                        || x == victory_spirv::ops::Op::SpecConstantComposite as u32
                        || x == victory_spirv::ops::Op::Undef as u32
                ))
        {
            type_of.insert(o[1], o[0]);
        }
    }
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut any_change = false;
    for (fstart, fend) in fns {
        if !insts[fstart..=fend]
            .iter()
            .all(|i| i.op == OP_SWITCH || defined_id_index(i.op as u16).is_some())
        {
            continue;
        }
        let Some(cfg) = build_cfg(&w, &insts, fstart, fend) else { continue };
        // Maximum instruction distance for reusing a dominating pure expression.
        // Unbounded cross-shader CSE forces cheap 1-cycle ALU/cmp/extract values to stay live
        // across 10k-35k instructions, inflating peak live SSA counts by +20%..+39%.
        const MAX_CSE_SPAN: usize = 512;

        let mut canon: HashMap<CseKey, (u32, usize)> = HashMap::new();
        let mut var_canon: HashMap<VarCseKey, (u32, usize)> = HashMap::new();
        let mut scoped_remap: HashMap<u32, u32> = HashMap::new();
        let mut fn_remap: HashMap<u32, u32> = HashMap::new();
        // Dominating `OpBitcast %T %res %inner` -> `(%inner, def_idx)` (undecorated only).
        let mut bc_inner: HashMap<u32, (u32, usize)> = HashMap::new();
        // Dominating `OpFNegate %T %res %inner` -> `(%inner, def_idx)` (undecorated only).
        let mut neg_inner: HashMap<u32, (u32, usize)> = HashMap::new();
        // Dominating canonical magnitude operand for `OpFNegate` / `GLSL FAbs`.
        let mut mag_of: HashMap<u32, (u32, usize)> = HashMap::new();
        // Dominating undecorated `GLSL FAbs` result ids.
        let mut is_fabs: HashSet<u32> = HashSet::new();

        let mut key_undo: Vec<(CseKey, Option<(u32, usize)>)> = Vec::new();
        let mut var_key_undo: Vec<(VarCseKey, Option<(u32, usize)>)> = Vec::new();
        let mut remap_undo: Vec<u32> = Vec::new();
        let mut bc_undo: Vec<u32> = Vec::new();
        let mut neg_undo: Vec<u32> = Vec::new();
        let mut mag_undo: Vec<u32> = Vec::new();
        let mut fabs_undo: Vec<u32> = Vec::new();
        let mut stack: Vec<(usize, bool, [usize; 7])> = vec![(0, false, [0; 7])];

        while let Some((bi, exit, [k0, vk0, r0, b0, n0, m0, f0])) = stack.pop() {
            if exit {
                while key_undo.len() > k0 {
                    if let Some((k, prev)) = key_undo.pop() {
                        match prev {
                            Some(p) => {
                                canon.insert(k, p);
                            }
                            None => {
                                canon.remove(&k);
                            }
                        }
                    }
                }
                while var_key_undo.len() > vk0 {
                    if let Some((vk, prev)) = var_key_undo.pop() {
                        match prev {
                            Some(p) => {
                                var_canon.insert(vk, p);
                            }
                            None => {
                                var_canon.remove(&vk);
                            }
                        }
                    }
                }
                while remap_undo.len() > r0 {
                    if let Some(id) = remap_undo.pop() {
                        scoped_remap.remove(&id);
                    }
                }
                while bc_undo.len() > b0 {
                    if let Some(id) = bc_undo.pop() {
                        bc_inner.remove(&id);
                    }
                }
                while neg_undo.len() > n0 {
                    if let Some(id) = neg_undo.pop() {
                        neg_inner.remove(&id);
                    }
                }
                while mag_undo.len() > m0 {
                    if let Some(id) = mag_undo.pop() {
                        mag_of.remove(&id);
                    }
                }
                while fabs_undo.len() > f0 {
                    if let Some(id) = fabs_undo.pop() {
                        is_fabs.remove(&id);
                    }
                }
                continue;
            }
            let marks = [
                key_undo.len(),
                var_key_undo.len(),
                remap_undo.len(),
                bc_undo.len(),
                neg_undo.len(),
                mag_undo.len(),
                fabs_undo.len(),
            ];
            let (_, bs, be) = cfg.blocks[bi];
            for idx in bs..be {
                let i = insts[idx];
                let o = ops_of(&w, i);
                if i.op == OP_COPY_OBJECT && o.len() == 3 {
                    let (ty, res, src) = (o[0], o[1], o[2]);
                    if !meta.decorated.contains(&res) {
                        let rsrc = scoped_remap.get(&src).copied().unwrap_or(src);
                        if type_of.get(&rsrc).copied() == Some(ty) {
                            drop_inst.insert(idx);
                            scoped_remap.insert(res, rsrc);
                            remap_undo.push(res);
                            fn_remap.insert(res, rsrc);
                        }
                    }
                    continue;
                }
                if i.op == OP_BITCAST && o.len() == 3 {
                    let (ty, res, src) = (o[0], o[1], o[2]);
                    if !meta.decorated.contains(&res) {
                        let rsrc = scoped_remap.get(&src).copied().unwrap_or(src);
                        let mut folded = None;
                        if type_of.get(&rsrc).copied() == Some(ty) {
                            folded = Some(rsrc);
                        } else {
                            let mut cur = rsrc;
                            for _ in 0..8 {
                                let Some(&(next, def_at)) = bc_inner.get(&cur) else { break };
                                if idx.abs_diff(def_at) > MAX_CSE_SPAN {
                                    break;
                                }
                                if type_of.get(&next).copied() == Some(ty) {
                                    folded = Some(next);
                                    break;
                                }
                                cur = next;
                            }
                        }
                        if let Some(prev) = folded {
                            drop_inst.insert(idx);
                            scoped_remap.insert(res, prev);
                            remap_undo.push(res);
                            fn_remap.insert(res, prev);
                        } else {
                            let key = CseKey { op: OP_BITCAST, ty, ext_set: 0, ext_op: 0, a: rsrc, b: 0, c: 0 };
                            if let Some(&(prev, def_at)) = canon.get(&key)
                                && idx.abs_diff(def_at) <= MAX_CSE_SPAN
                            {
                                drop_inst.insert(idx);
                                scoped_remap.insert(res, prev);
                                remap_undo.push(res);
                                fn_remap.insert(res, prev);
                            } else {
                                let old = canon.insert(key, (res, idx));
                                key_undo.push((key, old));
                                bc_inner.insert(res, (rsrc, idx));
                                bc_undo.push(res);
                            }
                        }
                    }
                    continue;
                }
                if i.op == OP_FNEGATE && o.len() == 3 {
                    let (ty, res, src) = (o[0], o[1], o[2]);
                    if !meta.decorated.contains(&res) {
                        let rsrc = scoped_remap.get(&src).copied().unwrap_or(src);
                        if let Some(&(orig, def_at)) = neg_inner.get(&rsrc)
                            && idx.abs_diff(def_at) <= MAX_CSE_SPAN
                            && type_of.get(&orig).copied() == Some(ty)
                        {
                            drop_inst.insert(idx);
                            scoped_remap.insert(res, orig);
                            remap_undo.push(res);
                            fn_remap.insert(res, orig);
                        } else {
                            let key = CseKey { op: OP_FNEGATE, ty, ext_set: 0, ext_op: 0, a: rsrc, b: 0, c: 0 };
                            if let Some(&(prev, def_at)) = canon.get(&key)
                                && idx.abs_diff(def_at) <= MAX_CSE_SPAN
                            {
                                drop_inst.insert(idx);
                                scoped_remap.insert(res, prev);
                                remap_undo.push(res);
                                fn_remap.insert(res, prev);
                            } else {
                                let old = canon.insert(key, (res, idx));
                                key_undo.push((key, old));
                                neg_inner.insert(res, (rsrc, idx));
                                neg_undo.push(res);
                                let mk = mag_of
                                    .get(&rsrc)
                                    .filter(|&&(_, d)| idx.abs_diff(d) <= MAX_CSE_SPAN)
                                    .copied()
                                    .unwrap_or((rsrc, idx));
                                if mag_of.insert(res, mk).is_none() {
                                    mag_undo.push(res);
                                }
                            }
                        }
                    }
                    continue;
                }
                if i.op == OP_EXT_INST
                    && o.len() == 5
                    && meta.glsl_id != 0
                    && o[2] == meta.glsl_id
                    && o[3] == GLSL_FABS
                {
                    let (ty, res, src) = (o[0], o[1], o[4]);
                    if !meta.decorated.contains(&res) {
                        let rsrc = scoped_remap.get(&src).copied().unwrap_or(src);
                        if is_fabs.contains(&rsrc) && type_of.get(&rsrc).copied() == Some(ty) {
                            drop_inst.insert(idx);
                            scoped_remap.insert(res, rsrc);
                            remap_undo.push(res);
                            fn_remap.insert(res, rsrc);
                        } else {
                            let mk = mag_of
                                .get(&rsrc)
                                .filter(|&&(_, d)| idx.abs_diff(d) <= MAX_CSE_SPAN)
                                .copied()
                                .unwrap_or((rsrc, idx));
                            let key = CseKey {
                                op: OP_EXT_INST,
                                ty,
                                ext_set: meta.glsl_id,
                                ext_op: GLSL_FABS,
                                a: mk.0,
                                b: 0,
                                c: 0,
                            };
                            if let Some(&(prev, def_at)) = canon.get(&key)
                                && idx.abs_diff(def_at) <= MAX_CSE_SPAN
                            {
                                drop_inst.insert(idx);
                                scoped_remap.insert(res, prev);
                                remap_undo.push(res);
                                fn_remap.insert(res, prev);
                            } else {
                                let old = canon.insert(key, (res, idx));
                                key_undo.push((key, old));
                                if is_fabs.insert(res) {
                                    fabs_undo.push(res);
                                }
                                if mag_of.insert(res, mk).is_none() {
                                    mag_undo.push(res);
                                }
                            }
                        }
                    }
                    continue;
                }
                if let Some((res, key)) = cse_key(i, o, meta.glsl_id, &input_vars, &skip_local_ids, &scoped_remap)
                    && !meta.decorated.contains(&res)
                {
                    if let Some(&(prev, def_at)) = canon.get(&key)
                        && idx.abs_diff(def_at) <= MAX_CSE_SPAN
                    {
                        drop_inst.insert(idx);
                        scoped_remap.insert(res, prev);
                        remap_undo.push(res);
                        fn_remap.insert(res, prev);
                    } else {
                        let old = canon.insert(key, (res, idx));
                        key_undo.push((key, old));
                    }
                    continue;
                }
                if let Some((res, vkey)) = var_cse_key(i, o, &scoped_remap)
                    && !meta.decorated.contains(&res)
                {
                    if let Some(&(prev, def_at)) = var_canon.get(&vkey)
                        && idx.abs_diff(def_at) <= MAX_CSE_SPAN
                    {
                        drop_inst.insert(idx);
                        scoped_remap.insert(res, prev);
                        remap_undo.push(res);
                        fn_remap.insert(res, prev);
                    } else {
                        let old = var_canon.insert(vkey.clone(), (res, idx));
                        var_key_undo.push((vkey, old));
                    }
                }
            }
            stack.push((bi, true, marks));
            for &child in cfg.children[bi].iter().rev() {
                stack.push((child, false, [0; 7]));
            }
        }
        if fn_remap.is_empty() {
            continue;
        }
        any_change = true;
        for &i in &insts[fstart..=fend] {
            let ops = &mut w[i.at + 1..i.at + i.len];
            if i.op == OP_SWITCH && !ops.is_empty() {
                if let Some(&c) = fn_remap.get(&ops[0]) {
                    ops[0] = c;
                }
            } else {
                let _ = rewrite_uses(i.op as u16, ops, |id| fn_remap.get(&id).copied().unwrap_or(id));
            }
        }
    }
    if !any_change {
        return None;
    }
    let mut dropped_ids: HashSet<u32> = HashSet::with_capacity(drop_inst.len());
    for &idx in &drop_inst {
        if let Some(id) = def_id(&w, insts[idx]) {
            dropped_ids.insert(id);
        }
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (idx, &i) in insts.iter().enumerate() {
        if drop_inst.contains(&idx) {
            continue;
        }
        if super::guard_spv::is_id_annotation(i.op)
            && ops_of(&w, i).first().is_some_and(|id| dropped_ids.contains(id))
        {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    Some(to_bytes(&out))
}
