//! Sound FP / `legacy_mul` simplifications and live-dword-gated loop-body invariant preheader
//! hoisting for [`super::compute_slim_v2`].

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::{
    Blk, ModInfo, build_cfg_preds, def_id_w, rebuild_module, resolve, scan_info, split_blocks,
};
use crate::emitter::guard_spv::{
    OP_BRANCH, OP_COMPOSITE_EXTRACT, OP_COPY_OBJECT, OP_EXT_INST, OP_FNEGATE, OP_FORD_LT,
    OP_FUNCTION, OP_LOOP_MERGE, OP_SELECT, encode, find_functions, to_words,
};

const OP_FADD: u32 = Op::FAdd as u32;
const OP_FSUB: u32 = Op::FSub as u32;
const OP_FMUL: u32 = Op::FMul as u32;
const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
const OP_PHI: u32 = Op::Phi as u32;
const GLSL_FABS: u32 = 4;
const GLSL_SQRT: u32 = 31;
const GLSL_INV_SQRT: u32 = 32;
const GLSL_EXP2: u32 = 29;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;
const GLSL_FMA: u32 = 50;
const GLSL_UNPACK_HALF2X16: u32 = 62;
const F32_MIN_NORMAL_BITS: u32 = 0x0080_0000; // 1.17549435e-38

/// Simplifies bit-exact FP / `legacy_mul` patterns:
/// 1. `NMax(NMax(x, x), y)` -> `NMax(x, y)` (and `NMin` / mixed variants).
/// 2. `FOrdLessThan(FAbs(x), C)` -> `FOrdLessThan(x, C)` when non-NaN `x >= +0.0`.
/// 3. `FOrdLessThan(FAbs(x), 2^-126)` -> `FOrdEqual(x, +0.0)` when `x` cannot be a nonzero f32
///    subnormal (`UnpackHalf2x16`, `0.0`, `FNegate`, `FAdd(h, h)`, `OpPhi`/`OpSelect` fixpoint).
/// 4. `FOrdEqual(h + h, +0.0)` -> `FOrdEqual(h, +0.0)`.
pub(super) fn simplify_fp(
    blocks: &mut [Blk],
    info: &mut ModInfo,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
    alias: &mut HashMap<u32, u32>,
    deleted: &mut HashSet<u32>,
) -> usize {
    if info.f32_ty == 0 || info.glsl_id == 0 {
        return 0;
    }
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::new();
    for b in blocks.iter() {
        for iw in &b.insts {
            if let Some(id) = def_id_w(iw) {
                defs.insert(id, iw.clone());
            }
        }
    }
    // Values whose non-NaN results are strictly >= +0.0.
    let mut nonneg: HashSet<u32> = HashSet::new();
    for (&id, &bits) in &info.const_f32 {
        if bits & 0x8000_0000 == 0 || bits == 0x8000_0000 {
            nonneg.insert(id);
        }
    }
    // Values guaranteed never to be a nonzero f32 subnormal (|v| == 0 || |v| >= 2^-126 || Inf/NaN).
    let mut no_subnorm: HashSet<u32> = HashSet::new();
    for (&id, &bits) in &info.const_f32 {
        let mag = bits & 0x7fff_ffff;
        if mag == 0 || mag >= F32_MIN_NORMAL_BITS {
            no_subnorm.insert(id);
        }
    }
    let mut unpack_vec: HashSet<u32> = HashSet::new();
    for b in blocks.iter() {
        for iw in &b.insts {
            let op = iw[0] & 0xffff;
            if op == OP_EXT_INST && iw.len() >= 6 && iw[3] == info.glsl_id {
                match iw[4] {
                    GLSL_EXP2 | GLSL_SQRT | GLSL_INV_SQRT | GLSL_FABS if iw[1] == info.f32_ty => {
                        nonneg.insert(iw[2]);
                    }
                    GLSL_UNPACK_HALF2X16 => {
                        unpack_vec.insert(iw[2]);
                    }
                    _ => {}
                }
            } else if op == OP_FMUL && iw.len() == 5 && iw[1] == info.f32_ty && iw[3] == iw[4] {
                nonneg.insert(iw[2]);
            }
        }
    }
    for _ in 0..8 {
        let mut changed = false;
        for (&id, iw) in &defs {
            if iw.len() < 3 || iw[1] != info.f32_ty {
                continue;
            }
            let op = iw[0] & 0xffff;
            if !nonneg.contains(&id) {
                let nn = match op {
                    OP_EXT_INST if iw.len() >= 7 && iw[3] == info.glsl_id && iw[4] == GLSL_NMAX => {
                        nonneg.contains(&iw[5]) || nonneg.contains(&iw[6])
                    }
                    OP_EXT_INST if iw.len() >= 7 && iw[3] == info.glsl_id && iw[4] == GLSL_NMIN => {
                        nonneg.contains(&iw[5]) && nonneg.contains(&iw[6])
                    }
                    OP_SELECT if iw.len() == 6 => nonneg.contains(&iw[4]) && nonneg.contains(&iw[5]),
                    OP_COPY_OBJECT if iw.len() == 4 => nonneg.contains(&iw[3]),
                    OP_PHI if iw.len() >= 4 => iw[3..].iter().step_by(2).all(|v| nonneg.contains(v)),
                    _ => false,
                };
                if nn { nonneg.insert(id); changed = true; }
            }
            if !no_subnorm.contains(&id) {
                let ns = match op {
                    OP_COMPOSITE_EXTRACT if iw.len() == 5 => unpack_vec.contains(&iw[3]),
                    OP_FNEGATE | OP_COPY_OBJECT if iw.len() == 4 => no_subnorm.contains(&iw[3]),
                    OP_FADD if iw.len() == 5 && iw[3] == iw[4] => no_subnorm.contains(&iw[3]),
                    OP_SELECT if iw.len() == 6 => no_subnorm.contains(&iw[4]) && no_subnorm.contains(&iw[5]),
                    OP_PHI if iw.len() >= 4 => iw[3..].iter().step_by(2).all(|v| no_subnorm.contains(v)),
                    _ => false,
                };
                if ns { no_subnorm.insert(id); changed = true; }
            }
        }
        if !changed { break; }
    }

    let mut count = 0usize;
    let mut f_eq_seen: HashMap<(u32, u32), u32> = HashMap::new();
    for b in blocks.iter_mut() {
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            // NMax(NMax(x, x), y) -> NMax(x, y) (and symmetric / NMin variants).
            if op == OP_EXT_INST && iw.len() == 7 && iw[3] == info.glsl_id
                && matches!(iw[4], GLSL_NMIN | GLSL_NMAX) && !info.dec_other.contains(&iw[2])
            {
                let mut a = iw[5];
                let mut c = iw[6];
                let mut hit = false;
                if let Some(da) = defs.get(&a)
                    && (da[0] & 0xffff) == OP_EXT_INST && da.len() == 7 && da[3] == info.glsl_id
                    && matches!(da[4], GLSL_NMIN | GLSL_NMAX) && da[5] == da[6]
                {
                    a = da[5];
                    hit = true;
                }
                if let Some(dc) = defs.get(&c)
                    && (dc[0] & 0xffff) == OP_EXT_INST && dc.len() == 7 && dc[3] == info.glsl_id
                    && matches!(dc[4], GLSL_NMIN | GLSL_NMAX) && dc[5] == dc[6]
                {
                    c = dc[5];
                    hit = true;
                }
                if hit {
                    *iw = encode(OP_EXT_INST, &[iw[1], iw[2], iw[3], iw[4], a, c]);
                    count += 1;
                    continue;
                }
            }
            // FOrdEqual(h + h, +0.0) -> FOrdEqual(h, +0.0) (bit-exact in IEEE round-to-nearest-even
            // for all non-subnormal values; even exact on FTZ for no_subnorm).
            if op == OP_FORD_EQ && iw.len() == 5 && iw[1] == info.bool_ty && !info.dec_other.contains(&iw[2]) {
                let (x, z) = if info.const_f32.get(&iw[4]) == Some(&0) { (iw[3], iw[4]) }
                    else if info.const_f32.get(&iw[3]) == Some(&0) { (iw[4], iw[3]) }
                    else { (0, 0) };
                if x != 0 && let Some(dx) = defs.get(&x)
                    && (dx[0] & 0xffff) == OP_FADD && dx.len() == 5 && dx[3] == dx[4]
                    && no_subnorm.contains(&dx[3])
                {
                    let h = dx[3];
                    if let Some(&prev) = f_eq_seen.get(&(h, z)) {
                        alias.insert(iw[2], prev);
                        deleted.insert(iw[2]);
                    } else {
                        *iw = encode(OP_FORD_EQ, &[iw[1], iw[2], h, z]);
                        f_eq_seen.insert((h, z), iw[2]);
                    }
                    count += 1;
                    continue;
                }
                if x != 0 {
                    f_eq_seen.entry((x, z)).or_insert(iw[2]);
                }
            }
            // FOrdLessThan(FAbs(x), C): strip FAbs if non-NaN x >= +0.0, or convert to
            // FOrdEqual(x, +0.0) when C == 2^-126 and x cannot be a nonzero f32 subnormal.
            if op == OP_FORD_LT && iw.len() == 5 && iw[1] == info.bool_ty && !info.dec_other.contains(&iw[2])
                && let Some(da) = defs.get(&iw[3])
                && (da[0] & 0xffff) == OP_EXT_INST && da.len() == 6 && da[3] == info.glsl_id && da[4] == GLSL_FABS
            {
                let x = da[5];
                let c_bits = info.const_f32.get(&iw[4]).copied();
                if c_bits == Some(F32_MIN_NORMAL_BITS) && no_subnorm.contains(&x) {
                    let base = if let Some(dx) = defs.get(&x)
                        && (dx[0] & 0xffff) == OP_FADD && dx.len() == 5 && dx[3] == dx[4]
                        && no_subnorm.contains(&dx[3])
                    {
                        dx[3]
                    } else {
                        x
                    };
                    if let Some(z) = info.ensure_zero_f32(bound, new_consts) {
                        if let Some(&prev) = f_eq_seen.get(&(base, z)) {
                            alias.insert(iw[2], prev);
                            deleted.insert(iw[2]);
                        } else {
                            *iw = encode(OP_FORD_EQ, &[iw[1], iw[2], base, z]);
                            f_eq_seen.insert((base, z), iw[2]);
                        }
                        count += 1;
                        continue;
                    }
                }
                if nonneg.contains(&x) {
                    *iw = encode(OP_FORD_LT, &[iw[1], iw[2], x, iw[4]]);
                    count += 1;
                }
            }
        }
    }
    count
}

fn is_total_pure_hoistable(iw: &[u32], info: &ModInfo) -> bool {
    let op = iw[0] & 0xffff;
    if let Some(id) = def_id_w(iw)
        && info.dec_other.contains(&id)
    {
        return false;
    }
    const PURE_OPS: &[u32] = &[
        Op::IAdd as u32, Op::ISub as u32, Op::IMul as u32,
        Op::BitwiseAnd as u32, Op::BitwiseOr as u32, Op::BitwiseXor as u32,
        Op::ShiftLeftLogical as u32, Op::ShiftRightLogical as u32, Op::ShiftRightArithmetic as u32,
        Op::Not as u32, Op::BitFieldUExtract as u32, Op::BitFieldSExtract as u32, Op::BitFieldInsert as u32,
        Op::UConvert as u32, Op::SConvert as u32, Op::Bitcast as u32, Op::CopyObject as u32,
        Op::ConvertUToF as u32, Op::ConvertSToF as u32, Op::FNegate as u32,
        Op::FAdd as u32, Op::FSub as u32, Op::FMul as u32,
        Op::Select as u32, Op::LogicalAnd as u32, Op::LogicalOr as u32, Op::LogicalNot as u32,
        Op::IEqual as u32, Op::INotEqual as u32,
        Op::ULessThan as u32, Op::ULessThanEqual as u32, Op::UGreaterThan as u32, Op::UGreaterThanEqual as u32,
        Op::SLessThan as u32, Op::SLessThanEqual as u32, Op::SGreaterThan as u32, Op::SGreaterThanEqual as u32,
        Op::FOrdEqual as u32, Op::FOrdLessThan as u32, Op::FOrdLessThanEqual as u32,
        Op::FOrdGreaterThan as u32, Op::FOrdGreaterThanEqual as u32,
        Op::CompositeExtract as u32, Op::CompositeConstruct as u32,
    ];
    PURE_OPS.contains(&op)
        || (op == OP_EXT_INST
            && iw.len() >= 5
            && iw[3] == info.glsl_id
            && matches!(iw[4], GLSL_FABS | GLSL_NMIN | GLSL_NMAX | GLSL_FMA | 38 | 39 | 41 | 42 | 44 | 45))
}

fn inst_refs(iw: &[u32]) -> impl Iterator<Item = u32> + '_ {
    let op = iw[0] & 0xffff;
    let is_ext = op == OP_EXT_INST;
    let is_phi = op == OP_PHI;
    let is_bc = op == crate::emitter::guard_spv::OP_BRANCH_CONDITIONAL;
    let is_sw = op == crate::emitter::guard_spv::OP_SWITCH;
    let is_merge = matches!(op, OP_LOOP_MERGE | crate::emitter::guard_spv::OP_SELECTION_MERGE);
    let is_br = op == OP_BRANCH;
    let skip = if is_ext { 5 }
        else if victory_spirv::opt::defined_id_index(op as u16).is_some_and(|x| x.is_some()) { 3 }
        else { 1 };
    let take = if is_bc { 1 } else if is_sw { 1 } else if is_merge || is_br { 0 } else { iw.len() };
    iw.iter().skip(skip).take(take).enumerate()
        .filter(move |&(k, _)| !is_phi || (k % 2 == 0))
        .map(|(_, &id)| id)
}

/// Computes maximum live dwords at any instruction point in `blocks` (matching `licm_pressure`).
pub(super) fn peak_live_dwords(blocks: &[Blk], succs: &[Vec<usize>], info: &ModInfo) -> usize {
    let n = blocks.len();
    let mut extracted: HashMap<u32, HashSet<u32>> = HashMap::new();
    for b in blocks {
        for iw in &b.insts {
            if (iw[0] & 0xffff) == OP_COMPOSITE_EXTRACT && iw.len() == 5 {
                extracted.entry(iw[3]).or_default().insert(iw[4]);
            }
        }
    }
    let mut cost: HashMap<u32, usize> = HashMap::new();
    let mut def_blk: HashMap<u32, usize> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for iw in &b.insts {
            if let Some(id) = def_id_w(iw) && iw.len() >= 2 && iw[1] != info.bool_ty {
                let ty = iw[1];
                let w = match (extracted.get(&id), info.struct_members.get(&ty), info.vec_info.get(&ty)) {
                    (Some(set), Some(mems), _) => set
                        .iter()
                        .map(|&k| mems.get(k as usize).and_then(|t| info.type_dwords.get(t)).copied().unwrap_or(1))
                        .sum(),
                    (Some(set), None, Some(&(et, _))) => set.len() * info.type_dwords.get(&et).copied().unwrap_or(1),
                    _ => info.type_dwords.get(&ty).copied().unwrap_or(0),
                };
                if w > 0 {
                    cost.insert(id, w);
                    def_blk.insert(id, bi);
                }
            }
        }
    }
    let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    for _ in 0..16 {
        let mut changed = false;
        for bi in (0..n).rev() {
            let mut out = HashSet::new();
            for &s in &succs[bi] {
                out.extend(&live_in[s]);
            }
            let mut cur = out.clone();
            for iw in blocks[bi].insts.iter().rev() {
                if let Some(id) = def_id_w(iw) {
                    cur.remove(&id);
                }
                for r in inst_refs(iw) {
                    if cost.contains_key(&r) {
                        cur.insert(r);
                    }
                }
            }
            if out != live_out[bi] || cur != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = cur;
                changed = true;
            }
        }
        if !changed { break; }
    }
    let mut peak = 0usize;
    for bi in 0..n {
        let mut cur = live_out[bi].clone();
        let mut dw: usize = cur.iter().map(|id| cost[id]).sum();
        peak = peak.max(dw);
        for iw in blocks[bi].insts.iter().rev() {
            if let Some(id) = def_id_w(iw) && cur.remove(&id) {
                dw -= cost[&id];
            }
            for r in inst_refs(iw) {
                if cost.contains_key(&r) && cur.insert(r) {
                    dw += cost[&r];
                }
            }
            peak = peak.max(dw);
        }
    }
    peak
}

/// Hoists strictly pure, total, loop-invariant instructions from a single-preheader loop's
/// entry-executed body block into the preheader, strictly gated on `peak_after <= peak_before`.
pub(super) fn hoist_loop_body_invariant(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let info = scan_info(&w, &insts)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let funcs = find_functions(&insts);
    let mut blobs = Vec::new();
    let mut total = 0usize;
    for &(fs, fe) in &funcs {
        let Some((prefix, mut blocks, fn_end)) = split_blocks(&w, &insts[fs..=fe]) else { continue };
        let (preds, succs, reachable, iv) = build_cfg_preds(&blocks);
        if blocks.len() > 512 { continue; }
        let (_, _, idom) = super::super::cfg_dom::Intervals::build(&reachable, &preds);
        let views: Vec<(u32, _)> = blocks.iter().map(|b| (b.label, b.insts.iter().map(|iw| iw.as_slice()))).collect();
        let nests = super::super::hoist_gate::loop_nests(&views, &iv, &idom);
        let before_peak = peak_live_dwords(&blocks, &succs, &info);
        let mut def_blk: HashMap<u32, usize> = HashMap::new();
        for (bi, b) in blocks.iter().enumerate() {
            for iw in &b.insts {
                if let Some(id) = def_id_w(iw) { def_blk.insert(id, bi); }
            }
        }
        let mut fn_hoisted = 0usize;
        for hdr in 0..blocks.len() {
            if !reachable[hdr] || !blocks[hdr].insts.iter().any(|iw| (iw[0] & 0xffff) == OP_LOOP_MERGE) {
                continue;
            }
            // Find unique non-backedge predecessor ending with unconditional OpBranch %hdr.
            let entries: Vec<usize> = preds[hdr].iter().copied().filter(|&p| !iv.contains(hdr, p)).collect();
            if entries.len() != 1 { continue; }
            let pre = entries[0];
            if nests[pre].contains(&hdr) { continue; }
            if !blocks[pre].insts.last().is_some_and(|t| (t[0] & 0xffff) == OP_BRANCH && t.len() == 2) {
                continue;
            }
            // Find the loop merge block and collect blocks executed on every trip (header or
            // sole non-exit successor of header / exit-check block).
            let merge_lbl = blocks[hdr].insts.iter()
                .find(|iw| (iw[0] & 0xffff) == OP_LOOP_MERGE)
                .and_then(|iw| iw.get(1).copied())
                .unwrap_or(0);
            let mut must_exec: HashSet<usize> = HashSet::new();
            let mut cur_b = hdr;
            for _ in 0..4 {
                let nexts: Vec<usize> = succs[cur_b].iter().copied()
                    .filter(|&s| reachable[s] && blocks[s].label != merge_lbl && nests[s].last() == Some(&hdr))
                    .collect();
                if nexts.len() != 1 { break; }
                let nxt = nexts[0];
                if nxt == hdr || !must_exec.insert(nxt) { break; }
                cur_b = nxt;
            }
            // Hoist strictly pure invariant ops from every-trip loop blocks into the preheader.
            for body in 0..blocks.len() {
                if body == hdr || !reachable[body] || !must_exec.contains(&body) || blocks[body].insts.len() < 2 {
                    continue;
                }
                let mut hoisted_ids: HashSet<u32> = HashSet::new();
                let mut move_idx = Vec::new();
                for (ii, iw) in blocks[body].insts.iter().enumerate() {
                    if !is_total_pure_hoistable(iw, &info) { continue; }
                    let Some(id) = def_id_w(iw) else { continue };
                    let inv = inst_refs(iw).all(|r| {
                        hoisted_ids.contains(&r)
                            || def_blk.get(&r).is_none_or(|&db| iv.contains(db, pre))
                    });
                    if inv {
                        hoisted_ids.insert(id);
                        move_idx.push(ii);
                    }
                }
                // Skip ops that didn't come from `body`'s header-executed path unless inside `body`.
                if move_idx.is_empty() { continue; }
                let old_pre = blocks[pre].insts.clone();
                let old_body = blocks[body].insts.clone();
                let move_set: HashSet<usize> = move_idx.iter().copied().collect();
                let mut moved = Vec::with_capacity(move_idx.len());
                let mut kept = Vec::with_capacity(old_body.len() - move_idx.len());
                for (ii, iw) in old_body.iter().enumerate() {
                    if move_set.contains(&ii) { moved.push(iw.clone()); } else { kept.push(iw.clone()); }
                }
                let insert_at = blocks[pre].insts.len() - 1;
                blocks[pre].insts.splice(insert_at..insert_at, moved);
                blocks[body].insts = kept;
                let after_peak = peak_live_dwords(&blocks, &succs, &info);
                if after_peak <= before_peak {
                    for &id in &hoisted_ids { def_blk.insert(id, pre); }
                    fn_hoisted += move_idx.len();
                } else {
                    blocks[pre].insts = old_pre;
                    blocks[body].insts = old_body;
                }
            }
        }
        if fn_hoisted > 0 {
            total += fn_hoisted;
            let mut blob = Vec::new();
            for p in prefix { blob.extend_from_slice(&p); }
            for b in blocks {
                blob.extend_from_slice(&b.label_w);
                for iw in b.insts { blob.extend_from_slice(&iw); }
            }
            blob.extend_from_slice(&fn_end);
            blobs.push((fs, fe, blob));
        }
    }
    if total == 0 {
        return None;
    }
    Some((rebuild_module(&w, &insts, first_fn, w[3], &[], &blobs, &HashSet::new()), total))
}
