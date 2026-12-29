//! Exact dynamic `base + c_i` straight-line guarded buffer-load coalescing.
//!
//! Runs inside `guard_coalesce::run` under `VICTORY_GUARD_COALESCE`, immediately after
//! constant-offset `coalesce_chains` and before `guard_view_opt::simplify_view_guards`.
//!
//! Groups `k >= 2` consecutive guarded `PhysicalStorageBuffer` load diamonds sharing
//! `(base_u64, len, reach, base_u32)` where every load offset is `base_u32 + c_i` (via
//! `OpIAdd` or disjoint `(x << S) | c_i`, `0 <= c_i <= 1 << 24`).
//! Emits a single fast-path check:
//! ```spirv
//! %m_lr  = umin(%len, %reach)
//! %m_lim = umax(%m_lr, max_end - 1) - (max_end - 1)   ; max_end = max_i (c_i + width_i)
//! %ok    = OpULessThan %bool %base_u32 %m_lim
//! ```
//! Proof: when `%base_u32 < %m_lim`, `max_end <= min(len, reach) <= u32::MAX` and
//! `base_u32 + c_i + width_i <= min(len, reach)`, guaranteeing zero `u32` wraparound,
//! all loads in `[0, reach)`, and all per-dword tail masks (`len - off_i > 4 * lane`) true.
//! The fast path emits `ptr_base = base_u64 + u64(base_u32)` once and `k` unconditional
//! `[ptr_base + c_i]` loads with zero branches and zero tail masks; the slow path keeps
//! the original guarded diamonds verbatim for exact partial-OOB semantics.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::memory_access;
use victory_spirv::opt::defined_id_index;

use super::guard_dyn_emit::emit_chain;
use super::guard_dyn_match::{
    ChainKey, DynLoad, OP_BITWISE_AND, OP_COMPOSITE_EXTRACT, OP_CONVERT_U_TO_PTR, OP_IADD,
    OP_LOAD, OP_PHI, OP_UCONVERT, is_hoistable_sep, is_tail_mask_for, match_dyn_cond, peel_base,
    scan_extra, type_layout,
};
use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_EXT_INST, OP_LABEL, OP_LOOP_MERGE, OP_SELECT,
    OP_SELECTION_MERGE, OP_SWITCH, OP_ULT, def_id, find_functions, ops_of, scan_meta, to_bytes,
    to_words,
};

/// Coalesces straight-line chains of dynamic `base + c_i` guarded buffer loads.
pub(crate) fn coalesce_dynamic_base(bytes: &[u8]) -> Option<Vec<u8>> {
    if super::guard_dyn_coalesce_blood::enabled() {
        return super::guard_dyn_coalesce_blood::coalesce_dynamic_base(bytes);
    }
    coalesce_dynamic_base_rust(bytes)
}

pub(super) fn coalesce_dynamic_base_rust(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.u32_ty == 0 || meta.u64_ty == 0 {
        return None;
    }
    let extra = scan_extra(&w, &insts);
    let fns = find_functions(&insts);
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();

    for (fstart, fend) in fns {
        if !insts[fstart..=fend]
            .iter()
            .all(|i| i.op == OP_SWITCH || defined_id_index(i.op as u16).is_some())
        {
            continue;
        }
        let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
        let mut bi = fstart;
        while bi < fend {
            if insts[bi].op == OP_LABEL {
                let lbl = ops_of(&w, insts[bi])[0];
                let mut bj = bi + 1;
                while bj < fend && insts[bj].op != OP_LABEL {
                    bj += 1;
                }
                blocks.push((lbl, bi, bj));
                bi = bj;
            } else {
                bi += 1;
            }
        }
        if blocks.is_empty() {
            continue;
        }
        let lbl_to_bi: HashMap<u32, usize> =
            blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
        let mut def_inst: HashMap<u32, Inst> = HashMap::new();
        let mut refs: HashMap<u32, u32> = HashMap::new();
        let mut pred_blocks: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut pinned: HashSet<u32> = HashSet::new();
        let mut phi_refs: HashMap<u32, u32> = HashMap::new();
        let mut val_uses: HashMap<u32, u32> = HashMap::new();
        for (cur_bi, &(_, bs, be)) in blocks.iter().enumerate() {
            for &inst in &insts[bs..be] {
                if let Some(id) = def_id(&w, inst) {
                    def_inst.insert(id, inst);
                }
                let o = ops_of(&w, inst);
                match inst.op {
                    OP_LOOP_MERGE if o.len() >= 2 => {
                        pinned.insert(o[0]);
                        pinned.insert(o[1]);
                    }
                    OP_SELECTION_MERGE if !o.is_empty() => *refs.entry(o[0]).or_default() += 1,
                    OP_BRANCH if !o.is_empty() => {
                        *refs.entry(o[0]).or_default() += 1;
                        pred_blocks.entry(o[0]).or_default().push(cur_bi);
                    }
                    OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                        *refs.entry(o[1]).or_default() += 1;
                        *refs.entry(o[2]).or_default() += 1;
                        pred_blocks.entry(o[1]).or_default().push(cur_bi);
                        pred_blocks.entry(o[2]).or_default().push(cur_bi);
                        *val_uses.entry(o[0]).or_default() += 1;
                    }
                    OP_PHI if o.len() >= 4 => {
                        for pair in o[2..].as_chunks::<2>().0.iter() {
                            *val_uses.entry(pair[0]).or_default() += 1;
                            *phi_refs.entry(pair[1]).or_default() += 1;
                            *refs.entry(pair[1]).or_default() += 1;
                        }
                    }
                    OP_SWITCH if o.len() >= 2 => {
                        *val_uses.entry(o[0]).or_default() += 1;
                        pinned.insert(o[1]);
                        for pair in o[2..].as_chunks::<2>().0.iter() {
                            pinned.insert(pair[1]);
                        }
                    }
                    _ => {
                        let start = if defined_id_index(inst.op as u16) == Some(Some(1)) { 2 } else { 0 };
                        let mut skip = start;
                        if inst.op == OP_EXT_INST {
                            skip = 4;
                        }
                        for &id in o.get(skip..).unwrap_or(&[]) {
                            *val_uses.entry(id).or_default() += 1;
                        }
                    }
                }
            }
        }
        // Note: OpLoopMerge headers are also pinned.
        for &(lbl, bs, be) in &blocks {
            if be >= bs + 2 && insts[be - 2].op == OP_LOOP_MERGE {
                pinned.insert(lbl);
            }
        }

        let coalesced_slow_done = |hdr_lbl: u32| -> Option<u32> {
            let ps = pred_blocks.get(&hdr_lbl)?;
            if ps.len() != 1 {
                return None;
            }
            let (_, pbs, pbe) = blocks[ps[0]];
            if pbe < pbs + 3 {
                return None;
            }
            let (sm, bc) = (insts[pbe - 2], insts[pbe - 1]);
            if sm.op != OP_SELECTION_MERGE || bc.op != OP_BRANCH_CONDITIONAL {
                return None;
            }
            let done_lbl = ops_of(&w, sm)[0];
            let bo = ops_of(&w, bc);
            if bo[2] != hdr_lbl {
                return None;
            }
            let &fast_bi = lbl_to_bi.get(&bo[1])?;
            let (_, fbs, fbe) = blocks[fast_bi];
            if fbe < fbs + 5 || insts[fbe - 1].op != OP_BRANCH || ops_of(&w, insts[fbe - 1])[0] != done_lbl {
                return None;
            }
            let fi = if insts[fbs + 1].op == OP_BITWISE_AND { fbs + 2 } else { fbs + 1 };
            if fi + 2 >= fbe || insts[fi].op != OP_UCONVERT || insts[fi + 1].op != OP_IADD {
                return None;
            }
            if !matches!(insts[fi + 2].op, OP_IADD | OP_CONVERT_U_TO_PTR) {
                return None;
            }
            let &done_bi = lbl_to_bi.get(&done_lbl)?;
            let (_, dbs, dbe) = blocks[done_bi];
            if dbs + 1 >= dbe || insts[dbs + 1].op != OP_PHI {
                return None;
            }
            let &ci = def_inst.get(&bo[0])?;
            (ci.op == OP_ULT).then_some(done_lbl)
        };

        let chosen: Option<(Vec<DynLoad>, Vec<usize>)> = {
            let try_diamond = |bi: usize| -> Option<DynLoad> {
                let (hdr_lbl, bs, be) = blocks[bi];
                if be < bs + 3 {
                    return None;
                }
                let (sm, bc) = (insts[be - 2], insts[be - 1]);
                if sm.op != OP_SELECTION_MERGE || bc.op != OP_BRANCH_CONDITIONAL {
                    return None;
                }
                let merge_lbl = ops_of(&w, sm)[0];
                let bo = ops_of(&w, bc);
                let (cond, then_lbl, else_lbl) = (bo[0], bo[1], bo[2]);
                if else_lbl != merge_lbl {
                    return None;
                }
                if pinned.contains(&then_lbl) || pinned.contains(&merge_lbl) {
                    return None;
                }
                if refs.get(&then_lbl).copied().unwrap_or(0) != 1 + phi_refs.get(&then_lbl).copied().unwrap_or(0) {
                    return None;
                }
                if phi_refs.get(&then_lbl).copied().unwrap_or(0) != 1 {
                    return None;
                }
                let (off_id, len_id, reach_id, width) = match_dyn_cond(cond, &w, &def_inst, &meta)?;
                let &then_bi = lbl_to_bi.get(&then_lbl)?;
                let &merge_bi = lbl_to_bi.get(&merge_lbl)?;
                let (_, tbs, tbe) = blocks[then_bi];
                let (_, mbs, mbe) = blocks[merge_bi];
                if !(be <= tbs && tbe <= mbs) {
                    return None;
                }
                if refs.get(&merge_lbl).copied().unwrap_or(0) != 3 + phi_refs.get(&merge_lbl).copied().unwrap_or(0) {
                    return None;
                }
                let (align_mask, load_off_id, ti) = if tbe - tbs == 6 {
                    (None, off_id, tbs + 1)
                } else if tbe - tbs == 7 && insts[tbs + 1].op == OP_BITWISE_AND {
                    let ao = ops_of(&w, insts[tbs + 1]);
                    if ao.len() != 4 || ao[0] != meta.u32_ty {
                        return None;
                    }
                    let m_id = if ao[2] == off_id {
                        ao[3]
                    } else if ao[3] == off_id {
                        ao[2]
                    } else {
                        return None;
                    };
                    let &mask = meta.const_u32.get(&m_id)?;
                    let align = (!mask).checked_add(1)?;
                    if align < 2 || !align.is_power_of_two() {
                        return None;
                    }
                    (Some(mask), ao[1], tbs + 2)
                } else {
                    return None;
                };
                let (iu, ia, ip, il, ib) = (insts[ti], insts[ti + 1], insts[ti + 2], insts[ti + 3], insts[ti + 4]);
                if iu.op != OP_UCONVERT || ia.op != OP_IADD || ip.op != OP_CONVERT_U_TO_PTR || il.op != OP_LOAD || ib.op != OP_BRANCH {
                    return None;
                }
                if ops_of(&w, ib)[0] != merge_lbl {
                    return None;
                }
                let (uo, ao, po, lo) = (ops_of(&w, iu), ops_of(&w, ia), ops_of(&w, ip), ops_of(&w, il));
                if uo[0] != meta.u64_ty || uo[2] != load_off_id || ao[0] != meta.u64_ty {
                    return None;
                }
                let base_u64 = if ao[3] == uo[1] {
                    ao[2]
                } else if ao[2] == uo[1] {
                    ao[3]
                } else {
                    return None;
                };
                let ptr_ty = po[0];
                if extra.psb_ptr.get(&ptr_ty).copied() != Some(lo[0]) || po[2] != ao[1] || lo[2] != po[1] {
                    return None;
                }
                let align = if lo.len() >= 5 && lo[3] == memory_access::ALIGNED { lo[4] } else if lo.len() == 3 { 0 } else { return None };
                let (val_ty, load_res) = (lo[0], lo[1]);
                let (elem_ty, lanes, ty_bytes) = type_layout(val_ty, &meta, &extra)?;
                if ty_bytes != width {
                    return None;
                }
                if mbs + 2 >= mbe || insts[mbs + 1].op != OP_PHI || insts[mbs + 2].op == OP_PHI {
                    return None;
                }
                let phio = ops_of(&w, insts[mbs + 1]);
                if phio.len() != 6 || phio[0] != val_ty {
                    return None;
                }
                let (lv, zv) = if phio[3] == then_lbl && phio[5] == hdr_lbl {
                    (phio[2], phio[4])
                } else if phio[5] == then_lbl && phio[3] == hdr_lbl {
                    (phio[4], phio[2])
                } else {
                    return None;
                };
                if lv != load_res || !extra.is_zero.contains(&zv) {
                    return None;
                }
                let phi_id = phio[1];
                let (base_id, coff) = peel_base(off_id, &w, &def_inst, &meta);
                if u64::from(coff) + u64::from(width) > u64::from(u32::MAX) {
                    return None;
                }
                if let Some(mask) = align_mask
                    && (coff & !mask) != 0
                {
                    return None;
                }
                let mut lane_out: Vec<(Option<u32>, Option<u32>)> = vec![(None, None); lanes as usize];
                let mut ext_lane: HashMap<u32, u32> = HashMap::new();
                let mut unpack_ids = Vec::new();
                let mut has_tail_mask = false;
                let mut cur = mbs + 2;
                while cur < mbe {
                    let ins = insts[cur];
                    let o = ops_of(&w, ins);
                    if ins.op == OP_COMPOSITE_EXTRACT && o.len() == 4 && o[0] == elem_ty && o[2] == phi_id {
                        let lane = o[3];
                        if lane < lanes && lane_out[lane as usize].0.is_none() {
                            lane_out[lane as usize].0 = Some(o[1]);
                            ext_lane.insert(o[1], lane);
                            unpack_ids.push(o[1]);
                            cur += 1;
                            continue;
                        }
                    }
                    if ins.op == OP_SELECT
                        && o.len() == 5
                        && o[0] == elem_ty
                        && extra.is_zero.contains(&o[4])
                        && let Some(&lane) = ext_lane.get(&o[3])
                        && lane_out[lane as usize].1.is_none()
                        && is_tail_mask_for(o[2], len_id, off_id, lane, width, &w, &def_inst, &meta)
                    {
                        lane_out[lane as usize].1 = Some(o[1]);
                        has_tail_mask = true;
                        unpack_ids.push(o[1]);
                        cur += 1;
                        continue;
                    }
                    break;
                }
                if has_tail_mask {
                    let ext_count = lane_out.iter().filter(|x| x.0.is_some()).count() as u32;
                    if val_uses.get(&phi_id).copied().unwrap_or(0) != ext_count {
                        return None;
                    }
                    for &(ex, sel) in &lane_out {
                        if let (Some(e), Some(_)) = (ex, sel)
                            && val_uses.get(&e).copied().unwrap_or(0) != 1
                        {
                            return None;
                        }
                    }
                }
                Some(DynLoad {
                    key: ChainKey { base_u64, len_id, reach_id, base_id, align_mask },
                    coff,
                    width,
                    val_ty,
                    ptr_ty,
                    elem_ty,
                    lanes,
                    align,
                    hdr_lbl,
                    merge_lbl,
                    sm_idx: be - 2,
                    merge_range: (mbs, mbe),
                    phi_id,
                    after_unpack_idx: cur,
                    lane_out,
                    has_tail_mask,
                    unpack_ids,
                })
            };

            let mut bi_scan = 0usize;
            let mut found = None;
            while bi_scan < blocks.len() {
                if let Some(done_lbl) = coalesced_slow_done(blocks[bi_scan].0) {
                    if let Some(&done_bi) = lbl_to_bi.get(&done_lbl)
                        && done_bi > bi_scan
                    {
                        bi_scan = done_bi;
                    } else {
                        bi_scan += 1;
                    }
                    continue;
                }
                let Some(first) = try_diamond(bi_scan) else {
                    bi_scan += 1;
                    continue;
                };
                let mut chain = vec![first];
                let mut hoisted_seps: Vec<usize> = Vec::new();
                let mut forbidden: HashSet<u32> = HashSet::new();
                forbidden.insert(chain[0].phi_id);
                forbidden.extend(chain[0].unpack_ids.iter().copied());
                let mut cur_merge_bi = lbl_to_bi[&chain[0].merge_lbl];
                let mut cur_after = chain[0].after_unpack_idx;
                loop {
                    let (m_lbl, _, m_be) = blocks[cur_merge_bi];
                    if refs.get(&m_lbl).copied().unwrap_or(0) != 3 + phi_refs.get(&m_lbl).copied().unwrap_or(0) {
                        break;
                    }
                    if m_be < cur_after + 2 {
                        break;
                    }
                    if insts[m_be - 2].op != OP_SELECTION_MERGE || insts[m_be - 1].op != OP_BRANCH_CONDITIONAL {
                        break;
                    }
                    let sep_end = m_be - 2;
                    let mut tmp_seps = Vec::new();
                    let mut ok_seps = true;
                    #[allow(clippy::needless_range_loop)] for idx in cur_after..sep_end {
                        let ins = insts[idx];
                        if !is_hoistable_sep(ins.op) {
                            ok_seps = false;
                            break;
                        }
                        let o = ops_of(&w, ins);
                        let start = if ins.op == OP_EXT_INST { 4 } else { 2 };
                        if o.get(start..).unwrap_or(&[]).iter().any(|id| forbidden.contains(id)) {
                            ok_seps = false;
                            break;
                        }
                        tmp_seps.push(idx);
                    }
                    if !ok_seps {
                        break;
                    }
                    let Some(next) = try_diamond(cur_merge_bi) else { break };
                    if next.key != chain[0].key {
                        break;
                    }
                    hoisted_seps.extend(tmp_seps);
                    forbidden.insert(next.phi_id);
                    forbidden.extend(next.unpack_ids.iter().copied());
                    cur_merge_bi = lbl_to_bi[&next.merge_lbl];
                    cur_after = next.after_unpack_idx;
                    chain.push(next);
                }
                if chain.len() < 2 {
                    bi_scan += 1;
                    continue;
                }
                let max_end_u64 = chain
                    .iter()
                    .map(|d| u64::from(d.coff) + u64::from(d.width))
                    .max()
                    .unwrap_or(0);
                if max_end_u64 < 2 || max_end_u64 > u64::from(u32::MAX) {
                    bi_scan += 1;
                    continue;
                }
                found = Some((chain, hoisted_seps));
                break;
            }
            found
        };
        if let Some((chain, hoisted_seps)) = chosen
            && let Some(full) = emit_chain(
                &w,
                &insts,
                fstart,
                fend,
                &chain,
                &hoisted_seps,
                &mut meta,
                &extra,
                &mut bound,
                &mut new_consts,
            )
        {
            return Some(to_bytes(&full));
        }
    }
    None
}
