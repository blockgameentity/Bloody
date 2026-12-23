//! Fast/slow CFG emission for `guard_dyn_coalesce`.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::memory_access;
use victory_spirv::opt::rewrite_uses;

use super::guard_dyn_match::{
    DynLoad, ExtraMeta, OP_BITCAST, OP_BITWISE_AND, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_CONVERT_U_TO_PTR, OP_IADD, OP_LOAD, OP_PHI, OP_UCONVERT,
};
use super::guard_spv::{
    GLSL_UMAX, GLSL_UMIN, Inst, ModMeta, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_EXT_INST, OP_ISUB,
    OP_LABEL, OP_SELECT, OP_SELECTION_MERGE, OP_SWITCH, OP_UGT_EQ, OP_ULT, encode,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_chain(
    w: &[u32],
    insts: &[Inst],
    fstart: usize,
    fend: usize,
    chain: &[DynLoad],
    hoisted_seps: &[usize],
    meta: &mut ModMeta,
    extra: &ExtraMeta,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
) -> Option<Vec<u32>> {
    let max_end_u64 = chain.iter().map(|d| u64::from(d.coff) + u64::from(d.width)).max()?;
    if max_end_u64 < 2 || max_end_u64 > u64::from(u32::MAX) {
        return None;
    }
    let max_end = max_end_u64 as u32;
    let key = chain[0].key;
    let base_is_u32 = extra.res_ty.get(&key.base_id).copied() == Some(meta.u32_ty);

    let (fast_lbl, slow_lbl, done_lbl) = (*bound, *bound + 1, *bound + 2);
    *bound += 3;

    let mut pre: Vec<Vec<u32>> = Vec::new();
    for &sidx in hoisted_seps {
        pre.push(w[insts[sidx].at..insts[sidx].at + insts[sidx].len].to_vec());
    }
    let base_u32 = if base_is_u32 {
        key.base_id
    } else {
        let id = *bound;
        *bound += 1;
        pre.push(encode(OP_BITCAST, &[meta.u32_ty, id, key.base_id]));
        id
    };
    let m_lr = if meta.glsl_id != 0 {
        let id = *bound;
        *bound += 1;
        pre.push(encode(
            OP_EXT_INST,
            &[meta.u32_ty, id, meta.glsl_id, GLSL_UMIN, key.len_id, key.reach_id],
        ));
        id
    } else {
        let (cmp, id) = (*bound, *bound + 1);
        *bound += 2;
        pre.push(encode(OP_ULT, &[meta.bool_ty, cmp, key.len_id, key.reach_id]));
        pre.push(encode(OP_SELECT, &[meta.u32_ty, id, cmp, key.len_id, key.reach_id]));
        id
    };
    let em1 = meta.u32_const(max_end - 1, bound, new_consts);
    let m_lim = if meta.glsl_id != 0 {
        let (cap, lim) = (*bound, *bound + 1);
        *bound += 2;
        pre.push(encode(OP_EXT_INST, &[meta.u32_ty, cap, meta.glsl_id, GLSL_UMAX, m_lr, em1]));
        pre.push(encode(OP_ISUB, &[meta.u32_ty, lim, cap, em1]));
        lim
    } else {
        let ec = meta.u32_const(max_end, bound, new_consts);
        let zc = meta.u32_const(0, bound, new_consts);
        let (okr, sub, lim) = (*bound, *bound + 1, *bound + 2);
        *bound += 3;
        pre.push(encode(OP_UGT_EQ, &[meta.bool_ty, okr, m_lr, ec]));
        pre.push(encode(OP_ISUB, &[meta.u32_ty, sub, m_lr, em1]));
        pre.push(encode(OP_SELECT, &[meta.u32_ty, lim, okr, sub, zc]));
        lim
    };
    let ok_all = *bound;
    *bound += 1;
    pre.push(encode(OP_ULT, &[meta.bool_ty, ok_all, base_u32, m_lim]));
    pre.push(encode(OP_SELECTION_MERGE, &[done_lbl, 0]));
    pre.push(encode(OP_BRANCH_CONDITIONAL, &[ok_all, fast_lbl, slow_lbl]));

    // Fast block: single base pointer + straight-line loads.
    let mut fast: Vec<Vec<u32>> = vec![encode(OP_LABEL, &[fast_lbl])];
    let fast_off = if let Some(mask) = key.align_mask {
        let mask_id = meta.u32_const(mask, bound, new_consts);
        let aligned = *bound;
        *bound += 1;
        fast.push(encode(OP_BITWISE_AND, &[meta.u32_ty, aligned, base_u32, mask_id]));
        aligned
    } else {
        base_u32
    };
    let (base_u64_ext, ptr_base) = (*bound, *bound + 1);
    *bound += 2;
    fast.push(encode(OP_UCONVERT, &[meta.u64_ty, base_u64_ext, fast_off]));
    fast.push(encode(OP_IADD, &[meta.u64_ty, ptr_base, key.base_u64, base_u64_ext]));
    let mut fast_res = Vec::with_capacity(chain.len());
    for d in chain {
        let addr = if d.coff == 0 {
            ptr_base
        } else {
            let c64 = meta.u64_const(u64::from(d.coff), bound, new_consts);
            let a = *bound;
            *bound += 1;
            fast.push(encode(OP_IADD, &[meta.u64_ty, a, ptr_base, c64]));
            a
        };
        let (ptr, lv) = (*bound, *bound + 1);
        *bound += 2;
        fast.push(encode(OP_CONVERT_U_TO_PTR, &[d.ptr_ty, ptr, addr]));
        if d.align != 0 {
            fast.push(encode(OP_LOAD, &[d.val_ty, lv, ptr, memory_access::ALIGNED, d.align]));
        } else {
            fast.push(encode(OP_LOAD, &[d.val_ty, lv, ptr]));
        }
        fast_res.push(lv);
    }
    fast.push(encode(OP_BRANCH, &[done_lbl]));

    // Slow tail at end of last_merge: construct masked vector for any vector load with tail masks.
    let last = chain.last().unwrap();
    let last_merge_lbl = last.merge_lbl;
    let mut slow_tail: Vec<Vec<u32>> = Vec::new();
    let mut done: Vec<Vec<u32>> = vec![encode(OP_LABEL, &[done_lbl])];
    let mut ext_remap: HashMap<u32, u32> = HashMap::new();
    let mut slow_phi_remap: HashMap<u32, u32> = HashMap::new();
    let mut done_after_phis: Vec<Vec<u32>> = Vec::new();
    for (d, &fv) in chain.iter().zip(&fast_res) {
        let slow_val = if d.has_tail_mask {
            let mut comps = Vec::with_capacity(d.lanes as usize);
            for lane in 0..d.lanes {
                let (ex, sel) = d.lane_out[lane as usize];
                if let Some(s) = sel {
                    comps.push(s);
                } else if let Some(e) = ex {
                    comps.push(e);
                } else {
                    let e = *bound;
                    *bound += 1;
                    slow_tail.push(encode(OP_COMPOSITE_EXTRACT, &[d.elem_ty, e, d.phi_id, lane]));
                    comps.push(e);
                }
            }
            let cv = *bound;
            *bound += 1;
            let mut ops = vec![d.val_ty, cv];
            ops.extend(comps);
            slow_tail.push(encode(OP_COMPOSITE_CONSTRUCT, &ops));
            cv
        } else {
            d.phi_id
        };
        let dp = *bound;
        *bound += 1;
        done.push(encode(OP_PHI, &[d.val_ty, dp, fv, fast_lbl, slow_val, last_merge_lbl]));
        if !d.has_tail_mask {
            slow_phi_remap.insert(d.phi_id, dp);
        }
        for lane in 0..d.lanes {
            let (ex, sel) = d.lane_out[lane as usize];
            if ex.is_some() || sel.is_some() {
                let de = *bound;
                *bound += 1;
                done_after_phis.push(encode(OP_COMPOSITE_EXTRACT, &[d.elem_ty, de, dp, lane]));
                if let Some(s) = sel {
                    ext_remap.insert(s, de);
                } else if let Some(e) = ex {
                    ext_remap.insert(e, de);
                }
            }
        }
    }
    done.extend(done_after_phis);
    slow_tail.push(encode(OP_BRANCH, &[done_lbl]));

    // Build rewritten instruction stream (rewriting outside uses only).
    let skip_set: HashSet<usize> = hoisted_seps.iter().copied().collect();
    let slow_start_idx = chain[0].sm_idx;
    let slow_end_idx = last.after_unpack_idx;
    let last_merge_end = last.merge_range.1;
    let first_hdr_lbl = chain[0].hdr_lbl;
    let first_merge_phi_idx = chain[0].merge_range.0 + 1;
    let remap_id = |id: u32| {
        ext_remap
            .get(&id)
            .or_else(|| slow_phi_remap.get(&id))
            .copied()
            .unwrap_or(id)
    };

    let mut fn_out = Vec::with_capacity(w.len());
    for (idx, &ins) in insts.iter().enumerate() {
        if idx == meta.first_fn_inst {
            for c in new_consts.iter() {
                fn_out.extend_from_slice(c);
            }
        }
        if skip_set.contains(&idx) {
            continue;
        }
        if idx == slow_start_idx {
            for x in &pre {
                fn_out.extend_from_slice(x);
            }
            for x in &fast {
                fn_out.extend_from_slice(x);
            }
            fn_out.extend_from_slice(&encode(OP_LABEL, &[slow_lbl]));
        }
        if idx == slow_end_idx {
            for x in &slow_tail {
                fn_out.extend_from_slice(x);
            }
            for x in &done {
                fn_out.extend_from_slice(x);
            }
        }
        let mut words = w[ins.at..ins.at + ins.len].to_vec();
        if idx == first_merge_phi_idx && ins.op == OP_PHI {
            for pair in words[3..].chunks_exact_mut(2) {
                if pair[1] == first_hdr_lbl {
                    pair[1] = slow_lbl;
                }
            }
        } else if idx >= slow_end_idx && idx < last_merge_end {
            let _ = rewrite_uses(ins.op as u16, &mut words[1..], remap_id);
        } else if idx >= fstart && idx <= fend && (idx < slow_start_idx || idx >= last_merge_end) {
            if ins.op == OP_PHI {
                for pair in words[3..].chunks_exact_mut(2) {
                    if pair[1] == last_merge_lbl {
                        pair[1] = done_lbl;
                    }
                    pair[0] = remap_id(pair[0]);
                }
            } else if ins.op == OP_SWITCH && words.len() >= 2 {
                words[1] = remap_id(words[1]);
            } else {
                let _ = rewrite_uses(ins.op as u16, &mut words[1..], remap_id);
            }
        }
        fn_out.extend_from_slice(&words);
    }
    let mut full = Vec::with_capacity(5 + fn_out.len());
    full.extend_from_slice(&w[..5]);
    full[3] = *bound;
    full.extend_from_slice(&fn_out);
    Some(full)
}
