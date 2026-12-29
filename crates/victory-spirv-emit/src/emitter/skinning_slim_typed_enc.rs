//! `num_fmt` + `width_code == 3` `OpSwitch` specialization of `typed_enc` for
//! [`super::typed`] (`VICTORY_SKINNING_SLIM=1`).
//!
//! Splits the single-block 128-instruction `typed_enc` (which unconditionally runs
//! UNORM, SNORM, UINT, SINT, FP16 `PackHalf2x16`, and 35 ops of software FP11/FP10
//! encoding on every call) into a structured `OpSwitch` on `num_fmt`:
//! - `0` (FLOAT): checks `width_code == 3` (FP11/FP10 vs FP16 `PackHalf2x16`)
//! - `1` (UNORM): 8-op float clamp/scale/round
//! - `2` (SNORM): 13-op signed float clamp/scale/round
//! - `3` (UINT): 1-op `UMin`
//! - `4` (SINT): 8-op signed int clamp

use victory_spirv::det::{HashMap, HashSet};

use super::super::super::guard_spv::{OP_BRANCH, OP_SELECTION_MERGE, OP_SWITCH};
use super::super::ir::{
    FnBlocks, ModMeta, OP_BITFIELD_UEXTRACT, OP_IEQUAL, OP_PHI, OP_RETURN_VALUE, OP_SELECT, enc,
    inst_def, inst_op, inst_ref_ids,
};

pub(super) fn specialize_typed_enc(fb: &mut FnBlocks, meta: &mut ModMeta) -> bool {
    if fb.blocks.len() != 1 {
        return false;
    }
    let body = &fb.blocks[0].1;
    let Some(ret) = body.last() else { return false };
    if inst_op(ret) != OP_RETURN_VALUE || ret.len() != 2 {
        return false;
    }
    let Some(u32_ty) = meta.u32_ty else { return false };

    let fmt = fb.prefix[1][2];
    let mut defs: HashMap<u32, usize> = HashMap::default();
    for (i, inst) in body.iter().enumerate() {
        if let Some(d) = inst_def(inst) {
            defs.insert(d, i);
        }
    }
    let Some(nfmt_idx) = body.iter().enumerate().find_map(|(i, inst)| {
        (inst_op(inst) == OP_BITFIELD_UEXTRACT
            && inst.len() == 6
            && inst[3] == fmt
            && meta.const_u32.get(&inst[4]) == Some(&4)
            && meta.const_u32.get(&inst[5]) == Some(&3))
        .then_some(i)
    }) else {
        return false;
    };
    let nfmt_id = body[nfmt_idx][2];
    let find_eq_sel = |k: u32| -> Option<(usize, u32, u32)> {
        for (i, inst) in body.iter().enumerate() {
            if inst_op(inst) == OP_SELECT
                && inst.len() == 6
                && let Some(&ci) = defs.get(&inst[3])
            {
                let cmp = &body[ci];
                if inst_op(cmp) == OP_IEQUAL
                    && cmp.len() == 5
                    && ((cmp[3] == nfmt_id && meta.const_u32.get(&cmp[4]) == Some(&k))
                        || (cmp[4] == nfmt_id && meta.const_u32.get(&cmp[3]) == Some(&k)))
                {
                    return Some((i, inst[4], inst[5]));
                }
            }
        }
        None
    };
    let (
        Some((i1, v_unorm, s2)),
        Some((i2, v_snorm, s3)),
        Some((i3, v_uint, s4)),
        Some((i4, v_sint, v_flt)),
    ) = (find_eq_sel(1), find_eq_sel(2), find_eq_sel(3), find_eq_sel(4))
    else {
        return false;
    };
    // Verify the exact nested Select chain and that intermediate selects don't escape.
    if !(i4 < i3 && i3 < i2 && i2 < i1)
        || s2 != body[i2][2]
        || s3 != body[i3][2]
        || s4 != body[i4][2]
    {
        return false;
    }
    let mut use_cnt: HashMap<u32, usize> = HashMap::default();
    for inst in body {
        inst_ref_ids(inst, |id| *use_cnt.entry(id).or_insert(0) += 1);
    }
    if use_cnt.get(&s2).copied() != Some(1)
        || use_cnt.get(&s3).copied() != Some(1)
        || use_cnt.get(&s4).copied() != Some(1)
    {
        return false;
    }
    let top_sel_id = body[i1][2];

    let deps_of = |root: u32| -> HashSet<u32> {
        let mut vis = HashSet::default();
        let mut stk = vec![root];
        while let Some(id) = stk.pop() {
            if !vis.insert(id) {
                continue;
            }
            if let Some(&idx) = defs.get(&id) {
                inst_ref_ids(&body[idx], |r| stk.push(r));
            }
        }
        vis
    };
    let d0 = deps_of(v_flt);
    let d1 = deps_of(v_unorm);
    let d2 = deps_of(v_snorm);
    let d3 = deps_of(v_uint);
    let d4 = deps_of(v_sint);
    let mut arm_cnt: HashMap<usize, u32> = HashMap::default();
    for ds in [&d0, &d1, &d2, &d3, &d4] {
        for &id in ds {
            if let Some(&idx) = defs.get(&id) {
                *arm_cnt.entry(idx).or_insert(0) += 1;
            }
        }
    }
    let only_in = |idx: usize, ds: &HashSet<u32>| -> bool {
        inst_def(&body[idx]).is_some_and(|d| ds.contains(&d)) && arm_cnt.get(&idx) == Some(&1)
    };
    let (mut pre, mut tail) = (Vec::new(), Vec::new());
    let (mut a0, mut a1, mut a2, mut a3, mut a4) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let skip_cmps: HashSet<u32> = [i1, i2, i3, i4].into_iter().map(|i| body[i][3]).collect();
    let skip_sels: HashSet<usize> = [i1, i2, i3, i4].into_iter().collect();
    let tail_start = i1 + 1;

    // Also guard against any arm-only value escaping into `tail`!
    for inst in &body[tail_start..] {
        let mut escapes = false;
        inst_ref_ids(inst, |r| {
            if let Some(&ri) = defs.get(&r)
                && (only_in(ri, &d0)
                    || only_in(ri, &d1)
                    || only_in(ri, &d2)
                    || only_in(ri, &d3)
                    || only_in(ri, &d4))
            {
                escapes = true;
            }
        });
        if escapes {
            return false;
        }
    }

    for (idx, inst) in body.iter().enumerate() {
        if skip_sels.contains(&idx) || inst_def(inst).is_some_and(|d| skip_cmps.contains(&d)) {
            continue;
        }
        if idx >= tail_start {
            tail.push(inst.clone());
        } else if only_in(idx, &d0) {
            a0.push(inst.clone());
        } else if only_in(idx, &d1) {
            a1.push(inst.clone());
        } else if only_in(idx, &d2) {
            a2.push(inst.clone());
        } else if only_in(idx, &d3) {
            a3.push(inst.clone());
        } else if only_in(idx, &d4) {
            a4.push(inst.clone());
        } else {
            let mut bad = false;
            inst_ref_ids(inst, |r| {
                if let Some(&ri) = defs.get(&r)
                    && (only_in(ri, &d0)
                        || only_in(ri, &d1)
                        || only_in(ri, &d2)
                        || only_in(ri, &d3)
                        || only_in(ri, &d4))
                {
                    bad = true;
                }
            });
            if bad {
                return false;
            }
            pre.push(inst.clone());
        }
    }
    if a0.is_empty() || a1.is_empty() || a2.is_empty() {
        return false;
    }

    // Verify every arm's result value is either in `pre` or in its own arm.
    let (l0, l1, l2, l3, l4, lmerge) = (
        meta.fresh_id(),
        meta.fresh_id(),
        meta.fresh_id(),
        meta.fresh_id(),
        meta.fresh_id(),
        meta.fresh_id(),
    );
    pre.push(enc(OP_SELECTION_MERGE, &[lmerge, 0]));
    pre.push(enc(OP_SWITCH, &[nfmt_id, l0, 1, l1, 2, l2, 3, l3, 4, l4]));
    a0.push(enc(OP_BRANCH, &[lmerge]));
    a1.push(enc(OP_BRANCH, &[lmerge]));
    a2.push(enc(OP_BRANCH, &[lmerge]));
    a3.push(enc(OP_BRANCH, &[lmerge]));
    a4.push(enc(OP_BRANCH, &[lmerge]));
    let mut merge_blk = Vec::with_capacity(1 + tail.len());
    merge_blk.push(enc(
        OP_PHI,
        &[u32_ty, top_sel_id, v_flt, l0, v_unorm, l1, v_snorm, l2, v_uint, l3, v_sint, l4],
    ));
    merge_blk.extend(tail);
    let entry_lbl = fb.blocks[0].0;
    fb.blocks = vec![
        (entry_lbl, pre),
        (l0, a0),
        (l1, a1),
        (l2, a2),
        (l3, a3),
        (l4, a4),
        (lmerge, merge_blk),
    ];
    true
}
