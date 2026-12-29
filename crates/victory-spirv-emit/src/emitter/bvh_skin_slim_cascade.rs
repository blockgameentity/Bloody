//! Control-flow simplifications for [`super::bvh_skin_slim`]:
//! 1. **Bit-propagation diamond cascade collapse** (`collapse_bit_cascades`):
//!    Collapses chains of diamonds emitted by `s_cbranch_execz` / EXEC-mask flag
//!    reconstruction:
//!    ```text
//!    if ((x & (1 << k)) == 0) y = x & ~(1 << m); else y = x | (1 << m);
//!    // ... followed only by a test of (y & (1 << m)) == 0
//!    ```
//!    into a direct test on bit `k` of `x` (preserving exact polarity), eliminating
//!    all 16 diamonds (48 basic blocks, 16 branches, 16 phis) in all 4 BVH skinning
//!    shaders (`b5cb7235`, `66061e8b`, `90ca9ea3`, `41fa1c8d`).
//! 2. **Redundant duplicate loop-exit counter elimination** (`fold_dup_loop_caps`):
//!    When a loop maintains two identical `OpPhi(0, cur + 1)` counters only checked
//!    in `(a > c1) || (b > c2)` with `c1 <= c2`, collapses the check to `a > c1`.

use std::collections::HashMap;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, find_functions,
};
use super::ir::{
    FnBlocks, ModMeta, OP_BITWISE_AND, OP_BITWISE_OR, OP_IADD, OP_IEQUAL, OP_INOT_EQ,
    OP_LOGICAL_OR, OP_PHI, OP_UGT, enc, inst_def, inst_op, inst_ref_ids,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CascadeStats {
    pub(super) stages_collapsed: usize,
    pub(super) dup_caps_folded: usize,
}

impl CascadeStats {
    pub(super) fn any(self) -> bool {
        self.stages_collapsed > 0 || self.dup_caps_folded > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.stages_collapsed += o.stages_collapsed;
        self.dup_caps_folded += o.dup_caps_folded;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, CascadeStats)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut stats = CascadeStats::default();
    let mut fn_words = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        let mut fb = FnBlocks::split(&w, &insts[fs..=fe])?;
        let s1 = collapse_bit_cascades(&mut fb, &meta);
        let s2 = fold_dup_loop_caps(&mut fb, &meta);
        if s1 > 0 || s2 > 0 {
            fb.prune_unreachable();
        }
        stats.stages_collapsed += s1;
        stats.dup_caps_folded += s2;
        fn_words.push(fb.into_words());
    }
    stats.any().then(|| (meta.finish(fn_words), stats))
}

struct StageMatch {
    /// Block index of the diamond head.
    head_idx: usize,
    /// Block index of the true/zero-bit arm and false/one-bit arm.
    zero_arm: usize,
    one_arm: usize,
    /// Block index of the merge block containing `dst_phi`.
    merge_idx: usize,
    /// Source value being tested.
    src_val: u32,
    /// Source bit mask (single bit `1 << k`).
    src_mask: u32,
    /// Destination phi result ID in `merge_idx`.
    dst_phi: u32,
    /// Destination bit mask (single bit `1 << m`).
    dst_mask: u32,
    /// `true` if `dst_bit == !src_bit`, `false` if `dst_bit == src_bit`.
    inverted: bool,
}

fn count_uses(fb: &FnBlocks) -> HashMap<u32, usize> {
    let mut uses = HashMap::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            inst_ref_ids(inst, |id| *uses.entry(id).or_insert(0) += 1);
        }
    }
    uses
}

fn single_bit(v: u32) -> bool {
    v != 0 && v.is_power_of_two()
}

fn match_bit_arm(
    body: &[Vec<u32>],
    src_val: u32,
    meta: &ModMeta,
) -> Option<(u32, u32, bool)> {
    // Expect exactly 2 instructions: bit op + OpBranch.
    if body.len() != 2 || inst_op(&body[1]) != OP_BRANCH {
        return None;
    }
    let op = inst_op(&body[0]);
    if body[0].len() != 5 {
        return None;
    }
    let def = body[0][2];
    let (a, b) = (body[0][3], body[0][4]);
    let (other, cval) = if a == src_val {
        (a, meta.const_u32.get(&b).copied()?)
    } else if b == src_val {
        (b, meta.const_u32.get(&a).copied()?)
    } else {
        return None;
    };
    debug_assert_eq!(other, src_val);
    if op == OP_BITWISE_OR && single_bit(cval) {
        Some((def, cval, true)) // sets bit
    } else if op == OP_BITWISE_AND && single_bit(!cval) {
        Some((def, !cval, false)) // clears bit
    } else {
        None
    }
}

fn match_stage(
    fb: &FnBlocks,
    head_idx: usize,
    l2i: &HashMap<u32, usize>,
    pred_count: &[usize],
    meta: &ModMeta,
    uses: &HashMap<u32, usize>,
) -> Option<StageMatch> {
    let (_, hbody) = &fb.blocks[head_idx];
    let len = hbody.len();
    if len < 4 {
        return None;
    }
    let term = &hbody[len - 1];
    let merge = &hbody[len - 2];
    let cmp = &hbody[len - 3];
    let and = &hbody[len - 4];
    if inst_op(term) != OP_BRANCH_CONDITIONAL
        || inst_op(merge) != OP_SELECTION_MERGE
        || inst_op(cmp) != OP_IEQUAL
        || inst_op(and) != OP_BITWISE_AND
        || term.len() != 4
        || cmp.len() != 5
        || and.len() != 5
    {
        return None;
    }
    let cond = term[1];
    if cmp[2] != cond {
        return None;
    }
    let and_res = and[2];
    let (c_zero, tested) = if cmp[3] == and_res {
        (cmp[4], cmp[3])
    } else if cmp[4] == and_res {
        (cmp[3], cmp[4])
    } else {
        return None;
    };
    if tested != and_res || meta.const_u32.get(&c_zero) != Some(&0) {
        return None;
    }
    let (src_val, src_mask) = if let Some(&m) = meta.const_u32.get(&and[4]) {
        (and[3], m)
    } else if let Some(&m) = meta.const_u32.get(&and[3]) {
        (and[4], m)
    } else {
        return None;
    };
    if !single_bit(src_mask) {
        return None;
    }
    let merge_lbl = merge[1];
    let zero_lbl = term[2];
    let one_lbl = term[3];
    let merge_idx = *l2i.get(&merge_lbl)?;
    let zero_arm = *l2i.get(&zero_lbl)?;
    let one_arm = *l2i.get(&one_lbl)?;
    if zero_arm == one_arm || zero_arm == merge_idx || one_arm == merge_idx {
        return None;
    }
    if pred_count[zero_arm] != 1 || pred_count[one_arm] != 1 || pred_count[merge_idx] != 2 {
        return None;
    }
    let (z_def, z_mask, z_sets) = match_bit_arm(&fb.blocks[zero_arm].1, src_val, meta)?;
    let (o_def, o_mask, o_sets) = match_bit_arm(&fb.blocks[one_arm].1, src_val, meta)?;
    if z_mask != o_mask || z_sets == o_sets {
        return None;
    }
    if fb.blocks[zero_arm].1[1][1] != merge_lbl || fb.blocks[one_arm].1[1][1] != merge_lbl {
        return None;
    }
    // Merge block must begin with a single OpPhi combining z_def and o_def.
    let mbody = &fb.blocks[merge_idx].1;
    let first = mbody.first()?;
    if inst_op(first) != OP_PHI || first.len() != 7 {
        return None;
    }
    if mbody.get(1).is_some_and(|i| inst_op(i) == OP_PHI) {
        return None;
    }
    let dst_phi = first[2];
    let pair_ok = |v: u32, l: u32| {
        (v == z_def && l == zero_lbl) || (v == o_def && l == one_lbl)
    };
    if !pair_ok(first[3], first[4]) || !pair_ok(first[5], first[6]) {
        return None;
    }
    // Intermediate values must not escape the stage.
    if uses.get(&cond).copied().unwrap_or(0) != 1
        || uses.get(&and_res).copied().unwrap_or(0) != 1
        || uses.get(&z_def).copied().unwrap_or(0) != 1
        || uses.get(&o_def).copied().unwrap_or(0) != 1
    {
        return None;
    }
    // And dst_phi must ONLY be tested via `OpBitwiseAnd dst_phi dst_mask` -> `OpIEqual/INotEqual 0`.
    let mlen = mbody.len();
    if mlen < 4 {
        return None;
    }
    let m_and = mbody.iter().find(|i| {
        inst_op(i) == OP_BITWISE_AND
            && i.len() == 5
            && ((i[3] == dst_phi && meta.const_u32.get(&i[4]) == Some(&z_mask))
                || (i[4] == dst_phi && meta.const_u32.get(&i[3]) == Some(&z_mask)))
    })?;
    let m_and_res = m_and[2];
    // Allow dst_phi to be used by m_and, AND (if merge itself is another stage)
    // by the two arms of that stage — wait: we collapse bottom-up (from the LAST
    // stage backwards), so by the time we reach stage k, stage k-1 is already gone
    // and dst_phi has EXACTLY 1 use (m_and)!
    if uses.get(&dst_phi).copied().unwrap_or(0) != 1 {
        return None;
    }
    // Verify m_and is only compared against 0 by IEq/INe.
    let m_cmp_ok = mbody.iter().any(|i| {
        let op = inst_op(i);
        (op == OP_IEQUAL || op == OP_INOT_EQ)
            && i.len() == 5
            && ((i[3] == m_and_res && meta.const_u32.get(&i[4]) == Some(&0))
                || (i[4] == m_and_res && meta.const_u32.get(&i[3]) == Some(&0)))
    });
    if !m_cmp_ok || uses.get(&m_and_res).copied().unwrap_or(0) != 1 {
        return None;
    }
    let inverted = z_sets && !o_sets;
    Some(StageMatch {
        head_idx,
        zero_arm,
        one_arm,
        merge_idx,
        src_val,
        src_mask,
        dst_phi,
        dst_mask: z_mask,
        inverted,
    })
}

fn collapse_bit_cascades(fb: &mut FnBlocks, meta: &ModMeta) -> usize {
    let mut total = 0usize;
    loop {
        let n = fb.blocks.len();
        let l2i: HashMap<u32, usize> =
            fb.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
        let mut pred_count = vec![0usize; n];
        for (_, body) in &fb.blocks {
            if let Some(term) = body.last() {
                for t in super::ir::term_succs(term) {
                    if let Some(&ti) = l2i.get(&t) {
                        pred_count[ti] += 1;
                    }
                }
            }
        }
        let uses = count_uses(fb);
        let mut found: Option<StageMatch> = None;
        for bi in (0..n).rev() {
            if let Some(m) = match_stage(fb, bi, &l2i, &pred_count, meta, &uses) {
                found = Some(m);
                break;
            }
        }
        let Some(m) = found else { break };

        let src_mask_id = match meta.u32_to_const.get(&m.src_mask).copied() {
            Some(id) => id,
            None => break,
        };
        let head_lbl = fb.blocks[m.head_idx].0;
        let merge_lbl = fb.blocks[m.merge_idx].0;

        // Grab and remove `and`, `cmp`, `merge`, `term` from head.
        let hbody = &mut fb.blocks[m.head_idx].1;
        let hlen = hbody.len();
        let saved_and = hbody[hlen - 4].clone();
        hbody.truncate(hlen - 4);
        // Move saved `and` right before the merge test? No: just emit it at head end and branch!
        let mut new_and = saved_and;
        // Ensure new_and tests (src_val & src_mask).
        new_and[3] = m.src_val;
        new_and[4] = src_mask_id;
        let new_and_res = new_and[2];
        hbody.push(new_and);
        hbody.push(enc(super::super::guard_spv::OP_BRANCH, &[merge_lbl]));

        // Rewrite merge block: remove dst_phi, replace m_and with new_and_res,
        // and flip IEq <-> INe if NOT inverted (Wait: check polarity carefully!).
        // Check:
        //   When src_bit == 0:
        //     inverted == false -> dst_bit == 0 -> (dst & dst_mask) == 0 is TRUE,
        //                          and (src & src_mask) == 0 is TRUE -> SAME polarity!
        //     inverted == true  -> dst_bit == 1 -> (dst & dst_mask) == 0 is FALSE,
        //                          and (src & src_mask) == 0 is TRUE -> FLIP polarity!
        let mbody = &mut fb.blocks[m.merge_idx].1;
        mbody.remove(0); // remove dst_phi
        let mut old_m_and_res = None;
        mbody.retain(|inst| {
            let is_m_and = inst_op(inst) == OP_BITWISE_AND
                && inst.len() == 5
                && ((inst[3] == m.dst_phi && meta.const_u32.get(&inst[4]) == Some(&m.dst_mask))
                    || (inst[4] == m.dst_phi && meta.const_u32.get(&inst[3]) == Some(&m.dst_mask)));
            if is_m_and {
                old_m_and_res = Some(inst[2]);
                false
            } else {
                true
            }
        });
        if let Some(old_res) = old_m_and_res {
            for inst in mbody.iter_mut() {
                let op = inst_op(inst);
                if (op == OP_IEQUAL || op == OP_INOT_EQ)
                    && inst.len() == 5
                    && ((inst[3] == old_res && meta.const_u32.get(&inst[4]) == Some(&0))
                        || (inst[4] == old_res && meta.const_u32.get(&inst[3]) == Some(&0)))
                {
                    let c0 = if inst[3] == old_res { inst[4] } else { inst[3] };
                    let new_op = if m.inverted {
                        if op == OP_IEQUAL { OP_INOT_EQ } else { OP_IEQUAL }
                    } else {
                        op
                    };
                    inst[0] = (inst[0] & 0xffff_0000) | new_op;
                    inst[3] = new_and_res;
                    inst[4] = c0;
                }
            }
        }

        // Wait: merge_idx now has single predecessor head_idx! Fuse head + merge
        // immediately so the next iteration sees the next stage as a single head block.
        let mut merged_tail = std::mem::take(&mut fb.blocks[m.merge_idx].1);
        fb.blocks[m.head_idx].1.pop(); // drop OpBranch merge_lbl
        fb.blocks[m.head_idx].1.append(&mut merged_tail);
        // Any references to merge_lbl in terminators/phis (none from outside, only
        // internal self-edge if merge_idx was a loop — shouldn't happen; rewrite safely).
        let lbl_map = HashMap::from([(merge_lbl, head_lbl)]);
        for (_, body) in &mut fb.blocks {
            for inst in body {
                super::ir::remap_labels(inst, &lbl_map);
            }
        }
        // Make zero_arm, one_arm, merge_idx unreachable (will be pruned).
        fb.blocks[m.zero_arm].1.clear();
        fb.blocks[m.zero_arm].1.push(enc(super::ir::OP_UNREACHABLE, &[]));
        fb.blocks[m.one_arm].1.clear();
        fb.blocks[m.one_arm].1.push(enc(super::ir::OP_UNREACHABLE, &[]));
        fb.blocks[m.merge_idx].1.clear();
        fb.blocks[m.merge_idx].1.push(enc(super::ir::OP_UNREACHABLE, &[]));

        fb.prune_unreachable();
        total += 1;
    }
    total
}

/// Folds redundant duplicate loop induction cap checks:
/// `%a = phi(0, %pre, %a1, %latch); %b = phi(0, %pre, %b1, %latch);`
/// `%a1 = %a + 1; %b1 = %b + 1; %ca = %a1 > c1; %cb = %b1 > c2; %c = %ca || %cb`
/// where `c1 <= c2` (unsigned) -> `%c = %ca`.
fn fold_dup_loop_caps(fb: &mut FnBlocks, meta: &ModMeta) -> usize {
    let mut folded = 0usize;
    let mut defs: HashMap<u32, (usize, Vec<u32>)> = HashMap::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                defs.insert(d, (bi, inst.clone()));
            }
        }
    }
    // Find `(phi_id, inc_id)` where `phi = OpPhi(const 0 from pre, inc from latch)` and `inc = OpIAdd phi, 1`.
    let mut unit_counters: HashMap<u32, (u32, u32, u32, u32)> = HashMap::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) != OP_PHI || inst.len() != 7 {
                continue;
            }
            let phi_id = inst[2];
            let try_pair = |init_v: u32, init_l: u32, next_v: u32, next_l: u32| {
                if meta.const_u32.get(&init_v) != Some(&0) {
                    return None;
                }
                let (_, inc) = defs.get(&next_v)?;
                if inst_op(inc) != OP_IADD || inc.len() != 5 {
                    return None;
                }
                let is_inc = (inc[3] == phi_id && meta.const_u32.get(&inc[4]) == Some(&1))
                    || (inc[4] == phi_id && meta.const_u32.get(&inc[3]) == Some(&1));
                is_inc.then_some((next_v, (phi_id, init_l, next_l, inc[1])))
            };
            if let Some((next_v, info)) = try_pair(inst[3], inst[4], inst[5], inst[6])
                .or_else(|| try_pair(inst[5], inst[6], inst[3], inst[4]))
            {
                unit_counters.insert(next_v, info);
            }
        }
    }
    let mut replace: HashMap<u32, u32> = HashMap::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) != OP_LOGICAL_OR || inst.len() != 5 {
                continue;
            }
            let (Some((_, ga)), Some((_, gb))) = (defs.get(&inst[3]), defs.get(&inst[4])) else {
                continue;
            };
            if inst_op(ga) != OP_UGT || inst_op(gb) != OP_UGT || ga.len() != 5 || gb.len() != 5 {
                continue;
            }
            let (Some(ca), Some(cb)) =
                (meta.const_u32.get(&ga[4]).copied(), meta.const_u32.get(&gb[4]).copied())
            else {
                continue;
            };
            let (Some(ia), Some(ib)) =
                (unit_counters.get(&ga[3]), unit_counters.get(&gb[3]))
            else {
                continue;
            };
            if ia.1 != ib.1 || ia.2 != ib.2 || ia.3 != ib.3 {
                continue;
            }
            if ca <= cb {
                replace.insert(inst[2], inst[3]);
            } else {
                replace.insert(inst[2], inst[4]);
            }
        }
    }
    if !replace.is_empty() {
        folded = replace.len();
        for (_, body) in &mut fb.blocks {
            for inst in body {
                super::ir::remap_inst(inst, &replace);
            }
        }
    }
    folded
}
