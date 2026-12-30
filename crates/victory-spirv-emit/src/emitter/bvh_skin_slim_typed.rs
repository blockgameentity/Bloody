//! `typed_st` / `typed_enc` fast-guard optimizations for [`super::bvh_skin_slim`]:
//! 1. **Component-count gating in `typed_st`**:
//!    `typed_enc(fmt, f, u, k, acc)` is a strict no-op (returns `acc`) whenever
//!    `k >= (fmt & 3) + 1`. Yet `typed_st` unconditionally executes all 4 calls
//!    (`k = 0, 1, 2, 3`) back-to-back, ~160 instructions each (~640 instructions
//!    per typed store, inlined 13x in `90ca9ea3` and called per index in
//!    `41fa1c8d` `CSGenerateHairIB`).
//!    This pass wraps `k = 1, 2, 3` in nested `if ((fmt & 3) >= k)` guards,
//!    skipping 75% of `typed_enc` work for 1-component buffers (`R32_UINT`,
//!    `R16_UINT`, `R32_FLOAT`), 50% for 2-component, and 25% for 3-component.
//! 2. **Note on `typed_st` in-place**: guarded only when the exact 4-call chain
//!    and `typed_enc`'s no-op proof (`k < (fmt & 3) + 1`) are verified from the IR.

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, find_functions,
};
use super::ir::{
    FnBlocks, ModMeta, OP_BITWISE_AND, OP_COMPOSITE_EXTRACT, OP_FUNCTION_CALL, OP_IADD,
    OP_INOT_EQ, OP_PHI, OP_SELECT, OP_UGT_EQ, OP_ULT, enc, inst_def, inst_op, inst_ref_ids,
    remap_inst,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TypedStats {
    pub(super) guarded_st: usize,
    pub(super) guarded_calls: usize,
}

impl TypedStats {
    pub(super) fn any(self) -> bool {
        self.guarded_st > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.guarded_st += o.guarded_st;
        self.guarded_calls += o.guarded_calls;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, TypedStats)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut parsed: Vec<FnBlocks> = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        parsed.push(FnBlocks::split(&w, &insts[fs..=fe])?);
    }

    // Step 1: prove which functions behave like `typed_enc(fmt, f, u, k, acc)`:
    // single-block pure function returning `acc` unchanged when `!(k < (fmt & 3) + 1)`.
    let mut enc_fns: HashSet<u32> = HashSet::new();
    for fb in &parsed {
        if prove_typed_enc_noop(fb, &meta) {
            enc_fns.insert(fb.fn_id());
        }
    }
    if enc_fns.is_empty() {
        return None;
    }

    let mut stats = TypedStats::default();
    for fb in &mut parsed {
        if let Some(n) = guard_typed_st_calls(fb, &enc_fns, &mut meta) {
            stats.guarded_st += 1;
            stats.guarded_calls += n;
        }
    }
    if !stats.any() {
        return None;
    }
    let fn_words = parsed.into_iter().map(FnBlocks::into_words).collect();
    Some((meta.finish(fn_words), stats))
}

fn prove_typed_enc_noop(fb: &FnBlocks, meta: &ModMeta) -> bool {
    // Expect 5 params: fmt, f, u, k, acc.
    let params: Vec<u32> = fb
        .prefix
        .iter()
        .skip(1)
        .map(|i| i[2])
        .collect();
    if params.len() != 5 || fb.blocks.len() != 1 {
        return false;
    }
    let (fmt, k, acc) = (params[0], params[3], params[4]);
    let body = &fb.blocks[0].1;
    let Some(ret) = body.last() else { return false };
    if inst_op(ret) != super::ir::OP_RETURN_VALUE || ret.len() != 2 {
        return false;
    }
    let ret_val = ret[1];
    // No side effects (no stores, atomics, image writes, copy memory, barriers, calls).
    for inst in body {
        let op = inst_op(inst);
        if matches!(
            op,
            super::ir::OP_STORE
                | super::ir::OP_FUNCTION_CALL
                | super::ir::OP_CONTROL_BARRIER
                | super::ir::OP_MEMORY_BARRIER
                | 63 // OpCopyMemory
                | 64 // OpCopyMemorySized
                | 99 // OpImageWrite
        ) || (victory_spirv::ops::Op::AtomicLoad as u32..=victory_spirv::ops::Op::AtomicXor as u32)
            .contains(&op)
            || (6035..=6037).contains(&op)
        {
            return false;
        }
    }
    let mut defs: HashMap<u32, &Vec<u32>> = HashMap::new();
    for inst in body {
        if let Some(d) = inst_def(inst) {
            defs.insert(d, inst);
        }
    }
    // Check `fmt_m = fmt & 3`, `ncomp = fmt_m + 1`, `in_range = k < ncomp`.
    let is_ncomp = |id: u32| -> bool {
        let Some(add) = defs.get(&id) else { return false };
        if inst_op(add) != OP_IADD || add.len() != 5 {
            return false;
        }
        let check_pair = |a: u32, b: u32| -> bool {
            if meta.const_u32.get(&b) != Some(&1) {
                return false;
            }
            let Some(and) = defs.get(&a) else { return false };
            inst_op(and) == OP_BITWISE_AND
                && and.len() == 5
                && ((and[3] == fmt && meta.const_u32.get(&and[4]) == Some(&3))
                    || (and[4] == fmt && meta.const_u32.get(&and[3]) == Some(&3)))
        };
        check_pair(add[3], add[4]) || check_pair(add[4], add[3])
    };
    let is_in_range = |id: u32| -> bool {
        let Some(lt) = defs.get(&id) else { return false };
        inst_op(lt) == OP_ULT && lt.len() == 5 && lt[3] == k && is_ncomp(lt[4])
    };
    // Verify `ret_val` is `OpCompositeConstruct(acc.0 | sel0, ...)` where each `sel_i`
    // is `Select(in_range && ..., _, 0)` and `acc.i` is `OpCompositeExtract(acc, i)`.
    let Some(cc) = defs.get(&ret_val) else { return false };
    if inst_op(cc) != super::ir::OP_COMPOSITE_CONSTRUCT || cc.len() != 7 {
        return false;
    }
    for (lane, &lane_id) in cc[3..7].iter().enumerate() {
        let Some(or_i) = defs.get(&lane_id) else { return false };
        if inst_op(or_i) != super::ir::OP_BITWISE_OR || or_i.len() != 5 {
            return false;
        }
        let (acc_part, add_part) = (or_i[3], or_i[4]);
        let Some(ex) = defs.get(&acc_part) else { return false };
        if inst_op(ex) != OP_COMPOSITE_EXTRACT
            || ex.len() != 5
            || ex[3] != acc
            || ex[4] != lane as u32
        {
            return false;
        }
        let Some(sel) = defs.get(&add_part) else { return false };
        if inst_op(sel) != OP_SELECT || sel.len() != 6 {
            return false;
        }
        if meta.const_u32.get(&sel[5]) != Some(&0) {
            return false;
        }
        // sel[3] must be `LogicalAnd(in_range, _)` or `in_range` itself.
        let cond = sel[3];
        if !is_in_range(cond) {
            let Some(land) = defs.get(&cond) else { return false };
            if inst_op(land) != super::ir::OP_LOGICAL_AND || land.len() != 5 {
                return false;
            }
            if !is_in_range(land[3]) && !is_in_range(land[4]) {
                return false;
            }
        }
    }
    true
}

fn guard_typed_st_calls(
    fb: &mut FnBlocks,
    enc_fns: &HashSet<u32>,
    meta: &mut ModMeta,
) -> Option<usize> {
    // Only guard when the entry block contains a contiguous 4-call chain:
    // r0 = enc(fmt, _, _, 0, _)
    // r1 = enc(fmt, _, _, 1, r0)
    // r2 = enc(fmt, _, _, 2, r1)
    // r3 = enc(fmt, _, _, 3, r2)
    // (already guarded if the block already splits between calls!).
    let mut target_info = None;
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for i in 0..body.len().saturating_sub(3) {
            let (c0, c1, c2, c3) = (&body[i], &body[i + 1], &body[i + 2], &body[i + 3]);
            if inst_op(c0) != OP_FUNCTION_CALL
                || inst_op(c1) != OP_FUNCTION_CALL
                || inst_op(c2) != OP_FUNCTION_CALL
                || inst_op(c3) != OP_FUNCTION_CALL
            {
                continue;
            }
            if c0.len() != 9 || c1.len() != 9 || c2.len() != 9 || c3.len() != 9 {
                continue;
            }
            let callee = c0[3];
            if !enc_fns.contains(&callee)
                || c1[3] != callee
                || c2[3] != callee
                || c3[3] != callee
            {
                continue;
            }
            let fmt = c0[4];
            if c1[4] != fmt || c2[4] != fmt || c3[4] != fmt {
                continue;
            }
            let (r0, r1, r2, r3) = (c0[2], c1[2], c2[2], c3[2]);
            let vec_ty = c0[1];
            let k_ok = |inst: &[u32], k: u32| meta.const_u32.get(&inst[7]) == Some(&k);
            if !k_ok(c0, 0) || !k_ok(c1, 1) || !k_ok(c2, 2) || !k_ok(c3, 3) {
                continue;
            }
            if c1[8] != r0 || c2[8] != r1 || c3[8] != r2 {
                continue;
            }
            target_info = Some((bi, i, fmt, vec_ty, r0, r1, r2, r3));
            break;
        }
        if target_info.is_some() {
            break;
        }
    }
    let (bi, pos, fmt, vec_ty, r0, r1, r2, r3) = target_info?;
    // Verify r0, r1, r2 are only used by the immediately following call.
    let mut uses: HashMap<u32, usize> = HashMap::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            inst_ref_ids(inst, |id| *uses.entry(id).or_insert(0) += 1);
        }
    }
    if uses.get(&r0).copied().unwrap_or(0) != 1
        || uses.get(&r1).copied().unwrap_or(0) != 1
        || uses.get(&r2).copied().unwrap_or(0) != 1
    {
        return None;
    }

    let u32_ty = meta.u32_ty?;
    let bool_ty = meta.bool_ty?;
    let c0 = meta.get_or_add_u32_const(0)?;
    let c2 = meta.get_or_add_u32_const(2)?;
    let c3 = meta.get_or_add_u32_const(3)?;

    let body = std::mem::take(&mut fb.blocks[bi].1);
    let mut head = body[..pos + 1].to_vec(); // includes call 0
    let call1 = body[pos + 1].clone();
    let call2 = body[pos + 2].clone();
    let call3 = body[pos + 3].clone();
    let tail = body[pos + 4..].to_vec();

    let head_lbl = fb.blocks[bi].0;
    let b1 = meta.fresh_id();
    let b2 = meta.fresh_id();
    let b3 = meta.fresh_id();
    let m3 = meta.fresh_id();
    let m2 = meta.fresh_id();
    let m1 = meta.fresh_id();

    let fm = meta.fresh_id();
    let g1 = meta.fresh_id();
    let g2 = meta.fresh_id();
    let g3 = meta.fresh_id();
    let p2 = meta.fresh_id();
    let p1 = meta.fresh_id();
    let p0 = meta.fresh_id();

    // Head: compute fm = fmt & 3; if (fm != 0) b1 else m1.
    head.push(enc(OP_BITWISE_AND, &[u32_ty, fm, fmt, c3]));
    head.push(enc(OP_INOT_EQ, &[bool_ty, g1, fm, c0]));
    head.push(enc(OP_SELECTION_MERGE, &[m1, 0]));
    head.push(enc(OP_BRANCH_CONDITIONAL, &[g1, b1, m1]));

    // b1: r1 = call1; if (fm >= 2) b2 else m2.
    let blk_b1 = vec![
        call1,
        enc(OP_UGT_EQ, &[bool_ty, g2, fm, c2]),
        enc(OP_SELECTION_MERGE, &[m2, 0]),
        enc(OP_BRANCH_CONDITIONAL, &[g2, b2, m2]),
    ];
    // b2: r2 = call2; if (fm >= 3) b3 else m3.
    let blk_b2 = vec![
        call2,
        enc(OP_UGT_EQ, &[bool_ty, g3, fm, c3]),
        enc(OP_SELECTION_MERGE, &[m3, 0]),
        enc(OP_BRANCH_CONDITIONAL, &[g3, b3, m3]),
    ];
    // b3: r3 = call3; branch m3.
    let blk_b3 = vec![call3, enc(OP_BRANCH, &[m3])];
    // m3: p2 = phi(r3 from b3, r2 from b2); branch m2.
    let blk_m3 = vec![
        enc(OP_PHI, &[vec_ty, p2, r3, b3, r2, b2]),
        enc(OP_BRANCH, &[m2]),
    ];
    // m2: p1 = phi(p2 from m3, r1 from b1); branch m1.
    let blk_m2 = vec![
        enc(OP_PHI, &[vec_ty, p1, p2, m3, r1, b1]),
        enc(OP_BRANCH, &[m1]),
    ];
    // m1: p0 = phi(p1 from m2, r0 from head_lbl); ...tail...
    let mut blk_m1 = Vec::with_capacity(1 + tail.len());
    blk_m1.push(enc(OP_PHI, &[vec_ty, p0, p1, m2, r0, head_lbl]));
    blk_m1.extend(tail);

    // Replace all downstream uses of r3 with p0, and update phi predecessor labels
    // that pointed at head_lbl (now exiting from m1).
    let val_map = HashMap::from([(r3, p0)]);
    let lbl_map = HashMap::from([(head_lbl, m1)]);
    for (idx, (_, b)) in fb.blocks.iter_mut().enumerate() {
        if idx == bi {
            continue;
        }
        for inst in b {
            remap_inst(inst, &val_map);
            if inst_op(inst) == OP_PHI {
                super::ir::remap_labels(inst, &lbl_map);
            }
        }
    }
    for inst in &mut blk_m1[1..] {
        remap_inst(inst, &val_map);
    }

    fb.blocks[bi].1 = head;
    let new_blocks = vec![
        (b1, blk_b1),
        (b2, blk_b2),
        (b3, blk_b3),
        (m3, blk_m3),
        (m2, blk_m2),
        (m1, blk_m1),
    ];
    fb.blocks.splice(bi + 1..bi + 1, new_blocks);
    Some(3)
}
