//! `typed_st` / `typed_enc` fast-path & format-dispatch optimizations for
//! [`super::skinning_slim`] (`41fa1c8d` `CSGenerateHairIB` #4 GPU shader 1.94 ms/f,
//! `fbbc5d5f` `CSComputeSkinningPedVelocity` 13 calls, `90ca9ea3`/`4a386dc3`/`4ef91da7`
//! 13 calls each):
//!
//! 1. **1-component `R8_UINT` (`0x30`) & `R16_UINT` (`0x34`) direct fast-path in `typed_st`**:
//!    When `typed_enc` is verified to match the exact format encoding table, inserts an
//!    early-out right after `typed_st` computes `(safe_base, off1, new_len, aligned_off, lane_shift)`:
//!    - `fmt == 0x30` (`R8_UINT`): single `OpStore %uchar (min(v0, 255))` at `safe_base + off1`.
//!    - `fmt == 0x34 && (lane_shift & 1) == 0` (`R16_UINT` aligned): single `OpStore %ushort
//!      (min(v0, 65535))` at `safe_base + off1`.
//!
//!    Skips ALL 4 `typed_enc` calls (~512 inline ops), the 2-iteration loop, `FindILsb`,
//!    and the atomic RMW branches!
//! 2. **Component-count gating in `typed_st`**:
//!    Wraps sequential `typed_enc(..., k = 1, 2, 3, ...)` calls in `if ((fmt & 3) >= k)`.
//! 3. **`num_fmt` + `width_code == 3` `OpSwitch` specialization in `typed_enc`**:
//!    Rewrites the 128-instruction straight-line `typed_enc` body (which unconditionally
//!    computes UNORM, SNORM, UINT, SINT, FP16 `PackHalf2x16`, AND 35 ops of FP11/FP10
//!    software float encoding!) into a structured `OpSwitch` on `num_fmt` so each call
//!    executes only ONE format arm (~10–20 ops) and lowers live register pressure!

#[path = "skinning_slim_typed_enc.rs"]
mod enc_opt;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, find_functions,
};
use super::ir::{
    FnBlocks, GLSL_UMIN, ModMeta, OP_BITWISE_AND, OP_BITWISE_OR, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_FUNCTION_CALL, OP_IADD, OP_IEQUAL, OP_INOT_EQ,
    OP_LOGICAL_AND, OP_PHI, OP_RETURN, OP_RETURN_VALUE, OP_SELECT, OP_STORE, OP_UCONVERT,
    OP_UGT_EQ, OP_ULT, OP_VARIABLE, enc, inst_def, inst_op, inst_ref_ids, remap_inst,
    remap_labels,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TypedStats {
    pub(crate) fast_path_st: usize,
    pub(crate) guarded_st: usize,
    pub(crate) guarded_calls: usize,
    pub(crate) specialized_enc: usize,
}

impl TypedStats {
    pub(crate) fn any(self) -> bool {
        self.fast_path_st > 0 || self.guarded_st > 0 || self.specialized_enc > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.fast_path_st += o.fast_path_st;
        self.guarded_st += o.guarded_st;
        self.guarded_calls += o.guarded_calls;
        self.specialized_enc += o.specialized_enc;
    }
}

pub(super) fn run(bytes: &[u8], use_switch: bool) -> Option<(Vec<u8>, TypedStats)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut parsed: Vec<FnBlocks> = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        parsed.push(FnBlocks::split(&w, &insts[fs..=fe])?);
    }

    // Step 1: prove which functions are exact `typed_enc(fmt, f, u, k, acc)`.
    let mut enc_fns: HashSet<u32> = HashSet::default();
    let mut enc_indices: Vec<usize> = Vec::new();
    for (fi, fb) in parsed.iter().enumerate() {
        if prove_typed_enc_exact(fb, &meta) {
            enc_fns.insert(fb.fn_id());
            enc_indices.push(fi);
        }
    }
    if enc_fns.is_empty() {
        return None;
    }

    let mut stats = TypedStats::default();
    // Step 2: gate `k = 1, 2, 3` AND insert 1-comp R8/R16_UINT fast path in `typed_st`.
    for fb in &mut parsed {
        if let Some(n) = guard_typed_st_calls(fb, &enc_fns, &mut meta) {
            stats.guarded_st += 1;
            stats.guarded_calls += n;
        }
        if add_uint_fast_path(fb, &enc_fns, &mut meta) {
            stats.fast_path_st += 1;
        }
    }
    // Step 3: specialize `typed_enc` by `num_fmt` + `width_code == 3` (`OpSwitch`).
    if use_switch {
        for fi in enc_indices {
            if enc_opt::specialize_typed_enc(&mut parsed[fi], &mut meta) {
                stats.specialized_enc += 1;
            }
        }
    }
    if !stats.any() {
        return None;
    }
    let fn_words = parsed.into_iter().map(FnBlocks::into_words).collect();
    Some((meta.finish(fn_words), stats))
}

/// Strictly verifies that `fb` is the exact single-block `typed_enc(fmt, f, u, k, acc)`
/// helper with standard width/offset tables (R8=0, R16=1, 10:10:10:2=2, 11:11:10=3)
/// and numeric format codes (0=FLOAT, 1=UNORM, 2=SNORM, 3=UINT, 4=SINT).
fn prove_typed_enc_exact(fb: &FnBlocks, meta: &ModMeta) -> bool {
    let params: Vec<u32> = fb.prefix.iter().skip(1).map(|i| i[2]).collect();
    if params.len() != 5 || fb.blocks.len() != 1 {
        return false;
    }
    let (fmt, k, acc) = (params[0], params[3], params[4]);
    let body = &fb.blocks[0].1;
    let Some(ret) = body.last() else { return false };
    if inst_op(ret) != OP_RETURN_VALUE || ret.len() != 2 {
        return false;
    }
    let ret_val = ret[1];
    // Must be pure (no memory/calls/barriers).
    let mut const_hits = 0u32;
    for inst in body {
        let op = inst_op(inst);
        if matches!(
            op,
            OP_STORE
                | OP_FUNCTION_CALL
                | super::ir::OP_CONTROL_BARRIER
                | super::ir::OP_MEMORY_BARRIER
        ) {
            return false;
        }
        for &w in &inst[1..] {
            if let Some(&cv) = meta.const_u32.get(&w) {
                match cv {
                    403_703_808 => const_hits |= 1,
                    134_744_072 => const_hits |= 2,
                    268_439_552 => const_hits |= 4,
                    269_488_144 => const_hits |= 8,
                    504_629_760 => const_hits |= 16,
                    34_212_362 => const_hits |= 32,
                    1_444_608 => const_hits |= 64,
                    658_187 => const_hits |= 128,
                    _ => {}
                }
            }
        }
    }
    if const_hits != 0xff {
        return false;
    }
    let mut defs: HashMap<u32, &Vec<u32>> = HashMap::default();
    for inst in body {
        if let Some(d) = inst_def(inst) {
            defs.insert(d, inst);
        }
    }
    let is_ncomp = |id: u32| -> bool {
        let Some(add) = defs.get(&id) else { return false };
        if inst_op(add) != OP_IADD || add.len() != 5 {
            return false;
        }
        let check = |a: u32, b: u32| -> bool {
            meta.const_u32.get(&b) == Some(&1)
                && defs.get(&a).is_some_and(|and| {
                    inst_op(and) == OP_BITWISE_AND
                        && and.len() == 5
                        && ((and[3] == fmt && meta.const_u32.get(&and[4]) == Some(&3))
                            || (and[4] == fmt && meta.const_u32.get(&and[3]) == Some(&3)))
                })
        };
        check(add[3], add[4]) || check(add[4], add[3])
    };
    let is_in_range = |id: u32| -> bool {
        defs.get(&id).is_some_and(|lt| {
            inst_op(lt) == OP_ULT && lt.len() == 5 && lt[3] == k && is_ncomp(lt[4])
        })
    };
    let Some(cc) = defs.get(&ret_val) else { return false };
    if inst_op(cc) != OP_COMPOSITE_CONSTRUCT || cc.len() != 7 {
        return false;
    }
    for (lane, &lane_id) in cc[3..7].iter().enumerate() {
        let Some(or_i) = defs.get(&lane_id) else { return false };
        if inst_op(or_i) != OP_BITWISE_OR || or_i.len() != 5 {
            return false;
        }
        let Some(ex) = defs.get(&or_i[3]) else { return false };
        if inst_op(ex) != OP_COMPOSITE_EXTRACT
            || ex.len() != 5
            || ex[3] != acc
            || ex[4] != lane as u32
        {
            return false;
        }
        let Some(sel) = defs.get(&or_i[4]) else { return false };
        if inst_op(sel) != OP_SELECT || sel.len() != 6 || meta.const_u32.get(&sel[5]) != Some(&0) {
            return false;
        }
        let cond = sel[3];
        if !is_in_range(cond) {
            let Some(land) = defs.get(&cond) else { return false };
            if inst_op(land) != OP_LOGICAL_AND
                || land.len() != 5
                || (!is_in_range(land[3]) && !is_in_range(land[4]))
            {
                return false;
            }
        }
    }
    true
}

/// Guards sequential `typed_enc(..., k=1..3)` calls on `(fmt & 3) >= k`.
fn guard_typed_st_calls(
    fb: &mut FnBlocks,
    enc_fns: &HashSet<u32>,
    meta: &mut ModMeta,
) -> Option<usize> {
    let mut target = None;
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for i in 0..body.len().saturating_sub(3) {
            let (c0, c1, c2, c3) = (&body[i], &body[i + 1], &body[i + 2], &body[i + 3]);
            if [c0, c1, c2, c3].iter().any(|c| inst_op(c) != OP_FUNCTION_CALL || c.len() != 9) {
                continue;
            }
            let callee = c0[3];
            if !enc_fns.contains(&callee) || c1[3] != callee || c2[3] != callee || c3[3] != callee
            {
                continue;
            }
            let fmt = c0[4];
            if c1[4] != fmt || c2[4] != fmt || c3[4] != fmt {
                continue;
            }
            let k_ok = |inst: &[u32], k: u32| meta.const_u32.get(&inst[7]) == Some(&k);
            if !k_ok(c0, 0) || !k_ok(c1, 1) || !k_ok(c2, 2) || !k_ok(c3, 3) {
                continue;
            }
            let (r0, r1, r2, r3) = (c0[2], c1[2], c2[2], c3[2]);
            if c1[8] != r0 || c2[8] != r1 || c3[8] != r2 {
                continue;
            }
            target = Some((bi, i, fmt, c0[1], r0, r1, r2, r3));
            break;
        }
        if target.is_some() {
            break;
        }
    }
    let (bi, pos, fmt, vec_ty, r0, r1, r2, r3) = target?;
    let mut uses: HashMap<u32, usize> = HashMap::default();
    for (_, body) in &fb.blocks {
        for inst in body {
            inst_ref_ids(inst, |id| *uses.entry(id).or_insert(0) += 1);
        }
    }
    if uses.get(&r0).copied() != Some(1)
        || uses.get(&r1).copied() != Some(1)
        || uses.get(&r2).copied() != Some(1)
    {
        return None;
    }
    let u32_ty = meta.u32_ty?;
    let bool_ty = meta.bool_ty?;
    let c0 = meta.get_or_add_u32_const(0)?;
    let c2 = meta.get_or_add_u32_const(2)?;
    let c3 = meta.get_or_add_u32_const(3)?;

    let body = std::mem::take(&mut fb.blocks[bi].1);
    let mut head = body[..pos + 1].to_vec();
    let (call1, call2, call3) = (body[pos + 1].clone(), body[pos + 2].clone(), body[pos + 3].clone());
    let tail = body[pos + 4..].to_vec();

    let head_lbl = fb.blocks[bi].0;
    let (b1, b2, b3) = (meta.fresh_id(), meta.fresh_id(), meta.fresh_id());
    let (m3, m2, m1) = (meta.fresh_id(), meta.fresh_id(), meta.fresh_id());
    let (fm, g1, g2, g3) = (meta.fresh_id(), meta.fresh_id(), meta.fresh_id(), meta.fresh_id());
    let (p2, p1, p0) = (meta.fresh_id(), meta.fresh_id(), meta.fresh_id());

    head.push(enc(OP_BITWISE_AND, &[u32_ty, fm, fmt, c3]));
    head.push(enc(OP_INOT_EQ, &[bool_ty, g1, fm, c0]));
    head.push(enc(OP_SELECTION_MERGE, &[m1, 0]));
    head.push(enc(OP_BRANCH_CONDITIONAL, &[g1, b1, m1]));

    let blk_b1 = vec![
        call1,
        enc(OP_UGT_EQ, &[bool_ty, g2, fm, c2]),
        enc(OP_SELECTION_MERGE, &[m2, 0]),
        enc(OP_BRANCH_CONDITIONAL, &[g2, b2, m2]),
    ];
    let blk_b2 = vec![
        call2,
        enc(OP_UGT_EQ, &[bool_ty, g3, fm, c3]),
        enc(OP_SELECTION_MERGE, &[m3, 0]),
        enc(OP_BRANCH_CONDITIONAL, &[g3, b3, m3]),
    ];
    let blk_b3 = vec![call3, enc(OP_BRANCH, &[m3])];
    let blk_m3 = vec![enc(OP_PHI, &[vec_ty, p2, r3, b3, r2, b2]), enc(OP_BRANCH, &[m2])];
    let blk_m2 = vec![enc(OP_PHI, &[vec_ty, p1, p2, m3, r1, b1]), enc(OP_BRANCH, &[m1])];
    let mut blk_m1 = Vec::with_capacity(1 + tail.len());
    blk_m1.push(enc(OP_PHI, &[vec_ty, p0, p1, m2, r0, head_lbl]));
    blk_m1.extend(tail);

    let val_map = HashMap::from_iter([(r3, p0)]);
    let lbl_map = HashMap::from_iter([(head_lbl, m1)]);
    for (idx, (_, b)) in fb.blocks.iter_mut().enumerate() {
        if idx == bi {
            continue;
        }
        for inst in b {
            remap_inst(inst, &val_map);
            if inst_op(inst) == OP_PHI {
                remap_labels(inst, &lbl_map);
            }
        }
    }
    for inst in &mut blk_m1[1..] {
        remap_inst(inst, &val_map);
    }
    fb.blocks[bi].1 = head;
    fb.blocks.splice(
        bi + 1..bi + 1,
        vec![(b1, blk_b1), (b2, blk_b2), (b3, blk_b3), (m3, blk_m3), (m2, blk_m2), (m1, blk_m1)],
    );
    Some(3)
}

/// Inserts a fast-path for 1-component `R8_UINT` (`fmt == 0x30`) and aligned `R16_UINT`
/// (`fmt == 0x34 && (off1 & 1) == 0`) at the top of `typed_st`, bypassing all `typed_enc`
/// calls, the 2-iteration loop, `FindILsb`, and atomic RMW branches.
fn add_uint_fast_path(
    fb: &mut FnBlocks,
    enc_fns: &HashSet<u32>,
    meta: &mut ModMeta,
) -> bool {
    let params: Vec<u32> = fb.prefix.iter().skip(1).map(|i| i[2]).collect();
    if params.len() != 8 || fb.blocks.is_empty() {
        return false;
    }
    // Must contain a call to one of our proven `typed_enc` helpers.
    let calls_enc = fb.blocks.iter().any(|(_, body)| {
        body.iter().any(|i| inst_op(i) == OP_FUNCTION_CALL && i.len() == 9 && enc_fns.contains(&i[3]))
    });
    if !calls_enc {
        return false;
    }
    // Must NOT already have our fast path (idempotence check: no early OpReturn in block 0).
    if fb.blocks[0].1.iter().any(|i| inst_op(i) == OP_RETURN) {
        return false;
    }
    // Required types in module preamble.
    let (Some(u32_ty), Some(u64_ty), Some(bool_ty), Some(u8_ty), Some(u16_ty)) =
        (meta.u32_ty, meta.u64_ty, meta.bool_ty, meta.u8_ty, meta.u16_ty)
    else {
        return false;
    };
    let psb = StorageClass::PhysicalStorageBuffer as u32;
    let (Some(ptr_u8), Some(ptr_u16)) =
        (meta.find_ptr_type(psb, u8_ty), meta.find_ptr_type(psb, u16_ty))
    else {
        return false;
    };
    let (addr, off, len, fmt, v0) = (params[0], params[1], params[2], params[3], params[4]);
    let body = &fb.blocks[0].1;
    // Verify `typed_st` entry block starts with exact `(addr, off, len)` alignment header
    // and has no `OpVariable` inside (or keep `OpVariable` in entry block before branch!).
    if body.iter().any(|i| inst_op(i) == OP_VARIABLE) {
        return false;
    }
    // Verify the exact `typed_st` `R8_UINT`/`R16_UINT` math:
    // `safe_base = select(off1 >= off, addr & ~3, 0)`, `new_len = select(off1 >= off, min(len, !b0) + b0, 0)`.
    // Only apply when the entry block actually contains `addr & ~3` (const 0xffff_ffff_ffff_fffc).
    let has_align_mask = body.iter().any(|i| {
        inst_op(i) == OP_BITWISE_AND
            && i.len() == 5
            && meta.const_u64.get(&i[4]) == Some(&0xFFFF_FFFF_FFFF_FFFC)
    });
    if !has_align_mask || meta.glsl_id == 0 {
        return false;
    }

    let c0 = meta.get_or_add_u32_const(0);
    let c1 = meta.get_or_add_u32_const(1);
    let c3 = meta.get_or_add_u32_const(3);
    let c255 = meta.get_or_add_u32_const(255);
    let c65535 = meta.get_or_add_u32_const(65535);
    let c_r8u = meta.get_or_add_u32_const(0x30);
    let c_r16u = meta.get_or_add_u32_const(0x34);
    let c_align32 = meta.get_or_add_u32_const(0xFFFF_FFFC);
    let cu64_0 = meta.get_or_add_u64_const(0);
    let cu64_65k = meta.get_or_add_u64_const(65536);
    let cu64_a = meta.get_or_add_u64_const(0xFFFF_FFFF_FFFF_FFFC);
    let (
        Some(c0), Some(c1), Some(c3), Some(c255), Some(c65535), Some(c_r8u), Some(c_r16u),
        Some(c_align32), Some(cu64_0), Some(cu64_65k), Some(cu64_a),
    ) = (c0, c1, c3, c255, c65535, c_r8u, c_r16u, c_align32, cu64_0, cu64_65k, cu64_a)
    else {
        return false;
    };

    let orig_body = std::mem::take(&mut fb.blocks[0].1);
    let entry_lbl = fb.blocks[0].0;
    let is_r8 = meta.fresh_id();
    let is_r16 = meta.fresh_id();
    let is_fast = meta.fresh_id();
    let fast_lbl = meta.fresh_id();
    let slow_lbl = meta.fresh_id();
    let r8_lbl = meta.fresh_id();
    let r16_chk_lbl = meta.fresh_id();
    let r16_lbl = meta.fresh_id();
    let ret_lbl = meta.fresh_id();

    let (base, ok, sbase, nb0, mn, slen1, slen, aoff) = (
        meta.fresh_id(), meta.fresh_id(), meta.fresh_id(), meta.fresh_id(),
        meta.fresh_id(), meta.fresh_id(), meta.fresh_id(), meta.fresh_id(),
    );
    let (sm1, sub3, sm2, in_len, ge65k, can_st, off1_64, ptr_u) = (
        meta.fresh_id(), meta.fresh_id(), meta.fresh_id(), meta.fresh_id(),
        meta.fresh_id(), meta.fresh_id(), meta.fresh_id(), meta.fresh_id(),
    );
    let (r16_m, r16_p, r16_cl, r16_v) =
        (meta.fresh_id(), meta.fresh_id(), meta.fresh_id(), meta.fresh_id());
    let (r8_p, r8_cl, r8_v) = (meta.fresh_id(), meta.fresh_id(), meta.fresh_id());
    let (h_a32, h_b0, h_off1, h_odd, h_even, h_r16e) = (
        meta.fresh_id(), meta.fresh_id(), meta.fresh_id(),
        meta.fresh_id(), meta.fresh_id(), meta.fresh_id(),
    );
    // Reuse the shared alignment/bounds-check values in `entry_lbl` across both
    // `fast_lbl` and `slow_lbl` (saves ~11 duplicate ops in `typed_st`).
    let head = vec![
        enc(OP_IEQUAL, &[bool_ty, is_r8, fmt, c_r8u]),
        enc(OP_IEQUAL, &[bool_ty, is_r16, fmt, c_r16u]),
        enc(OP_UCONVERT, &[u32_ty, h_a32, addr]),
        enc(OP_BITWISE_AND, &[u32_ty, h_b0, h_a32, c3]),
        enc(OP_IADD, &[u32_ty, h_off1, off, h_b0]),
        enc(OP_BITWISE_AND, &[u32_ty, h_odd, h_off1, c1]),
        enc(OP_IEQUAL, &[bool_ty, h_even, h_odd, c0]),
        enc(OP_LOGICAL_AND, &[bool_ty, h_r16e, is_r16, h_even]),
        enc(super::ir::OP_LOGICAL_OR, &[bool_ty, is_fast, is_r8, h_r16e]),
        enc(OP_BITWISE_AND, &[u64_ty, base, addr, cu64_a]),
        enc(OP_UGT_EQ, &[bool_ty, ok, h_off1, off]),
        enc(OP_SELECT, &[u64_ty, sbase, ok, base, cu64_0]),
        enc(super::ir::OP_NOT, &[u32_ty, nb0, h_b0]),
        enc(OP_EXT_INST, &[u32_ty, mn, meta.glsl_id, GLSL_UMIN, len, nb0]),
        enc(OP_IADD, &[u32_ty, slen1, mn, h_b0]),
        enc(OP_SELECT, &[u32_ty, slen, ok, slen1, c0]),
        enc(OP_BITWISE_AND, &[u32_ty, aoff, h_off1, c_align32]),
        enc(OP_SELECTION_MERGE, &[slow_lbl, 0]),
        enc(OP_BRANCH_CONDITIONAL, &[is_fast, fast_lbl, slow_lbl]),
    ];
    let fast_blk = vec![
        enc(OP_EXT_INST, &[u32_ty, sm1, meta.glsl_id, super::ir::GLSL_SMAX, slen, c0]),
        enc(super::ir::OP_ISUB, &[u32_ty, sub3, sm1, c3]),
        enc(OP_EXT_INST, &[u32_ty, sm2, meta.glsl_id, super::ir::GLSL_SMAX, sub3, c0]),
        enc(OP_ULT, &[bool_ty, in_len, aoff, sm2]),
        enc(OP_UGT_EQ, &[bool_ty, ge65k, sbase, cu64_65k]),
        enc(OP_LOGICAL_AND, &[bool_ty, can_st, ge65k, in_len]),
        enc(OP_UCONVERT, &[u64_ty, off1_64, h_off1]),
        enc(OP_IADD, &[u64_ty, ptr_u, sbase, off1_64]),
        enc(OP_SELECTION_MERGE, &[ret_lbl, 0]),
        enc(OP_BRANCH_CONDITIONAL, &[can_st, r16_chk_lbl, ret_lbl]),
    ];
    let disp_blk = vec![
        enc(OP_SELECTION_MERGE, &[r16_m, 0]),
        enc(OP_BRANCH_CONDITIONAL, &[is_r8, r8_lbl, r16_lbl]),
    ];
    let r8_only = vec![
        enc(OP_EXT_INST, &[u32_ty, r8_cl, meta.glsl_id, GLSL_UMIN, v0, c255]),
        enc(OP_UCONVERT, &[u8_ty, r8_v, r8_cl]),
        enc(super::ir::OP_CONVERT_UTOPTR, &[ptr_u8, r8_p, ptr_u]),
        enc(OP_STORE, &[r8_p, r8_v, 0x2 /* Aligned */, 1]),
        enc(OP_BRANCH, &[r16_m]),
    ];
    let r16_only = vec![
        enc(OP_EXT_INST, &[u32_ty, r16_cl, meta.glsl_id, GLSL_UMIN, v0, c65535]),
        enc(OP_UCONVERT, &[u16_ty, r16_v, r16_cl]),
        enc(super::ir::OP_CONVERT_UTOPTR, &[ptr_u16, r16_p, ptr_u]),
        enc(OP_STORE, &[r16_p, r16_v, 0x2 /* Aligned */, 2]),
        enc(OP_BRANCH, &[r16_m]),
    ];
    let r16_m_end = vec![enc(OP_BRANCH, &[ret_lbl])];
    let ret_blk = vec![enc(OP_RETURN, &[])];

    // Redirect phi predecessors referencing `entry_lbl` to `slow_lbl`.
    let lbl_fix = HashMap::from_iter([(entry_lbl, slow_lbl)]);
    for (_, b) in fb.blocks.iter_mut().skip(1) {
        for inst in b {
            if inst_op(inst) == OP_PHI {
                remap_labels(inst, &lbl_fix);
            }
        }
    }
    // Deduplicate `orig_body`'s identical alignment/bounds-check ops against `head`
    // so `slow_lbl` reuses them even when dominator GVN is skipped.
    let mut head_exprs: HashMap<Vec<u32>, u32> = HashMap::default();
    for inst in &head {
        if let Some(d) = inst_def(inst)
            && !matches!(inst_op(inst), OP_SELECTION_MERGE | OP_BRANCH_CONDITIONAL)
        {
            let mut key = Vec::with_capacity(inst.len());
            key.push(inst[0]);
            key.push(inst[1]);
            key.extend_from_slice(&inst[3..]);
            head_exprs.insert(key, d);
        }
    }
    let mut slow_map: HashMap<u32, u32> = HashMap::default();
    let mut slow_body = Vec::with_capacity(orig_body.len());
    for mut inst in orig_body {
        remap_inst(&mut inst, &slow_map);
        if let Some(d) = inst_def(&inst) {
            let op = inst_op(&inst);
            if matches!(
                op,
                OP_UCONVERT | OP_BITWISE_AND | OP_IADD | OP_UGT_EQ | OP_SELECT | super::ir::OP_NOT | OP_EXT_INST
            ) {
                let mut key = Vec::with_capacity(inst.len());
                key.push(inst[0]);
                key.push(inst[1]);
                key.extend_from_slice(&inst[3..]);
                if let Some(&hid) = head_exprs.get(&key) {
                    slow_map.insert(d, hid);
                    continue;
                }
            }
        }
        slow_body.push(inst);
    }
    if !slow_map.is_empty() {
        super::ir::flatten_remap(&mut slow_map);
        for inst in &mut slow_body {
            remap_inst(inst, &slow_map);
        }
        for (_, b) in fb.blocks.iter_mut().skip(1) {
            for inst in b {
                remap_inst(inst, &slow_map);
            }
        }
    }
    fb.blocks[0].1 = head;
    fb.blocks.splice(
        1..1,
        vec![
            (fast_lbl, fast_blk),
            (r16_chk_lbl, disp_blk),
            (r8_lbl, r8_only),
            (r16_lbl, r16_only),
            (r16_m, r16_m_end),
            (ret_lbl, ret_blk),
            (slow_lbl, slow_body),
        ],
    );
    true
}
