//! Fuses consecutive `if (%cond) { typed_st_splat(base, off_i, len, fmt, v_i) }
//! else { raw_store_i }` diamonds sharing the exact same `(cond, base, len, fmt)`
//! for `VICTORY_PROBES_SLIM=1`.
//!
//! Targets:
//! - `eed314ce` (`CS_Primary_GatherCopy`, #1 shader): 6-call contiguous run
//! - `80229e66` (`CS_IrradianceCache_GatherCopy`): 6-call contiguous run
//! - `f5ee6f5f` (`CS_Primary_GatherVBuffer_WithFar`): 8-call, 6-call, 3-call runs
//! - `3e239f11` (`CS_IrradianceCache_GatherVBuffer_WithFar`): 6-call, 3-call runs
//! - `c5860430` (`CS_IrradianceCache_Shade`, #22): 2-call run
//!
//! Hoists `%cond`, the common buffer-bounds setup, and the uniform `fmt == 48`
//! (`R8_UINT`) / `fmt == 52` (`R16_UINT`) dispatch outside the entire run so
//! `R8_UINT` and aligned `R16_UINT` batches execute straight-line
//! `OpStore uchar`/`ushort` with ZERO `OpSwitch`, ZERO `typed_enc`, ZERO loops,
//! and ZERO atomics.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, encode, find_functions, ops_of, to_words,
};
use super::desc::rebuild_cfg_edges;
use super::ir::{
    Block, FnCfg, GLSL_SMAX, GLSL_UMIN, ModInfo, OP_CONVERT_U_TO_PTR, OP_FUNCTION_CALL, OP_PHI,
    OP_STORE, rebuild_module,
};
use super::ops::is_pure_gvn_op;
use super::spv::{PsbScalarTypes, find_psb_scalar_types, get_or_add_u64_const};

#[path = "probes_slim_batch_raw.rs"]
mod raw;

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = ModInfo::scan(&w, &insts);
    let fn_spans = find_functions(&insts);
    let splat_id = fn_spans.iter().find_map(|&(fs, _)| {
        let fid = ops_of(&w, insts[fs])[1];
        (info.fn_names.get(&fid).map(String::as_str) == Some("typed_st_splat")).then_some(fid)
    })?;
    let ty = find_psb_scalar_types(&info)?;
    let mut bound = w[3];
    let mut extra_consts: Vec<Vec<u32>> = Vec::new();
    let mut replacements: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut total_fused = 0usize;
    let mut s4_helper: Option<raw::S4Helper> = None;

    for &(fs, fe) in &fn_spans {
        if ops_of(&w, insts[fs])[1] == splat_id {
            continue;
        }
        let Some(mut cfg) = FnCfg::parse(&w, &insts, fs, fe) else { continue };
        let fused = fuse_in_fn(&w, &insts, &mut cfg, &mut info, &ty, splat_id, &mut s4_helper, &mut bound, &mut extra_consts);
        if fused > 0 {
            total_fused += fused;
            let mut body = Vec::new();
            cfg.rebuild(&mut body);
            replacements.insert(fs, body);
        }
    }
    if total_fused == 0 {
        return None;
    }
    let mut out = rebuild_module(&w, &insts, bound, info.const_end_idx, &extra_consts, &replacements, &fn_spans);
    if let Some(ref h) = s4_helper {
        let c_not3 = info.const_u32_by_ty[&(ty.u32_ty, 0xFFFF_FFFC)];
        out = raw::append_s4_helper(out, h, ty.bool_ty, ty.u32_ty, ty.u64_ty, c_not3);
    }
    Some((out, total_fused))
}

struct Site {
    head_idx: usize,
    then_idx: usize,
    else_idx: usize,
    merge_idx: usize,
    else_blocks: Vec<usize>, // in original order, excluding merge_idx
    prefix_insts: Vec<Vec<u32>>,
    cond: u32,
    base: u32,
    off: u32,
    len: u32,
    fmt: u32,
    val: u32,
    call_void_ty: u32,
}

fn match_site(cfg: &FnCfg, head_idx: usize, splat_id: u32, glsl_ext: u32, require_pure_prefix: bool) -> Option<Site> {
    let blk = &cfg.blocks[head_idx];
    let n = blk.insts.len();
    if n < 2 {
        return None;
    }
    let (sm, bc) = (&blk.insts[n - 2], &blk.insts[n - 1]);
    if (sm[0] & 0xFFFF) != OP_SELECTION_MERGE
        || (bc[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL
        || bc.len() < 4
    {
        return None;
    }
    let prefix = &blk.insts[..n - 2];
    if require_pure_prefix
        && !prefix.iter().all(|i| is_pure_gvn_op(i[0] & 0xFFFF, glsl_ext, i))
    {
        return None;
    }
    let then_idx = *cfg.label_to_blk.get(&bc[2])?;
    let else_idx = *cfg.label_to_blk.get(&bc[3])?;
    let merge_idx = *cfg.label_to_blk.get(&sm[1])?;
    let then_blk = &cfg.blocks[then_idx];
    if then_blk.insts.len() != 2 {
        return None;
    }
    let (call, br) = (&then_blk.insts[0], &then_blk.insts[1]);
    if (call[0] & 0xFFFF) != OP_FUNCTION_CALL
        || call.len() != 9
        || call[3] != splat_id
        || (br[0] & 0xFFFF) != OP_BRANCH
        || br[1] != cfg.blocks[merge_idx].label
    {
        return None;
    }
    // Require `merge_idx` to have no `OpPhi` instructions.
    if cfg.blocks[merge_idx].insts.iter().any(|i| (i[0] & 0xFFFF) == OP_PHI) {
        return None;
    }
    // Collect the self-contained single-exit `else_idx -> merge_idx` sub-CFG.
    let mut seen: HashSet<usize> = HashSet::new();
    let mut else_blocks = Vec::new();
    let mut stack = vec![else_idx];
    while let Some(u) = stack.pop() {
        if u == merge_idx || !seen.insert(u) {
            continue;
        }
        else_blocks.push(u);
        if else_blocks.len() > 24 {
            return None;
        }
        for &s in &cfg.blocks[u].succs {
            if s != merge_idx && !seen.contains(&s) {
                stack.push(s);
            }
        }
    }
    // Order `else_blocks` by original block index (preserves structured SPIR-V order).
    else_blocks.sort_unstable();
    // Ensure `else_idx` is the first block and NO external block jumps into `else_blocks`.
    if else_blocks.is_empty() || else_blocks[0] != else_idx {
        return None;
    }
    for (i, b) in cfg.blocks.iter().enumerate() {
        if i == head_idx || seen.contains(&i) {
            continue;
        }
        if b.succs.iter().any(|s| seen.contains(s)) {
            return None;
        }
    }
    // Also ensure nothing inside `else_blocks` branches back to `head_idx` or exits except to `merge_idx`.
    for &u in &else_blocks {
        if cfg.blocks[u].succs.iter().any(|s| *s != merge_idx && !seen.contains(s)) {
            return None;
        }
    }
    Some(Site {
        head_idx,
        then_idx,
        else_idx,
        merge_idx,
        else_blocks,
        prefix_insts: prefix.to_vec(),
        cond: bc[1],
        base: call[4],
        off: call[5],
        len: call[6],
        fmt: call[7],
        val: call[8],
        call_void_ty: call[1],
    })
}

#[allow(clippy::too_many_arguments)]
fn fuse_in_fn(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    cfg: &mut FnCfg,
    info: &mut ModInfo,
    ty: &PsbScalarTypes,
    splat_id: u32,
    s4_helper: &mut Option<raw::S4Helper>,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> usize {
    let mut fused_calls = 0usize;
    let mut consumed_blocks: HashSet<usize> = HashSet::new();
    let mut chains: Vec<Vec<Site>> = Vec::new();

    let mut b = 0;
    while b < cfg.blocks.len() {
        if consumed_blocks.contains(&b) {
            b += 1;
            continue;
        }
        let Some(first) = match_site(cfg, b, splat_id, info.glsl_ext, false) else {
            b += 1;
            continue;
        };
        let key = (first.cond, first.base, first.len, first.fmt);
        let mut chain = vec![first];
        loop {
            let next_idx = chain.last().unwrap().merge_idx;
            if consumed_blocks.contains(&next_idx)
                || chain.iter().any(|s| s.head_idx == next_idx)
            {
                break;
            }
            let Some(next) = match_site(cfg, next_idx, splat_id, info.glsl_ext, true) else {
                break;
            };
            if (next.cond, next.base, next.len, next.fmt) != key {
                break;
            }
            // Check none of `next.prefix_insts` depend on anything inside `else_blocks`
            // (guaranteed by SSA dominance since `next_idx` is post-merge).
            chain.push(next);
        }
        if chain.len() >= 2 {
            // Ensure no block outside the chain jumps into interior merge blocks.
            let mut internal: HashSet<usize> = HashSet::new();
            for (k, s) in chain.iter().enumerate() {
                if k > 0 {
                    internal.insert(s.head_idx);
                }
                internal.insert(s.then_idx);
                for &eb in &s.else_blocks {
                    internal.insert(eb);
                }
            }
            let bad_entry = cfg.blocks.iter().enumerate().any(|(i, blk)| {
                !internal.contains(&i)
                    && i != chain[0].head_idx
                    && blk.succs.iter().any(|s| internal.contains(s))
            });
            if !bad_entry {
                for &idx in &internal {
                    consumed_blocks.insert(idx);
                }
                fused_calls += chain.len();
                chains.push(chain);
            }
        }
        b += 1;
    }
    if chains.is_empty() {
        return 0;
    }

    let void_ty = chains[0][0].call_void_ty;
    let c0 = info.get_or_add_u32_const(ty.u32_ty, 0, bound, extra_consts);
    let c1 = info.get_or_add_u32_const(ty.u32_ty, 1, bound, extra_consts);
    let c3 = info.get_or_add_u32_const(ty.u32_ty, 3, bound, extra_consts);
    let c48 = info.get_or_add_u32_const(ty.u32_ty, 48, bound, extra_consts);
    let c52 = info.get_or_add_u32_const(ty.u32_ty, 52, bound, extra_consts);
    let c255 = info.get_or_add_u32_const(ty.u32_ty, 0xFF, bound, extra_consts);
    let c65535 = info.get_or_add_u32_const(ty.u32_ty, 0xFFFF, bound, extra_consts);
    let c_not3 = info.get_or_add_u32_const(ty.u32_ty, 0xFFFF_FFFC, bound, extra_consts);
    let cu64k_64 = get_or_add_u64_const(w, insts, ty.u64_ty, 65536, bound, extra_consts);
    let cu_not3_64 =
        get_or_add_u64_const(w, insts, ty.u64_ty, 0xFFFF_FFFF_FFFF_FFFC, bound, extra_consts);

    let chain_by_head: HashMap<usize, Vec<Site>> =
        chains.into_iter().map(|c| (c[0].head_idx, c)).collect();
    let old_blocks = std::mem::take(&mut cfg.blocks);
    let mut new_blocks = Vec::with_capacity(old_blocks.len() + fused_calls * 3);

    for (i, blk) in old_blocks.iter().enumerate() {
        if consumed_blocks.contains(&i) {
            continue;
        }
        let Some(chain) = chain_by_head.get(&i) else {
            new_blocks.push(Block {
                label: blk.label,
                insts: blk.insts.clone(),
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
            continue;
        };
        emit_fused_chain(
            &old_blocks,
            chain,
            ty,
            void_ty,
            splat_id,
            (c0, c1, c3, c48, c52, c255, c65535, c_not3, cu64k_64, cu_not3_64),
            s4_helper,
            bound,
            &mut new_blocks,
        );
    }

    cfg.blocks = new_blocks;
    rebuild_cfg_edges(cfg);
    fused_calls
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_chain(
    old_blocks: &[Block],
    chain: &[Site],
    ty: &PsbScalarTypes,
    void_ty: u32,
    splat_id: u32,
    consts: (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32),
    s4_helper: &mut Option<raw::S4Helper>,
    bound: &mut u32,
    out: &mut Vec<Block>,
) {
    let (c0, c1, c3, c48, c52, c255, c65535, c_not3, cu64k_64, cu_not3_64) = consts;
    let mut fresh = || {
        let id = *bound;
        *bound += 1;
        id
    };
    let head_lbl = old_blocks[chain[0].head_idx].label;
    let done_lbl = old_blocks[chain.last().unwrap().merge_idx].label;
    let (cond, base, len, fmt) = (chain[0].cond, chain[0].base, chain[0].len, chain[0].fmt);

    let (lbl_typed, lbl_r8u, lbl_not_r8u, lbl_r16u, lbl_slow, lbl_r16u_m, lbl_raw) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());

    // Head: all pure prefix insts hoisted in order + single branch on `cond`.
    let mut head_insts = Vec::new();
    for s in chain {
        head_insts.extend(s.prefix_insts.iter().cloned());
    }
    head_insts.push(encode(OP_SELECTION_MERGE, &[done_lbl, 0]));
    head_insts.push(encode(OP_BRANCH_CONDITIONAL, &[cond, lbl_typed, lbl_raw]));
    out.push(Block {
        label: head_lbl,
        insts: head_insts,
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });

    // Typed batch entry: compute common base/bounds setup ONCE!
    let (base_u32, base_mis, aligned_base, not_mis, min_len, add_len, smax1, sub3, bound_lim, base_ok) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let is_r8u = fresh();
    out.push(Block {
        label: lbl_typed,
        insts: vec![
            encode(Op::UConvert as u32, &[ty.u32_ty, base_u32, base]),
            encode(Op::BitwiseAnd as u32, &[ty.u32_ty, base_mis, base_u32, c3]),
            encode(Op::BitwiseAnd as u32, &[ty.u64_ty, aligned_base, base, cu_not3_64]),
            encode(Op::Not as u32, &[ty.u32_ty, not_mis, base_mis]),
            encode(Op::ExtInst as u32, &[ty.u32_ty, min_len, ty.glsl_ext, GLSL_UMIN, len, not_mis]),
            encode(Op::IAdd as u32, &[ty.u32_ty, add_len, min_len, base_mis]),
            encode(Op::ExtInst as u32, &[ty.u32_ty, smax1, ty.glsl_ext, GLSL_SMAX, add_len, c0]),
            encode(Op::ISub as u32, &[ty.u32_ty, sub3, smax1, c3]),
            encode(Op::ExtInst as u32, &[ty.u32_ty, bound_lim, ty.glsl_ext, GLSL_SMAX, sub3, c0]),
            encode(Op::UGreaterThanEqual as u32, &[ty.bool_ty, base_ok, aligned_base, cu64k_64]),
            encode(Op::IEqual as u32, &[ty.bool_ty, is_r8u, fmt, c48]),
            encode(OP_SELECTION_MERGE, &[done_lbl, 0]),
            encode(OP_BRANCH_CONDITIONAL, &[is_r8u, lbl_r8u, lbl_not_r8u]),
        ],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });
    // Wait: `lbl_typed` CANNOT share `done_lbl` as its merge block (two active selections
    // with same merge block is invalid SPIR-V!). Give it its own `lbl_typed_merge`.
    let lbl_typed_merge = fresh();
    let typed_last = out.last_mut().unwrap();
    let tlen = typed_last.insts.len();
    typed_last.insts[tlen - 2][1] = lbl_typed_merge;

    // Fast path 1: fmt == 48 (R8_UINT) — k straight-line bounds-checked OpStore uchar!
    emit_r8_or_r16_batch(
        out,
        lbl_r8u,
        lbl_typed_merge,
        chain,
        ty,
        (base_mis, aligned_base, bound_lim, base_ok),
        (c255, c_not3),
        false,
        &mut fresh,
    );

    // Check fmt == 52 (R16_UINT) && all offsets+base 2-byte aligned!
    let mut or_acc = base_u32;
    let mut al_insts = Vec::new();
    for s in chain {
        let next_or = fresh();
        al_insts.push(encode(Op::BitwiseOr as u32, &[ty.u32_ty, next_or, or_acc, s.off]));
        or_acc = next_or;
    }
    let (or_and1, all_al2, is_r16u, is_r16u_al) = (fresh(), fresh(), fresh(), fresh());
    al_insts.extend([
        encode(Op::BitwiseAnd as u32, &[ty.u32_ty, or_and1, or_acc, c1]),
        encode(Op::IEqual as u32, &[ty.bool_ty, all_al2, or_and1, c0]),
        encode(Op::IEqual as u32, &[ty.bool_ty, is_r16u, fmt, c52]),
        encode(Op::LogicalAnd as u32, &[ty.bool_ty, is_r16u_al, is_r16u, all_al2]),
        encode(OP_SELECTION_MERGE, &[lbl_r16u_m, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[is_r16u_al, lbl_r16u, lbl_slow]),
    ]);
    out.push(Block {
        label: lbl_not_r8u,
        insts: al_insts,
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });

    emit_r8_or_r16_batch(
        out,
        lbl_r16u,
        lbl_r16u_m,
        chain,
        ty,
        (base_mis, aligned_base, bound_lim, base_ok),
        (c65535, c_not3),
        true,
        &mut fresh,
    );

    // Fallback: call `typed_st_splat` for each store.
    let mut slow_insts = Vec::with_capacity(chain.len() + 1);
    for s in chain {
        slow_insts.push(encode(
            OP_FUNCTION_CALL,
            &[void_ty, fresh(), splat_id, base, s.off, len, fmt, s.val],
        ));
    }
    slow_insts.push(encode(OP_BRANCH, &[lbl_r16u_m]));
    out.push(Block {
        label: lbl_slow,
        insts: slow_insts,
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });
    out.push(Block {
        label: lbl_r16u_m,
        insts: vec![encode(OP_BRANCH, &[lbl_typed_merge])],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });
    out.push(Block {
        label: lbl_typed_merge,
        insts: vec![encode(OP_BRANCH, &[done_lbl])],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });

    // Raw path: fuse into a single `if (stride >= 16)` when all arms match,
    // otherwise chain original `else_blocks` sequentially into `done_lbl`.
    let else_lists: Vec<&[usize]> = chain.iter().map(|s| s.else_blocks.as_slice()).collect();
    let bases: Vec<u32> = chain.iter().map(|s| s.base).collect();
    let offs: Vec<u32> = chain.iter().map(|s| s.off).collect();
    let vals: Vec<u32> = chain.iter().map(|s| s.val).collect();
    if raw::try_emit_fused_raw(
        out, lbl_raw, done_lbl, old_blocks, &else_lists, &bases, &offs, &vals,
        void_ty, ty.bool_ty, ty.u32_ty, ty.u64_ty, c_not3, s4_helper, &mut fresh,
    ) {
        return;
    }
    out.push(Block {
        label: lbl_raw,
        insts: vec![encode(OP_BRANCH, &[old_blocks[chain[0].else_idx].label])],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });
    for (k, s) in chain.iter().enumerate() {
        let old_m_lbl = old_blocks[s.merge_idx].label;
        let new_m_lbl = if k + 1 < chain.len() {
            old_blocks[chain[k + 1].else_idx].label
        } else {
            done_lbl
        };
        for &eb in &s.else_blocks {
            let mut insts = old_blocks[eb].insts.clone();
            for inst in &mut insts {
                let op = inst[0] & 0xFFFF;
                if (op == OP_BRANCH || op == OP_SELECTION_MERGE) && inst[1] == old_m_lbl {
                    inst[1] = new_m_lbl;
                } else if op == OP_BRANCH_CONDITIONAL {
                    if inst[2] == old_m_lbl {
                        inst[2] = new_m_lbl;
                    }
                    if inst[3] == old_m_lbl {
                        inst[3] = new_m_lbl;
                    }
                }
            }
            out.push(Block {
                label: old_blocks[eb].label,
                insts,
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_r8_or_r16_batch(
    out: &mut Vec<Block>,
    entry_lbl: u32,
    exit_lbl: u32,
    chain: &[Site],
    ty: &PsbScalarTypes,
    common: (u32, u32, u32, u32),
    consts: (u32, u32),
    is_16: bool,
    fresh: &mut dyn FnMut() -> u32,
) {
    let (base_mis, aligned_base, bound_lim, base_ok) = common;
    let (c_max, c_not3) = consts;
    let (elem_ty, ptr_ty, align) = if is_16 {
        (ty.ushort_ty, ty.ptr_ushort, 2u32)
    } else {
        (ty.uchar_ty, ty.ptr_uchar, 1u32)
    };
    let mut cur_lbl = entry_lbl;
    for s in chain {
        let store_lbl = fresh();
        let next_lbl = fresh();
        let (byte_off, no_wrap, dw_off, in_lo, in_1, in_b) =
            (fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
        out.push(Block {
            label: cur_lbl,
            insts: vec![
                encode(Op::IAdd as u32, &[ty.u32_ty, byte_off, s.off, base_mis]),
                encode(Op::UGreaterThanEqual as u32, &[ty.bool_ty, no_wrap, byte_off, s.off]),
                encode(Op::BitwiseAnd as u32, &[ty.u32_ty, dw_off, byte_off, c_not3]),
                encode(Op::ULessThan as u32, &[ty.bool_ty, in_lo, dw_off, bound_lim]),
                encode(Op::LogicalAnd as u32, &[ty.bool_ty, in_1, base_ok, no_wrap]),
                encode(Op::LogicalAnd as u32, &[ty.bool_ty, in_b, in_1, in_lo]),
                encode(OP_SELECTION_MERGE, &[next_lbl, 0]),
                encode(OP_BRANCH_CONDITIONAL, &[in_b, store_lbl, next_lbl]),
            ],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        let (vm, vc, bo64, addr, ptr) = (fresh(), fresh(), fresh(), fresh(), fresh());
        out.push(Block {
            label: store_lbl,
            insts: vec![
                encode(Op::ExtInst as u32, &[ty.u32_ty, vm, ty.glsl_ext, GLSL_UMIN, s.val, c_max]),
                encode(Op::UConvert as u32, &[elem_ty, vc, vm]),
                encode(Op::UConvert as u32, &[ty.u64_ty, bo64, byte_off]),
                encode(Op::IAdd as u32, &[ty.u64_ty, addr, aligned_base, bo64]),
                encode(OP_CONVERT_U_TO_PTR, &[ptr_ty, ptr, addr]),
                encode(OP_STORE, &[ptr, vc, 2, align]),
                encode(OP_BRANCH, &[next_lbl]),
            ],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        cur_lbl = next_lbl;
    }
    out.push(Block {
        label: cur_lbl,
        insts: vec![encode(OP_BRANCH, &[exit_lbl])],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });
}
