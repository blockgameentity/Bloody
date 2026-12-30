//! Dedicated `typed_st_splat(base, off, len, fmt, v)` helper cloning for
//! `VICTORY_PROBES_SLIM=1`.
//!
//! Across the `indirect_light_probes` family, 55/56 `typed_st` calls pass four
//! identical components `(v, v, v, v)`:
//! - `eed314ce` (`CS_Primary_GatherCopy`, #1 shader): 9/9 (6x same descriptor)
//! - `80229e66` (`CS_IrradianceCache_GatherCopy`): 9/9 (6x same descriptor)
//! - `f5ee6f5f` (`CS_Primary_GatherVBuffer_WithFar`): 21/21 (8x, 6x, 3x)
//! - `3e239f11` (`CS_IrradianceCache_GatherVBuffer_WithFar`): 13/13 (6x, 3x)
//! - `c5860430` (`CS_IrradianceCache_Shade`, #22): 2/2 (2x same descriptor)
//! - `3f197610` (`CS_IrradianceCache_ShadeVerify`, #28): 1/2
//!
//! Calling the 8-arg `Inline` `typed_st` expands 4 `typed_enc` calls (with 4
//! `OpSwitch`es) and a 2-iter `OpLoopMerge` containing `OpAtomicAnd` +
//! `OpAtomicOr` at EVERY call site (36 `OpSwitch`es in `eed314ce`, 84 in
//! `f5ee6f5f`). Cloning a compact 5-arg `typed_st_splat` gives:
//! - Direct `OpStore uchar` for `fmt == 48` (`R8_UINT`) and `wc==0 && ncomp==1`.
//! - Direct `OpStore ushort` for `fmt == 52` (`R16_UINT`), `wc==1 && ncomp==1`,
//!   and `wc==0 && ncomp==2` when 2-byte aligned.
//! - Direct `OpStore uint` (1 or 2 dwords, ZERO loop, ZERO atomics!) for
//!   aligned `RGBA8_*`, `RG16_*`, and `RGBA16_*` splat stores with ONE
//!   `typed_enc` call.
//! - Exact fallback to `typed_st(base, off, len, fmt, v, v, v, v)` (with
//!   `FunctionControl = None` so it never explodes code size) for all rare
//!   formats or unaligned partial-dword stores.

use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, encode, find_functions, ops_of, to_bytes,
    to_words,
};
use super::ir::{
    GLSL_SMAX, GLSL_UMIN, ModInfo, OP_CONVERT_U_TO_PTR, OP_FUNCTION_CALL, OP_STORE,
};
use super::spv::{PsbScalarTypes, find_psb_scalar_types, get_or_add_u64_const};

struct SplatTypes {
    void_ty: u32,
    v4u_ty: u32,
    null_v4: u32,
    psb: PsbScalarTypes,
}

fn find_splat_types(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    info: &ModInfo,
    ts_span: (usize, usize),
    typed_enc_id: u32,
) -> Option<SplatTypes> {
    let psb = find_psb_scalar_types(info)?;
    let mut v4u_ty = 0u32;
    let mut null_v4 = 0u32;
    for &inst in &insts[ts_span.0..=ts_span.1] {
        if inst.op == OP_FUNCTION_CALL {
            let o = ops_of(w, inst);
            if o.len() >= 8 && o[2] == typed_enc_id {
                v4u_ty = o[0];
                null_v4 = o[7];
                break;
            }
        }
    }
    let void_ty = ops_of(w, insts[ts_span.0]).first().copied().unwrap_or(0);
    if void_ty == 0 || v4u_ty == 0 || null_v4 == 0 {
        return None;
    }
    Some(SplatTypes { void_ty, v4u_ty, null_v4, psb })
}

/// Runs dedicated `typed_st_splat` cloning and rewrites all `(v, v, v, v)`
/// calls to `typed_st` (plus clears `Inline` on the fallback `typed_st` so
/// rare-format branches never inline 3 extra `typed_enc` switches).
/// Returns `Some((new_bytes, num_rewritten_calls))`.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = ModInfo::scan(&w, &insts);
    let fn_spans = find_functions(&insts);

    let mut typed_st_id = 0u32;
    let mut typed_st_span = None;
    let mut typed_enc_id = 0u32;
    let mut typed_enc_span = None;
    let mut already_has_splat = false;
    for &(fs, fe) in &fn_spans {
        let fid = ops_of(&w, insts[fs])[1];
        if let Some(name) = info.fn_names.get(&fid) {
            if name == "typed_st" {
                typed_st_id = fid;
                typed_st_span = Some((fs, fe));
            } else if name == "typed_enc" {
                typed_enc_id = fid;
                typed_enc_span = Some((fs, fe));
            } else if name == "typed_st_splat" {
                already_has_splat = true;
            }
        }
    }
    if already_has_splat || typed_st_id == 0 || typed_enc_id == 0 {
        return None;
    }
    let ts_span = typed_st_span?;
    if count_splat_calls(&w, &insts, &fn_spans, typed_st_id) == 0 {
        return None;
    }
    let mut ts_ty = find_splat_types(&w, &insts, &info, ts_span, typed_enc_id)?;
    let param_count = insts[ts_span.0..=ts_span.1]
        .iter()
        .filter(|i| i.op == Op::FunctionParameter as u32)
        .count();
    if param_count != 8 {
        return None;
    }

    let mut bound = w[3];
    let mut extra_consts: Vec<Vec<u32>> = Vec::new();
    // Base shaders construct the initial zero `v4uint` inside `%typed_st` with
    // `OpCompositeConstruct` instead of `OpConstantNull %v4uint`; ensure a
    // module-scope zero constant exists so `typed_st_splat` can fire on both!
    if !is_constant_def(&w, &insts, ts_ty.null_v4) {
        ts_ty.null_v4 = get_or_add_v4_null(&w, &insts, ts_ty.v4u_ty, &mut bound, &mut extra_consts);
    }
    let fn_ty_id = bound;
    bound += 1;
    extra_consts.push(encode(
        Op::TypeFunction as u32,
        &[
            fn_ty_id,
            ts_ty.void_ty,
            ts_ty.psb.u64_ty,
            ts_ty.psb.u32_ty,
            ts_ty.psb.u32_ty,
            ts_ty.psb.u32_ty,
            ts_ty.psb.u32_ty,
        ],
    ));
    let splat_fn_id = bound;
    bound += 1;

    let splat_fn = build_splat_fn(
        &w,
        &insts,
        &mut info,
        &ts_ty,
        fn_ty_id,
        splat_fn_id,
        typed_st_id,
        typed_enc_id,
        &mut bound,
        &mut extra_consts,
    );

    let name_words = encode_name(splat_fn_id, "typed_st_splat");
    let mut inserted_name = false;
    let mut out = Vec::with_capacity(w.len() + extra_consts.len() * 6 + splat_fn.len() * 5);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;

    let mut rewritten = 0usize;
    for (idx, &inst) in insts.iter().enumerate() {
        if idx == info.const_end_idx {
            for c in &extra_consts {
                out.extend_from_slice(c);
            }
        }
        if !inserted_name && inst.op == Op::Name as u32 {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
            out.extend_from_slice(&name_words);
            inserted_name = true;
            continue;
        }
        if (idx == ts_span.0 || typed_enc_span.is_some_and(|(es, _)| idx == es))
            && inst.op == Op::Function as u32
        {
            let mut fn_w = w[inst.at..inst.at + inst.len].to_vec();
            if fn_w.len() == 5 {
                fn_w[3] &= !1; // clear Inline -> None (0) for cold fallback & typed_enc
            }
            out.extend_from_slice(&fn_w);
            continue;
        }
        if idx == ts_span.1 {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
            for line in &splat_fn {
                out.extend_from_slice(line);
            }
            continue;
        }
        if (idx < ts_span.0 || idx > ts_span.1) && inst.op == OP_FUNCTION_CALL {
            let o = ops_of(&w, inst);
            if o.len() == 11
                && o[2] == typed_st_id
                && o[7] == o[8]
                && o[8] == o[9]
                && o[9] == o[10]
            {
                out.extend_from_slice(&encode(
                    OP_FUNCTION_CALL,
                    &[o[0], o[1], splat_fn_id, o[3], o[4], o[5], o[6], o[7]],
                ));
                rewritten += 1;
                continue;
            }
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
    }
    if rewritten == 0 {
        return None;
    }
    Some((to_bytes(&out), rewritten))
}

fn count_splat_calls(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    fn_spans: &[(usize, usize)],
    typed_st_id: u32,
) -> usize {
    let mut n = 0usize;
    for &(fs, fe) in fn_spans {
        if ops_of(w, insts[fs])[1] == typed_st_id {
            continue;
        }
        for &inst in &insts[fs..=fe] {
            if inst.op == OP_FUNCTION_CALL {
                let o = ops_of(w, inst);
                if o.len() == 11
                    && o[2] == typed_st_id
                    && o[7] == o[8]
                    && o[8] == o[9]
                    && o[9] == o[10]
                {
                    n += 1;
                }
            }
        }
    }
    n
}

fn is_constant_def(w: &[u32], insts: &[super::super::guard_spv::Inst], id: u32) -> bool {
    for &inst in insts {
        if inst.op == Op::Function as u32 {
            break;
        }
        if inst.op == Op::Constant as u32
            || inst.op == Op::ConstantComposite as u32
            || inst.op == Op::ConstantNull as u32
        {
            let o = ops_of(w, inst);
            if o.len() >= 2 && o[1] == id {
                return true;
            }
        }
    }
    false
}

fn get_or_add_v4_null(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    v4u_ty: u32,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> u32 {
    for &inst in insts {
        if inst.op == Op::Function as u32 {
            break;
        }
        if inst.op == Op::ConstantNull as u32 {
            let o = ops_of(w, inst);
            if o.len() == 2 && o[0] == v4u_ty {
                return o[1];
            }
        }
    }
    let id = *bound;
    *bound += 1;
    extra_consts.push(encode(Op::ConstantNull as u32, &[v4u_ty, id]));
    id
}

fn encode_name(id: u32, name: &str) -> Vec<u32> {
    let mut b = name.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    let mut ops = Vec::with_capacity(1 + b.len() / 4);
    ops.push(id);
    for &chunk in b.as_chunks::<4>().0 {
        ops.push(u32::from_le_bytes(chunk));
    }
    encode(Op::Name as u32, &ops)
}

/// Builds a strictly structured `typed_st_splat` CFG with no early returns
/// inside nested selections (every arm branches cleanly to its merge block).
#[allow(clippy::too_many_arguments)]
fn build_splat_fn(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    info: &mut ModInfo,
    ty: &SplatTypes,
    fn_ty_id: u32,
    splat_fn_id: u32,
    typed_st_id: u32,
    typed_enc_id: u32,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> Vec<Vec<u32>> {
    let u32_ty = ty.psb.u32_ty;
    let bool_ty = ty.psb.bool_ty;
    let u64_ty = ty.psb.u64_ty;
    let glsl_ext = ty.psb.glsl_ext;
    let (uchar_ty, ushort_ty, ptr_uchar, ptr_ushort, ptr_uint) = (
        ty.psb.uchar_ty,
        ty.psb.ushort_ty,
        ty.psb.ptr_uchar,
        ty.psb.ptr_ushort,
        ty.psb.ptr_uint,
    );
    let cu = |info: &mut ModInfo, val: u32, bound: &mut u32, ec: &mut Vec<Vec<u32>>| {
        info.get_or_add_u32_const(u32_ty, val, bound, ec)
    };
    let c0 = cu(info, 0, bound, extra_consts);
    let c1 = cu(info, 1, bound, extra_consts);
    let c2 = cu(info, 2, bound, extra_consts);
    let c3 = cu(info, 3, bound, extra_consts);
    let c4 = cu(info, 4, bound, extra_consts);
    let c48 = cu(info, 48, bound, extra_consts);
    let c52 = cu(info, 52, bound, extra_consts);
    let c255 = cu(info, 0xFF, bound, extra_consts);
    let c65535 = cu(info, 0xFFFF, bound, extra_consts);
    let c_not3 = cu(info, 0xFFFF_FFFC, bound, extra_consts);
    let c_rep8_2 = cu(info, 0x0101, bound, extra_consts);
    let c_rep8_4 = cu(info, 0x0101_0101, bound, extra_consts);
    let c_rep16_2 = cu(info, 0x0001_0001, bound, extra_consts);
    let cu0_64 = get_or_add_u64_const(w, insts, u64_ty, 0, bound, extra_consts);
    let cu4_64 = get_or_add_u64_const(w, insts, u64_ty, 4, bound, extra_consts);
    let cu64k_64 = get_or_add_u64_const(w, insts, u64_ty, 65536, bound, extra_consts);
    let cu_not3_64 =
        get_or_add_u64_const(w, insts, u64_ty, 0xFFFF_FFFF_FFFF_FFFC, bound, extra_consts);
    let mut fresh = || {
        let id = *bound;
        *bound += 1;
        id
    };

    let (p_base, p_off, p_len, p_fmt, p_v) = (fresh(), fresh(), fresh(), fresh(), fresh());
    let (lbl_entry, lbl_r8u, lbl_not_r8u, lbl_r8u_s, lbl_r8u_e, lbl_r8u_merge) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (lbl_r16u, lbl_not_r16u, lbl_r16u_s, lbl_r16u_e, lbl_r16u_merge) =
        (fresh(), fresh(), fresh(), fresh(), fresh());
    let (lbl_enc, lbl_not_direct, lbl_direct_merge) = (fresh(), fresh(), fresh());
    let (lbl_b1, lbl_b1_s, lbl_b1_e, lbl_not_b1, lbl_b1_m) =
        (fresh(), fresh(), fresh(), fresh(), fresh());
    let (lbl_h1, lbl_h1_s, lbl_h1_e, lbl_not_h1, lbl_h1_m) =
        (fresh(), fresh(), fresh(), fresh(), fresh());
    let (lbl_w4, lbl_w4_s, lbl_w4_e, lbl_w8, lbl_w4_m) =
        (fresh(), fresh(), fresh(), fresh(), fresh());
    let (lbl_w8_s1, lbl_w8_e1, lbl_w8_s2, lbl_w8_e2) = (fresh(), fresh(), fresh(), fresh());

    // Common bounds computation (exact match to `typed_st`).
    let (base_u32, base_mis, byte_off, aligned_base, no_wrap, safe_base) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (not_mis, min_len, add_len, safe_len, dw_off, smax1, sub3, bound_lim, in_b_lo, in_b_hi, in_b) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (is_r8u, bo_and1, align2, is_r16u, is_r16u_al, byte_off_64, addr_byte) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (v8_m, v8_c, p8, v16_m, v16_c, p16) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (wc, nf, wc0, wc1, nf_nz, wc0_ok, nc_m1, bo_and3, is_al4) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (nc1, nc2, nc4, is_b1, nc2_8, nc1_16, is_h1_a, is_h1) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (is_w4_a, is_w4_b, is_w4_any, is_w4, is_w8_raw, is_w8_al, d1, d2, is_direct) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (enc_v, e0, b1_c, b1_p, h_rep, h_val, h1_c, h1_p) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (w4_r8, w4_r16, w4_val, w4_p, w8_val, w8_p1, dw_off_p4, in_b2_lo, in_b2, addr2, w8_p2) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());

    vec![
        // FunctionControl = Inline (1): compact fast paths, single `typed_enc`, rare fallback call.
        encode(Op::Function as u32, &[ty.void_ty, splat_fn_id, 1, fn_ty_id]),
        encode(Op::FunctionParameter as u32, &[u64_ty, p_base]),
        encode(Op::FunctionParameter as u32, &[u32_ty, p_off]),
        encode(Op::FunctionParameter as u32, &[u32_ty, p_len]),
        encode(Op::FunctionParameter as u32, &[u32_ty, p_fmt]),
        encode(Op::FunctionParameter as u32, &[u32_ty, p_v]),
        encode(Op::Label as u32, &[lbl_entry]),
        encode(Op::UConvert as u32, &[u32_ty, base_u32, p_base]),
        encode(Op::BitwiseAnd as u32, &[u32_ty, base_mis, base_u32, c3]),
        encode(Op::IAdd as u32, &[u32_ty, byte_off, p_off, base_mis]),
        encode(Op::BitwiseAnd as u32, &[u64_ty, aligned_base, p_base, cu_not3_64]),
        encode(Op::UGreaterThanEqual as u32, &[bool_ty, no_wrap, byte_off, p_off]),
        encode(Op::Select as u32, &[u64_ty, safe_base, no_wrap, aligned_base, cu0_64]),
        encode(Op::Not as u32, &[u32_ty, not_mis, base_mis]),
        encode(Op::ExtInst as u32, &[u32_ty, min_len, glsl_ext, GLSL_UMIN, p_len, not_mis]),
        encode(Op::IAdd as u32, &[u32_ty, add_len, min_len, base_mis]),
        encode(Op::Select as u32, &[u32_ty, safe_len, no_wrap, add_len, c0]),
        encode(Op::BitwiseAnd as u32, &[u32_ty, dw_off, byte_off, c_not3]),
        encode(Op::ExtInst as u32, &[u32_ty, smax1, glsl_ext, GLSL_SMAX, safe_len, c0]),
        encode(Op::ISub as u32, &[u32_ty, sub3, smax1, c3]),
        encode(Op::ExtInst as u32, &[u32_ty, bound_lim, glsl_ext, GLSL_SMAX, sub3, c0]),
        encode(Op::ULessThan as u32, &[bool_ty, in_b_lo, dw_off, bound_lim]),
        encode(Op::UGreaterThanEqual as u32, &[bool_ty, in_b_hi, safe_base, cu64k_64]),
        encode(Op::LogicalAnd as u32, &[bool_ty, in_b, in_b_hi, in_b_lo]),
        encode(Op::UConvert as u32, &[u64_ty, byte_off_64, byte_off]),
        encode(Op::IAdd as u32, &[u64_ty, addr_byte, safe_base, byte_off_64]),
        encode(Op::IEqual as u32, &[bool_ty, is_r8u, p_fmt, c48]),
        encode(OP_SELECTION_MERGE, &[lbl_r8u_merge, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[is_r8u, lbl_r8u, lbl_not_r8u]),
        // Fast path 1: fmt == 48 (R8_UINT).
        encode(Op::Label as u32, &[lbl_r8u]),
        encode(OP_SELECTION_MERGE, &[lbl_r8u_e, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[in_b, lbl_r8u_s, lbl_r8u_e]),
        encode(Op::Label as u32, &[lbl_r8u_s]),
        encode(Op::ExtInst as u32, &[u32_ty, v8_m, glsl_ext, GLSL_UMIN, p_v, c255]),
        encode(Op::UConvert as u32, &[uchar_ty, v8_c, v8_m]),
        encode(OP_CONVERT_U_TO_PTR, &[ptr_uchar, p8, addr_byte]),
        encode(OP_STORE, &[p8, v8_c, 2, 1]),
        encode(OP_BRANCH, &[lbl_r8u_e]),
        encode(Op::Label as u32, &[lbl_r8u_e]),
        encode(OP_BRANCH, &[lbl_r8u_merge]),
        // Fast path 2: fmt == 52 (R16_UINT) && (byte_off & 1) == 0.
        encode(Op::Label as u32, &[lbl_not_r8u]),
        encode(Op::BitwiseAnd as u32, &[u32_ty, bo_and1, byte_off, c1]),
        encode(Op::IEqual as u32, &[bool_ty, align2, bo_and1, c0]),
        encode(Op::IEqual as u32, &[bool_ty, is_r16u, p_fmt, c52]),
        encode(Op::LogicalAnd as u32, &[bool_ty, is_r16u_al, is_r16u, align2]),
        encode(OP_SELECTION_MERGE, &[lbl_r16u_merge, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[is_r16u_al, lbl_r16u, lbl_not_r16u]),
        encode(Op::Label as u32, &[lbl_r16u]),
        encode(OP_SELECTION_MERGE, &[lbl_r16u_e, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[in_b, lbl_r16u_s, lbl_r16u_e]),
        encode(Op::Label as u32, &[lbl_r16u_s]),
        encode(Op::ExtInst as u32, &[u32_ty, v16_m, glsl_ext, GLSL_UMIN, p_v, c65535]),
        encode(Op::UConvert as u32, &[ushort_ty, v16_c, v16_m]),
        encode(OP_CONVERT_U_TO_PTR, &[ptr_ushort, p16, addr_byte]),
        encode(OP_STORE, &[p16, v16_c, 2, 2]),
        encode(OP_BRANCH, &[lbl_r16u_e]),
        encode(Op::Label as u32, &[lbl_r16u_e]),
        encode(OP_BRANCH, &[lbl_r16u_merge]),
        // Fast path 3: aligned 1/2/4/8-byte uniform-width splats (single `typed_enc`!).
        encode(Op::Label as u32, &[lbl_not_r16u]),
        encode(Op::BitFieldUExtract as u32, &[u32_ty, wc, p_fmt, c2, c2]),
        encode(Op::BitFieldUExtract as u32, &[u32_ty, nf, p_fmt, c4, c3]),
        encode(Op::IEqual as u32, &[bool_ty, wc0, wc, c0]),
        encode(Op::IEqual as u32, &[bool_ty, wc1, wc, c1]),
        encode(Op::INotEqual as u32, &[bool_ty, nf_nz, nf, c0]),
        encode(Op::LogicalAnd as u32, &[bool_ty, wc0_ok, wc0, nf_nz]),
        encode(Op::BitwiseAnd as u32, &[u32_ty, nc_m1, p_fmt, c3]),
        encode(Op::BitwiseAnd as u32, &[u32_ty, bo_and3, byte_off, c3]),
        encode(Op::IEqual as u32, &[bool_ty, is_al4, bo_and3, c0]),
        encode(Op::IEqual as u32, &[bool_ty, nc1, nc_m1, c0]),
        encode(Op::IEqual as u32, &[bool_ty, nc2, nc_m1, c1]),
        encode(Op::IEqual as u32, &[bool_ty, nc4, nc_m1, c3]),
        encode(Op::LogicalAnd as u32, &[bool_ty, is_b1, wc0_ok, nc1]),
        encode(Op::LogicalAnd as u32, &[bool_ty, nc2_8, wc0_ok, nc2]),
        encode(Op::LogicalAnd as u32, &[bool_ty, nc1_16, wc1, nc1]),
        encode(Op::LogicalOr as u32, &[bool_ty, is_h1_a, nc2_8, nc1_16]),
        encode(Op::LogicalAnd as u32, &[bool_ty, is_h1, is_h1_a, align2]),
        encode(Op::LogicalAnd as u32, &[bool_ty, is_w4_a, wc0_ok, nc4]),
        encode(Op::LogicalAnd as u32, &[bool_ty, is_w4_b, wc1, nc2]),
        encode(Op::LogicalOr as u32, &[bool_ty, is_w4_any, is_w4_a, is_w4_b]),
        encode(Op::LogicalAnd as u32, &[bool_ty, is_w4, is_w4_any, is_al4]),
        encode(Op::LogicalAnd as u32, &[bool_ty, is_w8_raw, wc1, nc4]),
        encode(Op::LogicalAnd as u32, &[bool_ty, is_w8_al, is_w8_raw, is_al4]),
        encode(Op::LogicalOr as u32, &[bool_ty, d1, is_b1, is_h1]),
        encode(Op::LogicalOr as u32, &[bool_ty, d2, is_w4, is_w8_al]),
        encode(Op::LogicalOr as u32, &[bool_ty, is_direct, d1, d2]),
        encode(OP_SELECTION_MERGE, &[lbl_direct_merge, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[is_direct, lbl_enc, lbl_not_direct]),
        // Direct encode + store.
        encode(Op::Label as u32, &[lbl_enc]),
        encode(
            OP_FUNCTION_CALL,
            &[ty.v4u_ty, enc_v, typed_enc_id, p_fmt, p_v, p_v, c0, ty.null_v4],
        ),
        encode(Op::CompositeExtract as u32, &[u32_ty, e0, enc_v, 0]),
        encode(OP_SELECTION_MERGE, &[lbl_b1_m, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[is_b1, lbl_b1, lbl_not_b1]),
        // 1 byte (R8_*)
        encode(Op::Label as u32, &[lbl_b1]),
        encode(OP_SELECTION_MERGE, &[lbl_b1_e, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[in_b, lbl_b1_s, lbl_b1_e]),
        encode(Op::Label as u32, &[lbl_b1_s]),
        encode(Op::UConvert as u32, &[uchar_ty, b1_c, e0]),
        encode(OP_CONVERT_U_TO_PTR, &[ptr_uchar, b1_p, addr_byte]),
        encode(OP_STORE, &[b1_p, b1_c, 2, 1]),
        encode(OP_BRANCH, &[lbl_b1_e]),
        encode(Op::Label as u32, &[lbl_b1_e]),
        encode(OP_BRANCH, &[lbl_b1_m]),
        // 2 bytes aligned (RG8_* or R16_*)
        encode(Op::Label as u32, &[lbl_not_b1]),
        encode(OP_SELECTION_MERGE, &[lbl_h1_m, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[is_h1, lbl_h1, lbl_not_h1]),
        encode(Op::Label as u32, &[lbl_h1]),
        encode(OP_SELECTION_MERGE, &[lbl_h1_e, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[in_b, lbl_h1_s, lbl_h1_e]),
        encode(Op::Label as u32, &[lbl_h1_s]),
        encode(Op::IMul as u32, &[u32_ty, h_rep, e0, c_rep8_2]),
        encode(Op::Select as u32, &[u32_ty, h_val, wc0_ok, h_rep, e0]),
        encode(Op::UConvert as u32, &[ushort_ty, h1_c, h_val]),
        encode(OP_CONVERT_U_TO_PTR, &[ptr_ushort, h1_p, addr_byte]),
        encode(OP_STORE, &[h1_p, h1_c, 2, 2]),
        encode(OP_BRANCH, &[lbl_h1_e]),
        encode(Op::Label as u32, &[lbl_h1_e]),
        encode(OP_BRANCH, &[lbl_h1_m]),
        // 4 bytes aligned (RGBA8_* or RG16_*)
        encode(Op::Label as u32, &[lbl_not_h1]),
        encode(OP_SELECTION_MERGE, &[lbl_w4_m, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[is_w4, lbl_w4, lbl_w8]),
        encode(Op::Label as u32, &[lbl_w4]),
        encode(OP_SELECTION_MERGE, &[lbl_w4_e, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[in_b, lbl_w4_s, lbl_w4_e]),
        encode(Op::Label as u32, &[lbl_w4_s]),
        encode(Op::IMul as u32, &[u32_ty, w4_r8, e0, c_rep8_4]),
        encode(Op::IMul as u32, &[u32_ty, w4_r16, e0, c_rep16_2]),
        encode(Op::Select as u32, &[u32_ty, w4_val, wc0_ok, w4_r8, w4_r16]),
        encode(OP_CONVERT_U_TO_PTR, &[ptr_uint, w4_p, addr_byte]),
        encode(OP_STORE, &[w4_p, w4_val, 2, 4]),
        encode(OP_BRANCH, &[lbl_w4_e]),
        encode(Op::Label as u32, &[lbl_w4_e]),
        encode(OP_BRANCH, &[lbl_w4_m]),
        // 8 bytes aligned (RGBA16_*)
        encode(Op::Label as u32, &[lbl_w8]),
        encode(Op::IMul as u32, &[u32_ty, w8_val, e0, c_rep16_2]),
        encode(OP_SELECTION_MERGE, &[lbl_w8_e1, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[in_b, lbl_w8_s1, lbl_w8_e1]),
        encode(Op::Label as u32, &[lbl_w8_s1]),
        encode(OP_CONVERT_U_TO_PTR, &[ptr_uint, w8_p1, addr_byte]),
        encode(OP_STORE, &[w8_p1, w8_val, 2, 4]),
        encode(OP_BRANCH, &[lbl_w8_e1]),
        encode(Op::Label as u32, &[lbl_w8_e1]),
        encode(Op::IAdd as u32, &[u32_ty, dw_off_p4, dw_off, c4]),
        encode(Op::ULessThan as u32, &[bool_ty, in_b2_lo, dw_off_p4, bound_lim]),
        encode(Op::LogicalAnd as u32, &[bool_ty, in_b2, in_b_hi, in_b2_lo]),
        encode(OP_SELECTION_MERGE, &[lbl_w8_e2, 0]),
        encode(OP_BRANCH_CONDITIONAL, &[in_b2, lbl_w8_s2, lbl_w8_e2]),
        encode(Op::Label as u32, &[lbl_w8_s2]),
        encode(Op::IAdd as u32, &[u64_ty, addr2, addr_byte, cu4_64]),
        encode(OP_CONVERT_U_TO_PTR, &[ptr_uint, w8_p2, addr2]),
        encode(OP_STORE, &[w8_p2, w8_val, 2, 4]),
        encode(OP_BRANCH, &[lbl_w8_e2]),
        encode(Op::Label as u32, &[lbl_w8_e2]),
        encode(OP_BRANCH, &[lbl_w4_m]),
        encode(Op::Label as u32, &[lbl_w4_m]),
        encode(OP_BRANCH, &[lbl_h1_m]),
        encode(Op::Label as u32, &[lbl_h1_m]),
        encode(OP_BRANCH, &[lbl_b1_m]),
        encode(Op::Label as u32, &[lbl_b1_m]),
        encode(OP_BRANCH, &[lbl_direct_merge]),
        // Rare fallback: call `typed_st(base, off, len, fmt, v, v, v, v)`.
        encode(Op::Label as u32, &[lbl_not_direct]),
        encode(
            OP_FUNCTION_CALL,
            &[ty.void_ty, fresh(), typed_st_id, p_base, p_off, p_len, p_fmt, p_v, p_v, p_v, p_v],
        ),
        encode(OP_BRANCH, &[lbl_direct_merge]),
        encode(Op::Label as u32, &[lbl_direct_merge]),
        encode(OP_BRANCH, &[lbl_r16u_merge]),
        encode(Op::Label as u32, &[lbl_r16u_merge]),
        encode(OP_BRANCH, &[lbl_r8u_merge]),
        encode(Op::Label as u32, &[lbl_r8u_merge]),
        encode(Op::Return as u32, &[]),
        encode(Op::FunctionEnd as u32, &[]),
    ]
}
