//! Outlines repeated inline 1-component `typed_ld` unpack DAGs into a single
//! shared pure helper function `typed_ld_1` for `VICTORY_PROBES_SLIM=1`.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_DECORATE, OP_EXT_INST, OP_LABEL, encode, find_functions, ops_of, to_bytes,
    to_words,
};
use super::ir::{
    FnCfg, GLSL_SMAX, GLSL_UMIN, GLSL_UNPACK_HALF_2X16, ModInfo, OP_CONVERT_U_TO_PTR, OP_LOAD,
};
use super::spv::get_or_add_u64_const;

#[path = "probes_slim_typed_ld_match.rs"]
mod matcher;

const MIN_SITES: usize = 3;

/// Outlines repeated inline 1-component `typed_ld` blocks when at least
/// [`MIN_SITES`] identical sites exist in a function.
/// Returns `Some((new_bytes, num_outlined_sites))`.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = ModInfo::scan(&w, &insts);
    if info.u32_ty == 0 || info.f32_ty == 0 || info.bool_ty == 0 || info.glsl_ext == 0 {
        return None;
    }
    let fn_spans = find_functions(&insts);
    if fn_spans.iter().any(|&(fs, _)| {
        info.fn_names.get(&ops_of(&w, insts[fs])[1]).map(String::as_str) == Some("typed_ld_1")
    }) {
        return None;
    }
    let u64_ty = find_u64_ty(&w, &insts)?;
    let no_contract: HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == OP_DECORATE)
        .filter_map(|&i| {
            let o = ops_of(&w, i);
            (o.len() >= 2 && o[1] == Decoration::NoContraction as u32).then_some(o[0])
        })
        .collect();
    let neg1_ids: HashSet<u32> = info
        .const_f32
        .iter()
        .filter(|&(_, &bits)| bits == (-1.0f32).to_bits())
        .map(|(&id, _)| id)
        .collect();
    if neg1_ids.is_empty() {
        return None;
    }
    let const_u64 = scan_const_u64(&w, &insts, u64_ty);

    let mut total = 0usize;
    let mut helper_spec: Option<(u32, u32, u32)> = None;
    let mut replacements: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
    let mut bound = w[3];
    let mut helper_fn_id = 0u32;

    for &(fs, fe) in &fn_spans {
        let Some(mut cfg) = FnCfg::parse(&w, &insts, fs, fe) else { continue };
        let sites = matcher::find_sites(&cfg, &info, u64_ty, &const_u64, &no_contract, &neg1_ids);
        if sites.len() < MIN_SITES {
            continue;
        }
        let (i32_ty, ptr_i32_ty, v2f32_ty) = match helper_spec {
            Some(s) => s,
            None => {
                let s = (sites[0].i32_ty, sites[0].ptr_i32_ty, sites[0].v2f32_ty);
                helper_spec = Some(s);
                helper_fn_id = bound;
                bound += 1;
                s
            }
        };
        let sites: Vec<matcher::LdSite> = sites
            .into_iter()
            .filter(|s| {
                s.i32_ty == i32_ty && s.ptr_i32_ty == ptr_i32_ty && s.v2f32_ty == v2f32_ty
            })
            .collect();
        if sites.len() < MIN_SITES {
            continue;
        }
        let mut by_blk: HashMap<usize, Vec<matcher::LdSite>> = HashMap::default();
        for s in sites {
            by_blk.entry(s.blk).or_default().push(s);
        }
        for (bi, mut list) in by_blk {
            list.sort_by_key(|s| s.out_pos);
            let mut drop_all: HashSet<usize> = HashSet::default();
            let mut call_at: HashMap<usize, Vec<u32>> = HashMap::default();
            for s in list {
                if drop_all.contains(&s.out_pos) || s.drop_pos.iter().any(|p| drop_all.contains(p)) {
                    continue;
                }
                let mut ops = Vec::with_capacity(14);
                ops.push(info.u32_ty);
                ops.push(s.out_id);
                ops.push(helper_fn_id);
                ops.extend_from_slice(&s.args);
                drop_all.extend(s.drop_pos);
                call_at.insert(s.out_pos, encode(Op::FunctionCall as u32, &ops));
                total += 1;
            }
            let old = std::mem::take(&mut cfg.blocks[bi].insts);
            let mut kept = Vec::with_capacity(old.len());
            for (pos, inst) in old.into_iter().enumerate() {
                if drop_all.contains(&pos) {
                    continue;
                }
                if let Some(call) = call_at.remove(&pos) {
                    kept.push(call);
                } else {
                    kept.push(inst);
                }
            }
            cfg.blocks[bi].insts = kept;
        }
        let mut body = Vec::new();
        cfg.rebuild(&mut body);
        replacements.insert(fs, body);
    }

    let (i32_ty, ptr_i32_ty, v2f32_ty) = helper_spec?;
    if total < MIN_SITES {
        return None;
    }

    let mut extra_consts: Vec<Vec<u32>> = Vec::new();
    let fn_ty_id = bound;
    bound += 1;
    let (u, b, f) = (info.u32_ty, info.bool_ty, info.f32_ty);
    extra_consts.push(encode(
        Op::TypeFunction as u32,
        &[fn_ty_id, u, u64_ty, u, u, u, u, b, b, b, b, f, u64_ty],
    ));
    let helper_fn = build_helper(
        &w,
        &insts,
        &mut info,
        u64_ty,
        i32_ty,
        ptr_i32_ty,
        v2f32_ty,
        fn_ty_id,
        helper_fn_id,
        &mut bound,
        &mut extra_consts,
    );
    let name_words = encode_name(helper_fn_id, "typed_ld_1");
    let last_fn_end = fn_spans.last()?.1;
    let mut inserted_name = false;
    let mut span_by_start: HashMap<usize, usize> = HashMap::default();
    for &(fs, fe) in &fn_spans {
        span_by_start.insert(fs, fe);
    }
    let mut out = Vec::with_capacity(w.len() + extra_consts.len() * 6 + helper_fn.len() * 5);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;

    let mut idx = 0;
    while idx < insts.len() {
        if idx == info.const_end_idx {
            for c in &extra_consts {
                out.extend_from_slice(c);
            }
        }
        let i = insts[idx];
        if !inserted_name && i.op == Op::Name as u32 {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
            out.extend_from_slice(&name_words);
            inserted_name = true;
            idx += 1;
            continue;
        }
        if let Some(&fe) = span_by_start.get(&idx) {
            if let Some(body) = replacements.get(&idx) {
                for line in body {
                    out.extend_from_slice(line);
                }
            } else {
                for &fi in &insts[idx..=fe] {
                    out.extend_from_slice(&w[fi.at..fi.at + fi.len]);
                }
            }
            if fe == last_fn_end {
                for line in &helper_fn {
                    out.extend_from_slice(line);
                }
            }
            idx = fe + 1;
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
        idx += 1;
    }
    Some((to_bytes(&out), total))
}

fn find_u64_ty(w: &[u32], insts: &[super::super::guard_spv::Inst]) -> Option<u32> {
    for &i in insts {
        if i.op == Op::TypeInt as u32 {
            let o = ops_of(w, i);
            if o.len() >= 3 && o[1] == 64 && o[2] == 0 {
                return Some(o[0]);
            }
        } else if i.op == Op::Function as u32 {
            break;
        }
    }
    None
}

fn scan_const_u64(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    u64_ty: u32,
) -> HashMap<u32, u64> {
    let mut out = HashMap::default();
    for &i in insts {
        if i.op == Op::Function as u32 {
            break;
        }
        let o = ops_of(w, i);
        if i.op == Op::Constant as u32 && o.len() == 4 && o[0] == u64_ty {
            out.insert(o[1], u64::from(o[2]) | (u64::from(o[3]) << 32));
        } else if i.op == Op::ConstantNull as u32 && o.len() == 2 && o[0] == u64_ty {
            out.insert(o[1], 0);
        }
    }
    out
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

#[allow(clippy::too_many_arguments)]
fn build_helper(
    w: &[u32],
    insts: &[super::super::guard_spv::Inst],
    info: &mut ModInfo,
    u64_ty: u32,
    i32_ty: u32,
    ptr_i32_ty: u32,
    v2f32_ty: u32,
    fn_ty_id: u32,
    fn_id: u32,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> Vec<Vec<u32>> {
    let (u, b, f, glsl) = (info.u32_ty, info.bool_ty, info.f32_ty, info.glsl_ext);
    let c0 = info.get_or_add_u32_const(u, 0, bound, extra_consts);
    let c3 = info.get_or_add_u32_const(u, 3, bound, extra_consts);
    let c4 = info.get_or_add_u32_const(u, 4, bound, extra_consts);
    let c32 = info.get_or_add_u32_const(u, 32, bound, extra_consts);
    let c_not3 = info.get_or_add_u32_const(u, 0xFFFF_FFFC, bound, extra_consts);
    let ci0 = info.get_or_add_u32_const(i32_ty, 0, bound, extra_consts);
    let cu64_0 = get_or_add_u64_const(w, insts, u64_ty, 0, bound, extra_consts);
    let cf_n1 = info
        .get_or_add_f32_const((-1.0f32).to_bits(), bound, extra_consts)
        .expect("f32_ty checked");
    let mut fresh = || {
        let id = *bound;
        *bound += 1;
        id
    };
    let (p_base, p_mis, p_off, p_len, p_bits) = (fresh(), fresh(), fresh(), fresh(), fresh());
    let (p_wc3, p_uns, p_norm, p_int, p_denom, p_guard) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let lbl = fresh();
    let (opm, nw, sb, nm, mn, al, sl, lane, sh, dw) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (sm1, s3, bl, inb, dw64, ad, sa, ptr, ld, raw) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (shd, shu, inv, shlv, uv, sv, shl4, fp16, unp, f0) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let (f0u, ui, iv, iu, flt, div, lt, cl, clu, nn) =
        (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
    let out = fresh();

    vec![
        encode(Op::Function as u32, &[u, fn_id, 0, fn_ty_id]),
        encode(Op::FunctionParameter as u32, &[u64_ty, p_base]),
        encode(Op::FunctionParameter as u32, &[u, p_mis]),
        encode(Op::FunctionParameter as u32, &[u, p_off]),
        encode(Op::FunctionParameter as u32, &[u, p_len]),
        encode(Op::FunctionParameter as u32, &[u, p_bits]),
        encode(Op::FunctionParameter as u32, &[b, p_wc3]),
        encode(Op::FunctionParameter as u32, &[b, p_uns]),
        encode(Op::FunctionParameter as u32, &[b, p_norm]),
        encode(Op::FunctionParameter as u32, &[b, p_int]),
        encode(Op::FunctionParameter as u32, &[f, p_denom]),
        encode(Op::FunctionParameter as u32, &[u64_ty, p_guard]),
        encode(OP_LABEL, &[lbl]),
        encode(Op::IAdd as u32, &[u, opm, p_off, p_mis]),
        encode(Op::UGreaterThanEqual as u32, &[b, nw, opm, p_off]),
        encode(Op::Select as u32, &[u64_ty, sb, nw, p_base, cu64_0]),
        encode(Op::Not as u32, &[u, nm, p_mis]),
        encode(OP_EXT_INST, &[u, mn, glsl, GLSL_UMIN, p_len, nm]),
        encode(Op::IAdd as u32, &[u, al, mn, p_mis]),
        encode(Op::Select as u32, &[u, sl, nw, al, c0]),
        encode(Op::BitwiseAnd as u32, &[u, lane, opm, c3]),
        encode(Op::ShiftLeftLogical as u32, &[u, sh, lane, c3]),
        encode(Op::BitwiseAnd as u32, &[u, dw, opm, c_not3]),
        encode(OP_EXT_INST, &[u, sm1, glsl, GLSL_SMAX, sl, c0]),
        encode(Op::ISub as u32, &[u, s3, sm1, c3]),
        encode(OP_EXT_INST, &[u, bl, glsl, GLSL_SMAX, s3, c0]),
        encode(Op::ULessThan as u32, &[b, inb, dw, bl]),
        encode(Op::UConvert as u32, &[u64_ty, dw64, dw]),
        encode(Op::IAdd as u32, &[u64_ty, ad, sb, dw64]),
        encode(Op::Select as u32, &[u64_ty, sa, inb, ad, p_guard]),
        encode(OP_CONVERT_U_TO_PTR, &[ptr_i32_ty, ptr, sa]),
        encode(OP_LOAD, &[i32_ty, ld, ptr, 2, 4]),
        encode(Op::Select as u32, &[i32_ty, raw, inb, ld, ci0]),
        encode(Op::ShiftRightLogical as u32, &[i32_ty, shd, raw, sh]),
        encode(Op::Bitcast as u32, &[u, shu, shd]),
        encode(Op::ISub as u32, &[u, inv, c32, p_bits]),
        encode(Op::ShiftLeftLogical as u32, &[i32_ty, shlv, shd, inv]),
        encode(Op::ShiftRightLogical as u32, &[u, uv, shlv, inv]),
        encode(Op::ShiftRightArithmetic as u32, &[i32_ty, sv, shlv, inv]),
        encode(Op::ShiftLeftLogical as u32, &[u, shl4, uv, c4]),
        encode(Op::Select as u32, &[u, fp16, p_wc3, shl4, shu]),
        encode(OP_EXT_INST, &[v2f32_ty, unp, glsl, GLSL_UNPACK_HALF_2X16, fp16]),
        encode(Op::CompositeExtract as u32, &[f, f0, unp, 0]),
        encode(Op::Bitcast as u32, &[u, f0u, f0]),
        encode(Op::Bitcast as u32, &[i32_ty, ui, uv]),
        encode(Op::Select as u32, &[i32_ty, iv, p_uns, ui, sv]),
        encode(Op::Bitcast as u32, &[u, iu, iv]),
        encode(Op::ConvertSToF as u32, &[f, flt, iv]),
        encode(Op::FDiv as u32, &[f, div, flt, p_denom]),
        encode(Op::FOrdLessThan as u32, &[b, lt, div, cf_n1]),
        encode(Op::Select as u32, &[f, cl, lt, cf_n1, div]),
        encode(Op::Bitcast as u32, &[u, clu, cl]),
        encode(Op::Select as u32, &[u, nn, p_int, iu, f0u]),
        encode(Op::Select as u32, &[u, out, p_norm, clu, nn]),
        encode(Op::ReturnValue as u32, &[out]),
        encode(Op::FunctionEnd as u32, &[]),
    ]
    .into_iter()
    .filter(|line| (line[0] & 0xFFFF) != OP_BRANCH)
    .collect()
}
