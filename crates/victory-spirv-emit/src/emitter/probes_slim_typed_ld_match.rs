//! DAG matcher for [`super::typed_ld`] (`probes_slim_typed_ld.rs`).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::super::super::guard_spv::OP_EXT_INST;
use super::super::ir::{
    FnCfg, GLSL_SMAX, GLSL_UMIN, GLSL_UNPACK_HALF_2X16, ModInfo, OP_CONVERT_U_TO_PTR, OP_LOAD,
    SC_PHYSICAL_STORAGE_BUFFER,
};
use super::super::ops::visit_uses;

#[derive(Clone)]
pub(super) struct LdSite {
    pub(super) blk: usize,
    pub(super) out_pos: usize,
    pub(super) out_id: u32,
    pub(super) drop_pos: HashSet<usize>,
    // (al_base, mis, off, len, bits, is_wc3, is_unsigned, is_norm, is_int, denom, guard_zero)
    pub(super) args: [u32; 11],
    pub(super) i32_ty: u32,
    pub(super) ptr_i32_ty: u32,
    pub(super) v2f32_ty: u32,
}

pub(super) fn find_sites(
    cfg: &FnCfg,
    info: &ModInfo,
    u64_ty: u32,
    const_u64: &HashMap<u32, u64>,
    no_contract: &HashSet<u32>,
    neg1_ids: &HashSet<u32>,
) -> Vec<LdSite> {
    let mut uses: HashMap<u32, usize> = HashMap::default();
    let mut fn_defs: HashMap<u32, &Vec<u32>> = HashMap::default();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if inst.len() >= 3 && (inst[0] & 0xFFFF) != Op::Store as u32 {
                fn_defs.insert(inst[2], inst);
            }
            visit_uses(inst, |id| *uses.entry(id).or_default() += 1);
        }
    }
    let mut sites = Vec::new();
    for (bi, blk) in cfg.blocks.iter().enumerate() {
        let mut def_at: HashMap<u32, usize> = HashMap::default();
        for (p, inst) in blk.insts.iter().enumerate() {
            if inst.len() >= 3 && (inst[0] & 0xFFFF) != Op::Store as u32 {
                def_at.insert(inst[2], p);
            }
        }
        for (out_pos, inst) in blk.insts.iter().enumerate() {
            if let Ok(site) = match_site(
                bi,
                out_pos,
                inst,
                &blk.insts,
                &def_at,
                &fn_defs,
                &uses,
                info,
                u64_ty,
                const_u64,
                no_contract,
                neg1_ids,
            ) {
                sites.push(site);
            }
        }
    }
    sites
}

#[allow(clippy::too_many_arguments)]
fn match_site(
    bi: usize,
    out_pos: usize,
    out: &[u32],
    insts: &[Vec<u32>],
    def_at: &HashMap<u32, usize>,
    fn_defs: &HashMap<u32, &Vec<u32>>,
    uses: &HashMap<u32, usize>,
    info: &ModInfo,
    u64_ty: u32,
    const_u64: &HashMap<u32, u64>,
    no_contract: &HashSet<u32>,
    neg1_ids: &HashSet<u32>,
) -> Result<LdSite, &'static str> {
    let op = |v: &[u32]| v[0] & 0xFFFF;
    let is_cu = |id: u32, val: u32| info.const_u32.get(&id) == Some(&val);
    let get = |id: u32, tag: &'static str| -> Result<(usize, &[u32]), &'static str> {
        let &p = def_at.get(&id).ok_or(tag)?;
        Ok((p, &insts[p]))
    };

    if op(out) != Op::Select as u32 || out.len() != 6 || out[1] != info.u32_ty {
        return Err("out");
    }
    let (out_id, is_norm, cl_u, non_norm) = (out[2], out[3], out[4], out[5]);
    let (p_cl_u, i_cl_u) = get(cl_u, "cl_u")?;
    if op(i_cl_u) != Op::Bitcast as u32 || i_cl_u.len() != 4 || i_cl_u[1] != info.u32_ty {
        return Err("cl_u");
    }
    let (p_cl, i_cl) = get(i_cl_u[3], "cl")?;
    if op(i_cl) != Op::Select as u32 || i_cl.len() != 6 || !neg1_ids.contains(&i_cl[4]) {
        return Err("cl");
    }
    let (p_lt, i_lt) = get(i_cl[3], "lt")?;
    if op(i_lt) != Op::FOrdLessThan as u32
        || i_lt.len() != 5
        || i_lt[3] != i_cl[5]
        || !neg1_ids.contains(&i_lt[4])
    {
        return Err("lt");
    }
    let (p_div, i_div) = get(i_cl[5], "div")?;
    if op(i_div) != Op::FDiv as u32 || i_div.len() != 5 || i_div[1] != info.f32_ty {
        return Err("div");
    }
    let denom = i_div[4];
    let (p_flt, i_flt) = get(i_div[3], "flt")?;
    if op(i_flt) != Op::ConvertSToF as u32 || i_flt.len() != 4 {
        return Err("flt");
    }
    let int_val = i_flt[3];
    let (p_nn, i_nn) = get(non_norm, "nn")?;
    if op(i_nn) != Op::Select as u32 || i_nn.len() != 6 {
        return Err("nn");
    }
    let is_int = i_nn[3];
    let (p_iu, i_iu) = get(i_nn[4], "iu")?;
    if op(i_iu) != Op::Bitcast as u32 || i_iu.len() != 4 || i_iu[3] != int_val {
        return Err("iu");
    }
    let (p_f0u, i_f0u) = get(i_nn[5], "f0u")?;
    if op(i_f0u) != Op::Bitcast as u32 || i_f0u.len() != 4 {
        return Err("f0u");
    }
    let (p_f0, i_f0) = get(i_f0u[3], "f0")?;
    if op(i_f0) != Op::CompositeExtract as u32 || i_f0.len() != 5 || i_f0[4] != 0 {
        return Err("f0");
    }
    let (p_unp, i_unp) = get(i_f0[3], "unp")?;
    if op(i_unp) != OP_EXT_INST
        || i_unp.len() != 6
        || i_unp[3] != info.glsl_ext
        || i_unp[4] != GLSL_UNPACK_HALF_2X16
    {
        return Err("unp");
    }
    let v2f32_ty = i_unp[1];
    let (p_fp16, i_fp16) = get(i_unp[5], "fp16")?;
    if op(i_fp16) != Op::Select as u32 || i_fp16.len() != 6 {
        return Err("fp16");
    }
    let (is_wc3, shl4, shifted_u) = (i_fp16[3], i_fp16[4], i_fp16[5]);
    let (p_shl4, i_shl4) = get(shl4, "shl4")?;
    if op(i_shl4) != Op::ShiftLeftLogical as u32 || i_shl4.len() != 5 || !is_cu(i_shl4[4], 4) {
        return Err("shl4");
    }
    let u_val = i_shl4[3];
    let (p_iv, i_iv) = get(int_val, "iv")?;
    if op(i_iv) != Op::Select as u32 || i_iv.len() != 6 {
        return Err("iv");
    }
    let (is_unsigned, u_as_i, s_val) = (i_iv[3], i_iv[4], i_iv[5]);
    let (p_ui, i_ui) = get(u_as_i, "ui")?;
    if op(i_ui) != Op::Bitcast as u32 || i_ui.len() != 4 || i_ui[3] != u_val {
        return Err("ui");
    }
    let i32_ty = i_iv[1];
    let (p_uv, i_uv) = get(u_val, "uv")?;
    let (p_sv, i_sv) = get(s_val, "sv")?;
    if op(i_uv) != Op::ShiftRightLogical as u32
        || i_uv.len() != 5
        || op(i_sv) != Op::ShiftRightArithmetic as u32
        || i_sv.len() != 5
        || i_uv[3] != i_sv[3]
        || i_uv[4] != i_sv[4]
    {
        return Err("uv_sv");
    }
    let (p_shlv, i_shlv) = get(i_uv[3], "shlv")?;
    if op(i_shlv) != Op::ShiftLeftLogical as u32 || i_shlv.len() != 5 || i_shlv[4] != i_uv[4] {
        return Err("shlv");
    }
    let shifted = i_shlv[3];
    let (p_inv_opt, bits) = match def_at.get(&i_uv[4]).map(|&p| (Some(p), &insts[p])) {
        Some((pi, ii)) if op(ii) == Op::ISub as u32 && ii.len() == 5 && is_cu(ii[3], 32) => {
            (pi, ii[4])
        }
        None => match fn_defs.get(&i_uv[4]) {
            Some(ii) if op(ii) == Op::ISub as u32 && ii.len() == 5 && is_cu(ii[3], 32) => {
                (None, ii[4])
            }
            _ => return Err("inv_bits"),
        },
        _ => return Err("inv_bits"),
    };
    let (p_shu, i_shu) = get(shifted_u, "shu")?;
    if op(i_shu) != Op::Bitcast as u32 || i_shu.len() != 4 || i_shu[3] != shifted {
        return Err("shu");
    }
    let (p_sh, i_sh) = get(shifted, "sh")?;
    if op(i_sh) != Op::ShiftRightLogical as u32 || i_sh.len() != 5 {
        return Err("sh");
    }
    let (raw, shift) = (i_sh[3], i_sh[4]);
    let (p_shift, i_shift) = get(shift, "shift")?;
    if op(i_shift) != Op::ShiftLeftLogical as u32 || i_shift.len() != 5 || !is_cu(i_shift[4], 3) {
        return Err("shift");
    }
    let (p_lane, i_lane) = get(i_shift[3], "lane")?;
    if op(i_lane) != Op::BitwiseAnd as u32 || i_lane.len() != 5 || !is_cu(i_lane[4], 3) {
        return Err("lane");
    }
    let off_p_mis = i_lane[3];
    let (p_raw, i_raw) = get(raw, "raw")?;
    if op(i_raw) != Op::Select as u32 || i_raw.len() != 6 || !is_cu(i_raw[5], 0) {
        return Err("raw");
    }
    let (inb, ld) = (i_raw[3], i_raw[4]);
    let (p_ld, i_ld) = get(ld, "ld")?;
    if op(i_ld) != OP_LOAD || i_ld.len() != 6 || i_ld[1] != i32_ty || i_ld[4] != 2 || i_ld[5] != 4 {
        return Err("ld");
    }
    let (p_ptr, i_ptr) = get(i_ld[3], "ptr")?;
    if op(i_ptr) != OP_CONVERT_U_TO_PTR || i_ptr.len() != 4 {
        return Err("ptr");
    }
    let ptr_i32_ty = i_ptr[1];
    if info.ptr_storage.get(&ptr_i32_ty).is_none_or(|&(sc, _)| sc != SC_PHYSICAL_STORAGE_BUFFER) {
        return Err("ptr_sc");
    }
    let (p_saddr, i_saddr) = get(i_ptr[3], "saddr")?;
    if op(i_saddr) != Op::Select as u32 || i_saddr.len() != 6 || i_saddr[3] != inb {
        return Err("saddr");
    }
    let (addr, guard_zero) = (i_saddr[4], i_saddr[5]);
    let (p_addr, i_addr) = get(addr, "addr")?;
    if op(i_addr) != Op::IAdd as u32 || i_addr.len() != 5 || i_addr[1] != u64_ty {
        return Err("addr");
    }
    let (safe_base, dw64) = (i_addr[3], i_addr[4]);
    let (p_dw64, i_dw64) = get(dw64, "dw64")?;
    if op(i_dw64) != Op::UConvert as u32 || i_dw64.len() != 4 {
        return Err("dw64");
    }
    let dw_off = i_dw64[3];
    let (p_dw, i_dw) = get(dw_off, "dw")?;
    if op(i_dw) != Op::BitwiseAnd as u32
        || i_dw.len() != 5
        || i_dw[3] != off_p_mis
        || !is_cu(i_dw[4], 0xFFFF_FFFC)
    {
        return Err("dw");
    }
    let (p_inb, i_inb) = get(inb, "inb")?;
    if op(i_inb) != Op::ULessThan as u32 || i_inb.len() != 5 || i_inb[3] != dw_off {
        return Err("inb");
    }
    let (p_blim, i_blim) = get(i_inb[4], "blim")?;
    if op(i_blim) != OP_EXT_INST
        || i_blim.len() != 7
        || i_blim[3] != info.glsl_ext
        || i_blim[4] != GLSL_SMAX
        || !is_cu(i_blim[6], 0)
    {
        return Err("blim");
    }
    let (p_sub3, i_sub3) = get(i_blim[5], "sub3")?;
    if op(i_sub3) != Op::ISub as u32 || i_sub3.len() != 5 || !is_cu(i_sub3[4], 3) {
        return Err("sub3");
    }
    let (p_smax1, i_smax1) = get(i_sub3[3], "smax1")?;
    if op(i_smax1) != OP_EXT_INST
        || i_smax1.len() != 7
        || i_smax1[3] != info.glsl_ext
        || i_smax1[4] != GLSL_SMAX
        || !is_cu(i_smax1[6], 0)
    {
        return Err("smax1");
    }
    let (p_slen, i_slen) = get(i_smax1[5], "slen")?;
    if op(i_slen) != Op::Select as u32 || i_slen.len() != 6 || !is_cu(i_slen[5], 0) {
        return Err("slen");
    }
    let (no_wrap, add_len) = (i_slen[3], i_slen[4]);
    let (p_addl, i_addl) = get(add_len, "addl")?;
    if op(i_addl) != Op::IAdd as u32 || i_addl.len() != 5 {
        return Err("addl");
    }
    let (min_len, mis) = (i_addl[3], i_addl[4]);
    let (p_minl, i_minl) = get(min_len, "minl")?;
    if op(i_minl) != OP_EXT_INST
        || i_minl.len() != 7
        || i_minl[3] != info.glsl_ext
        || i_minl[4] != GLSL_UMIN
    {
        return Err("minl");
    }
    let len = i_minl[5];
    let not_mis_id = i_minl[6];
    let (p_sbase, i_sbase) = get(safe_base, "sbase")?;
    if op(i_sbase) != Op::Select as u32
        || i_sbase.len() != 6
        || i_sbase[3] != no_wrap
        || const_u64.get(&i_sbase[5]) != Some(&0)
    {
        return Err("sbase");
    }
    let al_base = i_sbase[4];
    let (p_nw, i_nw) = get(no_wrap, "nw")?;
    if op(i_nw) != Op::UGreaterThanEqual as u32 || i_nw.len() != 5 || i_nw[3] != off_p_mis {
        return Err("nw");
    }
    let off = i_nw[4];
    let (p_opm, i_opm) = get(off_p_mis, "opm")?;
    if op(i_opm) != Op::IAdd as u32 || i_opm.len() != 5 || i_opm[3] != off || i_opm[4] != mis {
        return Err("opm");
    }
    let p_nm_opt = match def_at.get(&not_mis_id).map(|&p| (Some(p), &insts[p])) {
        Some((pn, in_i)) if op(in_i) == Op::Not as u32 && in_i.len() == 4 && in_i[3] == mis => pn,
        None => match fn_defs.get(&not_mis_id) {
            Some(in_i) if op(in_i) == Op::Not as u32 && in_i.len() == 4 && in_i[3] == mis => None,
            _ => return Err("not_mis"),
        },
        _ => return Err("not_mis"),
    };

    let mut drop_pos: HashSet<usize> = [
        p_cl_u, p_cl, p_lt, p_div, p_flt, p_nn, p_iu, p_f0u, p_f0, p_unp, p_fp16, p_shl4, p_iv,
        p_ui, p_uv, p_sv, p_shlv, p_shu, p_sh, p_shift, p_lane, p_raw, p_ld, p_ptr, p_saddr,
        p_addr, p_dw64, p_dw, p_inb, p_blim, p_sub3, p_smax1, p_slen, p_addl, p_minl, p_sbase,
        p_nw, p_opm,
    ]
    .into_iter()
    .collect();
    if let Some(p) = p_inv_opt
        && uses.get(&insts[p][2]).copied() == Some(3)
    {
        drop_pos.insert(p);
    }
    if let Some(p) = p_nm_opt
        && uses.get(&insts[p][2]).copied() == Some(1)
    {
        drop_pos.insert(p);
    }
    let mut inner_uses: HashMap<u32, usize> = HashMap::default();
    for &p in drop_pos.iter().chain(std::iter::once(&out_pos)) {
        if no_contract.contains(&insts[p][2]) {
            return Err("no_contract");
        }
        visit_uses(&insts[p], |id| *inner_uses.entry(id).or_default() += 1);
    }
    for &p in &drop_pos {
        let id = insts[p][2];
        if uses.get(&id).copied().unwrap_or(0) != inner_uses.get(&id).copied().unwrap_or(0) {
            return Err("ext_use");
        }
    }
    Ok(LdSite {
        blk: bi,
        out_pos,
        out_id,
        drop_pos,
        args: [
            al_base, mis, off, len, bits, is_wc3, is_unsigned, is_norm, is_int, denom, guard_zero,
        ],
        i32_ty,
        ptr_i32_ty,
        v2f32_ty,
    })
}
