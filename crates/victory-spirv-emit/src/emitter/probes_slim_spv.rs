//! Shared PSB scalar type lookup and 64-bit constant helpers for
//! `probes_slim_st_splat.rs` and `probes_slim_batch.rs`.

use victory_spirv::ops::Op;

use super::super::guard_spv::{Inst, encode, ops_of};
use super::ir::{ModInfo, SC_PHYSICAL_STORAGE_BUFFER};

pub(super) struct PsbScalarTypes {
    pub(super) bool_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) u64_ty: u32,
    pub(super) uchar_ty: u32,
    pub(super) ushort_ty: u32,
    pub(super) ptr_uchar: u32,
    pub(super) ptr_ushort: u32,
    pub(super) ptr_uint: u32,
    pub(super) glsl_ext: u32,
}

pub(super) fn find_psb_scalar_types(info: &ModInfo) -> Option<PsbScalarTypes> {
    let mut ptr_uchar = 0u32;
    let mut ptr_ushort = 0u32;
    let mut ptr_uint = 0u32;
    let mut uchar_ty = 0u32;
    let mut ushort_ty = 0u32;
    for (&pty, &(sc, elem)) in &info.ptr_storage {
        if sc != SC_PHYSICAL_STORAGE_BUFFER {
            continue;
        }
        match info.int_width.get(&elem).copied() {
            Some((8, 0)) => {
                ptr_uchar = pty;
                uchar_ty = elem;
            }
            Some((16, 0)) => {
                ptr_ushort = pty;
                ushort_ty = elem;
            }
            Some((32, 0)) => ptr_uint = pty,
            _ => {}
        }
    }
    let u64_ty = info
        .int_width
        .iter()
        .find(|&(_, &(bw, sgn))| bw == 64 && sgn == 0)
        .map(|(&ty, _)| ty)?;
    if info.bool_ty == 0
        || info.u32_ty == 0
        || info.glsl_ext == 0
        || ptr_uchar == 0
        || ptr_ushort == 0
        || ptr_uint == 0
        || uchar_ty == 0
        || ushort_ty == 0
    {
        return None;
    }
    Some(PsbScalarTypes {
        bool_ty: info.bool_ty,
        u32_ty: info.u32_ty,
        u64_ty,
        uchar_ty,
        ushort_ty,
        ptr_uchar,
        ptr_ushort,
        ptr_uint,
        glsl_ext: info.glsl_ext,
    })
}

pub(super) fn get_or_add_u64_const(
    w: &[u32],
    insts: &[Inst],
    u64_ty: u32,
    val: u64,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> u32 {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    for &inst in insts {
        if inst.op == Op::Constant as u32 {
            let o = ops_of(w, inst);
            if o.len() == 4 && o[0] == u64_ty && o[2] == lo && o[3] == hi {
                return o[1];
            }
        } else if inst.op == Op::ConstantNull as u32 {
            let o = ops_of(w, inst);
            if o.len() == 2 && o[0] == u64_ty && val == 0 {
                return o[1];
            }
        } else if inst.op == Op::Function as u32 {
            break;
        }
    }
    for c in extra_consts.iter() {
        if (c[0] & 0xFFFF) == Op::Constant as u32
            && c.len() == 5
            && c[1] == u64_ty
            && c[3] == lo
            && c[4] == hi
        {
            return c[2];
        }
    }
    let id = *bound;
    *bound += 1;
    extra_consts.push(encode(Op::Constant as u32, &[u64_ty, id, lo, hi]));
    id
}
