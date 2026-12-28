//! Pattern matching and base/offset peeling helpers for `guard_dyn_coalesce`.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_spv::{
    Inst, ModMeta, OP_CONSTANT, OP_COPY_OBJECT, OP_ISUB, OP_LOGICAL_AND, OP_SELECT, OP_UGT_EQ,
    OP_ULE, OP_ULT, ops_of,
};

pub(super) const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_SHIFT_LEFT: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const MAX_COFF: u32 = 1 << 24;

pub(super) struct ExtraMeta {
    /// `vec_ty -> (elem_ty, lanes)`.
    pub(super) vec_info: HashMap<u32, (u32, u32)>,
    /// `ptr_ty -> pointee_ty` (PhysicalStorageBuffer only).
    pub(super) psb_ptr: HashMap<u32, u32>,
    pub(super) is_zero: HashSet<u32>,
    pub(super) res_ty: HashMap<u32, u32>,
}

pub(super) fn scan_extra(w: &[u32], insts: &[Inst]) -> ExtraMeta {
    let mut vec_info = HashMap::new();
    let mut psb_ptr = HashMap::new();
    let mut is_zero = HashSet::new();
    let mut res_ty = HashMap::new();
    for &i in insts {
        let o = ops_of(w, i);
        match i.op {
            OP_TYPE_VECTOR if o.len() == 3 => {
                vec_info.insert(o[0], (o[1], o[2]));
            }
            OP_TYPE_POINTER if o.len() == 3 && o[1] == SC_PHYSICAL_STORAGE_BUFFER => {
                psb_ptr.insert(o[0], o[2]);
            }
            OP_CONSTANT if o.len() == 3 && o[2] == 0 => {
                is_zero.insert(o[1]);
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                is_zero.insert(o[1]);
            }
            OP_CONSTANT_COMPOSITE if o.len() >= 3 && o[2..].iter().all(|c| is_zero.contains(c)) => {
                is_zero.insert(o[1]);
            }
            _ => {}
        }
        if let Some(Some(1)) = defined_id_index(i.op as u16)
            && o.len() >= 2
        {
            res_ty.insert(o[1], o[0]);
        }
    }
    ExtraMeta { vec_info, psb_ptr, is_zero, res_ty }
}

pub(super) fn peel_base(
    mut id: u32,
    w: &[u32],
    def_inst: &HashMap<u32, Inst>,
    meta: &ModMeta,
) -> (u32, u32) {
    let const_bits = |cid: u32| {
        meta.const_u32
            .get(&cid)
            .or_else(|| meta.const_i32_bits.get(&cid))
            .copied()
    };
    let mut total = 0u32;
    for _ in 0..8 {
        let Some(&inst) = def_inst.get(&id) else { break };
        let o = ops_of(w, inst);
        match inst.op {
            OP_BITCAST | OP_COPY_OBJECT if o.len() == 3 => {
                if o[0] == meta.u32_ty || o[0] == meta.i32_ty {
                    id = o[2];
                } else {
                    break;
                }
            }
            OP_IADD if o.len() == 4 && (o[0] == meta.u32_ty || o[0] == meta.i32_ty) => {
                if let Some(cv) = const_bits(o[3])
                    && cv <= MAX_COFF
                    && total.checked_add(cv).is_some_and(|s| s <= MAX_COFF)
                {
                    total += cv;
                    id = o[2];
                } else if let Some(cv) = const_bits(o[2])
                    && cv <= MAX_COFF
                    && total.checked_add(cv).is_some_and(|s| s <= MAX_COFF)
                {
                    total += cv;
                    id = o[3];
                } else {
                    break;
                }
            }
            OP_BITWISE_OR if o.len() == 4 && (o[0] == meta.u32_ty || o[0] == meta.i32_ty) => {
                let (base, cv) = if let Some(cv) = const_bits(o[3]) {
                    (o[2], cv)
                } else if let Some(cv) = const_bits(o[2]) {
                    (o[3], cv)
                } else {
                    break;
                };
                if cv > MAX_COFF || total.checked_add(cv).is_none_or(|s| s > MAX_COFF) {
                    break;
                }
                let Some(&si) = def_inst.get(&base) else { break };
                let so = ops_of(w, si);
                if si.op != OP_SHIFT_LEFT || so.len() != 4 {
                    break;
                }
                if let Some(s) = const_bits(so[3])
                    && s < 32
                    && cv < (1u32 << s)
                {
                    total += cv;
                    id = base;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (id, total)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ChainKey {
    pub(super) base_u64: u32,
    pub(super) len_id: u32,
    pub(super) reach_id: u32,
    pub(super) base_id: u32,
    pub(super) align_mask: Option<u32>,
}

pub(super) struct DynLoad {
    pub(super) key: ChainKey,
    pub(super) coff: u32,
    pub(super) width: u32,
    pub(super) val_ty: u32,
    pub(super) ptr_ty: u32,
    pub(super) elem_ty: u32,
    pub(super) lanes: u32,
    pub(super) align: u32,
    pub(super) hdr_lbl: u32,
    pub(super) merge_lbl: u32,
    pub(super) sm_idx: usize,
    pub(super) merge_range: (usize, usize),
    pub(super) phi_id: u32,
    pub(super) after_unpack_idx: usize,
    pub(super) lane_out: Vec<(Option<u32>, Option<u32>)>,
    pub(super) has_tail_mask: bool,
    pub(super) unpack_ids: Vec<u32>,
}

pub(super) fn type_layout(val_ty: u32, meta: &ModMeta, extra: &ExtraMeta) -> Option<(u32, u32, u32)> {
    if val_ty == meta.u32_ty || val_ty == meta.i32_ty {
        return Some((val_ty, 1, 4));
    }
    let &(elem_ty, lanes) = extra.vec_info.get(&val_ty)?;
    if (elem_ty == meta.u32_ty || elem_ty == meta.i32_ty) && (2..=4).contains(&lanes) {
        return Some((elem_ty, lanes, lanes * 4));
    }
    None
}

pub(super) fn match_dyn_cond(
    cond: u32,
    w: &[u32],
    def_inst: &HashMap<u32, Inst>,
    meta: &ModMeta,
) -> Option<(u32, u32, u32, u32)> {
    let &ci = def_inst.get(&cond)?;
    if ci.op != OP_LOGICAL_AND {
        return None;
    }
    let o = ops_of(w, ci);
    let (&i0, &i1) = (def_inst.get(&o[2])?, def_inst.get(&o[3])?);
    let (ule, uge) = if i0.op == OP_ULE && i1.op == OP_UGT_EQ {
        (i0, i1)
    } else if i1.op == OP_ULE && i0.op == OP_UGT_EQ {
        (i1, i0)
    } else {
        return None;
    };
    let (uo, go) = (ops_of(w, ule), ops_of(w, uge));
    let (off_id, eff_id, rem_id, w_id) = (uo[2], uo[3], go[2], go[3]);
    let &width = meta.const_u32.get(&w_id)?;
    let &si = def_inst.get(&rem_id)?;
    let so = ops_of(w, si);
    if si.op != OP_ISUB || so[0] != meta.u32_ty || so[2] != eff_id || so[3] != off_id {
        return None;
    }
    let &ei = def_inst.get(&eff_id)?;
    let eo = ops_of(w, ei);
    if ei.op != OP_SELECT || eo[0] != meta.u32_ty || meta.const_u32.get(&eo[4]) != Some(&0) {
        return None;
    }
    let &li = def_inst.get(&eo[2])?;
    let lo = ops_of(w, li);
    if li.op != OP_ULT || lo[2] != off_id {
        return None;
    }
    Some((off_id, lo[3], eo[3], width))
}

#[allow(clippy::too_many_arguments)] pub(super) fn is_tail_mask_for(
    mask_id: u32,
    len_id: u32,
    off_id: u32,
    lane: u32,
    width: u32,
    w: &[u32],
    def_inst: &HashMap<u32, Inst>,
    meta: &ModMeta,
) -> bool {
    if lane == 0 || lane * 4 >= width {
        return false;
    }
    let Some(&mi) = def_inst.get(&mask_id) else { return false };
    let mo = ops_of(w, mi);
    let need = match mi.op {
        OP_UGT => meta.const_u32.get(&mo[3]).copied().and_then(|c| c.checked_add(1)),
        OP_UGT_EQ => meta.const_u32.get(&mo[3]).copied(),
        _ => return false,
    };
    let Some(need) = need else { return false };
    if need > width {
        return false;
    }
    let Some(&si) = def_inst.get(&mo[2]) else { return false };
    let so = ops_of(w, si);
    si.op == OP_ISUB && so[0] == meta.u32_ty && so[2] == len_id && so[3] == off_id
}

pub(super) fn is_hoistable_sep(op: u32) -> bool {
    matches!(
        op,
        OP_IADD
            | OP_ISUB
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_SHIFT_LEFT
            | OP_BITCAST
            | OP_COPY_OBJECT
            | OP_UCONVERT
            | OP_ULT
            | OP_ULE
            | OP_UGT
            | OP_UGT_EQ
            | OP_SELECT
            | OP_LOGICAL_AND
            | OP_COMPOSITE_EXTRACT
    )
}
