//! Module metadata, read-only pointer classification, CSE keying, and dead-code sweep for
//! [`super::reg_sink_mesh`].

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::cull_mesh_slim::def_id_w;
use super::guard_spv::{
    Inst, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST, OP_EXT_INST_IMPORT,
    OP_FUNCTION, ops_of, rewrite_values,
};
use super::hoist_gate::Widths;
use super::late_gvn::is_cse_eligible;
use super::reg_sink_mesh_live::{Block, OP_PHI};

pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_COPY_MEM: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEM_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
pub(super) const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32;
pub(super) const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;

const SC_FN: u32 = StorageClass::Function as u32;
const SC_PRIV: u32 = StorageClass::Private as u32;
const SC_OUT: u32 = StorageClass::Output as u32;
const SC_WG: u32 = StorageClass::Workgroup as u32;
const SC_SB: u32 = StorageClass::StorageBuffer as u32;
const SC_UC: u32 = StorageClass::UniformConstant as u32;
const SC_PC: u32 = StorageClass::PushConstant as u32;
const SC_PSB: u32 = StorageClass::PhysicalStorageBuffer as u32;
const INTERLOCK_MODES: std::ops::RangeInclusive<u32> = 5366..=5371;
const MEM_UNSAFE_FLAGS: u32 = 0x1 | 0x8 | 0x10;

#[derive(Default)]
pub(super) struct ModMeta {
    pub(super) glsl_id: u32,
    pub(super) dec_state: HashMap<u32, u8>,
    pub(super) unsafe_mod: bool,
    pub(super) ptr_sc: HashMap<u32, u32>,
    pub(super) ptr_elem: HashMap<u32, u32>,
    pub(super) var_sc: HashMap<u32, u32>,
    pub(super) var_ty: HashMap<u32, u32>,
    pub(super) bad_vars: HashSet<u32>,
    pub(super) nw_vars: HashSet<u32>,
    pub(super) nw_members: HashSet<(u32, u32)>,
    pub(super) struct_members: HashMap<u32, Vec<u32>>,
    pub(super) non_buf_img_tys: HashSet<u32>,
    pub(super) sb_ro_vars: HashSet<u32>,
    pub(super) widths: Widths,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct CseKey {
    pub(super) op: u32,
    pub(super) ty: u32,
    pub(super) dec: u8,
    pub(super) args: Vec<u32>,
}

pub(super) fn scan_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let mut m = ModMeta { widths: Widths::of(w, insts), ..ModMeta::default() };
    for &i in insts {
        let o = ops_of(w, i);
        match i.op {
            OP_FUNCTION => break,
            OP_EXECUTION_MODE if o.get(1).is_some_and(|mode| INTERLOCK_MODES.contains(mode)) => {
                m.unsafe_mod = true;
            }
            OP_EXT_INST_IMPORT
                if o.len() >= 5 && o[1..5] == [0x4c534c47, 0x6474732e, 0x3035342e, 0] =>
            {
                m.glsl_id = o[0];
            }
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == Decoration::Coherent as u32 || o[1] == Decoration::Volatile as u32 {
                    m.bad_vars.insert(o[0]);
                }
                if o[1] == Decoration::NonWritable as u32 {
                    m.nw_vars.insert(o[0]);
                }
                let s = m.dec_state.entry(o[0]).or_insert(0);
                *s = if o[1] == Decoration::NoContraction as u32 && *s <= 1 { 1 } else { 2 };
            }
            OP_MEMBER_DECORATE if o.len() >= 3 => {
                if o[2] == Decoration::NonWritable as u32 {
                    m.nw_members.insert((o[0], o[1]));
                }
                if o[2] == Decoration::Coherent as u32 || o[2] == Decoration::Volatile as u32 {
                    m.unsafe_mod = true;
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                m.dec_state.insert(o[0], 2);
            }
            OP_TYPE_STRUCT if !o.is_empty() => {
                m.struct_members.insert(o[0], o[1..].to_vec());
            }
            OP_TYPE_IMAGE
                if o.len() >= 3 && o[2] != victory_spirv::enums::Dim::Buffer as u32 =>
            {
                m.non_buf_img_tys.insert(o[0]);
            }
            OP_TYPE_POINTER if o.len() >= 3 => {
                m.ptr_sc.insert(o[0], o[1]);
                m.ptr_elem.insert(o[0], o[2]);
            }
            OP_VARIABLE if o.len() >= 3 => {
                m.var_sc.insert(o[1], o[2]);
                m.var_ty.insert(o[1], o[0]);
            }
            _ => {}
        }
    }
    m
}

pub(super) fn compute_sb_ro(
    w: &[u32],
    insts: &[Inst],
    funcs: &[(usize, usize)],
    meta: &mut ModMeta,
) {
    let mut cands: HashSet<u32> = meta
        .var_sc
        .iter()
        .filter_map(|(&v, &sc)| {
            if sc != SC_SB || meta.bad_vars.contains(&v) {
                return None;
            }
            let st = meta.var_ty.get(&v).and_then(|pt| meta.ptr_elem.get(pt)).copied()?;
            let mems = meta.struct_members.get(&st)?;
            let ro = meta.nw_vars.contains(&v)
                || (0..mems.len()).all(|k| meta.nw_members.contains(&(st, k as u32)));
            ro.then_some(v)
        })
        .collect();
    let mut ptr_to_var: HashMap<u32, u32> = cands.iter().map(|&v| (v, v)).collect();
    for &(fs, fe) in funcs {
        for &i in &insts[fs..=fe] {
            let o = ops_of(w, i);
            match i.op {
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC if o.len() >= 3 => {
                    if let Some(&v) = ptr_to_var.get(&o[2]) {
                        ptr_to_var.insert(o[1], v);
                    }
                }
                OP_COPY_OBJECT if o.len() == 3 => {
                    if let Some(&v) = ptr_to_var.get(&o[2]) {
                        ptr_to_var.insert(o[1], v);
                    }
                }
                OP_LOAD if o.len() >= 3 => {
                    if o.get(3).is_some_and(|&f| (f & MEM_UNSAFE_FLAGS) != 0)
                        && let Some(&v) = ptr_to_var.get(&o[2])
                    {
                        cands.remove(&v);
                    }
                }
                _ => {
                    let mut tmp = o.to_vec();
                    rewrite_values(i.op, &mut tmp, |id| {
                        if let Some(&v) = ptr_to_var.get(&id) {
                            cands.remove(&v);
                        }
                        id
                    });
                }
            }
        }
    }
    meta.sb_ro_vars = cands;
}

#[derive(Default)]
pub(super) struct PtrInfo {
    pub(super) sc_of: HashMap<u32, u32>,
    pub(super) sb_ro_ptr: HashMap<u32, u32>,
    pub(super) bad_ptrs: HashSet<u32>,
    pub(super) non_buf_imgs: HashSet<u32>,
}

impl PtrInfo {
    pub(super) fn build(blocks: &[Block], meta: &ModMeta) -> PtrInfo {
        let mut pi = PtrInfo {
            sc_of: meta.var_sc.clone(),
            sb_ro_ptr: meta.sb_ro_vars.iter().map(|&v| (v, v)).collect(),
            bad_ptrs: meta.bad_vars.clone(),
            non_buf_imgs: HashSet::new(),
        };
        for iw in blocks.iter().flat_map(|b| &b.insts) {
            let op = iw[0] & 0xffff;
            if let Some(id) = def_id_w(iw)
                && iw.len() >= 2
            {
                if let Some(&sc) = meta.ptr_sc.get(&iw[1]) {
                    pi.sc_of.insert(id, sc);
                }
                if meta.non_buf_img_tys.contains(&iw[1]) {
                    pi.non_buf_imgs.insert(id);
                }
                if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC | OP_COPY_OBJECT) && iw.len() >= 4 {
                    if pi.bad_ptrs.contains(&iw[3]) {
                        pi.bad_ptrs.insert(id);
                    }
                    if let Some(&v) = pi.sb_ro_ptr.get(&iw[3]) {
                        pi.sb_ro_ptr.insert(id, v);
                    }
                }
            }
        }
        pi
    }

    pub(super) fn is_psb_kill(&self, iw: &[u32], meta: &ModMeta) -> bool {
        let (op, o) = (iw[0] & 0xffff, &iw[1..]);
        match op {
            OP_STORE => {
                o.len() < 2
                    || !matches!(o[2..], [] | [memory_access::ALIGNED, _])
                    || !self
                        .sc_of
                        .get(&o[0])
                        .is_some_and(|&sc| matches!(sc, SC_FN | SC_PRIV | SC_OUT | SC_WG))
            }
            OP_IMAGE_WRITE => !o.first().is_some_and(|img| self.non_buf_imgs.contains(img)),
            OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => true,
            OP_EXT_INST => o.len() < 4 || o[2] != meta.glsl_id || matches!(o[3], 35 | 51),
            OP_FUNCTION_CALL | OP_COPY_MEM | OP_COPY_MEM_SIZED => true,
            227..=242 | 98..=99 => true,
            _ => false,
        }
    }

    pub(super) fn is_immutable_load(&self, iw: &[u32]) -> bool {
        if (iw[0] & 0xffff) != OP_LOAD || iw.len() < 4 {
            return false;
        }
        if self.bad_ptrs.contains(&iw[3])
            || iw.get(4).is_some_and(|&m| (m & MEM_UNSAFE_FLAGS) != 0)
            || !matches!(iw[4..], [] | [memory_access::ALIGNED, _])
        {
            return false;
        }
        let p = iw[3];
        self.sb_ro_ptr.contains_key(&p)
            || self.sc_of.get(&p).is_some_and(|&sc| matches!(sc, SC_UC | SC_PC))
    }

    pub(super) fn is_psb_ro_load(&self, iw: &[u32]) -> bool {
        if (iw[0] & 0xffff) != OP_LOAD || iw.len() < 4 {
            return false;
        }
        if self.bad_ptrs.contains(&iw[3])
            || iw.get(4).is_some_and(|&m| (m & MEM_UNSAFE_FLAGS) != 0)
            || !matches!(iw[4..], [] | [memory_access::ALIGNED, _])
        {
            return false;
        }
        self.sc_of.get(&iw[3]).copied() == Some(SC_PSB)
    }
}

pub(super) fn is_remat_op(iw: &[u32], meta: &ModMeta, pi: &PtrInfo) -> bool {
    let op = iw[0] & 0xffff;
    let Some(id) = def_id_w(iw) else { return false };
    if meta.dec_state.get(&id).copied().unwrap_or(0) >= 2 {
        return false;
    }
    if pi.is_immutable_load(iw) || pi.is_psb_ro_load(iw) {
        return true;
    }
    if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC | OP_UMUL_EXT | OP_CONVERT_U_TO_PTR) {
        return true;
    }
    if op == OP_EXT_INST {
        return iw.len() >= 5 && is_cse_eligible(op, &iw[3..], meta.glsl_id);
    }
    super::guard_coalesce::pure_dce_op(op)
}

pub(super) fn operands_of(iw: &[u32]) -> Vec<u32> {
    let op = iw[0] & 0xffff;
    let mut out = Vec::new();
    let mut tmp = iw[1..].to_vec();
    if !rewrite_values(op, &mut tmp, |id| {
        out.push(id);
        id
    }) {
        out.extend_from_slice(&iw[2..]);
    }
    out
}

#[allow(dead_code)] pub(super) fn cse_key(iw: &[u32], meta: &ModMeta, id: u32) -> CseKey {
    CseKey {
        op: iw[0] & 0xffff,
        ty: iw[1],
        dec: meta.dec_state.get(&id).copied().unwrap_or(0),
        args: iw[3..].to_vec(),
    }
}

pub(super) fn sweep_dce(
    blocks: &mut [Block],
    meta: &ModMeta,
    pi: &PtrInfo,
    deleted: &mut HashSet<u32>,
) -> usize {
    let is_rem = |iw: &[u32]| {
        let op = iw[0] & 0xffff;
        if iw.len() < 3 || meta.dec_state.get(&iw[2]).copied().unwrap_or(0) >= 2 {
            return false;
        }
        if op == OP_PHI
            || op == OP_ACCESS_CHAIN
            || op == OP_IN_BOUNDS_AC
            || op == OP_UMUL_EXT
            || op == OP_CONVERT_U_TO_PTR
            || super::guard_coalesce::pure_dce_op(op)
        {
            return true;
        }
        if op == OP_EXT_INST {
            return iw.len() >= 5 && is_cse_eligible(op, &iw[3..], meta.glsl_id);
        }
        pi.is_immutable_load(iw) || pi.is_psb_ro_load(iw)
    };
    let (mut def_at, mut live, mut work) = (HashMap::new(), HashSet::new(), VecDeque::new());
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            if let Some(id) = def_id_w(iw) {
                def_at.insert(id, (bi, ii));
            }
            if !is_rem(iw) && live.insert((bi, ii)) {
                work.push_back((bi, ii));
            }
        }
    }
    while let Some((bi, ii)) = work.pop_front() {
        let mut iw = blocks[bi].insts[ii].clone();
        rewrite_values(iw[0] & 0xffff, &mut iw[1..], |id| {
            if let Some(&pos) = def_at.get(&id)
                && live.insert(pos)
            {
                work.push_back(pos);
            }
            id
        });
    }
    let mut removed = 0usize;
    for (bi, b) in blocks.iter_mut().enumerate() {
        let mut kept = Vec::with_capacity(b.insts.len());
        for (ii, iw) in b.insts.drain(..).enumerate() {
            if live.contains(&(bi, ii)) {
                kept.push(iw);
            } else {
                if let Some(id) = def_id_w(&iw) {
                    deleted.insert(id);
                }
                removed += 1;
            }
        }
        b.insts = kept;
    }
    removed
}

const OP_VARIABLE: u32 = Op::Variable as u32;
