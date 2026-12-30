//! Shared IR, metadata, and module-rebuild helpers for [`super::volumetrics_v2`].

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    Inst, OP_CONSTANT, OP_CONSTANT_FALSE, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL, ops_of, to_bytes, to_words,
};
pub(super) use super::super::guard_spv::OP_EXT_INST;

#[path = "volumetrics_v2_ir_ops.rs"]
mod ops;
pub(super) use ops::*;

pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_UNDEF: u32 = Op::Undef as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_IMAGE: u32 = Op::Image as u32;
pub(super) const OP_SAMPLED_IMAGE: u32 = Op::SampledImage as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u32 = Op::ImageQuerySizeLod as u32;
pub(super) const OP_IMAGE_QUERY_LEVELS: u32 = Op::ImageQueryLevels as u32;
pub(super) const OP_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_RETURN: u32 = Op::Return as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_CONVERT_UTOPTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_GROUP_DECORATE: u32 = 74;
pub(super) const OP_GROUP_MEMBER_DECORATE: u32 = 75;

pub(super) const MEM_OP_VOLATILE: u32 = 0x1;
pub(super) const MEM_OP_MAKE_PTR_AVAIL: u32 = 0x20;
pub(super) const MEM_OP_MAKE_PTR_VISIBLE: u32 = 0x40;
pub(super) const MEM_OP_BLOCKED: u32 =
    MEM_OP_VOLATILE | MEM_OP_MAKE_PTR_AVAIL | MEM_OP_MAKE_PTR_VISIBLE;

pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_FRACT: u32 = 10;
pub(super) const GLSL_EXP2: u32 = 27;
pub(super) const GLSL_LOG2: u32 = 28;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INV_SQRT: u32 = 32;
pub(super) const GLSL_FMIN: u32 = 37;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_FMAX: u32 = 40;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_FCLAMP: u32 = 43;
pub(super) const GLSL_UCLAMP: u32 = 44;
pub(super) const GLSL_SCLAMP: u32 = 45;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_PACK_HALF2X16: u32 = 58;
pub(super) const GLSL_UNPACK_HALF2X16: u32 = 62;
pub(super) const GLSL_FIND_ILSB: u32 = 73;
pub(super) const GLSL_FIND_UMSB: u32 = 75;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;
pub(super) const GLSL_NCLAMP: u32 = 81;

#[derive(Default)]
pub(super) struct ModMeta {
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) int_width: HashMap<u32, u32>,
    pub(super) type_of: HashMap<u32, u32>,
    pub(super) const_int: HashMap<u32, (u32, u64)>,
    pub(super) int_const_by_val: HashMap<(u32, u64), u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) psb_ptr_tys: HashSet<u32>,
    pub(super) sb_ptr_tys: HashSet<u32>,
    pub(super) uc_ptr_tys: HashSet<u32>,
    pub(super) fn_ptr_tys: HashSet<u32>,
    pub(super) priv_ptr_tys: HashSet<u32>,
    pub(super) opaque_tys: HashSet<u32>,
    pub(super) nc_ids: HashSet<u32>,
    pub(super) other_dec: HashSet<u32>,
    pub(super) first_fn: usize,
    pub(super) last_const_or_type: usize,
}

impl ModMeta {
    pub(super) fn scan(w: &[u32], insts: &[Inst]) -> Self {
        let mut m = Self { first_fn: insts.len(), ..Self::default() };
        for (idx, &i) in insts.iter().enumerate() {
            let o = ops_of(w, i);
            match i.op {
                OP_FUNCTION if m.first_fn == insts.len() => m.first_fn = idx,
                OP_EXT_INST_IMPORT if o.len() >= 2 && is_glsl_std_450(&o[1..]) => m.glsl_id = o[0],
                OP_TYPE_BOOL if o.len() == 1 => {
                    m.bool_ty = o[0];
                    m.last_const_or_type = idx;
                }
                OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => {
                    m.f32_ty = o[0];
                    m.last_const_or_type = idx;
                }
                OP_TYPE_INT if o.len() == 3 && matches!(o[1], 32 | 64) => {
                    m.int_width.insert(o[0], o[1]);
                    m.last_const_or_type = idx;
                }
                x if x == Op::TypeImage as u32
                    || x == Op::TypeSampler as u32
                    || x == Op::TypeSampledImage as u32 =>
                {
                    if !o.is_empty() {
                        m.opaque_tys.insert(o[0]);
                    }
                    m.last_const_or_type = idx;
                }
                OP_TYPE_POINTER if o.len() == 3 => {
                    let sc = o[1];
                    if sc == StorageClass::PhysicalStorageBuffer as u32 {
                        m.psb_ptr_tys.insert(o[0]);
                    } else if sc == StorageClass::StorageBuffer as u32 {
                        m.sb_ptr_tys.insert(o[0]);
                    } else if sc == StorageClass::UniformConstant as u32 {
                        m.uc_ptr_tys.insert(o[0]);
                    } else if sc == StorageClass::Function as u32 {
                        m.fn_ptr_tys.insert(o[0]);
                    } else if sc == StorageClass::Private as u32 {
                        m.priv_ptr_tys.insert(o[0]);
                    }
                    m.last_const_or_type = idx;
                }
                OP_DECORATE if o.len() >= 2 => {
                    if o[1] == Decoration::NoContraction as u32 {
                        m.nc_ids.insert(o[0]);
                    } else {
                        m.other_dec.insert(o[0]);
                    }
                }
                OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                    m.other_dec.insert(o[0]);
                }
                OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => {
                    for &id in o.iter().skip(1) {
                        m.other_dec.insert(id);
                    }
                }
                _ if idx < m.first_fn
                    && ((Op::TypeVoid as u32..=39).contains(&i.op)
                        || (Op::ConstantTrue as u32..=Op::ConstantNull as u32).contains(&i.op)
                        || i.op == OP_UNDEF) =>
                {
                    m.last_const_or_type = idx;
                }
                _ => {}
            }
            if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
                m.type_of.insert(o[1], o[0]);
            }
        }
        for &i in insts.iter().take(m.first_fn) {
            let o = ops_of(w, i);
            match i.op {
                OP_CONSTANT if o.len() >= 3 => {
                    if let Some(&bits) = m.int_width.get(&o[0]) {
                        let val = if bits == 32 {
                            o[2] as u64
                        } else if o.len() >= 4 {
                            (o[2] as u64) | ((o[3] as u64) << 32)
                        } else {
                            continue;
                        };
                        m.const_int.insert(o[1], (o[0], val));
                        m.int_const_by_val.entry((o[0], val)).or_insert(o[1]);
                    } else if o[0] == m.f32_ty {
                        m.const_f32.insert(o[1], o[2]);
                    }
                }
                OP_CONSTANT_NULL if o.len() == 2 => {
                    if m.int_width.contains_key(&o[0]) {
                        m.const_int.insert(o[1], (o[0], 0));
                        m.int_const_by_val.entry((o[0], 0)).or_insert(o[1]);
                    } else if o[0] == m.f32_ty {
                        m.const_f32.insert(o[1], 0);
                    }
                }
                OP_CONSTANT_TRUE | OP_CONSTANT_FALSE => {}
                _ => {}
            }
        }
        m
    }

    pub(super) fn get_or_mint_int_const(
        &mut self,
        ty: u32,
        val: u64,
        bound: &mut u32,
        new_consts: &mut Vec<Vec<u32>>,
    ) -> Option<u32> {
        if let Some(&id) = self.int_const_by_val.get(&(ty, val)) {
            return Some(id);
        }
        let bits = *self.int_width.get(&ty)?;
        let id = *bound;
        *bound += 1;
        let iw = if bits == 32 {
            vec![(4 << 16) | OP_CONSTANT, ty, id, val as u32]
        } else {
            vec![(5 << 16) | OP_CONSTANT, ty, id, val as u32, (val >> 32) as u32]
        };
        new_consts.push(iw);
        self.const_int.insert(id, (ty, val));
        self.int_const_by_val.insert((ty, val), id);
        self.type_of.insert(id, ty);
        Some(id)
    }

    pub(super) fn is_psb_ptr_ty(&self, ty: u32) -> bool {
        self.psb_ptr_tys.contains(&ty)
    }

    pub(super) fn is_sb_ptr_ty(&self, ty: u32) -> bool {
        self.sb_ptr_tys.contains(&ty)
    }

    pub(super) fn is_uc_ptr_ty(&self, ty: u32) -> bool {
        self.uc_ptr_tys.contains(&ty)
    }
}

fn is_glsl_std_450(words: &[u32]) -> bool {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return bytes == b"GLSL.std.450";
            }
            bytes.push(b);
        }
    }
    bytes == b"GLSL.std.450"
}

#[derive(Clone)]
pub(super) struct Block {
    pub(super) label: u32,
    pub(super) label_words: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
}

pub(super) struct FnData {
    pub(super) prefix: Vec<Vec<u32>>,
    pub(super) blocks: Vec<Block>,
    pub(super) fn_end: Vec<u32>,
}

pub(super) fn split_fn(w: &[u32], fn_insts: &[Inst]) -> Option<FnData> {
    let first_lbl = fn_insts.iter().position(|i| i.op == OP_LABEL)?;
    let fn_end_idx = fn_insts.len().checked_sub(1)?;
    let prefix = fn_insts[..first_lbl]
        .iter()
        .map(|i| w[i.at..i.at + i.len].to_vec())
        .collect();
    let fn_end =
        w[fn_insts[fn_end_idx].at..fn_insts[fn_end_idx].at + fn_insts[fn_end_idx].len].to_vec();
    let mut blocks: Vec<Block> = Vec::new();
    for i in &fn_insts[first_lbl..fn_end_idx] {
        let words = w[i.at..i.at + i.len].to_vec();
        if i.op == OP_LABEL {
            blocks.push(Block { label: words[1], label_words: words, insts: Vec::new() });
        } else {
            blocks.last_mut()?.insts.push(words);
        }
    }
    Some(FnData { prefix, blocks, fn_end })
}

pub(super) fn serialize_fn(fd: FnData) -> Vec<u32> {
    let mut out = Vec::new();
    for p in fd.prefix {
        out.extend_from_slice(&p);
    }
    for b in fd.blocks {
        out.extend_from_slice(&b.label_words);
        for iw in b.insts {
            out.extend_from_slice(&iw);
        }
    }
    out.extend_from_slice(&fd.fn_end);
    out
}

pub(super) fn rebuild_module(
    w: &[u32],
    insts: &[Inst],
    last_const_or_type: usize,
    bound: u32,
    new_consts: &[Vec<u32>],
    fn_out: &HashMap<(usize, usize), Vec<u32>>,
) -> Vec<u8> {
    let by_start: HashMap<usize, (usize, &[u32])> = fn_out
        .iter()
        .map(|(&(fs, fe), words)| (fs, (fe, words.as_slice())))
        .collect();
    let live_defs: Option<HashSet<u32>> = (!by_start.is_empty()).then(|| {
        let mut defs = HashSet::with_capacity_and_hasher(insts.len(), Default::default());
        let mut idx = 0usize;
        while idx < insts.len() {
            if let Some(&(fend, words)) = by_start.get(&idx) {
                let mut at = 0usize;
                while at < words.len() {
                    let wc = (words[at] >> 16) as usize;
                    if wc == 0 || at + wc > words.len() {
                        break;
                    }
                    let op = (words[at] & 0xffff) as u16;
                    if let Some(Some(di)) = defined_id_index(op)
                        && di + 1 < wc
                    {
                        defs.insert(words[at + di + 1]);
                    }
                    at += wc;
                }
                idx = fend + 1;
                continue;
            }
            let i = insts[idx];
            if let Some(Some(di)) = defined_id_index(i.op as u16)
                && di + 1 < i.len
            {
                defs.insert(w[i.at + di + 1]);
            }
            idx += 1;
        }
        for c in new_consts {
            let op = (c[0] & 0xffff) as u16;
            if let Some(Some(di)) = defined_id_index(op)
                && di + 1 < c.len()
            {
                defs.insert(c[di + 1]);
            }
        }
        defs
    });
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 5);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    let mut idx = 0usize;
    while idx < insts.len() {
        if let Some(&(fend, words)) = by_start.get(&idx) {
            out.extend_from_slice(words);
            idx = fend + 1;
            continue;
        }
        let i = insts[idx];
        if i.op == OP_DECORATE
            && i.len >= 3
            && w[i.at + 2] == Decoration::NoContraction as u32
            && live_defs.as_ref().is_some_and(|d| !d.contains(&w[i.at + 1]))
        {
            idx += 1;
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
        if idx == last_const_or_type {
            for c in new_consts {
                out.extend_from_slice(c);
            }
        }
        idx += 1;
    }
    to_bytes(&out)
}

/// Removes any dangling `OpDecorate %id NoContraction` annotations whose target ID
/// is no longer defined in the module.
pub(super) fn prune_dangling_decorations(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let mut defs = HashSet::with_capacity_and_hasher(insts.len(), Default::default());
    let mut has_nc = false;
    for &i in &insts {
        if i.op == OP_DECORATE && i.len >= 3 && w[i.at + 2] == Decoration::NoContraction as u32 {
            has_nc = true;
        }
        if let Some(Some(di)) = defined_id_index(i.op as u16)
            && di + 1 < i.len
        {
            defs.insert(w[i.at + di + 1]);
        }
    }
    if !has_nc {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    let mut dropped = false;
    for &i in &insts {
        if i.op == OP_DECORATE
            && i.len >= 3
            && w[i.at + 2] == Decoration::NoContraction as u32
            && !defs.contains(&w[i.at + 1])
        {
            dropped = true;
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    dropped.then(|| to_bytes(&out))
}
