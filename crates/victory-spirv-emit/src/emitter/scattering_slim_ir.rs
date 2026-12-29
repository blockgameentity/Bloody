//! Shared IR, CFG, dominator, purity, metadata, and module-rebuild helpers for
//! [`super::scattering_slim`].

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::cfg_dom::Intervals;
use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_CONSTANT_FALSE, OP_DECORATE,
    OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL,
    OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, ops_of, to_bytes,
};
pub(super) use super::super::guard_spv::OP_EXT_INST;
use super::super::hoist_gate::{Gate, Widths};
use super::super::late_gvn::{is_commutative_exact, is_literal_tail};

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
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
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
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
pub(super) const OP_GROUP_DECORATE: u32 = 74;
pub(super) const OP_GROUP_MEMBER_DECORATE: u32 = 75;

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

/// Module-level type, constant, variable, and decoration metadata.
#[derive(Default)]
pub(super) struct ModMeta {
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) int_width: HashMap<u32, u32>,
    pub(super) int_signed: HashMap<u32, bool>,
    pub(super) type_of: HashMap<u32, u32>,
    pub(super) const_int: HashMap<u32, (u32, u64)>,
    pub(super) int_const_by_val: HashMap<(u32, u64), u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) bool_true_id: u32,
    pub(super) bool_false_id: u32,
    pub(super) undef_by_ty: HashMap<u32, u32>,
    pub(super) psb_ptr_tys: HashSet<u32>,
    pub(super) uc_ptr_tys: HashSet<u32>,
    pub(super) fn_ptr_tys: HashSet<u32>,
    pub(super) uc_vars: HashSet<u32>,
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
                    m.int_signed.insert(o[0], o[2] != 0);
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
                    } else if sc == StorageClass::UniformConstant as u32 {
                        m.uc_ptr_tys.insert(o[0]);
                    } else if sc == StorageClass::Function as u32 {
                        m.fn_ptr_tys.insert(o[0]);
                    }
                    m.last_const_or_type = idx;
                }
                OP_VARIABLE if idx < m.first_fn && o.len() >= 3 => {
                    if o[2] == StorageClass::UniformConstant as u32 {
                        m.uc_vars.insert(o[1]);
                    }
                }
                OP_UNDEF if idx < m.first_fn && o.len() == 2 => {
                    m.undef_by_ty.entry(o[0]).or_insert(o[1]);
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
                        || (Op::ConstantTrue as u32..=Op::ConstantNull as u32).contains(&i.op)) =>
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
                OP_CONSTANT_TRUE if o.len() == 2 && o[0] == m.bool_ty => {
                    m.const_bool.insert(o[1], true);
                    m.bool_true_id = o[1];
                }
                OP_CONSTANT_FALSE if o.len() == 2 && o[0] == m.bool_ty => {
                    m.const_bool.insert(o[1], false);
                    m.bool_false_id = o[1];
                }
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
                    } else if o[0] == m.bool_ty {
                        m.const_bool.insert(o[1], false);
                        if m.bool_false_id == 0 {
                            m.bool_false_id = o[1];
                        }
                    }
                }
                _ => {}
            }
        }
        m
    }

    pub(super) fn get_or_mint_undef(
        &mut self,
        ty: u32,
        bound: &mut u32,
        new_consts: &mut Vec<Vec<u32>>,
    ) -> u32 {
        if let Some(&id) = self.undef_by_ty.get(&ty) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        new_consts.push(vec![(3 << 16) | OP_UNDEF, ty, id]);
        self.undef_by_ty.insert(ty, id);
        self.type_of.insert(id, ty);
        id
    }

    pub(super) fn is_psb_ptr_ty(&self, ty: u32) -> bool {
        self.psb_ptr_tys.contains(&ty)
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
    let fn_end = w[fn_insts[fn_end_idx].at..fn_insts[fn_end_idx].at + fn_insts[fn_end_idx].len].to_vec();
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

pub(super) struct Cfg {
    pub(super) label_to_idx: HashMap<u32, usize>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>,
    pub(super) iv: Intervals,
    pub(super) children: Vec<Vec<usize>>,
}

pub(super) fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let label_to_idx: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (bi, b) in blocks.iter().enumerate() {
        let Some(term) = b.insts.last() else { continue };
        let op = term[0] & 0xffff;
        let targets: Vec<u32> = match op {
            OP_BRANCH if term.len() >= 2 => vec![term[1]],
            OP_BRANCH_CONDITIONAL if term.len() >= 4 => vec![term[2], term[3]],
            OP_SWITCH if term.len() >= 3 => {
                let mut t = vec![term[2]];
                for pair in term[3..].as_chunks::<2>().0 {
                    t.push(pair[1]);
                }
                t
            }
            _ => Vec::new(),
        };
        for t in targets {
            if let Some(&ti) = label_to_idx.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
                preds[ti].push(bi);
            }
        }
    }
    let mut reachable = vec![false; n];
    if n > 0 {
        let mut stack = vec![0usize];
        reachable[0] = true;
        while let Some(u) = stack.pop() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    let (iv, children, _idom) = Intervals::build(&reachable, &preds);
    Cfg { label_to_idx, preds, succs, reachable, iv, children }
}

pub(super) fn fn_peak_dwords(widths: &Widths, blocks: &[Block], cfg: &Cfg) -> u32 {
    let view: Vec<(u32, _)> = blocks
        .iter()
        .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
        .collect();
    Gate::new(widths, &view, cfg.preds.clone(), None).cap()
}

pub(super) fn is_pure_glsl(ext_op: u32) -> bool {
    matches!(
        ext_op,
        GLSL_ROUND_EVEN | GLSL_TRUNC | GLSL_FABS | GLSL_FLOOR | GLSL_CEIL | GLSL_FRACT
            | GLSL_EXP2 | GLSL_LOG2 | GLSL_SQRT | GLSL_INV_SQRT | GLSL_FMIN | GLSL_UMIN
            | GLSL_SMIN | GLSL_FMAX | GLSL_UMAX | GLSL_SMAX | GLSL_FCLAMP | GLSL_UCLAMP
            | GLSL_SCLAMP | GLSL_FMA | GLSL_PACK_HALF2X16 | GLSL_UNPACK_HALF2X16
            | GLSL_FIND_ILSB | GLSL_FIND_UMSB | GLSL_NMIN | GLSL_NMAX | GLSL_NCLAMP
    )
}

/// Strictly pure, non-trapping ops safe for unconditional loop-invariant hoisting and GVN.
pub(super) fn is_pure_hoistable(op: u32, args: &[u32], glsl_id: u32) -> bool {
    if op == OP_EXT_INST {
        return glsl_id != 0 && args.len() >= 2 && args[0] == glsl_id && is_pure_glsl(args[1]);
    }
    matches!(
        op,
        x if x == Op::IAdd as u32 || x == Op::ISub as u32 || x == Op::IMul as u32
            || x == Op::UMulExtended as u32 || x == Op::SMulExtended as u32
            || x == Op::SNegate as u32 || x == Op::FNegate as u32 || x == Op::FAdd as u32
            || x == Op::FSub as u32 || x == Op::FMul as u32 || x == Op::BitwiseAnd as u32
            || x == Op::BitwiseOr as u32 || x == Op::BitwiseXor as u32 || x == Op::Not as u32
            || x == Op::ShiftLeftLogical as u32 || x == Op::ShiftRightLogical as u32
            || x == Op::ShiftRightArithmetic as u32 || x == Op::BitFieldUExtract as u32
            || x == Op::BitFieldSExtract as u32 || x == Op::BitFieldInsert as u32
            || x == Op::BitCount as u32 || x == Op::BitReverse as u32 || x == Op::Bitcast as u32
            || x == Op::UConvert as u32 || x == Op::SConvert as u32 || x == Op::FConvert as u32
            || x == Op::ConvertUToF as u32 || x == Op::ConvertSToF as u32
            || x == Op::ConvertFToU as u32 || x == Op::ConvertFToS as u32
            || x == Op::ConvertUToPtr as u32 || x == Op::IEqual as u32 || x == Op::INotEqual as u32
            || x == Op::ULessThan as u32 || x == Op::ULessThanEqual as u32
            || x == Op::UGreaterThan as u32 || x == Op::UGreaterThanEqual as u32
            || x == Op::SLessThan as u32 || x == Op::SLessThanEqual as u32
            || x == Op::SGreaterThan as u32 || x == Op::SGreaterThanEqual as u32
            || x == Op::FOrdEqual as u32 || x == Op::FOrdNotEqual as u32
            || x == Op::FOrdLessThan as u32 || x == Op::FOrdLessThanEqual as u32
            || x == Op::FOrdGreaterThan as u32 || x == Op::FOrdGreaterThanEqual as u32
            || x == Op::FUnordEqual as u32 || x == Op::FUnordNotEqual as u32
            || x == Op::FUnordLessThan as u32 || x == Op::FUnordLessThanEqual as u32
            || x == Op::FUnordGreaterThan as u32 || x == Op::FUnordGreaterThanEqual as u32
            || x == Op::LogicalEqual as u32 || x == Op::LogicalNotEqual as u32
            || x == Op::LogicalAnd as u32 || x == Op::LogicalOr as u32
            || x == Op::LogicalNot as u32 || x == Op::Select as u32
            || x == Op::CompositeConstruct as u32 || x == Op::CompositeExtract as u32
            || x == Op::CopyObject as u32 || x == Op::VectorShuffle as u32
    )
}

/// Ops safe for dominated GVN (non-speculative, already executed in dominating block).
pub(super) fn is_pure_gvn(op: u32, args: &[u32], glsl_id: u32) -> bool {
    is_pure_hoistable(op, args, glsl_id)
        || op == OP_ACCESS_CHAIN
        || op == OP_IN_BOUNDS_AC
        || op == OP_IMAGE
        || op == OP_SAMPLED_IMAGE
        || op == OP_IMAGE_QUERY_SIZE_LOD
        || op == OP_IMAGE_QUERY_LEVELS
        || op == Op::FDiv as u32
}

/// Bit-exact commutative integer, bitwise, logical, and equality opcodes.
pub(super) fn is_comm(op: u32) -> bool {
    is_commutative_exact(op)
        || op == OP_IMUL
        || op == Op::UMulExtended as u32
        || op == Op::SMulExtended as u32
        || op == Op::LogicalEqual as u32
        || op == Op::LogicalNotEqual as u32
}

pub(super) fn has_merge_op(b: &Block) -> bool {
    b.insts.iter().any(|iw| {
        let op = iw[0] & 0xffff;
        op == OP_SELECTION_MERGE || op == OP_LOOP_MERGE
    })
}

pub(super) fn is_atomic_op(op: u32) -> bool {
    (Op::AtomicLoad as u32..=242).contains(&op) || matches!(op, 5614 | 5615 | 6035)
}

/// True if `iw` can mutate non-`Function` memory or synchronize memory visibility.
pub(super) fn mutates_global_memory(iw: &[u32], local_fn_vars: &HashSet<u32>) -> bool {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    match op {
        OP_STORE if !o.is_empty() => !local_fn_vars.contains(&o[0]),
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => true,
        OP_IMAGE_WRITE | OP_CALL | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => true,
        _ => is_atomic_op(op),
    }
}

pub(super) fn inst_value_operands(iw: &[u32]) -> Vec<u32> {
    let op = iw[0] & 0xffff;
    let o = &iw[1..];
    if o.len() < 2 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
        return Vec::new();
    }
    let mut vals = Vec::new();
    for (p, &id) in o[2..].iter().enumerate() {
        if op == OP_EXT_INST && p <= 1 {
            continue;
        }
        if is_literal_tail(op, p) {
            continue;
        }
        vals.push(id);
    }
    vals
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
    // Collect live defined IDs when any function changed so dangling
    // `OpDecorate %id NoContraction` annotations left by deleted ops are pruned.
    let live_defs: Option<HashSet<u32>> = (!by_start.is_empty()).then(|| {
        let mut defs = HashSet::with_capacity(insts.len());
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
