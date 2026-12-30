//! Lightweight O(N) SPIR-V IR, CFG, dominator, decoration, and `NoContraction`
//! pruning helpers for [`super::pixel_pbr_v2`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::{BuiltIn, Decoration, StorageClass};
use victory_spirv::ops::Op;

use super::super::guard_spv::{Inst, encode, ops_of};

pub(super) const OP_NAME: u32 = Op::Name as u32;
pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_U_CONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_S_CONVERT: u32 = Op::SConvert as u32;
pub(super) const OP_CONVERT_STOF: u32 = Op::ConvertSToF as u32;
pub(super) const OP_CONVERT_UTOF: u32 = Op::ConvertUToF as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_BITFIELD_U_EXTRACT: u32 = Op::BitFieldUExtract as u32;
pub(super) const OP_BITFIELD_S_EXTRACT: u32 = Op::BitFieldSExtract as u32;
pub(super) const OP_NOT: u32 = Op::Not as u32;
pub(super) const OP_UMUL_EXTENDED: u32 = Op::UMulExtended as u32;
pub(super) const OP_FDIV: u32 = Op::FDiv as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_IMAGE: u32 = Op::Image as u32;
pub(super) const OP_SAMPLED_IMAGE: u32 = Op::SampledImage as u32;
pub(super) const OP_IMAGE_FETCH: u32 = Op::ImageFetch as u32;
pub(super) const OP_IMAGE_GATHER: u32 = Op::ImageGather as u32;
pub(super) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = Op::ImageSampleImplicitLod as u32;
pub(super) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = Op::ImageSampleExplicitLod as u32;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u32 = Op::ImageQuerySizeLod as u32;
pub(super) const OP_IMAGE_QUERY_LEVELS: u32 = Op::ImageQueryLevels as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_KILL: u32 = Op::Kill as u32;
pub(super) const OP_DEMOTE_TO_HELPER: u32 = 5380;
pub(super) const OP_TERMINATE_INVOCATION: u32 = 4416;
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_LABEL: u32 = Op::Label as u32;
pub(super) const OP_BRANCH: u32 = Op::Branch as u32;
pub(super) const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
pub(super) const OP_SWITCH: u32 = Op::Switch as u32;
pub(super) const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
pub(super) const OP_RETURN: u32 = Op::Return as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_SHIFT_RIGHT_LOGICAL: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_SHIFT_RIGHT_ARITHMETIC: u32 = Op::ShiftRightArithmetic as u32;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_IS_NAN: u32 = Op::IsNan as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
pub(super) const OP_ULESS_THAN: u32 = Op::ULessThan as u32;
pub(super) const OP_ULESS_EQUAL: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_UGREATER_THAN: u32 = Op::UGreaterThan as u32;
pub(super) const OP_UGREATER_EQUAL: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_SLESS_THAN: u32 = Op::SLessThan as u32;
pub(super) const OP_SLESS_EQUAL: u32 = Op::SLessThanEqual as u32;
pub(super) const OP_SGREATER_THAN: u32 = Op::SGreaterThan as u32;
pub(super) const OP_SGREATER_EQUAL: u32 = Op::SGreaterThanEqual as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_FADD: u32 = Op::FAdd as u32;
pub(super) const OP_FSUB: u32 = Op::FSub as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
pub(super) const OP_FORD_NE: u32 = Op::FOrdNotEqual as u32;
pub(super) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
pub(super) const OP_FORD_LE: u32 = Op::FOrdLessThanEqual as u32;
pub(super) const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
pub(super) const OP_FORD_GE: u32 = Op::FOrdGreaterThanEqual as u32;
pub(super) const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;

pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_FRACT: u32 = 10;
pub(super) const GLSL_SIN: u32 = 13;
pub(super) const GLSL_COS: u32 = 14;
pub(super) const GLSL_EXP2: u32 = 29;
pub(super) const GLSL_LOG2: u32 = 30;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INVERSE_SQRT: u32 = 32;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_UNPACK_HALF2X16: u32 = 62;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;

pub(super) fn is_atomic_op(op: u32) -> bool {
    (Op::AtomicLoad as u32..=Op::AtomicXor as u32).contains(&op)
        || matches!(op, 225 | 226) // OpAtomicFlagTestAndSet / OpAtomicFlagClear
}

pub(super) fn is_derivative_or_implicit_op(op: u32) -> bool {
    (Op::DPdx as u32..=Op::FwidthCoarse as u32).contains(&op)
        || op == OP_IMAGE_SAMPLE_IMPLICIT_LOD
        || op == Op::ImageSampleDrefImplicitLod as u32
        || op == Op::ImageSampleProjImplicitLod as u32
        || op == 92 // OpImageSampleProjDrefImplicitLod
}

pub(super) fn is_subgroup_op(op: u32) -> bool {
    (330..=365).contains(&op) || (4418..=4435).contains(&op)
}

#[derive(Clone, Default)]
pub(super) struct ModMeta {
    pub(super) first_fn: usize,
    pub(super) next_bound: u32,
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) u64_ty: u32,
    pub(super) const_true: u32,
    pub(super) const_false: u32,
    pub(super) int_width: HashMap<u32, (u32, bool)>,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) const_i32_bits: HashMap<u32, u32>,
    pub(super) const_u64: HashMap<u32, u64>,
    pub(super) const_f32_bits: HashMap<u32, u32>,
    pub(super) ptr_storage: HashMap<u32, u32>,
    pub(super) var_storage: HashMap<u32, u32>,
    pub(super) var_ptr_ty: HashMap<u32, u32>,
    pub(super) no_contraction: HashSet<u32>,
    pub(super) non_writable: HashSet<u32>,
    pub(super) non_writable_members: HashSet<u32>,
    pub(super) ptr_pointee: HashMap<u32, u32>,
    pub(super) frag_coord_vars: HashSet<u32>,
    pub(super) fn_names: HashMap<u32, String>,
    pub(super) denorm_ftz_32: bool,
}

impl ModMeta {
    pub(super) fn const_int_bits(&self, id: u32) -> Option<u32> {
        self.const_u32
            .get(&id)
            .copied()
            .or_else(|| self.const_i32_bits.get(&id).copied())
    }

    pub(super) fn const_f32(&self, id: u32) -> Option<f32> {
        self.const_f32_bits.get(&id).map(|&b| f32::from_bits(b))
    }

    pub(super) fn is_non_writable_var(&self, vid: u32) -> bool {
        if self.non_writable.contains(&vid) {
            return true;
        }
        if let Some(&pty) = self.var_ptr_ty.get(&vid)
            && let Some(&pt) = self.ptr_pointee.get(&pty)
        {
            return self.non_writable_members.contains(&pt);
        }
        false
    }

    pub(super) fn bool_const_id(&self, v: bool) -> u32 {
        if v { self.const_true } else { self.const_false }
    }
}

pub(super) fn decode_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) fn scan_mod_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let mut m = ModMeta {
        first_fn: insts.len(),
        next_bound: w[3],
        ..ModMeta::default()
    };
    let mut raw_const_1: Vec<(u32, u32, u32)> = Vec::new();
    let mut raw_const_2: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut raw_null: Vec<(u32, u32)> = Vec::new();
    let mut struct_nw: HashMap<u32, (usize, usize)> = HashMap::default();
    let mut struct_members: HashMap<u32, usize> = HashMap::default();

    for (idx, &inst) in insts.iter().enumerate() {
        if inst.op == OP_FUNCTION {
            m.first_fn = idx;
            break;
        }
        let o = ops_of(w, inst);
        match inst.op {
            OP_EXECUTION_MODE if o.len() >= 3 && o[1] == 4460 && o[2] == 32 => {
                m.denorm_ftz_32 = true;
            }
            OP_NAME if o.len() >= 2 => {
                m.fn_names.insert(o[0], decode_string(&o[1..]));
            }
            OP_EXT_INST_IMPORT if o.len() >= 2 && decode_string(&o[1..]) == "GLSL.std.450" => {
                m.glsl_id = o[0];
            }
            OP_TYPE_BOOL if o.len() == 1 => m.bool_ty = o[0],
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => m.f32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 => {
                let signed = o[2] != 0;
                m.int_width.insert(o[0], (o[1], signed));
                if o[1] == 32 && !signed {
                    m.u32_ty = o[0];
                } else if o[1] == 32 && signed {
                    m.i32_ty = o[0];
                } else if o[1] == 64 && !signed {
                    m.u64_ty = o[0];
                }
            }
            x if x == Op::TypeStruct as u32 && !o.is_empty() => {
                struct_members.insert(o[0], o.len() - 1);
            }
            OP_TYPE_POINTER if o.len() == 3 => {
                m.ptr_storage.insert(o[0], o[1]);
                m.ptr_pointee.insert(o[0], o[2]);
            }
            OP_CONSTANT_TRUE if o.len() == 2 => m.const_true = o[1],
            OP_CONSTANT_FALSE if o.len() == 2 => m.const_false = o[1],
            OP_CONSTANT if o.len() == 3 => raw_const_1.push((o[0], o[1], o[2])),
            OP_CONSTANT if o.len() == 4 => raw_const_2.push((o[0], o[1], o[2], o[3])),
            OP_CONSTANT_NULL if o.len() == 2 => raw_null.push((o[0], o[1])),
            OP_VARIABLE if o.len() >= 3 => {
                m.var_ptr_ty.insert(o[1], o[0]);
                m.var_storage.insert(o[1], o[2]);
            }
            OP_DECORATE if o.len() >= 2 => {
                let dec = o[1];
                if dec == Decoration::NoContraction as u32 {
                    m.no_contraction.insert(o[0]);
                } else if dec == Decoration::NonWritable as u32 {
                    m.non_writable.insert(o[0]);
                } else if dec == Decoration::BuiltIn as u32
                    && o.len() >= 3
                    && o[2] == BuiltIn::FragCoord as u32
                {
                    m.frag_coord_vars.insert(o[0]);
                }
            }
            OP_MEMBER_DECORATE if o.len() >= 3 && o[2] == Decoration::NonWritable as u32 => {
                let e = struct_nw.entry(o[0]).or_insert((0, 0));
                e.0 += 1;
                e.1 = e.1.max(o[1] as usize + 1);
            }
            _ => {}
        }
    }
    for (sty, (cnt, _)) in struct_nw {
        if let Some(&n) = struct_members.get(&sty)
            && n > 0
            && cnt >= n
        {
            m.non_writable_members.insert(sty);
        }
    }
    for (ty, id, v) in raw_const_1 {
        if ty == m.f32_ty {
            m.const_f32_bits.insert(id, v);
        } else if let Some(&(32, signed)) = m.int_width.get(&ty) {
            if signed {
                m.const_i32_bits.insert(id, v);
            } else {
                m.const_u32.insert(id, v);
            }
        }
    }
    for (ty, id, lo, hi) in raw_const_2 {
        if let Some(&(64, _)) = m.int_width.get(&ty) {
            m.const_u64.insert(id, lo as u64 | ((hi as u64) << 32));
        }
    }
    for (ty, id) in raw_null {
        if ty == m.bool_ty && m.const_false == 0 {
            m.const_false = id;
        } else if ty == m.f32_ty {
            m.const_f32_bits.insert(id, 0);
        } else if let Some(&(32, signed)) = m.int_width.get(&ty) {
            if signed {
                m.const_i32_bits.insert(id, 0);
            } else {
                m.const_u32.insert(id, 0);
            }
        } else if let Some(&(64, _)) = m.int_width.get(&ty) {
            m.const_u64.insert(id, 0);
        }
    }
    m
}

pub(super) struct FnFacts {
    pub(super) no_global_writes: bool,
    pub(super) read_only: HashSet<u32>,
}

pub(super) fn analyze_fns(w: &[u32], insts: &[Inst], meta: &ModMeta) -> FnFacts {
    let fns = super::super::guard_spv::find_functions(insts);
    let mut local_vars: HashSet<u32> = HashSet::default();
    let mut no_global_writes = true;
    for &inst in &insts[meta.first_fn..] {
        let o = ops_of(w, inst);
        if inst.op == OP_VARIABLE && o.len() >= 3 {
            let sc = o[2];
            if sc == StorageClass::Function as u32
                || sc == StorageClass::Private as u32
                || sc == StorageClass::Output as u32
            {
                local_vars.insert(o[1]);
            }
        }
    }
    let mut fn_id_at: Vec<u32> = Vec::with_capacity(fns.len());
    let mut direct_write: HashSet<u32> = HashSet::default();
    let mut calls: HashMap<u32, Vec<u32>> = HashMap::default();
    for &(fs, fe) in &fns {
        let fid = ops_of(w, insts[fs])[1];
        fn_id_at.push(fid);
        let mut cs = Vec::new();
        for &inst in &insts[fs..=fe] {
            let o = ops_of(w, inst);
            if (inst.op == OP_STORE && o.len() >= 2 && !local_vars.contains(&o[0]))
                || matches!(
                    inst.op,
                    OP_COPY_MEMORY
                        | OP_COPY_MEMORY_SIZED
                        | OP_IMAGE_WRITE
                        | OP_CONTROL_BARRIER
                        | OP_MEMORY_BARRIER
                )
                || is_atomic_op(inst.op)
            {
                direct_write.insert(fid);
                no_global_writes = false;
            } else if inst.op == OP_CALL && o.len() >= 3 {
                cs.push(o[2]);
            }
        }
        calls.insert(fid, cs);
    }
    let mut writes = direct_write;
    let mut changed = true;
    while changed {
        changed = false;
        for &fid in &fn_id_at {
            if writes.contains(&fid) {
                continue;
            }
            if calls
                .get(&fid)
                .is_some_and(|cs| cs.iter().any(|c| writes.contains(c)))
            {
                writes.insert(fid);
                changed = true;
            }
        }
    }
    let mut read_only = HashSet::default();
    for &fid in &fn_id_at {
        if !writes.contains(&fid) {
            read_only.insert(fid);
        }
    }
    FnFacts { no_global_writes, read_only }
}

pub(super) struct FnBlock {
    pub(super) label: u32,
    pub(super) insts: Vec<Vec<u32>>,
}

pub(super) fn split_fn(
    w: &[u32],
    insts: &[Inst],
    fstart: usize,
    fend: usize,
) -> (Vec<Vec<u32>>, Vec<FnBlock>) {
    let mut header = Vec::new();
    let mut blocks: Vec<FnBlock> = Vec::new();
    for &inst in &insts[fstart..fend] {
        let slice = w[inst.at..inst.at + inst.len].to_vec();
        if inst.op == OP_LABEL {
            blocks.push(FnBlock { label: slice[1], insts: Vec::new() });
        } else if let Some(b) = blocks.last_mut() {
            b.insts.push(slice);
        } else {
            header.push(slice);
        }
    }
    (header, blocks)
}

pub(super) fn serialize_fn(header: &[Vec<u32>], blocks: &[FnBlock]) -> Vec<u32> {
    let mut out = Vec::new();
    for h in header {
        out.extend_from_slice(h);
    }
    for b in blocks {
        out.extend_from_slice(&encode(OP_LABEL, &[b.label]));
        for ins in &b.insts {
            out.extend_from_slice(ins);
        }
    }
    out.push((1u32 << 16) | OP_FUNCTION_END);
    out
}


#[path = "pixel_pbr_v2_cfg.rs"]
mod cfg;
pub(super) use self::cfg::{
    Cfg, build_cfg, def_id_of, prune_dangling_decorations, rebuild_module, rewrite_inst,
};
