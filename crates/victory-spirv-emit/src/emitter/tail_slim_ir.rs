//! Lightweight O(N) SPIR-V IR, type metadata, CFG, dominator tree, and
//! decoration/`NoContraction` pruning helpers for [`super::tail_slim`].
//!
//! Safety invariants enforced here:
//! - Exact `type_of` tracking covers preamble constants (`OpConstant`,
//!   `OpConstantTrue`, `OpConstantFalse`, `OpConstantNull`, `OpConstantComposite`,
//!   `OpUndef`), `OpVariable`, `OpFunctionParameter`, and all function-body defs,
//!   so `%int`/`%uint` are never folded across mismatched types.
//! - Dangling `OpName`/`OpDecorate`/`OpDecorateId`/`OpDecorateString` annotations
//!   targeting removed function-body IDs are stripped cleanly on [`ModIr::finish`].
//! - All maps/sets use deterministic [`victory_spirv::det`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;

pub(super) const SPIRV_MAGIC: u32 = 0x0723_0203;

pub(super) const OP_UNDEF: u32 = Op::Undef as u32;
pub(super) const OP_NAME: u32 = Op::Name as u32;
pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
#[allow(dead_code)]
pub(super) const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_PARAMETER: u32 = Op::FunctionParameter as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_DECORATE_ID: u32 = 332;
pub(super) const OP_DECORATE_STRING: u32 = 5632;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_IMAGE: u32 = Op::Image as u32;
pub(super) const OP_SAMPLED_IMAGE: u32 = Op::SampledImage as u32;
pub(super) const OP_IMAGE_FETCH: u32 = Op::ImageFetch as u32;
pub(super) const OP_IMAGE_GATHER: u32 = Op::ImageGather as u32;
pub(super) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = Op::ImageSampleImplicitLod as u32;
pub(super) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = Op::ImageSampleExplicitLod as u32;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u32 = Op::ImageQuerySizeLod as u32;
pub(super) const OP_IMAGE_QUERY_SIZE: u32 = Op::ImageQuerySize as u32;
pub(super) const OP_IMAGE_QUERY_LEVELS: u32 = Op::ImageQueryLevels as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_SCONVERT: u32 = Op::SConvert as u32;
pub(super) const OP_CONVERT_UTOPTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_FADD: u32 = Op::FAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_FSUB: u32 = Op::FSub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
pub(super) const OP_UGREATER_THAN: u32 = Op::UGreaterThan as u32;
pub(super) const OP_SGREATER_THAN: u32 = Op::SGreaterThan as u32;
pub(super) const OP_UGREATER_EQUAL: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_SGREATER_EQUAL: u32 = Op::SGreaterThanEqual as u32;
pub(super) const OP_ULESS_THAN: u32 = Op::ULessThan as u32;
pub(super) const OP_SLESS_THAN: u32 = Op::SLessThan as u32;
pub(super) const OP_ULESS_EQUAL: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_SLESS_EQUAL: u32 = Op::SLessThanEqual as u32;
pub(super) const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
pub(super) const OP_FORD_NE: u32 = Op::FOrdNotEqual as u32;
pub(super) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
pub(super) const OP_FORD_LE: u32 = Op::FOrdLessThanEqual as u32;
pub(super) const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
pub(super) const OP_FORD_GE: u32 = Op::FOrdGreaterThanEqual as u32;
pub(super) const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_NOT: u32 = Op::Not as u32;
pub(super) const OP_BITFIELD_S_EXTRACT: u32 = Op::BitFieldSExtract as u32;
pub(super) const OP_BITFIELD_U_EXTRACT: u32 = Op::BitFieldUExtract as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
pub(super) const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
pub(super) const OP_LABEL: u32 = Op::Label as u32;
pub(super) const OP_BRANCH: u32 = Op::Branch as u32;
pub(super) const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
pub(super) const OP_SWITCH: u32 = Op::Switch as u32;
pub(super) const OP_KILL: u32 = Op::Kill as u32;
pub(super) const OP_RETURN: u32 = Op::Return as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
pub(super) const OP_DEMOTE_TO_HELPER: u32 = 5380;
pub(super) const OP_TERMINATE_INVOCATION: u32 = 4416;

pub(super) const DEC_NON_WRITABLE: u32 = Decoration::NonWritable as u32;
pub(super) const DEC_NO_CONTRACTION: u32 = Decoration::NoContraction as u32;

pub(super) const SC_UNIFORM_CONSTANT: u32 = StorageClass::UniformConstant as u32;
pub(super) const SC_FUNCTION: u32 = StorageClass::Function as u32;
pub(super) const SC_STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;
pub(super) const SC_PSB: u32 = StorageClass::PhysicalStorageBuffer as u32;

/// Pure GLSL.std.450 instruction IDs safe for GVN (no side effects, no state).
pub(super) fn is_pure_glsl_ext(ext_op: u32) -> bool {
    matches!(
        ext_op,
        1..=6 | 8..=10 | 13 | 14 | 27..=32 | 37..=46 | 50 | 58 | 59 | 62 | 66..=68 | 73 | 79..=81
    )
}

pub(super) fn is_atomic_op(op: u32) -> bool {
    (Op::AtomicLoad as u32..=Op::AtomicXor as u32).contains(&op)
        || matches!(op, 225 | 226)
        || (6035..=6037).contains(&op)
}

pub(super) fn is_derivative_or_implicit_op(op: u32) -> bool {
    (Op::DPdx as u32..=Op::FwidthCoarse as u32).contains(&op)
        || op == OP_IMAGE_SAMPLE_IMPLICIT_LOD
        || op == Op::ImageSampleDrefImplicitLod as u32
        || op == Op::ImageSampleProjImplicitLod as u32
        || op == 92
}

pub(super) fn is_subgroup_op(op: u32) -> bool {
    (330..=365).contains(&op) || (4418..=4435).contains(&op)
}

#[inline]
pub(super) fn inst_op(inst: &[u32]) -> u32 {
    inst[0] & 0xffff
}

#[inline]
pub(super) fn enc(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(1 + operands.len());
    v.push((((1 + operands.len()) as u32) << 16) | (op & 0xffff));
    v.extend_from_slice(operands);
    v
}

#[inline]
pub(super) fn def_id_of(inst: &[u32]) -> Option<u32> {
    let op = inst_op(inst) as u16;
    match victory_spirv::opt::defined_id_index(op)? {
        Some(idx) if 1 + idx < inst.len() => Some(inst[1 + idx]),
        _ => None,
    }
}

#[inline]
pub(super) fn is_id_annotation(op: u32) -> bool {
    matches!(op, OP_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING)
}

#[allow(dead_code)]
#[inline]
pub(super) fn is_terminator(op: u32) -> bool {
    matches!(
        op,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_TERMINATE_INVOCATION
    )
}

#[inline]
pub(super) fn term_succs(inst: &[u32]) -> Vec<u32> {
    match inst_op(inst) {
        OP_BRANCH if inst.len() >= 2 => vec![inst[1]],
        OP_BRANCH_CONDITIONAL if inst.len() >= 4 => {
            if inst[2] == inst[3] {
                vec![inst[2]]
            } else {
                vec![inst[2], inst[3]]
            }
        }
        OP_SWITCH if inst.len() >= 3 => {
            let mut out = vec![inst[2]];
            let mut i = 4;
            while i < inst.len() {
                if !out.contains(&inst[i]) {
                    out.push(inst[i]);
                }
                i += 2;
            }
            out
        }
        _ => Vec::new(),
    }
}

pub(super) fn is_global_clobber(inst: &[u32], local_vars: &HashSet<u32>) -> bool {
    let op = inst_op(inst);
    match op {
        OP_STORE if inst.len() >= 3 => !local_vars.contains(&inst[1]),
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE | OP_CONTROL_BARRIER
        | OP_MEMORY_BARRIER | OP_FUNCTION_CALL => true,
        x => is_atomic_op(x),
    }
}

/// Calls `f` on every mutable value-ID operand position in `inst` (excluding
/// result type, result ID, label operands of `OpBranch`/`OpBranchConditional`/
/// `OpSwitch`/`OpSelectionMerge`/`OpLoopMerge`/`OpPhi` predecessors, and literal
/// operands of `OpExtInst`/`OpCompositeExtract`).
pub(super) fn visit_operand_ids(inst: &mut [u32], mut f: impl FnMut(&mut u32)) {
    let op = inst_op(inst);
    match op {
        OP_LABEL | OP_BRANCH | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_VARIABLE
        | OP_RETURN | OP_UNREACHABLE | OP_KILL | OP_DEMOTE_TO_HELPER
        | OP_TERMINATE_INVOCATION => {}
        OP_BRANCH_CONDITIONAL if inst.len() >= 4 => f(&mut inst[1]),
        OP_SWITCH if inst.len() >= 3 => f(&mut inst[1]),
        OP_RETURN_VALUE if inst.len() >= 2 => f(&mut inst[1]),
        OP_PHI if inst.len() >= 5 => {
            let mut i = 3;
            while i < inst.len() {
                f(&mut inst[i]);
                i += 2;
            }
        }
        OP_STORE if inst.len() >= 3 => {
            f(&mut inst[1]);
            f(&mut inst[2]);
        }
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if inst.len() >= 3 => {
            f(&mut inst[1]);
            f(&mut inst[2]);
            if op == OP_COPY_MEMORY_SIZED && inst.len() >= 4 {
                f(&mut inst[3]);
            }
        }
        OP_IMAGE_WRITE if inst.len() >= 4 => {
            f(&mut inst[1]);
            f(&mut inst[2]);
            f(&mut inst[3]);
            // Skip literal ImageOperands mask at inst[4], visit any trailing ID operands.
            if inst.len() > 5 {
                for w in &mut inst[5..] {
                    f(w);
                }
            }
        }
        79 | 82 if inst.len() >= 5 => {
            // OpVectorShuffle (79) and OpCompositeInsert (82): operands 5.. are literal indices.
            f(&mut inst[3]);
            f(&mut inst[4]);
        }
        349..=364 if inst.len() >= 6 => {
            // OpGroupNonUniform* reductions/scans: inst[4] is literal GroupOperation.
            f(&mut inst[3]);
            for w in &mut inst[5..] {
                f(w);
            }
        }
        228 => {
            // OpAtomicStore: no result type/id; all operands are IDs.
            for w in &mut inst[1..] {
                f(w);
            }
        }
        227 | 229..=242 | 6035..=6037 if inst.len() >= 4 => {
            // Result-producing OpAtomic* (including EXT float atomics): skip result type & ID.
            for w in &mut inst[3..] {
                f(w);
            }
        }
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
            for w in &mut inst[1..] {
                f(w);
            }
        }
        OP_EXT_INST if inst.len() >= 5 => {
            for w in &mut inst[5..] {
                f(w);
            }
        }
        OP_COMPOSITE_EXTRACT if inst.len() >= 4 => {
            f(&mut inst[3]);
        }
        OP_LOAD if inst.len() >= 4 => {
            f(&mut inst[3]);
        }
        OP_FUNCTION_CALL if inst.len() >= 4 => {
            for w in &mut inst[4..] {
                f(w);
            }
        }
        OP_IMAGE_FETCH | OP_IMAGE_GATHER | OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD | OP_IMAGE_QUERY_SIZE_LOD
        | 89 | 90 | 91 | 92 | 93 | 94 | 97 | 98 => {
            // Skip literal image operand mask after fixed operands where present.
            let mask_pos = match op {
                OP_IMAGE_GATHER | 89 | 90 | 93 | 94 | 97 => 6,
                OP_IMAGE_QUERY_SIZE_LOD => inst.len(),
                _ => 5,
            };
            let end = inst.len().min(mask_pos);
            for w in &mut inst[3..end] {
                f(w);
            }
            if mask_pos + 1 < inst.len() {
                for w in &mut inst[mask_pos + 1..] {
                    f(w);
                }
            }
        }
        _ => {
            if let Some(Some(di)) = victory_spirv::opt::defined_id_index(op as u16) {
                let start = 1 + di + 1;
                if start < inst.len() {
                    for w in &mut inst[start..] {
                        f(w);
                    }
                }
            } else {
                for w in &mut inst[1..] {
                    f(w);
                }
            }
        }
    }
}

pub(super) fn resolve_id(repl: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let mut guard = 0usize;
    while let Some(&next) = repl.get(&id) {
        if next == id || guard >= 64 {
            break;
        }
        id = next;
        guard += 1;
    }
    id
}

pub(super) fn apply_replacements(fns: &mut [FnIr], repl: &HashMap<u32, u32>) {
    if repl.is_empty() {
        return;
    }
    for f in fns {
        for b in &mut f.blocks {
            for ins in &mut b.insts {
                visit_operand_ids(ins, |id| {
                    let r = resolve_id(repl, *id);
                    if r != *id {
                        *id = r;
                    }
                });
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct FnBlock {
    pub(super) label: u32,
    pub(super) insts: Vec<Vec<u32>>,
}

#[derive(Clone, Debug)]
pub(super) struct FnIr {
    pub(super) header: Vec<Vec<u32>>,
    pub(super) blocks: Vec<FnBlock>,
}


#[path = "tail_slim_mod.rs"]
mod mod_ir;
#[path = "tail_slim_cfg_util.rs"]
mod cfg_util;

pub(super) use mod_ir::ModIr;
pub(super) use cfg_util::{Cfg, NO_DOM, build_cfg, pure_dce};
