//! Opcode, storage-class, decoration, and GLSL.std.450 constants plus
//! instruction classification helpers for [`super::super::tiled_dof_slim`].

use victory_spirv::det::HashMap;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;

pub(in crate::emitter::tiled_dof_slim) const SPIRV_MAGIC: u32 = 0x0723_0203;
pub(in crate::emitter::tiled_dof_slim) const NO_DOM: usize = usize::MAX;

pub(in crate::emitter::tiled_dof_slim) const OP_NAME: u32 = Op::Name as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_MEMBER_NAME: u32 = Op::MemberName as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_UNDEF: u32 = Op::Undef as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FUNCTION: u32 = Op::Function as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FUNCTION_PARAMETER: u32 = Op::FunctionParameter as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_LOAD: u32 = Op::Load as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_STORE: u32 = Op::Store as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_DECORATE_ID: u32 = 332;
pub(in crate::emitter::tiled_dof_slim) const OP_DECORATE_STRING: u32 = 5632;
pub(in crate::emitter::tiled_dof_slim) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONVERT_UTOPTR: u32 = Op::ConvertUToPtr as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONVERT_F_TO_U: u32 = Op::ConvertFToU as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONVERT_F_TO_S: u32 = Op::ConvertFToS as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONVERT_S_TO_F: u32 = Op::ConvertSToF as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONVERT_U_TO_F: u32 = Op::ConvertUToF as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_SCONVERT: u32 = Op::SConvert as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_IADD: u32 = Op::IAdd as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FADD: u32 = Op::FAdd as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_ISUB: u32 = Op::ISub as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FSUB: u32 = Op::FSub as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_IMUL: u32 = Op::IMul as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FMUL: u32 = Op::FMul as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FDIV: u32 = Op::FDiv as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_SELECT: u32 = Op::Select as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_UGREATER_THAN: u32 = Op::UGreaterThan as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_UGREATER_EQUAL: u32 = Op::UGreaterThanEqual as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_ULESS_THAN: u32 = Op::ULessThan as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_ULESS_EQUAL: u32 = Op::ULessThanEqual as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FORD_NE: u32 = Op::FOrdNotEqual as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FORD_LE: u32 = Op::FOrdLessThanEqual as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_FORD_GE: u32 = Op::FOrdGreaterThanEqual as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_NOT: u32 = Op::Not as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_BITFIELD_U_EXTRACT: u32 = Op::BitFieldUExtract as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_GROUP_BALLOT: u32 = 339;
pub(in crate::emitter::tiled_dof_slim) const OP_GROUP_SHUFFLE: u32 = 345;
pub(in crate::emitter::tiled_dof_slim) const OP_GROUP_SHUFFLE_XOR: u32 = 346;
pub(in crate::emitter::tiled_dof_slim) const OP_GROUP_IADD: u32 = 349;
pub(in crate::emitter::tiled_dof_slim) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_PHI: u32 = Op::Phi as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_LABEL: u32 = Op::Label as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_BRANCH: u32 = Op::Branch as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_SWITCH: u32 = Op::Switch as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_KILL: u32 = Op::Kill as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_RETURN: u32 = Op::Return as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
pub(in crate::emitter::tiled_dof_slim) const OP_DEMOTE_TO_HELPER: u32 = 5380;
pub(in crate::emitter::tiled_dof_slim) const OP_TERMINATE_INVOCATION: u32 = 4416;

pub(in crate::emitter::tiled_dof_slim) const SC_UNIFORM_CONSTANT: u32 = StorageClass::UniformConstant as u32;
pub(in crate::emitter::tiled_dof_slim) const SC_INPUT: u32 = StorageClass::Input as u32;
pub(in crate::emitter::tiled_dof_slim) const SC_FUNCTION: u32 = StorageClass::Function as u32;
pub(in crate::emitter::tiled_dof_slim) const SC_PRIVATE: u32 = StorageClass::Private as u32;
pub(in crate::emitter::tiled_dof_slim) const SC_WORKGROUP: u32 = StorageClass::Workgroup as u32;
pub(in crate::emitter::tiled_dof_slim) const SC_STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;
pub(in crate::emitter::tiled_dof_slim) const SC_PSB: u32 = StorageClass::PhysicalStorageBuffer as u32;

pub(in crate::emitter::tiled_dof_slim) const DEC_NON_WRITABLE: u32 = Decoration::NonWritable as u32;
pub(in crate::emitter::tiled_dof_slim) const DEC_NO_CONTRACTION: u32 = Decoration::NoContraction as u32;
pub(in crate::emitter::tiled_dof_slim) const DEC_BUILTIN: u32 = Decoration::BuiltIn as u32;

pub(in crate::emitter::tiled_dof_slim) const GLSL_ROUND_EVEN: u32 = 2;
pub(in crate::emitter::tiled_dof_slim) const GLSL_TRUNC: u32 = 3;
pub(in crate::emitter::tiled_dof_slim) const GLSL_FABS: u32 = 4;
pub(in crate::emitter::tiled_dof_slim) const GLSL_FLOOR: u32 = 8;
pub(in crate::emitter::tiled_dof_slim) const GLSL_CEIL: u32 = 9;
pub(in crate::emitter::tiled_dof_slim) const GLSL_SQRT: u32 = 31;
pub(in crate::emitter::tiled_dof_slim) const GLSL_INV_SQRT: u32 = 32;
pub(in crate::emitter::tiled_dof_slim) const GLSL_SMIN: u32 = 38;
pub(in crate::emitter::tiled_dof_slim) const GLSL_UMIN: u32 = 39;
pub(in crate::emitter::tiled_dof_slim) const GLSL_SMAX: u32 = 41;
pub(in crate::emitter::tiled_dof_slim) const GLSL_UMAX: u32 = 42;
pub(in crate::emitter::tiled_dof_slim) const GLSL_FMA: u32 = 50;
pub(in crate::emitter::tiled_dof_slim) const GLSL_UNPACK_HALF2X16: u32 = 62;
pub(in crate::emitter::tiled_dof_slim) const GLSL_NMIN: u32 = 79;
pub(in crate::emitter::tiled_dof_slim) const GLSL_NMAX: u32 = 80;

pub(in crate::emitter::tiled_dof_slim) const SCOPE_WORKGROUP: u32 = 2;
pub(in crate::emitter::tiled_dof_slim) const SCOPE_SUBGROUP: u32 = 3;
/// Semantics bits that only synchronize Workgroup memory (no Uniform/PSB/Image/Output).
pub(in crate::emitter::tiled_dof_slim) const WG_ONLY_SEM_MASK: u32 = 0x2 | 0x4 | 0x8 | 0x10 | 0x100;

#[inline]
pub(in crate::emitter::tiled_dof_slim) fn inst_op(iw: &[u32]) -> u32 {
    iw[0] & 0xffff
}

#[inline]
pub(in crate::emitter::tiled_dof_slim) fn enc(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(1 + operands.len());
    v.push((((1 + operands.len()) as u32) << 16) | (op & 0xffff));
    v.extend_from_slice(operands);
    v
}

pub(in crate::emitter::tiled_dof_slim) fn is_pure_glsl_ext(ext_op: u32) -> bool {
    matches!(
        ext_op,
        1..=6 | 8..=10 | 13 | 14 | 27..=32 | 37..=46 | 50 | 58 | 59 | 62 | 66..=68 | 73 | 79..=81
    )
}

pub(in crate::emitter::tiled_dof_slim) fn is_atomic_op(op: u32) -> bool {
    (Op::AtomicLoad as u32..=Op::AtomicXor as u32).contains(&op) || matches!(op, 225 | 226)
}

/// Returns `Some(result_id)` for instructions whose result ID is defined here.
pub(in crate::emitter::tiled_dof_slim) fn def_id(iw: &[u32]) -> Option<u32> {
    let op = inst_op(iw);
    if iw.len() < 2 {
        return None;
    }
    if op == OP_LABEL {
        return Some(iw[1]);
    }
    let idx = victory_spirv::opt::defined_id_index(op as u16)??;
    iw.get(1 + idx).copied()
}

/// Returns `true` when `iw` is safe to remove if its result ID has zero uses.
pub(in crate::emitter::tiled_dof_slim) fn is_dce_removable(iw: &[u32], glsl_id: u32, const_int: &HashMap<u32, (u32, u64)>) -> bool {
    let op = inst_op(iw);
    if matches!(
        op,
        OP_VARIABLE
            | OP_LABEL
            | OP_FUNCTION
            | OP_FUNCTION_PARAMETER
            | OP_FUNCTION_END
            | OP_FUNCTION_CALL
            | OP_STORE
            | OP_COPY_MEMORY
            | OP_COPY_MEMORY_SIZED
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_IMAGE_WRITE
            | OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_LOOP_MERGE
            | OP_SELECTION_MERGE
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_KILL
            | OP_UNREACHABLE
            | OP_DEMOTE_TO_HELPER
            | OP_TERMINATE_INVOCATION
    ) || is_atomic_op(op)
    {
        return false;
    }
    if op == OP_LOAD {
        return !iw.get(4).is_some_and(|&fl| (fl & 1) != 0);
    }
    if op == OP_EXT_INST {
        return iw.len() >= 5 && iw[3] == glsl_id && is_pure_glsl_ext(iw[4]);
    }
    if matches!(op, OP_GROUP_BALLOT | OP_GROUP_SHUFFLE | OP_GROUP_SHUFFLE_XOR) {
        return iw.len() >= 4 && const_int.get(&iw[3]).is_some_and(|&(_, v)| v == SCOPE_SUBGROUP as u64);
    }
    if op == OP_GROUP_IADD {
        return iw.len() >= 5 && const_int.get(&iw[3]).is_some_and(|&(_, v)| v == SCOPE_SUBGROUP as u64);
    }
    let idx = victory_spirv::opt::defined_id_index(op as u16);
    matches!(idx, Some(Some(1))) && !matches!(op, 330..=365 | 4418..=4435)
}
