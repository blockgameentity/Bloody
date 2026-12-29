//! Opcode classification & value-use descriptor tables for the zero-trap AVX2
//! Blood v7 kernels (`spirv_opt_v7.blood`).

use std::sync::LazyLock;

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_spv::{OP_EXT_INST, is_id_annotation};
use super::late_gvn::{is_commutative_exact, is_cse_eligible};

pub(super) const CLS_VALID: u8 = 0x01;
pub(super) const CLS_DEF0: u8 = 0x02;
pub(super) const CLS_DEF1: u8 = 0x04;
pub(super) const CLS_CSE: u8 = 0x08;
pub(super) const CLS_COMM: u8 = 0x10;
pub(super) const CLS_PTR_GUARD: u8 = 0x20;
pub(super) const CLS_LICM_GUARD: u8 = 0x40;
pub(super) const CLS_ID_ANN: u8 = 0x80;

const UM_NONE: u32 = 0;
const UM_ALL_FROM: u32 = 1;
const UM_RANGE: u32 = 2;
const UM_SKIP_ONE: u32 = 3;
const UM_FUNC_VAR: u32 = 4;
const UM_PHI: u32 = 5;
const UM_SWITCH: u32 = 6;
const UM_LOAD_STORE: u32 = 7;
const UF_STORE: u32 = 0x0800;
const UF_COMPLEX: u32 = 0x1000;

const fn enc_use(mode: u32, st: u32, en: u32) -> u32 {
    (mode << 8) | ((en & 0xf) << 4) | (st & 0xf)
}

pub(super) static OP_CLASS: LazyLock<Box<[u8; 65536]>> = LazyLock::new(|| {
    let mut t = Box::new([0u8; 65536]);
    for (op_u, slot) in t.iter_mut().enumerate() {
        let op = op_u as u32;
        let mut c = match defined_id_index(op_u as u16) {
            Some(Some(0)) => CLS_VALID | CLS_DEF0,
            Some(Some(1)) => CLS_VALID | CLS_DEF1,
            Some(_) => CLS_VALID,
            None => 0,
        };
        if op != OP_EXT_INST && op != Op::UMulExtended as u32 && is_cse_eligible(op, &[], 0) {
            c |= CLS_CSE;
        }
        if op != Op::UMulExtended as u32 && is_commutative_exact(op) {
            c |= CLS_COMM;
        }
        if is_ptr_guard_base(op) {
            c |= CLS_PTR_GUARD;
        }
        if is_licm_guard_base(op) {
            c |= CLS_LICM_GUARD;
        }
        if is_id_annotation(op) {
            c |= CLS_ID_ANN;
        }
        *slot = c;
    }
    t
});

fn is_ptr_guard_base(op: u32) -> bool {
    op == Op::IAdd as u32
        || op == Op::ISub as u32
        || op == Op::IMul as u32
        || op == Op::BitwiseAnd as u32
        || op == Op::BitwiseOr as u32
        || op == Op::BitwiseXor as u32
        || op == Op::ShiftLeftLogical as u32
        || op == Op::ShiftRightLogical as u32
        || op == Op::ShiftRightArithmetic as u32
        || op == Op::UConvert as u32
        || op == Op::SConvert as u32
        || op == Op::Bitcast as u32
        || op == Op::ULessThan as u32
        || op == Op::ULessThanEqual as u32
        || op == Op::UGreaterThan as u32
        || op == Op::UGreaterThanEqual as u32
        || op == Op::SLessThan as u32
        || op == Op::SLessThanEqual as u32
        || op == Op::SGreaterThan as u32
        || op == Op::SGreaterThanEqual as u32
        || op == Op::IEqual as u32
        || op == Op::INotEqual as u32
        || op == Op::LogicalAnd as u32
        || op == Op::LogicalOr as u32
        || op == Op::LogicalNot as u32
}

fn is_licm_guard_base(op: u32) -> bool {
    op == Op::IAdd as u32
        || op == Op::ISub as u32
        || op == Op::BitwiseAnd as u32
        || op == Op::BitwiseOr as u32
        || op == Op::ULessThan as u32
        || op == Op::ULessThanEqual as u32
        || op == Op::UGreaterThan as u32
        || op == Op::UGreaterThanEqual as u32
        || op == Op::SLessThan as u32
        || op == Op::SLessThanEqual as u32
        || op == Op::SGreaterThan as u32
        || op == Op::SGreaterThanEqual as u32
        || op == Op::IEqual as u32
        || op == Op::INotEqual as u32
        || op == Op::LogicalAnd as u32
        || op == Op::LogicalOr as u32
        || op == Op::LogicalNot as u32
}

pub(super) static OP_USE_INFO: LazyLock<Box<[u32; 65536]>> = LazyLock::new(|| {
    let mut t = Box::new([UF_COMPLEX; 65536]);
    for (op_u, slot) in t.iter_mut().enumerate() {
        *slot = classify_use(op_u as u32);
    }
    t
});

fn classify_use(x: u32) -> u32 {
    if x == Op::Nop as u32
        || x == Op::FunctionEnd as u32
        || x == Op::EmitVertex as u32
        || x == Op::EndPrimitive as u32
        || x == Op::Kill as u32
        || x == Op::BeginInvocationInterlockEXT as u32
        || x == Op::EndInvocationInterlockEXT as u32
        || x == Op::Return as u32
        || x == Op::Unreachable as u32
        || x == Op::Label as u32
        || x == Op::FunctionParameter as u32
    {
        return enc_use(UM_NONE, 0, 0);
    }
    if x == Op::Function as u32 || x == Op::Variable as u32 {
        return enc_use(UM_FUNC_VAR, 0, 0);
    }
    if x == Op::Load as u32 {
        return enc_use(UM_LOAD_STORE, 0, 0);
    }
    if x == Op::Store as u32 {
        return enc_use(UM_LOAD_STORE, 0, 0) | UF_STORE;
    }
    if x == Op::Phi as u32 {
        return enc_use(UM_PHI, 0, 0);
    }
    if x == Op::Switch as u32 {
        return enc_use(UM_SWITCH, 0, 0);
    }
    if x == Op::ExtInst as u32
        || x == Op::GroupNonUniformBallotBitCount as u32
        || (Op::GroupNonUniformIAdd as u32..=Op::GroupNonUniformBitwiseXor as u32).contains(&x)
    {
        return enc_use(UM_SKIP_ONE, 2, 3);
    }
    if x == Op::ImageSampleImplicitLod as u32
        || x == Op::ImageSampleExplicitLod as u32
        || x == Op::ImageSampleProjImplicitLod as u32
        || x == Op::ImageFetch as u32
        || x == Op::ImageRead as u32
    {
        return enc_use(UM_SKIP_ONE, 2, 4);
    }
    if x == Op::ImageSampleDrefImplicitLod as u32
        || x == Op::ImageSampleDrefExplicitLod as u32
        || x == Op::ImageGather as u32
    {
        return enc_use(UM_SKIP_ONE, 2, 5);
    }
    if x == Op::ImageWrite as u32 {
        return enc_use(UM_SKIP_ONE, 0, 3);
    }
    if x == Op::ControlBarrier as u32
        || x == Op::MemoryBarrier as u32
        || x == Op::AtomicStore as u32
        || x == Op::RayQueryInitializeKHR as u32
        || x == Op::RayQueryTerminateKHR as u32
        || x == Op::RayQueryGenerateIntersectionKHR as u32
        || x == Op::RayQueryConfirmIntersectionKHR as u32
        || x == Op::SetMeshOutputsEXT as u32
        || x == Op::Branch as u32
        || x == Op::ReturnValue as u32
    {
        return enc_use(UM_ALL_FROM, 0, 0);
    }
    if x == Op::LoopMerge as u32 {
        return enc_use(UM_RANGE, 0, 2);
    }
    if x == Op::SelectionMerge as u32
        || x == Op::LifetimeStart as u32
        || x == Op::LifetimeStop as u32
        || x == Op::Line as u32
    {
        return enc_use(UM_RANGE, 0, 1);
    }
    if x == Op::BranchConditional as u32 {
        return enc_use(UM_RANGE, 0, 3);
    }
    if x == Op::CompositeExtract as u32 || x == Op::ArrayLength as u32 {
        return enc_use(UM_RANGE, 2, 3);
    }
    if x == Op::VectorShuffle as u32 || x == Op::CompositeInsert as u32 {
        return enc_use(UM_RANGE, 2, 4);
    }
    if is_all_from_2(x) {
        return enc_use(UM_ALL_FROM, 2, 0);
    }
    UF_COMPLEX
}

fn is_all_from_2(x: u32) -> bool {
    x == Op::FunctionCall as u32
        || x == Op::BufferPointerEXT as u32
        || x == Op::ConvertUToAccelerationStructureKHR as u32
        || x == Op::RayQueryProceedKHR as u32
        || x == Op::RayQueryGetIntersectionTypeKHR as u32
        || x == Op::RayQueryGetRayTMinKHR as u32
        || x == Op::RayQueryGetRayFlagsKHR as u32
        || x == Op::RayQueryGetIntersectionTKHR as u32
        || x == Op::RayQueryGetIntersectionInstanceCustomIndexKHR as u32
        || x == Op::RayQueryGetIntersectionInstanceIdKHR as u32
        || x == Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR as u32
        || x == Op::RayQueryGetIntersectionGeometryIndexKHR as u32
        || x == Op::RayQueryGetIntersectionPrimitiveIndexKHR as u32
        || x == Op::RayQueryGetIntersectionBarycentricsKHR as u32
        || x == Op::RayQueryGetIntersectionFrontFaceKHR as u32
        || x == Op::RayQueryGetIntersectionCandidateAABBOpaqueKHR as u32
        || x == Op::RayQueryGetWorldRayDirectionKHR as u32
        || x == Op::RayQueryGetWorldRayOriginKHR as u32
        || x == Op::RayQueryGetIntersectionTriangleVertexPositionsKHR as u32
        || x == Op::ImageTexelPointer as u32
        || x == Op::SampledImage as u32
        || x == Op::Image as u32
        || x == Op::ImageQuerySizeLod as u32
        || x == Op::ImageQuerySize as u32
        || x == Op::ImageQueryLod as u32
        || x == Op::ImageQueryLevels as u32
        || x == Op::ImageQuerySamples as u32
        || x == Op::AtomicLoad as u32
        || x == Op::AtomicExchange as u32
        || x == Op::AtomicCompareExchange as u32
        || (Op::AtomicIIncrement as u32..=Op::AtomicXor as u32).contains(&x)
        || x == Op::GroupNonUniformElect as u32
        || x == Op::GroupNonUniformBroadcastFirst as u32
        || x == Op::GroupNonUniformBallot as u32
        || x == Op::GroupNonUniformShuffle as u32
        || x == Op::GroupNonUniformShuffleXor as u32
        || x == Op::GroupNonUniformQuadBroadcast as u32
        || x == Op::GroupNonUniformQuadSwap as u32
        || x == Op::AccessChain as u32
        || x == Op::InBoundsAccessChain as u32
        || x == Op::UntypedAccessChainKHR as u32
        || x == Op::VectorExtractDynamic as u32
        || x == Op::VectorInsertDynamic as u32
        || x == Op::CompositeConstruct as u32
        || x == Op::CopyObject as u32
        || x == Op::Transpose as u32
        || (Op::ConvertFToU as u32..=Op::BitCount as u32).contains(&x)
        || (Op::DPdx as u32..=Op::FwidthCoarse as u32).contains(&x)
}
