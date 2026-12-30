//! Opcode descriptors and ID-operand walkers for the SPIR-V optimizer.
//!
//! Every opcode that can appear inside `Section::Function` is classified here
//! with its exact result-ID layout, purity, and which operand positions hold
//! SPIR-V IDs versus literal constants. An unrecognized opcode returns `None`
//! so [`super::optimize`] bails out safely rather than mis-rewriting a literal.

use crate::enums::memory_access;
use crate::ops::Op;

/// Compact index entry for one instruction inside `Section::Function`.
#[derive(Clone, Copy)]
pub(super) struct Inst {
    /// Start word offset inside `Section::Function`.
    pub offset: u32,
    /// Total instruction word count (including the header word).
    pub words: u16,
    /// SPIR-V opcode.
    pub op: u16,
}

impl Inst {
    #[inline]
    pub fn ops(self, buf: &[u32]) -> &[u32] {
        let start = self.offset as usize + 1;
        let end = self.offset as usize + self.words as usize;
        &buf[start..end]
    }

    #[inline]
    pub fn ops_mut(self, buf: &mut [u32]) -> &mut [u32] {
        let start = self.offset as usize + 1;
        let end = self.offset as usize + self.words as usize;
        &mut buf[start..end]
    }
}

/// How an instruction's operands reference SPIR-V IDs versus literal words.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OperandKind {
    /// No ID operands.
    NoIds,
    /// Every operand word from `start` onward is an ID.
    AllIdsFrom(usize),
    /// Only operand indices `start..end` are IDs; later words are literals.
    IdRange(usize, usize),
    /// `[res_ty, res_id, exec_id, lit, val_id]` (`OpGroupNonUniform*`).
    GroupOpWithLit,
    /// `[res_ty, res_id, set_id, inst_lit, arg_ids...]` (`OpExtInst`).
    ExtInst,
    /// `[res_ty, res_id, ptr_id, (mem_access_lit, ...)]` (`OpLoad`).
    Load,
    /// `[ptr_id, obj_id, (mem_access_lit, ...)]` (`OpStore`).
    Store,
    /// `[target_id, src_id, (size_id)?, (mem_access_lit, ...)]` (`OpCopyMemory*`).
    CopyMemory(usize),
    /// `[..., img_id, coord_id, ..., (img_ops_lit, extra_ids...)]`.
    ImageWithMask(usize, usize),
    /// `OpSwitch`: `[sel_id, default_id, (lit(1|2 words), label_id)*]`.
    Switch,
    /// `OpFunction`: `[res_ty, res_id, control_lit, fn_ty_id]`.
    Function,
    /// `OpVariable`: `[res_ty, res_id, storage_class_lit, (init_id)?]`.
    Variable,
}

/// Static shape of one function-body instruction.
#[derive(Clone, Copy)]
pub(super) struct OpInfo {
    /// Whether `ops[0]` is result type and `ops[1]` is result ID.
    pub has_res_ty_and_id: bool,
    /// Pure value instruction unconditionally eligible for DCE when unused.
    pub pure: bool,
    /// Operand ID layout.
    pub operands: OperandKind,
}

impl OpInfo {
    const fn res(pure: bool, operands: OperandKind) -> Self {
        Self {
            has_res_ty_and_id: true,
            pure,
            operands,
        }
    }

    const fn void(operands: OperandKind) -> Self {
        Self {
            has_res_ty_and_id: false,
            pure: false,
            operands,
        }
    }
}

const LUT_LEN: usize = 384;

const OP_INFO_LUT: [Option<OpInfo>; LUT_LEN] = {
    let mut table = [None; LUT_LEN];
    let mut i = 0u16;
    while i < LUT_LEN as u16 {
        table[i as usize] = op_info_compute(i);
        i += 1;
    }
    table
};

/// Returns descriptor for every opcode that may appear in `Section::Function`,
/// or `None` for an unknown opcode (causing the optimizer to bail out safely).
#[inline]
pub(super) fn op_info(op: u16) -> Option<OpInfo> {
    if (op as usize) < LUT_LEN {
        OP_INFO_LUT[op as usize]
    } else {
        op_info_compute(op)
    }
}

const fn op_info_compute(op: u16) -> Option<OpInfo> {
    use OperandKind::*;
    let x = op as u32;
    Some(match x {
        _ if x == Op::Nop as u32
            || x == Op::FunctionEnd as u32
            || x == Op::EmitVertex as u32
            || x == Op::EndPrimitive as u32
            || x == Op::Kill as u32
            || x == Op::BeginInvocationInterlockEXT as u32
            || x == Op::EndInvocationInterlockEXT as u32
            || x == Op::Return as u32
            || x == Op::Unreachable as u32
            || x == Op::Label as u32 =>
        {
            OpInfo::void(NoIds)
        }
        _ if x == Op::Function as u32 => OpInfo::res(false, Function),
        _ if x == Op::FunctionParameter as u32 => OpInfo::res(false, NoIds),
        _ if x == Op::Variable as u32 => OpInfo::res(false, Variable),
        _ if x == Op::FunctionCall as u32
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
            || (x >= Op::AtomicIIncrement as u32 && x <= Op::AtomicXor as u32)
            || x == Op::GroupNonUniformElect as u32
            || x == Op::GroupNonUniformBroadcastFirst as u32
            || x == Op::GroupNonUniformBallot as u32
            || x == Op::GroupNonUniformShuffle as u32
            || x == Op::GroupNonUniformShuffleXor as u32
            || x == Op::GroupNonUniformQuadBroadcast as u32
            || x == Op::GroupNonUniformQuadSwap as u32 =>
        {
            OpInfo::res(false, AllIdsFrom(2))
        }
        _ if x == Op::GroupNonUniformBallotBitCount as u32
            || (x >= Op::GroupNonUniformIAdd as u32 && x <= Op::GroupNonUniformBitwiseXor as u32) =>
        {
            OpInfo::res(false, GroupOpWithLit)
        }
        _ if x == Op::Load as u32 => OpInfo::res(false, Load),
        _ if x == Op::Store as u32 => OpInfo::void(Store),
        _ if x == Op::CopyMemory as u32 => OpInfo::void(CopyMemory(2)),
        _ if x == Op::CopyMemorySized as u32 => OpInfo::void(CopyMemory(3)),
        _ if x == Op::ImageSampleImplicitLod as u32
            || x == Op::ImageSampleExplicitLod as u32
            || x == Op::ImageSampleProjImplicitLod as u32
            || x == Op::ImageFetch as u32
            || x == Op::ImageRead as u32 =>
        {
            OpInfo::res(false, ImageWithMask(2, 4))
        }
        _ if x == Op::ImageSampleDrefImplicitLod as u32
            || x == Op::ImageSampleDrefExplicitLod as u32
            || x == Op::ImageGather as u32 =>
        {
            OpInfo::res(false, ImageWithMask(2, 5))
        }
        _ if x == Op::ImageWrite as u32 => OpInfo::void(ImageWithMask(0, 3)),
        _ if x == Op::ControlBarrier as u32
            || x == Op::MemoryBarrier as u32
            || x == Op::AtomicStore as u32
            || x == Op::RayQueryInitializeKHR as u32
            || x == Op::RayQueryTerminateKHR as u32
            || x == Op::RayQueryGenerateIntersectionKHR as u32
            || x == Op::RayQueryConfirmIntersectionKHR as u32
            || x == Op::SetMeshOutputsEXT as u32
            || x == Op::Branch as u32
            || x == Op::ReturnValue as u32 =>
        {
            OpInfo::void(AllIdsFrom(0))
        }
        _ if x == Op::LoopMerge as u32 => OpInfo::void(IdRange(0, 2)),
        _ if x == Op::SelectionMerge as u32
            || x == Op::LifetimeStart as u32
            || x == Op::LifetimeStop as u32
            || x == Op::Line as u32 =>
        {
            OpInfo::void(IdRange(0, 1))
        }
        _ if x == Op::BranchConditional as u32 => OpInfo::void(IdRange(0, 3)),
        _ if x == Op::Switch as u32 => OpInfo::void(Switch),
        _ if x == Op::ExtInst as u32 => OpInfo::res(false, ExtInst),
        _ if x == Op::CompositeExtract as u32 || x == Op::ArrayLength as u32 => {
            OpInfo::res(true, IdRange(2, 3))
        }
        _ if x == Op::VectorShuffle as u32 || x == Op::CompositeInsert as u32 => {
            OpInfo::res(true, IdRange(2, 4))
        }
        _ if x == Op::AccessChain as u32
            || x == Op::InBoundsAccessChain as u32
            || x == Op::UntypedAccessChainKHR as u32
            || x == Op::VectorExtractDynamic as u32
            || x == Op::VectorInsertDynamic as u32
            || x == Op::CompositeConstruct as u32
            || x == Op::CopyObject as u32
            || x == Op::Transpose as u32
            || x == Op::Phi as u32
            || (x >= Op::ConvertFToU as u32 && x <= Op::BitCount as u32)
            || (x >= Op::DPdx as u32 && x <= Op::FwidthCoarse as u32) =>
        {
            OpInfo::res(true, AllIdsFrom(2))
        }
        _ => return None,
    })
}

/// Visits every operand index (within `ops`) holding an ID reference, skipping
/// result type/id and all literal words.
pub(super) fn for_each_id_pos(
    info: OpInfo,
    ops: &[u32],
    res_type: &[u32],
    int_width: &[u16],
    mut f: impl FnMut(usize),
) {
    use OperandKind::*;
    match info.operands {
        NoIds => {}
        AllIdsFrom(start) => (start..ops.len()).for_each(f),
        IdRange(start, end) => (start..end.min(ops.len())).for_each(f),
        Function | Variable => {
            if ops.len() > 3 {
                f(3);
            }
        }
        GroupOpWithLit | ExtInst => {
            if ops.len() > 2 {
                f(2);
            }
            (4..ops.len()).for_each(f);
        }
        Load => {
            if ops.len() > 2 {
                f(2);
            }
            visit_memory_access_ids(ops, 3, &mut f);
        }
        Store => {
            if ops.len() > 1 {
                f(0);
                f(1);
            }
            visit_memory_access_ids(ops, 2, &mut f);
        }
        CopyMemory(mask_at) => {
            (0..mask_at.min(ops.len())).for_each(&mut f);
            if let Some(next) = visit_memory_access_ids(ops, mask_at, &mut f) {
                visit_memory_access_ids(ops, next, &mut f);
            }
        }
        ImageWithMask(first_id, mask_at) => {
            (first_id..mask_at.min(ops.len())).for_each(&mut f);
            ((mask_at + 1)..ops.len()).for_each(f);
        }
        Switch => {
            if ops.len() >= 2 {
                f(0);
                f(1);
                let sel_ty = res_type.get(ops[0] as usize).copied().unwrap_or(0);
                let width = int_width.get(sel_ty as usize).copied().unwrap_or(32);
                let lit_words = if width > 32 { 2 } else { 1 };
                let mut at = 2 + lit_words;
                while at < ops.len() {
                    f(at);
                    at += lit_words + 1;
                }
            }
        }
    }
}

/// Rewrites every ID operand in `ops` in place through `rewrite`.
pub(super) fn rewrite_id_operands(
    info: OpInfo,
    ops: &mut [u32],
    res_type: &[u32],
    int_width: &[u16],
    mut rewrite: impl FnMut(u32) -> u32,
) {
    use OperandKind::*;
    let mut apply = |slot: &mut u32| {
        *slot = rewrite(*slot);
    };
    match info.operands {
        NoIds => {}
        AllIdsFrom(start) => {
            for slot in ops.iter_mut().skip(start) {
                apply(slot);
            }
        }
        IdRange(start, end) => {
            let hi = end.min(ops.len());
            for slot in &mut ops[start.min(hi)..hi] {
                apply(slot);
            }
        }
        Function | Variable => {
            if let Some(slot) = ops.get_mut(3) {
                apply(slot);
            }
        }
        GroupOpWithLit | ExtInst => {
            if let Some(slot) = ops.get_mut(2) {
                apply(slot);
            }
            for slot in ops.iter_mut().skip(4) {
                apply(slot);
            }
        }
        Load => {
            if let Some(slot) = ops.get_mut(2) {
                apply(slot);
            }
            let mut ids = [0usize; 2];
            let mut n = 0;
            visit_memory_access_ids(ops, 3, &mut |idx| {
                ids[n] = idx;
                n += 1;
            });
            for &idx in &ids[..n] {
                apply(&mut ops[idx]);
            }
        }
        Store => {
            if ops.len() > 1 {
                apply(&mut ops[0]);
                apply(&mut ops[1]);
            }
            let mut ids = [0usize; 2];
            let mut n = 0;
            visit_memory_access_ids(ops, 2, &mut |idx| {
                ids[n] = idx;
                n += 1;
            });
            for &idx in &ids[..n] {
                apply(&mut ops[idx]);
            }
        }
        CopyMemory(mask_at) => {
            let hi = mask_at.min(ops.len());
            for slot in &mut ops[..hi] {
                apply(slot);
            }
            let mut ids = [0usize; 4];
            let mut n = 0;
            if let Some(next) = visit_memory_access_ids(ops, mask_at, &mut |idx| {
                ids[n] = idx;
                n += 1;
            }) {
                visit_memory_access_ids(ops, next, &mut |idx| {
                    ids[n] = idx;
                    n += 1;
                });
            }
            for &idx in &ids[..n] {
                apply(&mut ops[idx]);
            }
        }
        ImageWithMask(first_id, mask_at) => {
            let hi = mask_at.min(ops.len());
            for slot in &mut ops[first_id.min(hi)..hi] {
                apply(slot);
            }
            for slot in ops.iter_mut().skip(mask_at + 1) {
                apply(slot);
            }
        }
        Switch => {
            if ops.len() >= 2 {
                let sel_ty = res_type.get(ops[0] as usize).copied().unwrap_or(0);
                let width = int_width.get(sel_ty as usize).copied().unwrap_or(32);
                let lit_words = if width > 32 { 2 } else { 1 };
                apply(&mut ops[0]);
                apply(&mut ops[1]);
                let mut at = 2 + lit_words;
                while at < ops.len() {
                    apply(&mut ops[at]);
                    at += lit_words + 1;
                }
            }
        }
    }
}

/// Visits any Scope IDs carried by a SPIR-V `MemoryAccess` mask at `mask_at`,
/// returning the index immediately after this memory-access operand group.
pub(super) fn visit_memory_access_ids(
    ops: &[u32],
    mask_at: usize,
    f: &mut impl FnMut(usize),
) -> Option<usize> {
    let &mask = ops.get(mask_at)?;
    let mut at = mask_at + 1;
    if mask & memory_access::ALIGNED != 0 {
        at += 1; // literal alignment
    }
    if mask & memory_access::MAKE_TEXEL_AVAILABLE != 0 {
        if at < ops.len() {
            f(at);
        }
        at += 1;
    }
    if mask & memory_access::MAKE_TEXEL_VISIBLE != 0 {
        if at < ops.len() {
            f(at);
        }
        at += 1;
    }
    Some(at)
}

const OP_KIND_LUT_LEN: usize = 6144;

/// Static `OperandKind` encoding table matching `victory_blood::spirv_opt_v12::OPK_*`.
pub(super) fn op_kind_lut() -> &'static [u8; OP_KIND_LUT_LEN] {
    use victory_blood::spirv_opt_v12 as v12;
    static LUT: std::sync::LazyLock<Box<[u8; OP_KIND_LUT_LEN]>> = std::sync::LazyLock::new(|| {
        let mut t = Box::new([v12::OPK_SPECIAL; OP_KIND_LUT_LEN]);
        for (op, slot) in t.iter_mut().enumerate() {
            let Some(info) = op_info(op as u16) else { continue };
            *slot = match info.operands {
                OperandKind::NoIds => v12::OPK_NO_IDS,
                OperandKind::AllIdsFrom(0) => v12::OPK_ALL_FROM_0,
                OperandKind::AllIdsFrom(2) => v12::OPK_ALL_FROM_2,
                OperandKind::IdRange(0, 1) => v12::OPK_RANGE_0_1,
                OperandKind::IdRange(0, 2) => v12::OPK_RANGE_0_2,
                OperandKind::IdRange(0, 3) => v12::OPK_RANGE_0_3,
                OperandKind::IdRange(2, 3) => v12::OPK_RANGE_2_3,
                OperandKind::IdRange(2, 4) => v12::OPK_RANGE_2_4,
                OperandKind::GroupOpWithLit | OperandKind::ExtInst => v12::OPK_GROUP_OR_EXT,
                OperandKind::Function | OperandKind::Variable => v12::OPK_FN_OR_VAR,
                OperandKind::Load => v12::OPK_LOAD,
                OperandKind::Store => v12::OPK_STORE,
                OperandKind::ImageWithMask(2, 4) => v12::OPK_IMG_2_4,
                OperandKind::ImageWithMask(2, 5) => v12::OPK_IMG_2_5,
                OperandKind::ImageWithMask(0, 3) => v12::OPK_IMG_0_3,
                _ => v12::OPK_SPECIAL,
            };
        }
        t
    });
    &LUT
}

/// Shared SoA view of `Section::Function` instructions for `spirv_opt_v12` AVX2 kernels.
pub(super) struct InstSoa {
    pub off: Vec<u32>,
    pub words: Vec<u16>,
    pub op: Vec<u16>,
}

impl InstSoa {
    pub(super) fn from_insts(insts: &[Inst]) -> Option<Self> {
        if insts.len() < 256 || !victory_blood::spirv_opt_v12::enabled() {
            return None;
        }
        let mut off = Vec::with_capacity(insts.len());
        let mut words = Vec::with_capacity(insts.len());
        let mut op = Vec::with_capacity(insts.len());
        for &inst in insts {
            off.push(inst.offset);
            words.push(inst.words);
            op.push(inst.op);
        }
        Some(Self { off, words, op })
    }
}

/// `v12::alias_flatten` + `v12::id_remap_insts` fast path; returns `false` to fall back to Rust.
#[allow(clippy::too_many_arguments)]
pub(super) fn remap_surviving_v12(
    meta: &super::Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    soa: Option<&InstSoa>,
    dead: &[bool],
    alias: &mut [u32],
    func_buf: &mut [u32],
    resolve: fn(&mut [u32], u32) -> u32,
) -> bool {
    let Some(s) = soa else { return false };
    let _ = victory_blood::spirv_opt_v12::alias_flatten(alias);
    // SAFETY: `bool` has size 1, align 1, and only bit patterns 0/1.
    let dead_u8 = unsafe { std::slice::from_raw_parts(dead.as_ptr().cast::<u8>(), dead.len()) };
    let mut special = vec![0u32; (insts.len() / 16).max(64)];
    let Some(n_sp) = victory_blood::spirv_opt_v12::id_remap_insts(
        func_buf, &s.off, &s.words, &s.op, op_kind_lut(), dead_u8, alias, &mut special,
    ) else {
        return false;
    };
    for &idx in &special[..n_sp] {
        let i = idx as usize;
        let ops = insts[i].ops_mut(func_buf);
        rewrite_id_operands(infos[i], ops, &meta.res_type, &meta.int_width, |cur| {
            if (cur as usize) < meta.bound && alias[cur as usize] != 0 {
                resolve(alias, cur)
            } else {
                cur
            }
        });
    }
    true
}

/// `v12::dce_seed_zero` fast path (eliminates intermediate `zeros` buffer); `false` falls back.
#[allow(clippy::too_many_arguments)]
pub(super) fn seed_zero_dce_v12(
    meta: &super::Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    func_buf: &[u32],
    dead: &[bool],
    use_count: &[u32],
    def_inst: &[u32],
    worklist: &mut Vec<usize>,
) -> bool {
    if meta.bound < 256 || !victory_blood::spirv_opt_v12::enabled() {
        return false;
    }
    // SAFETY: `bool` has size 1, align 1, and only bit patterns 0/1.
    let dead_u8 = unsafe { std::slice::from_raw_parts(dead.as_ptr().cast::<u8>(), dead.len()) };
    let pure_flag: Vec<u8> = insts.iter().zip(infos)
        .map(|(&inst, &info)| u8::from(meta.is_pure_inst(inst, info, func_buf))).collect();
    let mut out = vec![0u32; insts.len().min(meta.bound)];
    let Some(n) = victory_blood::spirv_opt_v12::dce_seed_zero(
        use_count, def_inst, dead_u8, &pure_flag, &mut out,
    ) else {
        return false;
    };
    worklist.extend(out[..n].iter().map(|&d| d as usize));
    true
}

/// `v12::count_fn_blocks` fast path; returns `false` to fall back to Rust.
pub(super) fn count_fn_blocks_v12(
    func_buf: &[u32],
    soa: Option<&InstSoa>,
    fn_blocks: &mut [u32],
) -> bool {
    let Some(s) = soa else { return false };
    victory_blood::spirv_opt_v12::count_fn_blocks(func_buf, &s.off, &s.op, fn_blocks).is_some()
}
