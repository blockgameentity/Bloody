//! Opcode helpers, operand substitution, and purity/range predicates for
//! `VICTORY_PROBES_SLIM=1`.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::OP_EXT_INST;
use super::ir::{
    FnCfg, GLSL_CEIL, GLSL_EXP2, GLSL_FABS, GLSL_FLOOR, GLSL_FMAX, GLSL_FMIN, GLSL_FRACT,
    GLSL_INVERSE_SQRT, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SMAX, GLSL_SMIN, GLSL_SQRT,
    GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN, GLSL_UNPACK_HALF_2X16, ModInfo, OP_ACCESS_CHAIN,
    OP_COMPOSITE_CONSTRUCT, OP_CONVERT_U_TO_PTR, OP_FUNCTION_CALL, OP_IMAGE_FETCH, OP_IMAGE_WRITE,
    OP_LOAD, OP_PHI, OP_RETURN_VALUE, OP_STORE,
};

use super::super::guard_spv::{OP_BRANCH_CONDITIONAL, OP_SWITCH};

/// Replaces all non-definition value-operand uses in `words` according to `subst`.
pub(super) fn subst_uses(words: &mut [u32], subst: &HashMap<u32, u32>) -> bool {
    if subst.is_empty() || words.len() <= 1 {
        return false;
    }
    let op = words[0] & 0xFFFF;
    let mut changed = false;
    let mut rep = |slot: &mut u32| {
        if let Some(&r) = subst.get(slot) {
            *slot = r;
            changed = true;
        }
    };
    match op {
        OP_PHI => {
            let mut k = 3;
            while k < words.len() {
                rep(&mut words[k]);
                k += 2;
            }
        }
        OP_STORE => {
            let end = words.len().min(3);
            for slot in &mut words[1..end] {
                rep(slot);
            }
        }
        OP_LOAD => {
            if words.len() >= 4 {
                rep(&mut words[3]);
            }
        }
        OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN_VALUE => {
            if words.len() >= 2 {
                rep(&mut words[1]);
            }
        }
        OP_EXT_INST => {
            for slot in &mut words[5..] {
                rep(slot);
            }
        }
        OP_CONVERT_U_TO_PTR | OP_ACCESS_CHAIN | OP_COMPOSITE_CONSTRUCT => {
            for slot in &mut words[3..] {
                rep(slot);
            }
        }
        OP_FUNCTION_CALL => {
            for slot in &mut words[4..] {
                rep(slot);
            }
        }
        OP_IMAGE_WRITE => {
            let end = words.len().min(4);
            for slot in &mut words[1..end] {
                rep(slot);
            }
            if words.len() > 5 {
                for slot in &mut words[5..] {
                    rep(slot);
                }
            }
        }
        OP_IMAGE_FETCH => {
            let end = words.len().min(5);
            for slot in &mut words[3..end] {
                rep(slot);
            }
            if words.len() > 6 {
                for slot in &mut words[6..] {
                    rep(slot);
                }
            }
        }
        79 | 82 => {
            // OpVectorShuffle / OpCompositeInsert: two value IDs at 3..5, then literal indices.
            let end = words.len().min(5);
            for slot in &mut words[3..end] {
                rep(slot);
            }
        }
        87..=94 | 97 | 98 => {
            // OpImageSample* / OpImageGather / OpImageDrefGather / OpImageRead:
            // mask literal sits at word 6 for Dref/Gather (89, 90, 93, 94, 97) else word 5.
            let mask_pos = if matches!(op, 89 | 90 | 93 | 94 | 97) { 6 } else { 5 };
            let end = words.len().min(mask_pos);
            for slot in &mut words[3..end] {
                rep(slot);
            }
            if words.len() > mask_pos + 1 {
                for slot in &mut words[mask_pos + 1..] {
                    rep(slot);
                }
            }
        }
        228 => {
            // OpAtomicStore: ptr, scope, semantics, value (all IDs at 1..).
            for slot in &mut words[1..] {
                rep(slot);
            }
        }
        227 | 229..=242 | 6035..=6037 => {
            // Result-producing OpAtomic* (including EXT float atomics): all operands at 3.. are IDs.
            for slot in &mut words[3..] {
                rep(slot);
            }
        }
        349..=364 => {
            // OpGroupNonUniform* reductions/scans: scope at 3, literal GroupOperation at 4, value at 5..
            if words.len() >= 4 {
                rep(&mut words[3]);
            }
            if words.len() > 5 {
                for slot in &mut words[5..] {
                    rep(slot);
                }
            }
        }
        66 | 86 => {
            // OpInBoundsAccessChain / OpSampledImage
            for slot in &mut words[3..] {
                rep(slot);
            }
        }
        _ if op == Op::CompositeExtract as u32 => {
            if words.len() >= 4 {
                rep(&mut words[3]);
            }
        }
        _ if is_std_value_op(op) => {
            for slot in &mut words[3..] {
                rep(slot);
            }
        }
        _ if op == Op::Branch as u32
            || op == Op::SelectionMerge as u32
            || op == Op::LoopMerge as u32
            || op == Op::Label as u32
            || op == Op::Function as u32
            || op == Op::FunctionParameter as u32
            || op == Op::FunctionEnd as u32
            || op == Op::Variable as u32 => {}
        _ => {
            // Cover remaining SPIR-V value/image/query ops (e.g. OpImage, OpImageQuerySizeLod,
            // OpImageQueryLevels, OpImageTexelPointer, OpVectorExtractDynamic, OpBitCount, etc.)
            // via the canonical opcode table so substituted IDs are never left dangling.
            super::super::compute_opt::rewrite_value_uses(op as u16, &mut words[1..], |id| {
                if let Some(&r) = subst.get(&id) {
                    changed = true;
                    r
                } else {
                    id
                }
            });
        }
    }
    changed
}

fn is_std_value_op(op: u32) -> bool {
    op == Op::CopyObject as u32
        || op == Op::Bitcast as u32
        || op == Op::UConvert as u32
        || op == Op::SConvert as u32
        || op == Op::ConvertUToF as u32
        || op == Op::ConvertSToF as u32
        || op == Op::ConvertFToU as u32
        || op == Op::ConvertFToS as u32
        || op == Op::FNegate as u32
        || op == Op::SNegate as u32
        || op == Op::Not as u32
        || op == Op::LogicalNot as u32
        || op == Op::IAdd as u32
        || op == Op::ISub as u32
        || op == Op::IMul as u32
        || op == Op::UDiv as u32
        || op == Op::UMod as u32
        || op == Op::SDiv as u32
        || op == Op::FAdd as u32
        || op == Op::FSub as u32
        || op == Op::FMul as u32
        || op == Op::FDiv as u32
        || op == Op::BitwiseAnd as u32
        || op == Op::BitwiseOr as u32
        || op == Op::BitwiseXor as u32
        || op == Op::ShiftLeftLogical as u32
        || op == Op::ShiftRightLogical as u32
        || op == Op::ShiftRightArithmetic as u32
        || op == Op::BitFieldUExtract as u32
        || op == Op::BitFieldSExtract as u32
        || op == Op::IEqual as u32
        || op == Op::INotEqual as u32
        || op == Op::ULessThan as u32
        || op == Op::ULessThanEqual as u32
        || op == Op::UGreaterThan as u32
        || op == Op::UGreaterThanEqual as u32
        || op == Op::SLessThan as u32
        || op == Op::SLessThanEqual as u32
        || op == Op::SGreaterThan as u32
        || op == Op::SGreaterThanEqual as u32
        || op == Op::FOrdEqual as u32
        || op == Op::FOrdNotEqual as u32
        || op == Op::FOrdLessThan as u32
        || op == Op::FOrdLessThanEqual as u32
        || op == Op::FOrdGreaterThan as u32
        || op == Op::FOrdGreaterThanEqual as u32
        || op == Op::FUnordEqual as u32
        || op == Op::FUnordNotEqual as u32
        || op == Op::FUnordLessThan as u32
        || op == Op::FUnordLessThanEqual as u32
        || op == Op::FUnordGreaterThan as u32
        || op == Op::FUnordGreaterThanEqual as u32
        || op == Op::LogicalAnd as u32
        || op == Op::LogicalOr as u32
        || op == Op::LogicalEqual as u32
        || op == Op::LogicalNotEqual as u32
        || op == Op::Select as u32
        || op == Op::UMulExtended as u32
        || op == Op::SMulExtended as u32
        || op == Op::GroupNonUniformBallot as u32
        || op == Op::GroupNonUniformBroadcastFirst as u32
        || op == Op::GroupNonUniformQuadBroadcast as u32
        || op == Op::GroupNonUniformShuffle as u32
}

/// Visits every value operand ID of `words` (conservative: used for escape checks).
pub(super) fn visit_uses(words: &[u32], mut f: impl FnMut(u32)) {
    if words.len() > 1 {
        super::super::compute_opt::visit_value_uses((words[0] & 0xFFFF) as u16, &words[1..], &mut f);
    }
}

/// Rewrites `old -> new` across all value uses in every instruction of a function body.
pub(super) fn apply_subst_to_fn(cfg: &mut FnCfg, subst: &HashMap<u32, u32>) -> bool {
    if subst.is_empty() {
        return false;
    }
    let flat: HashMap<u32, u32> = subst
        .keys()
        .map(|&k| {
            let mut cur = k;
            let mut steps = 0;
            while let Some(&next) = subst.get(&cur) {
                if next == cur || steps > 64 {
                    break;
                }
                cur = next;
                steps += 1;
            }
            (k, cur)
        })
        .filter(|&(k, v)| k != v)
        .collect();
    if flat.is_empty() {
        return false;
    }
    let mut changed = false;
    for blk in &mut cfg.blocks {
        for inst in &mut blk.insts {
            changed |= subst_uses(inst, &flat);
        }
    }
    changed
}

/// Returns true for pure value-producing opcodes safe for GVN and DCE.
pub(super) fn is_pure_gvn_op(op: u32, glsl_ext: u32, words: &[u32]) -> bool {
    if op == OP_EXT_INST {
        return words.len() >= 5
            && words[3] == glsl_ext
            && matches!(
                words[4],
                GLSL_FABS
                    | GLSL_FLOOR
                    | GLSL_CEIL
                    | GLSL_TRUNC
                    | GLSL_ROUND_EVEN
                    | GLSL_SQRT
                    | GLSL_INVERSE_SQRT
                    | GLSL_EXP2
                    | GLSL_FRACT
                    | GLSL_FMIN
                    | GLSL_FMAX
                    | GLSL_NMIN
                    | GLSL_NMAX
                    | GLSL_UMIN
                    | GLSL_UMAX
                    | GLSL_SMIN
                    | GLSL_SMAX
                    | GLSL_UNPACK_HALF_2X16
            );
    }
    op == Op::Bitcast as u32
        || op == Op::UConvert as u32
        || op == Op::SConvert as u32
        || op == Op::FNegate as u32
        || op == Op::Not as u32
        || op == Op::LogicalNot as u32
        || op == Op::IAdd as u32
        || op == Op::ISub as u32
        || op == Op::IMul as u32
        || op == Op::BitwiseAnd as u32
        || op == Op::BitwiseOr as u32
        || op == Op::BitwiseXor as u32
        || op == Op::ShiftLeftLogical as u32
        || op == Op::ShiftRightLogical as u32
        || op == Op::ShiftRightArithmetic as u32
        || op == Op::BitFieldUExtract as u32
        || op == Op::BitFieldSExtract as u32
        || op == Op::IEqual as u32
        || op == Op::INotEqual as u32
        || op == Op::ULessThan as u32
        || op == Op::ULessThanEqual as u32
        || op == Op::UGreaterThan as u32
        || op == Op::UGreaterThanEqual as u32
        || op == Op::SLessThan as u32
        || op == Op::SLessThanEqual as u32
        || op == Op::SGreaterThan as u32
        || op == Op::SGreaterThanEqual as u32
        || op == Op::FOrdEqual as u32
        || op == Op::FOrdNotEqual as u32
        || op == Op::FOrdLessThan as u32
        || op == Op::FOrdLessThanEqual as u32
        || op == Op::FOrdGreaterThan as u32
        || op == Op::FOrdGreaterThanEqual as u32
        || op == Op::LogicalAnd as u32
        || op == Op::LogicalOr as u32
        || op == Op::Select as u32
        || op == Op::CompositeExtract as u32
        || op == Op::CompositeConstruct as u32
}

pub(super) fn is_non_neg_int_producer(
    op: u32,
    words: &[u32],
    info: &ModInfo,
    known: &HashSet<u32>,
) -> bool {
    if op == OP_EXT_INST && words.len() >= 7 && words[3] == info.glsl_ext {
        let (a, b) = (words[5], words[6]);
        return match words[4] {
            GLSL_SMAX => {
                info.const_u32.get(&a).is_some_and(|&c| (c as i32) >= 0)
                    || info.const_u32.get(&b).is_some_and(|&c| (c as i32) >= 0)
                    || (known.contains(&a) && known.contains(&b))
            }
            GLSL_UMIN => {
                info.const_u32.get(&a).is_some_and(|&c| c <= 0x7FFF_FFFF)
                    || info.const_u32.get(&b).is_some_and(|&c| c <= 0x7FFF_FFFF)
                    || (known.contains(&a) && known.contains(&b))
            }
            _ => false,
        };
    }
    if op == Op::BitwiseAnd as u32 && words.len() == 5 {
        return info.const_u32.get(&words[3]).is_some_and(|&c| c <= 0x7FFF_FFFF)
            || info.const_u32.get(&words[4]).is_some_and(|&c| c <= 0x7FFF_FFFF)
            || known.contains(&words[3])
            || known.contains(&words[4]);
    }
    if op == Op::ShiftRightLogical as u32 && words.len() == 5 {
        return info.const_u32.get(&words[4]).is_some_and(|&c| (1..32).contains(&c));
    }
    if op == Op::BitFieldUExtract as u32 && words.len() == 6 {
        return info.const_u32.get(&words[5]).is_some_and(|&c| c < 32);
    }
    op == Op::Select as u32
        && words.len() == 6
        && known.contains(&words[4])
        && known.contains(&words[5])
}

pub(super) fn is_non_neg_float_producer(
    op: u32,
    words: &[u32],
    info: &ModInfo,
    non_neg_f: &HashSet<u32>,
) -> bool {
    if op == OP_EXT_INST && words.len() >= 6 && words[3] == info.glsl_ext {
        return matches!(
            words[4],
            GLSL_FABS | GLSL_SQRT | GLSL_INVERSE_SQRT | GLSL_EXP2 | GLSL_FRACT
        ) || (matches!(words[4], GLSL_NMAX | GLSL_FMAX)
            && words.len() >= 7
            && (is_non_neg_f32_const(info, words[5])
                || is_non_neg_f32_const(info, words[6])
                || (non_neg_f.contains(&words[5]) && non_neg_f.contains(&words[6]))))
            || (matches!(words[4], GLSL_NMIN | GLSL_FMIN)
                && words.len() >= 7
                && (non_neg_f.contains(&words[5]) && non_neg_f.contains(&words[6])));
    }
    op == Op::Select as u32
        && words.len() == 6
        && non_neg_f.contains(&words[4])
        && non_neg_f.contains(&words[5])
}

fn is_non_neg_f32_const(info: &ModInfo, id: u32) -> bool {
    info.const_f32
        .get(&id)
        .is_some_and(|&bits| (bits & 0x8000_0000) == 0 && (bits & 0x7F80_0000) != 0x7F80_0000)
}
