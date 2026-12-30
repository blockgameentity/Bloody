//! Shared low-level SPIR-V block, instruction, and remapping helpers for
//! [`super::bvh_skin_slim`] (`VICTORY_BVH_SKIN_SLIM=1`).

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_FUNCTION_END, OP_LABEL, OP_SELECTION_MERGE, OP_SWITCH,
    Inst,
};

pub(super) use super::dom::{ModMeta, common_dom, compute_idom, dominates};

pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
pub(super) const OP_KILL: u32 = Op::Kill as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_CONVERT_UTOPTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_GROUP_BCAST_FIRST: u32 = Op::GroupNonUniformBroadcastFirst as u32;
pub(super) const OP_GROUP_BALLOT: u32 = Op::GroupNonUniformBallot as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQ: u32 = Op::INotEqual as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_UGT: u32 = Op::UGreaterThan as u32;
pub(super) const OP_ULE: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_ULT: u32 = Op::ULessThan as u32;
pub(super) const OP_UGT_EQ: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;

pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;

#[inline]
pub(super) fn enc(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(1 + operands.len());
    v.push(((1 + operands.len()) as u32) << 16 | (op & 0xffff));
    v.extend_from_slice(operands);
    v
}

#[inline]
pub(super) fn inst_op(inst: &[u32]) -> u32 {
    inst[0] & 0xffff
}

#[inline]
pub(super) fn inst_def(inst: &[u32]) -> Option<u32> {
    let op = (inst[0] & 0xffff) as u16;
    let idx = defined_id_index(op)??;
    inst.get(1 + idx).copied()
}

/// Visits every operand ID (excluding result type, result ID, and literal operands).
pub(super) fn inst_ref_ids(inst: &[u32], mut f: impl FnMut(u32)) {
    let op = inst_op(inst);
    let args = &inst[1..];
    if op == OP_PHI {
        for &id in args.iter().skip(2) {
            f(id);
        }
        return;
    }
    if op == OP_COMPOSITE_EXTRACT {
        if args.len() >= 3 {
            f(args[2]);
        }
        return;
    }
    if op == OP_EXT_INST {
        if args.len() >= 4 {
            f(args[2]);
            for &id in &args[4..] {
                f(id);
            }
        }
        return;
    }
    if op == OP_LOAD {
        if args.len() >= 3 {
            f(args[2]);
        }
        return;
    }
    if op == OP_STORE {
        if args.len() >= 2 {
            f(args[0]);
            f(args[1]);
        }
        return;
    }
    if op == Op::ImageWrite as u32 {
        for &id in args.iter().take(3) {
            f(id);
        }
        for &id in args.iter().skip(4) {
            f(id);
        }
        return;
    }
    if (op == Op::VectorShuffle as u32 || op == Op::CompositeInsert as u32) && args.len() >= 4 {
        f(args[2]);
        f(args[3]);
        return;
    }
    if (349..=364).contains(&op) && args.len() >= 5 {
        f(args[2]);
        for &id in &args[4..] {
            f(id);
        }
        return;
    }
    if (87..=98).contains(&op) {
        let mask_pos = if matches!(op, 89 | 90 | 93 | 94 | 96 | 97) { 5 } else { 4 };
        let end = args.len().min(mask_pos);
        for &id in &args[2..end] {
            f(id);
        }
        if mask_pos + 1 < args.len() {
            for &id in &args[mask_pos + 1..] {
                f(id);
            }
        }
        return;
    }
    if op == Op::AtomicStore as u32 {
        for &id in args {
            f(id);
        }
        return;
    }
    if matches!(op, 227 | 229..=242 | 6035..=6037) && args.len() >= 3 {
        for &id in &args[2..] {
            f(id);
        }
        return;
    }
    if op == OP_SELECTION_MERGE || op == OP_LOOP_MERGE {
        for &id in args.iter().take(args.len().saturating_sub(1)) {
            f(id);
        }
        return;
    }
    if op == OP_SWITCH {
        if args.len() >= 2 {
            f(args[0]);
            f(args[1]);
            for pair in args[2..].as_chunks::<2>().0 {
                f(pair[1]);
            }
        }
        return;
    }
    if let Some(didx) = defined_id_index(op as u16).flatten() {
        for (i, &id) in args.iter().enumerate() {
            if i != didx && !(didx == 1 && i == 0) {
                f(id);
            }
        }
    } else {
        for &id in args {
            f(id);
        }
    }
}

/// Replaces value IDs referenced by `inst` using `map`.
pub(super) fn remap_inst(inst: &mut [u32], map: &HashMap<u32, u32>) -> bool {
    if map.is_empty() {
        return false;
    }
    let op = inst_op(inst);
    let mut changed = false;
    let mut rep = |slot: &mut u32| {
        if let Some(&n) = map.get(slot)
            && n != *slot
        {
            *slot = n;
            changed = true;
        }
    };
    match op {
        OP_PHI => {
            for i in (3..inst.len()).step_by(2) {
                rep(&mut inst[i]);
            }
        }
        OP_COMPOSITE_EXTRACT => {
            if inst.len() > 3 {
                rep(&mut inst[3]);
            }
        }
        OP_EXT_INST => {
            for slot in inst.iter_mut().skip(5) {
                rep(slot);
            }
        }
        OP_LOAD => {
            if inst.len() > 3 {
                rep(&mut inst[3]);
            }
        }
        OP_STORE => {
            if inst.len() > 2 {
                rep(&mut inst[1]);
                rep(&mut inst[2]);
            }
        }
        99 => {
            // OpImageWrite: skip literal ImageOperands mask at inst[4].
            let end = inst.len().min(4);
            for slot in &mut inst[1..end] {
                rep(slot);
            }
            if inst.len() > 5 {
                for slot in &mut inst[5..] {
                    rep(slot);
                }
            }
        }
        79 | 82 => {
            // OpVectorShuffle / OpCompositeInsert: literal indices start at inst[5].
            if inst.len() >= 5 {
                rep(&mut inst[3]);
                rep(&mut inst[4]);
            }
        }
        349..=364 => {
            // OpGroupNonUniform* reductions/scans: inst[4] is literal GroupOperation.
            if inst.len() >= 6 {
                rep(&mut inst[3]);
                for slot in &mut inst[5..] {
                    rep(slot);
                }
            }
        }
        87..=98 => {
            let mask_pos = if matches!(op, 89 | 90 | 93 | 94 | 96 | 97) { 6 } else { 5 };
            let end = inst.len().min(mask_pos);
            for slot in &mut inst[3..end] {
                rep(slot);
            }
            if mask_pos + 1 < inst.len() {
                for slot in &mut inst[mask_pos + 1..] {
                    rep(slot);
                }
            }
        }
        228 => {
            for slot in &mut inst[1..] {
                rep(slot);
            }
        }
        227 | 229..=242 | 6035..=6037 => {
            if inst.len() >= 4 {
                for slot in &mut inst[3..] {
                    rep(slot);
                }
            }
        }
        OP_BRANCH_CONDITIONAL | OP_SWITCH => {
            if inst.len() > 1 {
                rep(&mut inst[1]);
            }
        }
        OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_BRANCH => {}
        _ => {
            let skip = defined_id_index(op as u16).flatten().map_or(0, |d| d + 1);
            for slot in inst.iter_mut().skip(1 + skip) {
                rep(slot);
            }
        }
    }
    changed
}

/// Rewrites label IDs inside terminators, merge instructions, and `OpPhi` predecessor slots.
pub(super) fn remap_labels(inst: &mut [u32], map: &HashMap<u32, u32>) {
    if map.is_empty() {
        return;
    }
    let rep = |slot: &mut u32| {
        if let Some(&n) = map.get(slot) {
            *slot = n;
        }
    };
    match inst_op(inst) {
        OP_BRANCH if inst.len() >= 2 => rep(&mut inst[1]),
        OP_BRANCH_CONDITIONAL if inst.len() >= 4 => {
            rep(&mut inst[2]);
            rep(&mut inst[3]);
        }
        OP_SELECTION_MERGE if inst.len() >= 2 => rep(&mut inst[1]),
        OP_LOOP_MERGE if inst.len() >= 3 => {
            rep(&mut inst[1]);
            rep(&mut inst[2]);
        }
        OP_SWITCH if inst.len() >= 3 => {
            rep(&mut inst[2]);
            for i in (4..inst.len()).step_by(2) {
                rep(&mut inst[i]);
            }
        }
        OP_PHI => {
            for i in (4..inst.len()).step_by(2) {
                rep(&mut inst[i]);
            }
        }
        _ => {}
    }
}

/// Returns successor labels of a terminator instruction.
pub(super) fn term_succs(term: &[u32]) -> Vec<u32> {
    match inst_op(term) {
        OP_BRANCH if term.len() >= 2 => vec![term[1]],
        OP_BRANCH_CONDITIONAL if term.len() >= 4 => {
            if term[2] == term[3] {
                vec![term[2]]
            } else {
                vec![term[2], term[3]]
            }
        }
        OP_SWITCH if term.len() >= 3 => {
            let mut v = vec![term[2]];
            for pair in term[3..].as_chunks::<2>().0 {
                if !v.contains(&pair[1]) {
                    v.push(pair[1]);
                }
            }
            v
        }
        _ => Vec::new(),
    }
}

pub(super) struct FnBlocks {
    pub(super) prefix: Vec<Vec<u32>>,
    pub(super) blocks: Vec<(u32, Vec<Vec<u32>>)>,
}

impl FnBlocks {
    pub(super) fn split(w: &[u32], slice: &[Inst]) -> Option<Self> {
        let mut prefix = Vec::new();
        let mut blocks: Vec<(u32, Vec<Vec<u32>>)> = Vec::new();
        let mut in_body = false;
        for &i in slice {
            let words = w[i.at..i.at + i.len].to_vec();
            if i.op == OP_LABEL {
                in_body = true;
                blocks.push((words[1], Vec::new()));
            } else if i.op == OP_FUNCTION_END {
                break;
            } else if in_body {
                blocks.last_mut()?.1.push(words);
            } else {
                prefix.push(words);
            }
        }
        Some(Self { prefix, blocks })
    }

    pub(super) fn into_words(self) -> Vec<u32> {
        let mut out = Vec::new();
        for inst in self.prefix {
            out.extend_from_slice(&inst);
        }
        for (lbl, body) in self.blocks {
            out.push((2u32 << 16) | OP_LABEL);
            out.push(lbl);
            for inst in body {
                out.extend_from_slice(&inst);
            }
        }
        out.push((1u32 << 16) | OP_FUNCTION_END);
        out
    }

    pub(super) fn fn_id(&self) -> u32 {
        self.prefix.first().and_then(|i| i.get(2).copied()).unwrap_or(0)
    }

    /// Removes unreachable blocks and trims stale `OpPhi` entries.
    pub(super) fn prune_unreachable(&mut self) -> bool {
        let n = self.blocks.len();
        if n == 0 {
            return false;
        }
        let l2i: HashMap<u32, usize> =
            self.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
        let mut reach = vec![false; n];
        let mut q = VecDeque::new();
        reach[0] = true;
        q.push_back(0);
        while let Some(u) = q.pop_front() {
            if let Some(term) = self.blocks[u].1.last() {
                for t in term_succs(term) {
                    if let Some(&v) = l2i.get(&t)
                        && !reach[v]
                    {
                        reach[v] = true;
                        q.push_back(v);
                    }
                }
            }
        }
        // Keep unreachable merge targets referenced by OpSelectionMerge/OpLoopMerge
        // of reachable blocks (SPIR-V requires those label IDs to stay defined).
        let mut keep = reach.clone();
        for (i, (_, body)) in self.blocks.iter().enumerate() {
            if !reach[i] {
                continue;
            }
            for inst in body {
                let op = inst_op(inst);
                if op == OP_SELECTION_MERGE && inst.len() >= 2
                    && let Some(&mi) = l2i.get(&inst[1])
                {
                    keep[mi] = true;
                } else if op == OP_LOOP_MERGE && inst.len() >= 3 {
                    if let Some(&mi) = l2i.get(&inst[1]) {
                        keep[mi] = true;
                    }
                    if let Some(&ci) = l2i.get(&inst[2]) {
                        keep[ci] = true;
                    }
                }
            }
        }
        if keep.iter().all(|&r| r) {
            return false;
        }
        let live_labels: HashSet<u32> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .map(|(_, (l, _))| *l)
            .collect();
        let mut kept = Vec::with_capacity(n);
        for (i, mut blk) in std::mem::take(&mut self.blocks).into_iter().enumerate() {
            if !keep[i] {
                continue;
            }
            for inst in &mut blk.1 {
                if inst_op(inst) == OP_PHI {
                    let mut clean = inst[..3].to_vec();
                    for pair in inst[3..].as_chunks::<2>().0 {
                        if live_labels.contains(&pair[1]) {
                            clean.push(pair[0]);
                            clean.push(pair[1]);
                        }
                    }
                    clean[0] = ((clean.len() as u32) << 16) | (clean[0] & 0xffff);
                    *inst = clean;
                }
            }
            kept.push(blk);
        }
        self.blocks = kept;
        true
    }
}

#[cfg(test)]
mod ir_operand_tests {
    use super::*;

    #[test]
    fn ref_and_remap_preserve_literals_and_cover_atomics() {
        let map = HashMap::from([(1u32, 101u32), (2u32, 102u32), (30u32, 300u32), (55u32, 550u32)]);
        let refs = |ins: &[u32]| {
            let mut out = Vec::new();
            inst_ref_ids(ins, |id| out.push(id));
            out
        };

        let mut shf = enc(Op::VectorShuffle as u32, &[10, 20, 30, 40, 1, 2]);
        assert_eq!(refs(&shf), vec![30, 40]);
        assert!(remap_inst(&mut shf, &map));
        assert_eq!(&shf[3..], &[300, 40, 1, 2]);

        let mut ci = enc(Op::CompositeInsert as u32, &[10, 20, 30, 40, 2]);
        assert_eq!(refs(&ci), vec![30, 40]);
        assert!(remap_inst(&mut ci, &map));
        assert_eq!(&ci[3..], &[300, 40, 2]);

        let mut iw = enc(Op::ImageWrite as u32, &[11, 22, 30, 2, 55]);
        assert_eq!(refs(&iw), vec![11, 22, 30, 55]);
        assert!(remap_inst(&mut iw, &map));
        assert_eq!(&iw[1..], &[11, 22, 300, 2, 550]);

        let mut sd = enc(Op::ImageSampleDrefExplicitLod as u32, &[10, 20, 30, 40, 50, 2, 55]);
        assert_eq!(refs(&sd), vec![30, 40, 50, 55]);
        assert!(remap_inst(&mut sd, &map));
        assert_eq!(&sd[3..], &[300, 40, 50, 2, 550]);

        let mut gn = enc(Op::GroupNonUniformIAdd as u32, &[10, 20, 30, 1, 55]);
        assert_eq!(refs(&gn), vec![30, 55]);
        assert!(remap_inst(&mut gn, &map));
        assert_eq!(&gn[3..], &[300, 1, 550]);

        let mut at = enc(Op::AtomicIAdd as u32, &[10, 20, 30, 2, 0, 55]);
        assert_eq!(refs(&at), vec![30, 2, 0, 55]);
        assert!(remap_inst(&mut at, &map));
        assert_eq!(&at[3..], &[300, 102, 0, 550]);

        let mut ast = enc(Op::AtomicStore as u32, &[30, 2, 0, 55]);
        assert_eq!(refs(&ast), vec![30, 2, 0, 55]);
        assert!(remap_inst(&mut ast, &map));
        assert_eq!(&ast[1..], &[300, 102, 0, 550]);

        let mut af = enc(6035, &[10, 20, 30, 2, 0, 55]);
        assert_eq!(refs(&af), vec![30, 2, 0, 55]);
        assert!(remap_inst(&mut af, &map));
        assert_eq!(&af[3..], &[300, 102, 0, 550]);
    }
}
