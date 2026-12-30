//! Shared O(N) SPIR-V block, instruction, and remapping helpers for
//! [`super::skinning_slim`] (`VICTORY_SKINNING_SLIM=1`).

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_FUNCTION_END, OP_LABEL, OP_SELECTION_MERGE,
    OP_SWITCH,
};

pub(super) use super::dom::{ModMeta, common_dom, compute_idom, dominates};

pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_RETURN: u32 = Op::Return as u32;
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
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_GROUP_BCAST_FIRST: u32 = Op::GroupNonUniformBroadcastFirst as u32;
pub(super) const OP_GROUP_BALLOT: u32 = Op::GroupNonUniformBallot as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_NOT: u32 = Op::Not as u32;
pub(super) const OP_BITFIELD_UEXTRACT: u32 = Op::BitFieldUExtract as u32;
pub(super) const OP_SHIFT_LEFT: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHIFT_RIGHT: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQ: u32 = Op::INotEqual as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_UGT: u32 = Op::UGreaterThan as u32;
pub(super) const OP_ULE: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_ULT: u32 = Op::ULessThan as u32;
pub(super) const OP_UGT_EQ: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;

pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;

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
    if op == OP_BITFIELD_UEXTRACT {
        if args.len() >= 5 {
            f(args[2]);
            f(args[3]);
            f(args[4]);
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
    if op == OP_BRANCH_CONDITIONAL {
        for &id in args.iter().take(3) {
            f(id);
        }
        return;
    }
    let skip = if op == OP_VARIABLE {
        3
    } else if inst_def(inst).is_some() {
        2
    } else {
        0
    };
    if op == OP_VARIABLE {
        if args.len() > 3 {
            f(args[3]);
        }
        return;
    }
    for &id in args.iter().skip(skip) {
        f(id);
    }
}

/// Remaps value operand IDs (leaves result type, result ID, literals, and phi labels intact).
pub(super) fn remap_inst(inst: &mut [u32], map: &HashMap<u32, u32>) {
    if map.is_empty() {
        return;
    }
    let op = inst_op(inst);
    let r = |slot: &mut u32| {
        if let Some(&n) = map.get(slot) {
            *slot = n;
        }
    };
    match op {
        OP_PHI => {
            for pair in inst[3..].as_chunks_mut::<2>().0 {
                r(&mut pair[0]);
            }
        }
        OP_COMPOSITE_EXTRACT => {
            if inst.len() >= 4 {
                r(&mut inst[3]);
            }
        }
        OP_EXT_INST => {
            if inst.len() >= 5 {
                for s in &mut inst[5..] {
                    r(s);
                }
            }
        }
        OP_LOAD => {
            if inst.len() >= 4 {
                r(&mut inst[3]);
            }
        }
        OP_STORE => {
            if inst.len() >= 3 {
                r(&mut inst[1]);
                r(&mut inst[2]);
            }
        }
        OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_BRANCH => {}
        OP_BRANCH_CONDITIONAL | OP_SWITCH => {
            if inst.len() >= 2 {
                r(&mut inst[1]);
            }
        }
        OP_VARIABLE => {
            if inst.len() >= 5 {
                r(&mut inst[4]);
            }
        }
        _ => {
            let skip = if inst_def(inst).is_some() { 3 } else { 1 };
            for s in inst.iter_mut().skip(skip) {
                r(s);
            }
        }
    }
}

/// Remaps CFG target / merge / phi predecessor labels in `inst`.
pub(super) fn remap_labels(inst: &mut [u32], map: &HashMap<u32, u32>) {
    if map.is_empty() {
        return;
    }
    let op = inst_op(inst);
    let r = |slot: &mut u32| {
        if let Some(&n) = map.get(slot) {
            *slot = n;
        }
    };
    match op {
        OP_BRANCH if inst.len() >= 2 => r(&mut inst[1]),
        OP_BRANCH_CONDITIONAL if inst.len() >= 4 => {
            r(&mut inst[2]);
            r(&mut inst[3]);
        }
        OP_SELECTION_MERGE if inst.len() >= 2 => r(&mut inst[1]),
        OP_LOOP_MERGE if inst.len() >= 3 => {
            r(&mut inst[1]);
            r(&mut inst[2]);
        }
        OP_SWITCH if inst.len() >= 3 => {
            r(&mut inst[2]);
            for pair in inst[3..].as_chunks_mut::<2>().0 {
                r(&mut pair[1]);
            }
        }
        OP_PHI => {
            for pair in inst[3..].as_chunks_mut::<2>().0 {
                r(&mut pair[1]);
            }
        }
        _ => {}
    }
}

#[inline]
pub(super) fn term_succs(term: &[u32]) -> Vec<u32> {
    match inst_op(term) {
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
    }
}

/// Resolves transitive chains in a replacement map in-place.
pub(super) fn flatten_remap(map: &mut HashMap<u32, u32>) {
    let keys: Vec<u32> = map.keys().copied().collect();
    for k in keys {
        let mut cur = map[&k];
        let mut hops = 0;
        while let Some(&next) = map.get(&cur) {
            if next == cur || hops > 64 {
                break;
            }
            cur = next;
            hops += 1;
        }
        map.insert(k, cur);
    }
}

/// One SPIR-V function decomposed into header (`OpFunction` + params) and basic blocks.
pub(super) struct FnBlocks {
    pub(super) prefix: Vec<Vec<u32>>,
    pub(super) blocks: Vec<(u32, Vec<Vec<u32>>)>,
}

impl FnBlocks {
    pub(super) fn split(words: &[u32], fn_insts: &[Inst]) -> Option<Self> {
        let mut prefix = Vec::new();
        let mut blocks: Vec<(u32, Vec<Vec<u32>>)> = Vec::new();
        let mut in_body = false;
        for i in fn_insts {
            let iw = words[i.at..i.at + i.len].to_vec();
            if i.op == OP_LABEL {
                in_body = true;
                blocks.push((iw[1], Vec::new()));
            } else if i.op == OP_FUNCTION_END {
                break;
            } else if !in_body {
                prefix.push(iw);
            } else if let Some((_, body)) = blocks.last_mut() {
                body.push(iw);
            }
        }
        if prefix.is_empty() || blocks.is_empty() {
            return None;
        }
        Some(Self { prefix, blocks })
    }

    #[inline]
    pub(super) fn fn_id(&self) -> u32 {
        self.prefix[0][2]
    }

    /// Removes unreachable basic blocks and strips dead incoming edges from surviving `OpPhi`s.
    pub(super) fn prune_unreachable(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let n = self.blocks.len();
        let l2i: HashMap<u32, usize> =
            self.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
        let mut reach = vec![false; n];
        let mut q = VecDeque::new();
        reach[0] = true;
        q.push_back(0usize);
        while let Some(u) = q.pop_front() {
            let Some(term) = self.blocks[u].1.last() else { continue };
            for s in term_succs(term) {
                if let Some(&si) = l2i.get(&s)
                    && !reach[si]
                {
                    reach[si] = true;
                    q.push_back(si);
                }
            }
        }
        // Also keep any label referenced as an `OpSelectionMerge` or `OpLoopMerge`
        // target of a reachable block (e.g. `OpUnreachable` structured merge blocks).
        let mut keep = reach.clone();
        for i in 0..n {
            if !reach[i] {
                continue;
            }
            for inst in &self.blocks[i].1 {
                let op = inst_op(inst);
                if (op == OP_SELECTION_MERGE || op == OP_LOOP_MERGE) && inst.len() >= 2 {
                    if let Some(&mi) = l2i.get(&inst[1]) {
                        keep[mi] = true;
                    }
                    if op == OP_LOOP_MERGE
                        && inst.len() >= 3
                        && let Some(&ci) = l2i.get(&inst[2])
                    {
                        keep[ci] = true;
                    }
                }
            }
        }
        let removed = keep.iter().filter(|&&r| !r).count();
        if removed == 0 {
            return 0;
        }
        let live_lbls: HashSet<u32> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|&(i, _)| reach[i])
            .map(|(_, (l, _))| *l)
            .collect();
        let mut kept = Vec::with_capacity(n - removed);
        for (i, mut blk) in std::mem::take(&mut self.blocks).into_iter().enumerate() {
            if keep[i] {
                if !reach[i] {
                    blk.1.clear();
                    blk.1.push(enc(OP_UNREACHABLE, &[]));
                }
                kept.push(blk);
            }
        }
        self.blocks = kept;
        let mut phi_fix: HashMap<u32, u32> = HashMap::default();
        for (_, body) in &mut self.blocks {
            for inst in body.iter_mut() {
                if inst_op(inst) != OP_PHI || inst.len() < 5 {
                    continue;
                }
                let ty = inst[1];
                let id = inst[2];
                let mut pairs = Vec::with_capacity((inst.len() - 3) / 2);
                for p in inst[3..].as_chunks::<2>().0 {
                    if live_lbls.contains(&p[1]) {
                        pairs.push((p[0], p[1]));
                    }
                }
                if pairs.len() == 1 {
                    phi_fix.insert(id, pairs[0].0);
                    inst.clear();
                } else if pairs.len() * 2 + 3 != inst.len() {
                    let mut ops = Vec::with_capacity(2 + pairs.len() * 2);
                    ops.push(ty);
                    ops.push(id);
                    for (v, l) in pairs {
                        ops.push(v);
                        ops.push(l);
                    }
                    *inst = enc(OP_PHI, &ops);
                }
            }
            body.retain(|i| !i.is_empty());
        }
        if !phi_fix.is_empty() {
            flatten_remap(&mut phi_fix);
            for (_, body) in &mut self.blocks {
                for inst in body {
                    remap_inst(inst, &phi_fix);
                }
            }
        }
        removed
    }

    pub(super) fn into_words(self) -> Vec<u32> {
        let mut out = Vec::new();
        for p in self.prefix {
            out.extend_from_slice(&p);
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
}

/// Mark-and-sweep DCE that also eliminates dead `OpPhi` cycles (e.g. unused
/// loop induction variables such as `41fa1c8d`'s duplicate `%1982/%1987/%1992`).
pub(super) fn dead_cycle_dce(fb: &mut FnBlocks) -> usize {
    let is_removable = |inst: &[u32]| -> bool {
        let op = inst_op(inst);
        if op == OP_PHI {
            return true;
        }
        matches!(
            op,
            OP_IADD
                | OP_ISUB
                | OP_IMUL
                | OP_BITWISE_AND
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_NOT
                | OP_BITFIELD_UEXTRACT
                | OP_SHIFT_LEFT
                | OP_SHIFT_RIGHT
                | OP_UCONVERT
                | OP_BITCAST
                | OP_IEQUAL
                | OP_INOT_EQ
                | OP_UGT
                | OP_UGT_EQ
                | OP_ULT
                | OP_ULE
                | OP_LOGICAL_AND
                | OP_LOGICAL_OR
                | OP_LOGICAL_NOT
                | OP_SELECT
                | OP_COMPOSITE_EXTRACT
                | OP_COMPOSITE_CONSTRUCT
                | OP_FNEGATE
                | OP_CONVERT_UTOPTR
                | OP_ACCESS_CHAIN
                | OP_EXT_INST
        )
    };
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    let mut work: Vec<u32> = Vec::new();
    let mut live: HashSet<(usize, usize)> = HashSet::default();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for (ii, inst) in body.iter().enumerate() {
            if let Some(d) = inst_def(inst) {
                def_loc.insert(d, (bi, ii));
            }
            if !is_removable(inst) {
                live.insert((bi, ii));
                inst_ref_ids(inst, |id| work.push(id));
            }
        }
    }
    while let Some(id) = work.pop() {
        if let Some(&loc) = def_loc.get(&id)
            && live.insert(loc)
        {
            inst_ref_ids(&fb.blocks[loc.0].1[loc.1], |dep| work.push(dep));
        }
    }
    let mut removed = 0usize;
    for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
        let mut keep = Vec::with_capacity(body.len());
        for (ii, inst) in std::mem::take(body).into_iter().enumerate() {
            if live.contains(&(bi, ii)) {
                keep.push(inst);
            } else {
                removed += 1;
            }
        }
        *body = keep;
    }
    removed
}
