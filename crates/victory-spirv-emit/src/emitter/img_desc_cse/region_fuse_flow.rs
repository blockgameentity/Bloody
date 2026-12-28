//! CFG/region analysis, effect classification, trivial-edge merging, and word
//! serialization helpers for [`super::region_fuse`].

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_EXT_INST, OP_LABEL, OP_LOOP_MERGE,
    OP_SELECTION_MERGE, OP_SWITCH, ops_of, rewrite_values,
};

pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_SAMPLED_IMAGE: u32 = Op::SampledImage as u32;
pub(super) const OP_IMAGE: u32 = Op::Image as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = Op::ImageSampleImplicitLod as u32;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u32 = Op::ImageSampleDrefImplicitLod as u32;

const TITLE_MEM: u32 = u32::MAX;
const IMAGE_MEM: u32 = u32::MAX - 1;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    None,
    Read(u32),
    Write(u32),
    Fixed,
}

pub(super) fn commute(a: Effect, b: Effect) -> bool {
    match (a, b) {
        (Effect::None, _) | (_, Effect::None) | (Effect::Read(_), Effect::Read(_)) => true,
        (Effect::Fixed, _) | (_, Effect::Fixed) => false,
        (Effect::Read(x) | Effect::Write(x), Effect::Read(y) | Effect::Write(y)) => x != y,
    }
}

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) insts: Vec<Inst>,
    pub(super) dead: bool,
}

pub(super) struct Region {
    pub(super) entry: Option<usize>,
    pub(super) exit: usize,
    pub(super) blocks: Vec<usize>,
}

pub(super) struct Selection {
    pub(super) cond: u32,
    pub(super) arms: [Region; 2],
    pub(super) merge: usize,
}

pub(super) struct FnState<'a> {
    pub(super) w: &'a mut Vec<u32>,
    pub(super) blocks: Vec<Block>,
    pub(super) at: HashMap<u32, usize>,
    pub(super) preds: HashMap<u32, Vec<usize>>,
    pub(super) named: HashMap<u32, u32>,
    pub(super) glsl: u32,
    pub(super) classes: &'a HashMap<u32, u32>,
    pub(super) pointers: &'a HashMap<u32, (u32, Option<u32>)>,
    pub(super) gone: HashMap<u32, u32>,
    pub(super) failed: bool,
}

impl<'a> FnState<'a> {
    pub(super) fn read(
        w: &'a mut Vec<u32>,
        insts: &[Inst],
        glsl: u32,
        classes: &'a HashMap<u32, u32>,
        pointers: &'a HashMap<u32, (u32, Option<u32>)>,
    ) -> Self {
        let mut blocks: Vec<Block> = Vec::new();
        for &i in insts {
            if i.op == OP_LABEL {
                blocks.push(Block { label: ops_of(w, i)[0], insts: Vec::new(), dead: false });
            } else if let Some(b) = blocks.last_mut() {
                b.insts.push(i);
            }
        }
        let at = blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
        let (mut preds, mut named): (HashMap<u32, Vec<usize>>, HashMap<u32, u32>) = Default::default();
        for (k, b) in blocks.iter().enumerate() {
            for &i in &b.insts {
                let o = ops_of(w, i);
                match i.op {
                    OP_BRANCH => preds.entry(o[0]).or_default().push(k),
                    OP_BRANCH_CONDITIONAL => {
                        for &t in &o[1..3] {
                            preds.entry(t).or_default().push(k);
                        }
                    }
                    OP_SWITCH => {
                        for &t in &o[1..] {
                            preds.entry(t).or_default().push(k);
                        }
                    }
                    OP_SELECTION_MERGE => *named.entry(o[0]).or_default() += 1,
                    OP_LOOP_MERGE => {
                        *named.entry(o[0]).or_default() += 1;
                        *named.entry(o[1]).or_default() += 1;
                    }
                    _ => {}
                }
            }
        }
        Self { w, blocks, at, preds, named, glsl, classes, pointers, gone: HashMap::new(), failed: false }
    }

    pub(super) fn ops(&self, i: Inst) -> &[u32] {
        ops_of(self.w, i)
    }

    pub(super) fn resolve(&self, mut id: u32) -> u32 {
        while let Some(&n) = self.gone.get(&id) {
            id = n;
        }
        id
    }

    pub(super) fn term_targets(&self, b: usize) -> Vec<u32> {
        let Some(&end) = self.blocks[b].insts.last() else { return Vec::new() };
        let o = self.ops(end);
        match end.op {
            OP_BRANCH => vec![o[0]],
            OP_BRANCH_CONDITIONAL => o[1..3].to_vec(),
            OP_SWITCH => o[1..].to_vec(),
            _ => Vec::new(),
        }
    }

    pub(super) fn trace_region(&self, h: usize, entry_lbl: u32, merge_lbl: u32) -> Option<Region> {
        if entry_lbl == merge_lbl {
            return Some(Region { entry: None, exit: h, blocks: Vec::new() });
        }
        let entry = *self.at.get(&entry_lbl)?;
        if self.blocks[entry].dead || self.preds.get(&entry_lbl)?[..] != [h] || self.named.contains_key(&entry_lbl) {
            return None;
        }
        let mut seen = HashSet::from([entry]);
        let mut blocks = Vec::new();
        let mut stack = vec![entry];
        let mut exit: Option<usize> = None;
        while let Some(b) = stack.pop() {
            if self.blocks[b].dead || b == h {
                return None;
            }
            for &i in &self.blocks[b].insts {
                if i.op == OP_LOOP_MERGE
                    || matches!(
                        i.op,
                        x if x == Op::Return as u32
                            || x == Op::ReturnValue as u32
                            || x == Op::Kill as u32
                            || x == 4416 // OpTerminateInvocation
                            || x == 5380 // OpDemoteToHelperInvocation
                            || x == Op::Unreachable as u32
                    )
                {
                    return None;
                }
            }
            blocks.push(b);
            let Some(&end) = self.blocks[b].insts.last() else { return None };
            if end.op == OP_BRANCH && self.ops(end)[0] == merge_lbl {
                if exit.replace(b).is_some() {
                    return None;
                }
                continue;
            }
            for t in self.term_targets(b) {
                if t == merge_lbl {
                    return None;
                }
                let next = *self.at.get(&t)?;
                if next == h {
                    return None;
                }
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        let in_region: HashSet<usize> = blocks.iter().copied().collect();
        for &b in &blocks {
            if b == entry {
                continue;
            }
            let Some(ps) = self.preds.get(&self.blocks[b].label) else { return None };
            if ps.iter().any(|p| !in_region.contains(p)) {
                return None;
            }
        }
        Some(Region { entry: Some(entry), exit: exit?, blocks })
    }

    pub(super) fn selection(&self, h: usize) -> Option<Selection> {
        if self.blocks[h].dead {
            return None;
        }
        let [.., merge_inst, br_inst] = self.blocks[h].insts[..] else { return None };
        if merge_inst.op != OP_SELECTION_MERGE || br_inst.op != OP_BRANCH_CONDITIONAL {
            return None;
        }
        let (m_lbl, bo) = (self.ops(merge_inst)[0], self.ops(br_inst));
        let (cond, targets) = (self.resolve(bo[0]), [bo[1], bo[2]]);
        if targets[0] == targets[1] || self.named.get(&m_lbl) != Some(&1) || self.preds.get(&m_lbl)?.len() != 2 {
            return None;
        }
        let r0 = self.trace_region(h, targets[0], m_lbl)?;
        let r1 = self.trace_region(h, targets[1], m_lbl)?;
        let merge = *self.at.get(&m_lbl)?;
        if self.blocks[merge].dead || merge == h {
            return None;
        }
        let s0: HashSet<usize> = r0.blocks.iter().copied().collect();
        if r1.blocks.iter().any(|b| s0.contains(b)) {
            return None;
        }
        let ps = self.preds.get(&m_lbl)?;
        if !(ps.contains(&r0.exit) && ps.contains(&r1.exit) && r0.exit != r1.exit) {
            return None;
        }
        Some(Selection { cond, arms: [r0, r1], merge })
    }

    pub(super) fn effect(&self, i: Inst) -> Effect {
        let o = self.ops(i);
        match i.op {
            OP_LOAD if o.get(3).is_none_or(|&m| m & !2 == 0) => match self.memory(o[2]) {
                Some(None) => Effect::None,
                Some(Some(m)) => Effect::Read(m),
                None => Effect::Fixed,
            },
            OP_STORE if o.get(2).is_none_or(|&m| m & !2 == 0) => match self.memory(o[0]) {
                Some(Some(m)) => Effect::Write(m),
                _ => Effect::Fixed,
            },
            OP_EXT_INST if o.len() >= 4 && o[2] == self.glsl && !matches!(o[3], 35 | 51 | 76..=78) => Effect::None,
            88 | 90 | 92 | 94 | 95..=97 | OP_IMAGE_SAMPLE_IMPLICIT_LOD | OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD => {
                Effect::Read(IMAGE_MEM)
            }
            OP_PHI | 1 | 103 | 104 | 106 | 107 | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_SAMPLED_IMAGE | OP_IMAGE => Effect::None,
            77..=84 | 109..=117 | 120 | 124 | 126..=205 => Effect::None,
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SELECTION_MERGE | OP_SWITCH => Effect::None,
            _ => Effect::Fixed,
        }
    }

    fn memory(&self, mut pointer: u32) -> Option<Option<u32>> {
        for _ in 0..16 {
            let (ty, base) = *self.pointers.get(&pointer)?;
            if let Some(base) = base {
                pointer = base;
                continue;
            }
            let class = *self.classes.get(&ty)?;
            let is = |c: StorageClass| class == c as u32;
            return if is(StorageClass::UniformConstant) || is(StorageClass::Input) || is(StorageClass::PushConstant) {
                Some(None)
            } else if is(StorageClass::PhysicalStorageBuffer) {
                Some(Some(TITLE_MEM))
            } else if is(StorageClass::Function) || is(StorageClass::Private) || is(StorageClass::Output) {
                Some(Some(pointer))
            } else {
                None
            };
        }
        None
    }

    /// Merges `b -> next` when `b` ends in a plain `OpBranch next`, `next` has
    /// `b` as sole predecessor, is not a merge/continue target, and has no phis.
    pub(super) fn merge_trivials(&mut self) {
        for b in 0..self.blocks.len() {
            if self.blocks[b].dead {
                continue;
            }
            loop {
                let Some(&end) = self.blocks[b].insts.last() else { break };
                if end.op != OP_BRANCH {
                    break;
                }
                if self.blocks[b].insts.len() >= 2
                    && matches!(self.blocks[b].insts[self.blocks[b].insts.len() - 2].op, OP_LOOP_MERGE | OP_SELECTION_MERGE)
                {
                    break;
                }
                let next_lbl = self.ops(end)[0];
                let Some(&next) = self.at.get(&next_lbl) else { break };
                if next == b
                    || self.blocks[next].dead
                    || self.named.contains_key(&next_lbl)
                    || self.preds.get(&next_lbl).is_none_or(|ps| ps[..] != [b])
                    || self.blocks[next].insts.first().is_some_and(|i| i.op == OP_PHI)
                {
                    break;
                }
                let b_lbl = self.blocks[b].label;
                let moved = std::mem::take(&mut self.blocks[next].insts);
                self.blocks[next].dead = true;
                self.blocks[b].insts.pop();
                self.blocks[b].insts.extend(moved);
                for t in self.term_targets(b) {
                    if let Some(ps) = self.preds.get_mut(&t) {
                        for p in ps {
                            if *p == next {
                                *p = b;
                            }
                        }
                    }
                    if let Some(&succ) = self.at.get(&t) {
                        let sphis: Vec<Inst> = self.blocks[succ].insts.iter().take_while(|i| i.op == OP_PHI).copied().collect();
                        for phi in sphis {
                            for p in (phi.at + 4..phi.at + phi.len).step_by(2) {
                                if self.w[p] == next_lbl {
                                    self.w[p] = b_lbl;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn write(self, out: &mut Vec<u32>) -> Option<Vec<u32>> {
        if self.failed {
            return None;
        }
        let mut lost: Vec<u32> = self.gone.keys().copied().collect();
        for b in &self.blocks {
            if b.dead {
                lost.push(b.label);
                continue;
            }
            out.extend([2 << 16 | OP_LABEL, b.label]);
            for &i in &b.insts {
                let at = out.len();
                out.extend_from_slice(&self.w[i.at..i.at + i.len]);
                let ops = &mut out[at + 1..];
                if !rewrite_values(i.op, ops, |id| self.resolve(id)) && ops.iter().any(|id| self.gone.contains_key(id)) {
                    return None;
                }
            }
        }
        Some(lost)
    }
}
