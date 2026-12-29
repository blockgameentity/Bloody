//! The blocks of one function for [`super`]: its selections, what each instruction does to memory, and the way back to words.

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_EXT_INST, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, ops_of,
    rewrite_values,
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
pub(super) const CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;

/// What an instruction does to memory, as far as its place among others matters.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Effect {
    None,
    Read(u32),
    Write(u32),
    /// Tied to its place: control, calls, atomics, barriers, subgroup operations, derivatives, and whatever is not listed.
    Fixed,
}

/// Memories that are no variable; ids start at 1, so these are free.
pub(super) const TITLE: u32 = u32::MAX;
pub(super) const IMAGES: u32 = u32::MAX - 1;

/// Whether `a` and `b` may change places.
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

/// One arm of a selection: its block, or the edge straight to the merge.
pub(super) type Arm = Option<usize>;

pub(super) struct Diamond {
    pub(super) cond: u32,
    pub(super) arms: [Arm; 2],
    pub(super) merge: usize,
}

pub(super) struct Function<'a> {
    pub(super) w: &'a mut Vec<u32>,
    pub(super) blocks: Vec<Block>,
    pub(super) at: HashMap<u32, usize>,
    pub(super) preds: HashMap<u32, Vec<usize>>,
    /// How often a label is named as a merge or continue target.
    pub(super) named: HashMap<u32, u32>,
    pub(super) glsl: u32,
    /// Storage class of every pointer type, and the type and base of every pointer made by a variable or access chain.
    pub(super) classes: &'a HashMap<u32, u32>,
    pub(super) pointers: &'a HashMap<u32, (u32, Option<u32>)>,
    pub(super) decorated: &'a HashSet<u32>,
    /// Results that went, by what stands for them.
    pub(super) gone: HashMap<u32, u32>,
    /// An operand could not be renamed: the module stays as it was.
    pub(super) failed: bool,
}

impl<'a> Function<'a> {
    pub(super) fn read(
        w: &'a mut Vec<u32>,
        insts: &[Inst],
        glsl: u32,
        classes: &'a HashMap<u32, u32>,
        pointers: &'a HashMap<u32, (u32, Option<u32>)>,
        decorated: &'a HashSet<u32>,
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
                        preds.entry(o[1]).or_default().push(k);
                        preds.entry(o[2]).or_default().push(k);
                    }
                    // The literals are one word or two: any word may be a label, so all count as one.
                    OP_SWITCH => {
                        for &t in &o[1..] {
                            preds.entry(t).or_default().push(k);
                        }
                    }
                    OP_SELECTION_MERGE => {
                        *named.entry(o[0]).or_default() += 1;
                    }
                    OP_LOOP_MERGE => {
                        *named.entry(o[0]).or_default() += 1;
                        *named.entry(o[1]).or_default() += 1;
                    }
                    _ => {}
                }
            }
        }
        Self { w, blocks, at, preds, named, glsl, classes, pointers, decorated, gone: HashMap::default(), failed: false }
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

    /// The selection block `h` ends in, when each arm is at most one plain block and nothing else leads to the merge.
    pub(super) fn diamond(&self, h: usize) -> Option<Diamond> {
        let [.., merge, branch] = self.blocks[h].insts[..] else { return None };
        if merge.op != OP_SELECTION_MERGE || branch.op != OP_BRANCH_CONDITIONAL {
            return None;
        }
        let (m, b) = (self.ops(merge)[0], self.ops(branch));
        let (cond, targets) = (self.resolve(b[0]), [b[1], b[2]]);
        if targets[0] == targets[1] || self.named.get(&m) != Some(&1) || self.preds.get(&m)?.len() != 2 {
            return None;
        }
        let mut arms = [None; 2];
        for (arm, t) in arms.iter_mut().zip(targets) {
            if t == m {
                continue;
            }
            let k = *self.at.get(&t)?;
            let insts = &self.blocks[k].insts;
            let end = *insts.last()?;
            let plain = self.preds.get(&t)?[..] == [h]
                && !self.named.contains_key(&t)
                && end.op == OP_BRANCH
                && self.ops(end)[0] == m
                && !insts.iter().any(|i| matches!(i.op, OP_PHI | OP_SELECTION_MERGE | OP_LOOP_MERGE));
            if !plain {
                return None;
            }
            *arm = Some(k);
        }
        Some(Diamond { cond, arms, merge: *self.at.get(&m)? })
    }

    pub(super) fn effect(&self, i: Inst) -> Effect {
        let o = self.ops(i);
        match i.op {
            // A plain or `Aligned` access; the other memory operands ask for an order or for coherence.
            OP_LOAD if o.get(3).is_none_or(|&m| m & !2 == 0) => match self.memory(o[2]) {
                Some(None) => Effect::None,
                Some(Some(m)) => Effect::Read(m),
                None => Effect::Fixed,
            },
            OP_STORE if o.get(2).is_none_or(|&m| m & !2 == 0) => match self.memory(o[0]) {
                Some(Some(m)) => Effect::Write(m),
                _ => Effect::Fixed,
            },
            // `Modf`, `Frexp` write through a pointer; the interpolations read an input's place in the quad.
            OP_EXT_INST if o[2] == self.glsl && !matches!(o[3], 35 | 51 | 76..=78) => Effect::None,
            88 | 90 | 92 | 94 | 95..=97 => Effect::Read(IMAGES),
            1 | 103 | 104 | 106 | 107 | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_SAMPLED_IMAGE | OP_IMAGE => Effect::None,
            77..=84 | 109..=117 | 120 | 124 | 126..=205 => Effect::None,
            _ => Effect::Fixed,
        }
    }

    /// The memory `pointer` is into: `Some(None)` for one nothing can write, `None` for one not known.
    pub(super) fn memory(&self, mut pointer: u32) -> Option<Option<u32>> {
        loop {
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
                Some(Some(TITLE))
            } else if is(StorageClass::Function) || is(StorageClass::Private) || is(StorageClass::Output) {
                Some(Some(pointer))
            } else {
                None
            };
        }
    }

    /// Block `r` went into `m`: its successors now come from there.
    pub(super) fn follow(&mut self, r: usize, m: usize, r_label: u32, m_label: u32) {
        let Some(&end) = self.blocks[m].insts.last() else { return };
        let (inline, count, switch_targets): ([u32; 2], usize, Vec<u32>) = match end.op {
            OP_BRANCH => ([self.ops(end)[0], 0], 1, Vec::new()),
            OP_BRANCH_CONDITIONAL => {
                let o = self.ops(end);
                ([o[1], o[2]], 2, Vec::new())
            }
            OP_SWITCH => ([0, 0], 0, self.ops(end)[1..].to_vec()),
            _ => return,
        };
        let iter_targets = inline[..count].iter().copied().chain(switch_targets);
        for t in iter_targets {
            for p in self.preds.get_mut(&t).into_iter().flatten() {
                if *p == r {
                    *p = m;
                }
            }
            let Some(&k) = self.at.get(&t) else { continue };
            let insts = &self.blocks[k].insts;
            let nphi = insts.iter().take_while(|i| i.op == OP_PHI).count();
            for phi in insts.iter().take(nphi) {
                for q in (phi.at + 4..phi.at + phi.len).step_by(2) {
                    if self.w[q] == r_label {
                        self.w[q] = m_label;
                        break;
                    }
                }
            }
        }
    }

    /// The function's blocks into `out`; the labels and results that went.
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
                // An instruction the table does not know is copied as it is, unless a word of it could be such a result.
                if !rewrite_values(i.op, ops, |id| self.resolve(id)) && ops.iter().any(|id| self.gone.contains_key(id)) {
                    return None;
                }
            }
        }
        Some(lost)
    }
}
