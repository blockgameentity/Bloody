//! The register-pressure gate of the hoists that merge copies into a dominator (`lca_hoist`, `lca_load_hoist`,
//! `mesh_opt`, `root_load_cse`).
//!
//! Moving an expression out of sibling branches removes instructions and makes its value live from the dominator to every
//! use. NVIDIA sizes a program's registers by its worst instruction and runs fewer warps the more it takes, so a hoist
//! that saves 5 % of the code can cost 20-50 % of the time (`CS_VecMatMulAlignedOperation` 80 -> 121 registers,
//! `CS_Gather_Classified_18` 168 -> 255, measured with every hoist ungated; `docs/status/register-gate-2026-12-28.md`).
//!
//! [`Gate`] holds, per block, the dwords live at its top, its end and its worst instruction. [`Gate::admit`] prices one
//! merge: the merged value is added where it becomes live, an operand nothing else reads there is taken off. The merge
//! is refused when a block it adds to would pass [`Gate::cap`], which is the worst the function already had
//! when the pass began. A merge that adds nothing anywhere is always taken.
//!
//! It is an estimate over SSA values: the driver schedules and rematerialises on its own. It bounds what *we* add, it does
//! not predict a register count.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::cfg_dom::Intervals;
use super::guard_spv::{Inst, OP_CONSTANT, OP_FUNCTION, OP_ISUB, OP_LABEL, OP_LOOP_MERGE, ops_of, rewrite_values};

const OP_PHI: u32 = Op::Phi as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
/// Position of a use at the end of a block: a phi's, and what a moved instruction reads.
const END: usize = usize::MAX;

/// Dwords of each type of a module, its 64-bit integer types and its constants.
#[derive(Default)]
pub(super) struct Widths {
    words: HashMap<u32, u32>,
    wide: HashSet<u32>,
    consts: HashSet<u32>,
}

impl Widths {
    pub(super) fn of(w: &[u32], insts: &[Inst]) -> Widths {
        let (mut t, mut wide, mut consts) = (HashMap::<u32, u32>::new(), HashSet::new(), HashSet::new());
        for &i in insts.iter().take_while(|i| i.op != OP_FUNCTION) {
            let o = ops_of(w, i);
            let get = |id: &u32| t.get(id).copied().unwrap_or(0);
            let words = match i.op {
                // A predicate: seven of them exist, so one that is kept across blocks ends in a register.
                x if x == Op::TypeBool as u32 => knob("HG_BOOL", 1) as u32,
                x if x == Op::TypeInt as u32 || x == Op::TypeFloat as u32 => o[1].div_ceil(32),
                x if x == Op::TypeVector as u32 => get(&o[1]) * o[2],
                x if x == Op::TypeStruct as u32 => o[1..].iter().map(get).sum(),
                x if x == Op::TypePointer as u32 && o[1] == StorageClass::PhysicalStorageBuffer as u32 => 2,
                x if x == OP_CONSTANT || x == Op::SpecConstant as u32 || x == Op::ConstantNull as u32 => {
                    consts.insert(o[1]);
                    continue;
                }
                _ => continue,
            };
            if i.op == Op::TypeInt as u32 && o[1] == 64 {
                wide.insert(o[0]);
            }
            t.insert(o[0], words);
        }
        Widths { words: t, wide, consts }
    }

    /// Dwords of type `ty`, or `0` if unknown.
    #[inline]
    pub(super) fn word_of(&self, ty: u32) -> u32 {
        self.words.get(&ty).copied().unwrap_or(0)
    }

    #[inline]
    pub(super) fn type_width(&self, ty: u32) -> u32 {
        self.word_of(ty)
    }

    /// 64-bit address arithmetic with a constant: it folds into the addressing mode of the load that uses it, so
    /// moving it away from there costs two registers and saves nothing.
    pub(super) fn cheap_address(&self, op: u32, ty: u32, args: &[u32]) -> bool {
        const OPS: [u32; 8] = [
            Op::IAdd as u32, OP_ISUB, Op::BitwiseAnd as u32, Op::BitwiseOr as u32, Op::BitwiseXor as u32,
            Op::ShiftLeftLogical as u32, Op::ShiftRightLogical as u32, Op::ShiftRightArithmetic as u32,
        ];
        OPS.contains(&op) && self.wide.contains(&ty) && args.iter().any(|a| self.consts.contains(a))
    }
}

/// The headers of the loops around each block, outermost first. Merging copies of different nests keeps the value live
/// across a whole loop (sequential loops, the two builds of `bounds_unswitch`), so the hoists compare these.
pub(super) fn loop_nests<'a, I>(blocks: &[(u32, I)], iv: &Intervals, idom: &[usize]) -> Vec<Vec<usize>>
where
    I: Clone + Iterator<Item = &'a [u32]>,
{
    let label: HashMap<u32, usize> = blocks.iter().enumerate().map(|(b, (l, _))| (*l, b)).collect();
    let mut nests: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (h, (_, insts)) in blocks.iter().enumerate().filter(|(h, _)| idom[*h] != usize::MAX) {
        let Some(m) = insts.clone().find(|i| i[0] & 0xffff == OP_LOOP_MERGE) else { continue };
        let after = label.get(&m[1]).copied().filter(|&a| idom[a] != usize::MAX);
        for (b, nest) in nests.iter_mut().enumerate() {
            if idom[b] != usize::MAX && iv.contains(h, b) && !after.is_some_and(|a| iv.contains(a, b)) {
                nest.push(h);
            }
        }
    }
    nests
}

/// Where one value is live: at the top of these blocks, at the end of these.
#[derive(Default)]
struct Live {
    top: HashSet<usize>,
    end: HashSet<usize>,
}

pub(super) struct Gate {
    inner: GateInner,
}

#[allow(clippy::large_enum_variant)] enum GateInner {
    Blood(super::hoist_gate_blood::FastGate),
    Slow(SlowGate),
}

struct SlowGate {
    preds: Vec<Vec<usize>>,
    words: HashMap<u32, u32>,
    def: HashMap<u32, usize>,
    uses: HashMap<u32, Vec<(usize, usize)>>,
    top: Vec<u32>,
    end: Vec<u32>,
    peak: Vec<u32>,
    cap: u32,
}

fn uses_of(words: &[u32], mut f: impl FnMut(u32)) {
    let mut o = words[1..].to_vec();
    if !rewrite_values(words[0] & 0xffff, &mut o, |id| {
        f(id);
        id
    }) {
        words[1..].iter().for_each(|&id| f(id));
    }
}

fn def_of(words: &[u32]) -> Option<u32> {
    let at = victory_spirv::opt::defined_id_index((words[0] & 0xffff) as u16)??;
    words.get(1 + at).copied()
}

impl Gate {
    #[cfg(test)]
    pub(super) fn new_slow<'a, I>(widths: &Widths, blocks: &[(u32, I)], preds: Vec<Vec<usize>>, cap: Option<u32>) -> Gate
    where
        I: Clone + DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator,
    {
        Gate { inner: GateInner::Slow(SlowGate::new(widths, blocks, preds, cap)) }
    }

    /// `blocks`: the label and the instructions of each block, terminator included. `cap`: that of the pass's
    /// first round; `None` takes the function's own worst block.
    pub(super) fn new<'a, I>(widths: &Widths, blocks: &[(u32, I)], preds: Vec<Vec<usize>>, cap: Option<u32>) -> Gate
    where
        I: Clone + DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator,
    {
        let pct = knob("HG_PCT", 100);
        if let Some(fast) = super::hoist_gate_blood::FastGate::new(&widths.words, blocks, &preds, cap, pct) {
            return Gate { inner: GateInner::Blood(fast) };
        }
        Gate { inner: GateInner::Slow(SlowGate::new(widths, blocks, preds, cap)) }
    }

    #[cfg(test)]
    pub(super) fn top_eq(&self, other: &Self) -> bool {
        self.top() == other.top() && self.end() == other.end() && self.peak() == other.peak()
    }

    #[cfg(test)]
    fn top(&self) -> &[u32] {
        match &self.inner {
            GateInner::Blood(g) => g.top_slice(),
            GateInner::Slow(g) => &g.top,
        }
    }

    #[cfg(test)]
    fn end(&self) -> &[u32] {
        match &self.inner {
            GateInner::Blood(g) => g.end_slice(),
            GateInner::Slow(g) => &g.end,
        }
    }

    pub(super) fn peak(&self) -> &[u32] {
        match &self.inner {
            GateInner::Blood(g) => g.peak_slice(),
            GateInner::Slow(g) => &g.peak,
        }
    }

    /// The most dwords a merge may leave live at one place.
    pub(super) fn cap(&self) -> u32 {
        match &self.inner {
            GateInner::Blood(g) => g.cap(),
            GateInner::Slow(g) => g.cap,
        }
    }

    /// Whether the copies `list` (block, position, result) of one expression over `args` may become one at the end of
    /// block `home`, or stay the copy `keep` already in `home`. Books the merge when it may.
    pub(super) fn admit(&mut self, home: usize, keep: Option<u32>, list: &[(usize, usize, u32)], args: &[u32]) -> bool {
        match &mut self.inner {
            GateInner::Blood(g) => g.admit(home, keep, list, args),
            GateInner::Slow(g) => g.admit(home, keep, list, args),
        }
    }
}

impl SlowGate {
    fn new<'a, I>(widths: &Widths, blocks: &[(u32, I)], preds: Vec<Vec<usize>>, cap: Option<u32>) -> SlowGate
    where
        I: Clone + DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator,
    {
        let n = blocks.len();
        let label: HashMap<u32, usize> = blocks.iter().enumerate().map(|(b, (l, _))| (*l, b)).collect();
        let (mut words, mut def) = (HashMap::new(), HashMap::new());
        for (b, (_, insts)) in blocks.iter().enumerate() {
            for i in insts.clone() {
                let op = i[0] & 0xffff;
                if op != OP_VARIABLE && op != OP_LABEL
                    && let Some(id) = def_of(i)
                {
                    def.insert(id, b);
                    words.insert(id, widths.words.get(&i[1]).copied().unwrap_or(0));
                }
            }
        }
        let mut uses: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
        for (b, (_, insts)) in blocks.iter().enumerate() {
            for (k, i) in insts.clone().enumerate() {
                if i[0] & 0xffff == OP_PHI {
                    for pair in i[3..].as_chunks::<2>().0.iter() {
                        if let (true, Some(&p)) = (def.contains_key(&pair[0]), label.get(&pair[1])) {
                            uses.entry(pair[0]).or_default().push((p, END));
                        }
                    }
                } else {
                    uses_of(i, |id| {
                        if def.contains_key(&id) {
                            uses.entry(id).or_default().push((b, k));
                        }
                    });
                }
            }
        }
        let mut g = SlowGate { preds, words, def, uses, top: vec![0; n], end: vec![0; n], peak: vec![0; n], cap: 0 };
        let mut live_end: Vec<HashSet<u32>> = vec![HashSet::new(); n];
        for (&id, list) in &g.uses {
            let (w, d) = (g.words[&id], g.def[&id]);
            if w == 0 {
                continue;
            }
            let live = live(&g.preds, d, list.iter().copied());
            live.top.iter().for_each(|&b| g.top[b] += w);
            for b in live.end {
                g.end[b] += w;
                live_end[b].insert(id);
            }
        }
        for (b, (_, insts)) in blocks.iter().enumerate() {
            let (mut now, mut set) = (g.end[b], std::mem::take(&mut live_end[b]));
            let mut peak = now;
            for i in insts.clone().rev().filter(|i| i[0] & 0xffff != OP_PHI) {
                if def_of(i).is_some_and(|id| set.remove(&id)) {
                    now -= def_of(i).map_or(0, |id| g.words[&id]);
                }
                uses_of(i, |id| {
                    if let Some(&w) = g.words.get(&id).filter(|&&w| w > 0)
                        && set.insert(id)
                    {
                        now += w;
                    }
                });
                peak = peak.max(now);
            }
            g.peak[b] = peak.max(g.top[b]);
        }
        g.cap = cap.unwrap_or_else(|| g.peak.iter().copied().max().unwrap_or(0));
        g
    }

    /// Whether the copies `list` (block, position, result) of one expression over `args` may become one at the end of
    /// block `home`, or stay the copy `keep` already in `home`. Books the merge when it may.
    fn admit(&mut self, home: usize, keep: Option<u32>, list: &[(usize, usize, u32)], args: &[u32]) -> bool {
        let canon = keep.unwrap_or(list[0].2);
        let w = self.words.get(&canon).copied().unwrap_or(0) as i64;
        let merged: Vec<(usize, usize)> =
            list.iter().flat_map(|(_, _, id)| self.uses.get(id).into_iter().flatten().copied()).collect();
        // Dwords added (or taken off) at the top and at the end of each block.
        let (mut top, mut end) = (HashMap::<usize, i64>::new(), HashMap::<usize, i64>::new());
        let mut book = |l: Live, by: i64| {
            l.top.into_iter().for_each(|b| *top.entry(b).or_default() += by);
            l.end.into_iter().for_each(|b| *end.entry(b).or_default() += by);
        };
        if w != 0 {
            book(live(&self.preds, home, merged.iter().copied()), w);
            for (b, _, id) in list {
                book(live(&self.preds, *b, self.uses.get(id).into_iter().flatten().copied()), -w);
            }
        }
        let gone: HashSet<(usize, usize)> =
            list.iter().filter(|l| Some(l.2) != keep).map(|&(b, k, _)| (b, k)).collect();
        let mut moved: Vec<(u32, Vec<(usize, usize)>)> = Vec::new();
        for (k, &a) in args.iter().enumerate() {
            let (Some(&aw), Some(&d), Some(old)) = (self.words.get(&a), self.def.get(&a), self.uses.get(&a)) else {
                continue;
            };
            if args[..k].contains(&a) {
                continue;
            }
            let mut new: Vec<_> = old.iter().copied().filter(|u| !gone.contains(u)).collect();
            if keep.is_none() {
                new.push((home, END - 1));
            }
            if aw > 0 {
                book(live(&self.preds, d, old.iter().copied()), -i64::from(aw));
                book(live(&self.preds, d, new.iter().copied()), i64::from(aw));
            }
            moved.push((a, new));
        }
        let cap = i64::from(self.cap) * knob("HG_PCT", 100) / 100;
        let over = |now: u32, by: i64| by > 0 && i64::from(now) + by > cap;
        let bad = top.iter().any(|(&b, &by)| over(self.peak[b], by.min(end.get(&b).copied().unwrap_or(by)).max(0)) || over(self.top[b], by))
            || end.iter().any(|(&b, &by)| over(self.end[b], by));
        if bad {
            return false;
        }
        for (&b, &by) in &top {
            self.top[b] = (i64::from(self.top[b]) + by).max(0) as u32;
        }
        for (&b, &by) in &end {
            self.end[b] = (i64::from(self.end[b]) + by).max(0) as u32;
            // Live through the whole block: its worst instruction moves with it.
            let through = by.min(top.get(&b).copied().unwrap_or(0));
            let peak = if through > 0 || top.get(&b).is_some_and(|&t| t < 0 && by < 0) {
                i64::from(self.peak[b]) + if through > 0 { through } else { by.max(top[&b]) }
            } else {
                i64::from(self.peak[b])
            };
            self.peak[b] = (peak.max(0) as u32).max(self.top[b]).max(self.end[b]);
        }
        for (a, new) in moved {
            self.uses.insert(a, new);
        }
        for (_, _, id) in list {
            self.uses.remove(id);
        }
        self.uses.insert(canon, merged);
        self.def.insert(canon, home);
        true
    }
}

/// Where a value defined in `def` is live, given its uses.
fn live(preds: &[Vec<usize>], def: usize, uses: impl Iterator<Item = (usize, usize)>) -> Live {
    let mut l = Live::default();
    let mut todo: Vec<usize> = Vec::new();
    for (b, at) in uses {
        // A use by a phi reads at the end of the block.
        if at == END {
            l.end.insert(b);
        }
        if b != def && l.top.insert(b) {
            todo.push(b);
        }
    }
    while let Some(b) = todo.pop() {
        for &p in &preds[b] {
            l.end.insert(p);
            if p != def && l.top.insert(p) {
                todo.push(p);
            }
        }
    }
    l
}

#[cfg(test)]
#[path = "tests_hoist_gate.rs"]
mod tests;

#[inline]
pub(super) fn pct() -> i64 {
    knob("HG_PCT", 100)
}

fn knob(n: &str, d: i64) -> i64 { std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
