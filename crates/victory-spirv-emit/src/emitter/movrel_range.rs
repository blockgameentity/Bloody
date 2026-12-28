//! `VICTORY_MOVREL_NARROW=1` (off by default; keyed), the module half: an indexed register access reaches only the registers
//! its index can name. ([`super::relative`] is the emitter's half: each lane its own index, no loop over the lanes' indices.)
//!
//! `v_movrels_b32` and `v_movreld_b32` name every register from their operand to the program's last one, and each costs a
//! compare and a select here. `CS_PrescalarizeLightLoop` (61cbb9df) keeps twelve light masks in v3..v14 and indexes them by a
//! loop counter clamped to 0..=11: 33 registers to choose from at both ends of its hot loop, 21 of them never meant.
//!
//! **The proof is by induction, so it needs a fixed point.** The counter's bounds live in registers the write itself could
//! reach (v19, v21), so "the index is at most 11" holds only because no earlier write went past v14. [`Flow`] starts with no
//! value possible anywhere and adds what the instructions make possible until nothing is new: what is left at the end holds
//! before the first instruction and is kept by each one. A loop counter is held by the branch its next trip passes ([`Flow::edge`]).
//! Registers still in `Function` variables are followed store to load ([`Node::In`]).
//!
//! A lane read gives the word of some active invocation, which obeys the interval of the value read. What is not
//! understood may be anything; a value that keeps growing ([`GROWTH`]) too.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::guard_spv::{
    GLSL_UMAX, GLSL_UMIN, Inst, ModMeta, OP_BITCAST, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT_FALSE, OP_COPY_OBJECT, OP_EXT_INST, OP_FUNCTION,
    OP_FUNCTION_END, OP_LABEL, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_SWITCH, OP_UGT_EQ, OP_ULE, OP_ULT, def_id, encode, find_functions, ops_of, rewrite_values,
    scan_meta, to_bytes, to_words,
};

const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_PARAMETER: u32 = Op::FunctionParameter as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHR: u32 = Op::ShiftRightLogical as u32;
const OP_FIRST: u32 = Op::GroupNonUniformBroadcastFirst as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_EQ: u32 = Op::IEqual as u32;
const OP_NE: u32 = Op::INotEqual as u32;
const OP_LNOT: u32 = Op::LogicalNot as u32;

/// A value compared with this many constants in one block is the index of a register access.
const CHAIN: usize = 8;
/// How often an interval may grow before it is everything. A register index has at most 256 values.
const GROWTH: u32 = 300;
/// Values followed before the function is left as it is.
const NODES: usize = 20_000;
/// Blocks looked back through for the branches an edge has passed.
const BACK: usize = 32;

/// An unsigned interval, both ends in it. `None` where one is asked for: no value reaches this place.
type Range = (u32, u32);
const ANY: Range = (0, u32::MAX);

/// `VICTORY_MOVREL_NARROW=1` (read per call, so tests can toggle it).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_MOVREL_NARROW").is_some_and(|v| v == "1")
}

pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// The module without the selects of registers no index reaches; `None` when there are none.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    let mut to: HashMap<u32, u32> = HashMap::new();
    let mut same: Vec<(u32, bool)> = Vec::new();
    for (start, end) in find_functions(&insts) {
        let Some(flow) = Flow::new(&w, &insts, &meta, start, end) else { continue };
        let chains = flow.chains();
        if chains.is_empty() {
            continue;
        }
        same.extend(flow.same_operands());
        let Some(ranges) = flow.solve(&chains) else { continue };
        for i in &insts[start..end] {
            let o = ops_of(&w, *i);
            if i.op == OP_SELECT
                && let Some(yes) = flow.chain_answer(&ranges, &chains, o[2])
            {
                to.insert(o[1], if yes { o[3] } else { o[4] });
            }
        }
    }
    if to.is_empty() && same.is_empty() {
        return None;
    }
    let (mut bound, mut consts) = (w[3], Vec::new());
    for yes in [false, true] {
        let ids: Vec<u32> = same.iter().filter(|s| s.1 == yes).map(|s| s.0).collect();
        if !ids.is_empty() {
            consts.extend(encode(if yes { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE }, &[meta.bool_ty, bound]));
            to.extend(ids.into_iter().map(|id| (id, bound)));
            bound += 1;
        }
    }
    for &i in &insts[meta.first_fn_inst..] {
        // What frames a function uses no values.
        if matches!(i.op, OP_FUNCTION | OP_PARAMETER | OP_FUNCTION_END | OP_LABEL) {
            continue;
        }
        let known = rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| {
            // A chain of selects ends; values of an unreachable block may name each other.
            (0..1024).try_fold(id, |id, _| to.get(&id).copied().ok_or(id)).unwrap_or_else(|end| end)
        });
        known.then_some(())?;
    }
    w[3] = bound;
    let at = insts[meta.first_fn_inst].at;
    w.splice(at..at, consts);
    let out = to_bytes(&w);
    // The selects left out, their compares and the loads of the registers nobody means.
    Some(super::guard_coalesce::pure_dce(&out).unwrap_or(out))
}

/// Something with an interval: a value, or a `Function` variable at the start of a block.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Node {
    Val(u32),
    In(u32, usize),
}

/// What is known of a condition: `None` = its operands have no value yet.
type Answer = Option<Option<bool>>;

/// The intervals found so far. Asking for an unknown one puts it on the list.
#[derive(Default)]
struct Ranges {
    at: HashMap<Node, usize>,
    nodes: Vec<(Node, Option<Range>, u32)>,
}

impl Ranges {
    fn get(&mut self, n: Node) -> Option<Range> {
        let next = self.nodes.len();
        let k = *self.at.entry(n).or_insert(next);
        if k == next {
            self.nodes.push((n, None, 0));
        }
        self.nodes[k].1
    }
}

fn join(a: Option<Range>, b: Option<Range>) -> Option<Range> {
    match (a, b) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
        (a, b) => a.or(b),
    }
}

/// `v` where `v op other` is `yes`; `None`: nowhere.
fn kept(op: u32, yes: bool, v: Range, other: Range) -> Option<Range> {
    let signed = matches!(op, OP_SLT | OP_SLE | OP_SGT | OP_SGE);
    if signed && v.1.max(other.1) > i32::MAX as u32 {
        return Some(v);
    }
    let (below, equal) = match (op, yes) {
        (OP_ULT | OP_SLT, true) | (OP_UGT_EQ | OP_SGE, false) => (true, false),
        (OP_ULE | OP_SLE, true) | (OP_UGT | OP_SGT, false) => (true, true),
        (OP_UGT | OP_SGT, true) | (OP_ULE | OP_SLE, false) => (false, false),
        (OP_UGT_EQ | OP_SGE, true) | (OP_ULT | OP_SLT, false) => (false, true),
        (OP_EQ, true) | (OP_NE, false) => {
            let r = (v.0.max(other.0), v.1.min(other.1));
            return (r.0 <= r.1).then_some(r);
        }
        _ => return Some(v),
    };
    let r = match (below, equal) {
        (true, true) => (v.0, v.1.min(other.1)),
        (true, false) => (v.0, v.1.min(other.1.checked_sub(1)?)),
        (false, true) => (v.0.max(other.0), v.1),
        (false, false) => (v.0.max(other.0.checked_add(1)?), v.1),
    };
    (r.0 <= r.1).then_some(r)
}

/// `a op b` read as `b op' a`.
fn flipped(op: u32) -> u32 {
    match op {
        OP_ULT => OP_UGT,
        OP_UGT => OP_ULT,
        OP_ULE => OP_UGT_EQ,
        OP_UGT_EQ => OP_ULE,
        OP_SLT => OP_SGT,
        OP_SGT => OP_SLT,
        OP_SLE => OP_SGE,
        OP_SGE => OP_SLE,
        same => same,
    }
}

fn is_compare(op: u32) -> bool {
    matches!(op, OP_ULT | OP_ULE | OP_UGT | OP_UGT_EQ | OP_SLT | OP_SLE | OP_SGT | OP_SGE | OP_EQ | OP_NE)
}

struct Block {
    insts: std::ops::Range<usize>,
    preds: Vec<usize>,
}

/// One function.
struct Flow<'a> {
    w: &'a [u32],
    insts: &'a [Inst],
    meta: &'a ModMeta,
    blocks: Vec<Block>,
    labels: HashMap<u32, usize>,
    /// The instruction that makes a value, and its block.
    defs: HashMap<u32, (usize, usize)>,
    /// `Function` variables only loaded and stored whole.
    vars: HashSet<u32>,
}

impl<'a> Flow<'a> {
    fn new(w: &'a [u32], insts: &'a [Inst], meta: &'a ModMeta, start: usize, end: usize) -> Option<Flow<'a>> {
        let starts: Vec<usize> = (start..end).filter(|&k| insts[k].op == OP_LABEL).collect();
        let mut blocks: Vec<Block> = Vec::new();
        for (n, &at) in starts.iter().enumerate() {
            blocks.push(Block { insts: at..starts.get(n + 1).copied().unwrap_or(end), preds: Vec::new() });
        }
        let labels: HashMap<u32, usize> = starts.iter().enumerate().map(|(n, &at)| (ops_of(w, insts[at])[0], n)).collect();
        for n in 0..blocks.len() {
            let last = insts[blocks[n].insts.end - 1];
            let o = ops_of(w, last);
            let next: Vec<u32> = match last.op {
                OP_BRANCH => vec![o[0]],
                OP_BRANCH_CONDITIONAL => vec![o[1], o[2]],
                // The literals of a 64-bit selector are two words: not worth telling apart here.
                OP_SWITCH => return None,
                _ => Vec::new(),
            };
            for l in next {
                blocks[*labels.get(&l)?].preds.push(n);
            }
        }
        let (mut defs, mut vars, mut other) = (HashMap::new(), HashSet::new(), HashSet::new());
        for (n, b) in blocks.iter().enumerate() {
            for k in b.insts.clone() {
                let i = insts[k];
                let o = ops_of(w, i);
                if let Some(id) = def_id(w, i) {
                    defs.insert(id, (k, n));
                }
                match i.op {
                    // With no first value: `[type, id, storage]`.
                    OP_VARIABLE if o.len() == 3 => {
                        vars.insert(o[1]);
                    }
                    OP_LOAD => {}
                    OP_STORE => {
                        other.insert(o[1]);
                    }
                    // Any word of any other instruction that could be the variable's id.
                    _ => other.extend(o.iter().copied()),
                }
            }
        }
        vars.retain(|v| !other.contains(v));
        Some(Flow { w, insts, meta, blocks, labels, defs, vars })
    }

    fn def(&self, id: u32) -> Option<(Inst, &'a [u32])> {
        let i = self.insts[self.defs.get(&id)?.0];
        Some((i, ops_of(self.w, i)))
    }

    fn constant(&self, id: u32) -> Option<u32> {
        self.meta.const_u32.get(&id).or_else(|| self.meta.const_i32_bits.get(&id)).copied()
    }

    /// The value `id` is another name of. Registers are `u32`, arithmetic is `i32`: until the driver's last clean-up
    /// a counter, its bound and its compares each have a bitcast between them.
    fn root(&self, mut id: u32) -> u32 {
        while let Some((i, o)) = self.def(id)
            && matches!(i.op, OP_BITCAST | OP_COPY_OBJECT)
        {
            id = o[2];
        }
        id
    }

    /// The compares that `cond` being `yes` answers, with their answers.
    fn compares(&self, cond: u32, yes: bool) -> Vec<(Inst, &'a [u32], bool)> {
        let (mut found, mut open) = (Vec::new(), vec![(cond, yes)]);
        while let Some((id, yes)) = open.pop()
            && open.len() + found.len() < BACK
        {
            match self.def(id) {
                Some((i, o)) if is_compare(i.op) => found.push((i, o, yes)),
                Some((i, o)) if (i.op == OP_LOGICAL_AND && yes) || (i.op == OP_LOGICAL_OR && !yes) => open.extend([(o[2], yes), (o[3], yes)]),
                Some((i, o)) if i.op == OP_LNOT => open.push((o[2], !yes)),
                _ => {}
            }
        }
        found
    }

    /// The indices: values compared with at least [`CHAIN`] constants in one block.
    fn chains(&self) -> HashSet<u32> {
        let mut seen: HashMap<(usize, u32), HashSet<u32>> = HashMap::new();
        for (n, b) in self.blocks.iter().enumerate() {
            for i in &self.insts[b.insts.clone()] {
                if i.op == OP_EQ
                    && let Some((x, k)) = self.against_constant(ops_of(self.w, *i))
                {
                    seen.entry((n, x)).or_default().insert(k);
                }
            }
        }
        seen.into_iter().filter(|(_, k)| k.len() >= CHAIN).map(|((_, x), _)| x).collect()
    }

    /// The value (its [`Flow::root`]) and the constant of a compare that has one of each.
    fn against_constant(&self, o: &[u32]) -> Option<(u32, u32)> {
        match (self.constant(o[2]), self.constant(o[3])) {
            (None, Some(k)) => Some((self.root(o[2]), k)),
            (Some(k), None) => Some((self.root(o[3]), k)),
            _ => None,
        }
    }

    /// Compares of an integer with itself, and their answers: what is left of a loop over the lanes' indices.
    fn same_operands(&self) -> Vec<(u32, bool)> {
        let all = self.blocks.iter().flat_map(|b| &self.insts[b.insts.clone()]);
        all.filter(|i| matches!(i.op, OP_EQ | OP_NE)).map(|&i| (i.op, ops_of(self.w, i))).filter(|(_, o)| o[0] == self.meta.bool_ty && self.root(o[2]) == self.root(o[3])).map(|(op, o)| (o[1], op == OP_EQ)).collect()
    }

    /// The answer of `cond` if it asks an index of `chains` for one register.
    fn chain_answer(&self, ranges: &HashMap<u32, Range>, chains: &HashSet<u32>, cond: u32) -> Option<bool> {
        let (i, o) = self.def(cond)?;
        let (x, k) = (i.op == OP_EQ).then(|| self.against_constant(o))??;
        let r = *chains.contains(&x).then(|| ranges.get(&x))??;
        if k < r.0 || k > r.1 { Some(false) } else { (r.0 == r.1).then_some(true) }
    }

    /// The intervals of `wanted`, once nothing grows any more. Without an entry: never reached, or too much to follow.
    fn solve(&self, wanted: &HashSet<u32>) -> Option<HashMap<u32, Range>> {
        let mut ids: Vec<u32> = wanted.iter().copied().collect();
        ids.sort_unstable();
        let mut all = Ranges::default();
        for &id in &ids {
            all.get(Node::Val(id));
        }
        loop {
            let (mut changed, before) = (false, all.nodes.len());
            let mut k = 0;
            while k < all.nodes.len() {
                let (node, old, grown) = all.nodes[k];
                if old != Some(ANY) {
                    let new = join(old, self.eval(&mut all, node));
                    if new != old {
                        all.nodes[k] = (node, if grown >= GROWTH { Some(ANY) } else { new }, grown + 1);
                        changed = true;
                    }
                }
                k += 1;
            }
            if all.nodes.len() > NODES {
                return None;
            }
            if !changed && all.nodes.len() == before {
                break;
            }
        }
        Some(ids.into_iter().filter_map(|id| Some((id, all.get(Node::Val(id))?))).collect())
    }

    fn value(&self, all: &mut Ranges, id: u32) -> Option<Range> {
        if let Some(v) = self.constant(id) {
            return Some((v, v));
        }
        // Made outside the function, or no 32-bit integer.
        let int = |ty: u32| ty == self.meta.u32_ty || ty == self.meta.i32_ty;
        if !self.def(id).is_some_and(|(_, o)| int(o[0])) {
            return Some(ANY);
        }
        all.get(Node::Val(id))
    }

    fn eval(&self, all: &mut Ranges, node: Node) -> Option<Range> {
        let id = match node {
            Node::Val(id) => id,
            // The function's first block: never written.
            Node::In(_, 0) => return Some(ANY),
            Node::In(var, block) => {
                let mut r = None;
                for &p in &self.blocks[block].preds {
                    r = join(r, self.left_in(all, var, p, block));
                }
                return r;
            }
        };
        // A parameter or a constant under a bitcast has no instruction here.
        let Some(&(at, block)) = self.defs.get(&id) else { return Some(ANY) };
        let i = self.insts[at];
        let o = ops_of(self.w, i);
        match i.op {
            OP_BITCAST | OP_COPY_OBJECT => self.value(all, o[2]),
            OP_FIRST => self.value(all, o[3]),
            OP_IADD => {
                let (a, b) = (self.value(all, o[2])?, self.value(all, o[3])?);
                Some(a.1.checked_add(b.1).map_or(ANY, |most| (a.0 + b.0, most)))
            }
            OP_AND => {
                let (a, b) = (self.value(all, o[2])?, self.value(all, o[3])?);
                Some((0, a.1.min(b.1)))
            }
            OP_SHR => {
                let a = self.value(all, o[2])?;
                // A shift past the width is undefined.
                Some(self.constant(o[3]).filter(|&by| by < 32).map_or(ANY, |by| (a.0 >> by, a.1 >> by)))
            }
            OP_EXT_INST if o[2] == self.meta.glsl_id && matches!(o[3], GLSL_UMIN | GLSL_UMAX) => {
                let (a, b) = (self.value(all, o[4])?, self.value(all, o[5])?);
                Some(if o[3] == GLSL_UMIN { (a.0.min(b.0), a.1.min(b.1)) } else { (a.0.max(b.0), a.1.max(b.1)) })
            }
            OP_SELECT => {
                let mut r = None;
                let answer = self.answer(all, o[2])?;
                for (yes, arm) in [(true, o[3]), (false, o[4])] {
                    if answer != Some(!yes) {
                        r = join(r, self.where_true(all, arm, &[(o[2], yes)]));
                    }
                }
                r
            }
            OP_PHI => {
                let mut r = None;
                for edge in o[2..].as_chunks::<2>().0.iter() {
                    let from = *self.labels.get(&edge[1])?;
                    let passed = self.edge(from, block, |_| false).1;
                    r = join(r, self.where_true(all, edge[0], &passed));
                }
                r
            }
            OP_LOAD if self.vars.contains(&o[2]) => match self.stored(o[2], block, at) {
                Some(v) => self.value(all, v),
                None => all.get(Node::In(o[2], block)),
            },
            _ => Some(ANY),
        }
    }

    /// The value last stored to `var` in `block` before instruction `end`.
    fn stored(&self, var: u32, block: usize, end: usize) -> Option<u32> {
        let i = self.insts[self.blocks[block].insts.start..end].iter().rfind(|i| i.op == OP_STORE && self.w[i.at + 1] == var)?;
        Some(self.w[i.at + 2])
    }

    /// What `var` holds when `from` goes on to `to`.
    fn left_in(&self, all: &mut Ranges, var: u32, from: usize, to: usize) -> Option<Range> {
        let last = |b: usize| self.stored(var, b, self.blocks[b].insts.end);
        let (at, passed) = self.edge(from, to, |b| last(b).is_some());
        match last(at) {
            Some(v) => self.where_true(all, v, &passed),
            None => all.get(Node::In(var, at)),
        }
    }

    /// Back from the edge `from -> to` through blocks with one way in, to the first that `stop`s it: that block, and the
    /// conditions passed on the way with their answers. They speak of the same trip as the edge: nothing between makes
    /// a value of theirs again, as its making would have to come before the condition's too.
    fn edge(&self, from: usize, to: usize, stop: impl Fn(usize) -> bool) -> (usize, Vec<(u32, bool)>) {
        let (mut at, mut next, mut passed) = (from, to, Vec::new());
        for _ in 0..BACK {
            let last = self.insts[self.blocks[at].insts.end - 1];
            if last.op == OP_BRANCH_CONDITIONAL {
                let o = ops_of(self.w, last);
                let [yes, no] = [o[1], o[2]].map(|l| self.labels[&l] == next);
                if yes != no {
                    passed.push((o[0], yes));
                }
            }
            match self.blocks[at].preds[..] {
                [p] if !stop(at) && p != at && at != 0 => (at, next) = (p, at),
                _ => break,
            }
        }
        (at, passed)
    }

    /// The interval of `id` where each condition has its answer.
    fn where_true(&self, all: &mut Ranges, id: u32, conditions: &[(u32, bool)]) -> Option<Range> {
        let mut r = self.value(all, id)?;
        let id = self.root(id);
        for (i, o, yes) in conditions.iter().flat_map(|&(cond, yes)| self.compares(cond, yes)) {
            if self.root(o[2]) == id {
                r = kept(i.op, yes, r, self.value(all, o[3])?)?;
            } else if self.root(o[3]) == id {
                r = kept(flipped(i.op), yes, r, self.value(all, o[2])?)?;
            }
        }
        Some(r)
    }

    fn answer(&self, all: &mut Ranges, cond: u32) -> Answer {
        let Some((i, o)) = self.def(cond).filter(|(i, _)| is_compare(i.op)) else { return Some(None) };
        let (a, b) = (self.value(all, o[2])?, self.value(all, o[3])?);
        // Decided if no value of `a` is left one way.
        Some(match (kept(i.op, true, a, b), kept(i.op, false, a, b)) {
            (None, Some(_)) => Some(false),
            (Some(_), None) => Some(true),
            _ => None,
        })
    }
}

