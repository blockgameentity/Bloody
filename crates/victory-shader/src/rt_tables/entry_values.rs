//! What the registers hold at E, read off the SSA form: the second way of the inverse check
//! ([`super::inverse`]), for a direction set long before the walk.
//!
//! A register's value is followed back through `v_mov_b32`, `s_mov_b32`, `v_rcp_f32`,
//! `v_readfirstlane_b32` and phis with one source. What it ends in is its root; registers of
//! one root hold equal values, and a root read through a reciprocal is "1 over" it. A value
//! counts only if every lane that enters the walk (EXEC at E) holds it:
//!
//! - a VGPR write on the way ran under an EXEC that provably holds the entry lanes;
//! - `v_readfirstlane_b32` needs a source equal in all lanes (an SGPR, a constant, or a
//!   broadcast or reciprocal of one), written under an EXEC that provably holds the read's,
//!   and the read's EXEC must hold the entry lanes (so it is not empty while any enters);
//! - a phi of several sources ends the way;
//! - a definition that can run again without passing E ends the way (its lanes may be of
//!   different rounds).
//!
//! A select of a mask or 0 is the mask where a branch before E has left if the result is 0.
//! A mask phi of a loop is followed only against a mask made outside that loop.
//! "Provably holds" follows the masks' definitions (`s_mov`, `s_*_saveexec`, `s_and`,
//! `s_andn2`, `s_or`, `v_cmp`, phis), nothing else. Wave64 and programs with relative
//! VGPR moves prove nothing.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::ray_value::before;
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};

/// What a register holds at E.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Root {
    Constant(u32),
    Value(Value),
}

/// A root, and whether the register holds its reciprocal.
pub(super) type Held = (Root, bool);

#[derive(Clone, Copy)]
enum Def<'a> {
    Phi(usize, &'a [Value]),
    Inst(usize, &'a Inst),
}

struct Ssa<'a> {
    p: &'a Program,
    e: usize,
    /// EXEC of the lanes that enter the walk.
    entry: Value,
    defs: HashMap<Value, Def<'a>>,
    /// Masks that are not 0 wherever E is reached.
    nonzero: HashSet<Value>,
}

impl<'a> Ssa<'a> {
    /// Whether block `b` can run again without the run passing E.
    fn repeats(&self, b: usize) -> bool {
        let mut seen = HashSet::new();
        let mut work = self.p.blocks[b].exit.successors().to_vec();
        while let Some(s) = work.pop() {
            if s == b {
                return true;
            }
            if s != self.e && seen.insert(s) {
                work.extend(self.p.blocks[s].exit.successors().iter().copied());
            }
        }
        false
    }

    /// The mask `v` without the copies and one-source phis in front of it.
    fn canon(&self, mut v: Value) -> Value {
        let mut seen = HashSet::new();
        while seen.insert(v) {
            v = match self.defs.get(&v) {
                Some(&Def::Phi(_, args)) => match one_source(v, args) {
                    Some(a) => a,
                    None => return v,
                },
                Some(&Def::Inst(_, inst)) => match moved(inst, v) {
                    Some(a) => a,
                    None => return v,
                },
                None => return v,
            };
        }
        v
    }

    /// Whether block `d` lies in a loop headed by block `h` (`h` itself counts): between
    /// `h` and a way back into it.
    fn in_loop_of(&self, h: usize, d: usize) -> bool {
        let reaches = |from: usize, to: usize, not: usize| {
            let mut seen = HashSet::new();
            let mut work = vec![from];
            while let Some(b) = work.pop() {
                if b == to {
                    return true;
                }
                if b != not && seen.insert(b) {
                    work.extend(self.p.blocks[b].exit.successors().iter().copied());
                }
            }
            false
        };
        // (a way back: from a block that the entry reaches only through `h`)
        let back = self.p.blocks[h].preds.iter().filter(|&&q| q == h || !reaches(0, q, h));
        back.into_iter().any(|&q| d == h || reaches(h, d, usize::MAX) && reaches(d, q, h))
    }

    /// The block that defines `v`.
    fn block_of(&self, v: Value) -> Option<usize> {
        self.defs.get(&v).map(|d| match *d {
            Def::Phi(b, _) | Def::Inst(b, _) => b,
        })
    }

    /// Whether every lane of mask `a` is provably in mask `b`. `assumed` holds the claims
    /// under proof (`a` in `b`, both): one met again round a loop holds if every way into
    /// its phi does.
    fn within(&self, a: Value, b: Value, assumed: &mut HashSet<(Value, Value)>) -> bool {
        let (a, b) = (self.canon(a), self.canon(b));
        if a == b {
            return true;
        }
        if !assumed.insert((a, b)) {
            return true;
        }
        let holds = match self.defs.get(&a) {
            // (round a loop the ways into the phi are compared with one `b`: it has to be
            // the same value in every round)
            Some(&Def::Phi(h, args)) => {
                !self.block_of(b).is_some_and(|d| self.in_loop_of(h, d))
                    && args.iter().all(|&x| self.within(x, b, &mut assumed.clone()))
            }
            Some(&Def::Inst(_, inst)) => {
                let name = inst.name();
                let src: &[Operand] = match &inst.fields {
                    Fields::Sop { src, .. } => &src[..],
                    _ => &[],
                };
                let operand = |k: usize| src.get(k).and_then(|o| value_of(inst, o));
                let constant = |k: usize| src.get(k).and_then(super::body::constant);
                let old = inst.read(Reg::S(EXEC));
                let sub = |x: Option<Value>| x.is_some_and(|x| self.within(x, b, &mut assumed.clone()));
                if name == "s_cselect_b32" && constant(1) == Some(0) && self.nonzero.contains(&a) {
                    // (it cannot have picked the 0)
                    sub(operand(0))
                } else if name.starts_with("v_cmp") {
                    sub(old)
                } else if name.ends_with("_saveexec_b32") {
                    if inst.write(Reg::S(EXEC)) != Some(a) {
                        sub(old)
                    } else {
                        match name {
                            "s_and_saveexec_b32" => sub(old) || sub(operand(0)),
                            "s_andn2_saveexec_b32" => sub(operand(0)),
                            _ => false,
                        }
                    }
                } else {
                    match name {
                        "s_mov_b32" => constant(0) == Some(0),
                        "s_and_b32" => sub(operand(0)) || sub(operand(1)),
                        "s_andn2_b32" => sub(operand(0)),
                        "s_or_b32" => sub(operand(0)) && sub(operand(1)),
                        _ => false,
                    }
                }
            }
            None => false,
        };
        // (a mask may also be shown to lie in one of the two halves of an "or")
        holds
            || matches!(self.defs.get(&b), Some(&Def::Inst(_, i)) if i.name() == "s_or_b32"
                && matches!(&i.fields, Fields::Sop { src, .. } if src
                    .iter()
                    .any(|o| value_of(i, o).is_some_and(|x| self.within(a, x, &mut assumed.clone())))))
    }

    /// Whether mask `mask` holds every lane of `lanes`: all of it, or each side of an
    /// `and`, or what a select that cannot have picked 0 picked.
    fn holds(&self, mask: Value, lanes: Value) -> bool {
        if self.within(lanes, mask, &mut HashSet::new()) {
            return true;
        }
        let Some(&Def::Inst(_, inst)) = self.defs.get(&self.canon(mask)) else { return false };
        let Fields::Sop { src, .. } = &inst.fields else { return false };
        let side = |k: usize| src.get(k).and_then(|o| value_of(inst, o)).is_some_and(|x| self.holds(x, lanes));
        match inst.name() {
            "s_and_b32" => side(0) && side(1),
            "s_cselect_b32" => {
                src.get(1).and_then(super::body::constant) == Some(0)
                    && self.nonzero.contains(&self.canon(mask))
                    && side(0)
            }
            _ => false,
        }
    }

    /// The root of value `v` of `reg` and whether it is equal in all lanes, as every lane
    /// of `lanes` holds it.
    fn root(&self, reg: Reg, v: Value, lanes: Value, depth: usize) -> Option<(Held, bool)> {
        let shared = matches!(reg, Reg::S(_));
        let leaf = Some(((Root::Value(v), false), shared));
        if depth == 0 {
            return None;
        }
        let (b, inst) = match self.defs.get(&v) {
            None => return leaf,
            Some(&Def::Phi(_, args)) => {
                return one_source(v, args).and_then(|a| self.root(reg, a, lanes, depth - 1));
            }
            Some(&Def::Inst(b, inst)) => (b, inst),
        };
        if self.repeats(b) {
            return None;
        }
        let exec = inst.read(Reg::S(EXEC));
        let masked = matches!(reg, Reg::V(_));
        if masked && (inst.name() == "v_writelane_b32" || !exec.is_some_and(|x| self.holds(x, lanes))) {
            return None;
        }
        let source = |o: &Operand, lanes: Value| {
            if let Some(c) = constant(o) {
                return Some(((Root::Constant(c), false), true));
            }
            let r = register(o)?;
            self.root(r, inst.read(r)?, lanes, depth - 1)
        };
        match plain(inst) {
            Some(("v_mov_b32" | "s_mov_b32", [a, ..])) => source(a, lanes),
            Some(("v_rcp_f32", [a, ..])) => {
                let ((root, inverted), shared) = source(a, lanes)?;
                (!inverted).then_some(((root, true), shared))
            }
            Some(("v_readfirstlane_b32", [a, ..])) => {
                let read = exec.filter(|&x| self.holds(x, lanes))?;
                source(a, read).filter(|x| x.1).map(|x| (x.0, true))
            }
            _ => leaf,
        }
    }
}

/// The one value a phi `v` with arguments `args` can be, itself aside.
fn one_source(v: Value, args: &[Value]) -> Option<Value> {
    let mut others = args.iter().copied().filter(|&a| a != v);
    let first = others.next()?;
    others.all(|a| a == first).then_some(first)
}

fn register(op: &Operand) -> Option<Reg> {
    match *op {
        Operand::Vector { reg, dwords: 1 } => Some(Reg::V(reg)),
        Operand::Scalar { code, dwords: 1 } => Some(Reg::S(code)),
        _ => None,
    }
}

fn value_of(inst: &Inst, op: &Operand) -> Option<Value> {
    inst.read(register(op)?)
}

/// What an `s_mov_b32` that writes `v` moves.
fn moved(inst: &Inst, v: Value) -> Option<Value> {
    let (name, src) = plain(inst)?;
    let saved = name.ends_with("_saveexec_b32") && inst.write(Reg::S(EXEC)) != Some(v);
    if saved {
        return inst.read(Reg::S(EXEC));
    }
    (name == "s_mov_b32").then(|| value_of(inst, src.first()?))?
}

/// The word of a constant operand, the float ones included.
fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 240..=247) => {
            let floats = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
            Some(floats[usize::from(c - 240)].to_bits())
        }
        _ => super::body::constant(op),
    }
}

/// The sources of an unmodified instruction.
fn plain(inst: &Inst) -> Option<(&str, &[Operand])> {
    match &inst.fields {
        Fields::Valu(v) => {
            let plain = v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0;
            (plain && v.sdwa.is_none() && v.dpp.is_none()).then(|| (inst.name(), &v.src[..]))
        }
        Fields::Sop { src, .. } => Some((inst.name(), &src[..])),
        _ => None,
    }
}

/// Per register, the value every way into the end of each block agrees on (`None`: they
/// do not, or one of them has none).
fn block_ends(p: &Program) -> Vec<Option<BTreeMap<Reg, Option<Value>>>> {
    let mut ends: Vec<Option<BTreeMap<Reg, Option<Value>>>> = vec![None; p.blocks.len()];
    let mut work: Vec<usize> = (0..p.blocks.len()).rev().collect();
    while let Some(b) = work.pop() {
        let block = &p.blocks[b];
        let preds: Vec<usize> = block.preds.iter().copied().filter(|&q| ends[q].is_some()).collect();
        if b != 0 && preds.is_empty() {
            continue;
        }
        let mut at: BTreeMap<Reg, Option<Value>> = match b {
            0 => p.inputs.iter().map(|&(r, v)| (r, Some(v))).collect(),
            _ => agreed(preds.iter().filter_map(|&q| ends[q].as_ref())),
        };
        at.extend(block.phis.iter().map(|x| (x.reg, Some(x.value))));
        for inst in &block.insts {
            at.extend(inst.writes.iter().map(|&(r, v)| (r, Some(v))));
        }
        if ends[b].as_ref() != Some(&at) {
            ends[b] = Some(at);
            work.extend(block.exit.successors().iter().copied());
        }
    }
    ends
}

fn agreed<'a>(ways: impl Iterator<Item = &'a BTreeMap<Reg, Option<Value>>>) -> BTreeMap<Reg, Option<Value>> {
    let ways: Vec<_> = ways.collect();
    let regs: HashSet<Reg> = ways.iter().flat_map(|w| w.keys().copied()).collect();
    regs.into_iter()
        .map(|r| {
            let first = ways[0].get(&r).copied().flatten();
            (r, first.filter(|_| ways.iter().all(|w| w.get(&r).copied().flatten() == first)))
        })
        .collect()
}

/// The SSA view from E, and the value of every register there.
fn from_entry<'a>(p: &'a Program, w: &[bool], e: usize) -> Option<(Ssa<'a>, BTreeMap<Reg, Option<Value>>)> {
    let relative = |i: &Inst| i.name().starts_with("v_movreld") || i.name().starts_with("v_movrelsd");
    if p.wave64 || p.blocks.iter().any(|b| b.insts.iter().any(relative)) {
        return None;
    }
    let ends = block_ends(p);
    let outside: Vec<usize> = (0..p.blocks[e].preds.len()).filter(|&n| !w[p.blocks[e].preds[n]]).collect();
    let mut at = agreed(outside.iter().filter_map(|&n| ends[p.blocks[e].preds[n]].as_ref()));
    for phi in &p.blocks[e].phis {
        let mut args = outside.iter().filter_map(|&n| phi.args.get(n).copied());
        let first = args.next();
        at.insert(phi.reg, first.filter(|&f| args.all(|a| a == f)));
    }
    let entry = at.get(&Reg::S(EXEC)).copied().flatten()?;
    let mut defs = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        defs.extend(block.phis.iter().map(|x| (x.value, Def::Phi(b, &x.args[..]))));
        for inst in &block.insts {
            defs.extend(inst.writes.iter().map(|&(_, v)| (v, Def::Inst(b, inst))));
        }
    }
    let nonzero = nonzero_at(p, w, e, &defs);
    Some((Ssa { p, e, entry, defs, nonzero }, at))
}

/// The masks that are not 0 at E: compared with 0 by a branch of the straight code before E
/// that leaves it where they are, and the sides of those that are an `and`.
fn nonzero_at(p: &Program, w: &[bool], e: usize, defs: &HashMap<Value, Def>) -> HashSet<Value> {
    let mut chain = before(p, w, e);
    chain.push(e);
    let mut work = Vec::new();
    for pair in chain.windows(2) {
        let block = &p.blocks[pair[0]];
        let Exit::Branch { not_taken, taken } = block.exit else { continue };
        if not_taken != pair[1] || taken == pair[1] {
            continue;
        }
        let mut last = block.insts.iter().rev();
        if last.next().is_none_or(|b| b.name() != "s_cbranch_scc1") {
            continue;
        }
        let Some(compare) = block.insts.iter().rev().find(|i| i.write(Reg::Scc).is_some()) else { continue };
        let Fields::Sop { src, .. } = &compare.fields else { continue };
        if compare.name() == "s_cmp_eq_u32" && src.get(1).and_then(super::body::constant) == Some(0) {
            work.extend(src.first().and_then(|o| value_of(compare, o)));
        }
    }
    let mut found = HashSet::new();
    while let Some(v) = work.pop() {
        if !found.insert(v) {
            continue;
        }
        let Some(&Def::Inst(_, inst)) = defs.get(&v) else { continue };
        let Fields::Sop { src, .. } = &inst.fields else { continue };
        if inst.name() == "s_and_b32" || inst.name() == "s_mov_b32" {
            work.extend(src.iter().filter_map(|o| value_of(inst, o)));
        }
    }
    found
}

/// The registers of which every lane entering the walk `w` at block `e` holds a root.
pub(super) fn at_entry(p: &Program, w: &[bool], e: usize) -> Vec<(Reg, Held)> {
    let Some((ssa, at)) = from_entry(p, w, e) else { return Vec::new() };
    let mut held: Vec<(Reg, Held)> = at
        .into_iter()
        .filter(|(r, _)| !matches!(r, Reg::Scc))
        .filter_map(|(r, v)| Some((r, ssa.root(r, v?, ssa.entry, 64)?.0)))
        .collect();
    held.sort_by_key(|x| x.0);
    held
}

/// Those of `masks` that provably hold, at E, every lane entering the walk.
pub(super) fn holding_entry(p: &Program, w: &[bool], e: usize, masks: impl Iterator<Item = Reg>) -> Vec<Reg> {
    let Some((ssa, at)) = from_entry(p, w, e) else { return Vec::new() };
    masks.filter(|m| at.get(m).copied().flatten().is_some_and(|v| ssa.holds(v, ssa.entry))).collect()
}

#[cfg(test)]
#[path = "entry_values_tests.rs"]
mod tests;
