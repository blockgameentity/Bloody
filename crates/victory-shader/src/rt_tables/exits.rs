//! The exit rule of [`super::Ends::Approximate`]: the walk ends a lane only where its stack
//! is empty, at its own commit, or at the accepted limits ([`super::limits`]).
//!
//! The 32-bit walk keeps two masks of the lanes still in it: the top level's, which a popped
//! stack entry is filtered by, and the bottom level loop's, which keeps that loop running.
//! One lane is run from E, path by path, in both, under these assumptions: it never commits
//! (every commit select's mask has the other bit), it is under the pass budget (the counter
//! of a budget compare reads 0) and the stack is never empty (`x < 1` outside the bottom loop
//! is false in every lane). Then:
//!
//! - it must never reach X;
//! - no write may take it out of a mask it is in, except out of the bottom loop's mask where
//!   its own bottom-level node is empty (`x < 1` inside that loop, taken both ways);
//! - at every stack pop it must be in the top level's mask (one made before the walk has
//!   to hold the entry lanes provably), and at the bottom level
//!   node test in the bottom loop's.
//!
//! **Not proven:** that the wave-wide walk visits every child each lane's node test hit (the
//! masks a stack entry carries, the children chosen for the wave, the bottom level's short
//! stack with its way back over parent nodes). A lane missing from an entry is not seen here.

use std::collections::{HashMap, HashSet};

use super::entry_values::holding_entry;
use super::stop::{Known, step, successors};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC};

/// One commit select's mask: the instruction that makes it, the mask, its bit of a
/// committing lane.
pub(super) type Commit = ((usize, usize), Reg, bool);

/// The blocks of the natural loops of `w` entered at `e` that hold `with` and not `without`.
fn loops_around(p: &Program, w: &[bool], e: usize, with: usize, without: usize) -> Vec<bool> {
    // Back edges of a depth-first walk from E.
    let (mut seen, mut on_path) = (vec![false; p.blocks.len()], vec![false; p.blocks.len()]);
    let mut latches = Vec::new();
    let mut path = vec![(e, 0)];
    (seen[e], on_path[e]) = (true, true);
    while let Some(&mut (b, ref mut next)) = path.last_mut() {
        let successors = p.blocks[b].exit.successors();
        let Some(&s) = successors.get(*next) else {
            on_path[b] = false;
            path.pop();
            continue;
        };
        *next += 1;
        if !w[s] {
            continue;
        }
        if on_path[s] {
            latches.push((b, s));
        } else if !seen[s] {
            (seen[s], on_path[s]) = (true, true);
            path.push((s, 0));
        }
    }
    let holds = |body: &[bool], offset: usize| {
        p.blocks.iter().zip(body).any(|(b, &x)| x && b.insts.iter().any(|i| i.machine.offset == offset))
    };
    let mut found = vec![false; p.blocks.len()];
    for (latch, head) in latches {
        let mut body = vec![false; p.blocks.len()];
        body[head] = true;
        let mut work = vec![latch];
        while let Some(b) = work.pop() {
            if !std::mem::replace(&mut body[b], true) {
                work.extend(p.blocks[b].preds.iter().copied().filter(|&q| w[q]));
            }
        }
        if holds(&body, with) && !holds(&body, without) {
            found.iter_mut().zip(body).for_each(|(f, x)| *f |= x);
        }
    }
    found
}

fn scalar(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Scalar { code, .. } => Some(code),
        _ => None,
    }
}

/// The mask the bottom loop runs on: what `s_andn2 m, m, exec` leaves in SCC at a back branch.
fn bottom_mask(p: &Program, bottom: &[bool]) -> Option<Reg> {
    let mut found = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| bottom[*b]) {
        let Some(branch) = block.insts.last() else { continue };
        if !branch.name().starts_with("s_cbranch_scc") {
            continue;
        }
        let Some(by) = p.blocks[b].insts.iter().rev().find(|i| i.write(Reg::Scc).is_some()) else { continue };
        let Fields::Sop { src, dst: Some(dst), .. } = &by.fields else { continue };
        let (m, exec) = (src.first().and_then(scalar), src.get(1).and_then(scalar));
        if by.name().starts_with("s_andn2") && m.is_some() && m == scalar(dst) && exec == Some(EXEC) {
            found.insert(m?);
        }
    }
    let mut found = found.into_iter();
    let one = found.next()?;
    found.next().is_none().then_some(Reg::S(one))
}

/// The stack pops' filter: `v_and_b32 v, m, v` in a block after the entry is read.
fn pops(p: &Program, w: &[bool]) -> HashMap<usize, Reg> {
    let mut found = HashMap::new();
    for (_, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        let mut read = Vec::new();
        for inst in &block.insts {
            if inst.name().starts_with("ds_read2") {
                read.extend(inst.writes.iter().map(|x| x.0));
            }
            if inst.name() == "v_and_b32"
                && let Fields::Valu(v) = &inst.fields
                && let [a, b, ..] = &v.src[..]
            {
                for (mask, entry) in [(a, b), (b, a)] {
                    if let (Some(m), Operand::Vector { reg, .. }) = (scalar(mask), entry)
                        && read.contains(&Reg::V(*reg))
                    {
                        found.insert(inst.machine.offset, Reg::S(m));
                    }
                }
            }
        }
    }
    found
}

/// Whether `inst` compares a value as `x < 1`.
fn below_one(inst: &Inst) -> bool {
    const ONE: Operand = Operand::Const(129);
    match &inst.fields {
        Fields::Valu(v) => match inst.name() {
            "v_cmp_gt_i32" => v.src.first() == Some(&ONE),
            "v_cmp_lt_i32" => v.src.get(1) == Some(&ONE),
            _ => false,
        },
        Fields::Sop { src, .. } => inst.name() == "s_cmp_lt_i32" && src.get(1) == Some(&ONE),
        _ => false,
    }
}

/// The counter a pass-budget compare reads.
fn counter(inst: &Inst) -> Option<Reg> {
    super::limits::is_passes(inst).then(|| {
        inst.reads[..inst.src_reads].first().map(|r| r.0)
    })?
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct State {
    known: Known,
    /// The lane's last bottom-level node compare found the node empty.
    empty: bool,
    /// No lane of the wave has its VCC bit: a stack-empty compare was the last to write it.
    vcc_none: bool,
}

/// The most states of one block the run follows.
const STATES: usize = 4096;

struct Run<'a> {
    p: &'a Program,
    bottom: Vec<bool>,
    top_mask: HashSet<Reg>,
    bottom_mask: Reg,
    bottom_test: usize,
    pops: HashMap<usize, Reg>,
    commits: &'a [Commit],
}

impl Run<'_> {
    /// Runs one instruction; what it may leave, each with the lane's EXEC bit known.
    fn inst(&self, (b, i): (usize, usize), mut state: State) -> Result<Vec<State>, String> {
        let p = self.p;
        let inst = &p.blocks[b].insts[i];
        let exec = Reg::S(EXEC);
        let live = state.known.get(&exec) == Some(&1);
        if let Some(&mask) = self.pops.get(&inst.machine.offset)
            && state.known.get(&mask) != Some(&1)
        {
            return Err(format!(
                "exit rule: at the stack pop {:#x} the lane may be out of the live mask",
                inst.machine.offset
            ));
        }
        // (else a later drop from the bottom loop's mask would go unseen)
        if inst.machine.offset == self.bottom_test && live && !state.empty && state.known.get(&self.bottom_mask) != Some(&1) {
            return Err(format!(
                "exit rule: at the bottom node test {:#x} the lane may be out of the loop's mask",
                inst.machine.offset
            ));
        }
        let masks: Vec<(Reg, bool)> = self
            .top_mask
            .iter()
            .map(|&m| (m, false))
            .chain(self.bottom[b].then_some((self.bottom_mask, true)))
            .filter(|(m, _)| inst.write(*m).is_some() && state.known.get(m) == Some(&1))
            .collect();
        let empty_compare = below_one(inst);
        if let Some(counter) = counter(inst) {
            // (under the budget: the counter reads 0)
            let held = state.known.insert(counter, 0);
            step(p.wave64, &mut state.known, inst);
            match held {
                Some(v) => state.known.insert(counter, v),
                None => state.known.remove(&counter),
            };
        } else {
            step(p.wave64, &mut state.known, inst);
        }
        // What `step` leaves out: SCC and the wave-wide VCC.
        if let Some(Reg::S(m)) = inst.writes.iter().map(|w| w.0).find(|r| matches!(r, Reg::S(_)))
            && inst.write(Reg::Scc).is_some()
            && state.known.get(&Reg::S(m)) == Some(&1)
        {
            // (a mask with this lane in it is not zero)
            state.known.insert(Reg::Scc, 1);
        }
        if inst.write(Reg::S(VCC)).is_some() {
            state.vcc_none = false;
        }
        let mut out = Vec::new();
        if empty_compare && self.bottom[b] && live {
            for bit in [0, 1] {
                let mut next = state.clone();
                for &(r, _) in &inst.writes {
                    next.known.insert(r, bit);
                }
                next.empty = bit == 1;
                out.push(next);
            }
        } else {
            if empty_compare && !self.bottom[b] {
                for &(r, _) in &inst.writes {
                    state.known.insert(r, 0);
                    state.vcc_none |= r == Reg::S(VCC);
                }
            }
            out.push(state);
        }
        for &(_, mask, bit) in self.commits.iter().filter(|c| c.0 == (b, i)) {
            out.iter_mut().for_each(|s| {
                s.known.insert(mask, u32::from(!bit));
            });
        }
        // EXEC unknown: both ways, and a mask moved into EXEC is EXEC.
        let mut forked = Vec::new();
        for state in out {
            if state.known.contains_key(&exec) {
                forked.push(state);
                continue;
            }
            for bit in [0, 1] {
                let mut next = state.clone();
                next.known.insert(exec, bit);
                if let Fields::Sop { src, .. } = &inst.fields
                    && inst.name().starts_with("s_mov")
                    && let Some(code) = src.first().and_then(scalar)
                {
                    next.known.insert(Reg::S(code), bit);
                }
                forked.push(next);
            }
        }
        for &(mask, of_bottom) in &masks {
            if forked.iter().any(|s| s.known.get(&mask) != Some(&1) && !(of_bottom && s.empty)) {
                return Err(format!(
                    "exit rule: {:#x} may take a lane that has not committed out of the walk",
                    inst.machine.offset
                ));
            }
        }
        Ok(forked)
    }

    fn successors(&self, b: usize, state: &State) -> Vec<usize> {
        let block = &self.p.blocks[b];
        if let Exit::Branch { taken, not_taken } = &block.exit
            && let Some(branch) = block.insts.last()
        {
            let scc = state.known.get(&Reg::Scc).copied();
            let vcc = match state.known.get(&Reg::S(VCC)) {
                Some(1) => Some(true),
                _ => state.vcc_none.then_some(false),
            };
            let taken_if = match branch.name() {
                "s_cbranch_scc0" => scc.map(|x| x == 0),
                "s_cbranch_scc1" => scc.map(|x| x == 1),
                "s_cbranch_vccz" => vcc.map(|any| !any),
                "s_cbranch_vccnz" => vcc,
                _ => None,
            };
            if let Some(t) = taken_if {
                return vec![if t { *taken } else { *not_taken }];
            }
        }
        successors(block, &state.known)
    }
}

/// Refuses a walk `w` entered at block `e`, left for `x`, that can end a lane otherwise than
/// the rule says; the offset is that of the instruction or branch that does.
pub(super) fn check(
    p: &Program,
    w: &[bool],
    (e, x): (usize, usize),
    (test, bottom_test): (usize, usize),
    commits: &[Commit],
) -> Result<(), String> {
    if commits.is_empty() || commits.iter().any(|c| c.0.0 >= p.blocks.len()) {
        return Err("exit rule: a commit select's mask is not found".into());
    }
    let bottom = loops_around(p, w, e, bottom_test, test);
    let Some(bottom_mask) = bottom_mask(p, &bottom) else {
        return Err("exit rule: the bottom level loop keeps no one mask of its lanes".into());
    };
    let pops = pops(p, w);
    if pops.is_empty() {
        return Err("exit rule: no stack pop filters by a live mask".into());
    }
    let top_mask: HashSet<Reg> = pops.values().copied().collect();
    let run = Run { p, bottom, top_mask, bottom_mask, bottom_test, pops, commits };
    let mut known = Known::from([(Reg::S(EXEC), 1)]);
    // (a mask made before the walk counts only where it provably holds the entry lanes;
    // one the walk makes itself is followed from where it does)
    let held = holding_entry(p, w, e, run.top_mask.iter().copied());
    known.extend(held.into_iter().map(|m| (m, 1)));
    let start = State { known, empty: false, vcc_none: false };
    let mut entered: HashMap<usize, HashSet<State>> = HashMap::new();
    let mut work = vec![(e, 0, start)];
    while let Some((b, from, mut state)) = work.pop() {
        let mut forked = false;
        for i in from..p.blocks[b].insts.len() {
            let mut next = run.inst((b, i), state)?;
            state = next.pop().ok_or("exit rule: no state")?;
            if !next.is_empty() {
                next.push(state.clone());
                work.extend(next.into_iter().map(|s| (b, i + 1, s)));
                forked = true;
                break;
            }
        }
        if forked {
            continue;
        }
        for s in run.successors(b, &state) {
            if s == x {
                let at = p.blocks[b].insts.last().map_or(p.blocks[b].offset, |i| i.machine.offset);
                return Err(format!("exit rule: the walk can end at {at:#x} with its stack not empty"));
            }
            if !w[s] {
                continue;
            }
            let seen = entered.entry(s).or_default();
            if seen.len() > STATES {
                return Err("exit rule: too many states to follow".into());
            }
            if seen.insert(state.clone()) {
                work.push((s, 0, state.clone()));
            }
        }
    }
    Ok(())
}
