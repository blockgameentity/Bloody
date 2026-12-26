//! Scalar words a lane misses by skipping an `s_cbranch_execz` region on its own.
//!
//! The console runs scalar code for the wave: once one lane is in EXEC the region's scalar
//! writes happen, and every lane reads them afterwards (a first lane's value, a ballot's count,
//! a bit of a waterfall's bookkeeping). The per-lane form jumps the lanes outside EXEC over the
//! region, so those keep the word from before it. Where such a lane goes on to use the word
//! ([`stale_skips`]) the branch has to be the wave's ([`super::structure_plan`]'s `wave_skip`).
//!
//! Most scalar words that leave a region are read only by lanes that entered it (a constant
//! loaded on first use and read again in a nested region): the lane conditions say so, and those
//! regions keep their per-lane skip.
//!
//! `v_writelane_b32` is such a write too (it ignores EXEC, RDNA2 ISA): a scalar spilled in the region.

use super::*;
use crate::ir::Phi;

/// A use, in a lane that skipped region `block`, of a word the region wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stale {
    pub block: usize,
    /// The register at the region's end.
    pub reg: Reg,
    /// Offset of the instruction a stale lane uses the word in (of the region's end for a mask
    /// read as a number).
    pub at: usize,
}

/// Where each value is read: `(block, instruction)`, and the joins it enters.
struct Uses<'a> {
    readers: Map<Value, Vec<(usize, usize)>>,
    joins: Map<Value, Vec<(usize, &'a Phi, usize)>>,
}

impl<'a> Uses<'a> {
    fn new(p: &'a Program) -> Self {
        let (mut readers, mut joins) = (Map::<Value, Vec<_>>::default(), Map::<Value, Vec<_>>::default());
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for (k, &a) in phi.args.iter().enumerate() {
                    joins.entry(a).or_default().push((b, phi, k));
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.reads {
                    readers.entry(v).or_default().push((b, i));
                }
            }
        }
        Uses { readers, joins }
    }
}

/// The first stale use of every region of `p` whose skip is still each lane's own in `st`.
/// `as_word(v)`: the mask `v` (by its low dword) is read as a number somewhere, so each lane needs
/// the wave's word of it; any other mask is the lane's own bit, which skipping left alone.
/// `lanes`: VGPRs a region writes with `v_writelane_b32` count as well.
pub fn stale_skips(p: &Program, st: &Structured, as_word: &dyn Fn(Value) -> bool, lanes: bool) -> Vec<Stale> {
    let skips: Vec<usize> =
        (0..p.blocks.len()).filter(|&b| mask_skip(p, b) && !st.wave_skips.contains_key(&b)).collect();
    if skips.is_empty() {
        return Vec::new();
    }
    let uses = Uses::new(p);
    skips.into_iter().filter_map(|b| region(p, st, &uses, as_word, lanes, b)).collect()
}

fn region(p: &Program, st: &Structured, uses: &Uses, as_word: &dyn Fn(Value) -> bool, lanes: bool, b: usize) -> Option<Stale> {
    let Some(&LaneExit::Branch { when, taken, .. }) = st.exits.get(b) else { return None };
    if when == Bool::FALSE {
        return None;
    }
    let target = &p.blocks[taken];
    let edge = target.preds.iter().position(|&q| q == b)?;
    target.phis.iter().find_map(|phi| {
        let mut of = 0;
        let word = match phi.reg {
            Reg::Scc => true,
            Reg::S(c) => c != EXEC && c != EXEC + 1,
            Reg::V(_) if lanes => {
                of = lanes_written(p, p.blocks[b].offset, target.offset, phi.reg);
                of != 0
            }
            _ => false,
        };
        // Same word on every way in: nothing in the region wrote it.
        if !word || phi.args.iter().all(|&a| a == phi.args[edge]) {
            return None;
        }
        if st.masks.contains_key(&phi.value) && as_word(phi.value) {
            return Some(Stale { block: b, reg: phi.reg, at: target.offset });
        }
        let at = first_use(p, st, uses, (phi.value, of), &[(st.reach[b], true), (when, true)], lanes)?;
        Some(Stale { block: b, reg: phi.reg, at })
    })
}

/// The lane a `v_readlane_b32` / `v_writelane_b32` names, one bit; all of them when a register names it.
fn lane_bit(inst: &Inst) -> u64 {
    match &inst.fields {
        Fields::Valu(v) => match v.src.get(1) {
            Some(&Operand::Const(c @ 128..=191)) => 1 << (c - 128),
            _ => !0,
        },
        _ => !0,
    }
}

/// The lanes of `reg` that blocks between the offsets write with `v_writelane_b32`.
fn lanes_written(p: &Program, from: usize, to: usize, reg: Reg) -> u64 {
    p.blocks
        .iter()
        .filter(|k| k.offset > from && k.offset < to)
        .flat_map(|k| &k.insts)
        .filter(|i| i.name() == "v_writelane_b32" && i.writes.iter().any(|&(r, _)| r == reg))
        .fold(0, |all, i| all | lane_bit(i))
}

/// The first use, as data, of `from` or of a scalar word made from it, in a lane for which
/// `stale` holds. Of a vector register only the lanes of its mask count.
fn first_use(p: &Program, st: &Structured, uses: &Uses, from: (Value, u64), stale: &[(Bool, bool)], lanes_too: bool) -> Option<usize> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    // Once around a loop the conditions are an earlier trip's: any lane may be stale then.
    let mut work = vec![(from.0, from.1, false)];
    let mut seen = std::collections::HashSet::new();
    while let Some((v, of, around)) = work.pop() {
        // A lane mask is each lane's own bit, not a word of the wave.
        if is_mask(v) || !seen.insert((v, of, around)) {
            continue;
        }
        for &(b, phi, k) in uses.joins.get(&v).into_iter().flatten() {
            let back = p.blocks[p.blocks[b].preds[k]].offset >= p.blocks[b].offset;
            work.push((phi.value, of, around || back));
        }
        for &(b, i) in uses.readers.get(&v).into_iter().flatten() {
            let inst = &p.blocks[b].insts[i];
            let lane_op = lanes_too && matches!(inst.name(), "v_readlane_b32" | "v_writelane_b32");
            // The lanes of the result that hold the word: none, all but the one written now, or that one.
            let mut left = 0;
            if lane_op {
                let bit = lane_bit(inst);
                left = match (inst.name(), of) {
                    ("v_readlane_b32", o) if o != 0 && o & bit == 0 => continue,
                    ("v_readlane_b32", _) => 0,
                    (_, 0) => bit,
                    (_, o) if bit == !0 => o,
                    (_, o) if o & !bit == 0 => continue,
                    (_, o) => o & !bit,
                };
            }
            // Any other reader of a vector register takes the lane's own vector value: the compiler keeps no such value
            // in a register whose lanes it writes, so the register was used again since (the BVH walks' stacks).
            if of != 0 && !lane_op {
                continue;
            }
            let mut held = vec![(st.reach[b], true)];
            // (The console reads and writes a lane whatever EXEC holds.)
            if !lane_op {
                held.extend(st.guards[b][i].map(|g| (g, true)));
            }
            if !around {
                held.extend_from_slice(stale);
            }
            if !st.bools.meet(&held) {
                continue;
            }
            // A lane read or written hands the word on.
            let scalar = lane_op || matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. });
            if !scalar {
                return Some(inst.machine.offset);
            }
            // `s_cselect_b64` of a mask and the like: a lane mask made from the word is wrong in
            // the lane that uses it.
            if inst.writes.iter().any(|&(_, w)| is_mask(w)) {
                return Some(inst.machine.offset);
            }
            work.extend(inst.writes.iter().map(|&(_, w)| (w, left, around)));
        }
    }
    None
}
