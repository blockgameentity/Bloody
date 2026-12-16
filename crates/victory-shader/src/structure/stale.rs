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
pub fn stale_skips(p: &Program, st: &Structured, as_word: &dyn Fn(Value) -> bool) -> Vec<Stale> {
    let skips: Vec<usize> =
        (0..p.blocks.len()).filter(|&b| mask_skip(p, b) && !st.wave_skips.contains_key(&b)).collect();
    if skips.is_empty() {
        return Vec::new();
    }
    let uses = Uses::new(p);
    skips.into_iter().filter_map(|b| region(p, st, &uses, as_word, b)).collect()
}

fn region(p: &Program, st: &Structured, uses: &Uses, as_word: &dyn Fn(Value) -> bool, b: usize) -> Option<Stale> {
    let Some(&LaneExit::Branch { when, taken, .. }) = st.exits.get(b) else { return None };
    if when == Bool::FALSE {
        return None;
    }
    let target = &p.blocks[taken];
    let edge = target.preds.iter().position(|&q| q == b)?;
    target.phis.iter().find_map(|phi| {
        let word = match phi.reg {
            Reg::Scc => true,
            Reg::S(c) => c != EXEC && c != EXEC + 1,
            _ => false,
        };
        // Same word on every way in: nothing in the region wrote it.
        if !word || phi.args.iter().all(|&a| a == phi.args[edge]) {
            return None;
        }
        if st.masks.contains_key(&phi.value) && as_word(phi.value) {
            return Some(Stale { block: b, reg: phi.reg, at: target.offset });
        }
        let at = first_use(p, st, uses, phi.value, &[(st.reach[b], true), (when, true)])?;
        Some(Stale { block: b, reg: phi.reg, at })
    })
}

/// The first use, as data, of `from` or of a scalar word made from it, in a lane for which
/// `stale` holds.
fn first_use(p: &Program, st: &Structured, uses: &Uses, from: Value, stale: &[(Bool, bool)]) -> Option<usize> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    // Once around a loop the conditions are an earlier trip's: any lane may be stale then.
    let mut work = vec![(from, false)];
    let mut seen = std::collections::HashSet::new();
    while let Some((v, around)) = work.pop() {
        // A lane mask is each lane's own bit, not a word of the wave.
        if is_mask(v) || !seen.insert((v, around)) {
            continue;
        }
        for &(b, phi, k) in uses.joins.get(&v).into_iter().flatten() {
            let back = p.blocks[p.blocks[b].preds[k]].offset >= p.blocks[b].offset;
            work.push((phi.value, around || back));
        }
        for &(b, i) in uses.readers.get(&v).into_iter().flatten() {
            let inst = &p.blocks[b].insts[i];
            let mut lanes = vec![(st.reach[b], true)];
            lanes.extend(st.guards[b][i].map(|g| (g, true)));
            if !around {
                lanes.extend_from_slice(stale);
            }
            if !st.bools.meet(&lanes) {
                continue;
            }
            let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. });
            if !scalar {
                return Some(inst.machine.offset);
            }
            // `s_cselect_b64` of a mask and the like: a lane mask made from the word is wrong in
            // the lane that uses it.
            if inst.writes.iter().any(|&(_, w)| is_mask(w)) {
                return Some(inst.machine.offset);
            }
            work.extend(inst.writes.iter().map(|&(_, w)| (w, around)));
        }
    }
    None
}
