//! LDS in which every lane has slots of its own: the traversal stack of the inline ray queries.
//!
//! `v36 = lane * 4` and a level is 256 bytes, so level `n` of a lane lies at `lane * 4 + 256 * n`: what the program
//! adds to or cuts from the address never moves its low byte, and in a workgroup of one console wave (64 lanes of a
//! dword) no other lane's address has the same one. No lane then waits for another lane's write, so no LDS phase of
//! the program needs a barrier, nor a skip around it an exchange to put one there. `CS_CollisionRaytraced`
//! (`7428c92024b0f938`) had seven of them for it under `VICTORY_LDS_NO_SKIP=1`: 0.020 -> 0.030 ms a bind (`w362`).
//!
//! Proved over the values as a lane sees them: an instruction the lane may be left out of (a guard) also needs the
//! register's old value to be such an address, unless what brings a lane to the use puts it under that guard: the
//! guard's words are then the ones the lane had there, as the instruction dominates its use.

use std::collections::{HashMap, HashSet};

use victory_shader::gfx10::{Fields, Operand, Valu};
use victory_shader::ir::{Inst, Program, Reg, Value};
use victory_shader::structure::{Bool, LaneExit, Structured};

use super::lds_barrier::lds_access;

#[derive(Clone, Copy)]
enum Def {
    Phi(usize, usize),
    Inst(usize, usize),
}

/// What a value is in every lane that made it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    /// The lane's index in the wave.
    Lane,
    /// Its low byte is 4 * the lane's index.
    Slot,
}

/// Where a value is used: the block, and what more holds in a lane that uses it (a guard, or the way out of the
/// block its branch takes).
type At = (usize, Option<(Bool, bool)>);

struct Proof<'a> {
    p: &'a Program,
    st: &'a Structured,
    defs: HashMap<Value, Def>,
    /// Asked before: true until some value fails, which ends the proof.
    seen: HashSet<(Value, Kind, At)>,
}

/// Whether every LDS access of the program is to a dword of the lane's own. The caller knows that the workgroup is
/// one console wave of 64 lanes.
pub(super) fn own_slots(p: &Program, st: &Structured) -> bool {
    let mut defs = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        defs.extend(blk.phis.iter().enumerate().map(|(k, f)| (f.value, Def::Phi(b, k))));
        for (k, inst) in blk.insts.iter().enumerate() {
            defs.extend(inst.writes.iter().map(|w| (w.1, Def::Inst(b, k))));
        }
    }
    let mut proof = Proof { p, st, defs, seen: HashSet::new() };
    (0..p.blocks.len()).all(|b| {
        p.blocks[b].insts.iter().enumerate().all(|(k, inst)| lds_access(inst).is_none() || proof.access(b, k, inst))
    })
}

impl Proof<'_> {
    fn access(&mut self, b: usize, k: usize, inst: &Inst) -> bool {
        let Fields::Ds { addr: Some(Operand::Vector { reg, .. }), offset0: 0, gds: false, .. } = &inst.fields else {
            return false;
        };
        // One dword at the address and a whole number of levels (`offset1` is the offset's high byte).
        let dword = inst.name().ends_with("_b32") || inst.name().ends_with("_u32") || inst.name().ends_with("_i32");
        let one = !inst.name().contains("2_") && !inst.name().contains("2st64") && !inst.name().contains("addtid");
        let at = (b, self.guard(b, k).map(|g| (g, true)));
        dword && one && inst.read(Reg::V(*reg)).is_some_and(|v| self.is(v, Kind::Slot, at))
    }

    fn guard(&self, b: usize, k: usize) -> Option<Bool> {
        self.st.guards.get(b).and_then(|g| g.get(k)).copied().flatten()
    }

    /// Whether a lane at `at` may have been left out by `guard`.
    fn left_out(&self, guard: Option<Bool>, at: At) -> bool {
        guard.is_some_and(|g| {
            let known: Vec<(Bool, bool)> = [(self.st.reach[at.0], true), (g, false)].into_iter().chain(at.1).collect();
            self.st.bools.meet(&known)
        })
    }

    /// The end of block `q`, in the lanes that go on to `to`.
    fn way(&self, q: usize, to: usize) -> At {
        match self.st.exits[q] {
            LaneExit::Branch { when, taken, not_taken } if taken != not_taken => (q, Some((when, taken == to))),
            _ => (q, None),
        }
    }

    fn is(&mut self, v: Value, kind: Kind, at: At) -> bool {
        if !self.seen.insert((v, kind, at)) {
            return true;
        }
        let p = self.p;
        match self.defs.get(&v) {
            Some(&Def::Phi(b, k)) => {
                let blk = &p.blocks[b];
                blk.preds.iter().zip(&blk.phis[k].args).all(|(&q, &a)| {
                    let way = self.way(q, b);
                    self.is(a, kind, way)
                })
            }
            Some(&Def::Inst(b, k)) => {
                let inst = &p.blocks[b].insts[k];
                let guard = self.guard(b, k);
                let Some(&(reg, _)) = inst.writes.iter().find(|w| w.1 == v) else { return false };
                let old_shows = self.left_out(guard, at);
                // A destination that is also a source is listed with the sources.
                let old = || inst.read(reg);
                self.made(inst, kind, (b, guard.map(|g| (g, true)))) && (!old_shows || old().is_some_and(|o| self.is(o, kind, at)))
            }
            None => false,
        }
    }

    /// Whether the lanes that run `inst` get such a value from it.
    fn made(&mut self, inst: &Inst, kind: Kind, at: At) -> bool {
        let Fields::Valu(v) = &inst.fields else { return false };
        if v.sdwa.is_some() || v.dpp.is_some() || v.clamp || v.neg != 0 || v.abs != 0 || v.omod != 0 {
            return false;
        }
        let mut of = |k: usize, kind: Kind| match v.src[k] {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).is_some_and(|x| self.is(x, kind, at)),
            _ => false,
        };
        let low = |k: usize| constant(v.src[k]).map(|c| c & 0xff);
        match (inst.name(), kind) {
            ("v_mov_b32", _) => of(0, kind),
            ("v_cndmask_b32", _) => of(0, kind) && of(1, kind),
            ("v_mbcnt_hi_u32_b32", Kind::Lane) => all_ones(v) && self.low_count(inst, v.src[1], at),
            ("v_lshlrev_b32", Kind::Slot) => constant(v.src[0]) == Some(2) && of(1, Kind::Lane),
            // What is masked, added or set leaves the low byte: it is a multiple of 4 below 256.
            ("v_and_b32", Kind::Slot) => {
                (0..2).any(|k| low(k).is_some_and(|c| c & 0xfc == 0xfc) && of(1 - k, Kind::Slot))
            }
            ("v_add_nc_u32" | "v_or_b32", Kind::Slot) => (0..2).any(|k| low(k) == Some(0) && of(1 - k, Kind::Slot)),
            ("v_and_or_b32", Kind::Slot) => (0..2).any(|k| low(k) == Some(0)) && of(2, Kind::Slot),
            ("v_bfe_u32", Kind::Slot) => {
                constant(v.src[1]) == Some(0) && constant(v.src[2]).is_some_and(|w| (8..32).contains(&w)) && of(0, Kind::Slot)
            }
            _ => false,
        }
    }

    /// Whether `op` is `v_mbcnt_lo_u32_b32(-1, 0)`, made by every lane that is at `at`.
    fn low_count(&self, inst: &Inst, op: Operand, at: At) -> bool {
        let Operand::Vector { reg, .. } = op else { return false };
        let Some(&Def::Inst(b, k)) = inst.read(Reg::V(reg)).and_then(|v| self.defs.get(&v)) else { return false };
        let (lo, guard) = (&self.p.blocks[b].insts[k], self.guard(b, k));
        let Fields::Valu(v) = &lo.fields else { return false };
        let plain = v.sdwa.is_none() && v.dpp.is_none() && !v.clamp;
        lo.name() == "v_mbcnt_lo_u32_b32"
            && plain
            && all_ones(v)
            && constant(v.src[1]) == Some(0)
            && !self.left_out(guard, at)
    }
}

fn all_ones(v: &Valu) -> bool {
    constant(v.src[0]) == Some(u32::MAX)
}

/// The word of an integer constant operand.
fn constant(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(code @ 128..=192) => Some(u32::from(code) - 128),
        Operand::Const(code @ 193..=208) => Some((192 - i32::from(code)) as u32),
        Operand::Literal(word) => Some(word),
        _ => None,
    }
}
