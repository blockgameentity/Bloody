//! Whole-wave mode inside a region the wave skips when EXEC is empty.
//!
//! The console compiler brackets a wave-wide scan or reduction (`WaveActive*`,
//! `WavePrefix*`) with `s_or_saveexec_b64 sN, -1` ... `s_mov_b64 exec, sN`:
//! between the two every lane of the wave runs, whatever EXEC was. When that
//! sits inside a forward `s_cbranch_execz` ([`mask_skip`]) region, the console
//! runs the region in **every** lane as soon as one lane of the wave is in
//! EXEC, and skips it only when none is.
//!
//! The per-lane form ([`super::structure`]) turns that branch into each lane's
//! own `!exec`: a lane outside EXEC jumps over the region, so on the host the
//! whole-wave section runs only in the invocations that entered, and a scan or
//! a `v_readlane` of a lane that did not enter reads nothing (undefined in
//! SPIR-V) or a partial sum. [`super::structure_plan`] with [`whole_wave_skips`]
//! keeps such a branch the wave's: it is taken when no lane of the console
//! wave is in EXEC ([`super::Atom::WaveNone`], which the emitter computes across
//! the wave), every lane enters otherwise, and each instruction inside keeps
//! its own lane guard, so a lane outside EXEC changes nothing outside the
//! whole-wave section, as on the console.

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg};

use super::mask_skip;

/// When a branch that tests a lane mask is taken: with some lane of the console wave in the
/// mask, or with none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Taken {
    Any,
    None,
}

impl Taken {
    pub(crate) fn other(self) -> Self {
        if self == Self::Any { Self::None } else { Self::Any }
    }
}

/// Whether `inst` switches to whole-wave mode: EXEC := all lanes
/// (`s_or_saveexec_b32/_b64 sN, -1`, `s_mov_b32/_b64 exec, -1`).
pub fn is_whole_wave_switch(inst: &Inst) -> bool {
    let Fields::Sop { src, .. } = &inst.fields else { return false };
    inst.writes.iter().any(|(r, _)| *r == Reg::S(EXEC))
        && matches!(inst.name(), "s_or_saveexec_b32" | "s_or_saveexec_b64" | "s_mov_b32" | "s_mov_b64")
        && matches!(src.first(), Some(Operand::Const(193)))
}

/// The byte range `[from, to)` a [`mask_skip`] block `b` jumps over.
pub fn skip_range(p: &Program, b: usize) -> Option<(usize, usize)> {
    let Exit::Branch { taken, .. } = p.blocks[b].exit else { return None };
    Some((p.blocks[b].offset, p.blocks[taken].offset))
}

/// `(block, instruction)` of every whole-wave switch inside block `b`'s skipped region.
pub fn switches_in(p: &Program, b: usize) -> Vec<(usize, usize)> {
    let Some((from, to)) = skip_range(p, b) else { return Vec::new() };
    let mut out = Vec::new();
    for (k, blk) in p.blocks.iter().enumerate() {
        if blk.offset <= from || blk.offset >= to {
            continue;
        }
        out.extend(blk.insts.iter().enumerate().filter(|(_, i)| is_whole_wave_switch(i)).map(|(i, _)| (k, i)));
    }
    out
}

/// Per block: a [`mask_skip`] branch over a region that switches to whole-wave mode.
pub fn whole_wave_skips(p: &Program) -> Vec<bool> {
    (0..p.blocks.len()).map(|b| mask_skip(p, b) && !switches_in(p, b).is_empty()).collect()
}
