//! Keeps the vector instructions of one lane guard together.
//!
//! The emitter puts each vector instruction EXEC does not cover (its guard,
//! [`crate::structure::Structured::guards`]) under an
//! `if (lane in EXEC)`, shares that selection between neighbours, and closes
//! it at the first scalar instruction, which every lane runs. The console's
//! scheduler interleaves the two freely, so one region is opened, closed and
//! opened again. [`coalesce`] moves such a scalar instruction above the run
//! it interrupts when nothing it reads or writes is read or written there:
//! each register then sees its accesses in the same order as before.
//!
//! Only register-to-register SALU moves ([`movable`]); memory, messages,
//! mode registers, EXEC writers and branches stay where they are, and so
//! does every vector instruction relative to the others.

use crate::gfx10::Fields;
use crate::ir::{Inst, Program, Reg, Value};
use crate::structure::{Bool, structure};

/// SALU whose whole effect is the registers its [`Inst`] lists.
fn movable(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Sop { .. })
        && matches!(
            inst.name(),
            "s_mov_b32"
                | "s_mov_b64"
                | "s_movk_i32"
                | "s_add_i32"
                | "s_add_u32"
                | "s_addc_u32"
                | "s_sub_i32"
                | "s_sub_u32"
                | "s_addk_i32"
                | "s_mul_i32"
                | "s_mulk_i32"
                | "s_mul_hi_u32"
                | "s_mul_hi_i32"
                | "s_lshl_b32"
                | "s_lshr_b32"
                | "s_ashr_i32"
                | "s_and_b32"
                | "s_and_b64"
                | "s_or_b32"
                | "s_or_b64"
                | "s_xor_b32"
                | "s_xor_b64"
                | "s_andn2_b32"
                | "s_andn2_b64"
                | "s_not_b32"
                | "s_min_i32"
                | "s_min_u32"
                | "s_max_i32"
                | "s_max_u32"
                | "s_bfe_i32"
                | "s_bfe_u32"
                | "s_abs_i32"
                | "s_cselect_b32"
        )
}

/// A set of registers: SGPR codes, SCC, VGPRs.
#[derive(Default, Clone, Copy)]
struct Regs([u64; 7]);

impl Regs {
    fn bit(reg: Reg) -> (usize, u64) {
        let i = match reg {
            Reg::S(c) => usize::from(c),
            Reg::Scc => 128,
            Reg::V(r) => 129 + usize::from(r),
        };
        (i / 64, 1 << (i % 64))
    }

    fn add(&mut self, list: &[(Reg, Value)]) {
        for &(reg, _) in list {
            let (word, bit) = Self::bit(reg);
            self.0[word] |= bit;
        }
    }

    fn meets(&self, list: &[(Reg, Value)]) -> bool {
        list.iter().any(|&(reg, _)| {
            let (word, bit) = Self::bit(reg);
            self.0[word] & bit != 0
        })
    }
}

/// The vector instructions seen since the run began, under one guard.
struct Run {
    /// Where the next instruction moved out of the run goes.
    start: usize,
    guard: Bool,
    reads: Regs,
    writes: Regs,
}

/// Reorders each block of `p` where that lets two guarded vector instructions
/// share their selection; returns how many instructions moved. Nothing else
/// moves: a program with no such pair is left as it is (and is not
/// structured here at all).
pub fn coalesce(p: &mut Program) -> usize {
    let interrupted = p.blocks.iter().any(|b| {
        b.insts
            .windows(2)
            .any(|w| movable(&w[1]) && matches!(w[0].fields, Fields::Valu(_)))
    });
    if !interrupted {
        return 0;
    }
    // A program that does not structure is refused later, unchanged.
    let Ok(st) = structure(p) else { return 0 };
    let mut moved = 0;
    for (block, guards) in p.blocks.iter_mut().zip(&st.guards) {
        let mut run: Option<Run> = None;
        // Scalar instructions since the run's last vector one that may move.
        let mut waiting: Vec<usize> = Vec::new();
        // Instructions up to `i` have only been permuted, and `guards[i]` is
        // still that of the instruction at `i`: rotations end before it.
        for (i, &guard) in guards.iter().enumerate() {
            let inst = &block.insts[i];
            if movable(inst) {
                match &run {
                    Some(r)
                        if !r.writes.meets(&inst.reads)
                            && !r.writes.meets(&inst.writes)
                            && !r.reads.meets(&inst.writes) =>
                    {
                        waiting.push(i);
                    }
                    _ => {
                        run = None;
                        waiting.clear();
                    }
                }
                continue;
            }
            let guard = match (&inst.fields, guard) {
                (Fields::Valu(_), Some(g)) => g,
                _ => {
                    run = None;
                    waiting.clear();
                    continue;
                }
            };
            match &mut run {
                Some(r) if r.guard == guard => {
                    // The run goes on: what interrupted it moves above it, in order.
                    for &at in &waiting {
                        block.insts[r.start..=at].rotate_right(1);
                        r.start += 1;
                        moved += 1;
                    }
                }
                _ => run = Some(Run { start: i, guard, reads: Regs::default(), writes: Regs::default() }),
            }
            waiting.clear();
            if let Some(r) = &mut run {
                r.reads.add(&block.insts[i].reads);
                r.writes.add(&block.insts[i].writes);
            }
        }
    }
    moved
}

#[cfg(test)]
mod tests;
