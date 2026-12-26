//! Registers that start as 0 in the halves of a split console wave.
//!
//! RDNA2 ISA, "Initial wave state": an SGPR the hardware does not load holds no defined value, but it is one register
//! of one wave: all 64 lanes read the same word. Here each 32-lane half has a variable of its own, and one read before
//! any store is undefined, a word a half. The exact plan (`lane_exact`, `lane_agree`) takes a scalar for the wave's:
//! a loop bounded by such a word could go round a different number of times in each half and hang the card in the
//! barrier inside it (Xid 109). 0 is a word the console could have held, and both halves have it.
//!
//! No switch: the old code is undefined, not another answer. EXEC is seeded by `Emitter::seed_exec`.

use std::collections::HashSet;

use victory_shader::ir::{EXEC, Program, Reg};
use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::{Emitter, lane_free, wave};

/// The registers whose variable starts as 0: those, and the lane-free chains' (`lane_free::dsts`). A user or system
/// SGPR is no such register, also where the program has no root parameter for it: the hardware loads it.
pub(super) fn starts_zero(program: &NativeProgram, ir: &Program, host_lanes: u32) -> HashSet<Reg> {
    let mut regs = lane_free::dsts(ir);
    let StageIo::Cs(cs) = &program.io else { return regs };
    if program.stage == HwStage::Cs && ir.wave64 && host_lanes < wave::CONSOLE_WAVE {
        let unset = |r: &Reg| match *r {
            Reg::S(n) => n >= cs.initialized_sgprs() && n != EXEC && n != EXEC + 1,
            Reg::Scc => true,
            Reg::V(_) => false,
        };
        regs.extend(ir.inputs.iter().map(|i| i.0).filter(unset));
    }
    regs
}

impl Emitter<'_> {
    /// What the variable of `reg` starts as, if anything.
    pub(super) fn start_word(&self, b: &mut victory_spirv::builder::Builder, reg: Reg) -> Option<victory_spirv::module::Id> {
        self.starts_zero.contains(&reg).then(|| match reg {
            Reg::Scc => b.constant_bool(false),
            _ => b.constant_i32(0),
        })
    }
}
