//! Registers that start as 0 in the halves of a split console wave.
//!
//! RDNA2 ISA, "Initial wave state": an SGPR the hardware does not load holds no defined value, but it is one register
//! of one wave: all 64 lanes read the same word. Here each 32-lane half has a variable of its own, and one read before
//! any store is undefined, a word a half. The exact plan (`lane_exact`, `lane_agree`) takes a scalar for the wave's:
//! a loop bounded by such a word could go round a different number of times in each half and hang the card in the
//! barrier inside it (Xid 109). 0 is a word the console could have held, and both halves have it.
//!
//! No switch: the old code is undefined, not another answer. EXEC is seeded by `Emitter::seed_exec`.
//!
//! `VICTORY_UNSET_VGPR` (default on since 2026-12-27, `=0` off; keyed): in compute programs a VGPR that another lane
//! reads starts as 0 too. DPP with `fi`, `v_readlane`, `v_permlane` and `ds_swizzle` take a lane's register whatever
//! EXEC holds; a lane that never wrote it (a pixel past the picture's edge in `CS_AlphaTransmissionDepthTileGeneration
//! Mip25`, whose tile maximum went over all 64) gave the console what was left in the register file, and gives us an
//! undefined value, which reached the stored tile. 0 is a word the console could have held.

use std::collections::HashSet;

use victory_shader::gfx10::{Dpp, Fields};
use victory_shader::ir::{EXEC, Inst, Program, Reg};
use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::{Emitter, lane_free, wave};

/// The registers whose variable starts as 0: those, and the lane-free chains' (`lane_free::dsts`). A user or system
/// SGPR is no such register, also where the program has no root parameter for it: the hardware loads it.
pub(super) fn starts_zero(program: &NativeProgram, ir: &Program, host_lanes: u32) -> HashSet<Reg> {
    let mut regs = lane_free::dsts(ir);
    let StageIo::Cs(cs) = &program.io else { return regs };
    if program.stage == HwStage::Cs && super::switch::default_on("VICTORY_UNSET_VGPR") {
        let read = ir.blocks.iter().flat_map(|b| &b.insts).filter(|i| reads_any_lane(i)).flat_map(|i| &i.reads);
        regs.extend(read.map(|r| r.0).filter(|r| matches!(r, Reg::V(_))));
    }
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

/// Whether `inst` reads a VGPR of another lane, in EXEC or not.
fn reads_any_lane(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => match v.dpp {
            Some(Dpp::Row { fi, .. } | Dpp::Lanes { fi, .. }) => fi,
            None => name == "v_readlane_b32" || name.starts_with("v_permlane"),
        },
        _ => name == "ds_swizzle_b32",
    }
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
