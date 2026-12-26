//! SGPR spill slots in VGPR lanes (`v_writelane_b32` / `v_readlane_b32` with a
//! constant lane on a VGPR nothing else touches) as function variables.
//!
//! The console compiler spills scalar registers into the lanes of one VGPR
//! (`v_writelane_b32 v111, s2, 2` ... `v_readlane_b32 s2, v111, 2`): the VGPR
//! is then an array of wave-uniform words indexed by a constant, written
//! whatever EXEC is. The translation keeps every SGPR as a per-invocation
//! variable, so the faithful form of such a slot is one more per-invocation
//! variable, stored and loaded like the SGPR it holds.
//!
//! Without the switch only the lanes `>= host_lanes` of a split wave64 (wave64 on a
//! 32-lane host) take that form (they have no host lane at all); the rest go
//! through `write_lane` (a select on "this invocation is lane k") and
//! `read_lane` (`OpGroupNonUniformShuffle` of lane k in the *own* subgroup).
//! That costs a shuffle per restore and a select per spill, and it is wrong in
//! two ways: on a split wave the upper subgroup's shuffle reads console lane
//! `32 + k`, which no `write_lane` ever wrote (`k < 32`), and on any host a
//! spill made inside a divergent region (`s_and_saveexec` on a per-lane test,
//! as `CS_SkyRadianceCache_Camera_Gather` does) is only written by invocation
//! k when k is active, and the shuffle then reads an inactive invocation (UB).
//!
//! `VICTORY_SPILL_LANES` (default on since 2026-12-25, `=0` off; keyed in both shader caches) gives
//! every constant lane of a pure spill VGPR the variable form, on every host
//! width and for wave32 programs too. On a 64-lane host (the Steam Deck) it
//! is the same rewrite: no exchange is needed there either. On by default for both reasons: `ffdf73bd` matches the
//! console with it and reads inactive lanes without, and `3036945a` is 22 % shorter.

//! `VICTORY_SPILL_MOVREL` (default on since 2026-12-27, `=0` off; keyed): `v_movrels_b32` and its kin name every
//! VGPR from their operand to the program's last one as read or written (`ir.rs`), so one of them made every spill
//! VGPR "touched" and all its slots lane operations again. For a saved EXEC that is wrong in every lane but one: the
//! register holds the lane's own bit, and a read of lane k gives all of them lane k's (`billboard_nobump:
//! CS_RaytracingResolve_*`, 650ebbd7 and eb745a0b, restored EXEC so). Only the registers an indexed move names itself
//! count now: the compiler puts no spilled SGPR into an array it indexes, and an index past the array is undefined.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Program, Reg};

use super::wave;

/// Whether `VICTORY_SPILL_LANES` is on (the default).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_SPILL_LANES")
}

/// An indexed VGPR move whose unnamed registers do not count (`VICTORY_SPILL_MOVREL`).
fn indexed_move(name: &str) -> bool {
    (name.starts_with("v_movrel") || name.starts_with("v_swaprel")) && super::switch::default_on("VICTORY_SPILL_MOVREL")
}

/// The `(vgpr, lane)` slots of `ir` that become function variables: the
/// constant lanes `v_writelane_b32` writes on a VGPR that only constant-lane
/// `v_writelane_b32` / `v_readlane_b32` touch. Without the switch, only the
/// lanes a split wave64 has no host lane for (`host_lanes..64`).
pub(crate) fn collect(ir: &Program, host_lanes: u32) -> victory_spirv::det::HashSet<(u8, u32)> {
    let all = enabled();
    collect_with(ir, host_lanes, all)
}

/// [`collect`] with the switch given (tests).
pub(crate) fn collect_with(ir: &Program, host_lanes: u32, all: bool) -> victory_spirv::det::HashSet<(u8, u32)> {
    let mut keys = victory_spirv::det::HashSet::default();
    let split = ir.wave64 && host_lanes < wave::CONSOLE_WAVE;
    if !all && !split {
        return keys;
    }
    let (first, end) = match (all, ir.wave64) {
        (true, true) => (0, wave::CONSOLE_WAVE),
        (true, false) => (0, 32),
        (false, _) => (host_lanes, wave::CONSOLE_WAVE),
    };
    let mut non_spill = [false; 256];
    for block in &ir.blocks {
        for inst in &block.insts {
            if matches!(inst.name(), "v_writelane_b32" | "v_readlane_b32") {
                if let Fields::Valu(v) = &inst.fields
                    && wave::constant_lane(v.src[1]).is_none()
                {
                    if let Some(Operand::Vector { reg, .. }) = v.dst {
                        non_spill[reg as usize] = true;
                    }
                    if let Operand::Vector { reg, .. } = v.src[0] {
                        non_spill[reg as usize] = true;
                    }
                }
                continue;
            }
            if indexed_move(inst.name())
                && let Fields::Valu(v) = &inst.fields
            {
                for op in v.dst.iter().chain(&v.src) {
                    if let Operand::Vector { reg, .. } = *op {
                        non_spill[reg as usize] = true;
                    }
                }
                continue;
            }
            for &(reg, _) in inst.reads.iter().chain(&inst.writes) {
                if let Reg::V(r) = reg {
                    non_spill[r as usize] = true;
                }
            }
        }
    }
    for block in &ir.blocks {
        for inst in &block.insts {
            if inst.name() != "v_writelane_b32" {
                continue;
            }
            if let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector { reg, .. }) = v.dst
                && !non_spill[reg as usize]
                && let Some(lane) = wave::constant_lane(v.src[1])
                && (first..end).contains(&lane)
            {
                keys.insert((reg, lane));
            }
        }
    }
    keys
}

/// Whether `inst` is a `v_readlane_b32` of one of `keys`' slots: a variable
/// load, not a cross-lane read, so it asks for no exchange plan.
pub(crate) fn reads_slot(inst: &victory_shader::ir::Inst, keys: &victory_spirv::det::HashSet<(u8, u32)>) -> bool {
    if keys.is_empty() || inst.name() != "v_readlane_b32" {
        return false;
    }
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    matches!(v.src[0], Operand::Vector { reg, .. }
        if wave::constant_lane(v.src[1]).is_some_and(|lane| keys.contains(&(reg, lane))))
}
