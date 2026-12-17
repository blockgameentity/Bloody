//! A lane read into an SGPR (`v_readfirstlane_b32`, `v_readlane_b32`) gives every invocation
//! of the console wave the same word, EXEC or not.
//!
//! On the console a scalar register is the wave's: `v_readfirstlane_b32 s44, v114` writes s44
//! once, from the first lane in EXEC (lane 0 when EXEC is empty), and a scalar loop on s44 is
//! taken or left by the whole wave. In the translation every invocation runs the scalar code
//! with its own copy of the SGPRs, so a scalar value is only right if every invocation of the
//! wave computes the same one. A per-instruction lane guard (`guard.rs`) put the read *inside*
//! `if (lane in EXEC)`: an invocation outside EXEC skipped it, kept a stale s44, and a loop over
//! the mask's bits (`standard_vehicle_2lyr:CS_RaytracingResolve` e8304d77c6dc1a7d at `0x9d38`)
//! ran to `VICTORY_LOOP_LIMIT` in those invocations while the EXEC lanes left after a few
//! iterations (a warp held ~65k iterations per loop; `archdiff/tests_first_lane_loop.rs`).
//!
//! The read now runs outside the guard in every invocation that reaches the block, as the
//! collective instructions of a split wave do (`lane_rendezvous.rs`), with the guard's bit as
//! the lane's EXEC: `v_readfirstlane` is a shuffle from the lowest lane of the ballot of that bit
//! (lane 0 when it is empty, as the ISA says), `v_readlane` a shuffle from the named lane (which
//! ignores EXEC on the console too). A value every live lane holds alike (`split_uniform`,
//! outright) is each invocation's own. Lane masks are not data here: a compare's bit is read
//! through the guard's diagram, which is false outside EXEC.
//!
//! A split wave64 on a 32-lane host keeps its own plans (exact exchange / rendezvous); without
//! one each half answers its own subgroup's first lane, the `readfirstlane` split hazard.
//!
//! `VICTORY_SGPR_UNIFORM=0` keeps the read inside the guard (keyed).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// `VICTORY_SGPR_UNIFORM` (default on; `0` is the old guarded read).
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_SGPR_UNIFORM").is_some_and(|v| v == "0")
}

/// Whether `inst` is a VALU read of a lane into an SGPR: a write the whole console wave sees.
pub(crate) fn is_lane_read(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Valu(_)) && matches!(inst.name(), "v_readfirstlane_b32" | "v_readlane_b32")
}

impl Emitter<'_> {
    /// Whether a guarded `inst` runs unguarded in every invocation (see the module comment).
    pub(crate) fn uniform_sgpr_write(&self, inst: &Inst) -> bool {
        self.sgpr_uniform && is_lane_read(inst)
    }

    /// `v_readfirstlane_b32` of the VGPR word `value` in every invocation, `active` being this
    /// invocation's EXEC bit: the word of the lowest active lane of the subgroup, or of lane 0
    /// when none is active.
    pub(crate) fn first_active_lane(&mut self, b: &mut Builder, inst: &Inst, value: Id, active: Id) -> Id {
        if let Fields::Valu(v) = &inst.fields
            && self.wave_uniform_outright(inst, &v.src[0])
        {
            return value;
        }
        let (u32_, i32_, bool_) = (self.types.u32_, self.types.i32_, self.types.bool_);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(u32_, 4);
        let ballot = b.group_ballot(uvec4, group, active);
        let zero = b.constant_u32(0);
        if !self.ir.wave64 {
            let (base, own) = self.wave32_ballot(b, ballot);
            let any = b.inotequal(bool_, own, zero);
            let first = self.glsl(b, u32_, super::trans::Glsl::FindILsb, &[own]);
            let first = b.select(u32_, any, first, zero);
            let index = b.bitwise_or(u32_, base, first);
            return b.group_shuffle(i32_, group, value, index);
        }
        let low = b.composite_extract(u32_, ballot, 0);
        let low_any = b.inotequal(bool_, low, zero);
        let low_first = self.glsl(b, u32_, super::trans::Glsl::FindILsb, &[low]);
        let first = if self.host_lanes > 32 {
            // A 64-lane subgroup: the second dword's lowest bit, past lane 31.
            let high = b.composite_extract(u32_, ballot, 1);
            let high_any = b.inotequal(bool_, high, zero);
            let high_first = self.glsl(b, u32_, super::trans::Glsl::FindILsb, &[high]);
            let c32 = b.constant_u32(32);
            let placed = b.iadd(u32_, high_first, c32);
            let upper = b.select(u32_, high_any, placed, zero);
            b.select(u32_, low_any, low_first, upper)
        } else {
            b.select(u32_, low_any, low_first, zero)
        };
        b.group_shuffle(i32_, group, value, first)
    }

    /// Whether operand `op` of `inst` holds the same word in every live lane, EXEC or not.
    pub(crate) fn wave_uniform_outright(&mut self, inst: &Inst, op: &Operand) -> bool {
        let (ir, io) = (self.ir, self.io);
        self.split_uniform.get_or_init(|| super::split_uniform::Uniform::analyze(ir, io)).is_outright(inst, op)
    }
}
