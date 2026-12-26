//! `ds_swizzle_b32` quad broadcasts in pixel programs (`VICTORY_QUAD_SWIZZLE=1`, keyed, off by default).
//!
//! The title makes `ddx` / `ddy` by hand: `ds_swizzle_b32` with `0x8000`, `0x8055`, `0x80aa` gives every pixel the value
//! of pixel 0, 1 or 2 of its quad, one instruction each. The general path (`Emitter::shuffle_from_exec`) gives 0 for a source
//! outside EXEC and needs about a dozen: a ballot, the bit of a computed lane, an indexed shuffle, two selects.
//!
//! * Where the quad's four pixels are **together** (the instruction has no lane guard and its block is not between a branch
//!   lanes take apart and their meeting, `quad_kill::apart`), no source can be outside EXEC: one
//!   `OpGroupNonUniformQuadBroadcast`. That also counts helper pixels, as the console's `s_wqm` does; Vulkan lets a ballot
//!   leave them out, and then a covered pixel at a triangle's edge got 0 for its neighbour.
//! * Elsewhere the test stays, bit for bit, but the ballot is taken once a SPIR-V block (what runs a block does not change
//!   inside it) and the lane is `(lane & !3) | k`, so equal tests become one value for `late_gvn`.
//!
//! A state machine's lanes are not in step: its blocks count as apart.

use victory_shader::native::HwStage;
use victory_shader::structure::Structured;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;
use victory_spirv::ops::Capability;

use super::lane_native::{Shape, Table, classify};
use super::{Emitter, quad_kill};

pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_QUAD_SWIZZLE").is_some_and(|v| v == "1")
}

#[derive(Default)]
pub(crate) struct QuadSwizzle {
    /// Per block, whether a quad's lanes may be there without each other; `None`: the rule is off.
    apart: Option<Vec<bool>>,
    /// The SPIR-V block of the last ballot, and the ballot.
    ballot: Option<(Id, Id)>,
}

impl QuadSwizzle {
    pub(crate) fn plan(stage: HwStage, st: &Structured) -> QuadSwizzle {
        // The archive census runs pixel programs as compute (`ARCHDIFF_PS_AS_CS`): the rule must be on there to be tested.
        let pixel = stage == HwStage::Ps || cfg!(test) && std::env::var_os("ARCHDIFF_PS_AS_CS").is_some();
        let on = pixel && enabled() && super::lds::swizzle_exec();
        QuadSwizzle { apart: on.then(|| quad_kill::apart(st)), ballot: None }
    }
}

impl Emitter<'_> {
    /// `value` of the quad's lane that `table` names, 0 where that lane is outside EXEC; `None`: not such a table, or off.
    pub(crate) fn quad_swizzle(&mut self, b: &mut Builder, value: Id, table: &Table) -> Option<Id> {
        let apart = self.quad_swizzle.apart.as_ref()?;
        let Some(Shape::QuadBroadcast(k)) = classify(table) else { return None };
        let together = self.machine.is_none()
            && self.guards.every_lane.is_some_and(|block| apart.get(block) == Some(&false));
        let (i32_, u32_) = (self.types.i32_, self.types.u32_);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let k = b.constant_u32(k);
        if together {
            if !self.quad_cap {
                self.quad_cap = true;
                b.capability(Capability::GroupNonUniformQuad);
            }
            return Some(b.group_quad_broadcast(i32_, group, value, k));
        }
        let lane = self.lane_index(b).ok()?;
        let lane = b.bitcast(u32_, lane);
        let quad = b.constant_u32(!3);
        let quad = b.bitwise_and(u32_, lane, quad);
        let index = b.bitwise_or(u32_, quad, k);
        Some(self.shuffle_from_exec(b, value, index, lane))
    }

    /// `OpGroupNonUniformBallot true` here: the lanes in this SPIR-V block, taken once a block with the rule on.
    pub(crate) fn exec_ballot(&mut self, b: &mut Builder) -> Id {
        let here = b.current_label().filter(|_| self.quad_swizzle.apart.is_some());
        if let (Some(here), Some((block, ballot))) = (here, self.quad_swizzle.ballot)
            && here == block
        {
            return ballot;
        }
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(self.types.u32_, 4);
        let yes = b.constant_bool(true);
        let ballot = b.group_ballot(uvec4, group, yes);
        self.quad_swizzle.ballot = here.map(|block| (block, ballot));
        ballot
    }
}
