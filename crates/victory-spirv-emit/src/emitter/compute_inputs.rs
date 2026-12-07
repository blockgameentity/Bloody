//! A compute program's system registers, seeded in the entry block.
//!
//! `COMPUTE_PGM_RSRC2` has the hardware load the thread id in the group into
//! `v0`-`v2` (`TIDIG_COMP_CNT`) and the group id into the SGPRs after the user
//! data (`TGID_*_EN`); `victory_shader::io` names them `ThreadIdInGroup` and
//! `GroupId`. They are `gl_LocalInvocationID` and `gl_WorkGroupID`.
//!
//! The DXIL emitter loaded them (`threadIdInGroup`, `groupId`); the SPIR-V one
//! never did, so from `d451692b` (2026-11-29) on every compute program read
//! those registers as function variables with no initializer -- undefined
//! values, which the driver may fold to anything. `TAA_Utilities:
//! CS_Disocclusion` computes its loop start as `v1 * 8 + v0` and then counts
//! up by 64 to 100: from an undefined start its lanes ran to the 65,535 loop
//! bound (~900 ms a dispatch, `world-rel-70`; ~20 ms with the bound at 256).
//!
//! The thread-group info SGPR (`Input::GroupInfo`) is left as it was: the DXIL
//! emitter had no value for it either.

use victory_shader::io::Input;
use victory_spirv::builder::Builder;
use victory_spirv::enums::BuiltIn;

use super::Emitter;

impl<'a> Emitter<'a> {
    /// Stores each system register the program reads from its built-in.
    pub(crate) fn load_compute_inputs(&mut self, b: &mut Builder) {
        let inputs: Vec<_> = self.io.inputs.clone();
        for (value, input) in inputs {
            let (builtin, component) = match input {
                Input::ThreadIdInGroup(c) => (BuiltIn::LocalInvocationId, c),
                Input::GroupId(c) => (BuiltIn::WorkgroupId, c),
                _ => continue,
            };
            let Some(reg) = self.reg_of(value) else {
                continue;
            };
            let Some(row) = self.interface.builtin(builtin).copied() else {
                continue;
            };
            let uvec3 = b.vector(self.types.u32_, 3);
            let whole = b.load(uvec3, row.variable.id);
            let part = b.composite_extract(self.types.u32_, whole, u32::from(component.min(2)));
            self.store_i32(b, reg, part);
        }
    }
}
