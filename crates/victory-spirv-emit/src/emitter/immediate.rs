//! Instructions whose meaning is their immediate: `s_nop`, the wait counts,
//! the cache controls and the program end.
//!
//! Scheduling-only instructions have no SPIR-V form because SPIR-V has no
//! schedule; they are dropped. `s_endpgm` ends the program, which for the
//! room a block has is a return.

use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;

use super::Emitter;
use crate::Error;

/// The `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;

/// The `s_sendmsg` id a pixel shader sends when its ordered section is over
/// (`MSG_ORDERED_PS_DONE`): the rasteriser already keeps primitives in order
/// for everything a Vulkan pixel shader writes, so there is nothing to release.
const ORDERED_PS_DONE: u16 = 7;

/// SPIR-V's `Scope` values: the set of lanes a barrier orders.
const WORKGROUP: u32 = 2;
const SUBGROUP: u32 = 3;

/// `MemorySemantics`: a release and an acquire, and the memory they order.
const ACQUIRE_RELEASE: u32 = 0x8;
/// A graphics stage may not name workgroup memory in a barrier's semantics
/// (`VUID-StandaloneSpirv-MemorySemantics-10870` lists the bits Vulkan allows),
/// so its barrier orders the uniform and storage memory instead.
const UNIFORM_MEMORY: u32 = 0x40;
const WORKGROUP_MEMORY: u32 = 0x100;

impl<'a> Emitter<'a> {
    /// One immediate-only instruction.
    pub(crate) fn immediate(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        imm: u16,
    ) -> Result<(), Error> {
        match inst.name() {
            // The schedule: SPIR-V has none, so these have no form.
            "s_nop" | "s_waitcnt" | "s_waitcnt_depctr" | "s_waitcnt_vscnt" | "s_wait_loadcnt"
            | "s_wait_storecnt" | "s_wait_samplecnt" | "s_wait_bvhcnt" | "s_wait_kmcnt"
            | "s_wait_dscnt" | "s_wait_expcnt" | "s_wait_xcnt" | "s_inst_prefetch" | "s_sleep"
            | "s_setprio" | "s_sched_barrier" => Ok(()),
            // `s_barrier`: every lane of the wave reaches this point before
            // any continues.
            //
            // Which scope that is depends on the stage, and Vulkan enforces
            // it: a graphics stage may only barrier its *subgroup* (a
            // workgroup barrier in a fragment shader is
            // VUID-StandaloneSpirv-None-04637), while a compute shader's
            // console barrier is the workgroup's. The console's own barrier is
            // per-wave in both, so subgroup scope is what it means; compute
            // keeps the workgroup scope because its LDS is workgroup-wide.
            "s_barrier" => {
                let (scope, memory) = if self.stage() == super::Stage::Compute {
                    (WORKGROUP, WORKGROUP_MEMORY)
                } else {
                    (SUBGROUP, UNIFORM_MEMORY)
                };
                let scope = b.constant_u32(scope);
                let semantics = b.constant_u32(memory | ACQUIRE_RELEASE);
                b.control_barrier(scope, scope, semantics);
                Ok(())
            }
            // The output allocation request of a merged stage: the host's
            // rasteriser allocates, so nothing is asked for.
            "s_sendmsg" if matches!(imm & 0xF, GS_ALLOC_REQ | ORDERED_PS_DONE) => Ok(()),
            "s_endpgm" => {
                // In the state machine a block may not return: the return
                // would leave the loop and the switch through an edge that
                // is not their merge ("block exits the loop, but not via a
                // structured exit"). The lane records that it is finished
                // and goes back to the dispatcher, whose default case is
                // what leaves the loop.
                if let Some(machine) = self.machine {
                    let done = b.constant_i32(-1);
                    b.store(machine.pc, done);
                    let next = b.at(machine.continue_at);
                    b.branch(next);
                } else {
                    b.return_void();
                }
                // The block's exit must not add a second terminator.
                self.returned = true;
                Ok(())
            }
            // A branch is the block's terminator, which [`super::flow`]
            // writes from the IR's exit; the instruction itself carries no
            // value and must not be emitted twice.
            name if name.starts_with("s_cbranch_") => Ok(()),
            // `s_branch` likewise, and `s_setpc_b64` the same for an
            // indirect handover.
            "s_branch" | "s_setpc_b64" => Ok(()),
            "s_icache_inv" | "s_dcache_inv" | "s_dcache_inv_vol" => Ok(()),
            // A trap is a shader that decided it cannot continue. SPIR-V has
            // no trap that a driver must honour in every case, so the lane
            // ends: `OpReturn` is what the console's `s_trap` amounts to once
            // the program has already misbehaved.
            //
            // In the state machine a block may **not** return either, for the
            // same reason `s_endpgm` may not: a return from inside the loop
            // leaves it "via an edge that is not its merge", and `spirv-val`
            // refuses the whole module. So a trap retires the lane exactly as
            // a finished program does, and the dispatcher's default case is
            // what leaves.
            "s_trap" => {
                if let Some(machine) = self.machine {
                    let done = b.constant_i32(-1);
                    b.store(machine.pc, done);
                    let next = b.at(machine.continue_at);
                    b.branch(next);
                } else {
                    b.return_void();
                }
                self.returned = true;
                Ok(())
            }
            _ => Err(super::unsupported(inst)),
        }
    }
}
