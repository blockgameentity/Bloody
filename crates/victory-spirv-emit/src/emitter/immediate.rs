//! Instructions whose meaning is their immediate: `s_nop`, the wait counts,
//! the cache controls and the program end.
//!
//! Scheduling-only instructions have no SPIR-V form because SPIR-V has no
//! schedule; they are dropped. `s_endpgm` ends the program, which for the
//! room a block has is a return.

use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;

use super::Emitter;
use super::mesh_alloc::AllocKind;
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
                self.flush_and_clear_ssa(b);
                if matches!(self.stage(), super::Stage::Mesh | super::Stage::Compute)
                    && let Some(waiting) = self.machine.and_then(|m| m.at_barrier)
                {
                    // Defer the workgroup barrier to the uniform loop-level
                    // sync block in `machine_tail` (deadlock-free by design).
                    let t = b.constant_bool(true);
                    b.store(waiting, t);
                    return Ok(());
                }
                // A barrier not every lane reaches (the empty-meshlet path) is
                // one round with the uniform one that follows: see `mesh_alloc`.
                if self
                    .mesh_alloc
                    .as_ref()
                    .is_some_and(|a| a.dropped.contains(&self.site))
                {
                    return Ok(());
                }
                let (scope, memory) =
                    if matches!(self.stage(), super::Stage::Compute | super::Stage::Mesh) {
                        (WORKGROUP, WORKGROUP_MEMORY)
                    } else {
                        (SUBGROUP, UNIFORM_MEMORY)
                    };
                let scope = b.constant_u32(scope);
                let semantics = b.constant_u32(memory | ACQUIRE_RELEASE);
                b.control_barrier(scope, scope, semantics);
                if self
                    .mesh_alloc
                    .as_ref()
                    .is_some_and(|a| a.kind == AllocKind::Barrier && a.at == self.site)
                {
                    self.mesh_alloc_point(b);
                }
                Ok(())
            }
            // The output allocation request of a merged/mesh stage.
            // In `Stage::Mesh`, `M0` carries `verts | (prims << 12)`, which
            // maps directly to `OpSetMeshOutputsEXT(verts, prims)`.
            "s_sendmsg" if (imm & 0xF) == GS_ALLOC_REQ => {
                if self.stage() == super::Stage::Mesh {
                    let u32_ = self.types.u32_;
                    let m0_i =
                        self.load_reg_i32(b, victory_shader::ir::Reg::S(victory_shader::ir::M0));
                    let m0 = b.bitcast(u32_, m0_i);
                    let mask = b.constant_u32(0xfff);
                    let sh12 = b.constant_u32(12);
                    let v_raw = b.bitwise_and(u32_, m0, mask);
                    let p_sh = b.shift_right_logical(u32_, m0, sh12);
                    let p_raw = b.bitwise_and(u32_, p_sh, mask);
                    let (max_v, max_p) = self.mesh_limits;
                    let lim_v = b.constant_u32(max_v);
                    let lim_p = b.constant_u32(max_p);
                    let v_over = b.ugt(self.types.bool_, v_raw, lim_v);
                    let p_over = b.ugt(self.types.bool_, p_raw, lim_p);
                    let verts = b.select(u32_, v_over, lim_v, v_raw);
                    let prims = b.select(u32_, p_over, lim_p, p_raw);
                    let planned = self.mesh_alloc.is_some();
                    if let (true, Some(sync)) = (self.machine.is_some() || planned, self.mesh_sync)
                    {
                        // Record allocation in shared `mesh_sync[0..3]` so the
                        // uniform loop sync (machine) or the planned alloc
                        // point (`mesh_alloc`) calls `OpSetMeshOutputsEXT`
                        // once across the entire workgroup. In the machine a
                        // message after that allocation is ignored: a second
                        // `OpSetMeshOutputsEXT` is invalid, and its counts
                        // would move the bounds of exports still to come.
                        let skip = self.machine.and_then(|m| m.mesh_allocated).map(|flag| {
                            let allocated = b.load(self.types.bool_, flag);
                            let first = b.logical_not(self.types.bool_, allocated);
                            self.flush_and_clear_ssa(b);
                            let send = b.reserve_label();
                            let skip = b.reserve_label();
                            b.selection_merge(skip, 0);
                            b.branch_conditional(first, send, skip);
                            b.label(send.label);
                            skip
                        });
                        let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Workgroup, u32_);
                        let zero_u = b.constant_u32(0);
                        let one_u = b.constant_u32(1);
                        let two_u = b.constant_u32(2);
                        let p0 = b.access_chain(ptr_ty, sync, &[zero_u]);
                        let p1 = b.access_chain(ptr_ty, sync, &[one_u]);
                        let p2 = b.access_chain(ptr_ty, sync, &[two_u]);
                        b.store(p0, verts);
                        b.store(p1, prims);
                        b.store(p2, one_u);
                        if self
                            .mesh_alloc
                            .as_ref()
                            .is_some_and(|a| a.kind == AllocKind::Message)
                        {
                            self.set_mesh_outputs(b, verts, prims);
                        }
                        if let Some(skip) = skip {
                            self.flush_and_clear_ssa(b);
                            b.branch(skip);
                            b.label(skip.label);
                        }
                    } else {
                        self.set_mesh_outputs(b, verts, prims);
                    }
                }
                Ok(())
            }
            "s_sendmsg" if (imm & 0xF) == ORDERED_PS_DONE => Ok(()),
            // `MSG_GS` (2) and `MSG_GS_DONE` (3): legacy GS emit/cut/done
            // notifications; mesh output counts are already declared via
            // `GS_ALLOC_REQ` (9) / `OpSetMeshOutputsEXT`.
            "s_sendmsg" if matches!(imm & 0xF, 2 | 3) => Ok(()),
            "s_endpgm" => {
                self.flush_and_clear_ssa(b);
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
                self.flush_and_clear_ssa(b);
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
