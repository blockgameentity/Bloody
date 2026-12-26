//! The per-lane state machine, for control flow SPIR-V cannot nest.
//!
//! A console shader is compiled without the constraints SPIR-V puts on
//! control flow: branches are predicated jumps, a block may jump into the
//! middle of a region, and the graph need not be reducible at all.
//! `spirv-val` rejects a module that copies such a graph with "selection
//! must be structured", "back-edges can only be formed between a block and a
//! loop header" or "block exits the loop, but not via a structured exit".
//!
//! So the whole program becomes one loop with a dispatch:
//!
//! ```text
//!   entry      variables; pc = 0; branch -> header
//!   header     OpLoopMerge after continue ; branch -> dispatch
//!   dispatch   OpSwitch pc plain { 0: b0, 1: b1, ... }  (merged into plain)
//!   continue   branch -> header          ; where a finished block jumps
//!   b0..bn     the shader's own blocks, each ending in
//!              "store pc; branch continue"
//!   plain      branch -> after
//!   after      OpReturn
//! ```
//!
//! The shader's blocks sit between the loop's head and its merge, so they are
//! reachable from the dispatch and every value they define dominates its uses
//! (a block written after the loop's `OpReturn` would be unreachable, and
//! `spirv-val` says "ID defined in block N does not dominate its use in block
//! M").
//!
//! Each lane has its own `pc`, so divergence is exactly what it is on the
//! console, and the module is structured by construction: one loop, one
//! switch, one exit. The cost is a switch per block rather than a direct
//! branch, which is why the structured shape is tried first.

use victory_spirv::builder::{Block, Builder};
use victory_spirv::module::Id;

use super::Emitter;
use super::loop_budget::Budget;

/// The shape of the state machine.
/// How far one lane may run before it is made to leave: block dispatches in
/// the state machine, back edges in a structured loop. `VICTORY_LOOP_LIMIT`
/// (default 65,535) is the number both shapes share, so a lane is bounded by
/// one knob whichever shape its program took; `VICTORY_MACHINE_BUDGET`
/// overrides it, and `0` means no bound at all.
///
/// A console shader's own control flow ends it, and this is far past any real
/// one: a program whose lanes run for thousands of blocks still finishes. What
/// it catches is a lane that does not end -- a block that stores no program
/// counter, or a loop whose exit condition never comes true. Only the
/// dispatcher used to be bounded, and a `Merge::Loop` back edge never reaches
/// a dispatcher, which is why the bound never changed the ~38 s stop.
/// Block-count threshold above which state-machine dispatch budgets are capped
/// to [`GIANT_MACHINE_BUDGET`] (unless overridden via `VICTORY_MACHINE_BUDGET`
/// or `VICTORY_LOOP_LIMIT`) to prevent `Xid 109` preemption timeouts on giant
/// shaders.
pub(crate) const GIANT_SHADER_BLOCKS: usize = 64;
pub(crate) const GIANT_MACHINE_BUDGET: i32 = 4096;

pub(crate) fn machine_budget() -> i32 {
    static BUDGET: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("VICTORY_MACHINE_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|n| *n >= 0)
            .unwrap_or_else(|| victory_shader::emit::loop_limit() as i32)
    })
}

/// How many back edges one lane may take in all of a structured shader's loops
/// together: [`TOTAL_LOOP_FACTOR`] times the per-loop bound (`0` = unbounded,
/// as the per-loop bound is). Each loop's own counter restarts whenever the
/// loop is entered, so without this a nest of depth k that never converges
/// (a pointer chase through memory a dropped compute should have written)
/// ran 65,535^k iterations -- minutes on the card, `Xid 109`.
pub(crate) const TOTAL_LOOP_FACTOR: i32 = 4;

pub(crate) fn loop_total_budget() -> i32 {
    machine_budget().saturating_mul(TOTAL_LOOP_FACTOR)
}

/// Dispatch budget for a state-machine shader with `blocks` IR blocks.
///
/// Caps giant shaders (`>= 64` blocks) to `4096` dispatches by default while
/// honoring explicit `VICTORY_MACHINE_BUDGET` or `VICTORY_LOOP_LIMIT` env
/// overrides.
pub(crate) fn machine_budget_for_blocks(blocks: usize) -> i32 {
    let explicit = std::env::var_os("VICTORY_MACHINE_BUDGET").is_some()
        || std::env::var_os("VICTORY_LOOP_LIMIT").is_some();
    let base = machine_budget();
    if !explicit && blocks >= GIANT_SHADER_BLOCKS && base > GIANT_MACHINE_BUDGET {
        GIANT_MACHINE_BUDGET
    } else {
        base
    }
}

/// Tighter step budget for `Stage::Mesh` state-machine shaders, where every
/// iteration executes at least three workgroup barriers (`mesh_sync_step`). Real meshlets
/// finish in ~40-200 steps; capping at 2048 (overridable via
/// `VICTORY_MESH_BUDGET`) prevents a stuck indirect mesh draw from exceeding
/// NVIDIA's 2 s preemption watchdog (`Xid 109`).
pub(crate) fn mesh_machine_budget() -> i32 {
    static BUDGET: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("VICTORY_MESH_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|n| *n >= 0)
            .unwrap_or(2048)
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Machine {
    /// The loop header the back-edge block branches back to.
    pub header: Id,
    /// The lane's program counter.
    pub pc: Id,
    /// Where a block branches when it is done (for `Stage::Mesh`, this is the
    /// uniform barrier/alloc sync block before the loop back edge).
    pub continue_at: Id,
    /// The loop's actual continue target (`OpLoopMerge` continue block).
    pub backedge: Id,
    /// The loop's merge, written after the shader's blocks.
    pub after: Id,
    /// The switch's merge, written after the shader's blocks.
    pub plain: Id,
    /// Per-lane barrier wait flag (`bool`), `Some` for `Stage::Mesh` or
    /// `Stage::Compute` split-wave LDS sync.
    pub at_barrier: Option<Id>,
    /// Per-lane `i32` recording the last uniform block synchronized by
    /// `compute_sync_step` (`-1` initially), `Some` only when `compute_sync`
    /// is active.
    pub last_barrier_block: Option<Id>,
    /// Per-lane `bool`: `OpSetMeshOutputsEXT` has run. Every lane sets it in
    /// the same uniform allocation block, so all lanes agree on it.
    /// `Some` only for `Stage::Mesh`.
    pub mesh_allocated: Option<Id>,
}

impl<'a> Emitter<'a> {
    /// The loop's head: the counter, the entry branch, the loop, and the
    /// dispatch. Everything up to the shader's own first block.
    pub(crate) fn machine_head(&mut self, b: &mut Builder) -> Machine {
        let header = b.reserve_label().label;
        let dispatch = b.reserve_label().label;
        let is_mesh = self.stage() == super::Stage::Mesh && self.mesh_sync.is_some();
        let is_compute_sync =
            self.stage() == super::Stage::Compute && self.compute_sync.is_some();
        let use_sync = is_mesh || is_compute_sync;
        let plain = b.reserve_label().label;
        let continue_at = if use_sync {
            // Every switch case exits to `plain` (the selection merge), which
            // runs the uniform barrier sync step and then branches to `after`
            // (loop merge) or `backedge` (loop continue).
            plain
        } else {
            b.reserve_label().label
        };
        let backedge = if use_sync {
            b.reserve_label().label
        } else {
            continue_at
        };
        let after = b.reserve_label().label;
        // The counter is a function variable like a register's, so every lane
        // has its own; it is declared with the others, at the top.
        let pc = self.new_variable(b, self.types.i32_);
        let zero = b.constant_i32(0);
        b.store(pc, zero);
        let at_barrier = use_sync.then(|| {
            let v = self.new_variable(b, self.types.bool_);
            let f = b.constant_bool(false);
            b.store(v, f);
            v
        });
        let last_barrier_block = is_compute_sync.then(|| {
            let v = self.new_variable(b, self.types.i32_);
            let neg1 = b.constant_i32(-1);
            b.store(v, neg1);
            v
        });
        let mesh_allocated = is_mesh.then(|| {
            let v = self.new_variable(b, self.types.bool_);
            let f = b.constant_bool(false);
            b.store(v, f);
            v
        });
        if is_mesh {
            self.mesh_sync_init(b);
        }
        let budget = if is_mesh {
            mesh_machine_budget()
        } else {
            machine_budget_for_blocks(self.ir.blocks.len())
        };
        let steps = self.new_variable(b, self.types.i32_);
        b.store(steps, zero);
        let block = b.at(header);
        b.branch(block);
        // The one loop: everything the shader does is inside it.
        b.label(header);
        let merge = b.at(after);
        let continued = b.at(backedge);
        b.loop_merge(merge, continued, 0);
        let counted = b.reserve_label().label;
        let block = b.at(counted);
        b.branch(block);
        if budget != 0 {
            b.label(counted);
            let taken = b.load(self.types.i32_, steps);
            let one = b.constant_i32(1);
            let taken = b.iadd(self.types.i32_, taken, one);
            b.store(steps, taken);
            let bound = b.constant_i32(budget);
            let over = b.ugt(self.types.bool_, taken, bound);
            let out = b.at(after);
            let inside = b.at(dispatch);
            b.branch_conditional(over, out, inside);
        } else {
            b.label(counted);
            let inside = b.at(dispatch);
            b.branch(inside);
        }
        // The dispatch: one case per block of the program.
        b.label(dispatch);
        let counter = if let Some(waiting) = at_barrier {
            // A lane waiting at a workgroup barrier (or finished with pc < 0)
            // takes the default case (`plain` -> `continue_at`) without exiting
            // the loop, keeping all lanes in lockstep for uniform barriers.
            let raw = b.load(self.types.i32_, pc);
            let is_wait = b.load(self.types.bool_, waiting);
            let neg1 = b.constant_i32(-1);
            b.select(self.types.i32_, is_wait, neg1, raw)
        } else {
            b.load(self.types.i32_, pc)
        };
        let plain_block = b.at(plain);
        b.selection_merge(plain_block, 0);
        let labels: Vec<Id> = self.labels.clone();
        let targets: Vec<(u32, Block)> = labels
            .iter()
            .enumerate()
            .map(|(n, label)| (n as u32, b.at(*label)))
            .collect();
        b.switch(counter, plain_block, &targets);
        Machine {
            header,
            pc,
            continue_at,
            backedge,
            after,
            plain,
            at_barrier,
            last_barrier_block,
            mesh_allocated,
        }
    }

    /// One trip counter per structured loop, declared with the entry-block
    /// variables.
    ///
    /// The machine bounds how many times a lane may be *dispatched*; a
    /// structured loop bounds how many times a lane may go round. Only the
    /// first existed, and it is why the bound never bit: the hang lives in a
    /// `Merge::Loop` header, which no dispatcher ever sees. A shader whose
    /// exit condition depends on a descriptor the host never stamped is an
    /// endless back edge on the card -- `Xid 109 CTX SWITCH TIMEOUT`, the
    /// ~38 s stop -- and no Vulkan feature bounds iteration (`robust.rs`: "a
    /// hang is a hang whatever the memory model says"). The budget is the same
    /// one the state machine uses, so one number bounds a lane in either
    /// shape. Leaving on the bound is a wrong picture rather than a card to
    /// reboot.
    pub(crate) fn declare_loop_counters(&mut self, b: &mut Builder) {
        if self.use_machine || machine_budget() == 0 {
            return;
        }
        let mut headers: Vec<usize> = self.cfg.loops.keys().copied().collect();
        headers.sort_unstable();
        for &header in &headers {
            let steps = self.new_variable(b, self.types.i32_);
            self.loop_steps.insert(header, steps);
        }
        let mut totals: Vec<(Budget, Id)> = Vec::new();
        for (&header, budget) in headers.iter().zip(self.loop_budgets(&headers)) {
            let total = match totals.iter().find(|(of, _)| *of == budget) {
                Some(&(_, total)) => total,
                None => {
                    let total = self.new_variable(b, self.types.i32_);
                    let zero = b.constant_i32(0);
                    b.store(total, zero);
                    totals.push((budget, total));
                    total
                }
            };
            self.loop_total.insert(header, total);
        }
    }

    /// The loop's tail, after the shader's blocks: the switch's merge, the
    /// loop's merge, and the return.
    pub(crate) fn machine_tail(&mut self, b: &mut Builder, machine: Machine) {
        if let (Some(waiting), Some(sync)) = (machine.at_barrier, self.mesh_sync) {
            // `plain` is both the switch's selection merge and `continue_at`:
            // all switch cases and the default target land here uniformly.
            b.label(machine.plain);
            self.mesh_sync_step(b, machine, waiting, sync);
            b.label(machine.backedge);
            let hdr = b.at(machine.header);
            b.branch(hdr);
            b.label(machine.after);
            b.return_void();
            return;
        }
        if let (Some(waiting), Some(sync)) = (machine.at_barrier, self.compute_sync) {
            b.label(machine.plain);
            self.compute_sync_step(b, machine, waiting, sync);
            b.label(machine.backedge);
            let hdr = b.at(machine.header);
            b.branch(hdr);
            b.label(machine.after);
            b.return_void();
            return;
        }
        // The loop's back edge, after the blocks that jump to it.
        b.label(machine.continue_at);
        let block = b.at(machine.header);
        b.branch(block);
        b.label(machine.plain);
        let block = b.at(machine.after);
        b.branch(block);
        b.label(machine.after);
        b.return_void();
    }

    /// Initializes the `mesh_sync` workgroup array from lane 0 before the loop.
    pub(crate) fn mesh_sync_init(&mut self, b: &mut Builder) {
        let Some(sync) = self.mesh_sync else { return };
        let Some(idx_row) = self
            .interface
            .builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex)
            .copied()
        else {
            return;
        };
        let u32_ = self.types.u32_;
        let zero = b.constant_u32(0);
        let idx = b.load(u32_, idx_row.variable.id);
        let is0 = b.iequal(self.types.bool_, idx, zero);
        let init_blk = b.reserve_label();
        let done_blk = b.reserve_label();
        b.selection_merge(done_blk, 0);
        b.branch_conditional(is0, init_blk, done_blk);
        b.label(init_blk.label);
        let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Workgroup, u32_);
        for slot in 0..5u32 {
            let s = b.constant_u32(slot);
            let p = b.access_chain(ptr_ty, sync, &[s]);
            b.store(p, zero);
        }
        b.branch(done_blk);
        b.label(done_blk.label);
        let scope = b.constant_u32(2); // Workgroup
        let sem = b.constant_u32(0x108); // WorkgroupMemory | AcquireRelease
        b.control_barrier(scope, scope, sem);
    }

    /// Uniform workgroup barrier & `OpSetMeshOutputsEXT` step at the end of
    /// every `Stage::Mesh` state-machine iteration (mathematically deadlock-free).
    fn mesh_sync_step(&mut self, b: &mut Builder, machine: Machine, waiting: Id, sync: Id) {
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let zero_u = b.constant_u32(0);
        let one_u = b.constant_u32(1);
        let two_u = b.constant_u32(2);
        let zero_i = b.constant_i32(0);
        let scope = b.constant_u32(2); // Workgroup
        let sem = b.constant_u32(0x108); // WorkgroupMemory | AcquireRelease
        let sem_none = b.constant_u32(0);
        let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Workgroup, u32_);
        let idx = self
            .interface
            .builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex)
            .copied()
            .map(|r| b.load(u32_, r.variable.id))
            .unwrap_or(zero_u);
        let is0 = b.iequal(bool_, idx, zero_u);

        // 1. Lane 0 clears [3]=any_alive and [4]=any_unblocked.
        let clr_blk = b.reserve_label();
        let clr_done = b.reserve_label();
        b.selection_merge(clr_done, 0);
        b.branch_conditional(is0, clr_blk, clr_done);
        b.label(clr_blk.label);
        let s3 = b.constant_u32(3);
        let s4 = b.constant_u32(4);
        let p3 = b.access_chain(ptr_ty, sync, &[s3]);
        let p4 = b.access_chain(ptr_ty, sync, &[s4]);
        b.store(p3, zero_u);
        b.store(p4, zero_u);
        b.branch(clr_done);
        b.label(clr_done.label);
        b.control_barrier(scope, scope, sem);

        // 2. Active lanes tally any_alive and any_unblocked.
        let pc_val = b.load(i32_, machine.pc);
        let alive = b.sge(bool_, pc_val, zero_i);
        let is_wait = b.load(bool_, waiting);
        let not_wait = b.logical_not(bool_, is_wait);
        let unblocked = b.logical_and(bool_, alive, not_wait);

        let a_blk = b.reserve_label();
        let a_done = b.reserve_label();
        b.selection_merge(a_done, 0);
        b.branch_conditional(alive, a_blk, a_done);
        b.label(a_blk.label);
        let p3 = b.access_chain(ptr_ty, sync, &[s3]);
        let _ = b.atomic_iincrement(u32_, p3, scope.0, sem_none.0);
        b.branch(a_done);
        b.label(a_done.label);

        let u_blk = b.reserve_label();
        let u_done = b.reserve_label();
        b.selection_merge(u_done, 0);
        b.branch_conditional(unblocked, u_blk, u_done);
        b.label(u_blk.label);
        let p4 = b.access_chain(ptr_ty, sync, &[s4]);
        let _ = b.atomic_iincrement(u32_, p4, scope.0, sem_none.0);
        b.branch(u_done);
        b.label(u_done.label);
        b.control_barrier(scope, scope, sem);

        // 3. Uniform OpSetMeshOutputsEXT if any lane recorded GS_ALLOC_REQ.
        let p2 = b.access_chain(ptr_ty, sync, &[two_u]);
        let alloc_state = b.load(u32_, p2);
        let p4_r = b.access_chain(ptr_ty, sync, &[s4]);
        let unblocked_cnt = b.load(u32_, p4_r);
        let p3_r = b.access_chain(ptr_ty, sync, &[s3]);
        let alive_cnt = b.load(u32_, p3_r);
        // Everyone must see the same allocation state before lane 0 marks it
        // done, and must read both counts before the next iteration clears them.
        b.control_barrier(scope, scope, sem);
        let do_alloc = b.iequal(bool_, alloc_state, one_u);
        let alloc_blk = b.reserve_label();
        let alloc_done = b.reserve_label();
        b.selection_merge(alloc_done, 0);
        b.branch_conditional(do_alloc, alloc_blk, alloc_done);
        b.label(alloc_blk.label);
        let p0 = b.access_chain(ptr_ty, sync, &[zero_u]);
        let p1 = b.access_chain(ptr_ty, sync, &[one_u]);
        let verts = b.load(u32_, p0);
        let prims = b.load(u32_, p1);
        self.set_mesh_outputs(b, verts, prims);
        // From here every lane skips a repeated message, so the counts stay
        // the allocated ones and state 1 never comes back.
        if let Some(allocated) = machine.mesh_allocated {
            let t = b.constant_bool(true);
            b.store(allocated, t);
        }
        let mark_blk = b.reserve_label();
        let mark_done = b.reserve_label();
        b.selection_merge(mark_done, 0);
        b.branch_conditional(is0, mark_blk, mark_done);
        b.label(mark_blk.label);
        let p2_w = b.access_chain(ptr_ty, sync, &[two_u]);
        b.store(p2_w, two_u);
        b.branch(mark_done);
        b.label(mark_done.label);
        // Ensure every warp sees `mesh_sync[2] == 2` before the next block
        // runs `export.rs`'s `mesh_sync[2] == 2` guard.
        b.control_barrier(scope, scope, sem);
        b.branch(alloc_done);
        b.label(alloc_done.label);

        // 4. Release all barrier-waiting lanes once no unblocked lane remains.
        let release = b.iequal(bool_, unblocked_cnt, zero_u);
        let rel_blk = b.reserve_label();
        let rel_done = b.reserve_label();
        b.selection_merge(rel_done, 0);
        b.branch_conditional(release, rel_blk, rel_done);
        b.label(rel_blk.label);
        let f = b.constant_bool(false);
        b.store(waiting, f);
        b.branch(rel_done);
        b.label(rel_done.label);

        // 5. Uniform loop exit when no alive lane remains.
        let all_done = b.iequal(bool_, alive_cnt, zero_u);
        let after_blk = b.at(machine.after);
        let back_blk = b.at(machine.backedge);
        b.branch_conditional(all_done, after_blk, back_blk);
    }
}
