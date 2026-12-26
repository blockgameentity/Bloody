//! Split-wave Workgroup LDS barrier insertion for Wave64->Wave32 compute shaders.
//!
//! On AMD Wave64 hardware (Xbox Scarlett), a `64x1` or `8x8` compute workgroup
//! executes as a single lockstep wave, so DXC omits `s_barrier` between LDS
//! initialization, atomic reduction, and final readback phases. On a Wave32 host
//! (`host_max_wave == 32`), those 64 invocations run as two independent warps
//! that race on `Workgroup` memory.
//!
//! # Uniformity Invariant (Deadlock Freedom)
//!
//! An `OpControlBarrier(Workgroup, ...)` in divergent control flow hangs the
//! GPU (`Xid 109`). This pass ONLY emits barriers at **provably uniform**
//! control-flow points:
//!
//! 1. **Uniform CFG block `b`**: `b` is reachable from entry block `0`,
//!    post-dominates `0` (with any block containing a guarded `s_endpgm` or
//!    `s_trap` treated as having an early edge to the virtual exit), is NOT in
//!    any CFG cycle (`b` cannot reach `b` in >= 1 edges), and contains no
//!    guarded `s_endpgm`/`s_trap`. Thus every invocation in the workgroup
//!    executes `b` **exactly once**, in a strict total order across all uniform
//!    blocks `0 = u_0 < u_1 < ... < u_k`, with no early exits before `u_k`.
//! 2. **Uniform instruction point inside `b`**: ONLY when no per-instruction
//!    lane guard is open (`self.guards.open.is_none()`, after `close_guard`).
//!    Barriers are NEVER emitted inside an open lane guard.
//! 3. **State-machine mode (`use_machine == true`)**:
//!    - Block `0` (`!in_cycle[0]`) is entered by all lanes simultaneously on
//!      iteration 0 (`pc = 0`), so barriers inside Block `0` are emitted
//!      directly.
//!    - Any uniform block `b > 0` that needs a barrier uses a uniform
//!      loop-level workgroup sync (`compute_sync_step` at the switch merge
//!      `plain`, mirroring `Stage::Mesh`'s `mesh_sync_step`): each lane parks
//!      with `waiting = true` on first entry to `case b` (`last_barrier_block
//!      != b`), and all lanes are released together into `case b` in lockstep
//!      once `unblocked_cnt == 0`.

use std::collections::VecDeque;

use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Program};
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::structure::Structured;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::machine::Machine;
use super::{Emitter, wave};

/// `Scope::Workgroup` (`2`).
const WORKGROUP: u32 = 2;
/// `MemorySemantics::AcquireRelease | WorkgroupMemory` (`0x108`).
const ACQUIRE_RELEASE_WORKGROUP: u32 = 0x108;

/// Classification of a `Fields::Ds` instruction with respect to Workgroup LDS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LdsAccess {
    /// `ds_read*` (loads from Workgroup memory).
    Read,
    /// `ds_write*` (plain stores to Workgroup memory).
    PlainWrite,
    /// `ds_*` atomic / read-modify-write (`ds_or*`, `ds_add*`, `ds_min*`, ...).
    Atomic,
}

/// Dirty LDS state tracked within a uniform block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LdsPhase {
    #[default]
    Clean,
    DirtyWrite,
    DirtyAtomic,
}

/// Returns the Workgroup LDS access kind of `inst`, or `None` if `inst` does
/// not access Workgroup LDS (`ds_swizzle_b32` and `ds_bpermute_b32` are
/// cross-lane subgroup shuffles, not LDS memory ops).
pub(crate) fn lds_access(inst: &Inst) -> Option<LdsAccess> {
    if !matches!(inst.fields, Fields::Ds { .. }) {
        return None;
    }
    let name = inst.name();
    if matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32") {
        return None;
    }
    if name.starts_with("ds_read") {
        Some(LdsAccess::Read)
    } else if name.starts_with("ds_write") {
        Some(LdsAccess::PlainWrite)
    } else {
        Some(LdsAccess::Atomic)
    }
}

/// Static analysis plan for split-wave LDS barrier insertion.
#[derive(Default)]
pub(crate) struct SplitWaveLdsPlan {
    /// Whether this pass is active for the current shader.
    pub(crate) active: bool,
    /// Whether block `b` is provably uniform (executed exactly once by every
    /// lane in the workgroup, with no prior guarded early exit).
    pub(crate) uniform_blocks: Vec<bool>,
    /// Whether uniform block `b > 0` has an incoming dirty LDS write/atomic
    /// from predecessors and an LDS access in or reachable from `b`.
    pub(crate) needs_entry_barrier: Vec<bool>,
    /// Whether some block reachable from `b` (via >= 1 edges) accesses LDS
    /// before hitting an explicit `s_barrier`.
    pub(crate) has_lds_access_after: Vec<bool>,
    /// Whether uniform block `b > 0` needs a loop-level sync in state-machine
    /// mode (either because `needs_entry_barrier[b]` is true, or because `b`
    /// itself may emit an intra-block or exit barrier).
    pub(crate) needs_machine_block_sync: Vec<bool>,
    /// True iff any uniform block `b > 0` needs sync in state-machine mode.
    pub(crate) needs_machine_sync: bool,
    /// Current dirty LDS phase inside the block being emitted.
    pub(crate) phase: LdsPhase,
    /// Whether a lane guard was closed since the last LDS write/atomic.
    pub(crate) guard_closed_since_write: bool,
}

impl SplitWaveLdsPlan {
    /// Analyzes `program` / `ir` / `st` for split-wave LDS barrier placement.
    pub(crate) fn analyze(
        program: &NativeProgram,
        ir: &Program,
        st: &Structured,
        host_lanes: u32,
    ) -> Self {
        if program.stage != HwStage::Cs || !ir.wave64 || host_lanes >= wave::CONSOLE_WAVE {
            return Self::default();
        }
        let local_size = match &program.io {
            StageIo::Cs(cs) => cs.threads[0]
                .max(1)
                .saturating_mul(cs.threads[1].max(1))
                .saturating_mul(cs.threads[2].max(1)),
            _ => 1,
        };
        if local_size <= host_lanes {
            return Self::default();
        }
        let n = ir.blocks.len();
        if n == 0 {
            return Self::default();
        }
        let has_lds_write = ir.blocks.iter().any(|blk| {
            blk.insts.iter().any(|inst| {
                matches!(
                    lds_access(inst),
                    Some(LdsAccess::PlainWrite | LdsAccess::Atomic)
                )
            })
        });
        if !has_lds_write {
            return Self::default();
        }

        let successors: Vec<Vec<usize>> = ir.blocks.iter().map(|b| b.exit.successors()).collect();
        let guarded_early_exit: Vec<bool> = (0..n)
            .map(|b| {
                ir.blocks[b].insts.iter().enumerate().any(|(at, inst)| {
                    matches!(inst.name(), "s_endpgm" | "s_trap")
                        && st
                            .guards
                            .get(b)
                            .and_then(|g| g.get(at))
                            .copied()
                            .flatten()
                            .is_some()
                })
            })
            .collect();

        let reachable = reachable_from_entry(n, &successors);
        let post_dom_entry = post_dominates_entry(n, &successors, &guarded_early_exit);
        let in_cycle = blocks_in_cycles(n, &successors);

        let mut uniform_blocks: Vec<bool> = (0..n)
            .map(|b| reachable[b] && post_dom_entry[b] && !in_cycle[b] && !guarded_early_exit[b])
            .collect();
        if super::barrier_flow::lds_uniform_branches() {
            // A block behind a *workgroup-uniform* branch (an early `s_cbranch_scc1` to `s_endpgm` on
            // a constant, say) is reached by every invocation or by none, so a barrier there cannot
            // hang; it just does not post-dominate the entry. Without this the lens-flare mip chains
            // (`CS_GeneratePowerOfTwoMips`: ds_write by lane 32, ds_read by lane 0 in one console
            // wave, no `s_barrier`) got no barrier at all (archdiff `ub:race`, host 32 only).
            let wg_uniform = super::barrier_flow::workgroup_uniform_blocks(program, ir, st);
            let after_exit = super::barrier_flow::reachable_from_exits(n, &successors, &guarded_early_exit);
            for b in 0..n {
                if reachable[b] && !in_cycle[b] && !guarded_early_exit[b] && wg_uniform[b] && !after_exit[b] {
                    uniform_blocks[b] = true;
                }
            }
        }

        // Per-block LDS summaries (respecting explicit `s_barrier`).
        let mut blk_has_s_barrier = vec![false; n];
        let mut blk_writes_after_last_barrier = vec![false; n];
        let mut blk_accesses_before_first_barrier = vec![false; n];
        let mut blk_has_internal_lds = vec![false; n];
        for (b, block) in ir.blocks.iter().enumerate() {
            let mut seen_barrier = false;
            let mut dirty = false;
            for inst in &block.insts {
                if inst.name() == "s_barrier" {
                    blk_has_s_barrier[b] = true;
                    seen_barrier = true;
                    dirty = false;
                    continue;
                }
                if let Some(acc) = lds_access(inst) {
                    blk_has_internal_lds[b] = true;
                    if !seen_barrier {
                        blk_accesses_before_first_barrier[b] = true;
                    }
                    if matches!(acc, LdsAccess::PlainWrite | LdsAccess::Atomic) {
                        dirty = true;
                    }
                }
            }
            blk_writes_after_last_barrier[b] = dirty;
        }

        // Backward fixpoint: `access_from[b]` = block `b` or a successor reaches
        // an LDS access before hitting an explicit `s_barrier`.
        let mut access_from = blk_accesses_before_first_barrier.clone();
        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..n {
                if access_from[b] || blk_has_s_barrier[b] {
                    continue;
                }
                if successors[b].iter().any(|&t| access_from[t]) {
                    access_from[b] = true;
                    changed = true;
                }
            }
        }
        let has_lds_access_after: Vec<bool> = (0..n)
            .map(|b| successors[b].iter().any(|&t| access_from[t]))
            .collect();

        // Forward fixpoint: `dirty_in[b]` = some path from 0 to `b` has an
        // unbarriered LDS write/atomic (uniform blocks with `has_lds_access_after`
        // emit an exit barrier, clearing their outgoing dirty state).
        let mut dirty_in = vec![false; n];
        changed = true;
        while changed {
            changed = false;
            for u in 0..n {
                if !reachable[u] {
                    continue;
                }
                let dirty_out = if uniform_blocks[u] && has_lds_access_after[u] {
                    false
                } else if blk_writes_after_last_barrier[u] {
                    true
                } else if blk_has_s_barrier[u] {
                    false
                } else {
                    dirty_in[u]
                };
                if dirty_out {
                    for &t in &successors[u] {
                        if !dirty_in[t] {
                            dirty_in[t] = true;
                            changed = true;
                        }
                    }
                }
            }
        }

        if std::env::var_os("VICTORY_LDS_BARRIER_TRACE").is_some() {
            for b in 0..n {
                eprintln!(
                    "lds barrier block {b}: uniform={} postdom={} cycle={} guarded_exit={} lds={} dirty_in={} access_from={}",
                    uniform_blocks[b], post_dom_entry[b], in_cycle[b], guarded_early_exit[b], blk_has_internal_lds[b], dirty_in[b], access_from[b]
                );
            }
        }
        let needs_entry_barrier: Vec<bool> = (0..n)
            .map(|b| b > 0 && uniform_blocks[b] && dirty_in[b] && access_from[b])
            .collect();

        let needs_machine_block_sync: Vec<bool> = (0..n)
            .map(|b| {
                b > 0
                    && uniform_blocks[b]
                    && (needs_entry_barrier[b]
                        || blk_has_internal_lds[b]
                        || (dirty_in[b] && has_lds_access_after[b]))
            })
            .collect();
        let needs_machine_sync = needs_machine_block_sync.iter().any(|&v| v);

        Self {
            active: true,
            uniform_blocks,
            needs_entry_barrier,
            has_lds_access_after,
            needs_machine_block_sync,
            needs_machine_sync,
            phase: LdsPhase::Clean,
            guard_closed_since_write: false,
        }
    }
}

pub(super) fn reachable_from_entry(n: usize, successors: &[Vec<usize>]) -> Vec<bool> {
    let mut seen = vec![false; n];
    let mut q = VecDeque::new();
    seen[0] = true;
    q.push_back(0);
    while let Some(u) = q.pop_front() {
        for &t in &successors[u] {
            if t < n && !seen[t] {
                seen[t] = true;
                q.push_back(t);
            }
        }
    }
    seen
}

/// Post-dominators of entry block `0`, treating any block with a guarded early
/// exit (`s_endpgm`/`s_trap` under a lane guard) as also having an edge to the
/// virtual exit `n`.
pub(super) fn post_dominates_entry(
    n: usize,
    successors: &[Vec<usize>],
    guarded_early_exit: &[bool],
) -> Vec<bool> {
    let words = (n + 1).div_ceil(64);
    let mut all = vec![u64::MAX; words];
    let spare = words * 64 - (n + 1);
    if spare > 0 {
        *all.last_mut().expect("at least one word") &= u64::MAX >> spare;
    }
    let mut post = vec![all.clone(); n];
    let mut exit = vec![0u64; words];
    exit[n / 64] |= 1 << (n % 64);

    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..n {
            let mut next = if successors[i].is_empty() {
                exit.clone()
            } else {
                let mut acc = if guarded_early_exit[i] {
                    exit.clone()
                } else {
                    all.clone()
                };
                for &target in &successors[i] {
                    for (w, v) in acc.iter_mut().zip(&post[target]) {
                        *w &= *v;
                    }
                }
                acc
            };
            next[i / 64] |= 1 << (i % 64);
            if next != post[i] {
                post[i] = next;
                changed = true;
            }
        }
    }
    // Entry must be able to reach the virtual exit `n`.
    if (post[0][n / 64] >> (n % 64)) & 1 == 0 {
        return vec![false; n];
    }
    (0..n)
        .map(|b| (post[0][b / 64] >> (b % 64)) & 1 != 0)
        .collect()
}

/// Returns `true` for each block `b` that can reach itself in >= 1 CFG edges.
pub(crate) fn blocks_in_cycles(n: usize, successors: &[Vec<usize>]) -> Vec<bool> {
    let mut in_cycle = vec![false; n];
    let mut seen = vec![false; n];
    let mut q = VecDeque::new();
    for start in 0..n {
        seen.fill(false);
        q.clear();
        for &t in &successors[start] {
            if t < n && !seen[t] {
                seen[t] = true;
                q.push_back(t);
            }
        }
        while let Some(u) = q.pop_front() {
            if u == start {
                in_cycle[start] = true;
                break;
            }
            for &t in &successors[u] {
                if t < n && !seen[t] {
                    seen[t] = true;
                    q.push_back(t);
                }
            }
        }
    }
    in_cycle
}

impl<'a> Emitter<'a> {
    /// Emits `OpControlBarrier(Workgroup, Workgroup, AcquireRelease | WorkgroupMemory)`.
    pub(crate) fn emit_workgroup_lds_barrier(&mut self, b: &mut Builder) {
        self.flush_and_clear_ssa(b);
        let scope = b.constant_u32(WORKGROUP);
        let semantics = b.constant_u32(ACQUIRE_RELEASE_WORKGROUP);
        b.control_barrier(scope, scope, semantics);
    }

    /// Called at the start of `block_body` (before phis and instructions).
    pub(crate) fn lds_barrier_on_block_enter(&mut self, b: &mut Builder, block: usize) {
        self.lds_plan.phase = LdsPhase::Clean;
        self.lds_plan.guard_closed_since_write = false;
        if !self.lds_plan.active {
            return;
        }
        if let Some(machine) = self.machine {
            if self.lds_plan.needs_machine_block_sync[block]
                && let (Some(waiting), Some(last_blk)) =
                    (machine.at_barrier, machine.last_barrier_block)
            {
                // First arrival at uniform block `block > 0`: park this lane
                // at `plain` (`compute_sync_step`) keeping `pc == block`. Once
                // all 64 lanes reach `block`, `compute_sync_step` runs the
                // uniform `OpControlBarrier` and releases every lane into
                // `block` simultaneously on the next iteration.
                let prev = b.load(self.types.i32_, last_blk);
                let this_blk = b.constant_i32(block as i32);
                let need = b.inotequal(self.types.bool_, prev, this_blk);
                let wait_blk = b.reserve_label();
                let run_blk = b.reserve_label();
                b.selection_merge(run_blk, 0);
                b.branch_conditional(need, wait_blk, run_blk);
                b.label(wait_blk.label);
                b.store(last_blk, this_blk);
                let t = b.constant_bool(true);
                b.store(waiting, t);
                let next = b.at(machine.continue_at);
                b.branch(next);
                b.label(run_blk.label);
                self.block = run_blk.label;
            }
            return;
        }
        if self.lds_plan.needs_entry_barrier[block] {
            self.emit_workgroup_lds_barrier(b);
        }
    }

    /// Called in `guard.rs` when `close_guard` closes an open lane guard.
    pub(crate) fn lds_barrier_on_guard_close(&mut self) {
        if self.lds_plan.active && self.lds_plan.phase != LdsPhase::Clean {
            self.lds_plan.guard_closed_since_write = true;
        }
    }

    /// Called in `guard.rs` at a **provably uniform** point inside `block`
    /// (immediately after `close_guard`, before any new guard opens or before
    /// an unguarded instruction executes).
    pub(crate) fn lds_barrier_before_inst(&mut self, b: &mut Builder, block: usize, inst: &Inst) {
        if !self.lds_plan.active
            || !self.lds_plan.uniform_blocks[block]
            || (self.machine.is_some() && block > 0)
        {
            return;
        }
        let Some(acc) = lds_access(inst) else {
            return;
        };
        let need = match (self.lds_plan.phase, acc) {
            (LdsPhase::Clean, _) => false,
            (LdsPhase::DirtyWrite, LdsAccess::Read | LdsAccess::Atomic) => true,
            (LdsPhase::DirtyWrite, LdsAccess::PlainWrite) => self.lds_plan.guard_closed_since_write,
            (LdsPhase::DirtyAtomic, LdsAccess::Read | LdsAccess::PlainWrite) => true,
            (LdsPhase::DirtyAtomic, LdsAccess::Atomic) => false,
        };
        if need {
            self.emit_workgroup_lds_barrier(b);
            self.lds_plan.phase = LdsPhase::Clean;
            self.lds_plan.guard_closed_since_write = false;
        }
    }

    /// Updates dirty LDS state after `inst` has been emitted.
    pub(crate) fn lds_barrier_after_inst(&mut self, block: usize, inst: &Inst) {
        if !self.lds_plan.active || !self.lds_plan.uniform_blocks[block] {
            return;
        }
        if inst.name() == "s_barrier" {
            self.lds_plan.phase = LdsPhase::Clean;
            self.lds_plan.guard_closed_since_write = false;
            return;
        }
        match lds_access(inst) {
            Some(LdsAccess::PlainWrite) => {
                self.lds_plan.phase = LdsPhase::DirtyWrite;
                self.lds_plan.guard_closed_since_write = false;
            }
            Some(LdsAccess::Atomic) => {
                self.lds_plan.phase = LdsPhase::DirtyAtomic;
                self.lds_plan.guard_closed_since_write = false;
            }
            Some(LdsAccess::Read) | None => {}
        }
    }

    /// Called at the end of `block_body` (after `close_guard`, before `exit`).
    pub(crate) fn lds_barrier_on_block_exit(&mut self, b: &mut Builder, block: usize) {
        if !self.lds_plan.active
            || !self.lds_plan.uniform_blocks[block]
            || self.lds_plan.phase == LdsPhase::Clean
            || !self.lds_plan.has_lds_access_after[block]
            || (self.machine.is_some() && block > 0)
        {
            return;
        }
        self.emit_workgroup_lds_barrier(b);
        self.lds_plan.phase = LdsPhase::Clean;
        self.lds_plan.guard_closed_since_write = false;
    }

    /// Uniform loop-level workgroup barrier step for `Stage::Compute`
    /// state-machine shaders with `compute_sync` (deadlock-free by design).
    pub(crate) fn compute_sync_step(
        &mut self,
        b: &mut Builder,
        machine: Machine,
        waiting: Id,
        sync: Id,
    ) {
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let zero_u = b.constant_u32(0);
        let one_u = b.constant_u32(1);
        let zero_i = b.constant_i32(0);
        let scope = b.constant_u32(WORKGROUP);
        let sem = b.constant_u32(ACQUIRE_RELEASE_WORKGROUP);
        let sem_none = b.constant_u32(0);
        let ptr_ty = b.pointer(StorageClass::Workgroup, u32_);
        let idx = self
            .interface
            .builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex)
            .copied()
            .map(|r| b.load(u32_, r.variable.id))
            .unwrap_or(zero_u);
        let is0 = b.iequal(bool_, idx, zero_u);

        // 1. Lane 0 clears sync[0]=any_alive and sync[1]=any_unblocked.
        let clr_blk = b.reserve_label();
        let clr_done = b.reserve_label();
        b.selection_merge(clr_done, 0);
        b.branch_conditional(is0, clr_blk, clr_done);
        b.label(clr_blk.label);
        let p0 = b.access_chain(ptr_ty, sync, &[zero_u]);
        let p1 = b.access_chain(ptr_ty, sync, &[one_u]);
        b.store(p0, zero_u);
        b.store(p1, zero_u);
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
        let p0 = b.access_chain(ptr_ty, sync, &[zero_u]);
        let _ = b.atomic_iincrement(u32_, p0, scope.0, sem_none.0);
        b.branch(a_done);
        b.label(a_done.label);

        let u_blk = b.reserve_label();
        let u_done = b.reserve_label();
        b.selection_merge(u_done, 0);
        b.branch_conditional(unblocked, u_blk, u_done);
        b.label(u_blk.label);
        let p1 = b.access_chain(ptr_ty, sync, &[one_u]);
        let _ = b.atomic_iincrement(u32_, p1, scope.0, sem_none.0);
        b.branch(u_done);
        b.label(u_done.label);
        b.control_barrier(scope, scope, sem);

        // 3. Release all barrier-waiting lanes once no unblocked lane remains.
        let p1_r = b.access_chain(ptr_ty, sync, &[one_u]);
        let unblocked_cnt = b.load(u32_, p1_r);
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

        // 4. Uniform loop exit when no alive lane remains.
        let p0_r = b.access_chain(ptr_ty, sync, &[zero_u]);
        let alive_cnt = b.load(u32_, p0_r);
        // A fast subgroup can otherwise enter the next step and clear both
        // words while another subgroup still needs this step's counts.
        b.control_barrier(scope, scope, sem);
        let all_done = b.iequal(bool_, alive_cnt, zero_u);
        let after_blk = b.at(machine.after);
        let back_blk = b.at(machine.backedge);
        b.branch_conditional(all_done, after_blk, back_blk);
    }
}
