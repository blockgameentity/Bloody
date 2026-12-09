//! `v_readlane_b32` across the two host subgroups of one console wave64.
//!
//! On a host of 32-lane waves a console wave of 64 lanes is two subgroups of
//! one workgroup (`wave.rs`), and no subgroup operation reaches the other.
//! What does reach it is workgroup memory plus a barrier, which is only safe
//! where every invocation of the workgroup arrives together: an
//! `OpControlBarrier` that some invocations never reach hangs the card
//! (`Xid 109`). So the exchange is emitted **only at provably uniform points**
//! (the same rule as `lds_barrier.rs`: a block every invocation runs exactly
//! once, outside any cycle, before any guarded exit, with no lane guard open;
//! in state-machine mode only block 0). Anywhere else the old behaviour
//! stands (a refusal, the spill variables, or the documented lane-32/36
//! answers), because a barrier in divergent flow is worse than a refusal.
//!
//! The exchange: every invocation stores its word at `xchg[LocalInvocationIndex]`,
//! all meet at a barrier, each loads `xchg[(index & !63) + lane]` (the lane of
//! *its own console wave*), and a second barrier keeps the next exchange from
//! overwriting words a slower warp has not read yet. It needs a workgroup that
//! is a whole number of console waves (so `(index & !63) + lane` exists) and at
//! most 1024 invocations.
//!
//! Not coverable here: a `v_readlane_b32` inside a loop whose back edge depends
//! on the value it reads (`CS_DefragHeap_ComputeRelocations`'s look-back loop,
//! lane 63): each console wave may iterate a different number of times, so no
//! workgroup barrier is uniform there and the refusal stays.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program};
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::structure::Structured;
use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, StorageClass};
use victory_spirv::module::Id;

use crate::module::Module;

use super::lds_barrier::{blocks_in_cycles, post_dominates_entry, reachable_from_entry};
use super::{Emitter, wave};

/// Most invocations the exchange array covers (a Vulkan minimum for
/// `maxComputeWorkGroupInvocations`, and 4 KiB of shared memory).
const MAX_INVOCATIONS: u32 = 1024;

/// The plan: which blocks may exchange, and the workgroup's size.
#[derive(Default)]
pub(crate) struct LaneXchg {
    /// Invocations in the workgroup; `None` when nothing exchanges.
    pub(crate) size: Option<u32>,
    /// Blocks every invocation of the workgroup runs exactly once.
    pub(crate) uniform: Vec<bool>,
    /// The workgroup array of dwords, once declared.
    pub(crate) var: Option<Id>,
    /// The word the next `v_readlane_b32` arm returns, made at its uniform point.
    pub(crate) pending: Option<Id>,
}

impl LaneXchg {
    /// Plans the exchange for `program` on a host of `host_lanes`-wide waves.
    pub(crate) fn analyze(
        program: &NativeProgram,
        ir: &Program,
        st: &Structured,
        host_lanes: u32,
    ) -> Self {
        if program.stage != HwStage::Cs
            || !ir.wave64
            || host_lanes >= wave::CONSOLE_WAVE
            // Opt-in (`VICTORY_LANE_XCHG=1`) until measured on the GPU: it adds
            // workgroup barriers, and a barrier a lane misses is an Xid 109.
            || !std::env::var_os("VICTORY_LANE_XCHG").is_some_and(|v| v == "1")
        {
            return Self::default();
        }
        let StageIo::Cs(cs) = &program.io else {
            return Self::default();
        };
        let size = cs.threads.iter().map(|t| (*t).max(1)).product::<u32>();
        if size % wave::CONSOLE_WAVE != 0 || size > MAX_INVOCATIONS {
            return Self::default();
        }
        if !ir.blocks.iter().any(|blk| blk.insts.iter().any(|i| wants_exchange(i, host_lanes))) {
            return Self::default();
        }
        let n = ir.blocks.len();
        let succ: Vec<Vec<usize>> = ir.blocks.iter().map(|b| b.exit.successors()).collect();
        let early: Vec<bool> = (0..n)
            .map(|b| {
                ir.blocks[b].insts.iter().enumerate().any(|(at, inst)| {
                    matches!(inst.name(), "s_endpgm" | "s_trap")
                        && st.guards.get(b).and_then(|g| g.get(at)).copied().flatten().is_some()
                })
            })
            .collect();
        let reach = reachable_from_entry(n, &succ);
        let post = post_dominates_entry(n, &succ, &early);
        let cyc = blocks_in_cycles(n, &succ);
        let uniform = (0..n).map(|b| reach[b] && post[b] && !cyc[b] && !early[b]).collect();
        Self {
            size: Some(size),
            uniform,
            var: None,
            pending: None,
        }
    }

    /// Declares the exchange array in `module`.
    pub(crate) fn declare(&mut self, module: &mut Module) {
        if let Some(size) = self.size {
            let u32_ty = module.u32_ty;
            let arr = module.builder().array(u32_ty, size);
            self.var = Some(module.global(arr, StorageClass::Workgroup).id);
        }
    }
}

/// Whether a `v_readlane_b32` reads a lane the host's own subgroup cannot
/// reliably answer: a constant at or past the host wave, or a lane in an SGPR.
fn wants_exchange(inst: &Inst, host_lanes: u32) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    inst.name() == "v_readlane_b32"
        && matches!(v.src[0], Operand::Vector { .. })
        && wave::constant_lane(v.src[1]).is_none_or(|lane| lane >= host_lanes)
}

impl Emitter<'_> {
    /// At the uniform point before `inst` in block `block`: when it is a
    /// `v_readlane_b32` this plan covers, runs the exchange and keeps the word
    /// for the instruction's arm ([`Emitter::take_lane_xchg`]).
    pub(crate) fn lane_xchg_before_inst(&mut self, b: &mut Builder, block: usize, inst: &Inst) {
        self.lane_xchg.pending = None;
        let Some(var) = self.lane_xchg.var else {
            return;
        };
        if !self.lane_xchg.uniform.get(block).copied().unwrap_or(false)
            || (self.machine.is_some() && block > 0)
            || !wants_exchange(inst, self.host_lanes)
        {
            return;
        }
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        // A spilled lane (`hi_lane_keys`) is a function variable already.
        if let Operand::Vector { reg, .. } = v.src[0]
            && let Some(lane) = wave::constant_lane(v.src[1])
            && self.hi_lane_keys.contains(&(reg, lane))
        {
            return;
        }
        let Some(index_var) = self
            .interface
            .builtin(BuiltIn::LocalInvocationIndex)
            .copied()
            .map(|r| r.variable.id)
        else {
            return;
        };
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let ptr = b.pointer(StorageClass::Workgroup, u32_);
        let word = self.bits_of(b, inst, v.src[0]);
        let lane_raw = self.bits_of(b, inst, v.src[1]);
        let index = b.load(u32_, index_var);
        let word_u = b.bitcast(u32_, word);
        let mine = b.access_chain(ptr, var, &[index]);
        b.store(mine, word_u);
        self.emit_workgroup_lds_barrier(b);
        // The lane of this invocation's own console wave.
        let lane_u = b.bitcast(u32_, lane_raw);
        let c63 = b.constant_u32(63);
        let lane_in_wave = b.bitwise_and(u32_, lane_u, c63);
        let not63 = b.constant_u32(!63);
        let base = b.bitwise_and(u32_, index, not63);
        let from = b.iadd(u32_, base, lane_in_wave);
        let theirs = b.access_chain(ptr, var, &[from]);
        let got = b.load(u32_, theirs);
        let got = b.bitcast(i32_, got);
        // Hold the read in a variable across the second barrier, which clears SSA.
        let hold = self.new_variable(b, i32_);
        b.store(hold, got);
        self.emit_workgroup_lds_barrier(b);
        let got = b.load(i32_, hold);
        self.lane_xchg.pending = Some(got);
    }

    /// The word [`Emitter::lane_xchg_before_inst`] made for this instruction.
    pub(crate) fn take_lane_xchg(&mut self) -> Option<Id> {
        self.lane_xchg.pending.take()
    }
}
