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
//! Not coverable by a workgroup barrier: a `v_readlane_b32` inside a loop whose
//! back edge depends on the value it reads (`CS_DefragHeap_ComputeRelocations`'s
//! look-back loop, lane 63): each console wave may iterate a different number
//! of times, so no workgroup barrier is uniform there. Those, and every other
//! constant lane past the host wave, go through `lane_rendezvous.rs`: a
//! bounded two-party rendezvous of the console wave's own halves, opt-in
//! (`VICTORY_LANE_XCHG=rendezvous`; unset or `0` is the refusal, `=1` adds the barrier
//! exchange at uniform points).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program};
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::structure::Structured;
use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, StorageClass};
use victory_spirv::module::Id;

use crate::module::Module;

use super::lds_barrier::{blocks_in_cycles, post_dominates_entry, reachable_from_entry};
use super::lane_rendezvous::is_collective_kind;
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
    /// Blocks whose branch may send lanes of the workgroup apart (the exact plan).
    pub(crate) split: Vec<bool>,
    /// Instructions whose scalar words one half publishes for the whole workgroup ([`super::lane_agree`]).
    pub(crate) agreed: super::lane_agree::Agreed,
    /// Of them: registers written and not published yet.
    pub(crate) owed: Vec<(victory_shader::ir::Reg, victory_shader::ir::Value)>,
    /// The workgroup array of dwords, once declared.
    pub(crate) var: Option<Id>,
    /// The word the next `v_readlane_b32` arm returns, made at its uniform point.
    pub(crate) pending: Option<Id>,
    /// Adjacent first-lane reads published together in one exact exchange.
    pub(crate) first_words: Vec<((usize, usize), Id)>,
    /// Adjacent constant-lane reads published together in one exact exchange.
    pub(crate) read_words: Vec<((usize, usize), Id)>,
    /// Barrier exchange at uniform points (`VICTORY_LANE_XCHG=1`).
    pub(crate) barrier: bool,
    /// The bounded rendezvous of the console wave's halves anywhere else
    /// ([`super::lane_rendezvous`]); the default, `VICTORY_LANE_XCHG=0` is off.
    pub(crate) spin: bool,
    /// Per-wave arrival counters, indexed like `var`.
    pub(crate) counters: Option<Id>,
    /// Second word for the bounded rendezvous. Exact exchanges use only `var`.
    pub(crate) aux: Option<Id>,
    /// This invocation's count of exchanges made.
    pub(crate) phase: Option<Id>,
    /// Polls this invocation has spent in all its rendezvous waits.
    pub(crate) spent: Option<Id>,
    /// Set while a collective instruction runs unguarded ([`super::lane_rendezvous`]).
    pub(crate) collective: bool,
    /// That instruction's own lane-active bit, when the lane analysis gave it a guard.
    pub(crate) active: Option<Id>,
    /// The exact mode: the console wave is the whole workgroup, every exchange
    /// is two workgroup barriers at a point every invocation reaches, no poll.
    pub(crate) exact: bool,
    /// The block being emitted is a uniform point of the exact plan.
    pub(crate) site_ok: bool,
    /// The exact plan's arrays have two banks used in turn: one barrier per
    /// exchange ([`super::lane_exact::banks_enabled`]).
    pub(crate) banks: bool,
    /// This invocation's count of exact exchanges made (picks the bank).
    pub(crate) xphase: Option<Id>,
}

impl LaneXchg {
    /// Plans the exchange for `program` on a host of `host_lanes`-wide waves.
    pub(crate) fn analyze(
        program: &NativeProgram,
        ir: &Program,
        st: &Structured,
        host_lanes: u32,
    ) -> Self {
        // `VICTORY_LANE_XCHG`: unset or `0` is off (a lane past the host wave is
        // refused by name, the behaviour before the rendezvous); `rendezvous` (or
        // `2`) is the bounded rendezvous of the console wave's halves; `1` adds
        // workgroup barriers at uniform points (a barrier a lane misses is an
        // Xid 109). Off by default since 2026-12-09: with the rendezvous on, world
        // loads still ended in Xid 109 (h109-2, a submission holding
        // `CS_GenerateShaderBinOffsets`), and its poll bound is per invocation, so
        // a dispatch of many workgroups whose partner half is absent pays it per
        // workgroup.
        let mode = std::env::var("VICTORY_LANE_XCHG").unwrap_or_default();
        if !matches!(mode.as_str(), "1" | "2" | "rendezvous") {
            return Self::analyze_exact(program, ir, st, host_lanes, mode == "0");
        }
        if program.stage != HwStage::Cs
            || !ir.wave64
            || host_lanes >= wave::CONSOLE_WAVE
            || !matches!(mode.as_str(), "1" | "2" | "rendezvous")
        {
            return Self::default();
        }
        let barrier = mode == "1";
        let StageIo::Cs(cs) = &program.io else {
            return Self::default();
        };
        let size = cs.threads.iter().map(|t| (*t).max(1)).product::<u32>();
        if size % wave::CONSOLE_WAVE != 0 || size > MAX_INVOCATIONS {
            return Self::default();
        }
        let wanted = ir.blocks.iter().any(|blk| {
            blk.insts
                .iter()
                .any(|i| (barrier && wants_exchange(i, host_lanes)) || is_collective_kind(i))
        });
        if !wanted {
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
        let uniform: Vec<bool> =
            (0..n).map(|b| reach[b] && post[b] && !cyc[b] && !early[b]).collect();
        // With barriers on, the rendezvous is only declared (and its entry
        // barrier paid) when a covered read sits outside block 0 or a uniform
        // block, where no barrier is placed.
        let spin = !barrier
            || ir.blocks.iter().enumerate().any(|(b, blk)| {
                blk.insts.iter().any(|i| {
                    is_collective_kind(i) && (b > 0 || !uniform[b] || !wants_exchange(i, host_lanes))
                })
            });
        Self {
            size: Some(size),
            uniform,
            split: Vec::new(),
            agreed: Default::default(),
            owed: Vec::new(),
            var: None,
            pending: None,
            first_words: Vec::new(),
            read_words: Vec::new(),
            barrier,
            spin,
            counters: None,
            aux: None,
            phase: None,
            spent: None,
            collective: false,
            active: None,
            exact: false,
            site_ok: false,
            banks: false,
            xphase: None,
        }
    }

    /// Declares the exchange array in `module`.
    pub(crate) fn declare(&mut self, module: &mut Module) {
        if let Some(size) = self.size {
            let u32_ty = module.u32_ty;
            // Two banks of the exact plan's arrays when they take turns.
            let words = if self.exact && self.banks { size * 2 } else { size };
            let arr = module.builder().array(u32_ty, words);
            self.var = Some(module.global(arr, StorageClass::Workgroup).id);
            if self.spin {
                let arr = module.builder().array(u32_ty, size);
                self.counters = Some(module.global(arr, StorageClass::Workgroup).id);
                let arr = module.builder().array(u32_ty, size);
                self.aux = Some(module.global(arr, StorageClass::Workgroup).id);
            }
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
        if !self.lane_xchg.barrier
            || !self.lane_xchg.uniform.get(block).copied().unwrap_or(false)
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

    /// The word of a `v_readlane_b32` the exchange covers: the barrier's, made
    /// at the uniform point ([`Emitter::lane_xchg_before_inst`]), or the
    /// rendezvous's ([`Emitter::lane_rendezvous`]).
    pub(crate) fn take_lane_xchg(&mut self, b: &mut Builder, inst: &Inst) -> Option<Id> {
        self.lane_xchg
            .pending
            .take()
            .or_else(|| self.lane_rendezvous(b, inst))
    }
}
