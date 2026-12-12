//! The exact cross-half exchange of a console wave64 that is the whole host
//! workgroup (64 invocations, two host subgroups of 32).
//!
//! No rendezvous, no poll: every invocation stores its words in a workgroup
//! slot, all meet at an `OpControlBarrier`, each reads the slot of the lane it
//! wants, and a second barrier keeps the next exchange from overwriting a word
//! a slower half has not read. That is legal only where every invocation of the
//! workgroup arrives, so the plan has two halves:
//!
//! * the structuriser does not skip a region over a wave-wide mask test
//!   (`s_cbranch_execz` / `vccz` forward, [`victory_shader::structure::mask_skip`]):
//!   both halves enter it and each instruction keeps its lane guard, which is
//!   what the console does (a lane outside EXEC changes nothing);
//! * an exchange is made only in a block every invocation runs exactly once
//!   (post-dominates the entry, outside any cycle, before any guarded exit),
//!   judged on that graph. Anywhere else the old answer stands.
//!
//! `VICTORY_LANE_EXACT=0` turns the plan off, `=all` gives it to every program of the shape
//! (default: one the old plan refuses, or with no loop; `=refused` only the former); `VICTORY_LANE_XCHG=1|rendezvous`
//! keeps the barrier-at-uniform-points and the bounded poll respectively.

use victory_shader::ir::Program;
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::structure::{Atom, Bool, LaneExit, Structured};

use super::lane_rendezvous::is_collective_kind;
use super::lds_barrier::{blocks_in_cycles, reachable_from_entry};
use super::{lane_xchg::LaneXchg, wave};

/// Whether `program` gets the exact plan: a compute wave64 that is a whole
/// workgroup of 64 invocations on a host of narrower waves, reading across the
/// halves somewhere.
pub fn exact_wanted(program: &NativeProgram, ir: &Program) -> bool {
    if std::env::var("VICTORY_LANE_EXACT").is_ok_and(|v| v == "0")
        || matches!(
            std::env::var("VICTORY_LANE_XCHG").unwrap_or_default().as_str(),
            "1" | "2" | "rendezvous"
        )
    {
        return false;
    }
    if program.stage != HwStage::Cs || !ir.wave64 || wave::host_lanes() >= wave::CONSOLE_WAVE {
        return false;
    }
    let StageIo::Cs(cs) = &program.io else {
        return false;
    };
    // `VICTORY_SPILL_LANES=1`: a read of an SGPR spill slot is a variable load, no exchange.
    let slots = if super::spill_lanes::enabled() {
        super::spill_lanes::collect(ir, wave::host_lanes())
    } else {
        Default::default()
    };
    let shape = cs.threads.iter().map(|t| (*t).max(1)).product::<u32>() == wave::CONSOLE_WAVE
        && ir.blocks.iter().any(|blk| {
            blk.insts.iter().any(|i| is_collective_kind(i) && !super::spill_lanes::reads_slot(i, &slots))
        });
    // Default: a program the old plan refuses (`retrying` sets FORCED for its
    // second try), and a loop-free one: its exchanges cost a few barriers per
    // dispatch, while `readlane 32` read as 0 halves a wave64 sum and the
    // compaction after it (`tiled_lighting:CS_MaterialTilesInitial`: each half
    // added its own tile count, so the lighting pass's indirect draws were
    // wrong). `VICTORY_LANE_EXACT=all` gives it to every such program (a loop
    // in a skip-free region runs for all lanes: the BatchCull kernels took
    // 250-390 ms a dispatch), `=refused` keeps the old default.
    let mode = std::env::var("VICTORY_LANE_EXACT").unwrap_or_default();
    shape && (FORCED.with(|f| f.get()) || mode == "all" || (mode != "refused" && loop_free(ir)))
}

/// Whether no block of `ir` is on a cycle.
fn loop_free(ir: &Program) -> bool {
    let succ: Vec<Vec<usize>> = ir.blocks.iter().map(|b| b.exit.successors()).collect();
    !blocks_in_cycles(succ.len(), &succ).iter().any(|&c| c)
}

thread_local! {
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` as today; when it is refused for a lane exchange across the two
/// host waves, runs it again with the exact plan. A program that translates
/// today keeps today's code (no new barriers in a shader that renders).
pub fn retrying<T>(f: impl Fn() -> Result<T, crate::Error>) -> Result<T, crate::Error> {
    let first = f();
    match &first {
        Err(e) if e.to_string().contains("is two host waves") => {
            FORCED.with(|c| c.set(true));
            let second = f();
            FORCED.with(|c| c.set(false));
            if second.is_ok() { second } else { first }
        }
        _ => first,
    }
}

impl LaneXchg {
    /// The plan of [`exact_wanted`] programs; everything else is the default.
    pub(crate) fn analyze_exact(
        program: &NativeProgram,
        ir: &Program,
        st: &Structured,
        _host_lanes: u32,
        off: bool,
    ) -> Self {
        if off || !exact_wanted(program, ir) {
            return Self::default();
        }
        let n = ir.blocks.len();
        // The graph as lanes run it: a branch whose lane condition is constant
        // goes one way; one over `Uniform` atoms only goes the same way in every
        // invocation; anything else is divergent.
        let mut succ: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut divergent = vec![false; n];
        for b in 0..n {
            succ.push(match st.exits.get(b) {
                Some(&LaneExit::Branch { when, taken, not_taken }) => {
                    if when == Bool::FALSE {
                        vec![not_taken]
                    } else if when == Bool::TRUE {
                        vec![taken]
                    } else {
                        // A whole-wave skip (`whole_wave.rs`) is the wave's: in this plan the
                        // wave is the workgroup, and its test an exchange at a uniform point.
                        divergent[b] = !st.wave_skips.contains_key(&b)
                            && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)));
                        vec![taken, not_taken]
                    }
                }
                _ => ir.blocks[b].exit.successors(),
            });
        }
        let early: Vec<bool> = (0..n)
            .map(|b| {
                ir.blocks[b].insts.iter().enumerate().any(|(at, inst)| {
                    matches!(inst.name(), "s_endpgm" | "s_trap")
                        && st.guards.get(b).and_then(|g| g.get(at)).copied().flatten().is_some()
                })
            })
            .collect();
        // A guarded exit lets some lanes leave: it divides the lanes like a branch.
        (0..n).for_each(|b| divergent[b] |= early[b]);
        let reach = reachable_from_entry(n, &succ);
        let cyc = blocks_in_cycles(n, &succ);
        // `to` is reached from `from` along some path (not counting `from` itself unless on a cycle).
        let reaches = |from: usize, to: usize| -> bool {
            let mut seen = vec![false; n];
            let mut stack = succ[from].clone();
            while let Some(x) = stack.pop() {
                if x == to {
                    return true;
                }
                if !std::mem::replace(&mut seen[x], true) {
                    stack.extend(succ[x].iter().copied());
                }
            }
            false
        };
        // Some path from `from` ends the program (or a lane's guarded exit) without passing `via`.
        let escapes = |from: usize, via: usize| -> bool {
            let mut seen = vec![false; n];
            let mut stack = vec![from];
            while let Some(x) = stack.pop() {
                if x == via || std::mem::replace(&mut seen[x], true) {
                    continue;
                }
                if succ[x].is_empty() || early[x] {
                    return true;
                }
                stack.extend(succ[x].iter().copied());
            }
            false
        };
        let uniform = (0..n)
            .map(|blk| {
                reach[blk]
                    && !cyc[blk]
                    && !early[blk]
                    && (0..n).all(|x| !divergent[x] || x == blk || !reaches(x, blk) || !escapes(x, blk))
            })
            .collect();
        Self { size: Some(wave::CONSOLE_WAVE), uniform, exact: true, banks: banks_enabled(), ..Self::default() }
    }
}

/// `VICTORY_XCHG_BANKS` (keyed): `0` gives every exact exchange its trailing barrier back.
pub fn banks_enabled() -> bool {
    !std::env::var_os("VICTORY_XCHG_BANKS").is_some_and(|v| v == "0")
}

impl super::Emitter<'_> {
    /// Entry of an exact plan with banks: this invocation has made no exchange yet.
    pub(crate) fn init_exact_banks(&mut self, b: &mut victory_spirv::builder::Builder) {
        if !(self.lane_xchg.exact && self.lane_xchg.banks && self.lane_xchg.var.is_some()) {
            return;
        }
        let u32_ = self.types.u32_;
        let phase = self.new_variable(b, u32_);
        let zero = b.constant_u32(0);
        b.store(phase, zero);
        self.lane_xchg.xphase = Some(phase);
    }

    /// `mine` stored, a barrier, the words of invocation `from`, and (without banks) a
    /// second barrier (see the module comment); only at a uniform site ([`Self::can_exchange`]).
    ///
    /// With banks ([`banks_enabled`]) exchange `k` uses bank `k & 1` and has no trailing
    /// barrier: every invocation reads bank `k & 1` before it arrives at exchange `k + 1`'s
    /// barrier, and exchange `k + 2` writes that bank only after passing that barrier, so
    /// the read happens before the overwrite. Every invocation makes the same exchanges in
    /// the same order (uniform sites only), so its own count names the same bank.
    pub(crate) fn wave_exchange_exact(
        &mut self,
        b: &mut victory_spirv::builder::Builder,
        mine: [victory_spirv::module::Id; 2],
        from: victory_spirv::module::Id,
    ) -> Option<[victory_spirv::module::Id; 2]> {
        use victory_spirv::enums::{BuiltIn, StorageClass};
        let (Some(xchg), Some(aux)) = (self.lane_xchg.var, self.lane_xchg.aux) else {
            return None;
        };
        let u32_ = self.types.u32_;
        let ptr = b.pointer(StorageClass::Workgroup, u32_);
        let index_var = self.interface.builtin(BuiltIn::LocalInvocationIndex).copied()?.variable.id;
        let index = b.load(u32_, index_var);
        if let (true, Some(phase)) = (self.lane_xchg.banks, self.lane_xchg.xphase) {
            let n = b.load(u32_, phase);
            let one = b.constant_u32(1);
            let next = b.iadd(u32_, n, one);
            b.store(phase, next);
            let parity = b.bitwise_and(u32_, n, one);            let words = b.constant_u32(self.lane_xchg.size.unwrap_or(wave::CONSOLE_WAVE));
            let bank = b.imul(u32_, parity, words);
            let slot = b.iadd(u32_, bank, index);
            for (array, word) in [(xchg, mine[0]), (aux, mine[1])] {
                let at = b.access_chain(ptr, array, &[slot]);
                b.store(at, word);
            }
            self.emit_workgroup_lds_barrier(b);
            let theirs = b.iadd(u32_, bank, from);
            let got = [xchg, aux].map(|array| {
                let at = b.access_chain(ptr, array, &[theirs]);
                b.load(u32_, at)
            });
            return Some(got);
        }
        for (array, word) in [(xchg, mine[0]), (aux, mine[1])] {
            let slot = b.access_chain(ptr, array, &[index]);
            b.store(slot, word);
        }
        self.emit_workgroup_lds_barrier(b);
        let holds = [self.new_variable(b, u32_), self.new_variable(b, u32_)];
        for (array, hold) in [xchg, aux].into_iter().zip(holds) {
            let theirs = b.access_chain(ptr, array, &[from]);
            let got = b.load(u32_, theirs);
            b.store(hold, got);
        }
        self.emit_workgroup_lds_barrier(b);
        Some([b.load(u32_, holds[0]), b.load(u32_, holds[1])])
    }
}
