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
    let shape = group_size_ok(cs.threads.iter().map(|t| (*t).max(1)).product::<u32>())
        && ir.blocks.iter().any(|blk| {
            blk.insts.iter().any(|i| is_collective_kind(i) && !super::spill_lanes::reads_slot(i, &slots))
        });
    // Default: a program the old plan refuses (`retrying` forces the plan for its
    // second try), and a loop-free one: its exchanges cost a few barriers per
    // dispatch, while `readlane 32` read as 0 halves a wave64 sum and the
    // compaction after it (`tiled_lighting:CS_MaterialTilesInitial`: each half
    // added its own tile count, so the lighting pass's indirect draws were
    // wrong). `VICTORY_LANE_EXACT=all` gives it to every such program (a loop
    // in a skip-free region runs for all lanes: the BatchCull kernels took
    // 250-390 ms a dispatch), `=refused` keeps the old default.
    let mode = std::env::var("VICTORY_LANE_EXACT").unwrap_or_default();
    shape && OVERRIDE.get().unwrap_or_else(|| mode == "all" || (mode != "refused" && (loop_free(ir) || loops_wanted())))
}

/// Largest workgroup the plan covers when it is not one console wave (`waves_wanted`).
const MAX_GROUP: u32 = 1024;

/// Whether a workgroup of `size` invocations is one the exact plan covers: one console wave, or
/// (`waves_wanted`) a whole number of them, each console wave being 64 consecutive invocations
/// of `LocalInvocationIndex` (two host subgroups) that exchange among themselves.
fn group_size_ok(size: u32) -> bool {
    size == wave::CONSOLE_WAVE || (waves_wanted() && size % wave::CONSOLE_WAVE == 0 && size <= MAX_GROUP)
}

/// `VICTORY_LANE_EXACT_WAVES` (keyed, default on, `=0` = old): the exact plan also covers wave64
/// programs whose workgroup is several console waves (128 / 256 / 1024 threads). The tiled
/// shadow writers (`cascadeshadows_rendering:CS_ShadowRenderTiled*`, 8 x 16 and 16 x 16
/// threads) take `s_bcnt1_i32_b64 vcc` of "some lane is on a shadow edge" and branch the whole
/// console wave on it (`s_cbranch_scc0`): a host subgroup counted only its own 32 lanes, so the
/// two halves of a console wave took different paths (vodka: "dark square sun/hair shadows on
/// 32-lane GPUs", `by_hash/whole.rs` `LanePairs`, skuza-oss/vodka GPL-3.0). Every barrier of the
/// plan is workgroup-wide and sits where every invocation of the workgroup arrives; the exchange
/// slots are those of the invocation's own console wave (`index & !63`, partner `index ^ 32`),
/// so waves do not mix. A wave never skips a region over a mask test here (`exact_regions`: a
/// skip by one wave while another enters a region with an exchange would leave the barrier
/// short).
pub fn waves_wanted() -> bool {
    !std::env::var("VICTORY_LANE_EXACT_WAVES").is_ok_and(|v| v == "0")
}

/// Whether the workgroup of `program` is more than one console wave.
pub(crate) fn several_waves(program: &NativeProgram) -> bool {
    matches!(&program.io, StageIo::Cs(cs) if cs.threads.iter().map(|t| (*t).max(1)).product::<u32>() > wave::CONSOLE_WAVE)
}

/// `VICTORY_LANE_EXACT_LOOPS=1|narrow` (keyed, default `narrow` since 2026-12-14; `=0` = old): a program
/// with loops gets the exact plan too (b39d/b43: the only runs with a lit HDR target had it; b42 without
/// it: tiled lighting ambient-only, ~1e-4). Its
/// exchange sites judged by control dependence ([`control_uniform`]) instead of "outside every
/// cycle". `tests_ray_chain.rs`: `CS_GenerateRayBinOffsets` (c92d, d523) is an 8-trip uniform loop
/// around divergent inner loops; the old default gave it half-wave sums and scans.
pub fn loops_wanted() -> bool {
    !matches!(std::env::var("VICTORY_LANE_EXACT_LOOPS").as_deref(), Ok("0" | "off"))
}

/// `VICTORY_LANE_EXACT_LOOPS=narrow` (keyed): the loops plan, but the whole workgroup enters a
/// `s_cbranch_execz` region only where the region holds an exchange (or a whole-wave section),
/// and there the branch is the wave's (`exact_regions`): a workgroup with no lane in EXEC skips
/// it after one exchange of the halves' counts, as the console's wave does. `=1` enters every
/// region with every invocation, so a workgroup past the end of the work walks the whole program.
pub fn narrow() -> bool {
    !matches!(std::env::var("VICTORY_LANE_EXACT_LOOPS").as_deref(), Ok("0" | "off" | "1"))
}

/// Per block: every invocation of the workgroup runs it the same number of times, in the same
/// order among the exchanges. That holds when no divergent branch (or guarded exit) decides
/// whether the block runs: the block is not control-dependent on one. A block postdominating a
/// divergent loop's exit (the code after the loop) is not, so it stays a site; a block inside a
/// loop whose back edge is uniform (`s_cmp s26, 8`) is not either. `succ`: the graph as lanes run
/// it; `leaves[b]`: lanes may leave the program at `b` (it also reaches the exit).
fn control_uniform(succ: &[Vec<usize>], divergent: &[bool], leaves: &[bool], reach: &[bool]) -> Vec<bool> {
    let n = succ.len();
    let exit = n;
    let words = (n + 1).div_ceil(64);
    let full = vec![u64::MAX; words];
    let set = |s: &mut [u64], b: usize| s[b / 64] |= 1 << (b % 64);
    let has = |s: &[u64], b: usize| s[b / 64] >> (b % 64) & 1 == 1;
    let next = |b: usize| -> Vec<usize> {
        let mut v = succ[b].clone();
        if succ[b].is_empty() || leaves[b] {
            v.push(exit);
        }
        v
    };
    let mut pdom: Vec<Vec<u64>> = vec![full; n + 1];
    pdom[exit] = vec![0; words];
    set(&mut pdom[exit], exit);
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut acc: Option<Vec<u64>> = None;
            for s in next(b) {
                acc = Some(match acc {
                    None => pdom[s].clone(),
                    Some(a) => a.iter().zip(&pdom[s]).map(|(x, y)| x & y).collect(),
                });
            }
            let mut mine = acc.unwrap_or_else(|| vec![0; words]);
            set(&mut mine, b);
            if mine != pdom[b] {
                pdom[b] = mine;
                changed = true;
            }
        }
    }
    (0..n)
        .map(|blk| {
            reach[blk]
                && !leaves[blk]
                && (0..n).all(|x| {
                    // `blk` is control-dependent on `x`: it postdominates a successor of `x`
                    // and does not strictly postdominate `x` itself.
                    !(divergent[x] || leaves[x])
                        || (has(&pdom[x], blk) && blk != x)
                        || !next(x).iter().any(|&s| has(&pdom[s], blk))
                })
        })
        .collect()
}

/// Whether no block of `ir` is on a cycle.
fn loop_free(ir: &Program) -> bool {
    let succ: Vec<Vec<usize>> = ir.blocks.iter().map(|b| b.exit.successors()).collect();
    !blocks_in_cycles(succ.len(), &succ).iter().any(|&c| c)
}

thread_local! {
    static OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    #[cfg(test)]
    pub(super) static KEPT_DESCRIPTOR_BRANCHES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Retry a cross-half refusal with exchanges. Conversely, walking both arms of a
/// descriptor waterfall can hide the proof that every participating lane writes
/// the descriptor. Retry with the original lane branches and rerun all checks,
/// including the cross-half refusal. Never weaken the descriptor proof itself.
pub fn retrying<T>(f: impl Fn() -> Result<T, crate::Error>) -> Result<T, crate::Error> {
    #[cfg(test)]
    KEPT_DESCRIPTOR_BRANCHES.set(false);
    let first = f();
    let exact = match &first {
        Err(crate::Error::Shader(victory_shader::ShaderError::Unsupported {
            what: "a per-lane descriptor written where some lanes may keep the old one", ..
        })) => false,
        Err(e) if e.to_string().contains("is two host waves") => true,
        _ => return first,
    };
    // A worker survives a translator panic. Restore its plan even on unwind.
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) { OVERRIDE.set(self.0); }
    }
    let _restore = Restore(OVERRIDE.replace(Some(exact)));
    let second = f();
    #[cfg(test)]
    KEPT_DESCRIPTOR_BRANCHES.set(!exact && second.is_ok());
    if second.is_ok() { second } else { first }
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
        let uniform: Vec<bool> = if loops_wanted() {
            control_uniform(&succ, &divergent, &early, &reach)
        } else {
            (0..n)
                .map(|blk| {
                    reach[blk]
                        && !cyc[blk]
                        && !early[blk]
                        && (0..n).all(|x| !divergent[x] || x == blk || !reaches(x, blk) || !escapes(x, blk))
                })
                .collect()
        };
        // `VICTORY_LANE_EXACT_TRACE=1`: why each block is or is not a uniform point (census aid).
        if std::env::var_os("VICTORY_LANE_EXACT_TRACE").is_some() {
            for blk in 0..n {
                let blockers: Vec<usize> =
                    (0..n).filter(|&x| divergent[x] && x != blk && reaches(x, blk) && escapes(x, blk)).collect();
                eprintln!(
                    "lane-exact block {blk} @{:#x}: uniform={} reach={} cyc={} early={} blocked-by {:?} (offsets {:?})",
                    ir.blocks[blk].offset,
                    uniform[blk],
                    reach[blk],
                    cyc[blk],
                    early[blk],
                    blockers,
                    blockers.iter().map(|&x| format!("{:#x}", ir.blocks[x].offset)).collect::<Vec<_>>()
                );
            }
        }
        let size = match &program.io {
            StageIo::Cs(cs) => cs.threads.iter().map(|t| (*t).max(1)).product::<u32>(),
            _ => wave::CONSOLE_WAVE,
        };
        Self { size: Some(size), uniform, exact: true, banks: banks_enabled(), ..Self::default() }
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

#[cfg(test)]
mod tests {
    use super::control_uniform;

    /// `CS_GenerateRayBinOffsets` in miniature: an outer loop with a uniform back edge (3 -> 1)
    /// around a site (1) and a divergent inner loop (2 -> 2).
    #[test]
    fn a_site_in_a_uniform_loop_is_a_site_and_a_divergent_loop_is_not() {
        let succ = vec![vec![1], vec![2], vec![2, 3], vec![1, 4], vec![]];
        let divergent = [false, false, true, false, false];
        let leaves = [false; 5];
        let reach = [true; 5];
        let got = control_uniform(&succ, &divergent, &leaves, &reach);
        // The inner loop's blocks are not sites; the site before it, the join after it and the
        // outer loop's own branch are.
        assert_eq!(got, vec![true, true, false, true, true]);
    }

    /// A divergent back edge on the outer loop makes the whole body per-lane.
    #[test]
    fn a_divergent_outer_loop_has_no_sites() {
        let succ = vec![vec![1], vec![2], vec![1, 3], vec![]];
        let got = control_uniform(&succ, &[false, false, true, false], &[false; 4], &[true; 4]);
        assert_eq!(got, vec![true, false, false, true]);
    }

    /// A guarded exit (some lanes leave) makes every block after it per-lane.
    #[test]
    fn a_guarded_exit_ends_the_sites() {
        let succ = vec![vec![1], vec![2], vec![3], vec![]];
        let leaves = [false, true, false, false];
        let got = control_uniform(&succ, &[false, true, false, false], &leaves, &[true; 4]);
        assert_eq!(got, vec![true, false, false, false]);
    }
}
