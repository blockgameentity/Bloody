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
use victory_shader::structure::Structured;

use super::lane_rendezvous::is_collective_kind;
use super::lane_flow::{Flow, control_uniform};
use super::lds_barrier::blocks_in_cycles;
use super::{lane_xchg::LaneXchg, wave};

/// Whether `program` gets the exact plan: a compute wave64 that is a whole
/// workgroup of 64 invocations on a host of narrower waves, reading across the
/// halves somewhere.
pub fn exact_wanted(program: &NativeProgram, ir: &Program) -> bool {
    exact_for(program, ir, false, false)
}

// A wave test introduced by fresh_scalars is itself a collective even if
// there was no cross-lane instruction in the original IR. It only becomes
// visible after structurisation. Keep the existing uniform-site proof and
// restrict this extra case to a single, loop-free console wave.
// `phases`: a wave's test over LDS phases (`lds_no_skip::wants_exact`), loops or not.
fn exact_for(program: &NativeProgram, ir: &Program, wave_test: bool, phases: bool) -> bool {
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
    let size = cs.threads.iter().map(|t| (*t).max(1)).product::<u32>();
    let shape = (wave_test && size == wave::CONSOLE_WAVE && (phases || loop_free(ir)))
        || size == wave::CONSOLE_WAVE && super::lds_no_skip::strict() && super::lds_barrier::tile_loop::shaped(ir)
        || group_size_ok(size) && ir.blocks.iter().any(|blk| {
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
    size == wave::CONSOLE_WAVE || (waves_wanted() && size.is_multiple_of(wave::CONSOLE_WAVE) && size <= MAX_GROUP)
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
        if off || !exact_for(program, ir, !st.wave_skips.is_empty(), super::lds_no_skip::wants_exact(ir, st)) {
            return Self::default();
        }
        let n = ir.blocks.len();
        let Flow { succ, mut divergent, leaves: early, reach } = Flow::of(ir, st);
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
        let sites = |divergent: &[bool]| -> Vec<bool> {
            if loops_wanted() {
                return control_uniform(&succ, divergent, &early, &reach);
            }
            (0..n)
                .map(|blk| {
                    reach[blk]
                        && !cyc[blk]
                        && !early[blk]
                        && (0..n).all(|x| !divergent[x] || x == blk || !reaches(x, blk) || !escapes(x, blk))
                })
                .collect()
        };
        let (uniform, agreed) = if super::lds_no_skip::strict() {
            let flow = Flow::of(ir, st);
            // `Flow` takes a word one wave shares for one the workgroup shares, and each half's own load of a word for
            // one load. A half or a wave that goes into an exchange alone waits there for the others.
            let made = if several_waves(program) {
                super::lane_agree::agree_waves(program, ir, st, &flow, &mut divergent, sites)
            } else {
                super::lane_agree::agree(ir, st, &flow, &mut divergent, sites)
            };
            (made.uniform, made.at)
        } else {
            (sites(&divergent), Default::default())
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
        Self { size: Some(size), uniform, agreed, split: divergent, exact: true, banks: banks_enabled(), ..Self::default() }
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

    /// Publish once per invocation at a uniform site. All reads of this bank
    /// must precede `finish_exact`, which closes the unbanked exchange.
    ///
    /// With banks ([`banks_enabled`]) exchange `k` uses bank `k & 1` and has no trailing
    /// barrier: every invocation reads bank `k & 1` before it arrives at exchange `k + 1`'s
    /// barrier, and exchange `k + 2` writes that bank only after passing that barrier, so
    /// the read happens before the overwrite. Every invocation makes the same exchanges in
    /// the same order (uniform sites only), so its own count names the same bank.
    pub(crate) fn publish_exact(
        &mut self,
        b: &mut victory_spirv::builder::Builder,
        word: victory_spirv::module::Id,
    ) -> Option<victory_spirv::module::Id> {
        use victory_spirv::enums::{BuiltIn, StorageClass};
        let array = self.lane_xchg.var?;
        let u = self.types.u32_;
        let ptr = b.pointer(StorageClass::Workgroup, u);
        let index_var = self.interface.builtin(BuiltIn::LocalInvocationIndex)?.variable.id;
        let index = b.load(u, index_var);
        let bank = if let Some(phase) = self.lane_xchg.xphase {
            let n = b.load(u, phase);
            let one = b.constant_u32(1);
            let next = b.iadd(u, n, one);
            b.store(phase, next);
            let parity = b.bitwise_and(u, n, one);
            let words = b.constant_u32(self.lane_xchg.size?);
            b.imul(u, parity, words)
        } else {
            b.constant_u32(0)
        };
        let slot = b.iadd(u, bank, index);
        let at = b.access_chain(ptr, array, &[slot]);
        b.store(at, word);
        self.emit_workgroup_lds_barrier(b);
        Some(bank)
    }

    pub(crate) fn read_exact(
        &self,
        b: &mut victory_spirv::builder::Builder,
        bank: victory_spirv::module::Id,
        from: victory_spirv::module::Id,
    ) -> victory_spirv::module::Id {
        let u = self.types.u32_;
        let ptr = b.pointer(victory_spirv::enums::StorageClass::Workgroup, u);
        let slot = b.iadd(u, bank, from);
        let at = b.access_chain(ptr, self.lane_xchg.var.expect("published exchange"), &[slot]);
        b.load(u, at)
    }

    pub(crate) fn finish_exact(&mut self, b: &mut victory_spirv::builder::Builder) {
        if self.lane_xchg.xphase.is_none() {
            self.emit_workgroup_lds_barrier(b);
        }
    }
}
