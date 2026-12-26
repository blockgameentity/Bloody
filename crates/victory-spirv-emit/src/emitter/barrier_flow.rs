//! Which compute programs may keep `s_barrier` in structured SPIR-V.
//!
//! A multi-block compute program with `s_barrier` used to take the per-lane
//! state machine unconditionally (7-8 MB of SPIR-V for shadow/culling
//! kernels). The machine exists because an `OpControlBarrier(Workgroup)`
//! that only some invocations reach hangs the card (`Xid 109`). So the
//! question is exactly: does every invocation of the workgroup reach every
//! barrier block? That holds when the barrier block is not control dependent
//! on any *divergent* branch, where a branch is divergent unless its lane
//! condition is a function of SCC values that are **workgroup**-uniform.
//!
//! `structure::Atom::Uniform` only says "the same in every lane of one
//! console wave"; two waves of one group may still differ (`v_readfirstlane`
//! of a thread id, the thread-group-info SGPR, `s_memtime`), so uniformity
//! here is a taint analysis of its own over the SSA values: a value is
//! tainted when it is written by a non-scalar instruction, derives from a
//! tainted value, is a VGPR / thread-group-info input, or is a phi whose
//! arguments, or whose incoming edges, depend on divergent control.
//! A lane that leaves early through an unguarded `s_endpgm` in a branch is
//! control dependence like any other: a barrier after it stays on the machine.

use victory_shader::gfx10::Fields;
use victory_shader::ir::{EXEC, Inst, Program, Reg};
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::structure::{Atom, LaneExit, Structured};

use super::lds_barrier::blocks_in_cycles;

/// How a compute program's barriers are reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierFlow {
    /// No `s_barrier`, or a single block: nothing to decide.
    None,
    /// Every barrier block runs exactly once in every lane, outside any loop.
    Uniform,
    /// Every barrier block is reached by every lane, but some sit in a loop
    /// whose back edge and exits are workgroup-uniform.
    UniformLoop,
    /// A barrier is control dependent on a lane-dependent branch.
    Divergent,
}

/// Classifies the barrier flow of `program`.
pub fn classify(program: &NativeProgram, p: &Program, st: &Structured) -> BarrierFlow {
    let n = p.blocks.len();
    let barriers: Vec<usize> = (0..n)
        .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
        .collect();
    if program.stage != HwStage::Cs || n < 2 || barriers.is_empty() {
        return BarrierFlow::None;
    }
    // What this pass cannot read stays on the machine (the safe side).
    if st.exits.len() != n || st.exits.iter().any(|e| matches!(e, LaneExit::Indirect)) {
        return BarrierFlow::Divergent;
    }
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let ipdom = immediate_post_dominators(n, &succ);
    // No skip counts as the wave's test: that would take programs off the machine, which closing is not about.
    let closed = closed_for_s_barrier().then(Exchanged::default);
    let (ctrl, _) = divergent_control(program, p, st, &succ, &ipdom, closed, true);
    if barriers.iter().any(|&b| ctrl[b]) {
        return BarrierFlow::Divergent;
    }
    let cyc = blocks_in_cycles(n, &succ);
    if barriers.iter().any(|&b| cyc[b]) {
        BarrierFlow::UniformLoop
    } else {
        BarrierFlow::Uniform
    }
}

/// `VICTORY_BARRIER_CLOSED` (keyed): whether [`classify`] closes control dependence over nested branches.
/// Off by default, also with `VICTORY_LDS_NO_SKIP` (whose own barriers always use the closed analysis).
///
/// `if (lane) { if (uniform) { s_barrier } }`: the barrier's own branch is uniform, the one around it is
/// not, and only the outer arm's lanes arrive. Open, that is `Uniform` and the structured module holds an
/// `OpControlBarrier` some invocations miss (undefined, a hang at worst). Closed, it is `Divergent` and the
/// state machine runs it: the lanes at the barrier are let go once no other lane can still run.
///
/// Off, because of the 53 programs with `s_barrier` that a world run binds only three differ
/// (`CS_BatchCullPreSkinnedMeshlets*`: 7b819595016e6412, d7afc2a74c23ebe0, 68fd7d3094257203). Their outer
/// tests compare an LDS word and a texel every lane reads at one address, uniform in fact but not to this
/// analysis, so the structured module is right and the machine would only be slower. Priced live (w362): nine
/// programs, +1.0 ms a frame, `CS_FormulaOperation` 2b1c348041e3c771 alone 0.04 -> 1.01 ms.
/// Census: `ARCHDIFF_BARRIER_CENSUS=VICTORY_BARRIER_CLOSED`.
fn closed_for_s_barrier() -> bool {
    std::env::var_os("VICTORY_BARRIER_CLOSED").is_some_and(|v| v == "1")
}

/// Blocks every invocation of a workgroup reaches or none does: not control dependent on a branch that
/// can send lanes of one workgroup different ways (the analysis `classify` uses). All false when this
/// pass cannot read the program's exits (the safe side).
pub(super) fn workgroup_uniform_blocks(program: &NativeProgram, p: &Program, st: &Structured) -> Vec<bool> {
    uniform_with(program, p, st, None, true)
}

/// What the exact plan exchanges between the halves of a wave that is the whole workgroup, by block:
/// one answer for every invocation. Empty: nothing known.
#[derive(Clone, Copy, Default)]
pub(super) struct Exchanged<'a> {
    /// The skip at the block's end is the console wave's test (`lds_no_skip::wave_sites`).
    pub(super) waves: &'a [bool],
    /// `v_readfirstlane_b32`s in the block are exchanged (`lds_no_skip::exact_points`).
    pub(super) reads: &'a [bool],
    /// Each half loads a scalar word itself: one a store of the program can fall between is not uniform
    /// (`scalar_alias`). Always so with `VICTORY_LDS_NO_SKIP`.
    pub(super) reloads: bool,
    /// Loads whose words every invocation takes from one of them (`lane_agree`).
    pub(super) agreed: Option<&'a super::lane_agree::Agreed>,
}

/// [`workgroup_uniform_blocks`] with control dependence closed over nested branches: a block behind a
/// uniform branch *inside* a divergent arm is reached by that arm's lanes only. `known`: the answers both
/// host halves share.
pub(super) fn workgroup_uniform_closed(
    program: &NativeProgram, p: &Program, st: &Structured, known: Exchanged<'_>,
) -> Vec<bool> {
    uniform_with(program, p, st, Some(known), true)
}

/// [`workgroup_uniform_closed`] with closed control dependence and no assumed
/// wave/read exchanges, skipping `scalar_alias::Reloads` (used only by
/// `lds_barrier/tile_loop.rs` after proving no store can alias any load that
/// reaches the tile loop).
pub(super) fn workgroup_uniform_closed_no_reloads(
    program: &NativeProgram, p: &Program, st: &Structured,
) -> Vec<bool> {
    uniform_with(program, p, st, Some(Exchanged::default()), false)
}

/// [`workgroup_uniform_closed`], and per value whether it may differ between lanes of one workgroup.
pub(super) fn workgroup_uniform_values(
    program: &NativeProgram, p: &Program, st: &Structured, known: Exchanged<'_>,
) -> (Vec<bool>, Vec<bool>) {
    values_with(program, p, st, Some(known), true)
}

fn uniform_with(
    program: &NativeProgram, p: &Program, st: &Structured, closed: Option<Exchanged<'_>>, force_reloads: bool,
) -> Vec<bool> {
    values_with(program, p, st, closed, force_reloads).0
}

fn values_with(
    program: &NativeProgram, p: &Program, st: &Structured, closed: Option<Exchanged<'_>>, force_reloads: bool,
) -> (Vec<bool>, Vec<bool>) {
    let n = p.blocks.len();
    if st.exits.len() != n || st.exits.iter().any(|e| matches!(e, LaneExit::Indirect)) {
        return (vec![false; n], vec![true; super::lane_reload::values(p)]);
    }
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let ipdom = immediate_post_dominators(n, &succ);
    let (ctrl, tainted) = divergent_control(program, p, st, &succ, &ipdom, closed, force_reloads);
    (ctrl.into_iter().map(|c| !c).collect(), tainted)
}

/// `VICTORY_LDS_BARRIER_UNIFORM` (on unless `0`, keyed): `lds_barrier.rs` also puts its barriers at
/// blocks behind workgroup-uniform branches.
pub(super) fn lds_uniform_branches() -> bool {
    std::env::var_os("VICTORY_LDS_BARRIER_UNIFORM").is_none_or(|v| v != "0")
}

/// Blocks reachable from a successor of a block with a guarded early exit.
pub(super) fn reachable_from_exits(n: usize, successors: &[Vec<usize>], exits: &[bool]) -> Vec<bool> {
    let mut seen = vec![false; n];
    let mut q: std::collections::VecDeque<usize> =
        (0..n).filter(|&b| exits[b]).flat_map(|b| successors[b].iter().copied()).filter(|&t| t < n).collect();
    for &t in &q {
        seen[t] = true;
    }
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

/// Immediate post-dominator of each block; `n` is the virtual exit.
fn immediate_post_dominators(n: usize, succ: &[Vec<usize>]) -> Vec<usize> {
    let words = (n + 1).div_ceil(64);
    let mut all = vec![u64::MAX; words];
    let spare = words * 64 - (n + 1);
    if spare > 0 {
        *all.last_mut().expect("a word") &= u64::MAX >> spare;
    }
    let has = |set: &[u64], i: usize| set[i / 64] >> (i % 64) & 1 != 0;
    let mut post = vec![all.clone(); n + 1];
    post[n] = vec![0; words];
    post[n][n / 64] |= 1 << (n % 64);
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let mut acc = if succ[i].is_empty() {
                post[n].clone()
            } else {
                all.clone()
            };
            for &t in &succ[i] {
                for (w, v) in acc.iter_mut().zip(&post[t]) {
                    *w &= *v;
                }
            }
            acc[i / 64] |= 1 << (i % 64);
            if acc != post[i] {
                post[i] = acc;
                changed = true;
            }
        }
    }
    let size: Vec<u32> = post
        .iter()
        .map(|s| s.iter().map(|w| w.count_ones()).sum())
        .collect();
    (0..n)
        .map(|b| {
            (0..=n)
                .filter(|&c| c != b && has(&post[b], c))
                .max_by_key(|&c| size[c])
                .unwrap_or(n)
        })
        .collect()
}

/// For each block: control dependent on some divergent branch (Ferrante et
/// al.: the blocks on the post-dominator path from each successor of the
/// branch up to, excluding, the branch's immediate post-dominator).
fn control_dependent(
    n: usize,
    succ: &[Vec<usize>],
    ipdom: &[usize],
    divergent: &[bool],
) -> Vec<bool> {
    let mut ctrl = vec![false; n];
    for x in (0..n).filter(|&x| divergent[x]) {
        for &s in &succ[x] {
            let mut at = s;
            // Bounded: every step climbs the post-dominator tree.
            let mut steps = 0;
            while at < n && at != ipdom[x] && steps <= n {
                ctrl[at] = true;
                at = ipdom[at];
                steps += 1;
            }
        }
    }
    ctrl
}

/// The blocks control dependent on a branch that can send lanes of one
/// workgroup different ways. `closed`: see [`workgroup_uniform_closed`].
fn divergent_control(
    program: &NativeProgram,
    p: &Program,
    st: &Structured,
    succ: &[Vec<usize>],
    ipdom: &[usize],
    closed: Option<Exchanged<'_>>,
    force_reloads: bool,
) -> (Vec<bool>, Vec<bool>) {
    let n = p.blocks.len();
    let max = p
        .blocks
        .iter()
        .flat_map(|b| {
            b.phis
                .iter()
                .map(|f| f.value.0)
                .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1.0)))
        })
        .chain(p.inputs.iter().map(|i| i.1.0))
        .max()
        .map_or(0, |m| m as usize + 1);
    let mut tainted = vec![false; max + 1];
    // `VICTORY_BARRIER_UNIFORM_VALU`: vector values that stay workgroup-uniform (`barrier_uniform`).
    let uniform = super::barrier_uniform::enabled().then(|| super::barrier_uniform::Ctx::new(program, p, max));
    // Workgroup-uniform inputs are the user SGPRs and the group ids. The
    // thread-group-info SGPR (wave index in the group), SGPRs the hardware
    // leaves uninitialized, VCC, M0, EXEC (a group's last wave may be
    // partial) and SCC can differ between waves.
    let (tg_info, initialized) = match &program.io {
        StageIo::Cs(cs) => (cs.system_sgprs().1, cs.initialized_sgprs()),
        _ => (None, 0),
    };
    for &(reg, v) in &p.inputs {
        let hot = match reg {
            Reg::S(s) => (s >= initialized || Some(s) == tg_info) && !uniform.as_ref().is_some_and(|u| u.is_full(v)),
            Reg::V(_) | Reg::Scc => true,
        };
        if hot {
            tainted[v.0 as usize] = true;
        }
    }
    let scalar_cmp = scalar_compare_uniform();
    let lane_def: std::collections::HashMap<victory_shader::ir::Value, &Inst> = if scalar_cmp {
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .flat_map(|i| i.writes.iter().map(move |w| (w.1, i)))
            .collect()
    } else {
        Default::default()
    };
    // Each half loads a scalar word itself: a store of the program may fall between the two.
    let reloads = closed
        .is_some_and(|k| k.reloads || (force_reloads && super::lds_no_skip::strict()))
        .then(|| super::scalar_alias::Reloads::of(p, succ));
    let mut divergent = vec![false; n];
    let mut ctrl = vec![false; n];
    loop {
        // Values, to a fixpoint under the current control dependence.
        let mut moved = true;
        while moved {
            moved = false;
            for (b, blk) in p.blocks.iter().enumerate() {
                for phi in &blk.phis {
                    let by_edge = blk.preds.iter().any(|&q| ctrl[q] || divergent[q]);
                    let hot = by_edge || phi.args.iter().any(|a| tainted[a.0 as usize]);
                    if hot && !tainted[phi.value.0 as usize] {
                        tainted[phi.value.0 as usize] = true;
                        moved = true;
                    }
                }
                // Where the plan exchanges a first-lane read, both halves hold the wave's word.
                let point = !ctrl[b] && closed.is_some_and(|k| k.reads.get(b).copied().unwrap_or(false));
                for (k, inst) in blk.insts.iter().enumerate() {
                    let name = inst.name();
                    let scalar = name.starts_with("s_")
                        && !matches!(name, "s_memtime" | "s_memrealtime" | "s_getreg_b32");
                    let agreed = !ctrl[b] && closed.and_then(|c| c.agreed).is_some_and(|a| a.contains_key(&(b, k)));
                    let hot = match &uniform {
                        _ if agreed => false,
                        _ if point && super::lds_no_skip::exchanged_first(&blk.insts, k, &tainted) => false,
                        Some(u) if !name.starts_with("s_") => u.vector_hot(inst, &tainted),
                        _ => {
                            !scalar
                                || inst.reads.iter().any(|r| tainted[r.1.0 as usize])
                                || reloads.as_ref().is_some_and(|r| r.may_differ(p, succ, b, k))
                        }
                    };
                    if hot {
                        for w in &inst.writes {
                            if !tainted[w.1.0 as usize] {
                                tainted[w.1.0 as usize] = true;
                                moved = true;
                            }
                        }
                    }
                }
            }
        }
        let next: Vec<bool> = (0..n)
            // Closed: a branch only some lanes reach decides for those lanes only.
            .map(|b| (closed.is_some() && ctrl[b]) || match st.exits[b] {
                LaneExit::Branch { when, .. } => st.bools.support(when).iter().any(|a| match a {
                    Atom::Uniform(v) => tainted[v.0 as usize],
                    Atom::Lane(v) if scalar_cmp => lane_def
                        .get(v)
                        .is_none_or(|inst| lane_bit_tainted(inst, &tainted, uniform.is_some())),
                    // The one answer of a wave test every invocation took part in.
                    Atom::WaveNone(x) if closed.is_some_and(|k| k.waves.get(*x as usize).copied().unwrap_or(false)) => {
                        ctrl[*x as usize]
                    }
                    _ => true,
                }),
                _ => false,
            })
            .collect();
        let next_ctrl = control_dependent(n, succ, ipdom, &next);
        if next == divergent && next_ctrl == ctrl {
            return (ctrl, tainted);
        }
        divergent = next;
        ctrl = next_ctrl;
    }
}

/// `VICTORY_BARRIER_SCALAR_CMP` (on by default since 2026-12-19, keyed; `=0` restores the old
/// classification): a branch on the lane bit of a
/// compare (or carry) whose operands are all workgroup-uniform scalars counts as
/// workgroup-uniform. `v_cmp_lt_f32 s0, s33, 0; s_and_b32 vcc, exec, s0;
/// s_cbranch_vccnz` is the console's way of testing a uniform float: every lane
/// computes the same bit, so in the per-lane structured form every invocation of
/// the workgroup takes the same side and a barrier behind it is reached by all
/// of them or by none (what `OpControlBarrier` needs: uniform control flow per
/// workgroup). `CS_ScreenProbes_RadianceSpatialFilter` (`f2a28c4c`, 81 blocks) and
/// `CS_ScreenProbes_Inject` (`ffdf73bd`, 72) exit early this way and used to take the per-lane state
/// machine because of it (a 13.4k-line loop around an 81-case `OpSwitch`); structured they hold no
/// `OpSwitch`. Proof: `archdiff` `cfg_ab` with `ARCHDIFF_PROD=1` (machine vs structured module,
/// memory identical), `tests_barrier_flow`, and the `barrier_census`.
pub fn scalar_compare_uniform() -> bool {
    std::env::var_os("VICTORY_BARRIER_SCALAR_CMP").is_none_or(|v| v != "0")
}

/// Whether the per-lane bit `inst` writes (an [`Atom::Lane`]: before EXEC
/// masking) can differ between lanes of one workgroup. It is a function of the
/// instruction's operands alone, so it is uniform when the instruction is a VALU
/// compare or carry with no vector operand, no DPP/SDWA lane exchange, and every
/// scalar operand untainted. EXEC is left out: it only masks the result, which
/// the structured form does per lane.
///
/// With `uniform_valu` (`barrier_uniform`) a VGPR operand counts as its value's taint, and SDWA (a
/// selection inside one lane) is allowed.
fn lane_bit_tainted(inst: &Inst, tainted: &[bool], uniform_valu: bool) -> bool {
    let Fields::Valu(valu) = &inst.fields else { return true };
    let name = inst.name();
    let plain = (name.starts_with("v_cmp") || name.starts_with("v_add_co") || name.starts_with("v_sub_co"))
        && valu.dpp.is_none()
        && (valu.sdwa.is_none() || uniform_valu);
    !plain
        || inst.reads[..inst.src_reads.min(inst.reads.len())].iter().any(|&(reg, v)| match reg {
            Reg::V(_) => !uniform_valu || tainted[v.0 as usize],
            Reg::S(s) if s == EXEC || s == EXEC + 1 => false,
            _ => tainted[v.0 as usize],
        })
}
