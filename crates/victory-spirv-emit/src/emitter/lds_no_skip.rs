//! `VICTORY_LDS_NO_SKIP=1` (keyed; off by default until measured): LDS phases behind a mask skip.
//!
//! `if (any lane) { lds = 0; lds += x; y = lds }` in an 8x8x1 wave64 group has no `s_barrier`: the group
//! is one console wave and its instructions are the order. On a 32-lane host the halves race, and
//! `lds_barrier.rs` did not order them, because the body lies behind an `s_cbranch_execz` it called
//! divergent (`RayBudgeting_Cull_RayBinning`, ce0eee49f9f8fd49, and the ray pre-pass,
//! 92747d830615d9a4: `ds_write`, `ds_add`, `ds_read`, no barrier between the last two). Two parts:
//!
//! * [`uniform_blocks`]: a skip that is the *wave's* test (`whole_wave.rs`), exchanged by both halves at a
//!   uniform point, goes one way for the whole workgroup when the wave is the workgroup. In both kernels
//!   the exact plan makes the outer skip such a test already; only `barrier_flow` did not know it.
//! * [`retry`]: a skip over a body with several LDS phases that is still per lane becomes the wave's test.
//!   A wave with no lane in EXEC then skips the body, as on the console, so nothing in the body has to be
//!   shown harmless without EXEC (`barrier_no_skip::quiet_region`, which enters it, has to).
//!
//! A barrier some invocations miss hangs the card (Xid 109), so the switch is stricter than the default in
//! two ways, for every compute program: control dependence is closed over nested branches wherever a barrier
//! is placed or kept in structured flow (`barrier_flow`), and a block that may get a barrier is never copied
//! by `cfg_norm` ([`held_blocks`]). Blocks on a cycle or behind a guarded exit are left out by
//! `lds_barrier.rs`.

use std::collections::BTreeSet;

use victory_shader::ir::Program;
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::structure::{self, Structured};

use super::barrier_flow::workgroup_uniform_closed;
use super::lane_xchg::LaneXchg;
use super::lds_barrier::{LdsAccess, blocks_in_cycles, lds_access};
use super::wave_branches::{entered, wave_tests};
use super::{Emitter, wave};

pub(super) fn enabled() -> bool {
    std::env::var_os("VICTORY_LDS_NO_SKIP").is_some_and(|v| v == "1")
}

/// Whether the workgroup is exactly one console wave64, run as two 32-lane host subgroups.
fn one_split_wave(program: &NativeProgram, p: &Program) -> bool {
    let StageIo::Cs(cs) = &program.io else { return false };
    program.stage == HwStage::Cs
        && p.wave64
        && wave::host_lanes() == 32
        && cs.threads.iter().map(|t| (*t).max(1)).product::<u32>() == wave::CONSOLE_WAVE
}

/// Per block: its skip is the wave's test and the emitter exchanges the halves' ballots there
/// (`wave_none_at`: the exact plan, at one of its uniform points), so every invocation has one answer.
fn wave_sites(program: &NativeProgram, p: &Program, st: &Structured) -> Vec<bool> {
    let n = p.blocks.len();
    if st.wave_skips.is_empty() || !one_split_wave(program, p) {
        return vec![false; n];
    }
    let plan = LaneXchg::analyze(program, p, st, wave::host_lanes());
    (0..n)
        .map(|b| plan.exact && st.wave_skips.contains_key(&b) && plan.uniform.get(b).copied().unwrap_or(false))
        .collect()
}

/// Blocks every invocation of the workgroup reaches or none does.
pub(super) fn uniform_blocks(program: &NativeProgram, p: &Program, st: &Structured) -> Vec<bool> {
    workgroup_uniform_closed(program, p, st, &wave_sites(program, p, st))
}

/// Blocks the structured form must emit once: those that may get a barrier of the LDS plan, or the exchange
/// of a wave's test. `cfg_norm` copies a block shared by several arms, one copy an arm, and lanes that came
/// by different arms would wait at different barriers. Empty without the switch.
pub(super) fn held_blocks(e: &Emitter<'_>) -> Vec<bool> {
    if !enabled() {
        return Vec::new();
    }
    let at = |v: &[bool], b: usize| v.get(b).copied().unwrap_or(false);
    (0..e.ir.blocks.len())
        .map(|b| {
            let test = e.lane_xchg.exact && e.st.wave_skips.contains_key(&b) && at(&e.lane_xchg.uniform, b);
            at(&e.lds_plan.emits, b) || test
        })
        .collect()
}

/// `st` with each per-lane skip over several LDS phases made the wave's test, where every invocation
/// arrives at it; `None` keeps `st`. `settle`: what the caller does to a plan last.
pub(super) fn retry(
    program: &NativeProgram,
    p: &Program,
    st: &Structured,
    settle: impl Fn(Structured) -> Structured,
) -> Option<Structured> {
    // A program with `s_barrier`s says its phases itself.
    if !enabled()
        || !one_split_wave(program, p)
        || p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_barrier")
    {
        return None;
    }
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let cyclic = blocks_in_cycles(succ.len(), &succ);
    let wanted: Vec<usize> = (0..succ.len()).filter(|&b| !cyclic[b] && holds_phases(p, b)).collect();
    let mut best: Option<Structured> = None;
    let mut refused: BTreeSet<usize> = BTreeSet::new();
    // One candidate at a time, once a plan of several failed without naming the one to blame.
    let mut single = false;
    // A nested skip becomes a uniform point once the one around it is the wave's: a level a round. Every
    // round takes or refuses a candidate, but for the one that sets `single`.
    for _ in 0..=wanted.len() {
        let now = best.as_ref().unwrap_or(st);
        let uniform = uniform_blocks(program, p, now);
        let (enter, mut wave) = (entered(p, now), wave_tests(p, now));
        let mut new: Vec<usize> = wanted
            .iter()
            .copied()
            .filter(|b| uniform[*b] && !enter[*b] && !wave[*b] && !refused.contains(b))
            .collect();
        if single {
            new.truncate(1);
        }
        if new.is_empty() {
            break;
        }
        new.iter().for_each(|&b| wave[b] = true);
        // A descriptor waterfall may need the lane branches: never lose a translation.
        let trial = structure::structure_plan(p, enter, wave).ok().map(&settle).filter(|t| {
            victory_shader::resource::track(p, &program.layout, program.stage, Some(t)).is_ok()
        });
        let Some(trial) = trial else {
            if new.len() == 1 {
                refused.insert(new[0]);
            }
            single = true;
            continue;
        };
        // Without the exchange (a program with loops and no lane read has no exact plan) each half would
        // decide alone: such a candidate goes, the others are tried again without it.
        let sites = wave_sites(program, p, &trial);
        let bad: Vec<usize> = new.iter().copied().filter(|&b| !sites[b]).collect();
        if bad.is_empty() {
            best = Some(trial);
        } else {
            refused.extend(bad);
        }
    }
    best
}

/// Whether block `b` ends in a forward mask skip over LDS accesses of different kinds, one a write.
fn holds_phases(p: &Program, b: usize) -> bool {
    let victory_shader::ir::Exit::Branch { taken, .. } = p.blocks[b].exit else { return false };
    if !structure::mask_skip(p, b) {
        return false;
    }
    let (from, to) = (p.blocks[b].offset, p.blocks[taken].offset);
    let kinds: Vec<LdsAccess> = p
        .blocks
        .iter()
        .filter(|k| k.offset > from && k.offset < to)
        .flat_map(|k| k.insts.iter().filter_map(lds_access))
        .collect();
    kinds.iter().any(|k| *k != LdsAccess::Read) && kinds.iter().any(|k| *k != kinds[0])
}
