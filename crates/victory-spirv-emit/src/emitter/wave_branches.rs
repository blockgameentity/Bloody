//! Branches that test a lane mask, taken by the whole console wave where the exact plan needs both
//! host halves together.
//!
//! The console takes `s_cbranch_vccnz`, `s_cbranch_execnz` or an SCC branch after a mask operation
//! for the wave: every lane goes one way. The per-lane form gives each lane its own answer, which
//! is the same picture for vector code (each instruction keeps its lane guard), but the block behind
//! the branch is then one some invocations are away from, so no exchange of the two host halves may
//! stand there (`lane_exact.rs`) and each half answers alone. `hair:CS_HairTileClassify`
//! (f8e9acf412157003) elects one lane to append its 8x8 tile (`s_ff1_i32_b64 s0, exec`) behind
//! `v_cmp_eq_u32 vcc, s0, 0; s_cbranch_vccnz`: both halves elected a lane, so every hair tile was
//! appended, and resolved, twice. `CS_GenerateShadowMasks_HairOnly` counts its lanes the same way.
//!
//! [`wave_branches`] takes every exchange site that is no uniform point, makes the mask branches that
//! decide whether it runs the wave's own test (`structure_plan`, an exchange of the halves' counts,
//! `whole_wave.rs`), and repeats until nothing changes. A branch is only kept the wave's where its own
//! block is a uniform point (the test is a barrier). Programs whose sites are all uniform points
//! are unchanged.
//!
//! Not taken: a lane election (`v_readfirstlane`, `v_readlane`, `s_ff1`) in a loop some mask decides to
//! leave. That is a waterfall: each half working through its own lanes gives the same answer without
//! a barrier per trip. `VICTORY_WAVE_BRANCHES=0` = the old per-lane branches (keyed).

use std::collections::BTreeSet;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program};
use victory_shader::native::NativeProgram;
use victory_shader::structure::{self, Atom, Bool, LaneExit, Structured};

use super::lane_flow::Flow;

/// `VICTORY_WAVE_BRANCHES=0` (keyed): every mask branch but `execz` regions stays per lane.
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_WAVE_BRANCHES").is_some_and(|v| v == "0")
}

/// The regions `st` enters with every lane, as `structure_plan` takes them.
pub(crate) fn entered(p: &Program, st: &Structured) -> Vec<bool> {
    (0..p.blocks.len())
        .map(|b| match st.exits[b] {
            LaneExit::Branch { when: Bool::FALSE, .. } => structure::mask_skip(p, b),
            LaneExit::Branch { when: Bool::TRUE, .. } => structure::far_skip(p, b),
            _ => false,
        })
        .collect()
}

pub(crate) fn wave_tests(p: &Program, st: &Structured) -> Vec<bool> {
    (0..p.blocks.len()).map(|b| st.wave_skips.contains_key(&b)).collect()
}

pub(super) fn fixed_upper_lane(inst: &Inst) -> bool {
    // A fixed upper-half lane is not an election. A reduction that
    // combines lanes 0 and 32 needs both halves at every loop iteration.
    matches!(&inst.fields, Fields::Valu(v) if inst.name() == "v_readlane_b32"
        && matches!(v.src.get(1), Some(Operand::Const(160..=191))))
}

fn elects(inst: &Inst) -> bool {
    if fixed_upper_lane(inst) {
        return false;
    }
    matches!(inst.name(), "v_readfirstlane_b32" | "v_readlane_b32" | "s_ff1_i32_b64")
}

/// Rounds before giving up (each one nests one branch deeper at least).
const ROUNDS: usize = 16;

/// `st` (of an exact-plan program whose workgroup is one wave) with the mask branches in front of
/// its exchange `sites` (`(block, offset)`) the wave's.
pub(crate) fn wave_branches(p: &Program, st: Structured, sites: &[(usize, usize)]) -> Structured {
    let trace = std::env::var_os("VICTORY_LANE_EXACT_TRACE").is_some();
    let enter = entered(p, &st);
    let mut wave = wave_tests(p, &st);
    // Branches found not to be a mask the emitter can test across the wave.
    let mut refused: BTreeSet<usize> = BTreeSet::new();
    let mut best = st;
    for _ in 0..ROUNDS {
        let want = wanted(p, &best, sites, &refused);
        let mut next = wave.clone();
        want.iter().for_each(|&b| next[b] = true);
        if next == wave {
            break;
        }
        // Lane conditions too large: what was reached so far.
        let Ok(tried) = structure::structure_plan(p, enter.clone(), next.clone()) else { break };
        // A wave's test stands at a uniform point over a mask each lane can answer.
        let flow = Flow::of(p, &tried);
        let deciders = flow.deciders();
        let bad: Vec<usize> = (0..p.blocks.len())
            .filter(|&b| next[b] && !wave[b])
            .filter(|&b| {
                let Some(&mask) = tried.wave_skips.get(&b) else { return true };
                flow.leaves[b]
                    || deciders[b].iter().any(|&x| flow.divergent[x])
                    || tried.bools.support(mask).iter().any(|a| matches!(a, Atom::Opaque(_) | Atom::Quad(_)))
            })
            .collect();
        if trace {
            let at = |v: &[usize]| v.iter().map(|&b| format!("{:#x}", p.blocks[b].offset)).collect::<Vec<_>>();
            let want: Vec<usize> = want.iter().copied().collect();
            eprintln!("wave branches: {:?} tried, {:?} refused", at(&want), at(&bad));
        }
        if bad.is_empty() {
            (best, wave) = (tried, next);
        } else {
            refused.extend(bad);
        }
    }
    best
}

/// The divergent mask branches that decide whether a site runs, for the sites whose every divergent
/// decider is one.
fn wanted(p: &Program, st: &Structured, sites: &[(usize, usize)], refused: &BTreeSet<usize>) -> BTreeSet<usize> {
    let flow = Flow::of(p, st);
    let deciders = flow.deciders();
    let mut out = BTreeSet::new();
    for &(b, at) in sites.iter().filter(|s| flow.reach[s.0]) {
        let by: Vec<usize> = deciders[b].iter().copied().filter(|&x| flow.divergent[x]).collect();
        if by.is_empty() || by.iter().any(|&x| flow.leaves[x] || refused.contains(&x)) {
            continue;
        }
        let waterfall = p.blocks[b].insts.iter().any(|i| i.machine.offset == at && elects(i))
            && by.iter().any(|&x| x == b || deciders[x].contains(&x));
        if !waterfall {
            out.extend(by);
        }
    }
    out
}
