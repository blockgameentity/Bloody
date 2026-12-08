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

use victory_shader::ir::{Program, Reg};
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
    let ctrl = divergent_control(program, p, st, &succ, &ipdom);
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
/// workgroup different ways.
fn divergent_control(
    program: &NativeProgram,
    p: &Program,
    st: &Structured,
    succ: &[Vec<usize>],
    ipdom: &[usize],
) -> Vec<bool> {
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
            Reg::S(s) => s >= initialized || Some(s) == tg_info,
            Reg::V(_) | Reg::Scc => true,
        };
        if hot {
            tainted[v.0 as usize] = true;
        }
    }
    let mut divergent = vec![false; n];
    let mut ctrl = vec![false; n];
    loop {
        // Values, to a fixpoint under the current control dependence.
        let mut moved = true;
        while moved {
            moved = false;
            for blk in &p.blocks {
                for phi in &blk.phis {
                    let by_edge = blk.preds.iter().any(|&q| ctrl[q] || divergent[q]);
                    let hot = by_edge || phi.args.iter().any(|a| tainted[a.0 as usize]);
                    if hot && !tainted[phi.value.0 as usize] {
                        tainted[phi.value.0 as usize] = true;
                        moved = true;
                    }
                }
                for inst in &blk.insts {
                    let name = inst.name();
                    let scalar = name.starts_with("s_")
                        && !matches!(name, "s_memtime" | "s_memrealtime" | "s_getreg_b32");
                    let hot = !scalar || inst.reads.iter().any(|r| tainted[r.1.0 as usize]);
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
            .map(|b| match st.exits[b] {
                LaneExit::Branch { when, .. } => st.bools.support(when).iter().any(|a| match a {
                    Atom::Uniform(v) => tainted[v.0 as usize],
                    _ => true,
                }),
                _ => false,
            })
            .collect();
        let next_ctrl = control_dependent(n, succ, ipdom, &next);
        if next == divergent && next_ctrl == ctrl {
            return ctrl;
        }
        divergent = next;
        ctrl = next_ctrl;
    }
}
