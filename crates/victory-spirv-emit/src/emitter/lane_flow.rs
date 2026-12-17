//! The control flow of a program as its lanes run it, and which blocks the whole workgroup runs
//! together: where the exact plan ([`super::lane_exact`]) may put a barrier.

use victory_shader::ir::Program;
use victory_shader::structure::{Atom, Bool, LaneExit, Structured};

use super::lds_barrier::reachable_from_entry;

/// The graph as lanes run it.
pub(crate) struct Flow {
    pub succ: Vec<Vec<usize>>,
    /// Lanes may leave the block by different edges, or leave the program in it.
    pub divergent: Vec<bool>,
    /// A guarded exit: some lanes end there.
    pub leaves: Vec<bool>,
    pub reach: Vec<bool>,
}

impl Flow {
    /// A branch whose lane condition is constant goes one way; one over `Uniform` atoms only goes
    /// the same way in every invocation, as does a wave's test (`whole_wave.rs`: in the exact plan
    /// the wave is the workgroup, and the test an exchange at a uniform point); anything else is
    /// divergent.
    pub(crate) fn of(ir: &Program, st: &Structured) -> Self {
        let n = ir.blocks.len();
        let mut divergent = vec![false; n];
        let mut succ: Vec<Vec<usize>> = Vec::with_capacity(n);
        for b in 0..n {
            succ.push(match st.exits.get(b) {
                Some(&LaneExit::Branch { when: Bool::FALSE, not_taken, .. }) => vec![not_taken],
                Some(&LaneExit::Branch { when: Bool::TRUE, taken, .. }) => vec![taken],
                Some(&LaneExit::Branch { when, taken, not_taken }) => {
                    divergent[b] = !st.wave_skips.contains_key(&b)
                        && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)));
                    vec![taken, not_taken]
                }
                _ => ir.blocks[b].exit.successors(),
            });
        }
        let leaves: Vec<bool> = (0..n)
            .map(|b| {
                ir.blocks[b].insts.iter().enumerate().any(|(at, inst)| {
                    matches!(inst.name(), "s_endpgm" | "s_trap")
                        && st.guards.get(b).and_then(|g| g.get(at)).copied().flatten().is_some()
                })
            })
            .collect();
        (0..n).for_each(|b| divergent[b] |= leaves[b]);
        let reach = reachable_from_entry(n, &succ);
        Self { succ, divergent, leaves, reach }
    }

    /// Per block: the branches that decide whether it runs, transitively ([`control_deps`]).
    pub(crate) fn deciders(&self) -> Vec<Vec<usize>> {
        closure(&control_deps(&self.succ, &self.leaves))
    }
}

/// Per block `b`: the blocks whose branch (or guarded exit) decides whether `b` runs, directly: `b`
/// postdominates one of `x`'s successors and does not strictly postdominate `x`. `succ`: the graph
/// as lanes run it; `leaves[b]`: lanes may leave the program at `b` (it also reaches the exit).
fn control_deps(succ: &[Vec<usize>], leaves: &[bool]) -> Vec<Vec<usize>> {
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
    let mut deps = vec![Vec::new(); n];
    for x in 0..n {
        let next = next(x);
        // A block with one way on decides nothing.
        if next.len() < 2 {
            continue;
        }
        for (b, deps) in deps.iter_mut().enumerate() {
            if !(has(&pdom[x], b) && b != x) && next.iter().any(|&s| has(&pdom[s], b)) {
                deps.push(x);
            }
        }
    }
    deps
}

fn closure(direct: &[Vec<usize>]) -> Vec<Vec<usize>> {
    (0..direct.len())
        .map(|b| {
            let mut seen = vec![false; direct.len()];
            let mut stack = direct[b].clone();
            while let Some(x) = stack.pop() {
                if !std::mem::replace(&mut seen[x], true) {
                    stack.extend(direct[x].iter().copied());
                }
            }
            (0..direct.len()).filter(|&x| seen[x]).collect()
        })
        .collect()
}

/// Per block: every invocation of the workgroup runs it the same number of times, in the same
/// order among the exchanges. That holds when no divergent branch (or guarded exit) decides
/// whether the block runs, directly or through another branch. A block postdominating a
/// divergent loop's exit (the code after the loop) stays a site; a block inside a loop whose back
/// edge is uniform (`s_cmp s26, 8`) does too.
pub(crate) fn control_uniform(succ: &[Vec<usize>], divergent: &[bool], leaves: &[bool], reach: &[bool]) -> Vec<bool> {
    closure(&control_deps(succ, leaves))
        .iter()
        .enumerate()
        .map(|(b, by)| reach[b] && !leaves[b] && !by.iter().any(|&x| divergent[x] || leaves[x]))
        .collect()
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

    /// A uniform branch (1) inside an arm of a divergent one (0): its arm (2) is run by the lanes
    /// of that arm only, though it depends on the uniform branch directly.
    #[test]
    fn a_uniform_branch_inside_a_divergent_arm_has_no_sites() {
        let succ = vec![vec![1, 3], vec![2, 3], vec![3], vec![]];
        let got = control_uniform(&succ, &[true, false, false, false], &[false; 4], &[true; 4]);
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
