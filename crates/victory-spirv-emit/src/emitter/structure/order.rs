//! Emission order of the structured plan: reverse postorder over the final graph.

use victory_spirv::det::{HashMap, HashSet};

use super::{EdgeShimPlan, LoopPlan, Target, TrampolinePlan};

pub(super) fn compute_emit_order(
    succs: &[Vec<usize>],
    loops: &HashMap<usize, LoopPlan>,
    trampolines: &[TrampolinePlan],
    edge_shims: &[EdgeShimPlan],
    edge_targets: &HashMap<(usize, usize), Target>,
    synthetic_merges: &[bool],
) -> Vec<Target> {
    let out_edges = |node: Target| -> Vec<Target> {
        match node {
            Target::Block(u) => succs[u]
                .iter()
                .map(|&t| edge_targets.get(&(u, t)).copied().unwrap_or(Target::Block(t)))
                .collect(),
            Target::LoopBody(_) => Vec::new(),
            Target::LoopContinue(h) => {
                let mut v = Vec::with_capacity(2);
                if let Some(lp) = loops.get(&h) {
                    v.push(lp.eff_merge);
                }
                v.push(Target::Block(h));
                v
            }
            Target::Trampoline(idx) => vec![trampolines[idx].target],
            Target::EdgeShim(idx) => vec![edge_shims[idx].target],
            Target::SyntheticMerge { .. } => Vec::new(),
        }
    };

    let mut seen: HashSet<Target> = HashSet::default();
    let mut post: Vec<Target> = Vec::new();
    let mut stack: Vec<(Target, Vec<Target>, usize)> = Vec::new();
    let start = Target::Block(0);
    seen.insert(start);
    stack.push((start, out_edges(start), 0));
    while let Some((node, edges, idx)) = stack.last_mut() {
        if *idx < edges.len() {
            let next = edges[*idx];
            *idx += 1;
            if seen.insert(next) {
                let next_edges = out_edges(next);
                stack.push((next, next_edges, 0));
            }
        } else {
            post.push(*node);
            stack.pop();
        }
    }
    post.reverse();

    let mut loop_keys: Vec<usize> = loops.keys().copied().collect();
    loop_keys.sort_unstable();
    for h in loop_keys {
        if loops[&h].continue_target != Target::LoopContinue(h) {
            continue;
        }
        let node = Target::LoopContinue(h);
        if !seen.contains(&node) {
            post.push(node);
        }
    }
    for idx in 0..trampolines.len() {
        let node = Target::Trampoline(idx);
        if !seen.contains(&node) {
            post.push(node);
        }
    }
    for idx in 0..edge_shims.len() {
        let node = Target::EdgeShim(idx);
        if !seen.contains(&node) {
            post.push(node);
        }
    }
    for (idx, &returns) in synthetic_merges.iter().enumerate() {
        let node = Target::SyntheticMerge { idx, returns };
        if !seen.contains(&node) {
            post.push(node);
        }
    }
    post
}

#[test]
fn returning_arms_leave_one_reconvergence_target() {
    use super::{EARLY_JOIN, Structured};
    use victory_shader::{
        ir::{Block, Exit},
        structure::{Bool, LaneExit},
    };
    // Either arm can end early. Only the continuing lanes meet at block 3,
    // so block 3 is a real merge despite not postdominating the entry.
    let branch = |taken, not_taken| LaneExit::Branch {
        when: Bool::TRUE,
        taken,
        not_taken,
    };
    let exits = [
        branch(1, 2),
        branch(3, 4),
        branch(3, 5),
        LaneExit::Jump(6),
        LaneExit::End,
        LaneExit::End,
        LaneExit::End,
    ];
    let blocks: Vec<_> = (0..exits.len())
        .map(|offset| Block {
            offset,
            preds: vec![],
            insts: vec![],
            phis: vec![],
            exit: Exit::End,
        })
        .collect();
    let cfg = Structured::of_with(&blocks, &exits, EARLY_JOIN, &[]);
    assert_eq!(cfg.selections[&0].eff_merge, Target::Block(3));
    assert_eq!(cfg.norm.nodes.len(), 7);
}
