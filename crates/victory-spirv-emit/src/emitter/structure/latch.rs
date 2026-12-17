//! Folding loop-iteration checks into single-back-edge conditional latches.
//!
//! When a natural loop `h` has a single back-edge originating from a
//! conditional branch block `pred` whose non-loop arm already resolves directly
//! to `lp.eff_merge`, `pred` can act as the loop's latch itself:
//!
//! - `OpLoopMerge`'s continue target becomes `Target::LoopBody(h)` when
//!   `pred == h`, or `Target::Block(pred)` when `pred != h` (provided `pred`
//!   is not itself a selection merge target or loop header).
//! - `pred` drops its `OpSelectionMerge`, routes its back-edge directly to
//!   `Target::Block(h)`, and folds the `loop_steps`/`loop_total` limit check
//!   directly into its exit branch condition.
//! - Both `EdgeShim`s and the separate `Target::LoopContinue(h)` block vanish.

use victory_spirv::det::{HashMap, HashSet};

use super::super::cfg_norm::{NormCfg, NormKind};
use super::{Construct, LoopPlan, SelectionPlan, Target, TrampolinePlan};

/// Attempts to fold single-back-edge conditional latches directly into their
/// loop constructs, returning `pred -> loop_header` for every folded loop.
pub(super) fn fold_loop_latches(
    norm: &NormCfg,
    succs: &[Vec<usize>],
    owners: &[Vec<Construct>],
    trampolines: &[TrampolinePlan],
    loops: &mut HashMap<usize, LoopPlan>,
    selections: &mut HashMap<usize, SelectionPlan>,
    raw_edges: &mut HashMap<(usize, usize), Target>,
) -> HashMap<usize, usize> {
    let mut blocked: HashSet<usize> = HashSet::default();
    for tr in trampolines {
        if let Target::LoopContinue(h) = tr.target {
            blocked.insert(h);
        }
    }

    let mut back_edges: HashMap<usize, Vec<(usize, usize)>> = HashMap::default();
    for (&(u, t), &tgt) in raw_edges.iter() {
        if let Target::LoopContinue(h) = tgt {
            back_edges.entry(h).or_default().push((u, t));
        }
    }

    let mut loop_keys: Vec<usize> = loops.keys().copied().collect();
    loop_keys.sort_unstable();

    let mut folded: HashMap<usize, usize> = HashMap::default();
    for h in loop_keys {
        if blocked.contains(&h) {
            continue;
        }
        let Some(edges) = back_edges.get(&h) else {
            continue;
        };
        let [(pred, back_t)] = edges.as_slice() else {
            continue;
        };
        let (pred, back_t) = (*pred, *back_t);
        if back_t != h || folded.contains_key(&pred) {
            continue;
        }
        if !matches!(norm.nodes[pred].kind, NormKind::Block(_)) {
            continue;
        }
        if succs[pred].len() != 2 || succs[pred][0] == succs[pred][1] {
            continue;
        }
        let other = if succs[pred][0] == h {
            succs[pred][1]
        } else if succs[pred][1] == h {
            succs[pred][0]
        } else {
            continue;
        };
        let eff_merge = loops[&h].eff_merge;
        if raw_edges.get(&(pred, other)) != Some(&eff_merge) {
            continue;
        }

        let cont = if pred == h {
            Target::LoopBody(h)
        } else {
            // `spirv-val` places the Continue Construct outside the Loop
            // Construct, so a selection inside the loop cannot merge at
            // `pred` if `pred` is the loop's Continue Target.
            if !owners[pred].is_empty()
                || loops.contains_key(&pred)
                || trampolines.iter().any(|t| t.target == Target::Block(pred))
                || selections.values().any(|sp| sp.eff_merge == Target::Block(pred))
            {
                continue;
            }
            Target::Block(pred)
        };

        loops.get_mut(&h).expect("loop").continue_target = cont;
        selections.remove(&pred);
        raw_edges.insert((pred, h), Target::Block(h));
        folded.insert(pred, h);
    }
    folded
}
