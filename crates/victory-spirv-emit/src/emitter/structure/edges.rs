//! Edge redirection, single-back-edge latch folding, and edge-shim insertion
//! for [`super::Structured`].

use std::collections::BTreeSet;
use victory_spirv::det::HashMap;

use super::super::cfg_graph::{bit_is_set, strictly_dom};
use super::super::cfg_norm::NormCfg;
use super::latch::fold_loop_latches;
use super::{
    Construct, EdgeShimPlan, LoopPlan, SelectionPlan, Target, TrampolinePlan,
};

pub(super) struct EdgeContext<'a> {
    pub norm: &'a NormCfg,
    pub succs: &'a [Vec<usize>],
    pub reachable: &'a [bool],
    pub dom: &'a [Vec<u64>],
    pub idom: &'a [usize],
    pub innermost_loop: &'a [Option<usize>],
    pub loop_bodies: &'a HashMap<usize, BTreeSet<usize>>,
    pub loop_logical: &'a HashMap<usize, Option<usize>>,
    pub sel_logical: &'a HashMap<usize, Option<usize>>,
    pub owners: &'a [Vec<Construct>],
    pub eff_merge: &'a HashMap<Construct, Target>,
    pub trampolines: &'a [TrampolinePlan],
}

pub(super) struct RoutedEdges {
    pub edge_shims: Vec<EdgeShimPlan>,
    pub edge_targets: HashMap<(usize, usize), Target>,
    pub folded_latches: HashMap<usize, usize>,
}

pub(super) fn route_edges(
    ctx: &EdgeContext<'_>,
    loops: &mut HashMap<usize, LoopPlan>,
    selections: &mut HashMap<usize, SelectionPlan>,
) -> RoutedEdges {
    let n = ctx.norm.nodes.len();
    let construct_contains_body = |c: Construct, u: usize| -> bool {
        let h = c.header();
        match c {
            // SPIR-V's loop construct is every block the header dominates
            // and the merge does not, which is wider than the natural body:
            // a block that leaves the loop without reaching the back edge
            // (`if (c) { tail; goto after_loop }`) is still inside it, so
            // its edge to the loop's logical merge must go through the
            // loop's effective merge.
            Construct::Loop(_) => {
                ctx.loop_bodies[&h].contains(&u)
                    || (strictly_dom(ctx.dom, h, u)
                        && ctx.loop_logical
                            .get(&h)
                            .copied()
                            .flatten()
                            .is_some_and(|m| !bit_is_set(&ctx.dom[u], m)))
            }
            Construct::Selection(_) => {
                strictly_dom(ctx.dom, h, u)
                    && ctx.sel_logical
                        .get(&h)
                        .copied()
                        .flatten()
                        .is_none_or(|m| !bit_is_set(&ctx.dom[u], m))
            }
        }
    };

    let mut edge_targets: HashMap<(usize, usize), Target> = HashMap::default();
    for (u, targets) in ctx.succs.iter().enumerate() {
        if !ctx.reachable[u] {
            continue;
        }
        let u_sel = selections.get(&u);
        for &t in targets {
            let resolved = if loops.get(&t).is_some_and(|lp| lp.body.contains(&u)) {
                Target::LoopContinue(t)
            } else if let Some(sp) = u_sel
                && sp.logical_merge == Some(t)
            {
                sp.eff_merge
            } else {
                let mut matches = ctx.owners[t]
                    .iter()
                    .rev()
                    .copied()
                    .filter(|&c| construct_contains_body(c, u));
                let chosen = matches.next().map(|nearest| {
                    // Only a competing loop merge needs the selection check.
                    if matches!(nearest, Construct::Selection(_))
                        && let Some(lp) = matches.find(|c| matches!(c, Construct::Loop(_)))
                    {
                        let mut ancestor = ctx.idom[u];
                        while ancestor != u && ancestor < n {
                            if let Some(&lm) = ctx.sel_logical.get(&ancestor)
                                && construct_contains_body(Construct::Selection(ancestor), u)
                            {
                                if lm != Some(t) {
                                    return ctx.eff_merge[&lp];
                                }
                                break;
                            }
                            if ancestor == ctx.idom[ancestor] {
                                break;
                            }
                            ancestor = ctx.idom[ancestor];
                        }
                    }
                    ctx.eff_merge[&nearest]
                });
                chosen.unwrap_or(Target::Block(t))
            };
            edge_targets.insert((u, t), resolved);
        }
    }

    let folded_latches = fold_loop_latches(
        ctx.norm,
        ctx.succs,
        ctx.owners,
        ctx.trampolines,
        loops,
        selections,
        &mut edge_targets,
    );

    let mut edge_shims: Vec<EdgeShimPlan> = Vec::new();
    for (u, targets) in ctx.succs.iter().enumerate() {
        if !ctx.reachable[u] {
            continue;
        }
        let Some(sp) = selections.get(&u) else {
            continue;
        };
        for &t in targets {
            let resolved = edge_targets[&(u, t)];
            if resolved != sp.eff_merge {
                let inside_sel = matches!(
                    resolved,
                    Target::Block(k)
                        if strictly_dom(ctx.dom, u, k)
                            && ctx.innermost_loop[u]
                                .is_none_or(|lh| ctx.loop_bodies[&lh].contains(&k))
                );
                if !inside_sel {
                    let shim_idx = edge_shims.len();
                    edge_shims.push(EdgeShimPlan { target: resolved });
                    edge_targets.insert((u, t), Target::EdgeShim(shim_idx));
                }
            }
        }
    }

    RoutedEdges {
        edge_shims,
        edge_targets,
        folded_latches,
    }
}
