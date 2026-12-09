//! Making the console's control flow legal SPIR-V.
//!
//! SPIR-V requires every conditional branch (other than a loop's back-edge
//! latch) to name a merge block via `OpSelectionMerge`, and every loop header
//! to name a merge block and a continue target via `OpLoopMerge`.
//!
//! This module takes the normalized CFG from [`super::cfg_norm::NormCfg`] and
//! produces a complete, dominance-ordered [`Structured`] emission plan:
//!
//! 1. **Natural loops** with a dedicated synthetic loop header (`%h_header` ->
//!    `%h_body`) and synthetic continue latch (`%C_h` -> `%h_header`), so
//!    intra-block lane guards never split a loop header away from its
//!    `OpLoopMerge`, multiple back-edges unify at `%C_h`, and the loop's merge
//!    block is always strictly outside the loop body.
//! 2. **Early-return & loop-exit selection merges** via post-dominators plus
//!    dominator-subtree exit analysis (`E(H)`), emitting `OpUnreachable`
//!    merges when all paths terminate or exit an enclosing loop.
//! 3. **Dominance-nested trampoline chains** when inner and outer constructs
//!    share a join block, with full edge redirection so inner constructs exit
//!    through their own trampoline before reaching the outer merge.
//! 4. **Final-graph reverse postorder** over all real and synthetic nodes so
//!    every block is emitted after its dominator.

use std::collections::{BTreeSet, HashMap, HashSet};

use victory_shader::structure::LaneExit;

use super::cfg_graph::{
    bit_is_set, common_postdom, dom_subtree_exits, dominators, immediate_postdom, natural_loops,
    popcount, post_dominators, reachable_from_entry, reachable_preds, strictly_dom,
    subtree_only_returns,
};
use super::cfg_norm::{NormCfg, NormKind};

/// A node / branch target in the finalized structured CFG plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    /// Normalized CFG node `i` (for a loop header, its `OpLoopMerge` header).
    Block(usize),
    /// Dedicated continue latch `%C_h` for natural loop header `h`.
    LoopContinue(usize),
    /// Synthetic trampoline block branching to its enclosing merge.
    Trampoline(usize),
    /// Synthetic merge block (`OpReturn` for endless/all-returning loops,
    /// `OpUnreachable` for terminating selections).
    SyntheticMerge { idx: usize, returns: bool },
    /// One-instruction edge shim so a selection header never directly exits
    /// its own selection construct to an enclosing loop's merge/continue.
    EdgeShim(usize),
}

/// Identifies a structured construct (loop or selection) rooted at a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Construct {
    Loop(usize),
    Selection(usize),
}

impl Construct {
    pub fn header(self) -> usize {
        match self {
            Construct::Loop(h) | Construct::Selection(h) => h,
        }
    }
}

/// Planned loop construct for natural loop header `header`.
#[derive(Debug, Clone)]
pub struct LoopPlan {
    pub body: BTreeSet<usize>,
    pub eff_merge: Target,
    pub continue_target: Target,
}

/// Planned selection construct for branching node `header`.
#[derive(Debug, Clone)]
pub struct SelectionPlan {
    pub logical_merge: Option<usize>,
    pub eff_merge: Target,
}

/// Planned trampoline block.
#[derive(Debug, Clone, Copy)]
pub struct TrampolinePlan {
    pub target: Target,
}

/// Planned one-instruction edge shim block.
#[derive(Debug, Clone, Copy)]
pub struct EdgeShimPlan {
    pub target: Target,
}

/// Complete structured CFG emission plan for a shader program.
#[derive(Debug, Clone, Default)]
pub struct Structured {
    /// Normalized virtual CFG (`nodes[0..m]`).
    pub norm: NormCfg,
    /// Natural loops keyed by their normalized header node.
    pub loops: HashMap<usize, LoopPlan>,
    /// Selection constructs keyed by their normalized branching node.
    pub selections: HashMap<usize, SelectionPlan>,
    /// Trampoline blocks indexed by `Target::Trampoline(idx)`.
    pub trampolines: Vec<TrampolinePlan>,
    /// Synthetic merge blocks indexed by `Target::SyntheticMerge { idx, .. }`.
    /// Stores `returns: bool` (`true` -> `OpReturn`, `false` -> `OpUnreachable`).
    pub synthetic_merges: Vec<bool>,
    /// Edge shim blocks indexed by `Target::EdgeShim(idx)`.
    pub edge_shims: Vec<EdgeShimPlan>,
    /// Redirected outgoing target for every `(from_node, orig_target)` edge.
    pub edge_targets: HashMap<(usize, usize), Target>,
    /// Dominance-respecting emission order of all reachable real and synthetic
    /// blocks (plus any unreachable synthetic merge blocks appended after).
    pub emit_order: Vec<Target>,
}

impl Structured {
    /// Computes the structured CFG plan from the IR blocks and lane exits.
    pub fn of(blocks: &[victory_shader::ir::Block], exits: &[LaneExit]) -> Self {
        Self::of_with(blocks, exits, 0)
    }

    /// [`Self::of`] over [`NormCfg::build_with`]`(.., extended)`.
    pub fn of_with(blocks: &[victory_shader::ir::Block], exits: &[LaneExit], level: u8) -> Self {
        let norm = NormCfg::build_with(blocks, exits, level);
        let n = norm.nodes.len();
        if n == 0 {
            return Self::default();
        }
        let succs: Vec<Vec<usize>> = norm.nodes.iter().map(|node| node.succs.clone()).collect();
        let reachable = reachable_from_entry(&succs);
        let preds = reachable_preds(&succs, &reachable);
        let dom = dominators(&reachable, &preds);
        let dom_depth: Vec<usize> = (0..n)
            .map(|i| {
                if reachable[i] {
                    popcount(&dom[i]).saturating_sub(1)
                } else {
                    usize::MAX
                }
            })
            .collect();

        // Natural loops (including `SetExitVar` exit setters spawned by `cfg_norm`).
        let mut loop_bodies = natural_loops(&succs, &reachable, &preds, &dom);
        for (&header, body) in loop_bodies.iter_mut() {
            let extra_setters: Vec<usize> = body
                .iter()
                .flat_map(|&u| succs[u].iter().copied())
                .filter(|&t| {
                    !body.contains(&t)
                        && matches!(norm.nodes[t].kind, NormKind::SetExitVar { .. })
                        && bit_is_set(&dom[t], header)
                })
                .collect();
            for s in extra_setters {
                body.insert(s);
            }
        }

        let mut loop_headers_inner_first: Vec<usize> = loop_bodies.keys().copied().collect();
        loop_headers_inner_first.sort_by_key(|&h| {
            (loop_bodies[&h].len(), std::cmp::Reverse(dom_depth[h]), h)
        });
        let mut innermost_loop: Vec<Option<usize>> = vec![None; n];
        for &h in &loop_headers_inner_first {
            for &b in &loop_bodies[&h] {
                if innermost_loop[b].is_none() {
                    innermost_loop[b] = Some(h);
                }
            }
        }

        let post = post_dominators(&succs, &reachable);

        // Compute logical merges for loops and selections.
        let mut loop_logical: HashMap<usize, Option<usize>> = HashMap::new();
        for &h in &loop_headers_inner_first {
            let body = &loop_bodies[&h];
            let exits_set: BTreeSet<usize> = body
                .iter()
                .flat_map(|&u| succs[u].iter().copied())
                .filter(|t| !body.contains(t))
                .collect();
            match exits_set.len() {
                0 => {
                    loop_logical.insert(h, None);
                }
                1 => {
                    let e = *exits_set.iter().next().expect("one exit");
                    loop_logical.insert(h, Some(e));
                }
                _ => {
                    if let Some(m) = immediate_postdom(&post, h, Some(body)) {
                        loop_logical.insert(h, Some(m));
                    }
                }
            }
        }

        let mut sel_logical: HashMap<usize, Option<usize>> = HashMap::new();
        for i in 0..n {
            if !reachable[i] || succs[i].len() < 2 {
                continue;
            }
            let enc = innermost_loop[i];
            let (s0, s1) = (succs[i][0], succs[i][1]);
            let is_loop_exit = |t: usize| -> bool {
                enc.is_some_and(|lh| {
                    t == lh
                        || !loop_bodies[&lh].contains(&t)
                        || (matches!(norm.nodes[t].kind, NormKind::SetExitVar { .. })
                            && succs[t].iter().all(|&s| !loop_bodies[&lh].contains(&s)))
                })
            };

            if is_loop_exit(s0) && is_loop_exit(s1) {
                sel_logical.insert(i, None);
                continue;
            }
            if is_loop_exit(s0) && !is_loop_exit(s1) && strictly_dom(&dom, i, s1) {
                sel_logical.insert(i, Some(s1));
                continue;
            }
            if is_loop_exit(s1) && !is_loop_exit(s0) && strictly_dom(&dom, i, s0) {
                sel_logical.insert(i, Some(s0));
                continue;
            }

            if let Some(m) = immediate_postdom(&post, i, None) {
                let valid_in_loop = match enc {
                    None => true,
                    Some(lh) => {
                        loop_bodies[&lh].contains(&m)
                            || loop_logical.get(&lh).copied().flatten() == Some(m)
                    }
                };
                // Retry only: the loop's own exit is no join inside it. Every
                // way out of the selection is a break to the loop's merge or a
                // continue, both legal from any depth, whereas a merge at the
                // exit put the break behind the trampoline of each selection it
                // sat in (spirv-val: "exits the selection ... not via a
                // structured exit").
                if level >= 2
                    && enc.is_some_and(|lh| {
                        !loop_bodies[&lh].contains(&m)
                            && loop_logical.get(&lh).copied().flatten() == Some(m)
                    })
                {
                    sel_logical.insert(i, None);
                    continue;
                }
                if valid_in_loop {
                    sel_logical.insert(i, Some(m));
                    continue;
                }
            }

            let subtree_exits = dom_subtree_exits(i, &reachable, &dom, &succs, enc, &loop_bodies);
            if subtree_exits.is_empty() {
                sel_logical.insert(i, None);
            } else if subtree_exits.len() == 1 {
                let m = *subtree_exits.iter().next().expect("one exit");
                sel_logical.insert(i, Some(m));
            } else {
                let arm0_ret = subtree_only_returns(s0, i, &reachable, &dom, &succs);
                let arm1_ret = subtree_only_returns(s1, i, &reachable, &dom, &succs);
                if arm0_ret && !arm1_ret {
                    sel_logical.insert(i, Some(s1));
                } else if arm1_ret && !arm0_ret {
                    sel_logical.insert(i, Some(s0));
                } else if let Some(m) = common_postdom(&post, &subtree_exits) {
                    sel_logical.insert(i, Some(m));
                }
            }
        }

        // Assign effective merges outermost-first; shared/non-dominated joins
        // receive chained trampolines.
        let mut all_constructs: Vec<(Construct, Option<usize>)> = Vec::new();
        for (&h, &lm) in &loop_logical {
            all_constructs.push((Construct::Loop(h), lm));
        }
        for (&h, &lm) in &sel_logical {
            all_constructs.push((Construct::Selection(h), lm));
        }
        all_constructs.sort_by_key(|&(c, _)| {
            let is_sel = matches!(c, Construct::Selection(_)) as u8;
            (dom_depth[c.header()], is_sel, c.header())
        });

        let mut claimed_real: HashSet<usize> = HashSet::new();
        let mut eff_merge: HashMap<Construct, Target> = HashMap::new();
        let mut trampolines: Vec<TrampolinePlan> = Vec::new();
        let mut trampoline_owner: Vec<(Construct, usize)> = Vec::new();
        let mut synthetic_merges: Vec<bool> = Vec::new();

        for &(c, lm) in &all_constructs {
            let h = c.header();
            match lm {
                None => {
                    let returns = matches!(c, Construct::Loop(_));
                    let idx = synthetic_merges.len();
                    synthetic_merges.push(returns);
                    eff_merge.insert(c, Target::SyntheticMerge { idx, returns });
                }
                Some(m) => {
                    let can_claim_direct = strictly_dom(&dom, h, m)
                        && !claimed_real.contains(&m)
                        && !(matches!(c, Construct::Loop(_)) && loop_bodies[&h].contains(&m));
                    if can_claim_direct {
                        claimed_real.insert(m);
                        eff_merge.insert(c, Target::Block(m));
                    } else {
                        let idx = trampolines.len();
                        trampolines.push(TrampolinePlan {
                            target: Target::Block(m),
                        });
                        trampoline_owner.push((c, m));
                        eff_merge.insert(c, Target::Trampoline(idx));
                    }
                }
            }
        }

        let strictly_encloses_construct = |outer: Construct, inner: Construct| -> bool {
            if outer == inner {
                return false;
            }
            let (oh, ih) = (outer.header(), inner.header());
            match outer {
                Construct::Loop(_) => loop_bodies[&oh].contains(&ih),
                Construct::Selection(_) => {
                    strictly_dom(&dom, oh, ih)
                        && sel_logical
                            .get(&oh)
                            .copied()
                            .flatten()
                            .is_none_or(|om| !bit_is_set(&dom[ih], om))
                }
            }
        };

        let construct_contains_body = |c: Construct, u: usize| -> bool {
            let h = c.header();
            match c {
                // SPIR-V's loop construct is every block the header dominates
                // and the merge does not, which is wider than the natural body:
                // a block that leaves the loop without reaching the back edge
                // (`if (c) { tail; goto after_loop }`) is still inside it, so
                // its edge to the loop's logical merge must go through the
                // loop's effective merge. Judged by the natural body alone it
                // went straight to the logical merge, and `spirv-val` refused
                // the module ("exits the loop ... not via a structured exit"):
                // `ps_light_proxy_conservative` then ran as a state machine.
                Construct::Loop(_) => {
                    loop_bodies[&h].contains(&u)
                        || (strictly_dom(&dom, h, u)
                            && loop_logical
                                .get(&h)
                                .copied()
                                .flatten()
                                .is_some_and(|m| !bit_is_set(&dom[u], m)))
                }
                Construct::Selection(_) => {
                    strictly_dom(&dom, h, u)
                        && sel_logical
                            .get(&h)
                            .copied()
                            .flatten()
                            .is_none_or(|m| !bit_is_set(&dom[u], m))
                }
            }
        };

        for (idx, &(owner, m)) in trampoline_owner.iter().enumerate() {
            let mut best_parent: Option<Construct> = None;
            for &(cand, cand_lm) in &all_constructs {
                if cand_lm == Some(m) && strictly_encloses_construct(cand, owner) {
                    best_parent = Some(cand);
                }
            }
            // A construct whose logical merge is the header of a loop it sits
            // in leaves through that loop's back edge: going straight to the
            // header would be a second back edge beside the continue latch
            // (spirv-val: "Loop header ... targeted by 2 back-edge blocks"),
            // so it continues through the latch instead.
            let h = owner.header();
            let fallback = if m != h && loop_bodies.get(&m).is_some_and(|body| body.contains(&h)) {
                Target::LoopContinue(m)
            } else {
                Target::Block(m)
            };
            trampolines[idx].target = best_parent.map_or(fallback, |p| eff_merge[&p]);
        }

        let loops: HashMap<usize, LoopPlan> = loop_logical
            .iter()
            .map(|(&h, _)| {
                let c = Construct::Loop(h);
                (
                    h,
                    LoopPlan {
                        body: loop_bodies[&h].clone(),
                        eff_merge: eff_merge[&c],
                        continue_target: Target::LoopContinue(h),
                    },
                )
            })
            .collect();
        let selections: HashMap<usize, SelectionPlan> = sel_logical
            .iter()
            .map(|(&h, &lm)| {
                let c = Construct::Selection(h);
                (
                    h,
                    SelectionPlan {
                        logical_merge: lm,
                        eff_merge: eff_merge[&c],
                    },
                )
            })
            .collect();

        // Redirect all edges through back-edges, trampolines, and edge shims.
        let mut edge_targets: HashMap<(usize, usize), Target> = HashMap::new();
        let mut edge_shims: Vec<EdgeShimPlan> = Vec::new();
        for (u, targets) in succs.iter().enumerate() {
            if !reachable[u] {
                continue;
            }
            let u_sel = selections.get(&u);
            for &t in targets {
                let mut resolved = if loops.get(&t).is_some_and(|lp| lp.body.contains(&u)) {
                    Target::LoopContinue(t)
                } else if let Some(sp) = u_sel
                    && sp.logical_merge == Some(t)
                {
                    sp.eff_merge
                } else {
                    let innermost_sel = all_constructs
                        .iter()
                        .rev()
                        .find(|&&(c, _)| {
                            matches!(c, Construct::Selection(_)) && construct_contains_body(c, u)
                        })
                        .copied();
                    let skipping_inner_sel =
                        innermost_sel.is_some_and(|(_, sel_lm)| sel_lm != Some(t));
                    let enclosing_loop_match = all_constructs
                        .iter()
                        .rev()
                        .find(|&&(c, cand_lm)| {
                            matches!(c, Construct::Loop(_))
                                && cand_lm == Some(t)
                                && construct_contains_body(c, u)
                        })
                        .map(|&(c, _)| eff_merge[&c]);
                    let chosen = if skipping_inner_sel && enclosing_loop_match.is_some() {
                        enclosing_loop_match
                    } else {
                        let mut c_best = None;
                        for &(cand, cand_lm) in &all_constructs {
                            if cand_lm == Some(t) && construct_contains_body(cand, u) {
                                c_best = Some(eff_merge[&cand]);
                            }
                        }
                        c_best
                    };
                    chosen.unwrap_or(Target::Block(t))
                };

                if let Some(sp) = u_sel
                    && resolved != sp.eff_merge
                {
                    let inside_sel = matches!(
                        resolved,
                        Target::Block(k)
                            if strictly_dom(&dom, u, k)
                                && innermost_loop[u]
                                    .is_none_or(|lh| loop_bodies[&lh].contains(&k))
                    );
                    if !inside_sel {
                        let shim_idx = edge_shims.len();
                        edge_shims.push(EdgeShimPlan { target: resolved });
                        resolved = Target::EdgeShim(shim_idx);
                    }
                }
                edge_targets.insert((u, t), resolved);
            }
        }

        let emit_order = compute_emit_order(
            &succs,
            &loops,
            &trampolines,
            &edge_shims,
            &edge_targets,
            &synthetic_merges,
        );

        if std::env::var_os("VICTORY_CFG_DUMP").is_some() {
            dump_plan(&norm, &loops, &selections, &trampolines, &edge_shims, &edge_targets);
        }
        Structured {
            norm,
            loops,
            selections,
            trampolines,
            synthetic_merges,
            edge_shims,
            edge_targets,
            emit_order,
        }
    }

    /// Returns the redirected target for edge `from -> orig_target`.
    pub fn redirect(&self, from: usize, orig_target: usize) -> Target {
        self.edge_targets
            .get(&(from, orig_target))
            .copied()
            .unwrap_or(Target::Block(orig_target))
    }

    /// Whether edge `from -> target` is a loop back-edge.
    pub fn is_back_edge(&self, from: usize, target: usize) -> bool {
        self.loops
            .get(&target)
            .is_some_and(|lp| lp.body.contains(&from))
    }
}

fn compute_emit_order(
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

    let mut seen: HashSet<Target> = HashSet::new();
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

fn dump_plan(
    norm: &NormCfg,
    loops: &HashMap<usize, LoopPlan>,
    sels: &HashMap<usize, SelectionPlan>,
    tr: &[TrampolinePlan],
    shims: &[EdgeShimPlan],
    et: &HashMap<(usize, usize), Target>,
) {
    eprintln!("CFGDUMP n={}", norm.nodes.len());
    for (i, nd) in norm.nodes.iter().enumerate() {
        eprintln!("N{i} {:?} -> {:?}", nd.kind, nd.succs);
    }
    for (h, l) in loops {
        eprintln!("LOOP {h} body={:?} merge={:?}", l.body, l.eff_merge);
    }
    for (h, s) in sels {
        eprintln!("SEL {h} logical={:?} eff={:?}", s.logical_merge, s.eff_merge);
    }
    for (i, t) in tr.iter().enumerate() {
        eprintln!("TR {i} -> {:?}", t.target);
    }
    for (i, t) in shims.iter().enumerate() {
        eprintln!("SHIM {i} -> {:?}", t.target);
    }
    for ((a, b), t) in et {
        eprintln!("EDGE {a}->{b} = {t:?}");
    }
}
