//! Virtual CFG normalization prior to SPIR-V structuring.
//!
//! Operates on a lightweight [`NormCfg`] graph (without mutating the IR) to
//! eliminate the three reducible CFG shapes that SPIR-V's structured control
//! flow cannot represent directly:
//!
//! 1. **Multi-exit loops** (`exits.len() >= 2`): unified into a single exit
//!    dispatcher (`SetExitVar` -> `TestExitVar` binary chain) outside the loop
//!    so the loop has exactly one structured `OpLoopMerge` target.
//! 2. **Shared terminating tails** (e.g. a small early-return/discard block
//!    reached from multiple nested branches): cloned per incoming edge so each
//!    arm terminates cleanly inside its own selection construct.
//! 3. **Cross-arm DAG tail joins** (e.g. short-circuit `if (a || b)` or shared
//!    sub-regions entered from two arms of an outer branch): bounded DAG
//!    sub-region cloning (never cloning `s_barrier` blocks) so every selection
//!    header dominates its entire selection construct.

use std::collections::{BTreeSet, VecDeque};
use victory_spirv::det::HashMap;

use victory_shader::structure::LaneExit;

mod sink;

use super::cfg_graph::{
    bit_is_set, loops_by, reducible_by, post_dominators,
    reachable_from_entry, reachable_preds,
};

/// Maximum instructions in a shared terminating (`End`) block to clone per edge.
const MAX_TERM_CLONE_INSTS: usize = 48;
/// Maximum instructions in one cross-arm DAG sub-region clone.
const MAX_SPLIT_REGION_INSTS: usize = 160;
/// Minimum clone instruction budget (scales to 75% of original shader size).
const MIN_CLONE_BUDGET_INSTS: usize = 320;
/// Minimum cap on total normalized nodes (prevents blowup on pathological
/// CFGs). The cap a program gets scales with its size ([`node_cap`]): a fixed
/// 768 stopped normalizing a 662-block pixel shader after a few of its ~40
/// multi-exit loops, so its structured module failed validation and the whole
/// program ran as the per-lane state machine at ~860 ms per draw
/// (`ps_light_proxy_conservative`, `target/loop/world-rel-161-skiptl`).
const MAX_NORM_NODES: usize = 768;
/// Multi-exit loops normalized per program: one per pass, each pass re-derives
/// the loops of the changed graph. It was 16, fewer than such a shader has.
const MAX_LOOP_PASSES: usize = 512;

/// The node cap for a program of `blocks` IR blocks.
fn node_cap(blocks: usize) -> usize {
    MAX_NORM_NODES.max(blocks.saturating_mul(4))
}
/// Maximum cross-arm split iterations.
const MAX_SPLIT_ITERS: usize = 64;

/// What a normalized CFG node emits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    /// Emits `block_body(b, ir_block)` with its terminator wired to `succs`.
    Block(usize),
    /// Stores `val` into `exit_vars[var_idx]` and branches to `succs[0]`.
    SetExitVar { var_idx: usize, val: i32 },
    /// Loads `exit_vars[var_idx]`, compares `== val`, and branches to `succs[0]`
    /// (when equal) or `succs[1]` (otherwise).
    TestExitVar { var_idx: usize, val: i32 },
}

/// One node in the normalized CFG.
#[derive(Debug, Clone)]
pub struct NormNode {
    pub kind: NormKind,
    /// Outgoing edges. For `NormKind::Block` with a 2-way `LaneExit::Branch`,
    /// `succs[0]` is `taken` and `succs[1]` is `not_taken`.
    pub succs: Vec<usize>,
    /// Approximate instruction cost (for clone budget accounting).
    pub inst_cost: usize,
    /// Whether this node holds an `s_barrier`, or a barrier the emitter adds (`held`): never cloned.
    pub has_barrier: bool,
}

/// Normalized virtual CFG fed into [`super::structure::Structured::of`].
#[derive(Debug, Clone, Default)]
pub struct NormCfg {
    pub nodes: Vec<NormNode>,
    /// Number of synthetic `i32` exit-dispatch variables needed.
    pub num_exit_vars: usize,
    /// Node cap of every transform: [`MAX_NORM_NODES`], or [`node_cap`] of
    /// the input program when extended.
    cap: usize,
    /// Loop-normalization passes: 16, or [`MAX_LOOP_PASSES`] when extended.
    passes: usize,
    /// Each loop is dispatched once (see [`NormCfg::normalize_multi_exit_loops`]).
    once: bool,
    /// Cross-arm join splitting may clone a region that holds whole loops.
    clone_loops: bool,
    /// Barrier blocks may be sunk (sinking moves a block, it makes no copy): with `held` blocks only, so
    /// that programs without them keep their graph.
    sink_barriers: bool,
}

impl NormCfg {
    /// Builds and normalizes a virtual CFG from the IR blocks and lane exits.
    #[allow(dead_code)] pub fn build(blocks: &[victory_shader::ir::Block], exits: &[LaneExit]) -> Self {
        Self::build_with(blocks, exits, 0, &[])
    }

    /// [`Self::build`], with retry-level loop normalization: every multi-exit
    /// loop of a large program, not the first 16 within 768 nodes. Only a
    /// retry: as the first attempt it made ~370 more pixel programs fail
    /// validation archive-wide (their loops nest fine through trampolines
    /// without an exit dispatcher), so the driver asks for it only after the
    /// default nesting was refused.
    ///
    /// `held[b]`: the emitter may put a workgroup barrier into block `b` (`lds_no_skip::held_blocks`). A copy
    /// for each incoming edge would let lanes of one workgroup wait at different barriers (Xid 109).
    pub fn build_with(
        blocks: &[victory_shader::ir::Block],
        exits: &[LaneExit],
        level: u8,
        held: &[bool],
    ) -> Self {
        let sink_first = level == super::structure::SINK_FIRST;
        let level = if sink_first { 1 } else { level };
        let extended = level >= 1;
        let n = blocks.len();
        if n == 0 {
            return Self::default();
        }
        let mut nodes = Vec::with_capacity(n);
        let mut orig_insts = 0usize;
        for (i, blk) in blocks.iter().enumerate() {
            let ends_early = blk
                .insts
                .iter()
                .any(|inst| matches!(inst.name(), "s_endpgm" | "s_trap"));
            let has_barrier = held.get(i).copied().unwrap_or(false)
                || blk.insts.iter().any(|inst| inst.name() == "s_barrier");
            let succs = match exits.get(i).copied() {
                _ if ends_early && matches!(exits.get(i), Some(LaneExit::End) | None) => {
                    Vec::new()
                }
                Some(LaneExit::Jump(t)) if t < n => vec![t],
                Some(LaneExit::Branch {
                    taken, not_taken, ..
                }) => {
                    let mut v = Vec::new();
                    if taken < n {
                        v.push(taken);
                    }
                    if not_taken < n && not_taken != taken {
                        v.push(not_taken);
                    }
                    v
                }
                _ => Vec::new(),
            };
            orig_insts += blk.insts.len();
            nodes.push(NormNode {
                kind: NormKind::Block(i),
                succs,
                inst_cost: blk.insts.len(),
                has_barrier,
            });
        }

        let mut cfg = NormCfg {
            nodes,
            num_exit_vars: 0,
            cap: if extended { node_cap(n) } else { MAX_NORM_NODES },
            passes: if extended { MAX_LOOP_PASSES } else { 16 },
            once: level >= 2 || (extended && once_at_level1()),
            clone_loops: level >= 2,
            sink_barriers: held.contains(&true),
        };
        let clone_budget = MIN_CLONE_BUDGET_INSTS.max((orig_insts * 3) / 4);
        let mut cloned_insts = 0usize;

        // A program with a barrier keeps what the earlier levels decided: cloning a
        // loop would run its code under another path of the workgroup.
        cfg.clone_loops &= !cfg.nodes.iter().any(|n| n.has_barrier);
        // Each of the next three transforms must add at least one node.
        // On large first attempts even the input already exceeds the cap.
        if cfg.nodes.len() >= cfg.cap && !extended {
            return cfg;
        }
        cfg.normalize_multi_exit_loops();
        cfg.clone_shared_terminators(&mut cloned_insts, clone_budget);
        if level == super::structure::EARLY_JOIN {
            cfg.unshare_setters();
            return cfg;
        }
        if !sink_first {
            cfg.split_cross_arm_joins(&mut cloned_insts, clone_budget);
        }
        if extended {
            cfg.sink_shared_tails();
        }
        if level >= 2 {
            cfg.unshare_setters();
        }
        cfg
    }

    fn succs_vec(&self) -> Vec<Vec<usize>> {
        self.nodes.iter().map(|n| n.succs.clone()).collect()
    }

    /// Transform 1: unify every multi-exit natural loop (`exits.len() >= 2`)
    /// through a single `SetExitVar` -> `TestExitVar` dispatcher outside the loop.
    fn normalize_multi_exit_loops(&mut self) {
        let mut done: BTreeSet<usize> = BTreeSet::new();
        for _ in 0..self.passes {
            let succs = self.succs_vec();
            let reach = reachable_from_entry(&succs);
            let preds = reachable_preds(&succs, &reach);
            let (dom, _, _) = super::cfg_dom::Intervals::build(&reach, &preds);
            if !reducible_by(&succs, &reach, |h, u| dom.contains(h, u)) {
                return;
            }
            let loops = loops_by(&succs, &reach, &preds, |h, u| dom.contains(h, u));
            let mut ordered: Vec<(usize, BTreeSet<usize>)> = loops.into_iter().collect();
            ordered.sort_by_key(|(h, body)| (body.len(), *h));

            let mut changed = false;
            for (header, body) in ordered {
                if self.once && done.contains(&header) {
                    continue;
                }
                let mut exits: BTreeSet<usize> = BTreeSet::new();
                for &u in &body {
                    for &t in &self.nodes[u].succs {
                        if !body.contains(&t) {
                            exits.insert(t);
                        }
                    }
                }
                if exits.len() < 2 {
                    continue;
                }
                let exit_list: Vec<usize> = exits.into_iter().collect();
                if self.nodes.len() + exit_list.len() * 3 > self.cap {
                    return;
                }
                done.insert(header);
                let var_idx = self.num_exit_vars;
                self.num_exit_vars += 1;

                let m = exit_list.len();
                let mut dispatch_entry = exit_list[m - 1];
                for k in (0..m - 1).rev() {
                    let test_idx = self.nodes.len();
                    self.nodes.push(NormNode {
                        kind: NormKind::TestExitVar {
                            var_idx,
                            val: k as i32,
                        },
                        succs: vec![exit_list[k], dispatch_entry],
                        inst_cost: 2,
                        has_barrier: false,
                    });
                    dispatch_entry = test_idx;
                }

                for &u in &body {
                    for slot in 0..self.nodes[u].succs.len() {
                        let t = self.nodes[u].succs[slot];
                        if let Some(val) = exit_list.iter().position(|&e| e == t) {
                            let setter = self.nodes.len();
                            self.nodes.push(NormNode {
                                kind: NormKind::SetExitVar {
                                    var_idx,
                                    val: val as i32,
                                },
                                succs: vec![dispatch_entry],
                                inst_cost: 1,
                                has_barrier: false,
                            });
                            self.nodes[u].succs[slot] = setter;
                        }
                    }
                }
                changed = true;
                break;
            }
            if !changed {
                break;
            }
        }
    }

    /// Transform 2: clone small shared terminating (`End`) blocks that do not
    /// post-dominate entry (typical early-return/discard epilogues).
    fn clone_shared_terminators(&mut self, cloned_insts: &mut usize, budget: usize) {
        let succs = self.succs_vec();
        let reach = reachable_from_entry(&succs);
        let preds = reachable_preds(&succs, &reach);
        let post = post_dominators(&succs, &reach);
        let orig_len = self.nodes.len();
        for t in 0..orig_len {
            if !reach[t]
                || !self.nodes[t].succs.is_empty()
                || self.nodes[t].has_barrier
                || self.nodes[t].inst_cost > MAX_TERM_CLONE_INSTS
                || preds[t].len() < 2
                || bit_is_set(&post[0], t)
            {
                continue;
            }
            let extra_clones = preds[t].len() - 1;
            let cost = extra_clones * self.nodes[t].inst_cost;
            if *cloned_insts + cost > budget || self.nodes.len() + extra_clones > self.cap {
                continue;
            }
            let template = self.nodes[t].clone();
            for &p in preds[t].iter().skip(1) {
                let clone_idx = self.nodes.len();
                self.nodes.push(template.clone());
                for slot in 0..self.nodes[p].succs.len() {
                    if self.nodes[p].succs[slot] == t {
                        self.nodes[p].succs[slot] = clone_idx;
                    }
                }
            }
            *cloned_insts += cost;
        }
    }

    /// Transform 3: split cross-arm DAG tail joins where a block `u` inside a
    /// selection headed by `H` branches to a node `X` that is neither `H`'s
    /// merge nor dominated by `H`.
    fn split_cross_arm_joins(&mut self, cloned_insts: &mut usize, budget: usize) {
        for _ in 0..MAX_SPLIT_ITERS {
            let succs = self.succs_vec();
            let reach = reachable_from_entry(&succs);
            let preds = reachable_preds(&succs, &reach);
            let (dom, children, _) = super::cfg_dom::Intervals::build(&reach, &preds);
            if !reducible_by(&succs, &reach, |h, u| dom.contains(h, u)) {
                return;
            }
            let sel_merge = super::cfg_dom::merge_parents(&succs, &reach);
            let loops = loops_by(&succs, &reach, &preds, |h, u| dom.contains(h, u));
            let n = self.nodes.len();

            let mut loop_order: Vec<usize> = loops.keys().copied().collect();
            loop_order.sort_by_key(|&h| (loops[&h].len(), h));
            let mut inner_loop: Vec<Option<usize>> = vec![None; n];
            let mut loop_exit: HashMap<usize, Option<usize>> = HashMap::default();
            for &h in &loop_order {
                let body = &loops[&h];
                for &b in body {
                    if inner_loop[b].is_none() {
                        inner_loop[b] = Some(h);
                    }
                }
                let ex = body
                    .iter()
                    .flat_map(|&u| self.nodes[u].succs.iter().copied())
                    .find(|t| !body.contains(t));
                loop_exit.insert(h, ex);
            }

            let mut best: Option<(usize, usize, usize, Vec<usize>)> = None;
            let mut region_nodes = Vec::new();
            for h in 0..n {
                if !reach[h] || self.nodes[h].succs.len() < 2 {
                    continue;
                }
                let m_h = sel_merge[h];
                let enc = inner_loop[h];
                // Never visit the remainder of the function past this
                // selection's merge. Its whole subtree was discarded below.
                region_nodes.clear();
                region_nodes.push(h);
                let mut cursor = 0;
                while cursor < region_nodes.len() {
                    let u = region_nodes[cursor];
                    cursor += 1;
                    region_nodes.extend(children[u].iter().copied().filter(|&v| Some(v) != m_h));
                }
                region_nodes.sort_unstable();
                for &u in &region_nodes {
                    if m_h.is_some_and(|m| dom.contains(m, u))
                        || enc.is_some_and(|lh| !loops[&lh].contains(&u))
                    {
                        continue;
                    }
                    for &x in &self.nodes[u].succs {
                        if Some(x) == m_h
                            || dom.contains(h, x)
                            || enc.is_some_and(|lh| {
                                x == lh || loop_exit.get(&lh).copied().flatten() == Some(x)
                            })
                        {
                            continue;
                        }
                        let Some((region, cost)) =
                            collect_clone_region(
                                &self.nodes, &reach, &dom, &loops, x, m_h, enc, self.clone_loops,
                            )
                        else {
                            continue;
                        };
                        if cost > MAX_SPLIT_REGION_INSTS
                            || *cloned_insts + cost > budget
                            || self.nodes.len() + region.len() > self.cap
                        {
                            continue;
                        }
                        if best.as_ref().is_none_or(|(bc, _, _, _)| cost < *bc) {
                            best = Some((cost, u, x, region));
                        }
                    }
                }
            }

            let Some((cost, u, x, region)) = best else {
                break;
            };
            let region_set: BTreeSet<usize> = region.iter().copied().collect();
            let mut remap: HashMap<usize, usize> = HashMap::with_capacity_and_hasher(region.len(), Default::default());
            for &old in &region {
                let new_id = self.nodes.len();
                self.nodes.push(self.nodes[old].clone());
                remap.insert(old, new_id);
            }
            for &old in &region {
                let new_id = remap[&old];
                for slot in 0..self.nodes[new_id].succs.len() {
                    let t = self.nodes[new_id].succs[slot];
                    if region_set.contains(&t) {
                        self.nodes[new_id].succs[slot] = remap[&t];
                    }
                }
            }
            let new_x = remap[&x];
            for slot in 0..self.nodes[u].succs.len() {
                if self.nodes[u].succs[slot] == x {
                    self.nodes[u].succs[slot] = new_x;
                }
            }
            *cloned_insts += cost;
        }
    }
}

/// Collects the acyclic dominated sub-region rooted at `x` stopping before
/// `stop_at` (never cloning barriers or loop headers).
#[allow(clippy::too_many_arguments)] fn collect_clone_region(
    nodes: &[NormNode],
    reach: &[bool],
    dom: &super::cfg_dom::Intervals,
    loops: &HashMap<usize, BTreeSet<usize>>,
    x: usize,
    stop_at: Option<usize>,
    enc_loop: Option<usize>,
    clone_loops: bool,
) -> Option<(Vec<usize>, usize)> {
    if (!clone_loops && loops.contains_key(&x)) || nodes[x].has_barrier {
        return None;
    }
    let mut region = Vec::new();
    let mut seen = BTreeSet::new();
    let mut q = VecDeque::new();
    seen.insert(x);
    q.push_back(x);
    let mut cost = 0usize;
    while let Some(u) = q.pop_front() {
        if (!clone_loops && loops.contains_key(&u)) || nodes[u].has_barrier {
            return None;
        }
        region.push(u);
        cost += nodes[u].inst_cost.max(1);
        if cost > MAX_SPLIT_REGION_INSTS {
            return None;
        }
        for &t in &nodes[u].succs {
            if !reach[t]
                || Some(t) == stop_at
                || stop_at.is_some_and(|m| dom.contains(m, t))
                || enc_loop.is_some_and(|lh| !loops[&lh].contains(&t))
            {
                continue;
            }
            if dom.contains(x, t) && seen.insert(t) {
                q.push_back(t);
            }
        }
    }
    Some((region, cost))
}

/// `VICTORY_NORM_ONCE_L1` (default on, `=0` = old): retry level 1 normalizes each multi-exit loop once, like
/// level 2. Before, a loop kept its (setter) exits after normalization, so the first loop in size order was
/// re-normalized in every one of the 512 passes (+3 nodes and a fresh exit variable each: `19f092b5c239b260`
/// spent 45 s of an 83 s translation in 512 whole-graph dominator passes over one 2-node loop) and no other
/// loop was ever reached.
fn once_at_level1() -> bool {
    std::env::var("VICTORY_NORM_ONCE_L1").as_deref() != Ok("0")
}
