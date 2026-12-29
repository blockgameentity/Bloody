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

use std::collections::BTreeSet;
use victory_spirv::det::HashMap;

use victory_shader::structure::LaneExit;

mod csr;
mod csr_post;
mod sink;

use csr::{CsrCfg, DomCsr};
use csr_post::{LoopCsr, PostCsr};

/// Maximum instructions in a shared terminating (`End`) block to clone per edge.
const MAX_TERM_CLONE_INSTS: usize = 48;
/// Maximum instructions in one cross-arm DAG sub-region clone.
const MAX_SPLIT_REGION_INSTS: usize = 160;
/// Minimum clone instruction budget (scales to 75% of original shader size).
const MIN_CLONE_BUDGET_INSTS: usize = 320;
/// Minimum cap on total normalized nodes (prevents blowup on pathological
/// CFGs). The cap a program gets scales with its size ([`node_cap`]).
const MAX_NORM_NODES: usize = 768;
/// Multi-exit loops normalized per program.
const MAX_LOOP_PASSES: usize = 512;

/// The node cap for a program of `blocks` IR blocks.
fn node_cap(blocks: usize) -> usize {
    MAX_NORM_NODES.max(blocks.saturating_mul(4))
}
/// Maximum cross-arm split iterations.
const MAX_SPLIT_ITERS: usize = 64;
const NONE: u32 = u32::MAX;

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
    /// Barrier blocks may be sunk (sinking moves a block, it makes no copy).
    sink_barriers: bool,
}

impl NormCfg {
    /// Builds and normalizes a virtual CFG from the IR blocks and lane exits.
    #[allow(dead_code)]
    pub fn build(blocks: &[victory_shader::ir::Block], exits: &[LaneExit]) -> Self {
        Self::build_with(blocks, exits, 0, &[])
    }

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

        cfg.clone_loops &= !cfg.nodes.iter().any(|n| n.has_barrier);
        if cfg.nodes.len() >= cfg.cap && !extended {
            return cfg;
        }
        let mut csr = CsrCfg::default();
        let mut dom = DomCsr::default();
        let mut post = PostCsr::default();
        let mut loops = LoopCsr::default();
        let mut red_state = Vec::new();
        let mut red_stack = Vec::new();

        cfg.normalize_multi_exit_loops(&mut csr, &mut dom, &mut loops, &mut red_state, &mut red_stack);
        cfg.clone_shared_terminators(&mut csr, &mut post, &mut cloned_insts, clone_budget);
        if level == super::structure::EARLY_JOIN {
            cfg.unshare_setters(&mut csr);
            return cfg;
        }
        if !sink_first {
            cfg.split_cross_arm_joins(
                &mut csr,
                &mut dom,
                &mut post,
                &mut loops,
                &mut red_state,
                &mut red_stack,
                &mut cloned_insts,
                clone_budget,
            );
        }
        if extended {
            cfg.sink_shared_tails(&mut csr, &mut dom, &mut post, &mut loops, &mut red_state, &mut red_stack);
        }
        if level >= 2 {
            cfg.unshare_setters(&mut csr);
        }
        cfg
    }

    /// Transform 1: unify every multi-exit natural loop (`exits.len() >= 2`)
    /// through a single `SetExitVar` -> `TestExitVar` dispatcher outside the loop.
    fn normalize_multi_exit_loops(
        &mut self,
        csr: &mut CsrCfg,
        dom: &mut DomCsr,
        loops: &mut LoopCsr,
        red_state: &mut Vec<u8>,
        red_stack: &mut Vec<(u32, u32)>,
    ) {
        let mut done: BTreeSet<usize> = BTreeSet::new();
        let mut in_body = Vec::<u32>::new();
        let mut body_epoch = 0u32;
        let mut exit_list = Vec::<usize>::new();

        for _ in 0..self.passes {
            csr.rebuild(&self.nodes);
            dom.build(csr);
            if !csr.is_reducible(dom, red_state, red_stack) {
                return;
            }
            loops.build(csr, dom, true);
            if in_body.len() < csr.n {
                in_body.resize(csr.n, 0);
            }

            let mut changed = false;
            for &idx in &loops.order {
                let header = loops.headers[idx] as usize;
                if self.once && done.contains(&header) {
                    continue;
                }
                let body = loops.body(idx);
                body_epoch = body_epoch.wrapping_add(1);
                if body_epoch == 0 {
                    in_body[..csr.n].fill(0);
                    body_epoch = 1;
                }
                for &bu in body {
                    in_body[bu as usize] = body_epoch;
                }
                exit_list.clear();
                for &bu in body {
                    for &t in &self.nodes[bu as usize].succs {
                        if in_body[t] != body_epoch {
                            exit_list.push(t);
                        }
                    }
                }
                if exit_list.len() < 2 {
                    continue;
                }
                exit_list.sort_unstable();
                exit_list.dedup();
                if exit_list.len() < 2 {
                    continue;
                }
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

                for &bu in body {
                    let u = bu as usize;
                    for slot in 0..self.nodes[u].succs.len() {
                        let t = self.nodes[u].succs[slot];
                        if let Ok(val) = exit_list.binary_search(&t) {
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
    fn clone_shared_terminators(
        &mut self,
        csr: &mut CsrCfg,
        post: &mut PostCsr,
        cloned_insts: &mut usize,
        budget: usize,
    ) {
        csr.rebuild(&self.nodes);
        post.build(csr);
        let orig_len = self.nodes.len();
        for t in 0..orig_len {
            let preds = csr.preds(t);
            if !csr.reach[t]
                || !self.nodes[t].succs.is_empty()
                || self.nodes[t].has_barrier
                || self.nodes[t].inst_cost > MAX_TERM_CLONE_INSTS
                || preds.len() < 2
                || post.contains(t, 0)
            {
                continue;
            }
            let extra_clones = preds.len() - 1;
            let cost = extra_clones * self.nodes[t].inst_cost;
            if *cloned_insts + cost > budget || self.nodes.len() + extra_clones > self.cap {
                continue;
            }
            let template = self.nodes[t].clone();
            for &pu in preds.iter().skip(1) {
                let p = pu as usize;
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
    #[allow(clippy::too_many_arguments)]
    fn split_cross_arm_joins(
        &mut self,
        csr: &mut CsrCfg,
        dom: &mut DomCsr,
        post: &mut PostCsr,
        loops: &mut LoopCsr,
        red_state: &mut Vec<u8>,
        red_stack: &mut Vec<(u32, u32)>,
        cloned_insts: &mut usize,
        budget: usize,
    ) {
        let mut region_nodes = Vec::new();
        let mut loop_idx_of = Vec::<u32>::new();
        let mut loop_exit = Vec::<u32>::new();
        let mut in_loop_mark = Vec::<u32>::new();
        let mut loop_epoch = 0u32;
        let mut seen = Vec::<u32>::new();
        let mut seen_epoch = 0u32;
        let mut q = Vec::<usize>::new();

        for _ in 0..MAX_SPLIT_ITERS {
            csr.rebuild(&self.nodes);
            dom.build(csr);
            if !csr.is_reducible(dom, red_state, red_stack) {
                return;
            }
            post.build(csr);
            loops.build(csr, dom, true);
            let n = self.nodes.len();
            if in_loop_mark.len() < n {
                in_loop_mark.resize(n, 0);
                seen.resize(n, 0);
            }
            loop_idx_of.clear();
            loop_idx_of.resize(n, NONE);
            loop_exit.clear();
            loop_exit.resize(loops.headers.len(), NONE);
            for (li, &hu) in loops.headers.iter().enumerate() {
                loop_idx_of[hu as usize] = li as u32;
                let body = loops.body(li);
                loop_epoch = loop_epoch.wrapping_add(1);
                if loop_epoch == 0 {
                    in_loop_mark[..n].fill(0);
                    loop_epoch = 1;
                }
                for &bu in body {
                    in_loop_mark[bu as usize] = loop_epoch;
                }
                'find_ex: for &bu in body {
                    for &t in &self.nodes[bu as usize].succs {
                        if in_loop_mark[t] != loop_epoch {
                            loop_exit[li] = t as u32;
                            break 'find_ex;
                        }
                    }
                }
            }

            let mut best: Option<(usize, usize, usize, Vec<usize>)> = None;
            for h in 0..n {
                if !csr.reach[h] || self.nodes[h].succs.len() < 2 {
                    continue;
                }
                let m_h = post.parent(h);
                let enc = (loops.inner[h] != NONE).then_some(loops.inner[h] as usize);
                region_nodes.clear();
                region_nodes.push(h);
                let mut cursor = 0;
                while cursor < region_nodes.len() {
                    let u = region_nodes[cursor];
                    cursor += 1;
                    for &vu in dom.children(u) {
                        let v = vu as usize;
                        if Some(v) != m_h {
                            region_nodes.push(v);
                        }
                    }
                }
                region_nodes.sort_unstable();
                let enc_mark = if let Some(lh) = enc {
                    let li = loop_idx_of[lh] as usize;
                    loop_epoch = loop_epoch.wrapping_add(1);
                    if loop_epoch == 0 {
                        in_loop_mark[..n].fill(0);
                        loop_epoch = 1;
                    }
                    for &bu in loops.body(li) {
                        in_loop_mark[bu as usize] = loop_epoch;
                    }
                    Some((lh, li, loop_epoch))
                } else {
                    None
                };
                for &u in &region_nodes {
                    if m_h.is_some_and(|m| dom.contains(m, u))
                        || enc_mark.is_some_and(|(_, _, ep)| in_loop_mark[u] != ep)
                    {
                        continue;
                    }
                    for &x in &self.nodes[u].succs {
                        if Some(x) == m_h
                            || dom.contains(h, x)
                            || enc_mark.is_some_and(|(lh, li, _)| {
                                x == lh || (loop_exit[li] != NONE && loop_exit[li] as usize == x)
                            })
                        {
                            continue;
                        }
                        let Some((region, cost)) = collect_clone_region(
                            &self.nodes,
                            &csr.reach,
                            dom,
                            loops,
                            x,
                            m_h,
                            enc_mark.map(|(_, _, ep)| ep),
                            &in_loop_mark,
                            self.clone_loops,
                            &mut seen,
                            &mut seen_epoch,
                            &mut q,
                        ) else {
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
            let mut remap: HashMap<usize, usize> =
                HashMap::with_capacity_and_hasher(region.len(), Default::default());
            for &old in &region {
                let new_id = self.nodes.len();
                self.nodes.push(self.nodes[old].clone());
                remap.insert(old, new_id);
            }
            for &old in &region {
                let new_id = remap[&old];
                for slot in 0..self.nodes[new_id].succs.len() {
                    let t = self.nodes[new_id].succs[slot];
                    if let Some(&mapped) = remap.get(&t) {
                        self.nodes[new_id].succs[slot] = mapped;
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
#[allow(clippy::too_many_arguments)]
fn collect_clone_region(
    nodes: &[NormNode],
    reach: &[bool],
    dom: &DomCsr,
    loops: &LoopCsr,
    x: usize,
    stop_at: Option<usize>,
    enc_epoch: Option<u32>,
    in_loop_mark: &[u32],
    clone_loops: bool,
    seen: &mut [u32],
    seen_epoch: &mut u32,
    q: &mut Vec<usize>,
) -> Option<(Vec<usize>, usize)> {
    if (!clone_loops && loops.contains_header(x)) || nodes[x].has_barrier {
        return None;
    }
    *seen_epoch = seen_epoch.wrapping_add(1);
    if *seen_epoch == 0 {
        seen.fill(0);
        *seen_epoch = 1;
    }
    let sep = *seen_epoch;
    let mut region = Vec::new();
    q.clear();
    seen[x] = sep;
    q.push(x);
    let mut head = 0usize;
    let mut cost = 0usize;
    while head < q.len() {
        let u = q[head];
        head += 1;
        if (!clone_loops && loops.contains_header(u)) || nodes[u].has_barrier {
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
                || enc_epoch.is_some_and(|ep| in_loop_mark[t] != ep)
            {
                continue;
            }
            if dom.contains(x, t) && seen[t] != sep {
                seen[t] = sep;
                q.push(t);
            }
        }
    }
    Some((region, cost))
}

fn once_at_level1() -> bool {
    std::env::var("VICTORY_NORM_ONCE_L1").as_deref() != Ok("0")
}
