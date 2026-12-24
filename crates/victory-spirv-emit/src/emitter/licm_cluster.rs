//! Per-cluster hoist of repeated `_root` table resolves, after [`super::compute_opt_lca`].
//!
//! The LCA hoist (`VICTORY_RESOLVE_SPECULATE`) judges all the calls of one `(helper, arguments)` as one
//! group. `CS_ClusterLightsWorldSpace` (`993228c8`) makes `resolve_table_bounds_root(0, 96, ..)` eight
//! times in a chain of `if`s, and eight times again in a second chain far away: the common dominator of
//! all sixteen is 17 levels above the nearest site, past the depth limit, so none moved and each one was
//! inlined by the driver with its view-record loads and reach search. This pass splits a group that is
//! left by dominator subtree and applies the same limits to each part. `VICTORY_RESOLVE_SPECULATE=whole`
//! leaves it out (keyed by value in both shader caches).
//!
//! Only `roles.speculable` calls move: they range-check inside, so a call on a new path reads zeros at worst.

use std::collections::{BTreeMap, HashMap, HashSet};

use victory_spirv::ops::Op;

use super::cfg_dom::dominators_with_idom;
use super::compute_opt::{dominates, parse_spans, rewrite_value_uses, switch_targets};
use super::gvn::Roles;
use crate::module::Stage;

/// The limits of `compute_opt_lca` (device timings, RTX 4090): see there.
const MIN_SPECULATIVE_SITES: usize = 3;
const MAX_GAP: usize = 5;
const MAX_SPECULATIVE_GAP: usize = 10;
const MIN_CHAIN: usize = 8;

const NOT_FOUND: usize = usize::MAX;

pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>, roles: &Roles) {
    let off = std::env::var_os("VICTORY_RESOLVE_SPECULATE").is_some_and(|v| v == "whole");
    if off || !super::compute_opt::speculate_in(stage) || roles.speculable.is_empty() {
        return;
    }
    if let Some(out) = run(spirv, roles) {
        *spirv = out;
    }
}

/// One call: its block, instruction index and result id.
#[derive(Clone, Copy)]
struct Site {
    block: usize,
    at: usize,
    result: u32,
}

struct Cfg {
    succ: Vec<Vec<usize>>,
    idom: Vec<usize>,
    depth: Vec<usize>,
}

impl Cfg {
    fn lca(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            if self.depth[a] >= self.depth[b] {
                a = self.idom[a];
            } else {
                b = self.idom[b];
            }
        }
        a
    }

    fn lca_of(&self, sites: &[Site]) -> usize {
        sites.iter().fold(sites[0].block, |a, s| self.lca(a, s.block))
    }

    /// Whether every path from `from` to an exit passes a block of `sites`.
    fn anticipated(&self, from: usize, sites: &HashSet<usize>) -> bool {
        let mut seen = sites.clone();
        let mut stack = vec![from];
        while let Some(u) = stack.pop() {
            if self.succ[u].is_empty() {
                return false;
            }
            stack.extend(self.succ[u].iter().copied().filter(|&v| seen.insert(v)));
        }
        true
    }

    /// The most blocks of `sites` one path from `from` meets, back edges left out.
    fn sites_on_a_path(&self, from: usize, sites: &HashSet<usize>) -> usize {
        let mut best: HashMap<usize, usize> = HashMap::new();
        let mut seen = HashSet::from([from]);
        let mut stack = vec![(from, 0usize)];
        while let Some((u, next)) = stack.last_mut() {
            let u = *u;
            if let Some(&v) = self.succ[u].get(*next) {
                *next += 1;
                if seen.insert(v) {
                    stack.push((v, 0));
                }
            } else {
                let below = self.succ[u].iter().filter_map(|v| best.get(v)).max().copied().unwrap_or(0);
                best.insert(u, usize::from(sites.contains(&u)) + below);
                stack.pop();
            }
        }
        best.get(&from).copied().unwrap_or(0)
    }

    fn wanted(&self, lca: usize, sites: &[Site]) -> bool {
        let blocks: HashSet<usize> = sites.iter().map(|s| s.block).collect();
        let gap = sites.iter().map(|s| self.depth[s.block] - self.depth[lca]).min().unwrap_or(0);
        if self.anticipated(lca, &blocks) {
            return gap <= MAX_GAP;
        }
        if sites.len() < MIN_SPECULATIVE_SITES || gap > MAX_SPECULATIVE_GAP {
            return false;
        }
        let path = self.sites_on_a_path(lca, &blocks);
        sites.len() > path || path >= MIN_CHAIN
    }

    /// Appends the parts of `sites` that pass [`Self::wanted`], each with its common dominator. A part that
    /// does not pass is split by which child of that dominator each site is under.
    fn clusters(&self, sites: Vec<Site>, out: &mut Vec<(usize, Vec<Site>)>) {
        let mut work = vec![sites];
        while let Some(part) = work.pop() {
            if part.len() < 2 {
                continue;
            }
            let lca = self.lca_of(&part);
            // A site in the common dominator itself dominates the rest.
            if part.iter().any(|s| s.block == lca) || self.wanted(lca, &part) {
                out.push((lca, part));
                continue;
            }
            let mut children: BTreeMap<usize, Vec<Site>> = BTreeMap::new();
            for s in part {
                let mut b = s.block;
                while self.idom[b] != lca {
                    b = self.idom[b];
                }
                children.entry(b).or_default().push(s);
            }
            work.extend(children.into_values());
        }
    }
}

fn run(spirv: &[u8], roles: &Roles) -> Option<Vec<u8>> {
    let mut words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let spans = parse_spans(&words)?;
    let main = spans.iter().find(|s| s.op == Op::EntryPoint as u32).and_then(|s| words.get(s.start + 2).copied())?;
    let first = spans.iter().position(|s| s.op == Op::Function as u32 && words.get(s.start + 2) == Some(&main))?;
    let end = first + spans[first..].iter().position(|s| s.op == Op::FunctionEnd as u32)?;

    // Blocks as instruction ranges after their label.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut labels: HashMap<u32, usize> = HashMap::new();
    for i in first + 1..end {
        if spans[i].op == Op::Label as u32 {
            if let Some(last) = blocks.last_mut() {
                last.1 = i;
            }
            labels.insert(words[spans[i].start + 1], blocks.len());
            blocks.push((i + 1, end));
        }
    }
    if blocks.is_empty() {
        return None;
    }

    // The block each value of the function is defined in (ids without one are global: they dominate).
    let mut def_block: HashMap<u32, usize> = HashMap::new();
    for (b, &(from, to)) in blocks.iter().enumerate() {
        for s in &spans[from..to] {
            if let Some(Some(at)) = victory_spirv::opt::defined_id_index(s.op as u16)
                && let Some(&id) = words.get(s.start + 1 + at)
                && at < s.words - 1
            {
                def_block.insert(id, b);
            }
        }
    }

    // A switch's case literals are one word only for a 32-bit selector: leave wider ones alone.
    let wide: HashSet<u32> = spans[..first]
        .iter()
        .filter(|s| s.op == Op::TypeInt as u32 && words[s.start + 2] > 32)
        .map(|s| words[s.start + 1])
        .collect();
    let mut succ = vec![Vec::new(); blocks.len()];
    for (b, &(from, to)) in blocks.iter().enumerate() {
        if from >= to {
            return None;
        }
        let term = spans[to - 1];
        let ops = &words[term.start + 1..term.start + term.words];
        let targets = match term.op {
            x if x == Op::Branch as u32 => vec![*ops.first()?],
            x if x == Op::BranchConditional as u32 => ops.get(1..3)?.to_vec(),
            x if x == Op::Switch as u32 && wide.is_empty() => switch_targets(ops, |_| 32),
            x if x == Op::Switch as u32 => return None,
            _ => Vec::new(),
        };
        succ[b] = targets.iter().filter_map(|t| labels.get(t).copied()).collect();
    }
    let mut reachable = vec![false; blocks.len()];
    let mut stack = vec![0];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succ[u] {
            if !std::mem::replace(&mut reachable[v], true) {
                stack.push(v);
            }
        }
    }
    let mut preds = vec![Vec::new(); blocks.len()];
    for (u, s) in succ.iter().enumerate() {
        if reachable[u] {
            for &v in s {
                preds[v].push(u);
            }
        }
    }
    let (_, idom) = dominators_with_idom(&reachable, &preds);
    // Depth of each reachable block, along its dominator chain (each block is walked once).
    let mut depth = vec![NOT_FOUND; blocks.len()];
    depth[0] = 0;
    for b in (0..blocks.len()).filter(|&b| reachable[b]) {
        let mut chain = Vec::new();
        let mut at = b;
        while depth[at] == NOT_FOUND {
            chain.push(at);
            at = *idom.get(at).filter(|&&p| p != NOT_FOUND)?;
        }
        let mut d = depth[at];
        for &c in chain.iter().rev() {
            d += 1;
            depth[c] = d;
        }
    }
    let cfg = Cfg { succ, idom, depth };

    let mut groups: BTreeMap<Vec<u32>, Vec<Site>> = BTreeMap::new();
    for (b, &(from, to)) in blocks.iter().enumerate() {
        if !reachable[b] {
            continue;
        }
        for (at, s) in spans.iter().enumerate().take(to).skip(from) {
            if s.op != Op::FunctionCall as u32 || s.words < 4 {
                continue;
            }
            let ops = &words[s.start + 1..s.start + s.words];
            if roles.speculable.contains(&ops[2]) {
                let mut key = vec![ops[0]];
                key.extend_from_slice(&ops[2..]);
                groups.entry(key).or_default().push(Site { block: b, at, result: ops[1] });
            }
        }
    }

    // Instruction index to put a call before -> the call to put there.
    let mut moved: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut dead: HashSet<usize> = HashSet::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    for (key, sites) in groups {
        let mut clusters = Vec::new();
        cfg.clusters(sites, &mut clusters);
        for (lca, part) in clusters {
            let keep = part.iter().find(|s| s.block == lca).copied();
            let kept = match keep {
                Some(s) => s,
                None => {
                    // Every argument must be available in the new block (key: type, callee, arguments).
                    let available = key[2..].iter().all(|a| {
                        dominates(&cfg.idom, def_block.get(a).copied().unwrap_or(NOT_FOUND), lca)
                    });
                    if !available {
                        continue;
                    }
                    let (from, to) = blocks[lca];
                    let merge = to - from >= 2
                        && matches!(spans[to - 2].op, x if x == Op::SelectionMerge as u32 || x == Op::LoopMerge as u32);
                    moved.entry(if merge { to - 2 } else { to - 1 }).or_default().push(part[0].at);
                    dead.insert(part[0].at);
                    part[0]
                }
            };
            for s in part.iter().filter(|s| s.at != kept.at) {
                dead.insert(s.at);
                alias.insert(s.result, kept.result);
            }
        }
    }
    if alias.is_empty() {
        return None;
    }

    // Every instruction of the function must be one whose uses can be rewritten.
    for s in &spans[first..=end] {
        let mut ops = words[s.start + 1..s.start + s.words].to_vec();
        if s.op != Op::Switch as u32 && !victory_spirv::opt::rewrite_uses(s.op as u16, &mut ops, |id| id) {
            return None;
        }
    }
    let mut out = words[..5].to_vec();
    for (i, s) in spans.iter().enumerate() {
        for &call in moved.get(&i).into_iter().flatten() {
            let c = spans[call];
            out.extend_from_slice(&words[c.start..c.start + c.words]);
        }
        let annotation = matches!(s.op, x if x == Op::Name as u32 || x == Op::Decorate as u32 || x == Op::DecorateId as u32);
        if dead.contains(&i) || (annotation && s.words > 1 && alias.contains_key(&words[s.start + 1])) {
            continue;
        }
        if i > first && i < end {
            rewrite_value_uses(s.op as u16, &mut words[s.start + 1..s.start + s.words], |id| {
                alias.get(&id).copied().unwrap_or(id)
            });
        }
        out.extend_from_slice(&words[s.start..s.start + s.words]);
    }
    Some(out.into_iter().flat_map(u32::to_le_bytes).collect())
}
