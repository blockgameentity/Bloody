//! In-loop per-cluster deduplication/hoisting of repeated `_root` table resolves
//! (`VICTORY_INLOOP_RESOLVE_LCA`, keyed, default off; `=0` / unset = off, `=1` = on, `=auto` = `lane_auto.rs`).
//!
//! In `post_licm.rs`, `inline_loops::apply` clones helpers (dropping them from `roles.speculable`)
//! and `inline_expand::apply` runs before `compute_opt::apply_speculate` and `licm_cluster::apply`,
//! turning every in-loop `OpFunctionCall` of `resolve_table_bounds_root` (kept inside the loop by
//! `licm_budget`'s live-in register cap) into a ~60-line inline guard + `OpUDiv` + reach search
//! before either late LCA pass can see it.
//!
//! Running right before `inline_loops::apply` on compute modules, this pass groups calls to
//! `roles.speculable` strictly by `(enclosing_loop, return_ty, callee, structural_arg_classes)`.
//! It never hoists across a loop header (preserving `licm_budget`'s register-cap win) and only
//! hoists/deduplicates clusters whose nearest common dominator stays inside the same loop body.
//! When the representative call's arguments are rebuilt per site (e.g. a fresh `OpAccessChain` +
//! `OpLoad` of a `NonWritable` root-parameter `StorageBuffer`), the small pure/root-load chain
//! is materialized once right before the hoisted call at the cluster's LCA.

use std::collections::{BTreeMap, HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::dominators_with_idom;
use super::compute_opt::{Span, dominates, parse_spans, rewrite_value_uses, switch_targets};
use super::gvn::Roles;
use crate::module::Stage;

const STORAGE_UNIFORM: u32 = 2;
const STORAGE_FUNCTION: u32 = 7;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_STORAGE_BUFFER: u32 = 12;
const DEC_NON_WRITABLE: u32 = 24;

const MAX_GAP: usize = 5;
const MAX_SPECULATIVE_GAP: usize = 10;
const MIN_SPECULATIVE_SITES: usize = 2;
const MIN_CHAIN: usize = 8;
const MAX_CLONE_OPS: usize = 16;
const NOT_FOUND: usize = usize::MAX;

/// `VICTORY_INLOOP_RESOLVE_LCA=1` enables in-loop resolve LCA deduplication (`=0` / unset = off,
/// `=auto` = only in programs of the shape in `lane_auto.rs`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_INLOOP_RESOLVE_LCA").is_some_and(|v| v == "1")
        || super::lane_auto::on("VICTORY_INLOOP_RESOLVE_LCA")
}

/// Runs in-loop resolve LCA deduplication on compute modules when enabled.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>, roles: &Roles) {
    if !enabled()
        || stage != Stage::Compute
        || !super::ptr_check::enabled()
        || roles.speculable.is_empty()
    {
        return;
    }
    if let Some((out, saved)) = run(spirv, roles) {
        tracing::debug!(saved, "deduplicated in-loop speculable resolves");
        *spirv = out;
    }
}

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
    enclosing_loop: Vec<Option<usize>>,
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

    fn anticipated(&self, from: usize, sites: &HashSet<usize>, loop_hdr: usize) -> bool {
        let mut seen = sites.clone();
        let mut stack = vec![from];
        while let Some(u) = stack.pop() {
            if self.succ[u].is_empty() {
                return false;
            }
            for &v in &self.succ[u] {
                if v == loop_hdr || self.enclosing_loop[v] != Some(loop_hdr) {
                    return false;
                }
                if seen.insert(v) {
                    stack.push(v);
                }
            }
        }
        true
    }

    fn sites_on_a_path(&self, from: usize, sites: &HashSet<usize>, loop_hdr: usize) -> usize {
        let mut best: HashMap<usize, usize> = HashMap::new();
        let mut seen = HashSet::from([from]);
        let mut stack = vec![(from, 0usize)];
        while let Some((u, next)) = stack.last_mut() {
            let u = *u;
            if let Some(&v) = self.succ[u].get(*next) {
                *next += 1;
                if v != loop_hdr && self.enclosing_loop[v] == Some(loop_hdr) && seen.insert(v) {
                    stack.push((v, 0));
                }
            } else {
                let below = self.succ[u]
                    .iter()
                    .filter_map(|v| best.get(v))
                    .max()
                    .copied()
                    .unwrap_or(0);
                best.insert(u, usize::from(sites.contains(&u)) + below);
                stack.pop();
            }
        }
        best.get(&from).copied().unwrap_or(0)
    }

    fn wanted(&self, lca: usize, sites: &[Site], loop_hdr: usize) -> bool {
        if self.enclosing_loop[lca] != Some(loop_hdr) {
            return false;
        }
        let blocks: HashSet<usize> = sites.iter().map(|s| s.block).collect();
        let gap = sites
            .iter()
            .map(|s| self.depth[s.block].saturating_sub(self.depth[lca]))
            .min()
            .unwrap_or(0);
        if self.anticipated(lca, &blocks, loop_hdr) {
            return gap <= MAX_GAP;
        }
        if sites.len() < MIN_SPECULATIVE_SITES || gap > MAX_SPECULATIVE_GAP {
            return false;
        }
        if sites.len() == 2 {
            return gap <= MAX_GAP;
        }
        let path = self.sites_on_a_path(lca, &blocks, loop_hdr);
        sites.len() > path || path >= MIN_CHAIN
    }

    fn clusters(&self, loop_hdr: usize, sites: Vec<Site>, out: &mut Vec<(usize, Vec<Site>)>) {
        let mut work = vec![sites];
        while let Some(part) = work.pop() {
            if part.len() < 2 {
                continue;
            }
            let lca = self.lca_of(&part);
            if self.enclosing_loop[lca] != Some(loop_hdr) {
                // Split by child of `lca` so we stay strictly inside `loop_hdr`.
                let mut children: BTreeMap<usize, Vec<Site>> = BTreeMap::new();
                for s in part {
                    let mut b = s.block;
                    while self.idom[b] != lca && self.idom[b] != b {
                        b = self.idom[b];
                    }
                    if b != s.block || self.idom[b] == lca {
                        children.entry(b).or_default().push(s);
                    }
                }
                work.extend(children.into_values());
                continue;
            }
            if part.iter().any(|s| s.block == lca) || self.wanted(lca, &part, loop_hdr) {
                out.push((lca, part));
                continue;
            }
            let mut children: BTreeMap<usize, Vec<Site>> = BTreeMap::new();
            for s in part {
                let mut b = s.block;
                while self.idom[b] != lca && self.idom[b] != b {
                    b = self.idom[b];
                }
                children.entry(b).or_default().push(s);
            }
            work.extend(children.into_values());
        }
    }
}

fn is_pure_op(op: u32) -> bool {
    matches!(
        op,
        x if x == Op::AccessChain as u32
            || x == Op::InBoundsAccessChain as u32
            || x == Op::CopyObject as u32
            || x == Op::CompositeExtract as u32
            || x == Op::CompositeConstruct as u32
            || x == Op::VectorShuffle as u32
            || x == Op::IAdd as u32
            || x == Op::ISub as u32
            || x == Op::IMul as u32
            || x == Op::ShiftLeftLogical as u32
            || x == Op::ShiftRightLogical as u32
            || x == Op::ShiftRightArithmetic as u32
            || x == Op::BitwiseAnd as u32
            || x == Op::BitwiseOr as u32
            || x == Op::BitwiseXor as u32
            || x == Op::BitFieldUExtract as u32
            || x == Op::BitFieldSExtract as u32
            || x == Op::BitFieldInsert as u32
            || x == Op::Bitcast as u32
            || x == Op::UConvert as u32
            || x == Op::SConvert as u32
            || x == Op::Select as u32
            || x == Op::IEqual as u32
            || x == Op::INotEqual as u32
            || x == Op::ULessThan as u32
            || x == Op::ULessThanEqual as u32
            || x == Op::UGreaterThan as u32
            || x == Op::UGreaterThanEqual as u32
            || x == Op::LogicalAnd as u32
            || x == Op::LogicalOr as u32
            || x == Op::LogicalNot as u32
    )
}

fn run(spirv: &[u8], roles: &Roles) -> Option<(Vec<u8>, usize)> {
    let mut words: Vec<u32> = spirv
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words.len() < 5 {
        return None;
    }
    let spans = parse_spans(&words)?;
    let main = spans
        .iter()
        .find(|s| s.op == Op::EntryPoint as u32)
        .and_then(|s| words.get(s.start + 2).copied())?;
    let first = spans
        .iter()
        .position(|s| s.op == Op::Function as u32 && words.get(s.start + 2) == Some(&main))?;
    let end = first + spans[first..].iter().position(|s| s.op == Op::FunctionEnd as u32)?;

    // Global metadata: storage classes, NonWritable vars/struct members, wide ints.
    let mut ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut non_writable: HashSet<u32> = HashSet::new();
    let mut non_writable_members: HashSet<(u32, u32)> = HashSet::new();
    let mut var_ty: HashMap<u32, u32> = HashMap::new();
    let mut var_class: HashMap<u32, u32> = HashMap::new();
    let mut int_const: HashMap<u32, u32> = HashMap::new();
    let mut wide: HashSet<u32> = HashSet::new();
    for s in &spans[..first] {
        let ops = &words[s.start + 1..s.start + s.words];
        if s.op == Op::TypePointer as u32 && ops.len() >= 3 {
            ptr_pointee.insert(ops[0], ops[2]);
        } else if s.op == Op::TypeInt as u32 && ops.len() >= 2 && ops[1] > 32 {
            wide.insert(ops[0]);
        } else if s.op == Op::Constant as u32 && ops.len() == 3 {
            int_const.insert(ops[1], ops[2]);
        } else if s.op == Op::Decorate as u32 && ops.len() >= 2 && ops[1] == DEC_NON_WRITABLE {
            non_writable.insert(ops[0]);
        } else if s.op == Op::MemberDecorate as u32
            && ops.len() >= 3
            && ops[2] == DEC_NON_WRITABLE
        {
            non_writable_members.insert((ops[0], ops[1]));
        } else if s.op == Op::Variable as u32 && ops.len() >= 3 {
            var_ty.insert(ops[1], ops[0]);
            var_class.insert(ops[1], ops[2]);
        }
    }

    // Build basic blocks for the entry function.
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
    let n = blocks.len();
    if n == 0 {
        return None;
    }

    // Index defs, block membership, Function vars, and loop merges.
    let mut def_span: HashMap<u32, usize> = HashMap::new();
    let mut def_block: HashMap<u32, usize> = HashMap::new();
    let mut ptr_root: HashMap<u32, u32> = HashMap::new();
    let mut ptr_nw: HashSet<u32> = HashSet::new();
    let mut block_stores: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut loop_headers: Vec<(usize, usize)> = Vec::new();
    let mut succ = vec![Vec::new(); n];

    for (b, &(from, to)) in blocks.iter().enumerate() {
        if from >= to {
            return None;
        }
        for (i, s) in spans.iter().enumerate().take(to).skip(from) {
            let ops = &words[s.start + 1..s.start + s.words];
            if s.op == Op::Variable as u32 && ops.len() >= 3 {
                var_ty.insert(ops[1], ops[0]);
                var_class.insert(ops[1], ops[2]);
                ptr_root.insert(ops[1], ops[1]);
                if non_writable.contains(&ops[1]) {
                    ptr_nw.insert(ops[1]);
                }
            }
            if let Some(Some(at)) = defined_id_index(s.op as u16)
                && at < ops.len()
            {
                def_span.insert(ops[at], i);
                def_block.insert(ops[at], b);
            }
            if (s.op == Op::AccessChain as u32 || s.op == Op::InBoundsAccessChain as u32)
                && ops.len() >= 3
            {
                let base = ptr_root.get(&ops[2]).copied().unwrap_or(ops[2]);
                ptr_root.insert(ops[1], base);
                let is_nw = ptr_nw.contains(&ops[2])
                    || non_writable.contains(&base)
                    || (ops.len() >= 4
                        && ops[2] == base
                        && var_ty
                            .get(&base)
                            .and_then(|pt| ptr_pointee.get(pt))
                            .zip(int_const.get(&ops[3]))
                            .is_some_and(|(&st, &m)| non_writable_members.contains(&(st, m))));
                if is_nw {
                    ptr_nw.insert(ops[1]);
                }
            } else if s.op == Op::CopyObject as u32 && ops.len() >= 3 {
                if let Some(&base) = ptr_root.get(&ops[2]) {
                    ptr_root.insert(ops[1], base);
                }
                if ptr_nw.contains(&ops[2]) {
                    ptr_nw.insert(ops[1]);
                }
            }
            if s.op == Op::Store as u32 && ops.len() >= 2 {
                let root = ptr_root.get(&ops[0]).copied().unwrap_or(ops[0]);
                block_stores[b].insert(root);
            }
            if s.op == Op::LoopMerge as u32
                && let Some(&merge) = ops.first().and_then(|l| labels.get(l))
            {
                loop_headers.push((b, merge));
            }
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

    if loop_headers.is_empty() {
        return None;
    }

    // Reachability and dominators.
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succ[u] {
            if !std::mem::replace(&mut reachable[v], true) {
                stack.push(v);
            }
        }
    }
    let mut preds = vec![Vec::new(); n];
    for (u, s) in succ.iter().enumerate() {
        if reachable[u] {
            for &v in s {
                preds[v].push(u);
            }
        }
    }
    let (_, idom) = dominators_with_idom(&reachable, &preds);
    let mut depth = vec![NOT_FOUND; n];
    depth[0] = 0;
    for b in (0..n).filter(|&b| reachable[b]) {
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

    // Compute natural loop bodies (excluding merge blocks) and innermost enclosing loop per block.
    let mut loop_blocks: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut loop_stores: HashMap<usize, HashSet<u32>> = HashMap::new();
    for &(hdr, merge) in &loop_headers {
        if !reachable[hdr] {
            continue;
        }
        let mut body_set = HashSet::from([hdr]);
        let mut stored = block_stores[hdr].clone();
        let mut st = Vec::new();
        for &s in &succ[hdr] {
            if s != merge && s != hdr && reachable[s] && body_set.insert(s) {
                st.push(s);
            }
        }
        while let Some(u) = st.pop() {
            stored.extend(block_stores[u].iter().copied());
            for &s in &succ[u] {
                if s != merge && s != hdr && reachable[s] && body_set.insert(s) {
                    st.push(s);
                }
            }
        }
        loop_blocks.insert(hdr, body_set);
        loop_stores.insert(hdr, stored);
    }

    // Sort loops from largest to smallest so smaller (inner) loops overwrite `enclosing_loop`.
    let mut loop_order: Vec<(usize, usize)> = loop_blocks
        .iter()
        .map(|(&h, set)| (set.len(), h))
        .collect();
    loop_order.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut enclosing_loop: Vec<Option<usize>> = vec![None; n];
    for &(_, hdr) in &loop_order {
        for &b in &loop_blocks[&hdr] {
            enclosing_loop[b] = Some(hdr);
        }
    }

    let cfg = Cfg { succ, idom, depth, enclosing_loop };

    // Collect in-loop speculable call sites per loop header.
    let mut calls_by_loop: BTreeMap<usize, Vec<Site>> = BTreeMap::new();
    for (b, &(from, to)) in blocks.iter().enumerate() {
        if !reachable[b] {
            continue;
        }
        let Some(hdr) = cfg.enclosing_loop[b] else {
            continue;
        };
        for (at, s) in spans.iter().enumerate().take(to).skip(from) {
            if s.op != Op::FunctionCall as u32 || s.words < 4 {
                continue;
            }
            let ops = &words[s.start + 1..s.start + s.words];
            if roles.speculable.contains(&ops[2]) {
                calls_by_loop.entry(hdr).or_default().push(Site {
                    block: b,
                    at,
                    result: ops[1],
                });
            }
        }
    }
    if calls_by_loop.is_empty() {
        return None;
    }

    // Structural canonicalizer for a given loop (treats NonWritable StorageBuffer, Uniform,
    // PushConstant, and never-stored Function variable loads as pure).
    let is_invariant_load = |ops: &[u32], hdr: usize| -> bool {
        if ops.len() < 3 {
            return false;
        }
        // Only plain or Aligned (bit 0x2) loads — never Volatile/Atomic/Coherent.
        if !(ops.len() == 3 || (ops.len() == 5 && ops[3] == 2)) {
            return false;
        }
        let ptr_id = ops[2];
        let root = ptr_root.get(&ptr_id).copied().unwrap_or(ptr_id);
        match var_class.get(&root).copied() {
            Some(STORAGE_UNIFORM | STORAGE_PUSH_CONSTANT) => true,
            Some(STORAGE_STORAGE_BUFFER) => ptr_nw.contains(&ptr_id),
            Some(STORAGE_FUNCTION) => {
                !loop_stores.get(&hdr).is_some_and(|s| s.contains(&root))
            }
            _ => false,
        }
    };

    let mut moved: BTreeMap<usize, Vec<Vec<u32>>> = BTreeMap::new();
    let mut dead: HashSet<usize> = HashSet::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut next_id = words[3];
    let mut saved = 0usize;

    for (hdr, sites) in calls_by_loop {
        if sites.len() < 2 {
            continue;
        }
        let body_set = &loop_blocks[&hdr];
        let mut intern: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut memo: HashMap<u32, u32> = HashMap::new();

        #[allow(clippy::too_many_arguments)] fn class_of(
            id: u32,
            hdr: usize,
            spans: &[Span],
            words: &[u32],
            def_span: &HashMap<u32, usize>,
            def_block: &HashMap<u32, usize>,
            body_set: &HashSet<usize>,
            is_invariant_load: &impl Fn(&[u32], usize) -> bool,
            intern: &mut HashMap<Vec<u32>, u32>,
            memo: &mut HashMap<u32, u32>,
            visiting: &mut HashSet<u32>,
        ) -> u32 {
            if let Some(&c) = memo.get(&id) {
                return c;
            }
            let key = match (def_span.get(&id), def_block.get(&id)) {
                (Some(&si), Some(&b)) if body_set.contains(&b) && visiting.insert(id) => {
                    let s = spans[si];
                    let ops = &words[s.start + 1..s.start + s.words];
                    let can_canon = (s.op == Op::Load as u32 && is_invariant_load(ops, hdr))
                        || (s.op == Op::CopyObject as u32 && ops.len() == 3)
                        || is_pure_op(s.op);
                    let k = if can_canon && s.op == Op::CopyObject as u32 {
                        let c = class_of(
                            ops[2], hdr, spans, words, def_span, def_block, body_set,
                            is_invariant_load, intern, memo, visiting,
                        );
                        visiting.remove(&id);
                        memo.insert(id, c);
                        return c;
                    } else if can_canon {
                        let mut k = vec![1, s.op, ops[0]];
                        for (at, &w) in ops.iter().enumerate().skip(2) {
                            let is_id = match s.op {
                                x if x == Op::CompositeExtract as u32 => at == 2,
                                x if x == Op::VectorShuffle as u32 => at == 2 || at == 3,
                                x if x == Op::Load as u32 => at == 2,
                                _ => true,
                            };
                            if is_id {
                                k.push(class_of(
                                    w, hdr, spans, words, def_span, def_block, body_set,
                                    is_invariant_load, intern, memo, visiting,
                                ));
                            } else {
                                k.extend([u32::MAX, w]);
                            }
                        }
                        k
                    } else {
                        vec![0, id]
                    };
                    visiting.remove(&id);
                    k
                }
                _ => vec![0, id],
            };
            let next = intern.len() as u32 + 1;
            let c = *intern.entry(key).or_insert(next);
            memo.insert(id, c);
            c
        }

        let mut groups: BTreeMap<Vec<u32>, Vec<Site>> = BTreeMap::new();
        for site in sites {
            let s = spans[site.at];
            let ops = &words[s.start + 1..s.start + s.words];
            let mut key = vec![ops[0], ops[2]];
            let mut visiting = HashSet::new();
            for &arg in &ops[3..] {
                key.push(class_of(
                    arg,
                    hdr,
                    &spans,
                    &words,
                    &def_span,
                    &def_block,
                    body_set,
                    &is_invariant_load,
                    &mut intern,
                    &mut memo,
                    &mut visiting,
                ));
            }
            groups.entry(key).or_default().push(site);
        }

        // Helper: clone a small pure/invariant-load chain needed to materialize `arg` at `lca`.
        #[allow(clippy::too_many_arguments)] fn clone_arg(
            id: u32,
            hdr: usize,
            lca: usize,
            spans: &[Span],
            words: &[u32],
            cfg: &Cfg,
            def_span: &HashMap<u32, usize>,
            def_block: &HashMap<u32, usize>,
            is_invariant_load: &impl Fn(&[u32], usize) -> bool,
            next_id: &mut u32,
            remapped: &mut HashMap<u32, u32>,
            emitted: &mut Vec<Vec<u32>>,
            visiting: &mut HashSet<u32>,
        ) -> Option<u32> {
            if let Some(&r) = remapped.get(&id) {
                return Some(r);
            }
            let db = def_block.get(&id).copied().unwrap_or(NOT_FOUND);
            if dominates(&cfg.idom, db, lca) {
                return Some(id);
            }
            if emitted.len() >= MAX_CLONE_OPS || !visiting.insert(id) {
                return None;
            }
            let &si = def_span.get(&id)?;
            let s = spans[si];
            let ops = &words[s.start + 1..s.start + s.words];
            let allowed = (s.op == Op::Load as u32 && is_invariant_load(ops, hdr))
                || (s.op == Op::CopyObject as u32 && ops.len() == 3)
                || is_pure_op(s.op);
            if !allowed {
                visiting.remove(&id);
                return None;
            }
            if s.op == Op::CopyObject as u32 {
                let r = clone_arg(
                    ops[2], hdr, lca, spans, words, cfg, def_span, def_block,
                    is_invariant_load, next_id, remapped, emitted, visiting,
                );
                visiting.remove(&id);
                if let Some(val) = r {
                    remapped.insert(id, val);
                }
                return r;
            }
            let mut new_ops = ops.to_vec();
            for (at, w) in new_ops.iter_mut().enumerate().skip(2) {
                let is_id = match s.op {
                    x if x == Op::CompositeExtract as u32 => at == 2,
                    x if x == Op::VectorShuffle as u32 => at == 2 || at == 3,
                    x if x == Op::Load as u32 => at == 2,
                    _ => true,
                };
                if is_id {
                    let Some(r) = clone_arg(
                        *w, hdr, lca, spans, words, cfg, def_span, def_block,
                        is_invariant_load, next_id, remapped, emitted, visiting,
                    ) else {
                        visiting.remove(&id);
                        return None;
                    };
                    *w = r;
                }
            }
            visiting.remove(&id);
            let nid = *next_id;
            *next_id += 1;
            new_ops[1] = nid;
            let mut raw = Vec::with_capacity(new_ops.len() + 1);
            raw.push(((new_ops.len() as u32 + 1) << 16) | s.op);
            raw.extend_from_slice(&new_ops);
            emitted.push(raw);
            remapped.insert(id, nid);
            Some(nid)
        }

        for (_, g_sites) in groups {
            let mut clusters = Vec::new();
            cfg.clusters(hdr, g_sites, &mut clusters);
            for (lca, part) in clusters {
                if dead.contains(&part[0].at) {
                    continue;
                }
                let keep = part.iter().find(|s| s.block == lca).copied();
                let kept = match keep {
                    Some(s) => s,
                    None => {
                        let rep = part[0];
                        let s = spans[rep.at];
                        let ops = &words[s.start + 1..s.start + s.words];
                        let mut remapped = HashMap::new();
                        let mut emitted = Vec::new();
                        let mut new_call_ops = ops.to_vec();
                        let saved_next = next_id;
                        let mut ok = true;
                        for arg in &mut new_call_ops[3..] {
                            let mut visiting = HashSet::new();
                            if let Some(r) = clone_arg(
                                *arg,
                                hdr,
                                lca,
                                &spans,
                                &words,
                                &cfg,
                                &def_span,
                                &def_block,
                                &is_invariant_load,
                                &mut next_id,
                                &mut remapped,
                                &mut emitted,
                                &mut visiting,
                            ) {
                                *arg = r;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            next_id = saved_next;
                            continue;
                        }
                        let mut call_raw = Vec::with_capacity(new_call_ops.len() + 1);
                        call_raw.push(((new_call_ops.len() as u32 + 1) << 16) | s.op);
                        call_raw.extend_from_slice(&new_call_ops);
                        emitted.push(call_raw);

                        let (from, to) = blocks[lca];
                        let merge = to - from >= 2
                            && matches!(
                                spans[to - 2].op,
                                x if x == Op::SelectionMerge as u32 || x == Op::LoopMerge as u32
                            );
                        let insert_at = if merge { to - 2 } else { to - 1 };
                        moved.entry(insert_at).or_default().extend(emitted);
                        dead.insert(rep.at);
                        rep
                    }
                };
                for s in part.iter().filter(|s| s.at != kept.at) {
                    dead.insert(s.at);
                    alias.insert(s.result, kept.result);
                    saved += 1;
                }
            }
        }
    }

    if alias.is_empty() {
        return None;
    }

    // Ensure every instruction in the entry function can have its value uses rewritten cleanly.
    for s in &spans[first..=end] {
        let mut ops = words[s.start + 1..s.start + s.words].to_vec();
        if s.op != Op::Switch as u32
            && !victory_spirv::opt::rewrite_uses(s.op as u16, &mut ops, |id| id)
        {
            return None;
        }
    }

    let mut out = words[..5].to_vec();
    out[3] = next_id;
    for (i, s) in spans.iter().enumerate() {
        if let Some(insts) = moved.get(&i) {
            for raw in insts {
                out.extend_from_slice(raw);
            }
        }
        let annotation = matches!(
            s.op,
            x if x == Op::Name as u32 || x == Op::Decorate as u32 || x == Op::DecorateId as u32
        );
        if dead.contains(&i) || (annotation && s.words > 1 && alias.contains_key(&words[s.start + 1]))
        {
            continue;
        }
        if i > first && i < end {
            rewrite_value_uses(s.op as u16, &mut words[s.start + 1..s.start + s.words], |id| {
                alias.get(&id).copied().unwrap_or(id)
            });
        }
        out.extend_from_slice(&words[s.start..s.start + s.words]);
    }
    Some((out.into_iter().flat_map(u32::to_le_bytes).collect(), saved))
}
