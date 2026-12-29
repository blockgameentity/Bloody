//! `VICTORY_GUARD_RANGE_COALESCE=1` (default off; keyed in both shader caches):
//! bit-exact pointer-guard range coalescing, redundant check elimination, and same-nest
//! guarded address/offset sharing.
//!
//! Targets surviving pointer-guard bloat after `guard_coalesce`, `known_range`,
//! `bounds_unswitch`, `zero_redirect`, `lca_hoist`, and `guard_row_share`:
//! 1. **Non-negative `SMax(x, 0)` folding**: removes `SMax(x, 0)` whenever `x` is provably in
//!    `[0, i32::MAX]`.
//! 2. **Guarded address & offset sharing** ([`super::guard_range_share`]): extends
//!    `guard_row_share` with `UMin`/`SMax`/`ULE` non-wrap proofs and same-loop-nest
//!    `(ok, base + u64(off + k))` sharing (`p1 = p0 + (k - k0)`).
//! 3. **Dominator-tree range-implication elimination** ([`super::guard_range_facts`]): strictly
//!    O(N) DFS with scoped undo stack tracking `x >= k`, `x <= k`, `x < lim`, and
//!    `x < SMax(y - w, 0)` across true/false edges of single-predecessor conditionals, plus
//!    `OpLogicalAnd`/`OpLogicalOr` bound-implication folding.
//! 4. **Same-block `OpUMulExtended` CSE**: deduplicates exact commutative `(ty, min(a, b), max(a, b))`
//!    products within the same basic block (zero cross-block live-range stretch).
//!
//! Pure SPIR-V 1.4: portable across RTX 4090, Pascal, and Steam Deck.

use std::collections::HashMap;

use victory_spirv::ops::Op;

use super::cfg_dom::Intervals;
use super::guard_range_facts::{ModView, ScopedFacts, Undo};
use super::guard_spv::{
    FnCfg, GLSL_SMAX, Inst, ModMeta, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_COPY_OBJECT,
    OP_EXT_INST, OP_FUNCTION, OP_LABEL, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_UGT_EQ, OP_ULE, OP_ULT,
    build_cfg, def_id, encode, find_functions, ops_of, rewrite_values, scan_meta, to_bytes,
    to_words,
};
use super::hoist_gate::loop_nests;

const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UMUL_EXTENDED: u32 = Op::UMulExtended as u32;

/// Statistics returned by [`run_with_stats`] for testing and static measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) smax_folded: usize,
    pub(super) addr_shared: usize,
    pub(super) dom_eliminated: usize,
    pub(super) logic_simplified: usize,
    pub(super) umul_cse: usize,
}

impl Stats {
    pub(super) fn total(self) -> usize {
        self.smax_folded + self.addr_shared + self.dom_eliminated + self.logic_simplified + self.umul_cse
    }
}

/// Whether `VICTORY_GUARD_RANGE_COALESCE` is enabled (default on; `=0|off|false` disables).
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_GUARD_RANGE_COALESCE").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    })
}

/// Applies [`run`] in place when `VICTORY_GUARD_RANGE_COALESCE=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs the pass on raw SPIR-V bytes; returns `None` if nothing changed.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

/// Builds reachable predecessor lists and per-block loop nests from a [`FnCfg`].
pub(super) fn preds_and_nests(w: &[u32], insts: &[Inst], cfg: &FnCfg) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = cfg.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for (u, succs) in cfg.succs.iter().enumerate() {
        if !cfg.reachable[u] {
            continue;
        }
        for &v in succs {
            if cfg.reachable[v] {
                preds[v].push(u);
            }
        }
    }
    let (iv, _, idom) = Intervals::build(&cfg.reachable, &preds);
    let views: Vec<(u32, _)> = cfg
        .blocks
        .iter()
        .map(|&(lbl, bs, be)| (lbl, insts[bs + 1..be].iter().map(|i| &w[i.at..i.at + i.len])))
        .collect();
    let nests = loop_nests(&views, &iv, &idom);
    (preds, nests)
}

/// Runs the pass and returns `(new_bytes, stats)` when anything changed.
pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_with_stats_mode(bytes, super::spirv_v7_common_blood::enabled())
}

fn run_with_stats_mode(bytes: &[u8], use_blood: bool) -> Option<(Vec<u8>, Stats)> {
    let mut cur = bytes.to_vec();
    let mut stats = Stats::default();

    let run_round = |input: &[u8], stats: &mut Stats| -> Option<Vec<u8>> {
        let (next, n) = if use_blood {
            super::guard_range_coalesce_blood::dom_range_and_fold_blood(input)?
        } else {
            dom_range_and_fold(input)?
        };
        stats.smax_folded += n.smax_folded;
        stats.dom_eliminated += n.dom_eliminated;
        stats.logic_simplified += n.logic_simplified;
        stats.umul_cse += n.umul_cse;
        Some(super::const_branches::fold(&next).unwrap_or(next))
    };

    if let Some(next) = run_round(&cur, &mut stats) {
        cur = next;
    }
    if let Some((next, n)) = super::guard_range_share::share_guarded_addresses(&cur) {
        cur = next;
        stats.addr_shared += n;
        if let Some(next2) = run_round(&cur, &mut stats) {
            cur = next2;
        }
    }
    if stats.total() == 0 {
        return None;
    }
    if let Some(pruned) = super::guard_coalesce::pure_dce(&cur) {
        cur = pruned;
    }
    Some((cur, stats))
}

fn dom_range_and_fold(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.u32_ty == 0 {
        return None;
    }
    let fns = find_functions(&insts);
    let mut defs: HashMap<u32, Inst> = HashMap::new();
    for &i in &insts[..meta.first_fn_inst] {
        if matches!(i.op, OP_CONSTANT | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE) {
            defs.insert(w[i.at + 2], i);
        }
    }
    for &i in &insts[meta.first_fn_inst..] {
        if let Some(id) = def_id(&w, i) {
            defs.insert(id, i);
        }
    }
    let mut known_true_id = insts[..meta.first_fn_inst]
        .iter()
        .find(|i| i.op == OP_CONSTANT_TRUE)
        .map(|i| w[i.at + 2]);
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut ensure_true = |meta: &ModMeta, bound: &mut u32, new_consts: &mut Vec<Vec<u32>>| -> u32 {
        if let Some(id) = known_true_id {
            return id;
        }
        let id = *bound;
        *bound += 1;
        new_consts.push(encode(OP_CONSTANT_TRUE, &[meta.bool_ty, id]));
        known_true_id = Some(id);
        id
    };

    let mut view = ModView { w: &w, meta: &meta, defs, alias: HashMap::new() };
    let mut repl: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut stats = Stats::default();

    for &(fs, fe) in &fns {
        let Some(cfg) = build_cfg(&w, &insts, fs, fe) else { continue };
        let (preds, nests) = preds_and_nests(&w, &insts, &cfg);
        let mut facts = ScopedFacts::default();
        let mut umul_seen: HashMap<(u32, u32, u32), Vec<(usize, u32)>> = HashMap::new();
        let mut stack: Vec<(usize, Option<Undo>)> = vec![(0, None)];
        while let Some((bi, exit_undo)) = stack.pop() {
            if let Some(undo) = exit_undo {
                for key in undo.umul.iter().rev() {
                    if let Some(v) = umul_seen.get_mut(key) {
                        v.pop();
                    }
                }
                facts.restore(undo);
                continue;
            }
            let mut undo = Undo::default();
            if preds[bi].len() == 1 {
                let p = preds[bi][0];
                let (_, ps, pe) = cfg.blocks[p];
                if pe > ps && insts[pe - 1].op == OP_BRANCH_CONDITIONAL {
                    let bo = ops_of(&w, insts[pe - 1]);
                    if bo.len() >= 3 && bo[1] != bo[2] {
                        if bo[1] == cfg.blocks[bi].0 {
                            view.record_fact(bo[0], true, &mut facts, &mut undo, 0);
                        } else if bo[2] == cfg.blocks[bi].0 {
                            view.record_fact(bo[0], false, &mut facts, &mut undo, 0);
                        }
                    }
                }
            }
            let (_, bs, be) = cfg.blocks[bi];
            #[allow(clippy::needless_range_loop)] for at in bs + 1..be {
                let ins = insts[at];
                let o = ops_of(&w, ins);
                let Some(res) = def_id(&w, ins) else { continue };
                if view.meta.decorated.contains(&res) {
                    continue;
                }
                match (ins.op, o) {
                    (OP_EXT_INST, &[ty, id, set, GLSL_SMAX, a, b]) if set == view.meta.glsl_id => {
                        let inner = if view.c32(b) == Some(0) {
                            Some(a)
                        } else if view.c32(a) == Some(0) {
                            Some(b)
                        } else {
                            None
                        };
                        if let Some(x) = inner.filter(|&x| view.is_nonneg(x, 0)) {
                            let rx = view.resolve(x);
                            view.alias.insert(id, rx);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, rx]));
                            stats.smax_folded += 1;
                        }
                    }
                    (op @ (OP_ULE | OP_ULT | OP_UGT_EQ | OP_UGT), &[ty, id, a, b])
                        if view.def(a).is_some_and(|d| view.is_u32_or_i32(d.1[0]))
                            && view.is_proved_true(op, a, b, &facts) =>
                    {
                        let tid = ensure_true(&meta, &mut bound, &mut new_consts);
                        view.alias.insert(id, tid);
                        repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, tid]));
                        stats.dom_eliminated += 1;
                    }
                    (OP_LOGICAL_AND, &[ty, id, a, b]) => {
                        let (ra, rb) = (view.resolve(a), view.resolve(b));
                        let pick = if facts.known_true.contains(&ra) || view.implies(rb, ra, 0) {
                            Some(rb)
                        } else if facts.known_true.contains(&rb) || view.implies(ra, rb, 0) {
                            Some(ra)
                        } else {
                            None
                        };
                        if let Some(to) = pick {
                            view.alias.insert(id, to);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, to]));
                            stats.logic_simplified += 1;
                        }
                    }
                    (OP_LOGICAL_OR, &[ty, id, a, b]) => {
                        let (ra, rb) = (view.resolve(a), view.resolve(b));
                        let pick = if facts.known_false.contains(&ra) || view.implies(ra, rb, 0) {
                            Some(rb)
                        } else if facts.known_false.contains(&rb) || view.implies(rb, ra, 0) {
                            Some(ra)
                        } else {
                            None
                        };
                        if let Some(to) = pick {
                            view.alias.insert(id, to);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, to]));
                            stats.logic_simplified += 1;
                        }
                    }
                    (OP_UMUL_EXTENDED, &[ty, id, a, b]) => {
                        let (ra, rb) = (view.resolve(a), view.resolve(b));
                        let key = (ty, ra.min(rb), ra.max(rb));
                        if let Some(&(_, prev)) = umul_seen
                            .get(&key)
                            .and_then(|v| v.iter().rev().find(|&&(pb, _)| pb == bi && nests[pb] == nests[bi]))
                        {
                            view.alias.insert(id, prev);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[ty, id, prev]));
                            stats.umul_cse += 1;
                        } else {
                            umul_seen.entry(key).or_default().push((bi, id));
                            undo.umul.push(key);
                        }
                    }
                    _ => {}
                }
            }
            stack.push((bi, Some(undo)));
            for &ch in &cfg.children[bi] {
                stack.push((ch, None));
            }
        }
    }

    if stats.total() == 0 {
        return None;
    }
    let first = insts[meta.first_fn_inst].at;
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..first]);
    for c in &new_consts {
        out.extend_from_slice(c);
    }
    out[3] = bound;
    let alias = view.alias;
    for (at, &ins) in insts.iter().enumerate().skip(meta.first_fn_inst) {
        if let Some(new) = repl.get(&at) {
            out.extend_from_slice(new);
        } else {
            out.extend_from_slice(&w[ins.at..ins.at + ins.len]);
        }
    }
    let (_, new_insts) = to_words(&to_bytes(&out))?;
    let mut in_fn = false;
    for ins in new_insts {
        if ins.op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if !in_fn || ins.op == OP_LABEL {
            continue;
        }
        rewrite_values(ins.op, &mut out[ins.at + 1..ins.at + ins.len], |mut id| {
            let mut steps = 0;
            while let Some(&n) = alias.get(&id) {
                if n == id || steps >= 1024 {
                    break;
                }
                id = n;
                steps += 1;
            }
            id
        })
        .then_some(())?;
    }
    Some((to_bytes(&out), stats))
}

#[cfg(test)]
#[path = "tests_guard_range_coalesce.rs"]
mod tests;
