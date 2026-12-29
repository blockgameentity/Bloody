//! `VICTORY_PTR_GUARD_HOIST=1` (default off; keyed in both shader caches):
//! pressure-gated pointer-guard & 64-bit address dominance/loop-hoist pass.
//!
//! Targets redundant guard checks and address arithmetic surviving `lca_hoist`,
//! `lca_load_hoist`, `guard_row_share`, and `guard_range_coalesce`:
//! 1. **Same-nest non-load address & guard merge**: merges pure guard/address
//!    duplicates within a single loop nest, allowing 64-bit `base + const` /
//!    `base & mask` when at least one copy does NOT solely feed a single
//!    `OpConvertUToPtr -> OpLoad`.
//! 2. **Cross-nest / sub-nest LCA hoist**: merges identical pure pointer-guard
//!    and address expressions across sequential inner loops (clustering
//!    same-nest copies first before considering an outer LCA).
//! 3. **Hot-loop invariant guard hoist**: hoists pure loop-invariant
//!    guard/bounds checks dominating a loop's continue/latch block into the
//!    loop's unique single-entry preheader.
//!
//! Every hoist/merge must be admitted by [`Gate`] locked to the function's
//! initial peak live dwords. Pure SPIR-V 1.4.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::cfg_dom::Intervals;
use super::guard_spv::{
    Inst, OP_LABEL, find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};
use super::hoist_gate::{Gate, loop_nests};
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};
use super::ptr_guard_hoist_cfg::{
    Block, Globals, build_dominators, find_loops, find_single_load_addrs, insert_pos, inst_def_id,
    is_licm_guard_op, is_ptr_guard_op, lca, resolve, scan_globals, views,
};

const MAX_ROUNDS: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) same_nest_elim: usize,
    pub(super) cross_nest_elim: usize,
    pub(super) loop_hoisted: usize,
    pub(super) rounds: usize,
}

impl Stats {
    pub(super) fn total(self) -> usize {
        self.same_nest_elim + self.cross_nest_elim + self.loop_hoisted
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ExprKey {
    op: u32,
    ty: u32,
    dec: u8,
    args: Vec<u32>,
}

/// Default ON; `VICTORY_PTR_GUARD_HOIST=0|off|false` disables.
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_PTR_GUARD_HOIST").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    })
}

/// Applies [`run`] in place when `VICTORY_PTR_GUARD_HOIST=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs pressure-gated pointer-guard dominance & loop hoisting on raw SPIR-V.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    if super::spirv_v7_common_blood::enabled() {
        return super::ptr_guard_hoist_blood::run_with_stats(bytes);
    }
    run_with_stats_rust(bytes)
}

pub(super) fn run_with_stats_rust(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let globals = scan_globals(&w, &insts)?;
    let mut total = Stats::default();
    let mut deleted: HashSet<u32> = HashSet::new();
    let mut blobs: Vec<(usize, usize, Vec<u32>)> = Vec::with_capacity(fns.len());
    for &(fs, fe) in &fns {
        if let Some((words, st)) = optimize_fn(&w, &insts, fs, fe, &globals, &mut deleted) {
            total.same_nest_elim += st.same_nest_elim;
            total.cross_nest_elim += st.cross_nest_elim;
            total.loop_hoisted += st.loop_hoisted;
            total.rounds = total.rounds.max(st.rounds);
            blobs.push((fs, fe, words));
        }
    }
    if total.total() == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    let (mut bi, mut i) = (0usize, 0usize);
    while i < insts.len() {
        if bi < blobs.len() && i == blobs[bi].0 {
            out.extend_from_slice(&blobs[bi].2);
            i = blobs[bi].1 + 1;
            bi += 1;
            continue;
        }
        let inst = insts[i];
        if is_id_annotation(inst.op)
            && ops_of(&w, inst).first().is_some_and(|t| deleted.contains(t))
        {
            i += 1;
            continue;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        i += 1;
    }
    let mut res = to_bytes(&out);
    if let Some(dced) = super::guard_coalesce::pure_dce(&res) {
        res = dced;
    }
    Some((res, total))
}

struct RoundCtx<'a> {
    blocks: &'a [Block],
    iv: &'a Intervals,
    idom: &'a [usize],
    nests: &'a [Vec<usize>],
    globals: &'a Globals,
    single_load: &'a HashSet<u32>,
    gate: Gate,
    def_blk: &'a mut HashMap<u32, usize>,
    remove: HashSet<(usize, usize)>,
    insert: HashMap<usize, Vec<Vec<u32>>>,
    hoisted_ids: HashSet<u32>,
    round_alias: HashMap<u32, u32>,
    deleted: &'a mut HashSet<u32>,
}

impl RoundCtx<'_> {
    fn try_merge(
        &mut self,
        key: &ExprKey,
        list: &[(usize, usize, u32)],
        cross_nest: bool,
    ) -> (usize, Option<(usize, usize, u32)>) {
        if list.len() < 2 || list.iter().any(|&(b, ii, _)| self.remove.contains(&(b, ii))) {
            return (0, None);
        }
        let cur = list[1..]
            .iter()
            .fold(list[0].0, |a, &(b, _, _)| lca(self.idom, self.iv, a, b));
        if self.idom[cur] == usize::MAX
            || (!cross_nest && list.iter().any(|&(b, _, _)| self.nests[b] != self.nests[cur]))
        {
            return (0, None);
        }
        let operands_ok = key.args.iter().enumerate().all(|(p, &arg)| {
            is_literal_tail(key.op, p)
                || (!self.hoisted_ids.contains(&arg)
                    && self
                        .def_blk
                        .get(&arg)
                        .is_none_or(|&d| d == cur || self.iv.contains(d, cur)))
        });
        if !operands_ok {
            return (0, None);
        }
        let chosen = list
            .iter()
            .enumerate()
            .filter(|(_, (b, _, _))| *b == cur)
            .min_by_key(|(_, (_, ii, _))| *ii)
            .map(|(k, _)| k)
            .unwrap_or(0);
        let (cb, ci, cid) = list[chosen];
        if cb == cur {
            let def_after = key.args.iter().enumerate().any(|(p, &arg)| {
                !is_literal_tail(key.op, p)
                    && self.blocks[cur].insts[ci + 1..]
                        .iter()
                        .any(|w| inst_def_id(w) == Some(arg))
            });
            if def_after {
                return (0, None);
            }
        } else if self.globals.widths.cheap_address(key.op, key.ty, &key.args)
            && list.iter().all(|&(_, _, id)| self.single_load.contains(&id))
        {
            return (0, None);
        }
        if !self.gate.admit(cur, (cb == cur).then_some(cid), list, &key.args) {
            return (0, None);
        }
        if cb != cur {
            self.remove.insert((cb, ci));
            self.insert
                .entry(cur)
                .or_default()
                .push(self.blocks[cb].insts[ci].clone());
            self.def_blk.insert(cid, cur);
            self.hoisted_ids.insert(cid);
        }
        let mut elim = 0usize;
        for (k, &(b, ii, res)) in list.iter().enumerate() {
            if k != chosen {
                self.remove.insert((b, ii));
                self.round_alias.insert(res, cid);
                self.deleted.insert(res);
                elim += 1;
            }
        }
        (elim, (cb == cur).then_some((cb, ci, cid)))
    }
}

fn optimize_fn(
    w: &[u32],
    insts: &[Inst],
    fs: usize,
    fe: usize,
    globals: &Globals,
    deleted: &mut HashSet<u32>,
) -> Option<(Vec<u32>, Stats)> {
    let (mut prefix, mut blocks, mut idx) = (Vec::new(), Vec::new(), fs);
    while idx < fe && insts[idx].op != OP_LABEL {
        prefix.push(w[insts[idx].at..insts[idx].at + insts[idx].len].to_vec());
        idx += 1;
    }
    while idx < fe {
        if insts[idx].op != OP_LABEL {
            return None;
        }
        let label = ops_of(w, insts[idx])[0];
        let label_words = w[insts[idx].at..insts[idx].at + insts[idx].len].to_vec();
        idx += 1;
        let mut body = Vec::new();
        while idx < fe && insts[idx].op != OP_LABEL {
            body.push(w[insts[idx].at..insts[idx].at + insts[idx].len].to_vec());
            idx += 1;
        }
        blocks.push(Block { label, label_words, insts: body });
    }
    if blocks.is_empty() {
        return None;
    }
    let fn_end = w[insts[fe].at..insts[fe].at + insts[fe].len].to_vec();
    let (iv, idom, preds) = build_dominators(&blocks);
    let nests = loop_nests(&views(&blocks), &iv, &idom);
    let loops = find_loops(&blocks, &iv, &idom, &preds);
    let mut def_blk = HashMap::new();
    for (bi, blk) in blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        for words in &blk.insts {
            if let Some(id) = inst_def_id(words) {
                def_blk.insert(id, bi);
            }
        }
    }

    let (mut stats, mut alias, mut cap) = (Stats::default(), HashMap::new(), None);
    for _ in 0..MAX_ROUNDS {
        let gate = Gate::new(&globals.widths, &views(&blocks), preds.clone(), cap);
        cap = Some(gate.cap());
        let single_load = find_single_load_addrs(&blocks, &idom, &alias);
        #[allow(clippy::type_complexity)] let (mut occ, mut order): (HashMap<ExprKey, Vec<(usize, usize, u32)>>, Vec<ExprKey>) =
            Default::default();
        for (bi, blk) in blocks.iter().enumerate() {
            if idom[bi] == usize::MAX {
                continue;
            }
            for (ii, words) in blk.insts.iter().enumerate() {
                let (op, o) = (words[0] & 0xffff, &words[1..]);
                if o.len() < 2 || !is_ptr_guard_op(op, o[0], &o[2..], globals) {
                    continue;
                }
                let dec = globals.dec_state.get(&o[1]).copied().unwrap_or(0);
                if dec >= 2 {
                    continue;
                }
                let mut args: Vec<u32> = o[2..]
                    .iter()
                    .enumerate()
                    .map(|(p, &a)| if is_literal_tail(op, p) { a } else { resolve(&alias, a) })
                    .collect();
                if is_commutative_exact(op) && args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                }
                let key = ExprKey { op, ty: o[0], dec, args };
                occ.entry(key.clone())
                    .or_insert_with(|| {
                        order.push(key);
                        Vec::new()
                    })
                    .push((bi, ii, o[1]));
            }
        }

        let mut ctx = RoundCtx {
            blocks: &blocks,
            iv: &iv,
            idom: &idom,
            nests: &nests,
            globals,
            single_load: &single_load,
            gate,
            def_blk: &mut def_blk,
            remove: HashSet::new(),
            insert: HashMap::new(),
            hoisted_ids: HashSet::new(),
            round_alias: HashMap::new(),
            deleted,
        };
        let mut round_changes = 0usize;
        let mut cross_candidates = Vec::new();
        for key in order {
            let list = occ.remove(&key).unwrap();
            if list.len() < 2 {
                continue;
            }
            let cur = list[1..].iter().fold(list[0].0, |a, &(b, _, _)| lca(&idom, &iv, a, b));
            if list.iter().all(|&(b, _, _)| nests[b] == nests[cur]) {
                let (n, _) = ctx.try_merge(&key, &list, false);
                stats.same_nest_elim += n;
                round_changes += n;
            } else {
                let mut by_nest: BTreeMap<&[usize], Vec<(usize, usize, u32)>> = BTreeMap::new();
                for &item in &list {
                    by_nest.entry(nests[item.0].as_slice()).or_default().push(item);
                }
                let mut remaining = Vec::new();
                for (_, group) in by_nest {
                    if group.len() >= 2 {
                        let (n, kept) = ctx.try_merge(&key, &group, false);
                        if n > 0 {
                            stats.same_nest_elim += n;
                            round_changes += n;
                            if let Some(k) = kept {
                                remaining.push(k);
                            }
                            continue;
                        }
                    }
                    remaining.extend(group);
                }
                if remaining.len() >= 2 {
                    cross_candidates.push((key, remaining));
                }
            }
        }
        for (key, list) in cross_candidates {
            let (n, _) = ctx.try_merge(&key, &list, true);
            stats.cross_nest_elim += n;
            round_changes += n;
        }
        if round_changes == 0 {
            for (bi, blk) in blocks.iter().enumerate() {
                if idom[bi] == usize::MAX || nests[bi].is_empty() {
                    continue;
                }
                let Some(info) = loops.get(nests[bi].last().unwrap()) else { continue };
                if !info.latch.is_some_and(|l| iv.contains(bi, l)) {
                    continue;
                }
                let pre = info.preheader;
                for (ii, words) in blk.insts.iter().enumerate() {
                    if ctx.remove.contains(&(bi, ii)) {
                        continue;
                    }
                    let (op, o) = (words[0] & 0xffff, &words[1..]);
                    if o.len() < 2
                        || !is_licm_guard_op(op, &o[2..], globals.glsl_id)
                        || !is_cse_eligible(op, &o[2..], globals.glsl_id)
                        || globals.dec_state.get(&o[1]).copied().unwrap_or(0) >= 2
                    {
                        continue;
                    }
                    let args: Vec<u32> = o[2..]
                        .iter()
                        .enumerate()
                        .map(|(p, &a)| if is_literal_tail(op, p) { a } else { resolve(&alias, a) })
                        .collect();
                    if globals.widths.cheap_address(op, o[0], &args)
                        && single_load.contains(&o[1])
                    {
                        continue;
                    }
                    let ok = args.iter().enumerate().all(|(p, &arg)| {
                        is_literal_tail(op, p)
                            || (!ctx.hoisted_ids.contains(&arg)
                                && ctx
                                    .def_blk
                                    .get(&arg)
                                    .is_none_or(|&d| d == pre || iv.contains(d, pre)))
                    });
                    if !ok || !ctx.gate.admit(pre, None, &[(bi, ii, o[1])], &args) {
                        continue;
                    }
                    ctx.remove.insert((bi, ii));
                    ctx.insert.entry(pre).or_default().push(words.clone());
                    ctx.def_blk.insert(o[1], pre);
                    ctx.hoisted_ids.insert(o[1]);
                    stats.loop_hoisted += 1;
                    round_changes += 1;
                }
            }
        }
        if round_changes == 0 {
            break;
        }
        let (remove, mut insert, round_alias) = (ctx.remove, ctx.insert, ctx.round_alias);
        stats.rounds += 1;
        alias.extend(round_alias);
        for (bi, blk) in blocks.iter_mut().enumerate() {
            if !remove.is_empty() {
                blk.insts = blk
                    .insts
                    .drain(..)
                    .enumerate()
                    .filter(|(ii, _)| !remove.contains(&(bi, *ii)))
                    .map(|(_, w)| w)
                    .collect();
            }
            if let Some(hoisted) = insert.remove(&bi) {
                let pos = insert_pos(&blk.insts);
                blk.insts.splice(pos..pos, hoisted);
            }
            for words in &mut blk.insts {
                rewrite_values(words[0] & 0xffff, &mut words[1..], |id| resolve(&alias, id));
            }
        }
    }
    if stats.total() == 0 {
        return None;
    }
    let mut out = Vec::new();
    prefix.into_iter().for_each(|p| out.extend_from_slice(&p));
    for b in blocks {
        out.extend_from_slice(&b.label_words);
        b.insts.into_iter().for_each(|w| out.extend_from_slice(&w));
    }
    out.extend_from_slice(&fn_end);
    Some((out, stats))
}

#[cfg(test)]
#[path = "tests_ptr_guard_hoist.rs"]
mod tests;
