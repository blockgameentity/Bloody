//! Pressure-gated dominator-tree LCA hoisting for repeated immutable
//! descriptor-resolve `OpFunctionCall`s (`resolve_table_bounds_root`,
//! `resolve_table_view_root`, `ptr_check_root_reach`, `ptr_check_reach`).
//!
//! In 4K pixel shaders (`7989d90b`, `61876387`, `a08d5ded`, `4768db2b`,
//! `000d0757`, `ed39f2d0`), identical constant-slot descriptor resolves appear
//! across 2–20 sibling branches / unrolled loop iterations (`dom = 0`), so pure
//! dominator-tree CSE misses all of them. Hoisting a proven-pure,
//! bounds-checked descriptor lookup to the LCA of its call sites removes every
//! duplicate 46–50 instruction inline call and its redundant PSB descriptor
//! loads.
//!
//! Every candidate group is checked against `initial_peak` using
//! `super::super::pbr_slim::max_peak_dwords` so peak live dwords never grow.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{find_functions, to_words};
use super::ir::{
    Cfg, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CALL, OP_DEMOTE_TO_HELPER, OP_KILL, OP_PHI,
    OP_RETURN_VALUE, OP_SWITCH, OP_TERMINATE_INVOCATION, OP_VARIABLE, analyze_functions, build_cfg,
    rebuild_module, rewrite_inst, scan_mod_meta, serialize_fn, split_fn,
};

const OP_SELECTION_MERGE: u32 = victory_spirv::ops::Op::SelectionMerge as u32;
const OP_LOOP_MERGE: u32 = victory_spirv::ops::Op::LoopMerge as u32;
const OP_RETURN: u32 = victory_spirv::ops::Op::Return as u32;
const OP_UNREACHABLE: u32 = victory_spirv::ops::Op::Unreachable as u32;

#[derive(Clone, PartialEq, Eq, Hash)]
struct CallKey {
    ty: u32,
    callee: u32,
    args: Vec<u32>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct LcaStats {
    pub(super) groups_hoisted: usize,
    pub(super) calls_removed: usize,
}

fn is_terminator_or_merge(op: u32) -> bool {
    matches!(
        op,
        OP_SELECTION_MERGE
            | OP_LOOP_MERGE
            | OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_KILL
            | OP_DEMOTE_TO_HELPER
            | OP_TERMINATE_INVOCATION
    )
}

fn lca_of(mut a: usize, mut b: usize, idom: &[Option<usize>], depth: &[usize]) -> Option<usize> {
    if idom[a].is_none() || idom[b].is_none() {
        return None;
    }
    while depth[a] > depth[b] {
        a = idom[a]?;
    }
    while depth[b] > depth[a] {
        b = idom[b]?;
    }
    while a != b {
        a = idom[a]?;
        b = idom[b]?;
    }
    Some(a)
}

fn dominates(a: usize, mut b: usize, idom: &[Option<usize>], depth: &[usize]) -> bool {
    if idom[a].is_none() || idom[b].is_none() || depth[a] > depth[b] {
        return false;
    }
    while depth[b] > depth[a] {
        let Some(p) = idom[b] else { return false };
        b = p;
    }
    a == b
}

fn dom_depths(cfg: &Cfg) -> Vec<usize> {
    let n = cfg.idom.len();
    let mut depth = vec![0usize; n];
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        for &c in &cfg.children[u] {
            depth[c] = depth[u] + 1;
            stack.push(c);
        }
    }
    depth
}

fn inst_result_id(ins: &[u32]) -> Option<u32> {
    let op = ins[0] & 0xffff;
    let idx = defined_id_index(op as u16).flatten()?;
    ins.get(1 + idx).copied()
}

/// Computes the valid insertion index inside `lca` for a call with `args`,
/// placing it after all `OpVariable`/`OpPhi` and after any arg defined in `lca`,
/// and strictly before any merge/terminator instruction.
fn safe_insert_pos(insts: &[Vec<u32>], args: &[u32], def_in_lca: &HashSet<u32>) -> Option<usize> {
    let mut term_start = insts.len();
    let mut min_pos = 0usize;
    for (idx, ins) in insts.iter().enumerate() {
        let op = ins[0] & 0xffff;
        if is_terminator_or_merge(op) {
            term_start = idx;
            break;
        }
        if op == OP_VARIABLE || op == OP_PHI {
            min_pos = idx + 1;
        }
        if let Some(res) = inst_result_id(ins)
            && def_in_lca.contains(&res)
            && args.contains(&res)
        {
            min_pos = min_pos.max(idx + 1);
        }
    }
    (min_pos <= term_start).then_some(min_pos)
}

pub(super) fn run(bytes: &[u8], peak_cap: u32) -> Option<(Vec<u8>, LcaStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let facts = analyze_functions(&w, &insts, &meta);
    if facts.immutable_desc.is_empty() {
        return None;
    }
    let fns = find_functions(&insts);
    let mut fn_words: Vec<Vec<u32>> = fns
        .iter()
        .map(|&(s, e)| {
            let (h, b) = split_fn(&w, &insts, s, e);
            serialize_fn(&h, &b)
        })
        .collect();
    let mut stats = LcaStats::default();
    let mut cur_bytes = bytes.to_vec();
    let mut any_changed = false;

    for (fi, &(fstart, fend)) in fns.iter().enumerate() {
        let (header, blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.len() < 2 {
            continue;
        }
        let cfg = build_cfg(&blocks);
        let depth = dom_depths(&cfg);

        // Map local value definitions to (block_idx, inst_idx).
        let mut def_blk: HashMap<u32, usize> = HashMap::default();
        let mut groups: HashMap<CallKey, Vec<(usize, usize)>> = HashMap::default();
        for (bi, b) in blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for (ii, ins) in b.insts.iter().enumerate() {
                if let Some(res) = inst_result_id(ins) {
                    def_blk.insert(res, bi);
                }
                let op = ins[0] & 0xffff;
                if op == OP_CALL && ins.len() >= 4 && facts.immutable_desc.contains(&ins[3]) {
                    let key = CallKey {
                        ty: ins[1],
                        callee: ins[3],
                        args: ins[4..].to_vec(),
                    };
                    groups.entry(key).or_default().push((bi, ii));
                }
            }
        }

        // Order candidate groups: most duplicates first, then deterministic key order.
        let mut cands: Vec<(CallKey, Vec<(usize, usize)>)> = groups
            .into_iter()
            .filter(|(_, sites)| sites.len() >= 2)
            .collect();
        cands.sort_by(|a, b| {
            b.1.len()
                .cmp(&a.1.len())
                .then_with(|| a.0.callee.cmp(&b.0.callee))
                .then_with(|| a.0.args.cmp(&b.0.args))
        });
        if cands.is_empty() {
            continue;
        }

        let mut cur_header = header;
        let mut cur_blocks = blocks;
        let mut fn_changed = false;

        // First try hoisting all groups at once (fast path: one peak check).
        // If that exceeds `peak_cap`, fall back to greedy per-group hoisting.
        let apply_group = |hdr: &mut Vec<Vec<u32>>,
                           blks: &mut [super::ir::Block],
                           def_map: &mut HashMap<u32, usize>,
                           key: &CallKey,
                           sites: &[(usize, usize)]|
         -> Option<usize> {
            // Find current LCA across reachable sites.
            let mut live_sites: Vec<(usize, usize)> = Vec::new();
            for &(bi, _) in sites {
                for (ii, ins) in blks[bi].insts.iter().enumerate() {
                    if (ins[0] & 0xffff) == OP_CALL
                        && ins.len() >= 4
                        && ins[1] == key.ty
                        && ins[3] == key.callee
                        && ins[4..] == key.args[..]
                    {
                        live_sites.push((bi, ii));
                    }
                }
            }
            if live_sites.len() < 2 {
                return None;
            }
            let mut lca = live_sites[0].0;
            for &(bi, _) in &live_sites[1..] {
                lca = lca_of(lca, bi, &cfg.idom, &depth)?;
            }
            // Climb while any local arg does not dominate `lca`.
            let mut ok = true;
            for &arg in &key.args {
                if let Some(&db) = def_map.get(&arg)
                    && !dominates(db, lca, &cfg.idom, &depth)
                {
                    ok = false;
                    break;
                }
            }
            if !ok {
                return None;
            }
            // Reuse the first site's instruction and result ID.
            let (first_bi, first_ii) = live_sites[0];
            let call_inst = blks[first_bi].insts[first_ii].clone();
            let keep_id = call_inst[2];
            let mut repl: HashMap<u32, u32> = HashMap::default();
            let mut removals: Vec<(usize, usize)> = Vec::new();
            for &(bi, ii) in &live_sites {
                let res = blks[bi].insts[ii][2];
                if res != keep_id {
                    repl.insert(res, keep_id);
                }
                removals.push((bi, ii));
            }
            // Remove sites in reverse order so indices stay valid.
            removals.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            for (bi, ii) in removals {
                blks[bi].insts.remove(ii);
            }
            let def_in_lca: HashSet<u32> = blks[lca]
                .insts
                .iter()
                .filter_map(|ins| inst_result_id(ins))
                .collect();
            let pos = safe_insert_pos(&blks[lca].insts, &key.args, &def_in_lca)?;
            blks[lca].insts.insert(pos, call_inst);
            def_map.insert(keep_id, lca);
            for h in hdr.iter_mut() {
                rewrite_inst(h, &repl);
            }
            for b in blks.iter_mut() {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &repl);
                }
            }
            Some(live_sites.len() - 1)
        };

        // Greedy per-group acceptance gated strictly by `peak_cap`.
        for (key, sites) in &cands {
            let saved_hdr = cur_header.clone();
            let saved_blks_insts: Vec<Vec<Vec<u32>>> =
                cur_blocks.iter().map(|b| b.insts.clone()).collect();
            let saved_def = def_blk.clone();

            let Some(removed) = apply_group(&mut cur_header, &mut cur_blocks, &mut def_blk, key, sites) else {
                cur_header = saved_hdr;
                for (b, prev) in cur_blocks.iter_mut().zip(saved_blks_insts) {
                    b.insts = prev;
                }
                def_blk = saved_def;
                continue;
            };
            fn_words[fi] = serialize_fn(&cur_header, &cur_blocks);
            let cand_bytes =
                rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound);
            if let Some(p) = super::super::pbr_slim::max_peak_dwords(&cand_bytes)
                && p <= peak_cap
            {
                stats.groups_hoisted += 1;
                stats.calls_removed += removed;
                cur_bytes = cand_bytes;
                fn_changed = true;
            } else {
                // Revert this group; keep looking for smaller-footprint groups (e.g. u32 reach).
                cur_header = saved_hdr;
                for (b, prev) in cur_blocks.iter_mut().zip(saved_blks_insts) {
                    b.insts = prev;
                }
                def_blk = saved_def;
                fn_words[fi] = serialize_fn(&cur_header, &cur_blocks);
            }
        }
        if fn_changed {
            any_changed = true;
        }
    }

    any_changed.then_some((cur_bytes, stats))
}
