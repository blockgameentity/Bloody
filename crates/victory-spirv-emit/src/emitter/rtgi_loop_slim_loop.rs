//! Strictly pressure-gated structured loop-invariant code motion for
//! [`super::rtgi_loop_slim`].
//!
//! Finds every structured `OpLoopMerge` loop with a dedicated unconditional preheader
//! (single outside entry predecessor ending in `OpBranch %header` with no merge op),
//! hoists strictly pure, non-trapping loop-invariant instructions into that preheader
//! (innermost loops first so invariants cascade outward), and commits a loop's hoist
//! **only** if peak live dwords in the function do not exceed the function's pre-loop peak.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_FUNCTION, OP_LOOP_MERGE, find_functions, to_words,
};
use super::super::hoist_gate::Widths;
use super::ir::{
    Block, Cfg, ModMeta, OP_EXT_INST, OP_PHI, build_cfg, fn_peak_dwords, has_merge_op,
    is_pure_hoistable, rebuild_module, serialize_fn, split_fn,
};

struct LoopInfo {
    header: usize,
    preheader: usize,
    body: HashSet<usize>,
    size: usize,
}

fn find_loops(blocks: &[Block], cfg: &Cfg) -> Vec<LoopInfo> {
    let mut loops = Vec::new();
    for (hi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[hi] {
            continue;
        }
        let Some(lm) = b.insts.iter().find(|iw| (iw[0] & 0xffff) == OP_LOOP_MERGE && iw.len() >= 3)
        else {
            continue;
        };
        let Some(&merge) = cfg.label_to_idx.get(&lm[1]) else { continue };
        // Collect blocks inside the structured loop (reachable from header before merge).
        let mut body = HashSet::new();
        let mut q = VecDeque::new();
        body.insert(hi);
        q.push_back(hi);
        while let Some(u) = q.pop_front() {
            for &v in &cfg.succs[u] {
                if v != merge && cfg.reachable[v] && cfg.iv.dominates(hi, v) && body.insert(v) {
                    q.push_back(v);
                }
            }
        }
        // Require a single outside entry predecessor (unconditional branch, no merge op).
        let mut outside_preds = Vec::new();
        for &p in &cfg.preds[hi] {
            if cfg.reachable[p] && !body.contains(&p) {
                outside_preds.push(p);
            }
        }
        if outside_preds.len() != 1 {
            continue;
        }
        let pre = outside_preds[0];
        if cfg.succs[pre].len() != 1 || cfg.succs[pre][0] != hi || has_merge_op(&blocks[pre]) {
            continue;
        }
        if blocks[pre].insts.is_empty() {
            continue;
        }
        let size = body.len();
        loops.push(LoopInfo { header: hi, preheader: pre, body, size });
    }
    // Innermost loops first.
    loops.sort_by_key(|l| (l.size, l.header));
    loops
}

fn inst_value_operands(iw: &[u32]) -> Vec<u32> {
    let op = iw[0] & 0xffff;
    let o = &iw[1..];
    if o.len() < 2 {
        return Vec::new();
    }
    let start = match defined_id_index(op as u16) {
        Some(Some(1)) => 2,
        _ => return Vec::new(),
    };
    let mut vals = Vec::new();
    for (p, &id) in o[start..].iter().enumerate() {
        if op == OP_EXT_INST && p <= 1 {
            continue;
        }
        if super::super::late_gvn::is_literal_tail(op, p) {
            continue;
        }
        vals.push(id);
    }
    vals
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    let widths = Widths::of(&w, &insts);
    let funcs = find_functions(&insts);
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    let mut total_hoisted = 0usize;

    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };
        let cfg = build_cfg(&fd.blocks);
        let loops = find_loops(&fd.blocks, &cfg);
        if loops.is_empty() {
            continue;
        }
        let base_peak = fn_peak_dwords(&widths, &fd.blocks, &cfg);
        let mut fn_hoisted = 0usize;

        for lp in &loops {
            // Map every in-function def to its block so we verify operands dominate preheader.
            let mut def_block: HashMap<u32, usize> = HashMap::new();
            for (bi, b) in fd.blocks.iter().enumerate() {
                for iw in &b.insts {
                    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                    if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                        def_block.insert(o[1], bi);
                    }
                }
            }
            let mut in_loop_defs: HashSet<u32> = HashSet::new();
            for &bi in &lp.body {
                for iw in &fd.blocks[bi].insts {
                    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                    if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                        in_loop_defs.insert(o[1]);
                    }
                }
            }

            // Collect ordered blocks in loop body (header first, then ascending index).
            let mut order: Vec<usize> = lp.body.iter().copied().collect();
            order.sort();
            if let Some(pos) = order.iter().position(|&x| x == lp.header) {
                order.remove(pos);
                order.insert(0, lp.header);
            }

            let mut hoisted: Vec<(usize, usize, Vec<u32>)> = Vec::new();
            let mut hoisted_ids: HashSet<u32> = HashSet::new();
            let mut progress = true;
            while progress {
                progress = false;
                for &bi in &order {
                    for (ii, iw) in fd.blocks[bi].insts.iter().enumerate() {
                        let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                        if op == OP_PHI || o.len() < 2 {
                            continue;
                        }
                        if !matches!(defined_id_index(op as u16), Some(Some(1))) {
                            continue;
                        }
                        let res = o[1];
                        if hoisted_ids.contains(&res) || meta.other_dec.contains(&res) {
                            continue;
                        }
                        if !is_pure_hoistable(op, &o[2..], meta.glsl_id) {
                            continue;
                        }
                        let ops = inst_value_operands(iw);
                        // All operands must either be defined outside the loop (and dominate preheader)
                        // or already hoisted into the preheader.
                        let ready = ops.iter().all(|id| {
                            if hoisted_ids.contains(id) {
                                return true;
                            }
                            if in_loop_defs.contains(id) {
                                return false;
                            }
                            match def_block.get(id) {
                                Some(&db) => cfg.iv.dominates(db, lp.preheader),
                                None => true, // global/param/constant
                            }
                        });
                        if ready {
                            hoisted_ids.insert(res);
                            hoisted.push((bi, ii, iw.clone()));
                            progress = true;
                        }
                    }
                }
            }
            if hoisted.is_empty() {
                continue;
            }

            // Tentatively apply hoist and reject if function peak live dwords grows.
            let rem: HashSet<(usize, usize)> = hoisted.iter().map(|&(bi, ii, _)| (bi, ii)).collect();
            let old_pre = fd.blocks[lp.preheader].insts.clone();
            let mut saved_blocks: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
            for &(bi, _) in &rem {
                saved_blocks.entry(bi).or_insert_with(|| fd.blocks[bi].insts.clone());
            }
            for &bi in saved_blocks.keys() {
                let mut ii = 0usize;
                fd.blocks[bi].insts.retain(|_| {
                    let keep = !rem.contains(&(bi, ii));
                    ii += 1;
                    keep
                });
            }
            let pre_insts = &mut fd.blocks[lp.preheader].insts;
            let insert_at = pre_insts.len() - 1;
            let term = pre_insts.pop().unwrap();
            debug_assert_eq!(insert_at, pre_insts.len());
            for (_, _, iw) in &hoisted {
                pre_insts.push(iw.clone());
            }
            pre_insts.push(term);

            let new_peak = fn_peak_dwords(&widths, &fd.blocks, &cfg);
            if new_peak <= base_peak {
                fn_hoisted += hoisted.len();
            } else {
                // Revert this loop hoist to preserve register pressure.
                fd.blocks[lp.preheader].insts = old_pre;
                for (bi, old) in saved_blocks {
                    fd.blocks[bi].insts = old;
                }
            }
        }

        if fn_hoisted > 0 {
            total_hoisted += fn_hoisted;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if total_hoisted == 0 {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, w[3], &[], &fn_out);
    (out != bytes).then_some((out, total_hoisted))
}
