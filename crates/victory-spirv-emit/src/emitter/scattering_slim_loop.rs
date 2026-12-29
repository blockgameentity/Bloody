//! Pressure-gated structured loop-invariant code motion for [`super::scattering_slim`].
//!
//! Finds every structured `OpLoopMerge` loop with a dedicated unconditional preheader
//! (single outside entry predecessor ending in `OpBranch %header` with no merge op),
//! hoists strictly pure non-trapping loop-invariant instructions AND unmodified
//! unconditional `Function`-local `OpLoad`s into that preheader (innermost loops first
//! so invariants cascade outward), and commits a loop's hoist **only** if peak live
//! dwords in the function do not exceed the function's pre-loop peak.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{OP_FUNCTION, OP_LOOP_MERGE, find_functions, to_words};
use super::super::hoist_gate::Widths;
use super::ir::{
    Block, Cfg, ModMeta, OP_LOAD, OP_PHI, OP_STORE, OP_VARIABLE, build_cfg, fn_peak_dwords,
    has_merge_op, inst_value_operands, is_pure_hoistable, rebuild_module, serialize_fn, split_fn,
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
        let mut body = HashSet::new();
        let mut q = VecDeque::new();
        body.insert(hi);
        q.push_back(hi);
        while let Some(u) = q.pop_front() {
            for &v in &cfg.succs[u] {
                if v != merge && cfg.reachable[v] && cfg.iv.contains(hi, v) && body.insert(v) {
                    q.push_back(v);
                }
            }
        }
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
    loops.sort_by_key(|l| (l.size, l.header));
    loops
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
        let mut local_fn_vars: HashSet<u32> = HashSet::new();
        let mut escaped_fn_vars: HashSet<u32> = HashSet::new();
        for b in &fd.blocks {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == OP_VARIABLE && o.len() >= 3 && meta.fn_ptr_tys.contains(&o[0]) {
                    local_fn_vars.insert(o[1]);
                }
            }
        }
        for b in &fd.blocks {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if (op == OP_LOAD && o.len() >= 3 && local_fn_vars.contains(&o[2]))
                    || (op == OP_STORE && o.len() >= 2 && local_fn_vars.contains(&o[0]))
                {
                    continue;
                }
                for &arg in o {
                    if local_fn_vars.contains(&arg) {
                        escaped_fn_vars.insert(arg);
                    }
                }
            }
        }

        let cfg = build_cfg(&fd.blocks);
        let loops = find_loops(&fd.blocks, &cfg);
        if loops.is_empty() {
            continue;
        }
        let base_peak = fn_peak_dwords(&widths, &fd.blocks, &cfg);
        let mut def_block: HashMap<u32, usize> = HashMap::new();
        for (bi, b) in fd.blocks.iter().enumerate() {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                    def_block.insert(o[1], bi);
                }
            }
        }
        // Divide-and-conquer batching: checks peak once for the whole batch in the common
        // case, and splits in half only when a batch grows peak live dwords.
        const MAX_PEAK_CHECKS: usize = 16;
        let mut peak_checks = 0usize;
        let fn_hoisted = hoist_slice(
            &mut fd.blocks,
            &cfg,
            &widths,
            &meta,
            &loops,
            &local_fn_vars,
            &escaped_fn_vars,
            &mut def_block,
            base_peak,
            &mut peak_checks,
            MAX_PEAK_CHECKS,
        );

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

#[allow(clippy::too_many_arguments)]
fn hoist_slice(
    blocks: &mut [Block],
    cfg: &Cfg,
    widths: &Widths,
    meta: &ModMeta,
    loops: &[LoopInfo],
    local_fn_vars: &HashSet<u32>,
    escaped_fn_vars: &HashSet<u32>,
    def_block: &mut HashMap<u32, usize>,
    base_peak: u32,
    peak_checks: &mut usize,
    max_checks: usize,
) -> usize {
    if loops.is_empty() || *peak_checks >= max_checks {
        return 0;
    }
    let mut saved_blocks: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut saved_defs: Vec<(u32, Option<usize>)> = Vec::new();
    let mut count = 0usize;

    for lp in loops {
        let mut in_loop_defs: HashSet<u32> = HashSet::new();
        let mut stored_in_loop: HashSet<u32> = HashSet::new();
        for &bi in &lp.body {
            for iw in &blocks[bi].insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == OP_STORE && !o.is_empty() {
                    stored_in_loop.insert(o[0]);
                }
                if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                    in_loop_defs.insert(o[1]);
                }
            }
        }
        let mut order: Vec<usize> = lp.body.iter().copied().collect();
        order.sort();
        if let Some(pos) = order.iter().position(|&x| x == lp.header) {
            order.remove(pos);
            order.insert(0, lp.header);
        }
        let mut always_exec: HashSet<usize> = HashSet::new();
        always_exec.insert(lp.header);
        let mut cur = lp.header;
        while cfg.succs[cur].len() == 1 {
            let next = cfg.succs[cur][0];
            if lp.body.contains(&next) && always_exec.insert(next) {
                cur = next;
            } else {
                break;
            }
        }
        let mut hoisted: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let mut hoisted_ids: HashSet<u32> = HashSet::new();
        let mut progress = true;
        while progress {
            progress = false;
            for &bi in &order {
                for (ii, iw) in blocks[bi].insts.iter().enumerate() {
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
                    let is_unmod_fn_load = op == OP_LOAD
                        && o.len() >= 3
                        && (if o.len() >= 4 { o[3] } else { 0 } & 0x1) == 0
                        && local_fn_vars.contains(&o[2])
                        && !escaped_fn_vars.contains(&o[2])
                        && !stored_in_loop.contains(&o[2])
                        && always_exec.contains(&bi);
                    let is_pure = is_pure_hoistable(op, &o[2..], meta.glsl_id);
                    if !is_pure && !is_unmod_fn_load {
                        continue;
                    }
                    let ops = inst_value_operands(iw);
                    let ready = if is_unmod_fn_load {
                        match def_block.get(&o[2]) {
                            Some(&db) => cfg.iv.contains(db, lp.preheader),
                            None => false,
                        }
                    } else {
                        ops.iter().all(|id| {
                            if hoisted_ids.contains(id) {
                                return true;
                            }
                            if in_loop_defs.contains(id) {
                                return false;
                            }
                            match def_block.get(id) {
                                Some(&db) => cfg.iv.contains(db, lp.preheader),
                                None => true,
                            }
                        })
                    };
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
        let rem: HashSet<(usize, usize)> = hoisted.iter().map(|&(bi, ii, _)| (bi, ii)).collect();
        let touched: HashSet<usize> = rem.iter().map(|&(bi, _)| bi).collect();
        saved_blocks
            .entry(lp.preheader)
            .or_insert_with(|| blocks[lp.preheader].insts.clone());
        for bi in touched {
            saved_blocks.entry(bi).or_insert_with(|| blocks[bi].insts.clone());
            let mut ii = 0usize;
            blocks[bi].insts.retain(|_| {
                let keep = !rem.contains(&(bi, ii));
                ii += 1;
                keep
            });
        }
        let pre_insts = &mut blocks[lp.preheader].insts;
        let term = pre_insts.pop().unwrap();
        for (_, _, iw) in &hoisted {
            pre_insts.push(iw.clone());
            saved_defs.push((iw[2], def_block.insert(iw[2], lp.preheader)));
        }
        pre_insts.push(term);
        count += hoisted.len();
    }

    if count == 0 {
        return 0;
    }
    *peak_checks += 1;
    if fn_peak_dwords(widths, blocks, cfg) <= base_peak {
        return count;
    }
    for (bi, old) in saved_blocks {
        blocks[bi].insts = old;
    }
    for (id, prev) in saved_defs.into_iter().rev() {
        match prev {
            Some(b) => {
                def_block.insert(id, b);
            }
            None => {
                def_block.remove(&id);
            }
        }
    }
    if loops.len() <= 1 || *peak_checks >= max_checks {
        return 0;
    }
    let mid = loops.len() / 2;
    let a = hoist_slice(
        blocks,
        cfg,
        widths,
        meta,
        &loops[..mid],
        local_fn_vars,
        escaped_fn_vars,
        def_block,
        base_peak,
        peak_checks,
        max_checks,
    );
    let b = hoist_slice(
        blocks,
        cfg,
        widths,
        meta,
        &loops[mid..],
        local_fn_vars,
        escaped_fn_vars,
        def_block,
        base_peak,
        peak_checks,
        max_checks,
    );
    a + b
}
