//! CFG-level dataflow helpers for [`super::reg_opt`]:
//! - Cooper-Harvey-Kennedy dominator tree & must-available load forwarding across blocks.
//! - Backward worklist pure-DCE, backward CFG liveness dead-store elimination, and dead
//!   `Function` `OpVariable` pruning.

use std::collections::VecDeque;

use victory_spirv::det::HashMap;
use victory_spirv::opt::defined_id_index;

use super::reg_opt::Stats;
use super::reg_opt_meta::{
    BOT, Meta, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOAD, OP_STORE, OP_VARIABLE, Span, TOP, inst_uses,
    is_pure_op, resolve,
};

fn build_cfg(
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    spans: &[Span],
    words: &[u32],
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let nb = blocks.len();
    let mut succ = vec![Vec::new(); nb];
    let mut preds = vec![Vec::new(); nb];
    for (b, &(bs, be)) in blocks.iter().enumerate() {
        if bs >= be {
            continue;
        }
        let sp = spans[be - 1];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        let push_edge = |tgt: u32, succ: &mut Vec<Vec<usize>>, preds: &mut Vec<Vec<usize>>| {
            if let Some(&t) = label_to_blk.get(&tgt) {
                succ[b].push(t);
                preds[t].push(b);
            }
        };
        if sp.op == OP_BRANCH && !ops.is_empty() {
            push_edge(ops[0], &mut succ, &mut preds);
        } else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
            push_edge(ops[1], &mut succ, &mut preds);
            push_edge(ops[2], &mut succ, &mut preds);
        }
    }

    let mut vis = vec![false; nb];
    let mut post = Vec::with_capacity(nb);
    let mut stack = vec![(0usize, 0usize)];
    while let Some((u, ci)) = stack.last_mut() {
        let node = *u;
        if *ci == 0 {
            if vis[node] {
                stack.pop();
                continue;
            }
            vis[node] = true;
        }
        if *ci < succ[node].len() {
            let nxt = succ[node][*ci];
            *ci += 1;
            if !vis[nxt] {
                stack.push((nxt, 0));
            }
        } else {
            post.push(node);
            stack.pop();
        }
    }
    post.reverse();
    let mut rpo_pos = vec![usize::MAX; nb];
    for (pos, &b) in post.iter().enumerate() {
        rpo_pos[b] = pos;
    }

    let mut idom = vec![usize::MAX; nb];
    idom[0] = 0;
    let intersect = |mut b1: usize, mut b2: usize, idom: &[usize]| -> usize {
        while b1 != b2 {
            while rpo_pos[b1] > rpo_pos[b2] {
                b1 = idom[b1];
            }
            while rpo_pos[b2] > rpo_pos[b1] {
                b2 = idom[b2];
            }
        }
        b1
    };
    let mut chg = true;
    while chg {
        chg = false;
        for &b in post.iter().skip(1) {
            let mut new_i = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new_i = if new_i == usize::MAX { p } else { intersect(p, new_i, &idom) };
            }
            if new_i != usize::MAX && idom[b] != new_i {
                idom[b] = new_i;
                chg = true;
            }
        }
    }
    (succ, preds, post, rpo_pos, idom)
}

fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if idom[b] == usize::MAX {
        return false;
    }
    while b != a {
        if b == 0 || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cfg_forward(
    meta: &Meta,
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    var_dense: &HashMap<u32, usize>,
    nv: usize,
    spans: &[Span],
    words: &[u32],
    alias: &mut [u32],
    dead: &mut [bool],
    stats: &mut Stats,
) {
    if super::reg_opt_blood::cfg_forward(
        meta, blocks, label_to_blk, var_dense, nv, spans, words, alias, dead, stats,
    ) {
        return;
    }
    let nb = blocks.len();
    let (_succ, preds, rpo, rpo_pos, idom) = build_cfg(blocks, label_to_blk, spans, words);

    let mut def_blk = vec![usize::MAX; meta.bound];
    let mut blk_kill = vec![false; nb * nv];
    let mut blk_gen = vec![0u32; nb * nv];

    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        if rpo_pos[bi] == usize::MAX {
            continue;
        }
        for idx in bs..be {
            if dead[idx] {
                continue;
            }
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if let Some(Some(di)) = defined_id_index(sp.op as u16)
                && let Some(&id) = ops.get(di)
                && (id as usize) < meta.bound
            {
                def_blk[id as usize] = bi;
            }
            if sp.op == OP_STORE && ops.len() >= 2 {
                if let Some(&k) = var_dense.get(&ops[0]) {
                    blk_kill[bi * nv + k] = true;
                    blk_gen[bi * nv + k] = ops[1];
                }
            } else if sp.op == OP_LOAD && ops.len() >= 3 {
                if let Some(&k) = var_dense.get(&ops[2])
                    && !blk_kill[bi * nv + k]
                    && blk_gen[bi * nv + k] == 0
                {
                    blk_gen[bi * nv + k] = ops[1];
                }
            }
        }
    }

    let mut state_out = vec![TOP; nb * nv];
    let mut visited = vec![false; nb];
    let mut cur = vec![0u32; nv];
    let mut chg = true;
    while chg {
        chg = false;
        for &b in &rpo {
            compute_in_state(b, nv, &preds[b], &visited, &state_out, &def_blk, &idom, &mut cur);
            let off = b * nv;
            for k in 0..nv {
                if blk_kill[off + k] {
                    cur[k] = blk_gen[off + k];
                } else if cur[k] == BOT && blk_gen[off + k] != 0 {
                    cur[k] = blk_gen[off + k];
                }
            }
            if !visited[b] || state_out[off..off + nv] != cur[..] {
                state_out[off..off + nv].copy_from_slice(&cur);
                visited[b] = true;
                chg = true;
            }
        }
    }

    for &b in &rpo {
        compute_in_state(b, nv, &preds[b], &visited, &state_out, &def_blk, &idom, &mut cur);
        let &(bs, be) = &blocks[b];
        for idx in bs..be {
            if dead[idx] {
                continue;
            }
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if sp.op == OP_LOAD && ops.len() >= 3 {
                let (ty, res, ptr) = (ops[0], ops[1], ops[2]);
                if let Some(&k) = var_dense.get(&ptr)
                    && (res as usize) < meta.bound
                    && !meta.decorated[res as usize]
                {
                    let val = cur[k];
                    if val != BOT && val != TOP {
                        let rval = resolve(alias, val);
                        if meta.res_type.get(rval as usize).copied().unwrap_or(0) == ty {
                            alias[res as usize] = rval;
                            dead[idx] = true;
                            stats.forwarded_loads += 1;
                            continue;
                        }
                    }
                    cur[k] = res;
                }
            } else if sp.op == OP_STORE && ops.len() >= 2 {
                if let Some(&k) = var_dense.get(&ops[0]) {
                    cur[k] = resolve(alias, ops[1]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_in_state(
    b: usize,
    nv: usize,
    preds: &[usize],
    visited: &[bool],
    state_out: &[u32],
    def_blk: &[usize],
    idom: &[usize],
    cur: &mut [u32],
) {
    if b == 0 {
        cur.fill(BOT);
        return;
    }
    cur.fill(TOP);
    for &p in preds {
        if !visited[p] {
            continue;
        }
        let poff = p * nv;
        for k in 0..nv {
            let pv = state_out[poff + k];
            if pv == BOT {
                cur[k] = BOT;
            } else if cur[k] == TOP {
                cur[k] = pv;
            } else if cur[k] != pv {
                cur[k] = BOT;
            }
        }
    }
    for v in cur.iter_mut() {
        if *v == TOP {
            *v = BOT;
        } else if *v != BOT {
            let db = def_blk.get(*v as usize).copied().unwrap_or(usize::MAX);
            if db != usize::MAX && (db == b || !dominates(idom, db, b)) {
                *v = BOT;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dce_and_prune(
    meta: &Meta,
    simple_var: &[bool],
    is_fn_var: &[bool],
    allow_dse: bool,
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    var_dense: &HashMap<u32, usize>,
    nv: usize,
    fs: usize,
    fe: usize,
    spans: &[Span],
    words: &[u32],
    dead: &mut [bool],
    stats: &mut Stats,
) {
    let mut def_inst = vec![usize::MAX; meta.bound];
    let mut use_count = vec![0u32; meta.bound];
    let mut load_count = vec![0u32; meta.bound];

    for idx in fs + 1..fe {
        if dead[idx] {
            continue;
        }
        let sp = spans[idx];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if let Some(Some(di)) = defined_id_index(sp.op as u16)
            && di == 1
            && let Some(&id) = ops.get(1)
            && (id as usize) < meta.bound
        {
            def_inst[id as usize] = idx;
        }
        if sp.op == OP_LOAD && ops.len() >= 3 && (ops[2] as usize) < meta.bound {
            load_count[ops[2] as usize] += 1;
        }
        if let Some(uses) = inst_uses(sp.op, ops) {
            for u in uses {
                if (u as usize) < meta.bound {
                    use_count[u as usize] += 1;
                }
            }
        }
    }

    let mut work = VecDeque::new();
    for idx in fs + 1..fe {
        if dead[idx] {
            continue;
        }
        let sp = spans[idx];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if let Some(Some(1)) = defined_id_index(sp.op as u16)
            && let Some(&id) = ops.get(1)
            && (id as usize) < meta.bound
            && use_count[id as usize] == 0
            && is_pure_op(meta, sp.op, ops)
        {
            work.push_back(idx);
        }
    }
    drain_dce(meta, spans, words, &def_inst, &mut use_count, &mut load_count, dead, &mut work);

    if allow_dse && nv > 0 {
        for _ in 0..4 {
            let stores = cfg_dead_stores(blocks, label_to_blk, var_dense, nv, spans, words, dead);
            if stores.is_empty() {
                break;
            }
            for idx in stores {
                dead[idx] = true;
                stats.dead_stores += 1;
                let sp = spans[idx];
                dec_uses(meta, sp.op, &words[sp.start + 1..sp.start + sp.words], spans, words, &def_inst, &mut use_count, dead, &mut work);
            }
            drain_dce(meta, spans, words, &def_inst, &mut use_count, &mut load_count, dead, &mut work);
        }

        loop {
            let mut any = false;
            for idx in fs + 1..fe {
                if dead[idx] || spans[idx].op != OP_STORE {
                    continue;
                }
                let ops = &words[spans[idx].start + 1..spans[idx].start + spans[idx].words];
                if ops.len() >= 2
                    && (ops[0] as usize) < meta.bound
                    && simple_var[ops[0] as usize]
                    && load_count[ops[0] as usize] == 0
                {
                    dead[idx] = true;
                    stats.dead_stores += 1;
                    any = true;
                    dec_uses(meta, OP_STORE, ops, spans, words, &def_inst, &mut use_count, dead, &mut work);
                }
            }
            if !any {
                break;
            }
            drain_dce(meta, spans, words, &def_inst, &mut use_count, &mut load_count, dead, &mut work);
        }

        for idx in fs + 1..fe {
            if dead[idx] || spans[idx].op != OP_VARIABLE {
                continue;
            }
            let ops = &words[spans[idx].start + 1..spans[idx].start + spans[idx].words];
            if ops.len() >= 2
                && (ops[1] as usize) < meta.bound
                && is_fn_var[ops[1] as usize]
                && use_count[ops[1] as usize] == 0
            {
                dead[idx] = true;
            }
        }
    }
}

fn cfg_dead_stores(
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    var_dense: &HashMap<u32, usize>,
    nv: usize,
    spans: &[Span],
    words: &[u32],
    dead: &[bool],
) -> Vec<usize> {
    if let Some(out) = super::reg_opt_blood::cfg_dead_stores(
        blocks, label_to_blk, var_dense, nv, spans, words, dead,
    ) {
        return out;
    }
    let nb = blocks.len();
    let mut succ = vec![Vec::new(); nb];
    for (b, &(_, be)) in blocks.iter().enumerate() {
        let bs = blocks[b].0;
        if bs >= be {
            continue;
        }
        let sp = spans[be - 1];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if sp.op == OP_BRANCH && !ops.is_empty() {
            if let Some(&t) = label_to_blk.get(&ops[0]) {
                succ[b].push(t);
            }
        } else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
            for &tgt in &[ops[1], ops[2]] {
                if let Some(&t) = label_to_blk.get(&tgt) {
                    succ[b].push(t);
                }
            }
        }
    }
    let wlen = nv.div_ceil(64);
    let mut gen_live = vec![0u64; nb * wlen];
    let mut kill = vec![0u64; nb * wlen];
    for (b, &(bs, be)) in blocks.iter().enumerate() {
        for idx in bs..be {
            if dead[idx] {
                continue;
            }
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if sp.op == OP_LOAD && ops.len() >= 3 {
                if let Some(&d) = var_dense.get(&ops[2]) {
                    let (w, m) = (d / 64, 1u64 << (d % 64));
                    if kill[b * wlen + w] & m == 0 {
                        gen_live[b * wlen + w] |= m;
                    }
                }
            } else if sp.op == OP_STORE && !ops.is_empty() {
                if let Some(&d) = var_dense.get(&ops[0]) {
                    kill[b * wlen + d / 64] |= 1u64 << (d % 64);
                }
            }
        }
    }
    let mut live_in = vec![0u64; nb * wlen];
    let mut chg = true;
    while chg {
        chg = false;
        for b in (0..nb).rev() {
            for w in 0..wlen {
                let mut out_w = 0u64;
                for &s in &succ[b] {
                    out_w |= live_in[s * wlen + w];
                }
                let v = gen_live[b * wlen + w] | (out_w & !kill[b * wlen + w]);
                if v != live_in[b * wlen + w] {
                    live_in[b * wlen + w] = v;
                    chg = true;
                }
            }
        }
    }
    let mut out = Vec::new();
    let mut live = vec![0u64; wlen];
    for (b, &(bs, be)) in blocks.iter().enumerate() {
        live.fill(0);
        for &s in &succ[b] {
            for w in 0..wlen {
                live[w] |= live_in[s * wlen + w];
            }
        }
        for idx in (bs..be).rev() {
            if dead[idx] {
                continue;
            }
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if sp.op == OP_STORE && !ops.is_empty() {
                if let Some(&d) = var_dense.get(&ops[0]) {
                    if (live[d / 64] >> (d % 64)) & 1 == 0 {
                        out.push(idx);
                    } else {
                        live[d / 64] &= !(1u64 << (d % 64));
                    }
                }
            } else if sp.op == OP_LOAD && ops.len() >= 3 {
                if let Some(&d) = var_dense.get(&ops[2]) {
                    live[d / 64] |= 1u64 << (d % 64);
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dec_uses(
    meta: &Meta,
    op: u32,
    ops: &[u32],
    spans: &[Span],
    words: &[u32],
    def_inst: &[usize],
    use_count: &mut [u32],
    dead: &[bool],
    work: &mut VecDeque<usize>,
) {
    if let Some(uses) = inst_uses(op, ops) {
        for u in uses {
            let uid = u as usize;
            if uid < meta.bound && use_count[uid] > 0 {
                use_count[uid] -= 1;
                if use_count[uid] == 0 {
                    let di = def_inst[uid];
                    if di != usize::MAX && !dead[di] {
                        let dsp = spans[di];
                        if is_pure_op(meta, dsp.op, &words[dsp.start + 1..dsp.start + dsp.words]) {
                            work.push_back(di);
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn drain_dce(
    meta: &Meta,
    spans: &[Span],
    words: &[u32],
    def_inst: &[usize],
    use_count: &mut [u32],
    load_count: &mut [u32],
    dead: &mut [bool],
    work: &mut VecDeque<usize>,
) {
    while let Some(idx) = work.pop_front() {
        if dead[idx] {
            continue;
        }
        dead[idx] = true;
        let sp = spans[idx];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if sp.op == OP_LOAD && ops.len() >= 3 && (ops[2] as usize) < meta.bound && load_count[ops[2] as usize] > 0 {
            load_count[ops[2] as usize] -= 1;
        }
        dec_uses(meta, sp.op, ops, spans, words, def_inst, use_count, dead, work);
    }
}
