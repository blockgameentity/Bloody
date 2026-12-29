//! CFG construction, dominators, pure-ALU DCE, and exact backward-liveness
//! dead-store elimination for [`super::fn_mem_opt`].

use std::collections::VecDeque;

use victory_spirv::opt::defined_id_index;

use super::fn_mem_opt::visit_uses_sw;
use super::reg_opt_meta::{
    Meta, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOAD, OP_STORE, OP_SWITCH, OP_VARIABLE, Span,
    is_pure_op,
};

/// Summary statistics from [`super::fn_mem_opt::run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) fwd_loads: usize,
    pub(super) red_stores: usize,
    pub(super) dead_stores: usize,
    pub(super) dead_vars: usize,
}

#[allow(clippy::type_complexity)]
pub(super) fn build_cfg(
    blocks: &[(usize, usize)],
    label_to_blk: &[u32],
    spans: &[Span],
    words: &[u32],
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<u32>, Vec<u32>) {
    let nb = blocks.len();
    let mut succ = vec![Vec::new(); nb];
    let mut preds = vec![Vec::new(); nb];
    for (b, &(bs, be)) in blocks.iter().enumerate() {
        if bs >= be {
            continue;
        }
        let sp = spans[be - 1];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        let mut add = |tgt: u32| {
            let tu = tgt as usize;
            if tu < label_to_blk.len() {
                let t = label_to_blk[tu];
                if t != u32::MAX {
                    let ti = t as usize;
                    if !succ[b].contains(&ti) {
                        succ[b].push(ti);
                        preds[ti].push(b);
                    }
                }
            }
        };
        if sp.op == OP_BRANCH && !ops.is_empty() {
            add(ops[0]);
        } else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
            add(ops[1]);
            add(ops[2]);
        } else if sp.op == OP_SWITCH && ops.len() >= 2 {
            add(ops[1]);
            for pair in ops[2..].as_chunks::<2>().0.iter() {
                add(pair[1]);
            }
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
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
        while a != b {
            while rpo_pos[a] > rpo_pos[b] {
                a = idom[a];
            }
            while rpo_pos[b] > rpo_pos[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut chg = true;
    while chg {
        chg = false;
        for &b in post.iter().skip(1) {
            let mut ni = usize::MAX;
            for &p in &preds[b] {
                if idom[p] != usize::MAX {
                    ni = if ni == usize::MAX { p } else { intersect(p, ni, &idom) };
                }
            }
            if ni != usize::MAX && idom[b] != ni {
                idom[b] = ni;
                chg = true;
            }
        }
    }
    // Build Euler tour (tin, tout) on the dominator tree for O(1) dominance queries.
    let mut dom_head = vec![u32::MAX; nb];
    let mut dom_next = vec![u32::MAX; nb];
    for b in 1..nb {
        let p = idom[b];
        if p != usize::MAX && p != b {
            dom_next[b] = dom_head[p];
            dom_head[p] = b as u32;
        }
    }
    let mut tin = vec![u32::MAX; nb];
    let mut tout = vec![0u32; nb];
    let mut t = 1u32;
    let mut dstack = vec![(0usize, dom_head[0])];
    tin[0] = 0;
    while let Some((u, child)) = dstack.last_mut() {
        if *child != u32::MAX {
            let c = *child as usize;
            *child = dom_next[c];
            tin[c] = t;
            t += 1;
            dstack.push((c, dom_head[c]));
        } else {
            tout[*u] = t;
            dstack.pop();
        }
    }
    (succ, preds, post, rpo_pos, idom, tin, tout)
}

#[inline]
pub(super) fn dominates(tin: &[u32], tout: &[u32], a: usize, b: usize) -> bool {
    let ta = tin[a];
    let tb = tin[b];
    ta != u32::MAX && tb != u32::MAX && ta <= tb && tb < tout[a]
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dce_and_dse(
    meta: &Meta,
    simple_var: &[bool],
    is_fn_var: &[bool],
    allow_dse: bool,
    blocks: &[(usize, usize)],
    succ: &[Vec<usize>],
    preds: &[Vec<usize>],
    _rpo: &[usize],
    var_dense: &[u32],
    nv: usize,
    fs: usize,
    fe: usize,
    spans: &[Span],
    words: &[u32],
    dead: &mut [bool],
    def_inst: &mut [usize],
    use_count: &mut [u32],
    load_count: &mut [u32],
    dse_t: &mut (Vec<u32>, Vec<u32>, Vec<u32>),
    csr: Option<&super::fn_mem_opt::blood::FmoCsr>,
    stats: &mut Stats,
) -> bool {
    for &id in &dse_t.0 { def_inst[id as usize] = usize::MAX; }
    dse_t.0.clear();
    for &id in &dse_t.1 { use_count[id as usize] = 0; }
    dse_t.1.clear();
    for &id in &dse_t.2 { load_count[id as usize] = 0; }
    dse_t.2.clear();
    let bound = meta.bound;
    for idx in fs + 1..fe {
        if dead[idx] {
            continue;
        }
        let sp = spans[idx];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if let Some(Some(1)) = defined_id_index(sp.op as u16)
            && let Some(&id) = ops.get(1)
            && (id as usize) < bound
        {
            if def_inst[id as usize] == usize::MAX { dse_t.0.push(id); }
            def_inst[id as usize] = idx;
        }
        if sp.op == OP_LOAD && ops.len() >= 3 && (ops[2] as usize) < bound {
            if load_count[ops[2] as usize] == 0 { dse_t.2.push(ops[2]); }
            load_count[ops[2] as usize] += 1;
        }
        visit_uses_sw(sp.op, ops, |u| {
            if (u as usize) < bound {
                if use_count[u as usize] == 0 { dse_t.1.push(u); }
                use_count[u as usize] += 1;
            }
        });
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
            && (id as usize) < bound
            && use_count[id as usize] == 0
            && is_pure_op(meta, sp.op, ops)
        {
            work.push_back(idx);
        }
    }
    let mut any = false;
    let drain = |work: &mut VecDeque<usize>,
                 use_count: &mut [u32],
                 load_count: &mut [u32],
                 dead: &mut [bool],
                 any: &mut bool| {
        while let Some(idx) = work.pop_front() {
            if dead[idx] {
                continue;
            }
            dead[idx] = true;
            *any = true;
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if sp.op == OP_LOAD
                && ops.len() >= 3
                && (ops[2] as usize) < bound
                && load_count[ops[2] as usize] > 0
            {
                load_count[ops[2] as usize] -= 1;
            }
            visit_uses_sw(sp.op, ops, |u| {
                let uid = u as usize;
                if uid < bound && use_count[uid] > 0 {
                    use_count[uid] -= 1;
                    if use_count[uid] == 0 && def_inst[uid] != usize::MAX && !dead[def_inst[uid]] {
                        let di = def_inst[uid];
                        let dsp = spans[di];
                        if is_pure_op(meta, dsp.op, &words[dsp.start + 1..dsp.start + dsp.words]) {
                            work.push_back(di);
                        }
                    }
                }
            });
        }
    };
    drain(&mut work, use_count, load_count, dead, &mut any);
    if !allow_dse || nv == 0 {
        return any;
    }
    let nb = blocks.len();
    let wlen = nv.div_ceil(64);
    let mut gen_live = vec![0u64; nb * wlen];
    let mut kill = vec![0u64; nb * wlen];
    let mut live_in = vec![0u64; nb * wlen];
    let mut live = vec![0u64; wlen];
    let mut dirty = vec![true; nb];
    let mut next_dirty = vec![false; nb];
    let mut dirty_u8 = vec![1u8; nb];
    let mut next_dirty_u8 = vec![0u8; nb];
    for _ in 0..4 {
        gen_live.fill(0);
        kill.fill(0);
        for (b, &(bs, be)) in blocks.iter().enumerate() {
            let off = b * wlen;
            for idx in bs..be {
                if dead[idx] {
                    continue;
                }
                let sp = spans[idx];
                let ops = &words[sp.start + 1..sp.start + sp.words];
                if sp.op == OP_LOAD && ops.len() >= 3 {
                    let pu = ops[2] as usize;
                    if pu < bound && var_dense[pu] != u32::MAX {
                        let d = var_dense[pu] as usize;
                        let (w, m) = (d / 64, 1u64 << (d % 64));
                        if kill[off + w] & m == 0 {
                            gen_live[off + w] |= m;
                        }
                    }
                } else if sp.op == OP_STORE && !ops.is_empty() {
                    let pu = ops[0] as usize;
                    if pu < bound && var_dense[pu] != u32::MAX {
                        let d = var_dense[pu] as usize;
                        kill[off + d / 64] |= 1u64 << (d % 64);
                    }
                }
            }
        }
        let ran_v8 = csr.is_some_and(|c| {
            super::fn_mem_opt::blood::dse_live_fixpoint(
                c, nb, wlen, &gen_live, &kill, &mut live_in, &mut dirty_u8, &mut next_dirty_u8,
            )
        });
        if !ran_v8 {
            live_in.fill(0);
            dirty.fill(true);
            let mut chg = true;
            while chg {
                chg = false;
                next_dirty.fill(false);
                for b in (0..nb).rev() {
                    if !dirty[b] { continue; }
                    let off = b * wlen;
                    let mut b_chg = false;
                    for w in 0..wlen {
                        let mut out_w = 0u64;
                        for &s in &succ[b] { out_w |= live_in[s * wlen + w]; }
                        let v = gen_live[off + w] | (out_w & !kill[off + w]);
                        if v != live_in[off + w] { live_in[off + w] = v; b_chg = true; }
                    }
                    if b_chg {
                        chg = true;
                        for &p in &preds[b] { next_dirty[p] = true; }
                    }
                }
                std::mem::swap(&mut dirty, &mut next_dirty);
            }
        }
        let mut killed = false;
        for (b, &(bs, be)) in blocks.iter().enumerate() {
            live.fill(0);
            for &s in &succ[b] {
                let soff = s * wlen;
                for w in 0..wlen {
                    live[w] |= live_in[soff + w];
                }
            }
            for idx in (bs..be).rev() {
                if dead[idx] {
                    continue;
                }
                let sp = spans[idx];
                let ops = &words[sp.start + 1..sp.start + sp.words];
                if sp.op == OP_STORE && !ops.is_empty() {
                    let pu = ops[0] as usize;
                    if pu < bound && var_dense[pu] != u32::MAX {
                        let d = var_dense[pu] as usize;
                        if (live[d / 64] >> (d % 64)) & 1 == 0 {
                            dead[idx] = true;
                            stats.dead_stores += 1;
                            killed = true;
                            any = true;
                            visit_uses_sw(sp.op, ops, |u| {
                                let uid = u as usize;
                                if uid < bound && use_count[uid] > 0 {
                                    use_count[uid] -= 1;
                                    if use_count[uid] == 0
                                        && def_inst[uid] != usize::MAX
                                        && !dead[def_inst[uid]]
                                    {
                                        let di = def_inst[uid];
                                        let dsp = spans[di];
                                        if is_pure_op(
                                            meta,
                                            dsp.op,
                                            &words[dsp.start + 1..dsp.start + dsp.words],
                                        ) {
                                            work.push_back(di);
                                        }
                                    }
                                }
                            });
                        } else {
                            live[d / 64] &= !(1u64 << (d % 64));
                        }
                    }
                } else if sp.op == OP_LOAD && ops.len() >= 3 {
                    let pu = ops[2] as usize;
                    if pu < bound && var_dense[pu] != u32::MAX {
                        let d = var_dense[pu] as usize;
                        live[d / 64] |= 1u64 << (d % 64);
                    }
                }
            }
        }
        if !killed {
            break;
        }
        drain(&mut work, use_count, load_count, dead, &mut any);
    }
    for idx in fs + 1..fe {
        if dead[idx] || spans[idx].op != OP_VARIABLE {
            continue;
        }
        let ops = &words[spans[idx].start + 1..spans[idx].start + spans[idx].words];
        if ops.len() >= 2
            && (ops[1] as usize) < bound
            && is_fn_var[ops[1] as usize]
            && simple_var[ops[1] as usize]
            && load_count[ops[1] as usize] == 0
            && use_count[ops[1] as usize] == 0
        {
            dead[idx] = true;
            stats.dead_vars += 1;
            any = true;
        }
    }
    any
}
