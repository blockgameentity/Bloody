//! Dead-store elimination across blocks for non-escaped `Function` variables.
//!
//! Uses dense `bound`-indexed label tables, compact per-function memory event
//! streams, immediate zero-load store elimination, per-function dirty skipping
//! across rounds, and reused flat `nb * words` bitset buffers (one single CFG
//! worklist traversal per function, with a register-only fast path for
//! `words == 1`).

use crate::ops::Op;

use super::Meta;
use super::info::{Inst, OpInfo, for_each_id_pos};

const NONE: u32 = u32::MAX;
const STORE_FLAG: u32 = 0x8000_0000;

/// Compact record of one live `OpLoad` or `OpStore` to a `simple_var`.
#[derive(Clone, Copy)]
struct MemEvent {
    inst: u32,
    block: u32,
    var: u32, // dense index into `sc.vars` (plus STORE_FLAG for stores)
}

/// Reusable scratch buffers across the repeated [`dead_stores`] rounds.
#[derive(Default)]
pub(super) struct LivenessScratch {
    dense: Vec<u32>,
    label_block: Vec<u32>,
    labels: Vec<u32>,
    vars: Vec<u32>,
    var_has_load: Vec<bool>,
    var_has_store: Vec<bool>,
    var_active: Vec<u32>,
    events: Vec<MemEvent>,
    term_inst: Vec<u32>,
    gen_: Vec<u64>,
    kill: Vec<u64>,
    live_out: Vec<u64>,
    block_in: Vec<u64>,
    live: Vec<u64>,
    has_gen: Vec<u32>,
    gen_epoch: u32,
    pred_cnt: Vec<u32>,
    pred_off: Vec<u32>,
    pred_dst: Vec<u32>,
    pred_cur: Vec<u32>,
    queued: Vec<u32>,
    queued_epoch: u32,
    work: Vec<u32>,
    skip_fn: Vec<u32>,
    skip_ready: bool,
}

/// The store instructions that no later load can observe.
#[allow(clippy::too_many_arguments)]
pub(super) fn dead_stores(
    meta: &Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    simple_var: &[bool],
    in_ext_fn: &[bool],
    func_buf: &[u32],
    dead: &[bool],
    scratch: &mut LivenessScratch,
    out: &mut Vec<usize>,
) {
    out.clear();
    if scratch.dense.len() < meta.bound {
        scratch.dense.resize(meta.bound, NONE);
        scratch.label_block.resize(meta.bound, NONE);
    }
    let mut at = 0usize;
    let mut fn_idx = 0usize;
    while at < insts.len() {
        if u32::from(insts[at].op) != Op::Function as u32 {
            at += 1;
            continue;
        }
        let mut end = at;
        while end < insts.len() && u32::from(insts[end].op) != Op::FunctionEnd as u32 {
            end += 1;
        }
        if scratch.skip_ready && fn_idx < scratch.skip_fn.len() && scratch.skip_fn[fn_idx] != 0 {
            at = end + 1;
            fn_idx += 1;
            continue;
        }
        let before = out.len();
        if in_ext_fn[at] {
            function_dead_stores(
                meta, insts, infos, simple_var, func_buf, dead, at, end, scratch, out,
            );
        }
        let found = out.len() > before;
        if !scratch.skip_ready {
            if scratch.skip_fn.len() <= fn_idx {
                scratch.skip_fn.resize(fn_idx + 1, 0);
            }
            scratch.skip_fn[fn_idx] = u32::from(!found);
        } else if !found && fn_idx < scratch.skip_fn.len() {
            scratch.skip_fn[fn_idx] = 1;
        }
        at = end + 1;
        fn_idx += 1;
    }
    scratch.skip_ready = true;
}

#[allow(clippy::too_many_arguments)]
fn function_dead_stores(
    meta: &Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    simple_var: &[bool],
    func_buf: &[u32],
    dead: &[bool],
    start: usize,
    end: usize,
    sc: &mut LivenessScratch,
    out: &mut Vec<usize>,
) {
    sc.labels.clear();
    sc.vars.clear();
    sc.var_has_load.clear();
    sc.var_has_store.clear();
    sc.events.clear();
    sc.term_inst.clear();

    let mut cur_blk = NONE;
    let mut last_live_inst = NONE;
    for (i, &inst) in insts.iter().enumerate().take(end).skip(start) {
        let op = u32::from(inst.op);
        if op == Op::Label as u32 {
            if cur_blk != NONE {
                sc.term_inst.push(last_live_inst);
            }
            let label = func_buf[inst.offset as usize + 1];
            cur_blk = sc.labels.len() as u32;
            if (label as usize) < meta.bound {
                sc.label_block[label as usize] = cur_blk;
            }
            sc.labels.push(label);
            last_live_inst = NONE;
            continue;
        }
        if dead[i] {
            continue;
        }
        last_live_inst = i as u32;
        if op == Op::Load as u32 || op == Op::Store as u32 {
            let ops = inst.ops(func_buf);
            let is_store = op == Op::Store as u32;
            let ptr = if is_store { ops.first() } else { ops.get(2) };
            if let Some(&ptr) = ptr {
                let p = ptr as usize;
                if p < meta.bound && simple_var[p] && cur_blk != NONE {
                    let mut d = sc.dense[p];
                    if d == NONE {
                        d = sc.vars.len() as u32;
                        sc.dense[p] = d;
                        sc.vars.push(ptr);
                        sc.var_has_load.push(false);
                        sc.var_has_store.push(false);
                    }
                    if is_store {
                        sc.var_has_store[d as usize] = true;
                        sc.events.push(MemEvent { inst: i as u32, block: cur_blk, var: d | STORE_FLAG });
                    } else {
                        sc.var_has_load[d as usize] = true;
                        sc.events.push(MemEvent { inst: i as u32, block: cur_blk, var: d });
                    }
                }
            }
        }
    }
    if cur_blk != NONE {
        sc.term_inst.push(last_live_inst);
    }

    let nb = sc.labels.len();
    let nv = sc.vars.len();
    if nv == 0 || nb == 0 {
        cleanup_dense(sc);
        return;
    }

    // Partition variables: stores with NO loads are dead immediately;
    // only variables with BOTH a load and a store enter CFG liveness.
    sc.var_active.clear();
    sc.var_active.resize(nv, NONE);
    let mut active_n = 0u32;
    let mut any_zero_load_store = false;
    for d in 0..nv {
        if sc.var_has_store[d] {
            if sc.var_has_load[d] {
                sc.var_active[d] = active_n;
                active_n += 1;
            } else {
                any_zero_load_store = true;
            }
        }
    }
    if any_zero_load_store {
        for ev in &sc.events {
            if ev.var & STORE_FLAG != 0 {
                let d = (ev.var & !STORE_FLAG) as usize;
                if !sc.var_has_load[d] {
                    out.push(ev.inst as usize);
                }
            }
        }
    }
    if active_n == 0 {
        cleanup_dense(sc);
        return;
    }

    // Build flat CSR predecessor arrays directly from block terminators.
    sc.pred_cnt.clear();
    sc.pred_cnt.resize(nb, 0);
    for &ti in &sc.term_inst {
        if ti == NONE {
            continue;
        }
        let i = ti as usize;
        let op = u32::from(insts[i].op);
        if op == Op::Branch as u32
            || op == Op::BranchConditional as u32
            || op == Op::Switch as u32
        {
            let ops = insts[i].ops(func_buf);
            for_each_id_pos(infos[i], ops, &meta.res_type, &meta.int_width, |idx| {
                let lbl = ops[idx] as usize;
                if lbl < meta.bound {
                    let t = sc.label_block[lbl];
                    if t != NONE {
                        sc.pred_cnt[t as usize] += 1;
                    }
                }
            });
        }
    }
    sc.pred_off.resize(nb + 1, 0);
    sc.pred_off[0] = 0;
    for b in 0..nb {
        sc.pred_off[b + 1] = sc.pred_off[b] + sc.pred_cnt[b];
    }
    let ne = sc.pred_off[nb] as usize;
    sc.pred_dst.resize(ne, 0);
    sc.pred_cur.clear();
    sc.pred_cur.extend_from_slice(&sc.pred_off[..nb]);
    for (b, &ti) in sc.term_inst.iter().enumerate() {
        if ti == NONE {
            continue;
        }
        let i = ti as usize;
        let op = u32::from(insts[i].op);
        if op == Op::Branch as u32
            || op == Op::BranchConditional as u32
            || op == Op::Switch as u32
        {
            let ops = insts[i].ops(func_buf);
            for_each_id_pos(infos[i], ops, &meta.res_type, &meta.int_width, |idx| {
                let lbl = ops[idx] as usize;
                if lbl < meta.bound {
                    let t = sc.label_block[lbl];
                    if t != NONE {
                        let pi = sc.pred_cur[t as usize] as usize;
                        sc.pred_cur[t as usize] += 1;
                        sc.pred_dst[pi] = b as u32;
                    }
                }
            });
        }
    }

    let words = (active_n as usize).div_ceil(64);
    let cells = nb * words;
    if sc.gen_.len() < cells {
        sc.gen_.resize(cells, 0);
        sc.kill.resize(cells, 0);
        sc.live_out.resize(cells, 0);
    }
    sc.gen_[..cells].fill(0);
    sc.kill[..cells].fill(0);
    sc.live_out[..cells].fill(0);
    if sc.has_gen.len() < nb {
        sc.has_gen.resize(nb, 0);
        sc.queued.resize(nb, 0);
    }
    sc.gen_epoch = sc.gen_epoch.wrapping_add(1);
    if sc.gen_epoch == 0 {
        sc.has_gen[..nb].fill(0);
        sc.gen_epoch = 1;
    }
    let gep = sc.gen_epoch;
    sc.queued_epoch = sc.queued_epoch.wrapping_add(1);
    if sc.queued_epoch == 0 {
        sc.queued[..nb].fill(0);
        sc.queued_epoch = 1;
    }
    let qep = sc.queued_epoch;

    // Populate gen/kill in one forward pass over compact memory events.
    for ev in &sc.events {
        let a = sc.var_active[(ev.var & !STORE_FLAG) as usize];
        if a == NONE {
            continue;
        }
        let b = ev.block as usize;
        let row = b * words;
        let w = (a / 64) as usize;
        let m = 1u64 << (a & 63);
        if ev.var & STORE_FLAG != 0 {
            sc.kill[row + w] |= m;
        } else if sc.kill[row + w] & m == 0 {
            sc.gen_[row + w] |= m;
            sc.has_gen[b] = gep;
        }
    }

    // Seed backward worklist with blocks that have non-empty gen (popping high->low converges fast).
    sc.work.clear();
    for b in 0..nb {
        if sc.has_gen[b] == gep && sc.pred_off[b] < sc.pred_off[b + 1] {
            sc.queued[b] = qep;
            sc.work.push(b as u32);
        }
    }

    if words == 1 {
        while let Some(bu) = sc.work.pop() {
            let b = bu as usize;
            sc.queued[b] = 0;
            let block_in = sc.gen_[b] | (sc.live_out[b] & !sc.kill[b]);
            if block_in == 0 {
                continue;
            }
            for &pu in &sc.pred_dst[sc.pred_off[b] as usize..sc.pred_off[b + 1] as usize] {
                let p = pu as usize;
                let prev = sc.live_out[p];
                if block_in & !prev != 0 {
                    sc.live_out[p] = prev | block_in;
                    if sc.queued[p] != qep {
                        sc.queued[p] = qep;
                        sc.work.push(pu);
                    }
                }
            }
        }
        let mut cur_b = usize::MAX;
        let mut live = 0u64;
        for ev in sc.events.iter().rev() {
            let a = sc.var_active[(ev.var & !STORE_FLAG) as usize];
            if a == NONE {
                continue;
            }
            let b = ev.block as usize;
            if b != cur_b {
                cur_b = b;
                live = sc.live_out[b];
            }
            let m = 1u64 << (a & 63);
            if ev.var & STORE_FLAG != 0 {
                if live & m == 0 {
                    out.push(ev.inst as usize);
                } else {
                    live &= !m;
                }
            } else {
                live |= m;
            }
        }
    } else {
        if sc.block_in.len() < words {
            sc.block_in.resize(words, 0);
            sc.live.resize(words, 0);
        }
        let ran_blood = if words >= 3 && victory_blood::spirv_opt_v10::enabled() {
            let init_len = sc.work.len();
            if sc.work.len() < nb {
                sc.work.resize(nb, 0);
            }
            let ok = victory_blood::spirv_opt_v10::liveness_fixpoint(
                nb,
                words,
                &sc.pred_off,
                &sc.pred_dst,
                &sc.gen_,
                &sc.kill,
                &mut sc.live_out,
                &mut sc.block_in,
                &mut sc.queued,
                qep,
                &mut sc.work,
                init_len,
            );
            if ok {
                sc.work.clear();
                true
            } else {
                sc.work.truncate(init_len);
                false
            }
        } else {
            false
        };
        if !ran_blood {
            while let Some(bu) = sc.work.pop() {
                let b = bu as usize;
                sc.queued[b] = 0;
                let brow = b * words;
                let ps = sc.pred_off[b] as usize;
                let pe = sc.pred_off[b + 1] as usize;
                for w in 0..words {
                    sc.block_in[w] = sc.gen_[brow + w] | (sc.live_out[brow + w] & !sc.kill[brow + w]);
                }
                for &pu in &sc.pred_dst[ps..pe] {
                    let p = pu as usize;
                    let prow = p * words;
                    let mut grew = false;
                    for w in 0..words {
                        let nw = sc.block_in[w];
                        let prev = sc.live_out[prow + w];
                        if nw & !prev != 0 {
                            sc.live_out[prow + w] = prev | nw;
                            grew = true;
                        }
                    }
                    if grew && sc.queued[p] != qep {
                        sc.queued[p] = qep;
                        sc.work.push(pu);
                    }
                }
            }
        }
        let mut cur_b = usize::MAX;
        for ev in sc.events.iter().rev() {
            let a = sc.var_active[(ev.var & !STORE_FLAG) as usize];
            if a == NONE {
                continue;
            }
            let b = ev.block as usize;
            if b != cur_b {
                cur_b = b;
                let brow = b * words;
                sc.live[..words].copy_from_slice(&sc.live_out[brow..brow + words]);
            }
            let w = (a / 64) as usize;
            let m = 1u64 << (a & 63);
            if ev.var & STORE_FLAG != 0 {
                if sc.live[w] & m == 0 {
                    out.push(ev.inst as usize);
                } else {
                    sc.live[w] &= !m;
                }
            } else {
                sc.live[w] |= m;
            }
        }
    }

    cleanup_dense(sc);
}

#[inline]
fn cleanup_dense(sc: &mut LivenessScratch) {
    for &v in &sc.vars {
        sc.dense[v as usize] = NONE;
    }
    for &lbl in &sc.labels {
        if (lbl as usize) < sc.label_block.len() {
            sc.label_block[lbl as usize] = NONE;
        }
    }
}
