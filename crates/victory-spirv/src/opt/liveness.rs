//! Dead-store elimination across blocks for non-escaped `Function` variables.
//!
//! The emitter keeps every console register in a `Function` variable. Within a
//! block `pass_forward_and_fold` already forwards a stored value to the loads
//! that follow it, but the store stays for the other blocks, and most of those
//! stores are never read again: the register is overwritten on every path
//! before anything loads it, or the shader ends first. A plain liveness
//! analysis over the function's CFG finds them: a store to a variable that is
//! not live afterwards is dropped, and the value (with its bitcasts) goes with
//! it in the DCE that follows. Fewer variables live across the 1,000-block
//! functions the lighting kernels are also fewer phis for the driver to place
//! when it promotes the variables to registers.
//!
//! Only whole-variable `OpLoad`/`OpStore` of variables nothing else names
//! (`simple_var`) take part, in functions with external effects, as everywhere
//! in this module.

use crate::ops::Op;

use super::Meta;
use super::info::{Inst, OpInfo, for_each_id_pos};

const NONE: u32 = u32::MAX;

/// One basic block: instruction range `[first, end)` into the instruction list.
struct Block {
    first: usize,
    end: usize,
}

/// Reusable scratch buffers across the repeated [`dead_stores`] rounds.
#[derive(Default)]
pub(super) struct LivenessScratch {
    dense: Vec<u32>,
    label_block: rustc_hash::FxHashMap<u32, usize>,
    vars: Vec<u32>,
    blocks: Vec<Block>,
    gen_: Vec<u64>,
    kill: Vec<u64>,
    live_out: Vec<u64>,
    block_in: Vec<u64>,
    live: Vec<u64>,
    succ_cnt: Vec<u32>,
    pred_cnt: Vec<u32>,
    succ_off: Vec<u32>,
    pred_off: Vec<u32>,
    succ_dst: Vec<u32>,
    pred_dst: Vec<u32>,
    cur: Vec<u32>,
    pred_cur: Vec<u32>,
    queued: Vec<bool>,
    work: Vec<usize>,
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
    }
    let mut at = 0usize;
    while at < insts.len() {
        if u32::from(insts[at].op) != Op::Function as u32 {
            at += 1;
            continue;
        }
        let mut end = at;
        while end < insts.len() && u32::from(insts[end].op) != Op::FunctionEnd as u32 {
            end += 1;
        }
        if in_ext_fn[at] {
            function_dead_stores(
                meta, insts, infos, simple_var, func_buf, dead, at, end, scratch, out,
            );
        }
        at = end + 1;
    }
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
    sc.blocks.clear();
    sc.label_block.clear();
    sc.vars.clear();

    for i in start..end {
        let inst = insts[i];
        let op = u32::from(inst.op);
        if op == Op::Label as u32 {
            if let Some(last) = sc.blocks.last_mut() {
                last.end = i;
            }
            let label = func_buf[inst.offset as usize + 1];
            sc.label_block.insert(label, sc.blocks.len());
            sc.blocks.push(Block { first: i + 1, end });
        } else if !dead[i] && (op == Op::Load as u32 || op == Op::Store as u32) {
            let ops = inst.ops(func_buf);
            let ptr = if op == Op::Load as u32 { ops.get(2) } else { ops.first() };
            if let Some(&ptr) = ptr
                && (ptr as usize) < meta.bound
                && simple_var[ptr as usize]
                && sc.dense[ptr as usize] == NONE
            {
                sc.dense[ptr as usize] = sc.vars.len() as u32;
                sc.vars.push(ptr);
            }
        }
    }
    let nv = sc.vars.len();
    let nb = sc.blocks.len();
    if nv == 0 || nb == 0 {
        for &v in &sc.vars {
            sc.dense[v as usize] = NONE;
        }
        return;
    }

    let words = nv.div_ceil(64);
    sc.gen_.clear();
    sc.gen_.resize(nb * words, 0);
    sc.kill.clear();
    sc.kill.resize(nb * words, 0);
    sc.succ_cnt.clear();
    sc.succ_cnt.resize(nb, 0);
    sc.pred_cnt.clear();
    sc.pred_cnt.resize(nb, 0);

    // First pass over blocks: gen/kill and edge counts.
    for (b, block) in sc.blocks.iter().enumerate() {
        let row = b * words;
        for i in block.first..block.end {
            if dead[i] {
                continue;
            }
            let inst = insts[i];
            let op = u32::from(inst.op);
            let ops = inst.ops(func_buf);
            if op == Op::Load as u32 && ops.len() >= 3 {
                let p = ops[2] as usize;
                if p < meta.bound && sc.dense[p] != NONE {
                    let d = sc.dense[p] as usize;
                    let (w, m) = (d / 64, 1u64 << (d % 64));
                    if sc.kill[row + w] & m == 0 {
                        sc.gen_[row + w] |= m;
                    }
                }
            } else if op == Op::Store as u32 && !ops.is_empty() {
                let p = ops[0] as usize;
                if p < meta.bound && sc.dense[p] != NONE {
                    let d = sc.dense[p] as usize;
                    sc.kill[row + d / 64] |= 1u64 << (d % 64);
                }
            } else if op == Op::Branch as u32
                || op == Op::BranchConditional as u32
                || op == Op::Switch as u32
            {
                for_each_id_pos(infos[i], ops, &meta.res_type, &meta.int_width, |idx| {
                    if let Some(&t) = sc.label_block.get(&ops[idx]) {
                        sc.succ_cnt[b] += 1;
                        sc.pred_cnt[t] += 1;
                    }
                });
            }
        }
    }

    // Build flat CSR succ/pred arrays.
    sc.succ_off.resize(nb + 1, 0);
    sc.pred_off.resize(nb + 1, 0);
    sc.succ_off[0] = 0;
    sc.pred_off[0] = 0;
    for b in 0..nb {
        sc.succ_off[b + 1] = sc.succ_off[b] + sc.succ_cnt[b];
        sc.pred_off[b + 1] = sc.pred_off[b] + sc.pred_cnt[b];
    }
    let ne = sc.succ_off[nb] as usize;
    sc.succ_dst.resize(ne, 0);
    sc.pred_dst.resize(ne, 0);
    sc.cur.clear();
    sc.cur.extend_from_slice(&sc.succ_off[..nb]);
    sc.pred_cur.clear();
    sc.pred_cur.extend_from_slice(&sc.pred_off[..nb]);
    for (b, block) in sc.blocks.iter().enumerate() {
        if block.first >= block.end {
            continue;
        }
        let i = block.end - 1;
        if dead[i] {
            continue;
        }
        let op = u32::from(insts[i].op);
        if op == Op::Branch as u32
            || op == Op::BranchConditional as u32
            || op == Op::Switch as u32
        {
            let ops = insts[i].ops(func_buf);
            for_each_id_pos(infos[i], ops, &meta.res_type, &meta.int_width, |idx| {
                if let Some(&t) = sc.label_block.get(&ops[idx]) {
                    let si = sc.cur[b] as usize;
                    sc.cur[b] += 1;
                    sc.succ_dst[si] = t as u32;
                    let pi = sc.pred_cur[t] as usize;
                    sc.pred_cur[t] += 1;
                    sc.pred_dst[pi] = b as u32;
                }
            });
        }
    }

    // Backward worklist fixed point: live_in(b) = gen(b) | (live_out(b) & !kill(b)).
    sc.live_out.clear();
    sc.live_out.resize(nb * words, 0);
    sc.block_in.resize(words, 0);
    sc.queued.clear();
    sc.queued.resize(nb, true);
    sc.work.clear();
    sc.work.extend(0..nb);
    while let Some(b) = sc.work.pop() {
        sc.queued[b] = false;
        let ps = sc.pred_off[b] as usize;
        let pe = sc.pred_off[b + 1] as usize;
        if ps == pe {
            continue;
        }
        let brow = b * words;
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
            if grew && !sc.queued[p] {
                sc.queued[p] = true;
                sc.work.push(p);
            }
        }
    }

    // Backward scan of each block from its live_out finds dead stores.
    sc.live.resize(words, 0);
    for (b, block) in sc.blocks.iter().enumerate() {
        let brow = b * words;
        sc.live.copy_from_slice(&sc.live_out[brow..brow + words]);
        for i in (block.first..block.end).rev() {
            if dead[i] {
                continue;
            }
            let inst = insts[i];
            let op = u32::from(inst.op);
            let ops = inst.ops(func_buf);
            if op == Op::Store as u32 && !ops.is_empty() {
                let p = ops[0] as usize;
                if p < meta.bound && sc.dense[p] != NONE {
                    let d = sc.dense[p] as usize;
                    if (sc.live[d / 64] >> (d % 64)) & 1 == 0 {
                        out.push(i);
                    } else {
                        sc.live[d / 64] &= !(1u64 << (d % 64));
                    }
                }
            } else if op == Op::Load as u32 && ops.len() >= 3 {
                let p = ops[2] as usize;
                if p < meta.bound && sc.dense[p] != NONE {
                    let d = sc.dense[p] as usize;
                    sc.live[d / 64] |= 1u64 << (d % 64);
                }
            }
        }
    }

    for &v in &sc.vars {
        sc.dense[v as usize] = NONE;
    }
}
