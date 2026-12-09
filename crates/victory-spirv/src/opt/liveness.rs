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

use rustc_hash::FxHashMap;

use crate::ops::Op;

use super::Meta;
use super::info::{Inst, OpInfo, for_each_id_pos};

const NONE: u32 = u32::MAX;

/// One basic block: instruction range `[first, end)` into the instruction list.
struct Block {
    first: usize,
    end: usize,
}

/// The store instructions that no later load can observe.
pub(super) fn dead_stores(
    meta: &Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    simple_var: &[bool],
    in_ext_fn: &[bool],
    func_buf: &[u32],
    dead: &[bool],
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut dense = vec![NONE; meta.bound];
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
                meta, insts, infos, simple_var, func_buf, dead, at, end, &mut dense, &mut out,
            );
        }
        at = end + 1;
    }
    out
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
    dense: &mut [u32],
    out: &mut Vec<usize>,
) {
    // The blocks, and the variables that take part.
    let mut blocks: Vec<Block> = Vec::new();
    let mut label_block: FxHashMap<u32, usize> = FxHashMap::default();
    let mut vars: Vec<u32> = Vec::new();
    for i in start..end {
        let inst = insts[i];
        let op = u32::from(inst.op);
        if op == Op::Label as u32 {
            if let Some(last) = blocks.last_mut() {
                last.end = i;
            }
            let label = func_buf[inst.offset as usize + 1];
            label_block.insert(label, blocks.len());
            blocks.push(Block { first: i + 1, end });
        } else if !dead[i] && (op == Op::Load as u32 || op == Op::Store as u32) {
            let ops = inst.ops(func_buf);
            let ptr = if op == Op::Load as u32 {
                ops.get(2)
            } else {
                ops.first()
            };
            if let Some(&ptr) = ptr
                && (ptr as usize) < meta.bound
                && simple_var[ptr as usize]
                && dense[ptr as usize] == NONE
            {
                dense[ptr as usize] = vars.len() as u32;
                vars.push(ptr);
            }
        }
    }
    if vars.is_empty() || blocks.is_empty() {
        for &v in &vars {
            dense[v as usize] = NONE;
        }
        return;
    }
    let words = vars.len().div_ceil(64);
    let nb = blocks.len();
    let mut gen_ = vec![0u64; nb * words];
    let mut kill = vec![0u64; nb * words];
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (b, block) in blocks.iter().enumerate() {
        for i in block.first..block.end {
            if dead[i] {
                continue;
            }
            let inst = insts[i];
            let op = u32::from(inst.op);
            let ops = inst.ops(func_buf);
            if op == Op::Load as u32 && ops.len() >= 3 {
                if (ops[2] as usize) < meta.bound && dense[ops[2] as usize] != NONE {
                    let d = dense[ops[2] as usize];
                    let (w, m) = (d as usize / 64, 1u64 << (d % 64));
                    if kill[b * words + w] & m == 0 {
                        gen_[b * words + w] |= m;
                    }
                }
            } else if op == Op::Store as u32 && !ops.is_empty() {
                if (ops[0] as usize) < meta.bound && dense[ops[0] as usize] != NONE {
                    let d = dense[ops[0] as usize] as usize;
                    kill[b * words + d / 64] |= 1u64 << (d % 64);
                }
            } else if op == Op::Branch as u32
                || op == Op::BranchConditional as u32
                || op == Op::Switch as u32
            {
                for_each_id_pos(infos[i], ops, &meta.res_type, &meta.int_width, |idx| {
                    if let Some(&t) = label_block.get(&ops[idx]) {
                        succ[b].push(t);
                    }
                });
            }
        }
    }
    // live_in = gen | (live_out & !kill), to a fixed point, sweeping backwards.
    let mut live_in = vec![0u64; nb * words];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..nb).rev() {
            for w in 0..words {
                let mut out_w = 0u64;
                for &s in &succ[b] {
                    out_w |= live_in[s * words + w];
                }
                let v = gen_[b * words + w] | (out_w & !kill[b * words + w]);
                if v != live_in[b * words + w] {
                    live_in[b * words + w] = v;
                    changed = true;
                }
            }
        }
    }
    // A backward scan of each block from its live-out finds the stores.
    let mut live = vec![0u64; words];
    for (b, block) in blocks.iter().enumerate() {
        live.iter_mut().for_each(|w| *w = 0);
        for &s in &succ[b] {
            for w in 0..words {
                live[w] |= live_in[s * words + w];
            }
        }
        for i in (block.first..block.end).rev() {
            if dead[i] {
                continue;
            }
            let inst = insts[i];
            let op = u32::from(inst.op);
            let ops = inst.ops(func_buf);
            if op == Op::Store as u32 && !ops.is_empty() {
                if (ops[0] as usize) < meta.bound && dense[ops[0] as usize] != NONE {
                    let d = dense[ops[0] as usize] as usize;
                    if live[d / 64] >> (d % 64) & 1 == 0 {
                        out.push(i);
                    } else {
                        live[d / 64] &= !(1u64 << (d % 64));
                    }
                }
            } else if op == Op::Load as u32
                && ops.len() >= 3
                && (ops[2] as usize) < meta.bound
                && dense[ops[2] as usize] != NONE
            {
                let d = dense[ops[2] as usize] as usize;
                live[d / 64] |= 1u64 << (d % 64);
            }
        }
    }
    for &v in &vars {
        dense[v as usize] = NONE;
    }
}
