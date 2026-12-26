//! An implicit wave barrier at each end of a shared tile's read phase.
//!
//! In CS_SmallMatMulOperation, lanes 0..31 consume matrix elements written
//! by 32..63 and vice versa. A 64-lane wave advances as one. Two 32-lane
//! subgroups must finish populating the tile before either starts consuming
//! it, and both must finish reading before either overwrites it. This orders
//! the two phases only. As on the console, the producer owns distinct words.
//!
//! The ordinary single-visit proof deliberately excludes cycles. Here the
//! producer is an acyclic region with one exit into a read-only self-loop.
//! Its only exit is the outer loop latch. All branches inside the producer
//! reconverge by its last block. Both back edges and the entry into this
//! region must be workgroup-uniform. The state machine never uses this plan.

use victory_shader::ir::{Exit, Program};

use super::super::scalar_alias::{is_memory_store, is_scalar_load};
use super::{LdsAccess, lds_access};

pub(super) fn boundaries(
    ir: &Program,
    uniform: &[bool],
    guarded_exit: &[bool],
    in_cycle: &[bool],
    lanes: (u32, u32),
) -> Option<[usize; 2]> {
    run(ir, uniform, guarded_exit, in_cycle, lanes, false)
}

/// Retry [`boundaries`] using a closed uniformity analysis that omitted
/// `scalar_alias::Reloads`. Sound only when no memory store can execute before
/// both halves cross `ready`'s exit barrier, inside `head..=latch`, or on any
/// path that can re-enter `head..=latch`, and (when any store exists anywhere
/// in the program) `head..=latch` performs no scalar loads.
pub(super) fn boundaries_no_pre_store(
    ir: &Program,
    uniform: &[bool],
    guarded_exit: &[bool],
    in_cycle: &[bool],
    lanes: (u32, u32),
) -> Option<[usize; 2]> {
    run(ir, uniform, guarded_exit, in_cycle, lanes, true)
}

fn run(
    ir: &Program,
    uniform: &[bool],
    guarded_exit: &[bool],
    in_cycle: &[bool],
    lanes: (u32, u32),
    require_no_pre_store: bool,
) -> Option<[usize; 2]> {
    let result = if lanes != (64, 32) {
        Err("requires a single 64-thread wave on a 32-lane host")
    } else if std::env::var_os("VICTORY_LDS_TILE_LOOP").is_some_and(|v| v == "0") {
        Err("disabled")
    } else {
        prove(ir, uniform, guarded_exit, in_cycle).and_then(|[head, ready, _read, latch]| {
            if require_no_pre_store {
                no_store_before_or_in_tile(ir, head, ready, latch)?;
            }
            Ok([ready, latch])
        })
    };
    if std::env::var_os("VICTORY_LDS_BARRIER_TRACE").is_some()
        && ir.blocks.iter().enumerate().any(|(b, block)| {
            in_cycle[b] && block.insts.iter().any(|i| lds_access(i) == Some(LdsAccess::Read))
        })
    {
        eprintln!("lds tile{}: {result:?}", if require_no_pre_store { " (no-pre-store)" } else { "" });
    }
    result.ok()
}

fn no_store_before_or_in_tile(
    ir: &Program, head: usize, ready: usize, latch: usize,
) -> Result<(), &'static str> {
    let blocks = &ir.blocks;
    let n = blocks.len();
    let has_store: Vec<bool> = blocks
        .iter()
        .map(|b| b.insts.iter().any(is_memory_store))
        .collect();
    if !has_store.iter().any(|&s| s) {
        return Ok(());
    }
    // An epilogue store run by the faster half after exiting `latch` must not
    // be observable by a slower half still executing a scalar load in the loop.
    if blocks[head..=latch].iter().flat_map(|b| &b.insts).any(is_scalar_load) {
        return Err("scalar load inside tile loop with store elsewhere");
    }
    if (head..=latch).any(|b| has_store[b]) {
        return Err("memory store inside tile loop");
    }
    // No store may be reachable from entry 0 without crossing `ready`'s exit
    // barrier (including `blocks[ready]` itself and any early-exit bypass).
    let mut pre_ready = vec![false; n];
    let mut stack = vec![0usize];
    while let Some(b) = stack.pop() {
        if std::mem::replace(&mut pre_ready[b], true) {
            continue;
        }
        if has_store[b] {
            return Err("memory store reachable before ready barrier");
        }
        if b == ready {
            continue;
        }
        stack.extend(blocks[b].exit.successors().into_iter().filter(|&t| t < n));
    }
    // No store may be able to loop back into the tile loop after running.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, block) in blocks.iter().enumerate() {
        for to in block.exit.successors() {
            if to < n {
                preds[to].push(b);
            }
        }
    }
    let mut reaches_tile = vec![false; n];
    let mut stack: Vec<usize> = (head..=latch).collect();
    while let Some(b) = stack.pop() {
        if std::mem::replace(&mut reaches_tile[b], true) {
            continue;
        }
        if has_store[b] {
            return Err("memory store can reach tile loop");
        }
        stack.extend(preds[b].iter().copied());
    }
    Ok(())
}

fn prove(
    ir: &Program, uniform: &[bool], guarded_exit: &[bool], in_cycle: &[bool],
) -> Result<[usize; 4], &'static str> {
    if guarded_exit.contains(&true) {
        return Err("guarded exit");
    }
    let blocks = &ir.blocks;
    let mut read = None;
    let mut first_write = None;
    let mut last_write = None;
    for (b, block) in blocks.iter().enumerate() {
        for inst in &block.insts {
            if inst.name() == "s_barrier" {
                return Err("explicit barrier");
            }
            match lds_access(inst) {
                Some(LdsAccess::PlainWrite) => {
                    first_write.get_or_insert(b);
                    last_write = Some(b);
                }
                Some(LdsAccess::Read) if *read.get_or_insert(b) != b => return Err("multiple read blocks"),
                Some(LdsAccess::Atomic) => return Err("LDS atomic"),
                _ => {}
            }
        }
    }

    let read = read.ok_or("no read")?;
    let ready = last_write.ok_or("no write")?;
    if blocks[ready].exit != Exit::Jump(read) {
        return Err("no single producer exit into read loop");
    }
    let Exit::Branch { taken, not_taken: latch } = blocks[read].exit else { return Err("no read branch") };
    if taken != read {
        return Err("not a read self-loop");
    }
    let Exit::Branch { taken: head, not_taken: done } = blocks[latch].exit else { return Err("no outer latch") };
    if !(0 < head && head <= ready && ready + 1 == read && read + 1 == latch && latch < done)
        || first_write.is_none_or(|first| first < head)
    {
        return Err("noncanonical nested loops");
    }
    if ![head, ready, read, latch].iter().all(|&b| uniform[b]) {
        return Err("nonuniform tile control");
    }
    // A previous or enclosing divergent loop can consume unequal amounts of
    // flow.rs's per-invocation loop_total budget. The added limit test would
    // then let one subgroup exit early even if both native back edges agree
    // (with VICTORY_LDS_NO_SKIP they count apart, `loop_budget.rs`).
    if in_cycle.iter().enumerate().any(|(b, &cycle)| cycle && !(head..=latch).contains(&b) && !uniform[b]) {
        return Err("nonuniform shared loop budget");
    }
    // A scalar load inside the loop can alias a write, even via another
    // descriptor. A load in one half need not see the same value as its peer.
    let mut reload = false;
    let mut store = false;
    for inst in blocks[head..=latch].iter().flat_map(|b| &b.insts) {
        reload |= is_scalar_load(inst);
        store |= is_memory_store(inst);
    }
    if reload && store {
        return Err("possible alias of loop load and write");
    }
    // No side entries, no way around either synchronization point and no
    // additional back edges. Producer branches may diverge, then reconverge.
    for (b, block) in blocks.iter().enumerate() {
        let edges = block.exit.successors();
        if (head..ready).contains(&b) {
            if edges.is_empty() || edges.iter().any(|&to| to <= b || to > ready) {
                return Err("early producer exit or extra cycle");
            }
        } else if !(ready..=latch).contains(&b)
            && edges.iter().any(|&to| (head..=latch).contains(&to) && (to != head || b >= head))
        {
            return Err("side entry");
        }
    }
    Ok([head, ready, read, latch])
}
