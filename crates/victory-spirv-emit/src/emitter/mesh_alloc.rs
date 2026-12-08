//! Where a structured mesh shader allocates its outputs.
//!
//! `OpSetMeshOutputsEXT` must run once, in workgroup-uniform control flow,
//! before any output is written. The console's NGG shader sends the counts with
//! `s_sendmsg GS_ALLOC_REQ`, often from wave 0 only (under an exec test on the
//! lane id) and followed by an `s_barrier`, so the message itself is not a
//! uniform point. This module finds one that is, so the shader can stay
//! structured instead of becoming the per-lane state machine
//! (`mesh_sync_step`), which cost ~0.5 s per skinned-mesh dispatch on the card.
//!
//! The counts are recorded in the workgroup array `mesh_sync` (`[0]` vertices,
//! `[1]` primitives, `[2]` allocated flag) at the message, and the allocation
//! runs at the *alloc point*:
//!
//! * [`AllocKind::Message`]: the message sits in a uniform block (every lane
//!   runs it exactly once), so it calls `OpSetMeshOutputsEXT` itself.
//! * [`AllocKind::Barrier`]: the message is conditional, and a later `s_barrier`
//!   in a uniform block makes the recorded counts visible to every wave; right
//!   after that barrier every lane reads them and calls `OpSetMeshOutputsEXT`.
//!   The array is zeroed behind a barrier at entry, so a workgroup that never
//!   sent the message allocates (0, 0).
//!
//! Every export must come after the alloc point. The title's shaders have one
//! exception, the empty-meshlet path: lane 0 sends the message, waits at its
//! own (divergent) `s_barrier` and exports a culled primitive before the
//! uniform barrier every wave reaches. On the console the barrier counts
//! arrivals, so that wait and the uniform one are one round. Here the
//! divergent barrier is dropped (a barrier not every lane reaches hangs the
//! card) and those *early exports are deferred*: the export records its values
//! in private variables and a flag, and the alloc point performs it once the
//! outputs exist.
//!
//! A *uniform block* is the one `SplitWaveLdsPlan` uses: reachable,
//! post-dominating the entry (an early `s_endpgm`/`s_trap` that skips it
//! disqualifies it), in no cycle, with no guarded early exit.

use std::collections::VecDeque;

use victory_shader::gfx10::Fields;
use victory_shader::ir::Program;
use victory_shader::resource::Site;
use victory_shader::structure::Structured;

use super::lds_barrier::{blocks_in_cycles, post_dominates_entry, reachable_from_entry};

/// `s_sendmsg` id of the output allocation request.
const GS_ALLOC_REQ: u16 = 9;
/// How many early exports are worth deferring before the program is left to
/// the state machine.
const MAX_DEFERRED: usize = 8;

/// How the allocation is placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AllocKind {
    /// At the `s_sendmsg GS_ALLOC_REQ` itself.
    Message,
    /// Right after an `s_barrier` that follows the (possibly conditional) message.
    Barrier,
}

/// The uniform point at which `OpSetMeshOutputsEXT` runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MeshAlloc {
    pub kind: AllocKind,
    /// Block and instruction index of the message or barrier.
    pub at: Site,
    /// Exports before the alloc point, performed there instead.
    pub deferred: Vec<Site>,
    /// Divergent barriers that are not emitted (see the module doc).
    pub dropped: Vec<Site>,
}

fn is_alloc_req(inst: &victory_shader::ir::Inst) -> bool {
    matches!(inst.fields, Fields::Sopp { imm } if inst.name() == "s_sendmsg" && (imm & 0xf) == GS_ALLOC_REQ)
}

/// Plans the allocation of a structured mesh program.
///
/// `Ok(None)`: nothing to place (no message and no barrier). `Err(why)`: no
/// uniform alloc point exists, so the program must run as the state machine.
pub(crate) fn plan(ir: &Program, st: &Structured) -> Result<Option<MeshAlloc>, &'static str> {
    let n = ir.blocks.len();
    if n == 0 {
        return Ok(None);
    }
    let mut messages = Vec::new();
    let mut barriers = Vec::new();
    let mut exports = Vec::new();
    for (b, blk) in ir.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            if is_alloc_req(inst) {
                messages.push((b, i));
            } else if inst.name() == "s_barrier" {
                barriers.push((b, i));
            } else if inst.name() == "exp" {
                exports.push((b, i));
            }
        }
    }
    if messages.is_empty() && barriers.is_empty() {
        return Ok(None);
    }
    if messages.is_empty() {
        return if exports.is_empty() {
            Ok(None)
        } else {
            Err("exports without an allocation request")
        };
    }
    let succ: Vec<Vec<usize>> = ir.blocks.iter().map(|b| b.exit.successors()).collect();
    let guarded = |b: usize, at: usize| {
        st.guards
            .get(b)
            .and_then(|g| g.get(at))
            .copied()
            .flatten()
            .is_some()
    };
    let early: Vec<bool> =
        (0..n)
            .map(|b| {
                ir.blocks[b].insts.iter().enumerate().any(|(at, inst)| {
                    matches!(inst.name(), "s_endpgm" | "s_trap") && guarded(b, at)
                })
            })
            .collect();
    let reach = reachable_from_entry(n, &succ);
    let post = post_dominates_entry(n, &succ, &early);
    let cyc = blocks_in_cycles(n, &succ);
    let uniform = |b: usize| reach[b] && post[b] && !cyc[b] && !early[b];
    // Blocks reachable from `from` without entering `stop` (`from` included).
    let walk = |from: usize, stop: usize| -> Vec<bool> {
        let mut seen = vec![false; n];
        let mut q = VecDeque::new();
        if from != stop {
            seen[from] = true;
            q.push_back(from);
        }
        while let Some(x) = q.pop_front() {
            for &t in &succ[x] {
                if t < n && t != stop && !seen[t] {
                    seen[t] = true;
                    q.push_back(t);
                }
            }
        }
        seen
    };
    let has_ds = |b: usize, from: usize, to: usize| {
        ir.blocks[b].insts[from.min(ir.blocks[b].insts.len())..to.min(ir.blocks[b].insts.len())]
            .iter()
            .any(|i| matches!(i.fields, Fields::Ds { .. }))
    };
    let divergent: Vec<_> = barriers
        .iter()
        .copied()
        .filter(|&(b, _)| !uniform(b))
        .collect();
    // The message in a uniform block, once, with every export after it.
    if divergent.is_empty()
        && let [(mb, mi)] = messages[..]
        && uniform(mb)
        && !guarded(mb, mi)
    {
        let pre = walk(0, mb);
        if exports
            .iter()
            .all(|&(b, i)| if b == mb { i > mi } else { !pre[b] })
        {
            return Ok(Some(MeshAlloc {
                kind: AllocKind::Message,
                at: (mb, mi),
                deferred: Vec::new(),
                dropped: Vec::new(),
            }));
        }
    }
    'barrier: for &(u, k) in barriers.iter().filter(|&&(b, _)| uniform(b)) {
        let pre = walk(0, u);
        let in_pre = |b: usize, i: usize| if b == u { i < k } else { pre[b] };
        if !messages.iter().all(|&(b, i)| in_pre(b, i)) {
            continue;
        }
        // Early exports are deferred to the alloc point.
        let deferred: Vec<Site> = exports
            .iter()
            .copied()
            .filter(|&(b, i)| in_pre(b, i))
            .collect();
        if deferred.len() > MAX_DEFERRED || deferred.iter().any(|&(b, _)| cyc[b]) {
            continue;
        }
        // Barriers not every lane reaches are dropped, if nothing between them
        // and the alloc point depends on the workgroup's memory.
        let mut dropped = Vec::new();
        for &(b, i) in &divergent {
            if !in_pre(b, i) || cyc[b] {
                continue 'barrier;
            }
            let after = walk(b, u);
            let ds = (0..n).any(|x| {
                after[x]
                    && if x == b {
                        has_ds(x, i + 1, usize::MAX)
                    } else {
                        has_ds(x, 0, usize::MAX)
                    }
            }) || has_ds(u, 0, k);
            if ds {
                continue 'barrier;
            }
            dropped.push((b, i));
        }
        return Ok(Some(MeshAlloc {
            kind: AllocKind::Barrier,
            at: (u, k),
            deferred,
            dropped,
        }));
    }
    Err("no workgroup-uniform point between the allocation request and the first export")
}
