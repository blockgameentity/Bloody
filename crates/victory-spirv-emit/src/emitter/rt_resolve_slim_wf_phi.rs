//! Multi-`OpPhi` header & SSA fuel-chain helpers for [`super::wf`].
//!
//! Enables unwrapping pure `PhysicalStorageBuffer` `BroadcastFirst` waterfall
//! loops whose `Function` variables (`iter`, shared `fuel`, and result
//! accumulators) were promoted to SSA `OpPhi`s (e.g. all 21/21 pure waterfall
//! loops in `64bcafb8` and 3/3 in `8b87b774`).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::ir::{
    FnIr, ModIr, OP_ACCESS_CHAIN, OP_CONTROL_BARRIER, OP_CONVERT_UTOPTR, OP_FUNCTION_CALL,
    OP_IADD, OP_INEQ, OP_KILL, OP_LOAD, OP_LOG_AND, OP_MEMORY_BARRIER, OP_PHI, OP_SELECT,
    OP_STORE, OP_ULE, OP_VARIABLE, inst_def, inst_op,
};
use super::super::meta::{MemMeta, OP_IN_BOUNDS_ACCESS_CHAIN};

const MAX_FUEL_TRACE_NODES: usize = 256;
const OP_DEMOTE: u32 = 5380;
const OP_IMAGE_DREF_GATHER: u32 = 97;
const OP_GROUP_NONUNIFORM_START: u32 = Op::GroupNonUniformElect as u32;
const OP_GROUP_NONUNIFORM_END: u32 = Op::GroupNonUniformQuadSwap as u32;
const OP_ATOMIC_MIN_OP: u32 = Op::AtomicLoad as u32;
const OP_ATOMIC_MAX_OP: u32 = Op::AtomicUMax as u32;
const OP_IMAGE_SAMPLE_MIN: u32 = Op::ImageSampleImplicitLod as u32;
const OP_IMAGE_QUERY_MAX: u32 = Op::ImageQueryLevels as u32;
const OP_SAMPLED_IMAGE: u32 = Op::SampledImage as u32;
const OP_IMAGE_OP: u32 = Op::Image as u32;
const OP_IMAGE_TEXEL_PTR: u32 = Op::ImageTexelPointer as u32;

pub(super) fn collect_ptr_sc(f: &FnIr, m: &ModIr) -> HashMap<u32, u32> {
    let mut sc = HashMap::default();
    for (&v, &pty) in &m.var_ptr_ty {
        if let Some(&(s, _)) = m.ptr_tys.get(&pty) {
            sc.insert(v, s);
        }
    }
    for inst in &f.header {
        if inst_op(inst) == OP_VARIABLE && inst.len() >= 4 {
            sc.insert(inst[2], inst[3]);
        }
    }
    for (_, body) in &f.blocks {
        for inst in body {
            match inst_op(inst) {
                OP_VARIABLE if inst.len() >= 4 => {
                    sc.insert(inst[2], inst[3]);
                }
                OP_CONVERT_UTOPTR | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                    if inst.len() >= 4 =>
                {
                    if let Some(&(s, _)) = m.ptr_tys.get(&inst[1]) {
                        sc.insert(inst[2], s);
                    }
                }
                _ => {}
            }
        }
    }
    sc
}

pub(super) fn is_forbidden_in_body(op: u32) -> bool {
    if matches!(
        op,
        OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_FUNCTION_CALL
            | OP_KILL
            | OP_DEMOTE
            | OP_SAMPLED_IMAGE
            | OP_IMAGE_OP
            | OP_IMAGE_TEXEL_PTR
    ) {
        return true;
    }
    if (OP_GROUP_NONUNIFORM_START..=OP_GROUP_NONUNIFORM_END).contains(&op)
        || (OP_ATOMIC_MIN_OP..=OP_ATOMIC_MAX_OP).contains(&op)
        || (OP_IMAGE_SAMPLE_MIN..=OP_IMAGE_QUERY_MAX).contains(&op)
    {
        return true;
    }
    matches!(
        op,
        x if x == Op::ImageRead as u32
            || x == Op::ImageWrite as u32
            || x == Op::ImageFetch as u32
            || x == Op::ImageGather as u32
            || x == OP_IMAGE_DREF_GATHER
    )
}

pub(super) fn is_allowed_body_load(
    ptr: u32,
    ptr_sc: &HashMap<u32, u32>,
    imm_ptrs: &HashSet<u32>,
    meta: &MemMeta,
) -> bool {
    if imm_ptrs.contains(&ptr) || meta.is_immutable_var(ptr) {
        return true;
    }
    matches!(
        ptr_sc.get(&ptr).copied(),
        Some(x)
            if x == StorageClass::PhysicalStorageBuffer as u32
                || x == StorageClass::Function as u32
                || x == StorageClass::Private as u32
                || x == StorageClass::Input as u32
    )
}

/// One header `OpPhi` with incoming `(pre_val, latch_val)` edges.
pub(super) struct HdrPhi {
    pub(super) res: u32,
    pub(super) pre_val: u32,
}

/// Latch fuel/condition summary for a waterfall loop candidate.
pub(super) struct LatchInfo {
    pub(super) neq_res: u32,
    /// Per-loop `iter_phi + 1 <= limit` check if present.
    pub(super) local_limit: Option<u64>,
    /// Shared `Function`-var fuel `(var_id, limit)` if present.
    pub(super) shared_fuel: Option<(u32, u64)>,
    /// Shared SSA `OpPhi` fuel `(phi_res, next_res, limit)` if present.
    pub(super) ssa_fuel: Option<(u32, u32, u64)>,
    /// Extra `OpIAdd` fuel-next IDs in latch that increment a header `OpPhi` by `Select(eq, 0, 1)`.
    /// On unwrap (`eq = true`), these strictly evaluate to `phi.pre_val`.
    pub(super) fuel_next_remaps: Vec<(u32, u32)>,
}

pub(super) struct LatchQuery<'a> {
    pub(super) f: &'a FnIr,
    pub(super) header_lbl: u32,
    pub(super) exit_lbl: u32,
    pub(super) bc_res: u32,
    pub(super) eq_res: u32,
    pub(super) src_val: u32,
    pub(super) hdr_phis: &'a [HdrPhi],
    pub(super) ptr_sc: &'a HashMap<u32, u32>,
    pub(super) const_u64: &'a HashMap<u32, (u32, u64)>,
}

/// Parses a `BroadcastFirst` loop header block: allows arbitrary 2-edge `OpPhi`s
/// matching `(pre_lbl, latch_lbl)` followed by `OpLoopMerge` and `OpBranch`.
pub(super) fn parse_hdr_phis(
    hbody: &[Vec<u32>],
    pre_lbl: u32,
    latch_lbl: u32,
) -> Option<Vec<HdrPhi>> {
    let mut phis = Vec::new();
    for inst in hbody {
        match inst_op(inst) {
            OP_PHI => {
                if inst.len() != 7 {
                    return None;
                }
                let (res, v0, l0, v1, l1) = (inst[2], inst[3], inst[4], inst[5], inst[6]);
                if l0 == pre_lbl && l1 == latch_lbl {
                    phis.push(HdrPhi { res, pre_val: v0 });
                } else if l1 == pre_lbl && l0 == latch_lbl {
                    phis.push(HdrPhi { res, pre_val: v1 });
                } else {
                    return None;
                }
            }
            op if op == super::super::super::guard_spv::OP_LOOP_MERGE
                || op == super::super::super::guard_spv::OP_BRANCH => {}
            _ => return None,
        }
    }
    Some(phis)
}

fn is_const_val(const_u64: &HashMap<u32, (u32, u64)>, id: u32, want: u64) -> bool {
    const_u64.get(&id).is_some_and(|&(_, v)| v == want)
}

/// Checks if `sel_id` is `OpSelect eq_res 0 1` inside `body`.
fn is_eq_zero_else_one(
    body: &[Vec<u32>],
    sel_id: u32,
    eq_res: u32,
    const_u64: &HashMap<u32, (u32, u64)>,
) -> bool {
    body.iter().any(|i| {
        inst_op(i) == OP_SELECT
            && i.len() == 6
            && i[2] == sel_id
            && i[3] == eq_res
            && is_const_val(const_u64, i[4], 0)
            && is_const_val(const_u64, i[5], 1)
    })
}

pub(super) fn parse_latch(q: LatchQuery<'_>, latch: usize) -> Option<LatchInfo> {
    let body = &q.f.blocks[latch].1;
    let term = body.last()?;
    if inst_op(term) != super::super::super::guard_spv::OP_BRANCH_CONDITIONAL || term.len() < 4 {
        return None;
    }
    if term[2] != q.header_lbl || term[3] != q.exit_lbl {
        return None;
    }
    let phi_by_res: HashMap<u32, &HdrPhi> = q.hdr_phis.iter().map(|p| (p.res, p)).collect();
    let mut neq_res = None;
    let mut local_limit = None;
    let mut shared_fuel = None;
    let mut ssa_fuel = None;
    let mut fuel_next_remaps = Vec::new();
    let mut fuel_load_to_var: HashMap<u32, u32> = HashMap::default();
    let mut fuel_add_to_var: HashMap<u32, u32> = HashMap::default();
    let mut add_to_ssa_phi: HashMap<u32, (u32, bool)> = HashMap::default(); // add_id -> (phi_res, is_iter_plus_1)

    for inst in body {
        let op = inst_op(inst);
        if op == OP_INEQ
            && inst.len() == 5
            && ((inst[3] == q.bc_res && inst[4] == q.src_val)
                || (inst[3] == q.src_val && inst[4] == q.bc_res))
        {
            neq_res = Some(inst[2]);
        } else if op == OP_LOAD
            && inst.len() >= 4
            && q.ptr_sc.get(&inst[3]).copied() == Some(StorageClass::Function as u32)
        {
            fuel_load_to_var.insert(inst[2], inst[3]);
        } else if op == OP_IADD && inst.len() == 5 {
            let (rid, a, b) = (inst[2], inst[3], inst[4]);
            if let Some(&v) = fuel_load_to_var.get(&a).or_else(|| fuel_load_to_var.get(&b)) {
                fuel_add_to_var.insert(rid, v);
            }
            for (lhs, rhs) in [(a, b), (b, a)] {
                if let Some(&hp) = phi_by_res.get(&lhs) {
                    if is_const_val(q.const_u64, rhs, 1) {
                        let is_iter = is_const_val(q.const_u64, hp.pre_val, 0);
                        add_to_ssa_phi.insert(rid, (hp.res, is_iter));
                        break;
                    } else if is_eq_zero_else_one(body, rhs, q.eq_res, q.const_u64) {
                        add_to_ssa_phi.insert(rid, (hp.res, false));
                        fuel_next_remaps.push((rid, hp.pre_val));
                        break;
                    }
                }
            }
        } else if op == OP_ULE && inst.len() == 5 {
            if let Some(&v) = fuel_add_to_var.get(&inst[3])
                && let Some(&(_, lim)) = q.const_u64.get(&inst[4])
            {
                shared_fuel = Some((v, lim));
            } else if let Some(&(phi_res, is_iter)) = add_to_ssa_phi.get(&inst[3])
                && let Some(&(_, lim)) = q.const_u64.get(&inst[4])
            {
                if is_iter {
                    local_limit = Some(local_limit.map_or(lim, |m: u64| m.min(lim)));
                } else {
                    ssa_fuel = Some((phi_res, inst[3], lim));
                }
            }
        } else if !matches!(
            op,
            OP_PHI | OP_SELECT | OP_LOG_AND | OP_STORE | super::super::super::guard_spv::OP_BRANCH_CONDITIONAL
        ) {
            return None;
        }
    }
    let neq = neq_res?;
    let mut cond_ok = term[1] == neq;
    if !cond_ok {
        let mut stack = vec![term[1]];
        while let Some(id) = stack.pop() {
            if id == neq {
                cond_ok = true;
                break;
            }
            if let Some(def) = body.iter().find(|i| inst_def(i) == Some(id))
                && inst_op(def) == OP_LOG_AND
                && def.len() == 5
            {
                stack.push(def[3]);
                stack.push(def[4]);
            }
        }
    }
    cond_ok.then_some(LatchInfo {
        neq_res: neq,
        local_limit,
        shared_fuel,
        ssa_fuel,
        fuel_next_remaps,
    })
}

/// Harvests SSA fuel-chain edges from ALL `BroadcastFirst` waterfall loops
/// (including non-unwrapped loops such as image-fetch loops) so downstream pure
/// loops can prove their shared fuel started at 0 and stays below `limit`
/// (since any `BroadcastFirst` loop over a loop-invariant source terminates in
/// at most 64 iterations on wave64).
pub(super) fn collect_all_bf_fuel_links(
    f: &FnIr,
    l2i: &HashMap<u32, usize>,
    preds: &[Vec<usize>],
    ptr_sc: &HashMap<u32, u32>,
    const_u64: &HashMap<u32, (u32, u64)>,
    wf_fuel_phi_pre: &mut HashMap<u32, u32>,
    wf_fuel_next_to_phi: &mut HashMap<u32, u32>,
) {
    use super::super::super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE};
    use super::super::ir::{OP_GROUP_BCAST_FIRST, OP_IEQ};
    let n = f.blocks.len();
    for h in 0..n {
        let hbody = &f.blocks[h].1;
        let Some(lm) = hbody.iter().find(|i| inst_op(i) == OP_LOOP_MERGE) else { continue };
        let (exit_lbl, cont_lbl) = (lm[1], lm[2]);
        let (Some(&_exit), Some(&body)) = (l2i.get(&exit_lbl), l2i.get(&cont_lbl)) else { continue };
        if preds[h].len() != 2 {
            continue;
        }
        let Some(hterm) = hbody.last() else { continue };
        if inst_op(hterm) != OP_BRANCH || hterm[1] != cont_lbl {
            continue;
        }
        let bbody = &f.blocks[body].1;
        let Some(bc_i) = bbody.iter().find(|i| inst_op(i) == OP_GROUP_BCAST_FIRST && i.len() == 5) else {
            continue;
        };
        let (bc_res, src_val) = (bc_i[2], bc_i[4]);
        let Some(eq_i) = bbody.iter().find(|i| {
            inst_op(i) == OP_IEQ
                && i.len() == 5
                && ((i[3] == bc_res && i[4] == src_val) || (i[3] == src_val && i[4] == bc_res))
        }) else {
            continue;
        };
        let eq_res = eq_i[2];
        let Some(sm_i) = bbody.iter().rev().nth(1).filter(|i| inst_op(i) == OP_SELECTION_MERGE) else {
            continue;
        };
        let Some(br_i) = bbody.last().filter(|i| inst_op(i) == OP_BRANCH_CONDITIONAL && i.len() >= 4) else {
            continue;
        };
        if br_i[3] != sm_i[1] {
            continue;
        }
        let Some(&latch) = l2i.get(&sm_i[1]) else { continue };
        if !preds[h].contains(&latch) {
            continue;
        }
        let pre = if preds[h][0] == latch { preds[h][1] } else { preds[h][0] };
        let Some(hdr_phis) = parse_hdr_phis(hbody, f.blocks[pre].0, f.blocks[latch].0) else {
            continue;
        };
        if hdr_phis.iter().any(|p| p.res == src_val) {
            continue;
        }
        if bbody.iter().any(|i| super::super::ir::inst_def(i) == Some(src_val) && i != bc_i) {
            // Only allow `src_val` defined in `body` if it is an invariant Function load.
            let Some(ld) = bbody.iter().find(|i| super::super::ir::inst_def(i) == Some(src_val)) else {
                continue;
            };
            if inst_op(ld) != OP_LOAD
                || ld.len() < 4
                || ptr_sc.get(&ld[3]).copied() != Some(StorageClass::Function as u32)
            {
                continue;
            }
            let sv = ld[3];
            let written = (body..=latch).any(|bi| {
                f.blocks[bi]
                    .1
                    .iter()
                    .any(|i| inst_op(i) == OP_STORE && i.len() >= 2 && i[1] == sv)
            });
            if written {
                continue;
            }
        }
        let Some(li) = parse_latch(
            LatchQuery {
                f,
                header_lbl: f.blocks[h].0,
                exit_lbl,
                bc_res,
                eq_res,
                src_val,
                hdr_phis: &hdr_phis,
                ptr_sc,
                const_u64,
            },
            latch,
        ) else {
            continue;
        };
        if let Some((phi_res, next_res, _)) = li.ssa_fuel
            && let Some(hp) = hdr_phis.iter().find(|p| p.res == phi_res)
        {
            wf_fuel_phi_pre.insert(phi_res, hp.pre_val);
            wf_fuel_next_to_phi.insert(next_res, phi_res);
        }
    }
}

/// Proves that an SSA fuel `OpPhi` originates solely from constant `0` through
/// waterfall-loop fuel increments (`fuel_phi + (Select eq 0 1)` or `+ 1`),
/// `OpPhi` merges, and `OpSelect`s — never from an arbitrary non-waterfall loop.
pub(super) fn ssa_fuel_origin_bounded(
    init_val: u32,
    lim: u64,
    bf_header_count: usize,
    defs: &HashMap<u32, Vec<u32>>,
    const_u64: &HashMap<u32, (u32, u64)>,
    wf_fuel_phi_pre: &HashMap<u32, u32>,
    wf_fuel_next_to_phi: &HashMap<u32, u32>,
) -> bool {
    // Upper bound across ALL BroadcastFirst loops in the function must fit under `lim`.
    if (bf_header_count as u64).saturating_mul(64) > lim {
        return false;
    }
    let mut visited: HashSet<u32> = HashSet::default();
    let mut stack = vec![init_val];
    while let Some(id) = stack.pop() {
        if is_const_val(const_u64, id, 0) {
            continue;
        }
        if !visited.insert(id) {
            continue;
        }
        if visited.len() > MAX_FUEL_TRACE_NODES {
            return false;
        }
        // Step straight across a verified waterfall loop's fuel_next -> fuel_phi.pre_val!
        if let Some(&phi_res) = wf_fuel_next_to_phi.get(&id)
            && let Some(&pre) = wf_fuel_phi_pre.get(&phi_res)
        {
            stack.push(pre);
            continue;
        }
        if let Some(&pre) = wf_fuel_phi_pre.get(&id) {
            stack.push(pre);
            continue;
        }
        let Some(inst) = defs.get(&id) else {
            return false;
        };
        match inst_op(inst) {
            OP_PHI if inst.len() >= 5 => {
                // Only allow acyclic non-waterfall OpPhi merges (if/else joins).
                let mut k = 3;
                while k + 1 < inst.len() {
                    stack.push(inst[k]);
                    k += 2;
                }
            }
            OP_SELECT if inst.len() == 6 => {
                stack.push(inst[4]);
                stack.push(inst[5]);
            }
            OP_IADD if inst.len() == 5 => {
                // Allow `prev + 0` or `prev + Select(_, 0, 1)` (only when strictly bounded).
                if is_const_val(const_u64, inst[4], 0) {
                    stack.push(inst[3]);
                } else if is_const_val(const_u64, inst[3], 0) {
                    stack.push(inst[4]);
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}
