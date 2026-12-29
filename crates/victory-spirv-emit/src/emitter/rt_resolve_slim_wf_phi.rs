//! Multi-`OpPhi` header & SSA fuel-chain helpers for [`super::wf`].
//!
//! Enables unwrapping pure `PhysicalStorageBuffer` `BroadcastFirst` waterfall
//! loops whose `Function` variables (`iter`, shared `fuel`, and result
//! accumulators) were promoted to SSA `OpPhi`s (e.g. all 21/21 pure waterfall
//! loops in `64bcafb8` and 3/3 in `8b87b774`).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::ir::{
    FnIr, OP_IADD, OP_INEQ, OP_LOAD, OP_LOG_AND, OP_PHI, OP_SELECT, OP_STORE, OP_ULE, inst_def,
    inst_op,
};

const MAX_FUEL_TRACE_NODES: usize = 256;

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
