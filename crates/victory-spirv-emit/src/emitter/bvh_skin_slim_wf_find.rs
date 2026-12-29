//! Waterfall descriptor-resolve detection, signatures, and fuel analysis for
//! [`super::wf`] (`VICTORY_BVH_SKIN_SLIM=1`).

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;

use super::super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_SELECTION_MERGE,
};
use super::super::ir::{
    FnBlocks, ModMeta, OP_ACCESS_CHAIN, OP_CONTROL_BARRIER, OP_CONVERT_UTOPTR,
    OP_FUNCTION_CALL, OP_GROUP_BALLOT, OP_GROUP_BCAST_FIRST, OP_IADD, OP_IEQUAL, OP_INOT_EQ,
    OP_KILL, OP_LOAD, OP_LOGICAL_AND, OP_LOOP_MERGE, OP_MEMORY_BARRIER, OP_PHI, OP_STORE,
    OP_UGT, OP_ULE, OP_VARIABLE, inst_def, inst_op, inst_ref_ids, term_succs,
};

const DESC_MAGIC: u32 = 1_162_434_166;
const OP_ATOMIC_AND: u32 = victory_spirv::ops::Op::AtomicAnd as u32;
const OP_ATOMIC_OR: u32 = victory_spirv::ops::Op::AtomicOr as u32;
const OP_ATOMIC_IADD: u32 = victory_spirv::ops::Op::AtomicIAdd as u32;
const OP_ATOMIC_EXCHANGE: u32 = victory_spirv::ops::Op::AtomicExchange as u32;
const OP_ATOMIC_CMP_EXCH: u32 = victory_spirv::ops::Op::AtomicCompareExchange as u32;
const OP_ATOMIC_MIN_U: u32 = victory_spirv::ops::Op::AtomicUMin as u32;
const OP_ATOMIC_MAX_U: u32 = victory_spirv::ops::Op::AtomicUMax as u32;
const OP_ATOMIC_MIN_S: u32 = victory_spirv::ops::Op::AtomicSMin as u32;
const OP_ATOMIC_MAX_S: u32 = victory_spirv::ops::Op::AtomicSMax as u32;

#[inline]
pub(super) fn is_atomic(op: u32) -> bool {
    matches!(
        op,
        OP_ATOMIC_AND
            | OP_ATOMIC_OR
            | OP_ATOMIC_IADD
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_CMP_EXCH
            | OP_ATOMIC_MIN_U
            | OP_ATOMIC_MAX_U
            | OP_ATOMIC_MIN_S
            | OP_ATOMIC_MAX_S
    )
}

#[inline]
fn is_barrier_or_subgroup(op: u32) -> bool {
    matches!(
        op,
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_GROUP_BALLOT | OP_GROUP_BCAST_FIRST | OP_KILL
    )
}

pub(super) struct WfLoop {
    pub(super) pre_idx: usize,
    pub(super) header_idx: usize,
    pub(super) body_idx: usize,
    pub(super) then_idx: usize,
    pub(super) resolve_blocks: Vec<usize>,
    pub(super) resolve_merge_idx: usize,
    pub(super) latch_idx: usize,
    pub(super) exit_idx: usize,
    pub(super) src_idx: u32,
    /// If `bbody` began with `src_idx = OpLoad %fn_var`, records that variable so
    /// hoisting verifies no intervening `OpStore` modifies it.
    pub(super) src_fn_var: Option<u32>,
    pub(super) bc_res: u32,
    pub(super) eq_res: u32,
    pub(super) desc_phi: u32,
    pub(super) ext_ops: Vec<u32>,
    pub(super) sig: Vec<u32>,
    pub(super) fuel_var: Option<(u32, u32)>,
    pub(super) pure_consumer: bool,
}

pub(super) fn collect_ptr_sc(fb: &FnBlocks, meta: &ModMeta) -> HashMap<u32, u32> {
    let mut sc = HashMap::new();
    for (&v, &pty) in &meta.var_sc {
        if let Some(&(s, _)) = meta.ptr_sc.get(&pty) {
            sc.insert(v, s);
        }
    }
    for (_, body) in &fb.blocks {
        for inst in body {
            match inst_op(inst) {
                OP_VARIABLE if inst.len() >= 4 => {
                    sc.insert(inst[2], inst[3]);
                }
                OP_CONVERT_UTOPTR | OP_ACCESS_CHAIN if inst.len() >= 4 => {
                    if let Some(&(s, _)) = meta.ptr_sc.get(&inst[1]) {
                        sc.insert(inst[2], s);
                    }
                }
                _ => {}
            }
        }
    }
    sc
}

/// Identifies values loaded from a `NonWritable` member of a `StorageBuffer`.
pub(super) fn nonwritable_sb_loads(fb: &FnBlocks, meta: &ModMeta) -> HashSet<u32> {
    let mut nw_ptrs = HashSet::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) == OP_ACCESS_CHAIN && inst.len() >= 5 {
                let Some(&pty) = meta.var_sc.get(&inst[3]) else { continue };
                let Some(&(sc, st_ty)) = meta.ptr_sc.get(&pty) else { continue };
                if sc == StorageClass::StorageBuffer as u32
                    && meta.nonwritable_members.contains(&(st_ty, 0))
                {
                    nw_ptrs.insert(inst[2]);
                }
            }
        }
    }
    let mut nw_vals = HashSet::new();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) == OP_LOAD && inst.len() >= 4 && nw_ptrs.contains(&inst[3]) {
                nw_vals.insert(inst[2]);
            }
        }
    }
    let const_ids: HashSet<u32> = meta
        .preamble
        .iter()
        .filter(|p| inst_op(p) == OP_CONSTANT)
        .filter_map(|p| inst_def(p))
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for (_, body) in &fb.blocks {
            for inst in body {
                if inst_op(inst) == OP_IADD && inst.len() == 5 {
                    let ok = (nw_vals.contains(&inst[3]) && const_ids.contains(&inst[4]))
                        || (nw_vals.contains(&inst[4]) && const_ids.contains(&inst[3]));
                    if ok && nw_vals.insert(inst[2]) {
                        changed = true;
                    }
                }
            }
        }
    }
    nw_vals
}

pub(super) fn find_wf_loops(
    fb: &FnBlocks,
    meta: &ModMeta,
    ptr_sc: &HashMap<u32, u32>,
) -> Vec<WfLoop> {
    let n = fb.blocks.len();
    let l2i: HashMap<u32, usize> = fb.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
    let mut preds = vec![Vec::new(); n];
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        if let Some(t) = body.last() {
            for s in term_succs(t) {
                if let Some(&si) = l2i.get(&s) {
                    preds[si].push(bi);
                }
            }
        }
    }
    // Build use sites once (avoid O(L * N) full-function scans per waterfall loop).
    let mut use_sites: Option<HashMap<u32, Vec<(usize, usize)>>> = None;
    let mut out = Vec::new();
    for h in 0..n {
        let hbody = &fb.blocks[h].1;
        let Some(lm) = hbody.iter().find(|i| inst_op(i) == OP_LOOP_MERGE) else { continue };
        let (exit_lbl, cont_lbl) = (lm[1], lm[2]);
        let (Some(&exit_idx), Some(&body_idx)) = (l2i.get(&exit_lbl), l2i.get(&cont_lbl)) else {
            continue;
        };
        let Some(hterm) = hbody.last() else { continue };
        if inst_op(hterm) != OP_BRANCH || hterm[1] != cont_lbl || preds[h].len() != 2 {
            continue;
        }
        let seen_reason = |r: &str| {
            let _ = r;
        };
        let bbody = &fb.blocks[body_idx].1;
        let (src_fn_var, off) = if bbody.len() == 4 {
            (None, 0usize)
        } else if bbody.len() == 5
            && inst_op(&bbody[0]) == OP_LOAD
            && bbody[0].len() == 4
            && ptr_sc.get(&bbody[0][3]).copied() == Some(StorageClass::Function as u32)
        {
            (Some(bbody[0][3]), 1usize)
        } else {
            seen_reason("bbody len");
            continue;
        };
        let (bc_i, eq_i, sm_i, br_i) =
            (&bbody[off], &bbody[off + 1], &bbody[off + 2], &bbody[off + 3]);
        if inst_op(bc_i) != OP_GROUP_BCAST_FIRST
            || inst_op(eq_i) != OP_IEQUAL
            || inst_op(sm_i) != OP_SELECTION_MERGE
            || inst_op(br_i) != OP_BRANCH_CONDITIONAL
        {
            seen_reason("bbody ops");
            continue;
        }
        let (bc_res, src_idx, eq_res) = (bc_i[2], bc_i[4], eq_i[2]);
        if let Some(fv) = src_fn_var
            && bbody[0][2] != src_idx
        {
            let _ = fv;
            seen_reason("bbody load mismatch");
            continue;
        }
        let eq_ok = (eq_i[3] == bc_res && eq_i[4] == src_idx)
            || (eq_i[4] == bc_res && eq_i[3] == src_idx);
        if !eq_ok || br_i[1] != eq_res || br_i[3] != sm_i[1] {
            seen_reason("eq_ok");
            continue;
        }
        let (Some(&then_idx), Some(&latch_idx)) = (l2i.get(&br_i[2]), l2i.get(&sm_i[1])) else {
            seen_reason("then/latch missing");
            continue;
        };
        let pre_idx = if preds[h][0] == latch_idx {
            preds[h][1]
        } else if preds[h][1] == latch_idx {
            preds[h][0]
        } else {
            seen_reason("pre_idx");
            continue;
        };
        let tbody = &fb.blocks[then_idx].1;
        if tbody.len() < 4 {
            seen_reason("tbody len");
            continue;
        }
        let (tsm, tbr) = (&tbody[tbody.len() - 2], &tbody[tbody.len() - 1]);
        if inst_op(tsm) != OP_SELECTION_MERGE || inst_op(tbr) != OP_BRANCH_CONDITIONAL {
            seen_reason("tsm/tbr");
            continue;
        }
        let Some(&resolve_merge_idx) = l2i.get(&tsm[1]) else {
            seen_reason("rm missing");
            continue;
        };
        if tbr[3] != tsm[1] {
            seen_reason("tbr[3]!=tsm[1]");
            continue;
        }
        let Some(resolve_blocks) = collect_region(fb, &l2i, then_idx, resolve_merge_idx) else {
            seen_reason("resolve_blocks");
            continue;
        };
        let (mut saw_magic, mut clean_resolve) = (false, true);
        for &rb in &resolve_blocks {
            for inst in &fb.blocks[rb].1 {
                let op = inst_op(inst);
                if matches!(op, OP_STORE | OP_FUNCTION_CALL)
                    || is_atomic(op)
                    || is_barrier_or_subgroup(op)
                {
                    clean_resolve = false;
                    break;
                }
                if op == OP_IEQUAL
                    && inst.len() == 5
                    && (meta.const_u32.get(&inst[3]) == Some(&DESC_MAGIC)
                        || meta.const_u32.get(&inst[4]) == Some(&DESC_MAGIC))
                {
                    saw_magic = true;
                }
            }
        }
        if !saw_magic || !clean_resolve {
            seen_reason(if !saw_magic { "no magic" } else { "dirty resolve" });
            continue;
        }
        let rmbody = &fb.blocks[resolve_merge_idx].1;
        let Some(desc_phi_i) = rmbody.first() else {
            seen_reason("rm empty");
            continue;
        };
        if inst_op(desc_phi_i) != OP_PHI || rmbody.get(1).is_some_and(|i| inst_op(i) == OP_PHI) {
            seen_reason("rm phi");
            continue;
        }
        let desc_phi = desc_phi_i[2];
        let Some(consumer_blocks) = collect_region(fb, &l2i, resolve_merge_idx, latch_idx) else {
            seen_reason("consumer_blocks");
            continue;
        };
        let mut res_defs: HashSet<u32> = HashSet::new();
        for &rb in &resolve_blocks {
            for inst in &fb.blocks[rb].1 {
                if let Some(d) = inst_def(inst) {
                    res_defs.insert(d);
                }
            }
        }
        let sites_map = use_sites.get_or_insert_with(|| {
            let mut m: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
            for (bi, (_, body)) in fb.blocks.iter().enumerate() {
                for (ii, inst) in body.iter().enumerate() {
                    inst_ref_ids(inst, |id| m.entry(id).or_default().push((bi, ii)));
                }
            }
            m
        });
        let res_set: HashSet<usize> = resolve_blocks.iter().copied().collect();
        let escapes = res_defs.iter().any(|d| {
            sites_map.get(d).is_some_and(|v| {
                v.iter().any(|&(bi, ii)| {
                    !res_set.contains(&bi) && !(bi == resolve_merge_idx && ii == 0)
                })
            })
        });
        if escapes {
            seen_reason("res_defs escape");
            continue;
        }
        let (sig, ext_ops) = resolve_signature(
            fb,
            &resolve_blocks,
            fb.blocks[resolve_merge_idx].0,
            desc_phi_i,
            bc_res,
            src_fn_var.unwrap_or(src_idx),
        );
        let fuel_var = match_latch_fuel(&fb.blocks[latch_idx].1, meta);
        let latch_has_phi = fb.blocks[latch_idx].1.first().is_some_and(|i| inst_op(i) == OP_PHI);
        let mut pure_consumer = !latch_has_phi;
        if pure_consumer {
            for &cb in &consumer_blocks {
                for inst in &fb.blocks[cb].1 {
                    let op = inst_op(inst);
                    if is_atomic(op) || is_barrier_or_subgroup(op) || op == OP_FUNCTION_CALL {
                        pure_consumer = false;
                        break;
                    }
                    if op == OP_STORE
                        && inst.len() >= 2
                        && ptr_sc.get(&inst[1]).copied() != Some(StorageClass::Function as u32)
                    {
                        pure_consumer = false;
                        break;
                    }
                }
            }
        }
        out.push(WfLoop {
            pre_idx,
            header_idx: h,
            body_idx,
            then_idx,
            resolve_blocks,
            resolve_merge_idx,
            latch_idx,
            exit_idx,
            src_idx,
            src_fn_var,
            bc_res,
            eq_res,
            desc_phi,
            ext_ops,
            sig,
            fuel_var,
            pure_consumer,
        });
    }
    out
}

fn collect_region(
    fb: &FnBlocks,
    l2i: &HashMap<u32, usize>,
    start: usize,
    stop: usize,
) -> Option<Vec<usize>> {
    let mut visited = Vec::new();
    let mut seen = HashSet::new();
    let mut stack = vec![start];
    while let Some(u) = stack.pop() {
        if u == stop || !seen.insert(u) {
            continue;
        }
        visited.push(u);
        if visited.len() > 32 {
            return None;
        }
        let t = fb.blocks[u].1.last()?;
        for s in term_succs(t) {
            let &si = l2i.get(&s)?;
            if si != stop {
                stack.push(si);
            }
        }
    }
    Some(visited)
}

fn resolve_signature(
    fb: &FnBlocks,
    resolve_blocks: &[usize],
    resolve_merge_lbl: u32,
    desc_phi: &[u32],
    bc_res: u32,
    src_idx: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut local_id: HashMap<u32, u32> = HashMap::new();
    local_id.insert(resolve_merge_lbl, 0xFFFF_FFFD);
    let mut next_local = 0x8000_0000u32;
    for &rb in resolve_blocks {
        local_id.insert(fb.blocks[rb].0, next_local);
        next_local += 1;
        for inst in &fb.blocks[rb].1 {
            if let Some(d) = inst_def(inst) {
                local_id.insert(d, next_local);
                next_local += 1;
            }
        }
    }
    let mut ext_ops = Vec::new();
    let mut ext_seen = HashSet::new();
    let mut sig = Vec::with_capacity(128);
    sig.push(src_idx);
    sig.push(desc_phi[1]);
    for &rb in resolve_blocks {
        for inst in &fb.blocks[rb].1 {
            sig.push(inst_op(inst));
            sig.push(inst.len() as u32);
            inst_ref_ids(inst, |id| {
                if id != bc_res && !local_id.contains_key(&id) && ext_seen.insert(id) {
                    ext_ops.push(id);
                }
            });
            for (k, &w) in inst[1..].iter().enumerate() {
                if k == 0 && inst_def(inst).is_some() && inst_op(inst) != OP_PHI {
                    sig.push(w);
                } else if inst_def(inst) == Some(w) {
                    sig.push(local_id[&w]);
                } else if w == bc_res {
                    sig.push(0xFFFF_FFFE);
                } else if let Some(&lid) = local_id.get(&w) {
                    sig.push(lid);
                } else {
                    sig.push(w);
                }
            }
        }
    }
    (sig, ext_ops)
}

fn match_latch_fuel(body: &[Vec<u32>], meta: &ModMeta) -> Option<(u32, u32)> {
    let mut fuel_var = None;
    let mut fuel_next = None;
    for inst in body {
        if inst_op(inst) == OP_LOAD && inst.len() == 4 {
            let v = inst[3];
            if body.iter().any(|s| inst_op(s) == OP_STORE && s.len() == 3 && s[1] == v) {
                fuel_var = Some(v);
            }
        } else if inst_op(inst) == OP_STORE && inst.len() == 3 && Some(inst[1]) == fuel_var {
            fuel_next = Some(inst[2]);
        }
    }
    let fv = fuel_var?;
    let fn_id = fuel_next?;
    let cap = body.iter().find_map(|inst| {
        if inst_op(inst) == OP_ULE && inst.len() == 5 && inst[3] == fn_id {
            meta.const_u32.get(&inst[4]).copied()
        } else {
            None
        }
    })?;
    Some((fv, cap))
}

pub(super) fn fuel_is_provably_safe(fb: &FnBlocks, meta: &ModMeta, fuel_var: u32, cap: u32) -> bool {
    let mut max_total = 0u64;
    for (_, body) in &fb.blocks {
        let has_store = body
            .iter()
            .any(|i| inst_op(i) == OP_STORE && i.len() == 3 && i[1] == fuel_var);
        if !has_store {
            continue;
        }
        let is_wf = body.iter().any(|i| inst_op(i) == OP_INOT_EQ)
            && body.iter().any(|i| inst_op(i) == OP_LOGICAL_AND);
        let has_65k = body.iter().any(|i| {
            matches!(inst_op(i), OP_ULE | OP_UGT)
                && i.len() == 5
                && meta.const_u32.get(&i[4]).is_some_and(|&c| c <= 65536)
        });
        if is_wf && has_65k {
            max_total += 64;
        } else if has_65k {
            max_total += 65536;
        } else {
            return false;
        }
    }
    max_total < cap as u64
}
