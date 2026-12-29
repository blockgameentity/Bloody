//! Pure-read `PhysicalStorageBuffer` waterfall loop unwrapping for
//! [`super::rt_resolve_slim`].
//!
//! Many `CS_RaytracingResolve` shaders (`64bcafb8`: 21 pure loops, `8b87b774`: 3)
//! wrap descriptor-table loads from `PhysicalStorageBuffer` in
//! `OpGroupNonUniformBroadcastFirst` waterfall loops even though Vulkan 1.4
//! `PhysicalStorageBuffer` loads are natively valid per-lane with non-uniform
//! 64-bit addresses. Supports both `Function`-variable fuel/result patterns and
//! SSA-promoted multi-`OpPhi` headers (via [`wf_phi`]).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE,
};
use super::ir::{
    FnIr, ModIr, OP_ACCESS_CHAIN, OP_CONTROL_BARRIER, OP_CONVERT_UTOPTR, OP_FUNCTION_CALL,
    OP_GROUP_BCAST_FIRST, OP_IEQ, OP_KILL, OP_LOAD, OP_MEMORY_BARRIER, OP_PHI, OP_STORE,
    OP_VARIABLE, build_cfg, enc, inst_def, inst_op, rewrite_map, visit_inst_values,
};

#[path = "rt_resolve_slim_wf_phi.rs"]
mod wf_phi;
use wf_phi::{HdrPhi, LatchInfo, LatchQuery, parse_hdr_phis, parse_latch, ssa_fuel_origin_bounded};

const WAVE64_MAX_ITERS: u64 = 64;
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

struct Candidate {
    header: usize,
    body: usize,
    then_bi: usize,
    latch: usize,
    exit: usize,
    hdr_phis: Vec<HdrPhi>,
    bc_res: u32,
    eq_res: u32,
    neq_res: u32,
    src_val: u32,
    shared_fuel: Option<(u32, u64)>,
    ssa_fuel: Option<(u32, u32, u64)>,
    fuel_next_remaps: Vec<(u32, u32)>,
    local_limit: Option<u64>,
    loop_blks: HashSet<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WfStats {
    pub(super) loops_unwrapped: usize,
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, WfStats)> {
    let mut m = ModIr::parse(bytes)?;
    let mut stats = WfStats::default();
    let true_id = m.ensure_bool_const(true)?;
    let false_id = m.ensure_bool_const(false)?;
    for f in &mut m.funcs {
        if f.blocks.len() < 5 {
            continue;
        }
        stats.loops_unwrapped +=
            unwrap_fn(f, &m.ptr_tys, &m.var_ptr_ty, &m.const_u64, true_id, false_id);
    }
    (stats.loops_unwrapped > 0).then(|| (m.finish(), stats))
}

fn collect_ptr_sc(
    f: &FnIr,
    ptr_tys: &HashMap<u32, (u32, u32)>,
    var_ptr_ty: &HashMap<u32, u32>,
) -> HashMap<u32, u32> {
    let mut sc = HashMap::default();
    for (&v, &pty) in var_ptr_ty {
        if let Some(&(s, _)) = ptr_tys.get(&pty) {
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
                OP_CONVERT_UTOPTR | OP_ACCESS_CHAIN if inst.len() >= 4 => {
                    if let Some(&(s, _)) = ptr_tys.get(&inst[1]) {
                        sc.insert(inst[2], s);
                    }
                }
                _ => {}
            }
        }
    }
    sc
}

fn is_forbidden_in_body(op: u32) -> bool {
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

fn unwrap_fn(
    f: &mut FnIr,
    ptr_tys: &HashMap<u32, (u32, u32)>,
    var_ptr_ty: &HashMap<u32, u32>,
    const_u64: &HashMap<u32, (u32, u64)>,
    true_id: u32,
    false_id: u32,
) -> usize {
    let n = f.blocks.len();
    let ptr_sc = collect_ptr_sc(f, ptr_tys, var_ptr_ty);
    let (succs, preds) = build_cfg(&f.blocks);
    let l2i: HashMap<u32, usize> = f.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();

    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    let mut use_blks: HashMap<u32, Vec<usize>> = HashMap::default();
    let mut total_bf_ops = 0usize;
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        for inst in body {
            if inst_op(inst) == OP_GROUP_BCAST_FIRST {
                total_bf_ops += 1;
            }
            if let Some(d) = inst_def(inst) {
                def_blk.insert(d, bi);
                defs.insert(d, inst.clone());
            }
            visit_inst_values(inst, |u| {
                use_blks.entry(u).or_default().push(bi);
            });
        }
    }

    let mut cands = Vec::new();
    let mut wf_fuel_phi_pre: HashMap<u32, u32> = HashMap::default();
    let mut wf_fuel_next_to_phi: HashMap<u32, u32> = HashMap::default();

    for h in 0..n {
        let hbody = &f.blocks[h].1;
        let Some(lm) = hbody.iter().find(|i| inst_op(i) == OP_LOOP_MERGE) else { continue };
        let (exit_lbl, cont_lbl) = (lm[1], lm[2]);
        let (Some(&exit), Some(&body)) = (l2i.get(&exit_lbl), l2i.get(&cont_lbl)) else { continue };
        if preds[h].len() != 2 {
            continue;
        }
        let Some(hterm) = hbody.last() else { continue };
        if inst_op(hterm) != OP_BRANCH || hterm[1] != cont_lbl {
            continue;
        }
        let bbody = &f.blocks[body].1;
        let off = if bbody.len() == 4 {
            0
        } else if bbody.len() == 5
            && inst_op(&bbody[0]) == OP_LOAD
            && bbody[0].len() >= 4
            && ptr_sc.get(&bbody[0][3]).copied() == Some(StorageClass::Function as u32)
        {
            1
        } else {
            continue;
        };
        let (bc_i, eq_i, sm_i, br_i) = (&bbody[off], &bbody[off + 1], &bbody[off + 2], &bbody[off + 3]);
        if inst_op(bc_i) != OP_GROUP_BCAST_FIRST
            || inst_op(eq_i) != OP_IEQ
            || inst_op(sm_i) != OP_SELECTION_MERGE
            || inst_op(br_i) != OP_BRANCH_CONDITIONAL
            || bc_i.len() != 5
            || eq_i.len() != 5
            || br_i.len() < 4
        {
            continue;
        }
        let (bc_res, src_val, eq_res) = (bc_i[2], bc_i[4], eq_i[2]);
        if !((eq_i[3] == bc_res && eq_i[4] == src_val) || (eq_i[3] == src_val && eq_i[4] == bc_res)) {
            continue;
        }
        if br_i[1] != eq_res || br_i[3] != sm_i[1] {
            continue;
        }
        let (Some(&then_bi), Some(&latch)) = (l2i.get(&br_i[2]), l2i.get(&sm_i[1])) else { continue };
        if !preds[h].contains(&latch) {
            continue;
        }
        let pre = if preds[h][0] == latch { preds[h][1] } else { preds[h][0] };
        if pre == h || latch <= body || exit <= latch {
            continue;
        }
        let Some(hdr_phis) = parse_hdr_phis(hbody, f.blocks[pre].0, f.blocks[latch].0) else {
            continue;
        };
        let Some(LatchInfo {
            neq_res,
            local_limit,
            shared_fuel,
            ssa_fuel,
            fuel_next_remaps,
        }) = parse_latch(
            LatchQuery {
                f,
                header_lbl: f.blocks[h].0,
                exit_lbl,
                bc_res,
                eq_res,
                src_val,
                hdr_phis: &hdr_phis,
                ptr_sc: &ptr_sc,
                const_u64,
            },
            latch,
        )
        else {
            continue;
        };
        // Record SSA fuel chain links for multi-loop origin proof.
        if let Some((phi_res, next_res, _)) = ssa_fuel
            && let Some(hp) = hdr_phis.iter().find(|p| p.res == phi_res)
        {
            wf_fuel_phi_pre.insert(phi_res, hp.pre_val);
            wf_fuel_next_to_phi.insert(next_res, phi_res);
        }

        // Verify strictly pure + PSB/local-only reads across [then_bi..latch).
        let mut loop_blks = HashSet::default();
        loop_blks.insert(h);
        loop_blks.insert(body);
        loop_blks.insert(latch);
        let mut body_ok = true;
        for bi in then_bi..latch {
            loop_blks.insert(bi);
            if succs[bi].iter().any(|&s| s < then_bi || s > latch) {
                body_ok = false;
                break;
            }
            for inst in &f.blocks[bi].1 {
                let op = inst_op(inst);
                if is_forbidden_in_body(op) {
                    body_ok = false;
                    break;
                }
                if op == OP_STORE && inst.len() >= 2 {
                    if ptr_sc.get(&inst[1]).copied() != Some(StorageClass::Function as u32) {
                        body_ok = false;
                        break;
                    }
                } else if op == OP_LOAD && inst.len() >= 4 {
                    let sc = ptr_sc.get(&inst[3]).copied();
                    if !matches!(
                        sc,
                        Some(x)
                            if x == StorageClass::PhysicalStorageBuffer as u32
                                || x == StorageClass::Function as u32
                                || x == StorageClass::Private as u32
                                || x == StorageClass::Input as u32
                    ) {
                        body_ok = false;
                        break;
                    }
                }
            }
            if !body_ok {
                break;
            }
        }
        if !body_ok {
            continue;
        }
        if preds[latch].iter().any(|&p| p != body && (p < then_bi || p >= latch)) {
            continue;
        }
        // Reject escaping defs UNLESS they are:
        // - header OpPhis (remapped to pre_val),
        // - latch fuel_next (remapped to phi.pre_val), or
        // - defined in `{h, body, then_bi, latch}` (all dominate `exit` after unwrap).
        let hdr_phi_set: HashSet<u32> = hdr_phis.iter().map(|p| p.res).collect();
        let fuel_next_set: HashSet<u32> = fuel_next_remaps.iter().map(|&(n, _)| n).collect();
        let mut escapes_bad = false;
        let then_dom = preds[then_bi].len() == 1 && preds[then_bi][0] == body;
        for &bi in &loop_blks {
            let dom_exit = bi == h || bi == body || (bi == then_bi && then_dom) || bi == latch;
            for inst in &f.blocks[bi].1 {
                if let Some(d) = inst_def(inst) {
                    if hdr_phi_set.contains(&d) || fuel_next_set.contains(&d) || dom_exit {
                        continue;
                    }
                    if let Some(us) = use_blks.get(&d)
                        && us.iter().any(|&ub| !loop_blks.contains(&ub))
                    {
                        escapes_bad = true;
                        break;
                    }
                }
            }
            if escapes_bad {
                break;
            }
        }
        if escapes_bad {
            continue;
        }
        // Reject if any header OpPhi's `pre_val` is defined inside this loop.
        if hdr_phis.iter().any(|p| def_blk.get(&p.pre_val).is_some_and(|b| loop_blks.contains(b))) {
            continue;
        }
        cands.push(Candidate {
            header: h,
            body,
            then_bi,
            latch,
            exit,
            hdr_phis,
            bc_res,
            eq_res,
            neq_res,
            src_val,
            shared_fuel,
            ssa_fuel,
            fuel_next_remaps,
            local_limit,
            loop_blks,
        });
    }
    if cands.is_empty() {
        return 0;
    }

    // Verify shared Function-var fuel budgets.
    let mut safe_fuel_vars: HashSet<u32> = HashSet::default();
    let mut min_lim_by_var: HashMap<u32, u64> = HashMap::default();
    for c in &cands {
        if let Some((fv, lim)) = c.shared_fuel {
            min_lim_by_var.entry(fv).and_modify(|m| *m = (*m).min(lim)).or_insert(lim);
        }
    }
    for (&fv, &lim) in &min_lim_by_var {
        if (total_bf_ops as u64).saturating_mul(WAVE64_MAX_ITERS) <= lim {
            safe_fuel_vars.insert(fv);
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut unwrapped = 0usize;
    let mut used_blks: HashSet<usize> = HashSet::default();
    for c in cands {
        if c.local_limit.is_some_and(|l| l < WAVE64_MAX_ITERS) {
            continue;
        }
        if let Some((fv, _)) = c.shared_fuel
            && !safe_fuel_vars.contains(&fv)
        {
            continue;
        }
        if let Some((phi_res, _, lim)) = c.ssa_fuel {
            let Some(&pre) = wf_fuel_phi_pre.get(&phi_res) else {
                continue;
            };
            if !ssa_fuel_origin_bounded(
                pre,
                lim,
                total_bf_ops,
                &defs,
                const_u64,
                &wf_fuel_phi_pre,
                &wf_fuel_next_to_phi,
            ) {
                continue;
            }
        }
        if c.loop_blks.iter().any(|b| used_blks.contains(b)) {
            continue;
        }
        for &b in &c.loop_blks {
            used_blks.insert(b);
        }
        remap.insert(c.bc_res, c.src_val);
        remap.insert(c.eq_res, true_id);
        remap.insert(c.neq_res, false_id);
        for hp in &c.hdr_phis {
            remap.insert(hp.res, hp.pre_val);
        }
        for &(next_id, pre_val) in &c.fuel_next_remaps {
            remap.insert(next_id, pre_val);
        }

        // Rewrite header -> OpBranch %body.
        let body_lbl = f.blocks[c.body].0;
        f.blocks[c.header].1 = vec![enc(OP_BRANCH, &[body_lbl])];
        // Rewrite body -> optional leading Function load + OpBranch %then.
        let then_lbl = f.blocks[c.then_bi].0;
        let bbody = &mut f.blocks[c.body].1;
        let leading_load = (bbody.len() == 5).then(|| bbody[0].clone());
        bbody.clear();
        if let Some(ld) = leading_load {
            bbody.push(ld);
        }
        bbody.push(enc(OP_BRANCH, &[then_lbl]));
        // Rewrite latch: drop body edge from OpPhis, drop fuel ops, OpBranch %exit.
        let body_lbl_id = f.blocks[c.body].0;
        let exit_lbl = f.blocks[c.exit].0;
        let mut new_latch = Vec::new();
        for inst in &f.blocks[c.latch].1 {
            if inst_op(inst) == OP_PHI && inst.len() >= 5 {
                let mut pairs = Vec::new();
                let mut i = 3;
                while i + 1 < inst.len() {
                    if inst[i + 1] != body_lbl_id {
                        pairs.push((inst[i], inst[i + 1]));
                    }
                    i += 2;
                }
                if pairs.len() == 1 {
                    remap.insert(inst[2], pairs[0].0);
                } else if pairs.len() > 1 {
                    let mut ops = vec![inst[1], inst[2]];
                    for (v, l) in pairs {
                        ops.push(v);
                        ops.push(l);
                    }
                    new_latch.push(enc(OP_PHI, &ops));
                }
            }
        }
        new_latch.push(enc(OP_BRANCH, &[exit_lbl]));
        f.blocks[c.latch].1 = new_latch;
        unwrapped += 1;
    }

    if unwrapped == 0 {
        return 0;
    }
    for (_, body) in &mut f.blocks {
        for inst in body {
            rewrite_map(inst, &remap);
        }
    }
    unwrapped
}
