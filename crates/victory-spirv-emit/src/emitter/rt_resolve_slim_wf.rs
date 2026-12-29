//! Pure-read `PhysicalStorageBuffer` waterfall loop unwrapping for
//! [`super::rt_resolve_slim`].
//!
//! Many `CS_RaytracingResolve` shaders (`64bcafb8` #1 shader: 21 loops,
//! `5cfa847a`: 49 loops) wrap descriptor-table loads from `PhysicalStorageBuffer`
//! in `OpGroupNonUniformBroadcastFirst` waterfall loops even though Vulkan 1.4
//! `PhysicalStorageBuffer` loads are natively valid per-lane with non-uniform
//! 64-bit addresses. When a waterfall loop body executes strictly pure ops plus
//! `PhysicalStorageBuffer` / `Function` / `Private` / `Input` loads (zero
//! barriers, atomics, calls, image/sampled ops, other subgroup ops, or
//! non-`Function` stores), and loop fuel is provably sufficient for wave64,
//! replacing `BroadcastFirst(k)` with `k` and removing the loop backedge is
//! strictly bit-exact across wave32 and wave64.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE,
};
use super::ir::{
    FnIr, ModIr, OP_ACCESS_CHAIN, OP_CONTROL_BARRIER, OP_CONVERT_UTOPTR, OP_FUNCTION_CALL,
    OP_GROUP_BCAST_FIRST, OP_IADD, OP_IEQ, OP_INEQ, OP_KILL, OP_LOAD, OP_LOG_AND, OP_MEMORY_BARRIER,
    OP_PHI, OP_SELECT, OP_STORE, OP_ULE, OP_VARIABLE, build_cfg, enc, inst_def, inst_op,
    rewrite_map, term_succs, visit_inst_values,
};

const WAVE64_MAX_ITERS: u64 = 64;
const OP_DEMOTE: u32 = 5380; // OpDemoteToHelperInvocation (SPV_EXT_demote_to_helper_invocation)
const OP_IMAGE_DREF_GATHER: u32 = 97; // OpImageDrefGather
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
    pre: usize,
    header: usize,
    body: usize,
    then_bi: usize,
    latch: usize,
    exit: usize,
    iter_phi: Option<u32>,
    bc_res: u32,
    eq_res: u32,
    neq_res: Option<u32>,
    src_val: u32,
    /// Shared `Function` fuel variable and its upper bound if present in latch.
    shared_fuel: Option<(u32, u64)>,
    /// Per-loop fuel limit checked against `iter_phi + 1 <= limit`.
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
    let i32_ty = m.i32_ty;
    let zero_i32 = if i32_ty != 0 { m.ensure_int_const(i32_ty, 0) } else { None };
    for f in &mut m.funcs {
        if f.blocks.len() < 5 {
            continue;
        }
        stats.loops_unwrapped += unwrap_fn(f, &m.ptr_tys, &m.var_ptr_ty, &m.const_u64, true_id, false_id, zero_i32);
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
    if (OP_GROUP_NONUNIFORM_START..=OP_GROUP_NONUNIFORM_END).contains(&op) {
        return true;
    }
    if (OP_ATOMIC_MIN_OP..=OP_ATOMIC_MAX_OP).contains(&op) {
        return true;
    }
    if (OP_IMAGE_SAMPLE_MIN..=OP_IMAGE_QUERY_MAX).contains(&op) {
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

struct LatchInfo {
    neq_res: u32,
    local_limit: Option<u64>,
    shared_fuel: Option<(u32, u64)>,
}

struct LatchQuery<'a> {
    f: &'a FnIr,
    header_lbl: u32,
    exit_lbl: u32,
    bc_res: u32,
    src_val: u32,
    iter_phi: Option<u32>,
    ptr_sc: &'a HashMap<u32, u32>,
    const_u64: &'a HashMap<u32, (u32, u64)>,
}

fn parse_latch(q: LatchQuery<'_>, latch: usize) -> Option<LatchInfo> {
    let body = &q.f.blocks[latch].1;
    let term = body.last()?;
    if inst_op(term) != OP_BRANCH_CONDITIONAL || term.len() < 4 {
        return None;
    }
    if term[2] != q.header_lbl || term[3] != q.exit_lbl {
        return None;
    }
    let (bc_res, src_val, iter_phi, ptr_sc, const_u64) =
        (q.bc_res, q.src_val, q.iter_phi, q.ptr_sc, q.const_u64);
    // Find `neq = OpINotEqual bc_res src_val` (either operand order).
    let mut neq_res = None;
    let mut local_limit = None;
    let mut shared_fuel = None;
    let mut fuel_load_to_var: HashMap<u32, u32> = HashMap::default();
    let mut fuel_add_to_var: HashMap<u32, u32> = HashMap::default();
    for inst in body {
        let op = inst_op(inst);
        if op == OP_INEQ
            && inst.len() == 5
            && ((inst[3] == bc_res && inst[4] == src_val)
                || (inst[3] == src_val && inst[4] == bc_res))
        {
            neq_res = Some(inst[2]);
        } else if op == OP_LOAD
            && inst.len() >= 4
            && ptr_sc.get(&inst[3]).copied() == Some(StorageClass::Function as u32)
        {
            fuel_load_to_var.insert(inst[2], inst[3]);
        } else if op == OP_IADD && inst.len() == 5 {
            if let Some(&v) = fuel_load_to_var.get(&inst[3]) {
                fuel_add_to_var.insert(inst[2], v);
            } else if let Some(&v) = fuel_load_to_var.get(&inst[4]) {
                fuel_add_to_var.insert(inst[2], v);
            }
            if let Some(phi) = iter_phi
                && (inst[3] == phi || inst[4] == phi)
            {
                let add_id = inst[2];
                for chk in body {
                    if inst_op(chk) == OP_ULE && chk.len() == 5 && chk[3] == add_id
                        && let Some(&(_, lim)) = const_u64.get(&chk[4])
                    {
                        local_limit = Some(lim);
                    }
                }
            }
        } else if op == OP_ULE && inst.len() == 5 {
            if let Some(&v) = fuel_add_to_var.get(&inst[3])
                && let Some(&(_, lim)) = const_u64.get(&inst[4])
            {
                shared_fuel = Some((v, lim));
            }
        } else if !matches!(op, OP_PHI | OP_SELECT | OP_LOG_AND | OP_STORE | OP_BRANCH_CONDITIONAL) {
            return None;
        }
    }
    let neq = neq_res?;
    // Ensure the branch condition is either `neq` directly or an AND tree containing `neq`.
    let cond = term[1];
    let mut cond_ok = cond == neq;
    if !cond_ok {
        let mut stack = vec![cond];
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
    if !cond_ok {
        return None;
    }
    Some(LatchInfo { neq_res: neq, local_limit, shared_fuel })
}

fn unwrap_fn(
    f: &mut FnIr,
    ptr_tys: &HashMap<u32, (u32, u32)>,
    var_ptr_ty: &HashMap<u32, u32>,
    const_u64: &HashMap<u32, (u32, u64)>,
    true_id: u32,
    false_id: u32,
    zero_i32: Option<u32>,
) -> usize {
    let n = f.blocks.len();
    let ptr_sc = collect_ptr_sc(f, ptr_tys, var_ptr_ty);
    let (succs, preds) = build_cfg(&f.blocks);
    let l2i: HashMap<u32, usize> = f.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();

    // Index all defs & uses once (O(N)) to verify zero escaping values.
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    let mut use_blks: HashMap<u32, Vec<usize>> = HashMap::default();
    let mut fn_var_reads: HashMap<u32, usize> = HashMap::default();
    let mut fn_var_latch_writes: HashMap<u32, usize> = HashMap::default();
    let mut all_wf_fuel_users: HashMap<u32, usize> = HashMap::default();

    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                def_blk.insert(d, bi);
            }
            if inst_op(inst) == OP_LOAD
                && inst.len() >= 4
                && ptr_sc.get(&inst[3]).copied() == Some(StorageClass::Function as u32)
            {
                *fn_var_reads.entry(inst[3]).or_insert(0) += 1;
            }
            visit_inst_values(inst, |u| {
                use_blks.entry(u).or_default().push(bi);
            });
        }
    }

    // Also count EVERY `BroadcastFirst` loop sharing a fuel variable (even non-pure image ones)
    // so our fuel budget bound `total_wf_loops * 64 <= limit` is strictly sound across the function.
    let mut bf_header_count = 0usize;
    let mut cands = Vec::new();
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
        bf_header_count += 1;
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
        // Check header has only optional iter_phi + LoopMerge + Branch.
        let mut iter_phi = None;
        let mut hdr_ok = true;
        for inst in hbody {
            match inst_op(inst) {
                OP_PHI if iter_phi.is_none() => iter_phi = Some(inst[2]),
                OP_LOOP_MERGE | OP_BRANCH => {}
                _ => {
                    hdr_ok = false;
                    break;
                }
            }
        }
        if !hdr_ok {
            continue;
        }
        let Some(LatchInfo { neq_res, local_limit, shared_fuel }) = parse_latch(
            LatchQuery {
                f,
                header_lbl: f.blocks[h].0,
                exit_lbl,
                bc_res,
                src_val,
                iter_phi,
                ptr_sc: &ptr_sc,
                const_u64,
            },
            latch,
        ) else {
            continue;
        };
        if let Some((fv, _)) = shared_fuel {
            *all_wf_fuel_users.entry(fv).or_insert(0) += 1;
            for inst in &f.blocks[latch].1 {
                if inst_op(inst) == OP_STORE && inst.len() >= 2 && inst[1] == fv {
                    *fn_var_latch_writes.entry(fv).or_insert(0) += 1;
                }
            }
        }
        // Gather all blocks inside [then_bi .. latch) and verify strictly pure + PSB-only reads.
        let mut loop_blks = HashSet::default();
        loop_blks.insert(h);
        loop_blks.insert(body);
        loop_blks.insert(latch);
        let mut body_ok = true;
        for bi in then_bi..latch {
            loop_blks.insert(bi);
            // No block in [then_bi..latch) may jump outside [then_bi..=latch].
            for &s in &succs[bi] {
                if s < then_bi || s > latch {
                    body_ok = false;
                    break;
                }
            }
            if !body_ok {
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
        // Check latch is only reached from `body` and blocks in [then_bi..latch).
        if preds[latch].iter().any(|&p| p != body && (p < then_bi || p >= latch)) {
            continue;
        }
        // Check no value defined inside loop escapes outside (except iter_phi replaced by 0).
        let mut escapes = false;
        for &bi in &loop_blks {
            for inst in &f.blocks[bi].1 {
                if let Some(d) = inst_def(inst) {
                    if Some(d) == iter_phi {
                        continue;
                    }
                    if let Some(us) = use_blks.get(&d)
                        && us.iter().any(|&ub| !loop_blks.contains(&ub))
                    {
                        escapes = true;
                        break;
                    }
                }
            }
            if escapes {
                break;
            }
        }
        if escapes {
            continue;
        }
        cands.push(Candidate {
            pre,
            header: h,
            body,
            then_bi,
            latch,
            exit,
            iter_phi,
            bc_res,
            eq_res,
            neq_res: Some(neq_res),
            src_val,
            shared_fuel,
            local_limit,
            loop_blks,
        });
    }
    if cands.is_empty() {
        return 0;
    }

    // Check shared fuel budget is provably safe for wave64 across ALL `BroadcastFirst` loops.
    let mut safe_fuel_vars: HashSet<u32> = HashSet::default();
    let mut min_lim_by_var: HashMap<u32, u64> = HashMap::default();
    for c in &cands {
        if let Some((fv, lim)) = c.shared_fuel {
            min_lim_by_var
                .entry(fv)
                .and_modify(|m| *m = (*m).min(lim))
                .or_insert(lim);
        }
    }
    for (&fv, &lim) in &min_lim_by_var {
        if (bf_header_count as u64).saturating_mul(WAVE64_MAX_ITERS) <= lim {
            safe_fuel_vars.insert(fv);
        }
    }
    let _ = (fn_var_reads, fn_var_latch_writes);

    // Apply unwraps in one clean pass.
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
        if c.loop_blks.iter().any(|b| used_blks.contains(b)) {
            continue;
        }
        let _ = (c.pre, c.then_bi, c.exit);
        for &b in &c.loop_blks {
            used_blks.insert(b);
        }
        remap.insert(c.bc_res, c.src_val);
        remap.insert(c.eq_res, true_id);
        if let Some(nr) = c.neq_res {
            remap.insert(nr, false_id);
        }
        if let Some(phi) = c.iter_phi {
            if let Some(z) = zero_i32 {
                remap.insert(phi, z);
            } else {
                continue;
            }
        }
        // Rewrite header: drop iter_phi and OpLoopMerge, keep OpBranch %body.
        let body_lbl = f.blocks[c.body].0;
        f.blocks[c.header].1 = vec![enc(OP_BRANCH, &[body_lbl])];
        // Rewrite body: keep optional leading OpLoad, replace SelectionMerge+BranchCond -> OpBranch %then.
        let then_lbl = f.blocks[c.then_bi].0;
        let bbody = &mut f.blocks[c.body].1;
        let leading_load = (bbody.len() == 5).then(|| bbody[0].clone());
        bbody.clear();
        if let Some(ld) = leading_load {
            bbody.push(ld);
        }
        bbody.push(enc(OP_BRANCH, &[then_lbl]));
        // Rewrite latch: drop body's incoming entry from any OpPhi in latch, drop fuel ops, Branch %exit.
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
    // Note: header/body/latch labels stay valid for any OpPhi in exit referencing latch.
    let _ = term_succs;
    unwrapped
}
