//! Pure-read `PhysicalStorageBuffer` + `NonWritable` `StorageBuffer` waterfall
//! loop unwrapping for [`super::rt_resolve_slim`].
//!
//! Many `CS_RaytracingResolve` / `CS_RaytraceVBuffer` shaders (`64bcafb8`: 21+4
//! pure loops, `0f82c700`: 48 pure `NonWritable` root-table + PSB loops) wrap
//! descriptor-table loads in `OpGroupNonUniformBroadcastFirst` waterfall loops
//! even though Vulkan 1.4 `PhysicalStorageBuffer` and `NonWritable`
//! `StorageBuffer` loads are natively valid per-lane. Supports both
//! `Function`-variable fuel/result patterns, SSA-promoted multi-`OpPhi` headers
//! (via [`wf_phi`]), and optional empty-diamond preamble blocks before the
//! `eq` branch (as emitted in `0f82c700`).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE,
};
use super::ir::{
    FnIr, ModIr, OP_GROUP_BCAST_FIRST, OP_IEQ, OP_LOAD, OP_PHI, OP_STORE, build_cfg, enc, inst_def,
    inst_op, rewrite_map, visit_inst_values,
};
use super::meta::MemMeta;

#[path = "rt_resolve_slim_wf_phi.rs"]
mod wf_phi;
use wf_phi::{
    HdrPhi, LatchInfo, LatchQuery, collect_ptr_sc, is_allowed_body_load, is_forbidden_in_body,
    parse_hdr_phis, parse_latch, ssa_fuel_origin_bounded,
};

const WAVE64_MAX_ITERS: u64 = 64;

struct Candidate {
    header: usize,
    body: usize,
    branch_bi: usize,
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
    keep_body_prefix: Vec<Vec<u32>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WfStats {
    pub(super) loops_unwrapped: usize,
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, WfStats)> {
    let mut m = ModIr::parse(bytes)?;
    let meta = MemMeta::from_mod(&m);
    let mut stats = WfStats::default();
    let true_id = m.ensure_bool_const(true)?;
    let false_id = m.ensure_bool_const(false)?;
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        if f.blocks.len() < 5 {
            continue;
        }
        stats.loops_unwrapped += unwrap_fn(f, &m, &meta, true_id, false_id);
    }
    m.funcs = fns;
    (stats.loops_unwrapped > 0).then(|| (m.finish(), stats))
}

/// Checks whether `body` is a valid `BroadcastFirst` block, allowing:
/// - direct `[optional Function load] bc; eq; SelectionMerge latch; BranchCond eq then latch`
/// - OR extended preamble (`0f82c700`): `bc; eq;` + pure/`NonWritable` loads + empty
///   `SelectionMerge %m; BranchCond _ %e %m` where `%e: [Branch %m]` and
///   `%m: [SelectionMerge %latch; BranchCond %eq %then %latch]`.
#[allow(clippy::type_complexity)]
fn parse_bf_body(
    f: &FnIr,
    body_bi: usize,
    l2i: &HashMap<u32, usize>,
    ptr_sc: &HashMap<u32, u32>,
    imm_ptrs: &HashSet<u32>,
    meta: &MemMeta,
    preds: &[Vec<usize>],
) -> Option<(u32, u32, u32, usize, usize, usize, Vec<usize>, Vec<Vec<u32>>)> {
    let bbody = &f.blocks[body_bi].1;
    let bc_pos = bbody.iter().position(|i| inst_op(i) == OP_GROUP_BCAST_FIRST)?;
    let bc_i = &bbody[bc_pos];
    if bc_i.len() != 5 || bc_pos + 3 >= bbody.len() {
        return None;
    }
    let eq_i = &bbody[bc_pos + 1];
    if inst_op(eq_i) != OP_IEQ || eq_i.len() != 5 {
        return None;
    }
    let (bc_res, src_val, eq_res) = (bc_i[2], bc_i[4], eq_i[2]);
    if !((eq_i[3] == bc_res && eq_i[4] == src_val) || (eq_i[3] == src_val && eq_i[4] == bc_res)) {
        return None;
    }
    // Check all ops before `bc_pos` are Function/immutable loads (no side effects).
    let mut keep_prefix = Vec::new();
    for inst in &bbody[..bc_pos] {
        if inst_op(inst) == OP_LOAD
            && inst.len() >= 4
            && ptr_sc.get(&inst[3]).copied() == Some(StorageClass::Function as u32)
        {
            keep_prefix.push(inst.clone());
        } else {
            return None;
        }
    }
    // Fast path: classic 4/5-instruction block.
    if bc_pos + 4 == bbody.len() {
        let (sm_i, br_i) = (&bbody[bc_pos + 2], &bbody[bc_pos + 3]);
        if inst_op(sm_i) == OP_SELECTION_MERGE
            && inst_op(br_i) == OP_BRANCH_CONDITIONAL
            && br_i.len() >= 4
            && br_i[1] == eq_res
            && br_i[3] == sm_i[1]
        {
            let (&then_bi, &latch) = (l2i.get(&br_i[2])?, l2i.get(&sm_i[1])?);
            return Some((bc_res, eq_res, src_val, body_bi, then_bi, latch, vec![], keep_prefix));
        }
    }
    // Extended path (`0f82c700`): pure/NonWritable preamble + empty skip diamond.
    if bbody.len() < bc_pos + 4 || bbody.len() > bc_pos + 16 {
        return None;
    }
    let (sm_i, br_i) = (&bbody[bbody.len() - 2], &bbody[bbody.len() - 1]);
    if inst_op(sm_i) != OP_SELECTION_MERGE || inst_op(br_i) != OP_BRANCH_CONDITIONAL || br_i.len() < 4 {
        return None;
    }
    if br_i[3] != sm_i[1] {
        return None;
    }
    // Check preamble ops in `bbody[bc_pos+2 .. len-2]` are strictly pure / immutable loads.
    for inst in &bbody[bc_pos + 2..bbody.len() - 2] {
        let op = inst_op(inst);
        if is_forbidden_in_body(op) || op == OP_STORE || op == OP_PHI {
            return None;
        }
        if op == OP_LOAD && (inst.len() < 4 || !is_allowed_body_load(inst[3], ptr_sc, imm_ptrs, meta)) {
            return None;
        }
        // Only keep preamble ops whose result doesn't depend on `bc_res` / `eq_res`? Wait:
        // `bc_res` is remapped to `src_val` and `eq_res` to `true`, so keeping them is 100% valid!
        keep_prefix.push(inst.clone());
    }
    let (&empty_bi, &skip_bi) = (l2i.get(&br_i[2])?, l2i.get(&sm_i[1])?);
    if f.blocks[empty_bi].1.len() != 1
        || inst_op(&f.blocks[empty_bi].1[0]) != OP_BRANCH
        || f.blocks[empty_bi].1[0][1] != f.blocks[skip_bi].0
        || preds[empty_bi].len() != 1
    {
        return None;
    }
    let sbody = &f.blocks[skip_bi].1;
    if sbody.len() != 2
        || inst_op(&sbody[0]) != OP_SELECTION_MERGE
        || inst_op(&sbody[1]) != OP_BRANCH_CONDITIONAL
        || sbody[1].len() < 4
        || sbody[1][1] != eq_res
        || sbody[1][3] != sbody[0][1]
    {
        return None;
    }
    let (&then_bi, &latch) = (l2i.get(&sbody[1][2])?, l2i.get(&sbody[0][1])?);
    if preds[skip_bi].len() != 2 {
        return None;
    }
    Some((
        bc_res,
        eq_res,
        src_val,
        skip_bi,
        then_bi,
        latch,
        vec![empty_bi, skip_bi],
        keep_prefix,
    ))
}

fn unwrap_fn(f: &mut FnIr, m: &ModIr, meta: &MemMeta, true_id: u32, false_id: u32) -> usize {
    let n = f.blocks.len();
    let ptr_sc = collect_ptr_sc(f, m);
    let mut imm_ptrs: HashSet<u32> = HashSet::default();
    for _ in 0..2 {
        for (_, body) in &f.blocks {
            for inst in body {
                if let Some(d) = inst_def(inst)
                    && meta.is_immutable_ac(inst, m, &imm_ptrs)
                {
                    imm_ptrs.insert(d);
                }
            }
        }
    }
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

    // First harvest SSA fuel chains from ALL valid BroadcastFirst headers (even
    // image-fetch ones we won't unwrap) so downstream pure loops can prove their
    // shared fuel originated at 0 and stays strictly below `limit`.
    wf_phi::collect_all_bf_fuel_links(
        f,
        &l2i,
        &preds,
        &ptr_sc,
        &m.const_u64,
        &mut wf_fuel_phi_pre,
        &mut wf_fuel_next_to_phi,
    );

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
        let Some((bc_res, eq_res, src_val, branch_bi, then_bi, latch, extra_blks, keep_body_prefix)) =
            parse_bf_body(f, body, &l2i, &ptr_sc, &imm_ptrs, meta, &preds)
        else {
            continue;
        };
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
        // Reject if `src_val` is a header OpPhi (not loop-invariant).
        if hdr_phis.iter().any(|p| p.res == src_val) {
            continue;
        }
        // If `src_val` is loaded from a Function variable inside `body`, verify that
        // variable is never stored inside `[then_bi..=latch]`.
        let src_fn_var = defs.get(&src_val).and_then(|d| {
            (inst_op(d) == OP_LOAD
                && d.len() >= 4
                && def_blk.get(&src_val).copied() == Some(body)
                && ptr_sc.get(&d[3]).copied() == Some(StorageClass::Function as u32))
            .then_some(d[3])
        });
        if let Some(sv) = src_fn_var
            && (then_bi..=latch).any(|bi| {
                f.blocks[bi]
                    .1
                    .iter()
                    .any(|i| inst_op(i) == OP_STORE && i.len() >= 2 && i[1] == sv)
            })
        {
            continue;
        }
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
                const_u64: &m.const_u64,
            },
            latch,
        )
        else {
            continue;
        };
        if let Some((phi_res, next_res, _)) = ssa_fuel
            && let Some(hp) = hdr_phis.iter().find(|p| p.res == phi_res)
        {
            wf_fuel_phi_pre.insert(phi_res, hp.pre_val);
            wf_fuel_next_to_phi.insert(next_res, phi_res);
        }

        let mut loop_blks = HashSet::default();
        loop_blks.insert(h);
        loop_blks.insert(body);
        loop_blks.insert(latch);
        for eb in extra_blks {
            loop_blks.insert(eb);
        }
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
                } else if op == OP_LOAD
                    && inst.len() >= 4
                    && !is_allowed_body_load(inst[3], &ptr_sc, &imm_ptrs, meta)
                {
                    body_ok = false;
                    break;
                }
            }
            if !body_ok {
                break;
            }
        }
        if !body_ok {
            continue;
        }
        if preds[latch].iter().any(|&p| p != branch_bi && (p < then_bi || p >= latch)) {
            continue;
        }
        let hdr_phi_set: HashSet<u32> = hdr_phis.iter().map(|p| p.res).collect();
        let fuel_next_set: HashSet<u32> = fuel_next_remaps.iter().map(|&(n, _)| n).collect();
        let mut escapes_bad = false;
        let then_dom = preds[then_bi].len() == 1 && preds[then_bi][0] == branch_bi;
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
        if hdr_phis.iter().any(|p| def_blk.get(&p.pre_val).is_some_and(|b| loop_blks.contains(b))) {
            continue;
        }
        cands.push(Candidate {
            header: h,
            body,
            branch_bi,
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
            keep_body_prefix,
        });
    }
    if cands.is_empty() {
        return 0;
    }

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
                &m.const_u64,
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

        let body_lbl = f.blocks[c.body].0;
        f.blocks[c.header].1 = vec![enc(OP_BRANCH, &[body_lbl])];
        let then_lbl = f.blocks[c.then_bi].0;
        let bbody = &mut f.blocks[c.body].1;
        bbody.clear();
        bbody.extend(c.keep_body_prefix);
        bbody.push(enc(OP_BRANCH, &[then_lbl]));

        let branch_lbl_id = f.blocks[c.branch_bi].0;
        let exit_lbl = f.blocks[c.exit].0;
        let mut new_latch = Vec::new();
        for inst in &f.blocks[c.latch].1 {
            if inst_op(inst) == OP_PHI && inst.len() >= 5 {
                let mut pairs = Vec::new();
                let mut i = 3;
                while i + 1 < inst.len() {
                    if inst[i + 1] != branch_lbl_id {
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
