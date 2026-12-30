//! Loop-invariant preheader hoisting for [`super::screenprobes_slim_loop`]:
//! hoists pure non-trapping scalar ops and provably-safe `UniformConstant`
//! descriptor `OpAccessChain`/`OpLoad` instructions into dedicated loop preheaders.

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::OP_BRANCH_CONDITIONAL;
use super::super::late_gvn::is_literal_tail;
use super::ir::{
    FnBlocks, ModInfo, OP_ACCESS_CHAIN, OP_BAND, OP_BOR, OP_BXOR, OP_EXT_COS, OP_EXT_EXP2,
    OP_EXT_FIND_ILSB, OP_EXT_FLOOR, OP_EXT_FMAX, OP_EXT_FMIN, OP_EXT_FRACT, OP_EXT_INST,
    OP_EXT_INVERSE_SQRT, OP_EXT_LOG2, OP_EXT_NMAX, OP_EXT_NMIN, OP_EXT_PACK_HALF,
    OP_EXT_ROUND_EVEN, OP_EXT_SIN, OP_EXT_SMAX, OP_EXT_SMIN, OP_EXT_SQRT, OP_EXT_TRUNC,
    OP_EXT_UMAX, OP_EXT_UMIN, OP_EXT_UNPACK_HALF, OP_FADD, OP_FMUL, OP_IADD, OP_IEQUAL, OP_IMAGE,
    OP_IMAGE_QUERY_SIZE_LOD, OP_IMUL, OP_INOTEQUAL, OP_IN_BOUNDS_AC, OP_LOAD, OP_LOGICAL_AND,
    OP_LOGICAL_OR, OP_PHI, OP_SAMPLED_IMAGE, OP_STORE, OP_UMUL_EXTENDED, SC_UNIFORM_CONSTANT,
    for_each_ref_id, inst_def, inst_op, is_pure_op_for_hoist, remap_value_ids,
};
use super::loop_opt::{LoopRegion, find_structured_loops};

#[derive(Clone, PartialEq, Eq, Hash)]
struct HoistKey {
    op: u32,
    ty: u32,
    nc: bool,
    args: Vec<u32>,
}

fn hoist_key(iw: &[u32], def: u32, info: &ModInfo) -> HoistKey {
    let op = inst_op(iw);
    let mut args = Vec::with_capacity(iw.len().saturating_sub(3));
    if op == OP_EXT_INST && iw.len() >= 5 {
        args.push(iw[3]);
        args.push(iw[4]);
        args.extend_from_slice(&iw[5..]);
        if matches!(
            iw[4],
            OP_EXT_FMIN | OP_EXT_FMAX | OP_EXT_NMIN | OP_EXT_NMAX | OP_EXT_SMIN | OP_EXT_SMAX
                | OP_EXT_UMIN | OP_EXT_UMAX
        ) && args.len() == 4
            && args[2] > args[3]
        {
            args.swap(2, 3);
        }
    } else if iw.len() >= 4 {
        for (p, &id) in iw[3..].iter().enumerate() {
            let _ = is_literal_tail(op, p);
            args.push(id);
        }
        if matches!(
            op,
            OP_IADD | OP_IMUL | OP_BAND | OP_BOR | OP_BXOR | OP_LOGICAL_AND | OP_LOGICAL_OR
                | OP_IEQUAL | OP_INOTEQUAL | OP_FADD | OP_FMUL
        ) && args.len() == 2
            && args[0] > args[1]
        {
            args.swap(0, 1);
        }
    }
    HoistKey { op, ty: iw[1], nc: info.no_contraction.contains(&def), args }
}

fn is_speculative_safe_op(op: u32, iw: &[u32], info: &ModInfo) -> bool {
    if is_pure_op_for_hoist(op, iw, info) || op == OP_UMUL_EXTENDED {
        return true;
    }
    if op == Op::ConvertFToU as u32 || op == Op::ConvertFToS as u32 {
        return true;
    }
    op == OP_EXT_INST
        && info.glsl_ext.is_some()
        && iw.len() >= 5
        && iw[3] == info.glsl_ext.unwrap()
        && matches!(
            iw[4],
            OP_EXT_PACK_HALF
                | OP_EXT_UNPACK_HALF
                | OP_EXT_FIND_ILSB
                | OP_EXT_SQRT
                | OP_EXT_INVERSE_SQRT
                | OP_EXT_TRUNC
                | OP_EXT_ROUND_EVEN
                | OP_EXT_FLOOR
                | OP_EXT_FRACT
                | OP_EXT_EXP2
                | OP_EXT_LOG2
                | OP_EXT_SIN
                | OP_EXT_COS
        )
}

/// Hoists loop-invariant pure ops and provably-safe `UniformConstant` descriptor loads
/// into each loop's dedicated unconditional preheader. When `allow_spec` is true, also
/// speculatively hoists strictly side-effect-free, non-trapping pure math/pack ops from
/// conditional blocks inside the loop (e.g. `typed_enc` inside `7de70a3e`'s mega-loop).
pub(super) fn hoist_invariants(fb: &mut FnBlocks, info: &mut ModInfo, allow_spec: bool) -> (usize, usize) {
    let mut pure_hoisted = 0usize;
    let mut desc_hoisted = 0usize;
    let mut uc_ptrs: HashSet<u32> = info
        .var_sc
        .iter()
        .filter(|(_, sc)| **sc == SC_UNIFORM_CONSTANT)
        .map(|(&id, _)| id)
        .collect();
    let mut uc_ac_key: HashMap<u32, (u32, Vec<u32>)> = HashMap::default();
    let mut uc_ac_blk: Vec<(usize, (u32, Vec<u32>))> = Vec::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for iw in body {
            let op = inst_op(iw);
            if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC)
                && iw.len() >= 4
                && uc_ptrs.contains(&iw[3])
            {
                uc_ptrs.insert(iw[2]);
                let key = (iw[3], iw[4..].to_vec());
                uc_ac_key.insert(iw[2], key.clone());
                uc_ac_blk.push((bi, key));
            }
        }
    }
    let mut uc_ac_by_blk: HashMap<usize, Vec<(u32, Vec<u32>)>> = HashMap::default();
    for (bi, key) in &uc_ac_blk {
        uc_ac_by_blk.entry(*bi).or_default().push(key.clone());
    }
    let fn_vars = super::ir::collect_fn_vars(fb);

    let lmap = fb.label_map();
    let succs = fb.succs(&lmap);
    let preds = FnBlocks::preds(&succs);
    let (idom, _) = fb.idom(&succs);
    let widths = allow_spec.then(|| build_widths(info));
    let init_peak = widths.as_ref().map(|w| fn_peak_dwords(fb, w, &preds));
    let loops = find_structured_loops(fb);
    for lp in loops {
        if let (Some(w), Some(ipk)) = (widths.as_ref(), init_peak) {
            let snap = fb.blocks.clone();
            let drop_snap = info.drop_decos.clone();
            let (p, d) = hoist_one_loop(
                fb,
                info,
                &lp,
                &uc_ptrs,
                &uc_ac_key,
                &uc_ac_by_blk,
                &fn_vars,
                &lmap,
                &preds,
                &idom,
                true,
            );
            if p + d > 0 && fn_peak_dwords(fb, w, &preds) <= ipk {
                pure_hoisted += p;
                desc_hoisted += d;
                continue;
            }
            fb.blocks = snap;
            info.drop_decos = drop_snap;
        }
        let (p, d) = hoist_one_loop(
            fb,
            info,
            &lp,
            &uc_ptrs,
            &uc_ac_key,
            &uc_ac_by_blk,
            &fn_vars,
            &lmap,
            &preds,
            &idom,
            false,
        );
        pure_hoisted += p;
        desc_hoisted += d;
    }
    (pure_hoisted, desc_hoisted)
}

fn build_widths(info: &ModInfo) -> super::super::hoist_gate::Widths {
    let mut bytes = Vec::with_capacity((info.header_end + 8) * 4);
    for &w in &info.words[..info.header_end] {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    if let Some((w, insts)) = super::super::guard_spv::to_words(&bytes) {
        super::super::hoist_gate::Widths::of(&w, &insts)
    } else {
        super::super::hoist_gate::Widths::default()
    }
}

fn fn_peak_dwords(
    fb: &FnBlocks,
    widths: &super::super::hoist_gate::Widths,
    preds: &[Vec<usize>],
) -> u32 {
    let views: Vec<_> =
        fb.blocks.iter().map(|(l, b)| (*l, b.iter().map(Vec::as_slice))).collect();
    let g = super::super::hoist_gate::Gate::new(widths, &views, preds.to_vec(), None);
    g.cap()
}

#[allow(clippy::too_many_arguments)]
fn hoist_one_loop(
    fb: &mut FnBlocks,
    info: &mut ModInfo,
    lp: &LoopRegion,
    uc_ptrs: &HashSet<u32>,
    uc_ac_key: &HashMap<u32, (u32, Vec<u32>)>,
    uc_ac_by_blk: &HashMap<usize, Vec<(u32, Vec<u32>)>>,
    fn_vars: &HashSet<u32>,
    lmap: &HashMap<u32, usize>,
    preds: &[Vec<usize>],
    idom: &[usize],
    allow_spec: bool,
) -> (usize, usize) {
    let mut pure_hoisted = 0usize;
    let mut desc_hoisted = 0usize;
    let mut loop_defs: HashSet<u32> = HashSet::default();
    for &bi in &lp.body {
        for iw in &fb.blocks[bi].1 {
            if let Some(d) = inst_def(iw) {
                loop_defs.insert(d);
            }
        }
    }
    let exit_preds: Vec<usize> =
        preds[lp.merge].iter().copied().filter(|&p| lp.body_set.contains(&p)).collect();
    let must_exec_all_exits = |bi: usize| -> bool {
        bi == lp.header
            || (!exit_preds.is_empty()
                && exit_preds.iter().all(|&ep| FnBlocks::dominates(idom, bi, ep)))
    };
    let must_exec_pure = |bi: usize| -> bool {
        bi == lp.header || FnBlocks::dominates(idom, bi, lp.cont) || must_exec_all_exits(bi)
    };

    // Exact `(base, indices)` keys already accessed along a dominating path (or matching branch arm).
    let mut safe_uc_keys: HashSet<(u32, Vec<u32>)> = HashSet::default();
    for (bi, keys) in uc_ac_by_blk {
        if !lp.body_set.contains(bi) && FnBlocks::dominates(idom, *bi, lp.pre) {
            safe_uc_keys.extend(keys.iter().cloned());
        }
    }
    if preds[lp.pre].len() == 1 {
        let br_blk = preds[lp.pre][0];
        if let Some(br_last) = fb.blocks[br_blk].1.last()
            && inst_op(br_last) == OP_BRANCH_CONDITIONAL
            && br_last.len() >= 4
        {
            let cond = br_last[1];
            let want_true = br_last[2] == fb.blocks[lp.pre].0;
            for (di, (_, dbody)) in fb.blocks.iter().enumerate() {
                if di == br_blk || !FnBlocks::dominates(idom, di, br_blk) {
                    continue;
                }
                if let Some(dlast) = dbody.last()
                    && inst_op(dlast) == OP_BRANCH_CONDITIONAL
                    && dlast.len() >= 4
                    && dlast[1] == cond
                {
                    let target_lbl = if want_true { dlast[2] } else { dlast[3] };
                    if let Some(&arm_bi) = lmap.get(&target_lbl)
                        && let Some(keys) = uc_ac_by_blk.get(&arm_bi)
                    {
                        safe_uc_keys.extend(keys.iter().cloned());
                    }
                }
            }
        }
    }

    let mut hoisted_uc_ptrs: HashSet<u32> = HashSet::default();
    let mut moved: Vec<Vec<u32>> = Vec::new();
    let mut seen_moved: HashMap<HoistKey, u32> = HashMap::default();
    let mut dedup_alias: HashMap<u32, u32> = HashMap::default();
    let mut changed_iter = true;
    while changed_iter {
        changed_iter = false;
        for &bi in &lp.body {
            let must_p = must_exec_pure(bi);
            if !must_p && !allow_spec {
                continue;
            }
            let dom_all = must_exec_all_exits(bi);
            let mut stay = Vec::with_capacity(fb.blocks[bi].1.len());
            for mut iw in fb.blocks[bi].1.drain(..) {
                if !dedup_alias.is_empty() {
                    remap_value_ids(&mut iw, &dedup_alias);
                }
                let op = inst_op(&iw);
                let Some(def) = inst_def(&iw) else {
                    stay.push(iw);
                    continue;
                };
                if op == OP_PHI
                    || op == OP_IMAGE
                    || op == OP_SAMPLED_IMAGE
                    || op == OP_IMAGE_QUERY_SIZE_LOD
                    || (op == OP_LOAD && iw.len() >= 4 && fn_vars.contains(&iw[3]))
                    || op == OP_STORE
                {
                    stay.push(iw);
                    continue;
                }
                let is_uc_ac = must_p
                    && (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC)
                    && iw.len() >= 4
                    && uc_ptrs.contains(&iw[3])
                    && (dom_all || safe_uc_keys.contains(&(iw[3], iw[4..].to_vec())));
                let is_uc_load = must_p
                    && op == OP_LOAD
                    && iw.len() >= 4
                    && uc_ptrs.contains(&iw[3])
                    && (dom_all
                        || hoisted_uc_ptrs.contains(&iw[3])
                        || uc_ac_key.get(&iw[3]).is_some_and(|k| safe_uc_keys.contains(k)));
                let is_pure = if must_p {
                    is_pure_op_for_hoist(op, &iw, info)
                } else {
                    is_speculative_safe_op(op, &iw, info)
                };
                if !(is_uc_ac || is_uc_load || is_pure) {
                    stay.push(iw);
                    continue;
                }
                let mut all_inv = true;
                for_each_ref_id(&iw, |rid| {
                    if loop_defs.contains(&rid) {
                        all_inv = false;
                    }
                });
                if all_inv {
                    loop_defs.remove(&def);
                    if is_uc_ac {
                        hoisted_uc_ptrs.insert(def);
                        desc_hoisted += 1;
                        moved.push(iw);
                    } else if is_uc_load {
                        desc_hoisted += 1;
                        moved.push(iw);
                    } else {
                        let key = hoist_key(&iw, def, info);
                        if let Some(&prev) = seen_moved.get(&key) {
                            dedup_alias.insert(def, prev);
                            info.drop_decos.insert(def);
                            pure_hoisted += 1;
                        } else {
                            seen_moved.insert(key, def);
                            pure_hoisted += 1;
                            moved.push(iw);
                        }
                    }
                    changed_iter = true;
                } else {
                    stay.push(iw);
                }
            }
            fb.blocks[bi].1 = stay;
        }
    }
    if !dedup_alias.is_empty() {
        for (_, body) in &mut fb.blocks {
            for iw in body.iter_mut() {
                remap_value_ids(iw, &dedup_alias);
            }
        }
    }
    if !moved.is_empty() {
        let pre_body = &mut fb.blocks[lp.pre].1;
        let insert_at = pre_body.len().saturating_sub(1);
        pre_body.splice(insert_at..insert_at, moved);
    }
    (pure_hoisted, desc_hoisted)
}
