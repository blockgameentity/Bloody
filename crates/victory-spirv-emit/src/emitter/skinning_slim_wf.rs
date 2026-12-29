//! Duplicate descriptor-resolve waterfall hoisting and provably-safe pure-load
//! waterfall unwrapping for [`super::skinning_slim`].
//!
//! Improvements over `bvh_skin_slim_wf`:
//! - Uses deterministic, fast `victory_spirv::det` maps/sets.
//! - Matches `bbody` with `OpLoad %fn_var` + optional `OpBitcast` before
//!   `OpGroupNonUniformBroadcastFirst` (unlocking the 29 `%129`-reloaded waterfalls
//!   in `fbbc5d5f` `PedVelocity`, `90ca9ea3`, `4a386dc3`, `4ef91da7`).
//! - Uses path-scoped `src_fn_var` clobber checks (only checks blocks on paths from
//!   `ncd` to any loop in the group, not the entire dominated subtree).
//! - Matches both `OP_ULE` and `OP_UGT` fuel-cap checks.

#[path = "skinning_slim_wf_find.rs"]
mod find;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use self::find::{
    collect_ptr_sc, find_wf_loops, fuel_is_provably_safe, is_atomic, nonwritable_sb_loads,
    path_has_store_to,
};
use super::super::guard_spv::{OP_BRANCH, OP_SELECTION_MERGE, find_functions};
use super::ir::{
    FnBlocks, ModMeta, OP_PHI, OP_STORE, OP_UNREACHABLE, common_dom, compute_idom, dominates,
    enc, inst_def, inst_op, remap_inst, remap_labels,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WfStats {
    pub(crate) groups_hoisted: usize,
    pub(crate) resolves_elim: usize,
    pub(crate) loops_unwrapped: usize,
}

impl WfStats {
    pub(crate) fn any(self) -> bool {
        self.groups_hoisted > 0 || self.resolves_elim > 0 || self.loops_unwrapped > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.groups_hoisted += o.groups_hoisted;
        self.resolves_elim += o.resolves_elim;
        self.loops_unwrapped += o.loops_unwrapped;
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WfConfig {
    pub(crate) strict_no_store: bool,
    pub(crate) unwrap_loops: bool,
    pub(crate) max_groups: usize,
    /// If > 0, split any group whose `common_dom` spans more than `max_span` blocks
    /// into tighter local sub-clusters so hoisted descriptor structs stay short-lived.
    pub(crate) max_span: usize,
}

pub(super) fn run(bytes: &[u8], cfg: WfConfig) -> Option<(Vec<u8>, WfStats)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut stats = WfStats::default();
    let mut fn_words = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        let mut fb = FnBlocks::split(&w, &insts[fs..=fe])?;
        if fb.blocks.len() > 8 {
            stats.add(opt_fn(&mut fb, &mut meta, cfg));
        }
        fn_words.push(fb.into_words());
    }
    stats.any().then(|| (meta.finish(fn_words), stats))
}

struct HoistSpec {
    ncd_idx: usize,
    mid_blocks: Vec<(u32, Vec<Vec<u32>>)>,
    new_desc_id: u32,
    grp_loops: Vec<(usize, bool)>,
}

fn opt_fn(fb: &mut FnBlocks, meta: &mut ModMeta, cfg: WfConfig) -> WfStats {
    let mut st = WfStats::default();
    let ptr_sc = collect_ptr_sc(fb, meta);
    let nw_vals = nonwritable_sb_loads(fb, meta);
    let loops = find_wf_loops(fb, meta, &ptr_sc);
    if loops.len() < 2 {
        return st;
    }

    let (idom, preds) = compute_idom(&fb.blocks);
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                def_blk.insert(d, bi);
            }
        }
    }
    let mut store_blks: Vec<usize> = Vec::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        if body.iter().any(|inst| {
            let op = inst_op(inst);
            is_atomic(op)
                || (op == OP_STORE
                    && inst.len() >= 2
                    && ptr_sc.get(&inst[1]).copied()
                        == Some(StorageClass::PhysicalStorageBuffer as u32))
        }) {
            store_blks.push(bi);
        }
    }
    let any_psb_store_before: HashSet<usize> = (0..fb.blocks.len())
        .filter(|&bi| store_blks.iter().any(|&sb| sb != bi && dominates(&idom, sb, bi)))
        .collect();

    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut sig_map: HashMap<Vec<u32>, usize> = HashMap::default();
    for (li, lp) in loops.iter().enumerate() {
        if let Some(&gi) = sig_map.get(&lp.sig) {
            groups[gi].push(li);
        } else {
            sig_map.insert(lp.sig.clone(), groups.len());
            groups.push(vec![li]);
        }
    }
    groups.retain(|v| v.len() >= 2);
    // Optional: split wide groups into tighter local sub-clusters to keep peak live dwords flat.
    if cfg.max_span > 0 {
        let mut split = Vec::new();
        for mut grp in groups {
            grp.sort_unstable_by_key(|&li| loops[li].pre_idx);
            let mut cur = vec![grp[0]];
            let mut cur_ncd = loops[grp[0]].pre_idx;
            for &li in &grp[1..] {
                let p = loops[li].pre_idx;
                if let Some(c) = common_dom(&idom, cur_ncd, p)
                    && p.saturating_sub(c) <= cfg.max_span
                {
                    cur_ncd = c;
                    cur.push(li);
                } else {
                    if cur.len() >= 2 {
                        split.push(cur);
                    }
                    cur = vec![li];
                    cur_ncd = p;
                }
            }
            if cur.len() >= 2 {
                split.push(cur);
            }
        }
        groups = split;
    }
    groups.sort_by_key(|v| std::cmp::Reverse(v.len()));
    if cfg.max_groups > 0 {
        groups.truncate(cfg.max_groups);
    }

    let mut fuel_safe_cache: HashMap<(u32, u32), bool> = HashMap::default();
    let mut touched_blks: HashSet<usize> = HashSet::default();
    let mut specs: Vec<HoistSpec> = Vec::new();

    for grp in groups {
        let first = &loops[grp[0]];
        let strict_ok = grp.iter().all(|&li| !any_psb_store_before.contains(&loops[li].header_idx));
        let ro_heap_ok = first.ext_ops.iter().any(|id| nw_vals.contains(id));
        if cfg.strict_no_store {
            if !strict_ok {
                continue;
            }
        } else if !strict_ok && !ro_heap_ok {
            continue;
        }
        // Compute nearest common dominator across all loops in the group.
        // If `ncd` fails for a `src_fn_var` group (because some later loop is after a store
        // to `src_fn_var`), keep hoisting the largest clean sub-cluster!
        let mut ncd = first.pre_idx;
        let mut ok_dom = true;
        for &li in &grp[1..] {
            let Some(c) = common_dom(&idom, ncd, loops[li].pre_idx) else {
                ok_dom = false;
                break;
            };
            ncd = c;
        }
        if !ok_dom || touched_blks.contains(&ncd) {
            continue;
        }
        let targets: Vec<usize> = grp.iter().map(|&li| loops[li].pre_idx).collect();
        let src_ok = if let Some(fv) = first.src_fn_var {
            !path_has_store_to(fb, &preds, &idom, ncd, &targets, fv)
        } else {
            def_blk.get(&first.src_idx).is_none_or(|&b| dominates(&idom, b, ncd))
        };
        let ext_ok =
            first.ext_ops.iter().all(|id| def_blk.get(id).is_none_or(|&b| dominates(&idom, b, ncd)));
        if !src_ok || !ext_ok {
            continue;
        }
        if grp.iter().any(|&li| {
            touched_blks.contains(&loops[li].header_idx)
                || touched_blks.contains(&loops[li].pre_idx)
        }) {
            continue;
        }
        if cfg.strict_no_store && store_blks.contains(&ncd) {
            continue;
        }

        // Clone `bbody` prefix (`OpLoad` + optional `OpBitcast`) if `src_fn_var` is set.
        let (hoist_src, pre_insts) = if first.src_fn_var.is_some() {
            let mut prefix_clones = Vec::with_capacity(first.prefix_len);
            let mut cur_id = first.src_idx;
            let mut local_map = HashMap::default();
            for orig_i in fb.blocks[first.body_idx].1.iter().take(first.prefix_len) {
                let mut ni = orig_i.clone();
                if let Some(d) = inst_def(&ni) {
                    let nd = meta.fresh_id();
                    local_map.insert(d, nd);
                    ni[2] = nd;
                    cur_id = nd;
                }
                remap_inst(&mut ni, &local_map);
                prefix_clones.push(ni);
            }
            (cur_id, prefix_clones)
        } else {
            (first.src_idx, Vec::new())
        };

        let mut id_map: HashMap<u32, u32> = HashMap::from_iter([(first.bc_res, hoist_src)]);
        let mut lbl_map: HashMap<u32, u32> = HashMap::default();
        let new_merge_lbl = meta.fresh_id();
        lbl_map.insert(fb.blocks[first.resolve_merge_idx].0, new_merge_lbl);
        for (ri, &rb) in first.resolve_blocks.iter().enumerate() {
            // `first.resolve_blocks[0]` is merged directly into `ncd`, so keep `ncd`'s label.
            let mapped = if ri == 0 { fb.blocks[ncd].0 } else { meta.fresh_id() };
            lbl_map.insert(fb.blocks[rb].0, mapped);
            for inst in &fb.blocks[rb].1 {
                if let Some(d) = inst_def(inst) {
                    id_map.insert(d, meta.fresh_id());
                }
            }
        }
        let new_desc_id = meta.fresh_id();
        let mut mid_blocks: Vec<(u32, Vec<Vec<u32>>)> =
            Vec::with_capacity(first.resolve_blocks.len() + 1);
        for &rb in &first.resolve_blocks {
            let new_l = lbl_map[&fb.blocks[rb].0];
            let mut body = Vec::with_capacity(fb.blocks[rb].1.len());
            for orig in &fb.blocks[rb].1 {
                let mut ni = orig.clone();
                if let Some(d) = inst_def(&ni)
                    && let Some(&nd) = id_map.get(&d)
                {
                    if inst_op(&ni) == OP_PHI {
                        ni[2] = nd;
                    } else if let Some(slot) = ni.iter_mut().skip(1).find(|s| **s == d) {
                        *slot = nd;
                    }
                }
                remap_inst(&mut ni, &id_map);
                remap_labels(&mut ni, &lbl_map);
                body.push(ni);
            }
            mid_blocks.push((new_l, body));
        }
        if !pre_insts.is_empty() {
            let mut head = pre_insts;
            head.append(&mut mid_blocks[0].1);
            mid_blocks[0].1 = head;
        }
        let mut new_phi = fb.blocks[first.resolve_merge_idx].1[0].clone();
        new_phi[2] = new_desc_id;
        remap_inst(&mut new_phi, &id_map);
        remap_labels(&mut new_phi, &lbl_map);
        mid_blocks.push((new_merge_lbl, vec![new_phi]));

        let mut grp_loops = Vec::with_capacity(grp.len());
        for &li in &grp {
            let lp = &loops[li];
            let can_unwrap = cfg.unwrap_loops
                && lp.pure_consumer
                && lp.fuel_var.is_some_and(|(fv, cap)| {
                    *fuel_safe_cache
                        .entry((fv, cap))
                        .or_insert_with(|| fuel_is_provably_safe(fb, meta, fv, cap))
                });
            grp_loops.push((li, can_unwrap));
            touched_blks.insert(lp.header_idx);
            touched_blks.insert(lp.pre_idx);
        }
        touched_blks.insert(ncd);
        specs.push(HoistSpec { ncd_idx: ncd, mid_blocks, new_desc_id, grp_loops });
    }

    if specs.is_empty() {
        return st;
    }

    let mut val_replace: HashMap<u32, u32> = HashMap::default();
    type MidBlock = (u32, Vec<Vec<u32>>);
    let mut ncd_splices: Vec<(u32, Vec<MidBlock>)> = Vec::new();
    for spec in specs {
        let ncd_lbl = fb.blocks[spec.ncd_idx].0;
        ncd_splices.push((ncd_lbl, spec.mid_blocks));
        st.groups_hoisted += 1;
        for (li, can_unwrap) in spec.grp_loops {
            let lp = &loops[li];
            st.resolves_elim += 1;
            val_replace.insert(lp.desc_phi, spec.new_desc_id);
            let rm_lbl = fb.blocks[lp.resolve_merge_idx].0;
            fb.blocks[lp.resolve_merge_idx].1.remove(0);

            if can_unwrap {
                st.loops_unwrapped += 1;
                val_replace.insert(lp.bc_res, lp.src_idx);
                if let Some(t) = meta.get_or_add_bool_const(true) {
                    val_replace.insert(lp.eq_res, t);
                }
                let hdr_lbl = fb.blocks[lp.header_idx].0;
                if let Some(term) = fb.blocks[lp.pre_idx].1.last_mut() {
                    remap_labels(term, &HashMap::from_iter([(hdr_lbl, rm_lbl)]));
                }
                let exit_lbl = fb.blocks[lp.exit_idx].0;
                fb.blocks[lp.latch_idx].1.clear();
                fb.blocks[lp.latch_idx].1.push(enc(OP_BRANCH, &[exit_lbl]));
                for &rb in &lp.resolve_blocks {
                    fb.blocks[rb].1.clear();
                    fb.blocks[rb].1.push(enc(OP_UNREACHABLE, &[]));
                }
                for dead in [lp.header_idx, lp.body_idx, lp.then_idx] {
                    fb.blocks[dead].1.clear();
                    fb.blocks[dead].1.push(enc(OP_UNREACHABLE, &[]));
                }
            } else {
                let tlen = fb.blocks[lp.then_idx].1.len();
                if tlen >= 2 {
                    fb.blocks[lp.then_idx].1.truncate(tlen - 2);
                    fb.blocks[lp.then_idx].1.push(enc(OP_BRANCH, &[rm_lbl]));
                }
                for &rb in &lp.resolve_blocks {
                    if rb != lp.then_idx {
                        fb.blocks[rb].1.clear();
                        fb.blocks[rb].1.push(enc(OP_UNREACHABLE, &[]));
                    }
                }
            }
        }
    }

    for (ncd_lbl, mut mid_blocks) in ncd_splices {
        let Some(pos) = fb.blocks.iter().position(|(l, _)| *l == ncd_lbl) else { continue };
        let body = &mut fb.blocks[pos].1;
        let split_at = if body.len() >= 2
            && matches!(
                inst_op(&body[body.len() - 2]),
                OP_SELECTION_MERGE | super::ir::OP_LOOP_MERGE
            )
        {
            body.len() - 2
        } else {
            body.len() - 1
        };
        let tail = body.split_off(split_at);
        let (first_res_lbl, first_res_body) = mid_blocks.remove(0);
        let first_res_fix = HashMap::from_iter([(first_res_lbl, ncd_lbl)]);
        for (_, mb) in &mut mid_blocks {
            for inst in mb {
                if inst_op(inst) == OP_PHI {
                    remap_labels(inst, &first_res_fix);
                }
            }
        }
        body.extend(first_res_body);
        let merge_lbl = mid_blocks.last().unwrap().0;
        let mid_lbls: HashSet<u32> = mid_blocks.iter().map(|(l, _)| *l).collect();
        mid_blocks.last_mut().unwrap().1.extend(tail);
        fb.blocks.splice(pos + 1..pos + 1, mid_blocks);
        let fix = HashMap::from_iter([(ncd_lbl, merge_lbl)]);
        for (lbl, b) in &mut fb.blocks {
            if mid_lbls.contains(lbl) {
                continue;
            }
            for inst in b {
                if inst_op(inst) == OP_PHI {
                    remap_labels(inst, &fix);
                }
            }
        }
    }

    for (_, body) in &mut fb.blocks {
        for inst in body {
            remap_inst(inst, &val_replace);
        }
    }
    fb.prune_unreachable();
    st
}
