//! Duplicate descriptor-resolve waterfall hoisting and provably-safe pure-load
//! waterfall unwrapping for [`super::bvh_skin_slim`].

#[path = "bvh_skin_slim_wf_find.rs"]
mod find;

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;

use self::find::{
    collect_ptr_sc, find_wf_loops, fuel_is_provably_safe, is_atomic, nonwritable_sb_loads,
};
use super::super::guard_spv::{OP_BRANCH, OP_SELECTION_MERGE, find_functions};
use super::ir::{
    FnBlocks, ModMeta, OP_LOOP_MERGE, OP_PHI, OP_STORE, OP_UNREACHABLE, common_dom, compute_idom,
    dominates, enc, inst_def, inst_op, remap_inst, remap_labels,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WfStats {
    pub(super) groups_hoisted: usize,
    pub(super) resolves_elim: usize,
    pub(super) loops_unwrapped: usize,
}

impl WfStats {
    pub(super) fn any(self) -> bool {
        self.groups_hoisted > 0 || self.resolves_elim > 0 || self.loops_unwrapped > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.groups_hoisted += o.groups_hoisted;
        self.resolves_elim += o.resolves_elim;
        self.loops_unwrapped += o.loops_unwrapped;
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WfConfig {
    /// If true, only hoist groups with no PSB store/atomic dominating any loop header.
    pub(super) strict_no_store: bool,
    /// Whether to unwrap pure-read waterfall loops when fuel safety is proven.
    pub(super) unwrap_loops: bool,
    /// Maximum number of groups to hoist (0 = unlimited).
    pub(super) max_groups: usize,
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

    let (idom, _) = compute_idom(&fb.blocks);
    let mut def_blk: HashMap<u32, usize> = HashMap::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                def_blk.insert(d, bi);
            }
        }
    }
    let mut store_blks: HashSet<usize> = HashSet::new();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        if body.iter().any(|inst| {
            let op = inst_op(inst);
            is_atomic(op)
                || (op == OP_STORE
                    && inst.len() >= 2
                    && ptr_sc.get(&inst[1]).copied()
                        == Some(StorageClass::PhysicalStorageBuffer as u32))
        }) {
            store_blks.insert(bi);
        }
    }
    // Single O(N) dom-tree DFS: mark every block strictly dominated by a store block.
    let mut dom_children = vec![Vec::new(); fb.blocks.len()];
    for (bi, &d) in idom.iter().enumerate().skip(1) {
        if d != usize::MAX && d != bi {
            dom_children[d].push(bi);
        }
    }
    let mut any_psb_store_before: HashSet<usize> = HashSet::new();
    if !fb.blocks.is_empty() && !store_blks.is_empty() {
        let mut stack: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((u, saw_store)) = stack.pop() {
            if saw_store {
                any_psb_store_before.insert(u);
            }
            let next_saw = saw_store || store_blks.contains(&u);
            for &c in &dom_children[u] {
                stack.push((c, next_saw));
            }
        }
    }

    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut sig_map: HashMap<Vec<u32>, usize> = HashMap::new();
    for (li, lp) in loops.iter().enumerate() {
        if let Some(&gi) = sig_map.get(&lp.sig) {
            groups[gi].push(li);
        } else {
            sig_map.insert(lp.sig.clone(), groups.len());
            groups.push(vec![li]);
        }
    }
    groups.retain(|v| v.len() >= 2);
    groups.sort_by_key(|v| std::cmp::Reverse(v.len()));
    if cfg.max_groups > 0 {
        groups.truncate(cfg.max_groups);
    }

    let mut fuel_safe_cache: HashMap<(u32, u32), bool> = HashMap::new();
    let mut touched_blks: HashSet<usize> = HashSet::new();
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
        let src_ok = if let Some(fv) = first.src_fn_var {
            // Require zero stores to `fv` in `ncd` or any block dominated by `ncd`.
            let mut stack = vec![ncd];
            let mut has_store = false;
            while let Some(bi) = stack.pop() {
                if fb.blocks[bi]
                    .1
                    .iter()
                    .any(|i| inst_op(i) == OP_STORE && i.len() >= 2 && i[1] == fv)
                {
                    has_store = true;
                    break;
                }
                stack.extend_from_slice(&dom_children[bi]);
            }
            !has_store
        } else {
            def_blk.get(&first.src_idx).is_none_or(|&b| dominates(&idom, b, ncd))
        };
        let ext_ok = first.ext_ops.iter().all(|id| def_blk.get(id).is_none_or(|&b| dominates(&idom, b, ncd)));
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

        // Clone resolve blocks + desc_phi from `first`, substituting `bc_res -> hoist_src`.
        let (hoist_src, pre_load_inst) = if let Some(_fv) = first.src_fn_var {
            let load_orig = &fb.blocks[first.body_idx].1[0];
            let new_src = meta.fresh_id();
            let mut ni = load_orig.clone();
            ni[2] = new_src;
            (new_src, Some(ni))
        } else {
            (first.src_idx, None)
        };
        let mut id_map: HashMap<u32, u32> = HashMap::from([(first.bc_res, hoist_src)]);
        let mut lbl_map: HashMap<u32, u32> = HashMap::new();
        let new_merge_lbl = meta.fresh_id();
        lbl_map.insert(fb.blocks[first.resolve_merge_idx].0, new_merge_lbl);
        for &rb in &first.resolve_blocks {
            lbl_map.insert(fb.blocks[rb].0, meta.fresh_id());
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
        if let Some(load_i) = pre_load_inst {
            mid_blocks[0].1.insert(0, load_i);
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

    let mut val_replace: HashMap<u32, u32> = HashMap::new();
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
                    remap_labels(term, &HashMap::from([(hdr_lbl, rm_lbl)]));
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
            && matches!(inst_op(&body[body.len() - 2]), OP_SELECTION_MERGE | OP_LOOP_MERGE)
        {
            body.len() - 2
        } else {
            body.len() - 1
        };
        let tail = body.split_off(split_at);
        let (first_res_lbl, first_res_body) = mid_blocks.remove(0);
        let first_res_fix = HashMap::from([(first_res_lbl, ncd_lbl)]);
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
        let fix = HashMap::from([(ncd_lbl, merge_lbl)]);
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
