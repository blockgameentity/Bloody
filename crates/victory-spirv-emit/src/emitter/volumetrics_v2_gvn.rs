//! Pressure-gated dominator-tree GVN, immutable `UniformConstant` descriptor CSE,
//! condition-safe `OpImageQuery*` CSE, and canonical-address `PhysicalStorageBuffer`
//! load CSE for [`super::volumetrics_v2`].
//!
//! Key differences from earlier passes:
//! - Uses [`mutates_buffer_memory`], which does NOT let opaque `OpImageWrite` poison
//!   `PhysicalStorageBuffer` or `UniformConstant` CSE (images cannot alias buffers
//!   without a barrier in Vulkan/SPIR-V).
//! - Keys `PhysicalStorageBuffer` loads on `(result_ty, canonical_addr, mem_ops_tail)`
//!   so distinct `OpConvertUToPtr` IDs over the same address still merge.
//! - Keeps `OpImage` / `OpSampledImage` CSE strictly same-block to satisfy Vulkan
//!   standalone SPIR-V validation rules.

use std::collections::VecDeque;
use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{OP_FUNCTION, find_functions, rewrite_values, to_words};
use super::super::hoist_gate::{Gate, Widths};
use super::super::late_gvn::is_literal_tail;
use super::ir::{
    Block, Cfg, MEM_OP_BLOCKED, ModMeta, OP_CONVERT_UTOPTR, OP_EXT_INST, OP_IMAGE,
    OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD, OP_LOAD, OP_SAMPLED_IMAGE, build_cfg,
    collect_local_vars, is_comm, is_pure_gvn, mutates_buffer_memory, rebuild_module,
    serialize_fn, split_fn,
};

#[path = "volumetrics_v2_psb_hoist.rs"]
mod psb_hoist;

#[derive(Clone, Copy, Default)]
pub(super) struct GvnStats {
    pub(super) pure_elim: usize,
    pub(super) uc_desc_elim: usize,
    pub(super) psb_load_elim: usize,
}

impl GvnStats {
    pub(super) fn any(self) -> bool {
        self.pure_elim + self.uc_desc_elim + self.psb_load_elim > 0
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PureKey {
    op: u32,
    ty: u32,
    args: Vec<u32>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct LoadKey {
    ty: u32,
    addr: u32,
    tail: Vec<u32>,
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

fn is_same_block_only_image_op(op: u32) -> bool {
    op == OP_IMAGE || op == OP_SAMPLED_IMAGE
}

fn is_desc_or_query_op(op: u32) -> bool {
    matches!(
        op,
        OP_IMAGE | OP_SAMPLED_IMAGE | OP_IMAGE_QUERY_SIZE_LOD | OP_IMAGE_QUERY_LEVELS
    )
}

fn compute_buf_dirty(blocks: &[Block], cfg: &Cfg, local_vars: &HashSet<u32>) -> Vec<bool> {
    let n = blocks.len();
    let mut dirty = vec![false; n];
    let mut q = VecDeque::new();
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        if b.insts.iter().any(|iw| mutates_buffer_memory(iw, local_vars)) {
            for &succ in &cfg.succs[bi] {
                if cfg.reachable[succ] && !dirty[succ] {
                    dirty[succ] = true;
                    q.push_back(succ);
                }
            }
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &cfg.succs[u] {
            if cfg.reachable[v] && !dirty[v] {
                dirty[v] = true;
                q.push_back(v);
            }
        }
    }
    dirty
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, GvnStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    let widths = Widths::of(&w, &insts);
    let funcs = find_functions(&insts);
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::default();
    let mut total = GvnStats::default();

    let mut bound = w[3];
    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };
        let (fn_vars, priv_vars) = collect_local_vars(&fd.blocks, &meta);
        let local_vars: HashSet<u32> = fn_vars.union(&priv_vars).copied().collect();

        // Map `OpConvertUToPtr` result IDs to their integer address operand.
        let mut u2p_addr: HashMap<u32, u32> = HashMap::default();
        for b in &fd.blocks {
            for iw in &b.insts {
                if (iw[0] & 0xffff) == OP_CONVERT_UTOPTR && iw.len() == 4 {
                    u2p_addr.insert(iw[2], iw[3]);
                }
            }
        }

        let cfg = build_cfg(&fd.blocks);
        let buf_dirty = compute_buf_dirty(&fd.blocks, &cfg, &local_vars);
        let view: Vec<(u32, _)> = fd
            .blocks
            .iter()
            .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
            .collect();
        let mut gate = Gate::new(&widths, &view, cfg.preds.clone(), None);

        let mut pure_tbl: HashMap<PureKey, (u32, usize, usize, bool)> = HashMap::default();
        let mut uc_tbl: HashMap<LoadKey, (u32, usize, usize)> = HashMap::default();
        let mut psb_tbl: HashMap<LoadKey, (u32, usize, usize)> = HashMap::default();
        let mut alias: HashMap<u32, u32> = HashMap::default();
        let mut remove: HashSet<(usize, usize)> = HashSet::default();
        let mut fn_st = GvnStats::default();

        type Undo = (
            Vec<PureKey>,
            Vec<LoadKey>,
            Vec<LoadKey>,
            Option<HashMap<LoadKey, (u32, usize, usize)>>,
        );
        let mut stack: Vec<(usize, Option<Undo>)> = vec![(0, None)];
        while let Some((bi, undo)) = stack.pop() {
            if let Some((pure_added, uc_added, psb_added, saved_psb)) = undo {
                for k in pure_added {
                    pure_tbl.remove(&k);
                }
                for k in uc_added {
                    uc_tbl.remove(&k);
                }
                if let Some(prev) = saved_psb {
                    psb_tbl = prev;
                } else {
                    for k in psb_added {
                        psb_tbl.remove(&k);
                    }
                }
                continue;
            }
            if !cfg.reachable[bi] {
                continue;
            }
            let saved_psb = buf_dirty[bi].then(|| std::mem::take(&mut psb_tbl));
            let mut pure_added = Vec::new();
            let mut uc_added = Vec::new();
            let mut psb_added = Vec::new();
            let mut local_psb: HashMap<LoadKey, (u32, usize, usize)> = HashMap::default();
            let mut local_img: HashMap<PureKey, u32> = HashMap::default();
            let mut cleared_in_blk = false;

            for (ii, iw) in fd.blocks[bi].insts.iter().enumerate() {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if mutates_buffer_memory(iw, &local_vars) {
                    local_psb.clear();
                    cleared_in_blk = true;
                    continue;
                }
                if o.len() < 2 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
                    continue;
                }
                let (ty, res) = (o[0], o[1]);
                if meta.other_dec.contains(&res) {
                    continue;
                }

                // 1. Loads: immutable UniformConstant descriptors & canonical-addr PSB loads.
                if op == OP_LOAD && o.len() >= 3 {
                    let mem_ops = if o.len() >= 4 { o[3] } else { 0 };
                    if (mem_ops & MEM_OP_BLOCKED) != 0 {
                        continue;
                    }
                    let raw_ptr = o[2];
                    let ptr = resolve(&alias, raw_ptr);
                    let ptr_ty = meta.type_of.get(&raw_ptr).copied().unwrap_or(0);

                    if meta.is_uc_ptr_ty(ptr_ty) && meta.opaque_tys.contains(&ty) {
                        let lk = LoadKey { ty, addr: ptr, tail: o[3..].to_vec() };
                        if let Some(&(prev, prev_bi, prev_ii)) = uc_tbl.get(&lk) {
                            let admit = prev_bi == bi
                                || gate.admit(
                                    prev_bi,
                                    Some(prev),
                                    &[(prev_bi, prev_ii, prev), (bi, ii, res)],
                                    &[],
                                );
                            if admit {
                                alias.insert(res, prev);
                                remove.insert((bi, ii));
                                fn_st.uc_desc_elim += 1;
                                continue;
                            }
                        } else {
                            uc_tbl.insert(lk.clone(), (res, bi, ii));
                            uc_added.push(lk);
                        }
                        continue;
                    }

                    if meta.is_psb_ptr_ty(ptr_ty) || meta.is_sb_ptr_ty(ptr_ty) {
                        let canon_addr = if meta.is_psb_ptr_ty(ptr_ty) {
                            u2p_addr
                                .get(&raw_ptr)
                                .or_else(|| u2p_addr.get(&ptr))
                                .map_or(ptr, |&a| resolve(&alias, a))
                        } else {
                            ptr
                        };
                        let lk = LoadKey { ty, addr: canon_addr, tail: o[3..].to_vec() };
                        if let Some(&(prev, _, _)) = local_psb.get(&lk) {
                            alias.insert(res, prev);
                            remove.insert((bi, ii));
                            fn_st.psb_load_elim += 1;
                            continue;
                        }
                        if !cleared_in_blk
                            && !buf_dirty[bi]
                            && let Some(&(prev, prev_bi, prev_ii)) = psb_tbl.get(&lk)
                            && (prev_bi == bi
                                || gate.admit(
                                    prev_bi,
                                    Some(prev),
                                    &[(prev_bi, prev_ii, prev), (bi, ii, res)],
                                    &[],
                                ))
                        {
                            alias.insert(res, prev);
                            remove.insert((bi, ii));
                            fn_st.psb_load_elim += 1;
                            continue;
                        }
                        local_psb.insert(lk.clone(), (res, bi, ii));
                        if !cleared_in_blk && !buf_dirty[bi] && !psb_tbl.contains_key(&lk) {
                            psb_tbl.insert(lk.clone(), (res, bi, ii));
                            psb_added.push(lk);
                        }
                    }
                    continue;
                }

                if !is_pure_gvn(op, &o[2..], meta.glsl_id) {
                    continue;
                }
                let mut args = o[2..].to_vec();
                for (p, a) in args.iter_mut().enumerate() {
                    if !is_literal_tail(op, p) && !(op == OP_EXT_INST && p <= 1) {
                        *a = resolve(&alias, *a);
                    }
                }
                if is_comm(op) && args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                }
                let pk = PureKey { op, ty, args };

                // Keep OpImage / OpSampledImage strictly same-block per Vulkan standalone rules.
                if is_same_block_only_image_op(op) {
                    if let Some(&prev) = local_img.get(&pk) {
                        alias.insert(res, prev);
                        remove.insert((bi, ii));
                        fn_st.uc_desc_elim += 1;
                    } else {
                        local_img.insert(pk, res);
                    }
                    continue;
                }

                let nc = meta.nc_ids.contains(&res);
                if let Some(&(prev, prev_bi, prev_ii, prev_nc)) = pure_tbl.get(&pk) {
                    if nc && !prev_nc {
                        continue;
                    }
                    let admit = prev_bi == bi
                        || gate.admit(
                            prev_bi,
                            Some(prev),
                            &[(prev_bi, prev_ii, prev), (bi, ii, res)],
                            &[],
                        );
                    if admit {
                        alias.insert(res, prev);
                        remove.insert((bi, ii));
                        if is_desc_or_query_op(op) {
                            fn_st.uc_desc_elim += 1;
                        } else {
                            fn_st.pure_elim += 1;
                        }
                    }
                } else {
                    pure_tbl.insert(pk.clone(), (res, bi, ii, nc));
                    pure_added.push(pk);
                }
            }

            stack.push((bi, Some((pure_added, uc_added, psb_added, saved_psb))));
            for &c in cfg.children[bi].iter().rev() {
                if cfg.reachable[c] {
                    stack.push((c, None));
                }
            }
        }

        if fn_st.any() {
            for (bi, b) in fd.blocks.iter_mut().enumerate() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !remove.contains(&(bi, ii));
                    ii += 1;
                    keep
                });
                for iw in &mut b.insts {
                    let op = iw[0] & 0xffff;
                    rewrite_values(op, &mut iw[1..], |id| resolve(&alias, id));
                }
            }
        }
        if !buf_dirty.iter().any(|&d| d)
            && !super::ir::has_buffer_write(&fd.blocks, &local_vars)
        {
            let h = psb_hoist::hoist_bracketed_psb(
                &w,
                &insts,
                &mut fd.blocks,
                &cfg,
                &meta,
                &widths,
                &mut bound,
            );
            fn_st.psb_load_elim += h;
        }
        if fn_st.any() {
            total.pure_elim += fn_st.pure_elim;
            total.uc_desc_elim += fn_st.uc_desc_elim;
            total.psb_load_elim += fn_st.psb_load_elim;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if !total.any() {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, bound, &[], &fn_out);
    (out != bytes).then_some((out, total))
}
