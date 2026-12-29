//! Zero-trap AVX2 Blood backend for [`super::mesh_opt_v2`] (W8-12).
//!
//! Combines `spirv_opt_v7` (`parse_module`, `build_fn_blocks`, `loop_nests`, `V7Gate`,
//! `rewrite_all`, AVX2 `copy_u32`/`fill_u32`) with `spirv_opt_v8` (`m2_fill_ptr_info`,
//! `m2_group_exprs`). Produces 100% byte-identical SPIR-V.

use std::collections::HashSet;

use victory_blood::spirv_opt_v7::{self, NONE_U32, V7Scratch};
use victory_blood::spirv_opt_v8;
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;
use victory_spirv::opt::visit_uses;

#[path = "mesh_opt_v2_blood_meta.rs"]
mod bmeta;
use bmeta::{M2Meta, M2Scratch, is_unsafe_load, scan_m2_meta};

use super::super::cfg_dom::dom_children;
use super::super::guard_spv::{GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, OP_EXT_INST, OP_SWITCH};
use super::super::late_gvn::{expr_hash, is_commutative_exact, is_cse_eligible, is_literal_tail};
use super::super::spirv_v7_common_blood::{
    OP_CLASS, V7_SCRATCH, V7Gate, assemble_module, build_fn_cfg_v7, compact_blocks,
    emit_fn_blob, inst_def_id_flat, is_cheap_address, iv_contains, lca_v7, load_words,
    parse_v7, resolve_u32, rewrite_round, same_nest,
};
use super::{Stats, is_access_chain};

const OP_LOAD: u32 = Op::Load as u32;
const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SELECT: u32 = Op::Select as u32;
const OP_BITCAST: u32 = Op::Bitcast as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_PHI: u32 = Op::Phi as u32;
const GLSL_SMIN: u32 = 39;
const GLSL_UCLAMP: u32 = 44;
const GLSL_SCLAMP: u32 = 45;
const MAX_ITERS: usize = 8;
const MAX_LCA_ROUNDS: usize = 16;

#[inline]
pub(super) fn enabled() -> bool {
    spirv_opt_v8::enabled() && super::super::spirv_v7_common_blood::enabled()
}

thread_local! {
    static M2_SCRATCH: std::cell::RefCell<Option<M2Scratch>> = const { std::cell::RefCell::new(None) };
}

/// Returns `Some(Some((bytes, stats)))` / `Some(None)`, or `None` if fallback is needed.
pub(super) fn run(bytes: &[u8]) -> Option<Option<(Vec<u8>, Stats)>> {
    if !enabled() {
        return None;
    }
    V7_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let Some(bound) = load_words(&mut sc, bytes) else { return Some(None) };
        if !parse_v7(&mut sc, bound) {
            return None;
        }
        let nf = sc.out_meta[3] as usize;
        let fns: Vec<(u32, u32)> = (0..nf).map(|i| (sc.fn_start[i], sc.fn_end[i])).collect();
        let meta = scan_m2_meta(&sc, &fns, bound);
        if meta.has_group_dec {
            return Some(None);
        }
        let mut total = Stats::default();
        let mut deleted: HashSet<u32> = HashSet::new();
        let mut fn_blobs: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        M2_SCRATCH.with(|mcell| {
            let mut mslot = mcell.borrow_mut();
            let ms = mslot.get_or_insert_with(|| M2Scratch::new(meta.bound, sc.out_meta[2] as usize / 2));
            ms.reset_for_module(meta.bound, sc.out_meta[2] as usize / 2);
            let mut gate_buf: Option<V7Gate> = None;
            let mut new_blk_insts: Vec<u32> = Vec::new();
            let mut empty_ins: Vec<Vec<u32>> = Vec::new();

            for &(fs, fe) in &fns {
                let nb = build_fn_cfg_v7(&mut sc, fs, fe, bound)?;
                if nb == 0 { continue; }
                let first_lbl = sc.out_misc[0] as usize;
                let f_end = fe as usize + 1;
                if ms.removed.len() < f_end { ms.removed.resize(f_end, 0); }
                ms.removed[fs as usize..f_end].fill(0);
                if empty_ins.len() < nb { empty_ins.resize_with(nb, Vec::new); }
                for v in &mut empty_ins[..nb] { v.clear(); }
                if sc.alias.len() < meta.bound { sc.alias.resize(meta.bound, NONE_U32); }
                if !spirv_opt_v7::fill_u32(&mut sc.alias, NONE_U32, meta.bound) {
                    sc.alias[..meta.bound].fill(NONE_U32);
                }
                ms.alias_touched.clear();
                ms.group_misc[0] = 0;
                let idom_usize: Vec<usize> = sc.idom[..nb].iter().map(|&d| if d == NONE_U32 { usize::MAX } else { d as usize }).collect();
                let dom_kids = dom_children(&idom_usize);

                let mut initial_ready = false;
                let mut cap = 0u32;
                if nb > 1 {
                    V7Gate::init_into(&mut gate_buf, &mut sc, nb, bound, None)?;
                    cap = gate_buf.as_ref().unwrap().cap();
                    initial_ready = true;
                }
                let mut fn_st = Stats::default();
                let mut lca_clean = false;
                for _ in 0..MAX_ITERS {
                    let mut st = Stats {
                        minmax_folded: fold_nonneg_minmax_flat(&mut sc, nb, &meta, ms, &mut deleted, &mut empty_ins[..nb], &mut new_blk_insts),
                        ..Stats::default()
                    };
                    (st.gvn_elim, st.sb_loads_elim, st.psb_loads_elim) =
                        dom_gvn_flat(&mut sc, nb, &meta, &dom_kids, ms, &mut deleted, &mut empty_ins[..nb], &mut new_blk_insts);
                    if st.minmax_folded + st.gvn_elim + st.sb_loads_elim + st.psb_loads_elim > 0 {
                        lca_clean = false;
                        initial_ready = false;
                    }
                    if !lca_clean && nb > 1 {
                        let elim = hoist_lca_ext_flat(
                            &mut sc, nb, bound, &meta, cap, &mut gate_buf, &mut initial_ready,
                            ms, &mut deleted, &mut empty_ins[..nb], &mut new_blk_insts,
                        )?;
                        st.lca_elim = elim;
                        lca_clean = true;
                    }
                    st.dce_removed = sweep_dce_flat(&mut sc, nb, &meta, ms, &mut deleted, &mut empty_ins[..nb], &mut new_blk_insts);
                    if st.dce_removed > 0 { lca_clean = false; }
                    fn_st.add(st);
                    if !st.any() { break; }
                }
                if fn_st.any() {
                    total.add(fn_st);
                    fn_blobs.push((fs as usize, fe as usize, emit_fn_blob(&sc, fs as usize, first_lbl, fe as usize, nb)));
                }
            }
            if !total.any() {
                return Some(None);
            }
            let mut res = assemble_module(&sc, &fn_blobs, &deleted);
            if let Some(dced) = super::super::guard_coalesce::pure_dce(&res) { res = dced; }
            Some(Some((res, total)))
        })
    })
}

fn fold_nonneg_minmax_flat(
    sc: &mut V7Scratch, nb: usize, meta: &M2Meta, ms: &mut M2Scratch,
    deleted: &mut HashSet<u32>, empty_ins: &mut [Vec<u32>], new_blk_insts: &mut Vec<u32>,
) -> usize {
    let bound = meta.bound;
    for &id in &ms.nn_touched { ms.nonneg[id as usize] = false; }
    ms.nn_touched.clear();
    for &id in &ms.ty_touched { ms.def_ty[id as usize] = 0; }
    ms.ty_touched.clear();
    let mut cands: Vec<u32> = Vec::new();
    let mut mm_cands: Vec<u32> = Vec::new();
    for b in 0..nb {
        for k in sc.blk_off[b] as usize..sc.blk_end[b] as usize {
            let iid = sc.blk_insts[k];
            let iu = iid as usize;
            let (op, at, len) = (sc.inst_op[iu], sc.inst_at[iu] as usize, sc.inst_len[iu] as usize);
            let iw = &sc.words[at..at + len];
            if let Some(id) = inst_def_id_flat(sc, iu) && (id as usize) < bound && len >= 2 {
                if ms.def_ty[id as usize] == 0 { ms.ty_touched.push(id); }
                ms.def_ty[id as usize] = iw[1];
            }
            let o = &iw[1..];
            if o.len() < 2 || (o[0] as usize) >= bound || !meta.i32_tys[o[0] as usize] { continue; }
            if op == OP_EXT_INST && meta.glsl_id != 0 && o.len() >= 6 && o[2] == meta.glsl_id
                && (o[1] as usize) < sc.dec_state.len() && sc.dec_state[o[1] as usize] == 0
                && matches!(o[3], GLSL_SMAX | GLSL_SMIN | GLSL_UMIN | GLSL_UMAX)
            { mm_cands.push(iid); }
            if (o[1] as usize) < bound
                && matches!(op, OP_EXT_INST | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_SHR_L | OP_SELECT | OP_BITCAST | OP_UCONVERT | OP_PHI)
            { cands.push(iid); }
        }
    }
    if mm_cands.is_empty() { return 0; }
    let nn = |id: u32, nonneg: &[bool]| -> bool {
        let u = id as usize;
        u < bound && (nonneg[u] || (meta.const_u32_ty[u] != 0 && meta.const_u32_val[u] <= 0x7fff_ffff))
    };
    let mut next_cands = Vec::with_capacity(cands.len());
    loop {
        let mut added = false;
        next_cands.clear();
        for &iid in &cands {
            let iu = iid as usize;
            let (op, at, len) = (sc.inst_op[iu], sc.inst_at[iu] as usize, sc.inst_len[iu] as usize);
            let o = &sc.words[at + 1..at + len];
            let res = o[1] as usize;
            if ms.nonneg[res] || (meta.const_u32_ty[res] != 0 && meta.const_u32_val[res] <= 0x7fff_ffff) { continue; }
            let ok = match op {
                OP_EXT_INST if meta.glsl_id != 0 && o.len() >= 6 && o[2] == meta.glsl_id => match o[3] {
                    GLSL_SMAX | GLSL_UMIN => nn(o[4], &ms.nonneg) || nn(o[5], &ms.nonneg),
                    GLSL_SMIN | GLSL_UMAX => nn(o[4], &ms.nonneg) && nn(o[5], &ms.nonneg),
                    GLSL_UCLAMP if o.len() >= 7 => nn(o[6], &ms.nonneg),
                    GLSL_SCLAMP if o.len() >= 7 => nn(o[5], &ms.nonneg),
                    _ => false,
                },
                OP_BITWISE_AND if o.len() == 4 => nn(o[2], &ms.nonneg) || nn(o[3], &ms.nonneg),
                OP_BITWISE_OR | OP_BITWISE_XOR if o.len() == 4 => nn(o[2], &ms.nonneg) && nn(o[3], &ms.nonneg),
                OP_SHR_L if o.len() == 4 => (o[3] as usize) < bound && meta.const_u32_ty[o[3] as usize] != 0 && (meta.const_u32_val[o[3] as usize] & 31) >= 1,
                OP_SELECT if o.len() == 5 => nn(o[3], &ms.nonneg) && nn(o[4], &ms.nonneg),
                OP_BITCAST if o.len() == 3 => nn(o[2], &ms.nonneg),
                OP_UCONVERT if o.len() == 3 => {
                    let st = if (o[2] as usize) < bound { let t = ms.def_ty[o[2] as usize]; if t != 0 { t } else { meta.const_u32_ty[o[2] as usize] } } else { 0 };
                    (st as usize) < bound && meta.narrow_u_tys[st as usize]
                }
                OP_PHI if o.len() >= 4 && (o.len() - 2) % 2 == 0 => o[2..].as_chunks::<2>().0.iter().all(|p| nn(p[0], &ms.nonneg)),
                _ => false,
            };
            if ok { ms.nonneg[res] = true; ms.nn_touched.push(res as u32); added = true; } else { next_cands.push(iid); }
        }
        std::mem::swap(&mut cands, &mut next_cands);
        if !added { break; }
    }
    ms.clear_alias(sc);
    let cv = |id: u32, ty: u32| -> Option<u32> {
        let u = id as usize;
        (u < bound && meta.const_u32_ty[u] == ty).then(|| meta.const_u32_val[u])
    };
    let mt = |x: u32, ty: u32| -> bool {
        let u = x as usize;
        u < bound && (ms.def_ty[u] == ty || (ms.def_ty[u] == 0 && meta.const_u32_ty[u] == ty))
    };
    for &iid in &mm_cands {
        let iu = iid as usize;
        let (at, len) = (sc.inst_at[iu] as usize, sc.inst_len[iu] as usize);
        let o = &sc.words[at + 1..at + len];
        let (ty, res, ext, a, c) = (o[0], o[1], o[3], o[4], o[5]);
        let repl = match ext {
            GLSL_SMAX | GLSL_SMIN | GLSL_UMIN | GLSL_UMAX if a == c && mt(a, ty) => Some(a),
            GLSL_SMAX if (cv(c, ty) == Some(0) && nn(a, &ms.nonneg) || cv(c, ty) == Some(0x8000_0000)) && mt(a, ty) => Some(a),
            GLSL_SMAX if (cv(a, ty) == Some(0) && nn(c, &ms.nonneg) || cv(a, ty) == Some(0x8000_0000)) && mt(c, ty) => Some(c),
            GLSL_SMIN if cv(c, ty) == Some(0x7fff_ffff) && mt(a, ty) => Some(a),
            GLSL_SMIN if cv(a, ty) == Some(0x7fff_ffff) && mt(c, ty) => Some(c),
            GLSL_UMIN if cv(c, ty) == Some(u32::MAX) && mt(a, ty) => Some(a),
            GLSL_UMIN if cv(a, ty) == Some(u32::MAX) && mt(c, ty) => Some(c),
            GLSL_UMIN if cv(c, ty) == Some(0) => Some(c),
            GLSL_UMIN if cv(a, ty) == Some(0) => Some(a),
            GLSL_UMAX if cv(c, ty) == Some(0) && mt(a, ty) => Some(a),
            GLSL_UMAX if cv(a, ty) == Some(0) && mt(c, ty) => Some(c),
            GLSL_UMAX if cv(c, ty) == Some(u32::MAX) => Some(c),
            GLSL_UMAX if cv(a, ty) == Some(u32::MAX) => Some(a),
            _ => None,
        };
        if let Some(t) = repl {
            sc.alias[res as usize] = t; ms.alias_touched.push(res);
            deleted.insert(res); ms.removed[iu] = 1;
        }
    }
    let count = ms.alias_touched.len();
    if count == 0 { return 0; }
    compact_blocks(sc, nb, &ms.removed, empty_ins, new_blk_insts);
    rewrite_round(sc, nb);
    count
}

#[allow(clippy::too_many_arguments)]
fn dom_gvn_flat(
    sc: &mut V7Scratch, nb: usize, meta: &M2Meta, children: &[Vec<usize>], ms: &mut M2Scratch,
    deleted: &mut HashSet<u32>, empty_ins: &mut [Vec<u32>], new_blk_insts: &mut Vec<u32>,
) -> (usize, usize, usize) {
    ms.fill_ptr_info(sc, nb, meta);
    ms.clear_alias(sc);
    ms.expr_tbl.pop_to((0, 0));
    let (mut gvn, mut sb, mut psb) = (0usize, 0usize, 0usize);
    let mut stack: Vec<(usize, Option<(usize, usize)>)> = vec![(0, None)];
    while let Some((bi, undo)) = stack.pop() {
        if let Some(mark) = undo { ms.expr_tbl.pop_to(mark); continue; }
        let mark = ms.expr_tbl.mark();
        for k in sc.blk_off[bi] as usize..sc.blk_end[bi] as usize {
            let iu = sc.blk_insts[k] as usize;
            let (op, at, len) = (sc.inst_op[iu], sc.inst_at[iu] as usize, sc.inst_len[iu] as usize);
            let iw = &sc.words[at..at + len];
            if len < 3 || (iw[2] as usize) >= meta.bound { continue; }
            let dec = sc.dec_state.get(iw[2] as usize).copied().unwrap_or(0);
            if dec == 2 { continue; }
            let (kind, comm) = if is_access_chain(op) && len >= 4 { (0u8, false) }
            else if op == OP_UMUL_EXT && len == 5 { (0, true) }
            else if op == OP_LOAD && !is_unsafe_load(iw, &ms.bad_ptrs) {
                let s = ms.sc_of[iw[3] as usize];
                if meta.sb_readonly && s == StorageClass::StorageBuffer as u32 { (1, false) }
                else if meta.psb_readonly && s == StorageClass::PhysicalStorageBuffer as u32 { (2, false) }
                else { continue; }
            } else if is_cse_eligible(op, &iw[1..], meta.glsl_id) { (0, is_commutative_exact(op)) }
            else { continue; };
            let (ty, res) = (iw[1], iw[2]);
            let args_off = ms.expr_tbl.args_pool.len();
            for (p, &a) in iw[3..].iter().enumerate() {
                let ra = if is_literal_tail(op, p) { a } else { resolve_u32(&sc.alias, a) };
                ms.expr_tbl.args_pool.push(ra);
            }
            let args_len = len - 3;
            if (comm || op == OP_UMUL_EXT) && args_len == 2 && ms.expr_tbl.args_pool[args_off] > ms.expr_tbl.args_pool[args_off + 1] {
                ms.expr_tbl.args_pool.swap(args_off, args_off + 1);
            }
            let hash = expr_hash(op, ty, dec, &ms.expr_tbl.args_pool[args_off..args_off + args_len]);
            if let Some(existing) = ms.expr_tbl.find_pooled(hash, op, ty, dec, args_off, args_len) {
                ms.expr_tbl.args_pool.truncate(args_off);
                sc.alias[res as usize] = existing; ms.alias_touched.push(res);
                deleted.insert(res); ms.removed[iu] = 1;
                match kind { 1 => sb += 1, 2 => psb += 1, _ => gvn += 1 }
            } else {
                ms.expr_tbl.insert_pooled(hash, op, ty, dec, args_off, args_len, res);
            }
        }
        stack.push((bi, Some(mark)));
        for &c in children[bi].iter().rev() { if sc.reachable[c] != 0 { stack.push((c, None)); } }
    }
    ms.expr_tbl.pop_to((0, 0));
    if !ms.alias_touched.is_empty() {
        compact_blocks(sc, nb, &ms.removed, empty_ins, new_blk_insts);
        rewrite_round(sc, nb);
    }
    (gvn, sb, psb)
}

#[allow(clippy::too_many_arguments)]
fn hoist_lca_ext_flat(
    sc: &mut V7Scratch, nb: usize, bound: usize, meta: &M2Meta, cap: u32,
    gate_buf: &mut Option<V7Gate>, initial_ready: &mut bool,
    ms: &mut M2Scratch, deleted: &mut HashSet<u32>,
    insert_map: &mut [Vec<u32>], new_blk_insts: &mut Vec<u32>,
) -> Option<usize> {
    let mut elim = 0usize;
    let mut order: Vec<(u32, u32, usize)> = Vec::new();
    let mut elig: Vec<(usize, usize)> = Vec::new();
    let mut list: Vec<(usize, usize, u32)> = Vec::new();
    let mut id_buf: Vec<u32> = Vec::new();
    let mut args_buf: Vec<u32> = Vec::new();
    let mut moved_touched: Vec<u32> = Vec::new();
    // Clear def_blk once before first Blood call; m2_group_exprs resets touched entries after.
    if sc.def_blk.len() < meta.bound {
        sc.def_blk.resize(meta.bound, NONE_U32);
    }
    if !spirv_opt_v7::fill_u32(&mut sc.def_blk, NONE_U32, meta.bound) {
        sc.def_blk[..meta.bound].fill(NONE_U32);
    }
    ms.group_misc[0] = 0;

    for _ in 0..MAX_LCA_ROUNDS {
        ms.fill_ptr_info(sc, nb, meta);
        let ni_fn = sc.blk_end[nb - 1] as usize;
        sc.reserve_group(ni_fn);
        let nc = loop {
            match spirv_opt_v8::m2_group_exprs(
                nb, meta.bound, meta.glsl_id, meta.sb_readonly,
                &sc.words, OP_CLASS.as_slice(), &sc.dec_state,
                &sc.inst_op, &sc.inst_at, &sc.inst_len,
                &sc.blk_off, &sc.blk_end, &sc.blk_insts,
                &sc.reachable, &ms.sc_of, &ms.bad_ptrs, &ms.const_sb_ac,
                &mut sc.ht_grp, &mut sc.ht_hash,
                &mut sc.grp_rep, &mut sc.grp_head, &mut sc.grp_tail, &mut sc.grp_cnt,
                &mut sc.occ_next, &mut sc.occ_blk, &mut sc.occ_pos, &mut sc.occ_id, &mut sc.occ_res,
                &mut sc.cand_grps, &mut sc.def_blk, &mut ms.def_touched, &mut ms.group_misc,
            ) {
                Some(n) => break n,
                None => {
                    let h = sc.ht_grp.len().next_power_of_two() * 2;
                    sc.ht_grp.resize(h, NONE_U32); sc.ht_hash.resize(h, 0);
                    let g = sc.grp_rep.len() * 2;
                    for v in [&mut sc.grp_rep, &mut sc.grp_head, &mut sc.grp_tail, &mut sc.grp_cnt, &mut sc.occ_blk, &mut sc.occ_pos, &mut sc.occ_id, &mut sc.occ_res, &mut sc.cand_grps] {
                        v.resize(g, 0);
                    }
                    sc.occ_next.resize(g, NONE_U32);
                    let dt = (ms.def_touched.len() * 2).max(512);
                    ms.def_touched.resize(dt, 0);
                    // Restore def_blk cleared partially before failure.
                    if !spirv_opt_v7::fill_u32(&mut sc.def_blk, NONE_U32, meta.bound) {
                        sc.def_blk[..meta.bound].fill(NONE_U32);
                    }
                    ms.group_misc[0] = 0;
                }
            }
        };
        if nc == 0 { break; }
        order.clear();
        for ci in 0..nc {
            let g = sc.cand_grps[ci] as usize;
            let h = sc.grp_head[g] as usize;
            order.push((sc.occ_blk[h], sc.occ_pos[h], g));
        }
        order.sort_unstable_by_key(|&(b, i, _)| (b, i));
        elig.clear();
        for &(_, _, g) in &order {
            let rep = sc.grp_rep[g] as usize;
            let (op, at, len) = (sc.inst_op[rep], sc.inst_at[rep] as usize, sc.inst_len[rep] as usize);
            let ty = sc.words[at + 1];
            let args = &sc.words[at + 3..at + len];
            let mut sn = sc.grp_head[g];
            let mut cur = sc.occ_blk[sn as usize] as usize;
            sn = sc.occ_next[sn as usize];
            while sn != NONE_U32 {
                cur = lca_v7(sc, cur, sc.occ_blk[sn as usize] as usize);
                sn = sc.occ_next[sn as usize];
            }
            let args_dom = args.iter().enumerate().all(|(p, &a)| {
                is_literal_tail(op, p) || {
                    let au = a as usize;
                    au >= meta.bound || sc.def_blk[au] == NONE_U32 || iv_contains(sc, sc.def_blk[au] as usize, cur)
                }
            });
            if !args_dom { continue; }
            let mut nest_ok = true;
            sn = sc.grp_head[g];
            while sn != NONE_U32 {
                if !same_nest(sc, sc.occ_blk[sn as usize] as usize, cur) { nest_ok = false; break; }
                sn = sc.occ_next[sn as usize];
            }
            if !nest_ok { continue; }
            let mut has_cur = false;
            sn = sc.grp_head[g];
            while sn != NONE_U32 {
                if sc.occ_blk[sn as usize] as usize == cur { has_cur = true; break; }
                sn = sc.occ_next[sn as usize];
            }
            if !has_cur && is_cheap_address(sc, op, ty, args) { continue; }
            elig.push((g, cur));
        }
        if elig.is_empty() { break; }
        ms.clear_alias(sc);
        for &id in &moved_touched { ms.moved_to[id as usize] = false; }
        moved_touched.clear();
        for v in &mut insert_map[..nb] { v.clear(); }

        if !*initial_ready {
            V7Gate::init_into(gate_buf, sc, nb, bound, Some(cap))?;
        }
        *initial_ready = false;
        let gate = gate_buf.as_mut().unwrap();
        let mut r_elim = 0usize;
        let mut moved_iids: Vec<u32> = Vec::new();
        for &(g, cur) in &elig {
            let rep = sc.grp_rep[g] as usize;
            let (op, at, len) = (sc.inst_op[rep], sc.inst_at[rep] as usize, sc.inst_len[rep] as usize);
            args_buf.clear();
            args_buf.extend_from_slice(&sc.words[at + 3..at + len]);
            if !moved_touched.is_empty() && !args_buf.iter().enumerate().all(|(p, &a)| {
                is_literal_tail(op, p) || {
                    let au = a as usize;
                    (au >= meta.bound || !ms.moved_to[au]) && (au >= meta.bound || sc.def_blk[au] == NONE_U32 || iv_contains(sc, sc.def_blk[au] as usize, cur))
                }
            }) { continue; }
            list.clear(); id_buf.clear();
            let mut sn = sc.grp_head[g];
            while sn != NONE_U32 {
                let su = sn as usize;
                list.push((sc.occ_blk[su] as usize, sc.occ_pos[su] as usize, sc.occ_res[su]));
                id_buf.push(sc.occ_id[su]);
                sn = sc.occ_next[su];
            }
            let chosen = list.iter().position(|&(bi, _, _)| bi == cur)
                .unwrap_or_else(|| list.iter().enumerate().min_by_key(|(_, (_, ii, _))| *ii).unwrap().0);
            let (cbi, _, cid) = list[chosen];
            if !gate.admit(sc, nb, cur, (cbi == cur).then_some(cid), &list, &args_buf) { continue; }
            if cbi != cur {
                let ciid = id_buf[chosen];
                ms.removed[ciid as usize] = 1;
                moved_iids.push(ciid);
                insert_map[cur].push(ciid);
                sc.def_blk[cid as usize] = cur as u32;
                ms.moved_to[cid as usize] = true;
                moved_touched.push(cid);
            }
            for (k, &(_, _, res)) in list.iter().enumerate() {
                if k != chosen {
                    ms.removed[id_buf[k] as usize] = 1;
                    sc.alias[res as usize] = cid; ms.alias_touched.push(res);
                    deleted.insert(res); r_elim += 1;
                }
            }
        }
        if r_elim == 0 { break; }
        elim += r_elim;
        compact_blocks(sc, nb, &ms.removed, insert_map, new_blk_insts);
        for id in moved_iids {
            ms.removed[id as usize] = 0;
        }
        rewrite_round(sc, nb);
    }
    for &id in &moved_touched { ms.moved_to[id as usize] = false; }
    Some(elim)
}

fn sweep_dce_flat(
    sc: &mut V7Scratch, nb: usize, meta: &M2Meta, ms: &mut M2Scratch,
    deleted: &mut HashSet<u32>, empty_ins: &mut [Vec<u32>], new_blk_insts: &mut Vec<u32>,
) -> usize {
    ms.fill_ptr_info(sc, nb, meta);
    for &id in &ms.dat_touched { ms.def_at[id as usize] = (NONE_U32, NONE_U32); }
    ms.dat_touched.clear();
    let total_insts = sc.blk_end[nb - 1] as usize;
    let mut live = vec![false; total_insts];
    let mut work = Vec::with_capacity(total_insts / 2);
    for b in 0..nb {
        let base = sc.blk_off[b] as usize;
        for k in base..sc.blk_end[b] as usize {
            let iu = sc.blk_insts[k] as usize;
            let (op, at, len) = (sc.inst_op[iu], sc.inst_at[iu] as usize, sc.inst_len[iu] as usize);
            let iw = &sc.words[at..at + len];
            if let Some(id) = inst_def_id_flat(sc, iu) && (id as usize) < meta.bound {
                if ms.def_at[id as usize].0 == NONE_U32 { ms.dat_touched.push(id); }
                ms.def_at[id as usize] = (b as u32, (k - base) as u32);
            }
            let removable = {
                let o = &iw[1..];
                if o.len() < 2 || (o[1] as usize) >= meta.bound || sc.dec_state.get(o[1] as usize).copied().unwrap_or(0) == 2 { false }
                else if op == OP_PHI || is_access_chain(op) || op == OP_UMUL_EXT || super::super::guard_coalesce::pure_dce_op(op) { true }
                else if op == OP_EXT_INST { is_cse_eligible(op, o, meta.glsl_id) }
                else if op == OP_LOAD && !is_unsafe_load(iw, &ms.bad_ptrs) && (o[2] as usize) < meta.bound {
                    let s = ms.sc_of[o[2] as usize];
                    (meta.sb_readonly && s == StorageClass::StorageBuffer as u32)
                        || (meta.psb_readonly && s == StorageClass::PhysicalStorageBuffer as u32)
                        || s == StorageClass::UniformConstant as u32
                } else { false }
            };
            if !removable {
                live[k] = true;
                work.push((b as u32, (k - base) as u32));
            }
        }
    }
    while let Some((bi, ii)) = work.pop() {
        let li = sc.blk_off[bi as usize] as usize + ii as usize;
        let iu = sc.blk_insts[li] as usize;
        let (op, at, len) = (sc.inst_op[iu], sc.inst_at[iu] as usize, sc.inst_len[iu] as usize);
        let ops = &sc.words[at + 1..at + len];
        let mut mark = |id: u32| {
            let u = id as usize;
            if u < meta.bound {
                let (db, di) = ms.def_at[u];
                if db != NONE_U32 {
                    let dli = sc.blk_off[db as usize] as usize + di as usize;
                    if !live[dli] { live[dli] = true; work.push((db, di)); }
                }
            }
        };
        if op == OP_SWITCH {
            if let Some(&sel) = ops.first() { mark(sel); }
        } else {
            visit_uses(op as u16, ops, mark);
        }
    }
    let mut removed = 0usize;
    for b in 0..nb {
        for k in sc.blk_off[b] as usize..sc.blk_end[b] as usize {
            if !live[k] {
                let iu = sc.blk_insts[k] as usize;
                ms.removed[iu] = 1;
                if let Some(id) = inst_def_id_flat(sc, iu) && (id as usize) < meta.bound {
                    deleted.insert(id);
                }
                removed += 1;
            }
        }
    }
    if removed > 0 {
        compact_blocks(sc, nb, &ms.removed, empty_ins, new_blk_insts);
    }
    removed
}
