//! Flat-pool + zero-trap Blood backend for [`super::lca_load_hoist`] (W3-08).
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V4=0|off|false` to restore the original Rust paths.
//! Does not change any SPIR-V word (not in the translation cache key).

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use victory_blood::spirv_opt_v4::{self, LcaGroupsScratch};
use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE,
    OP_SWITCH, ops_of, rewrite_values,
};
use super::hoist_gate::loop_nests;
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};
use super::lca_load_guard::{
    Block, ModInfo, OP_ACCESS_CHAIN, OP_CONVERT_U_TO_PTR, OP_IN_BOUNDS_ACCESS_CHAIN, OP_LOAD,
    OP_VARIABLE, build_dom, build_preds,
};
use super::lca_load_hoist::Stats;
use super::lca_load_hoist_gate::{FlatGate, NONE_U32};

const MAX_PURE_ROUNDS: usize = 32;
const MAX_OUTER_ROUNDS: usize = 16;
const MAX_DENSE_ID: usize = 8_000_000;
const OP_PHI: u32 = Op::Phi as u32;
const OP_RETURN: u32 = Op::Return as u32;
const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
const OP_KILL: u32 = Op::Kill as u32;
const OP_TERMINATE_INVOCATION: u32 = 4416;

static ON: LazyLock<bool> = LazyLock::new(|| {
    super::switch::default_on("VICTORY_BLOOD_SPIRV_OPT_V4") && spirv_opt_v4::supported()
});

#[inline]
pub(crate) fn enabled() -> bool {
    *ON
}

#[inline]
fn resolve_dense(alias: &[u32], mut id: u32) -> u32 {
    for _ in 0..64 {
        let Some(&next) = alias.get(id as usize) else { break };
        if next == id || next == NONE_U32 {
            break;
        }
        id = next;
    }
    id
}

#[inline]
fn uses_of_fast(words: &[u32], mut f: impl FnMut(u32)) {
    let ops = &words[1..];
    if ops.len() <= 32 {
        let mut buf = [0u32; 32];
        buf[..ops.len()].copy_from_slice(ops);
        if !rewrite_values(words[0] & 0xffff, &mut buf[..ops.len()], |id| {
            f(id);
            id
        }) {
            ops.iter().for_each(|&id| f(id));
        }
    } else {
        let mut o = ops.to_vec();
        if !rewrite_values(words[0] & 0xffff, &mut o, |id| {
            f(id);
            id
        }) {
            ops.iter().for_each(|&id| f(id));
        }
    }
}

#[inline]
fn lit_mode_of(op: u32) -> u8 {
    if op == Op::ExtInst as u32 {
        1
    } else if op == Op::CompositeExtract as u32 {
        2
    } else if op == Op::CompositeInsert as u32 || op == Op::VectorShuffle as u32 {
        3
    } else {
        0
    }
}

#[inline]
fn insert_pos_idx(list: &[u32], inst_op: &[u32]) -> usize {
    let mut pos = list.len();
    while pos > 0
        && matches!(
            inst_op[list[pos - 1] as usize],
            OP_BRANCH
                | OP_BRANCH_CONDITIONAL
                | OP_SWITCH
                | OP_RETURN
                | OP_RETURN_VALUE
                | OP_UNREACHABLE
                | OP_KILL
                | OP_TERMINATE_INVOCATION
                | OP_SELECTION_MERGE
                | OP_LOOP_MERGE
        )
    {
        pos -= 1;
    }
    pos
}

/// Fast flat-pool + Blood implementation of `lca_load_hoist::optimize_fn`.
/// Returns `Some(Ok((words, stats)))` on change, `Some(Err(()))` if no change, `None` to fall back.
pub(super) fn optimize_fn(
    w: &[u32],
    insts: &[Inst],
    fs: usize,
    fe: usize,
    bound: u32,
    info: &ModInfo,
    deleted: &mut HashSet<u32>,
) -> Option<Result<(Vec<u32>, Stats), ()>> {
    if !enabled() || bound as usize > MAX_DENSE_ID {
        return None;
    }
    let mut prefix: Vec<Vec<u32>> = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();
    let mut i = fs;
    while i < fe && insts[i].op != OP_LABEL {
        prefix.push(w[insts[i].at..insts[i].at + insts[i].len].to_vec());
        i += 1;
    }
    while i < fe {
        if insts[i].op != OP_LABEL {
            return Some(Err(()));
        }
        let label = ops_of(w, insts[i])[0];
        let label_words = w[insts[i].at..insts[i].at + insts[i].len].to_vec();
        i += 1;
        let mut body = Vec::new();
        while i < fe && insts[i].op != OP_LABEL {
            body.push(w[insts[i].at..insts[i].at + insts[i].len].to_vec());
            i += 1;
        }
        blocks.push(Block { label, label_words, insts: body });
    }
    if blocks.is_empty() {
        return Some(Err(()));
    }
    let fn_end = w[insts[fe].at..insts[fe].at + insts[fe].len].to_vec();
    let id_len = bound as usize;
    let mut ptr_cls: HashMap<u32, u32> = HashMap::new();
    for &inst in &insts[..fs] {
        let o = ops_of(w, inst);
        if inst.op == OP_VARIABLE
            && o.len() >= 3
            && let Some(&c) = info.ptr_class.get(&o[0])
        {
            ptr_cls.insert(o[1], c);
        }
    }
    let mut dec_state = vec![0u8; id_len];
    for (&id, &d) in &info.dec_state {
        if (id as usize) < id_len {
            dec_state[id as usize] = d;
        }
    }

    let (iv, idom_usize) = build_dom(&blocks);
    let preds = build_preds(&blocks);
    let nb = blocks.len();
    let mut idom_u32 = vec![NONE_U32; nb];
    let mut span_s = vec![NONE_U32; nb];
    let mut span_e = vec![NONE_U32; nb];
    for b in 0..nb {
        if idom_usize[b] != usize::MAX {
            idom_u32[b] = idom_usize[b] as u32;
            let (s, e) = iv.span(b);
            span_s[b] = s as u32;
            span_e[b] = e as u32;
        }
    }
    let views: Vec<(u32, _)> = blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect();
    let nests_vec = loop_nests(&views, &iv, &idom_usize);
    let mut nest_map: HashMap<&[usize], u32> = HashMap::new();
    let mut nest_id = Vec::with_capacity(nb);
    for nv in &nests_vec {
        let next = nest_map.len() as u32;
        nest_id.push(*nest_map.entry(nv.as_slice()).or_insert(next));
    }

    let mut pred_off = Vec::with_capacity(nb + 1);
    let mut pred_dst = Vec::with_capacity(preds.iter().map(Vec::len).sum());
    for ps in &preds {
        pred_off.push(pred_dst.len() as u32);
        for &p in ps {
            pred_dst.push(p as u32);
        }
    }
    pred_off.push(pred_dst.len() as u32);

    let mut def_blk_map: HashMap<u32, usize> = HashMap::new();
    let mut def_blk = vec![NONE_U32; id_len];
    for (bi, blk) in blocks.iter().enumerate() {
        if idom_usize[bi] == usize::MAX {
            continue;
        }
        for words in &blk.insts {
            let (op, o) = (words[0] & 0xffff, &words[1..]);
            if let Some(id) = super::lca_load_guard::inst_def_id(words) {
                def_blk_map.insert(id, bi);
                if (id as usize) < id_len {
                    def_blk[id as usize] = bi as u32;
                }
                if matches!(op, OP_VARIABLE | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_LOAD | OP_CONVERT_U_TO_PTR)
                    && let Some(&c) = o.first().and_then(|ty| info.ptr_class.get(ty))
                {
                    ptr_cls.insert(id, c);
                }
            }
        }
    }

    let mut alias: Vec<u32> = (0..id_len as u32).collect();
    let mut hoisted_ep = vec![0u32; id_len];
    let mut grp_scratch = LcaGroupsScratch::default();
    let mut cap: Option<u32> = None;
    let mut stats = Stats::default();
    let mut ep_counter = 0u32;

    for _outer in 0..MAX_OUTER_ROUNDS {
        // Run pure rounds over a flat instruction snapshot synced once per outer iteration.
        let mut lbl_to_blk = vec![NONE_U32; id_len];
        for (b, blk) in blocks.iter().enumerate() {
            if (blk.label as usize) < id_len {
                lbl_to_blk[blk.label as usize] = b as u32;
            }
        }
        let ni: usize = blocks.iter().map(|b| b.insts.len()).sum();
        let mut id_to_idx = vec![NONE_U32; id_len];
        let mut val_def = Vec::new();
        let mut val_w = Vec::new();
        let mut inst_op = Vec::with_capacity(ni);
        let mut inst_ty = Vec::with_capacity(ni);
        let mut inst_res = Vec::with_capacity(ni);
        let mut inst_dec = Vec::with_capacity(ni);
        let mut inst_flags = Vec::with_capacity(ni);
        let mut inst_alive = vec![1u8; ni];
        let mut inst_is_phi = Vec::with_capacity(ni);
        let mut inst_def_id = Vec::with_capacity(ni);
        let mut inst_def_val = Vec::with_capacity(ni);
        let mut inst_blk = Vec::with_capacity(ni);
        let mut inst_pos = Vec::with_capacity(ni);
        let mut inst_arg_off = Vec::with_capacity(ni + 1);
        let mut inst_args = Vec::with_capacity(ni * 3);
        let mut blk_insts: Vec<Vec<u32>> = Vec::with_capacity(nb);
        let mut words_flat: Vec<Vec<u32>> = Vec::with_capacity(ni);

        for (bi, blk) in blocks.iter_mut().enumerate() {
            let mut bi_list = Vec::with_capacity(blk.insts.len());
            for (ii, words) in blk.insts.drain(..).enumerate() {
                let idx = inst_op.len() as u32;
                let (op, o) = (words[0] & 0xffff, &words[1..]);
                bi_list.push(idx);
                inst_op.push(op);
                inst_blk.push(bi as u32);
                inst_pos.push(ii as u32);
                inst_is_phi.push(u8::from(op == OP_PHI));
                let did = super::lca_load_guard::inst_def_id(&words);
                inst_def_id.push(did.unwrap_or(NONE_U32));
                if op != OP_VARIABLE && op != OP_LABEL && let Some(id) = did {
                    if (id as usize) < id_len {
                        id_to_idx[id as usize] = val_def.len() as u32;
                    }
                    inst_def_val.push(val_def.len() as u32);
                    val_def.push(bi as u32);
                    val_w.push(info.widths.word_of(o[0]));
                } else {
                    inst_def_val.push(NONE_U32);
                }
                let dec = if o.len() >= 2 && (o[1] as usize) < id_len { dec_state[o[1] as usize] } else { 0 };
                let elig = idom_usize[bi] != usize::MAX && o.len() >= 2 && is_cse_eligible(op, &o[2..], info.glsl_id) && dec < 2;
                inst_ty.push(if o.len() >= 2 { o[0] } else { 0 });
                inst_res.push(if o.len() >= 2 { o[1] } else { NONE_U32 });
                inst_dec.push(dec);
                inst_flags.push(u8::from(elig) | (u8::from(is_commutative_exact(op)) << 1) | (lit_mode_of(op) << 2));
                inst_arg_off.push(inst_args.len() as u32);
                if elig {
                    inst_args.extend_from_slice(&o[2..]);
                }
                words_flat.push(words);
            }
            blk_insts.push(bi_list);
        }
        inst_arg_off.push(inst_args.len() as u32);
        let m = val_def.len();

        let mut inst_use_off = Vec::with_capacity(ni + 1);
        let mut inst_use_raw_id = Vec::with_capacity(ni * 2);
        let mut inst_use_val = Vec::with_capacity(ni * 2);
        let mut inst_use_phi_blk = Vec::with_capacity(ni * 2);
        for (idx, words) in words_flat.iter().enumerate() {
            inst_use_off.push(inst_use_val.len() as u32);
            if inst_op[idx] == OP_PHI {
                for pair in words[3..].chunks_exact(2) {
                    let (vid, lid) = (pair[0] as usize, pair[1] as usize);
                    if vid < id_len && lid < id_len && lbl_to_blk[lid] != NONE_U32 && id_to_idx[vid] != NONE_U32 {
                        inst_use_raw_id.push(pair[0]);
                        inst_use_val.push(id_to_idx[vid]);
                        inst_use_phi_blk.push(lbl_to_blk[lid]);
                    }
                }
            } else {
                uses_of_fast(words, |id| {
                    if let Some(&vi) = id_to_idx.get(id as usize) && vi != NONE_U32 {
                        inst_use_raw_id.push(id);
                        inst_use_val.push(vi);
                        inst_use_phi_blk.push(NONE_U32);
                    }
                });
            }
        }
        inst_use_off.push(inst_use_val.len() as u32);
        drop(lbl_to_blk);

        let mut gate = FlatGate::new(pred_off.clone(), pred_dst.clone(), nb, m, val_def, val_w, super::hoist_gate::pct());
        let mut blk_inst_off = Vec::with_capacity(nb + 1);
        let mut blk_insts_flat = Vec::with_capacity(ni);
        let mut list_buf: Vec<(usize, usize, u32)> = Vec::with_capacity(16);
        let mut insert_buf: HashMap<usize, Vec<u32>> = HashMap::new();
        let mut pure_dirty = false;

        for _pr in 0..MAX_PURE_ROUNDS {
            ep_counter += 1;
            let cur_ep = ep_counter;
            let Some(n_dup) = spirv_opt_v4::lca_pure_groups(
                ni, nb, &inst_op, &inst_ty, &inst_dec, &inst_flags, &inst_blk,
                &inst_arg_off, &inst_args, &alias, &idom_u32, &span_s, &span_e,
                &mut grp_scratch,
            ) else {
                return None;
            };
            if n_dup == 0 {
                break;
            }
            blk_inst_off.clear();
            blk_insts_flat.clear();
            for list in &blk_insts {
                blk_inst_off.push(blk_insts_flat.len() as u32);
                blk_insts_flat.extend_from_slice(list);
            }
            blk_inst_off.push(blk_insts_flat.len() as u32);
            if !gate.rebuild(
                ni, nb, &blk_inst_off, &blk_insts_flat, &inst_alive, &inst_blk, &inst_pos,
                &inst_is_phi, &inst_def_val, &inst_use_off, &inst_use_val, &inst_use_phi_blk, cap,
            ) {
                return None;
            }
            cap = Some(gate.cap);

            insert_buf.clear();
            let mut elim = 0usize;
            for g in 0..n_dup {
                let gs = grp_scratch.out_off[g] as usize;
                let ge = grp_scratch.out_off[g + 1] as usize;
                let cur = grp_scratch.out_lca[g] as usize;
                if idom_u32[cur] == NONE_U32 {
                    continue;
                }
                let rep = grp_scratch.out_inst[gs] as usize;
                let (op, ty) = (inst_op[rep], inst_ty[rep]);
                let args = &grp_scratch.canon_args[inst_arg_off[rep] as usize..inst_arg_off[rep + 1] as usize];
                let ok = args.iter().enumerate().all(|(p, &arg)| {
                    is_literal_tail(op, p) || {
                        let au = arg as usize;
                        au >= id_len
                            || (hoisted_ep[au] != cur_ep
                                && (def_blk[au] == NONE_U32 || {
                                    let d = def_blk[au] as usize;
                                    d == cur || iv.contains(d, cur)
                                }))
                    }
                });
                if !ok {
                    continue;
                }
                let (mut chosen, mut best_pos, mut bad_nest) = (0usize, usize::MAX, false);
                list_buf.clear();
                for (k, &ii_u) in grp_scratch.out_inst[gs..ge].iter().enumerate() {
                    let ii = ii_u as usize;
                    let (b, pos) = (inst_blk[ii] as usize, inst_pos[ii] as usize);
                    if nest_id[b] != nest_id[cur] {
                        bad_nest = true;
                    }
                    if b == cur && pos < best_pos {
                        best_pos = pos;
                        chosen = k;
                    }
                    list_buf.push((b, pos, inst_res[ii]));
                }
                if bad_nest {
                    continue;
                }
                let (cb, ci, cid) = list_buf[chosen];
                let chosen_idx = grp_scratch.out_inst[gs + chosen] as usize;
                if cb == cur
                    && args.iter().enumerate().any(|(p, &arg)| {
                        !is_literal_tail(op, p)
                            && blk_insts[cur][ci + 1..].iter().any(|&wi| inst_def_id[wi as usize] == arg)
                    })
                {
                    continue;
                }
                if (cb != cur && info.widths.cheap_address(op, ty, args))
                    || !gate.admit(&id_to_idx, cur, (cb == cur).then_some(cid), &list_buf, args)
                {
                    continue;
                }
                if cb != cur {
                    inst_alive[chosen_idx] = 0;
                    inst_flags[chosen_idx] &= !1;
                    insert_buf.entry(cur).or_default().push(chosen_idx as u32);
                    if (cid as usize) < id_len {
                        def_blk[cid as usize] = cur as u32;
                        hoisted_ep[cid as usize] = cur_ep;
                    }
                    def_blk_map.insert(cid, cur);
                }
                for (k, &(_, _, res)) in list_buf.iter().enumerate() {
                    if k != chosen {
                        let di = grp_scratch.out_inst[gs + k] as usize;
                        inst_alive[di] = 0;
                        inst_flags[di] &= !1;
                        if (res as usize) < id_len {
                            alias[res as usize] = cid;
                        }
                        deleted.insert(res);
                        elim += 1;
                    }
                }
            }
            if elim == 0 {
                break;
            }
            stats.pure_eliminated += elim;
            stats.rounds += 1;
            pure_dirty = true;
            for list in &mut blk_insts {
                list.retain(|&idx| inst_alive[idx as usize] != 0);
            }
            for (bi, list) in blk_insts.iter_mut().enumerate() {
                if let Some(hoisted) = insert_buf.remove(&bi) {
                    let pos = insert_pos_idx(list, &inst_op);
                    for &h in &hoisted {
                        inst_alive[h as usize] = 1;
                        inst_flags[h as usize] |= 1;
                        inst_blk[h as usize] = bi as u32;
                        let dv = inst_def_val[h as usize];
                        if dv != NONE_U32 {
                            gate.val_def[dv as usize] = bi as u32;
                        }
                    }
                    list.splice(pos..pos, hoisted);
                }
                for (p, &idx) in list.iter().enumerate() {
                    inst_pos[idx as usize] = p as u32;
                }
            }
            if let Some(chg) = spirv_opt_v4::rewrite_ids(inst_use_raw_id.len(), &alias, &mut inst_use_raw_id)
                && chg > 0
            {
                for (k, &rid) in inst_use_raw_id.iter().enumerate() {
                    inst_use_val[k] = id_to_idx.get(rid as usize).copied().unwrap_or(NONE_U32);
                }
            }
        }

        // Materialize `blocks` back with dense alias rewriting applied.
        for (bi, blk) in blocks.iter_mut().enumerate() {
            blk.insts.reserve(blk_insts[bi].len());
            for &ii in &blk_insts[bi] {
                let mut ws = std::mem::take(&mut words_flat[ii as usize]);
                if pure_dirty {
                    rewrite_values(ws[0] & 0xffff, &mut ws[1..], |id| resolve_dense(&alias, id));
                }
                blk.insts.push(ws);
            }
        }
        if !info.loads_ok {
            break;
        }
        let empty_alias: HashMap<u32, u32> = HashMap::new();
        let (elim, hoisted, rnd_alias) = super::lca_load_hoist::load_round(
            &mut blocks, &iv, &idom_usize, &nests_vec, &mut cap, &mut def_blk_map,
            &ptr_cls, &empty_alias, info, deleted,
        );
        if elim == 0 {
            break;
        }
        stats.loads_eliminated += elim;
        stats.loads_hoisted += hoisted;
        stats.rounds += 1;
        for (k, v) in rnd_alias {
            if (k as usize) < id_len {
                alias[k as usize] = v;
            }
        }
        for (&id, &b) in &def_blk_map {
            if (id as usize) < id_len {
                def_blk[id as usize] = b as u32;
            }
        }
        for blk in &mut blocks {
            for words in &mut blk.insts {
                rewrite_values(words[0] & 0xffff, &mut words[1..], |id| resolve_dense(&alias, id));
            }
        }
    }

    if stats.pure_eliminated == 0 && stats.loads_eliminated == 0 {
        return Some(Err(()));
    }
    let mut out = Vec::new();
    for p in prefix {
        out.extend_from_slice(&p);
    }
    for b in blocks {
        out.extend_from_slice(&b.label_words);
        for words in b.insts {
            out.extend_from_slice(&words);
        }
    }
    out.extend_from_slice(&fn_end);
    Some(Ok((out, stats)))
}
