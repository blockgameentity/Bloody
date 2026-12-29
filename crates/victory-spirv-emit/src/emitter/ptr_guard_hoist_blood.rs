//! Zero-trap AVX2 Blood backend for [`super::ptr_guard_hoist`] (W7-11).
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V7=0|off|false` to restore the Rust path.
//! Produces byte-for-byte identical SPIR-V (not in the translation cache key).

use std::collections::{BTreeMap, HashMap, HashSet};

use victory_blood::spirv_opt_v7::{self, NONE_U32, V7Scratch};

use super::guard_spv::{OP_BRANCH, OP_LOOP_MERGE};
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};
use super::ptr_guard_hoist::Stats;
use super::ptr_guard_hoist_cfg::is_licm_guard_op;
use super::spirv_v7_common_blood::{
    MAX_ROUNDS, OP_UMUL_EXTENDED, OP_USE_INFO, V7_SCRATCH, V7Gate, assemble_module,
    build_fn_cfg_v7, compact_blocks, emit_fn_blob, group_exprs_grow, inst_def_id_flat,
    is_cheap_address, iv_contains, lca_v7, load_words, nest_slice, parse_v7, resolve_u32,
    rewrite_round, same_nest,
};

struct LoopInfoFlat {
    preheader: usize,
    latch: Option<usize>,
}

fn find_loops_flat(sc: &V7Scratch, nb: usize) -> HashMap<usize, LoopInfoFlat> {
    let mut out = HashMap::new();
    for h in 0..nb {
        if sc.idom[h] == NONE_U32 {
            continue;
        }
        let mut merge = None;
        for k in sc.blk_off[h] as usize..sc.blk_end[h] as usize {
            let id = sc.blk_insts[k] as usize;
            if sc.inst_op[id] == OP_LOOP_MERGE {
                merge = Some(sc.inst_at[id] as usize);
                break;
            }
        }
        let Some(mat) = merge else { continue };
        let after = sc.lbl_to_blk.get(sc.words[mat + 1] as usize).copied().filter(|&b| b != NONE_U32).map(|b| b as usize);
        let cont = sc.lbl_to_blk.get(sc.words[mat + 2] as usize).copied().filter(|&b| b != NONE_U32).map(|b| b as usize);
        let (mut outside, mut back) = (Vec::new(), Vec::new());
        for pi in sc.pred_off[h] as usize..sc.pred_off[h + 1] as usize {
            let p = sc.pred_dst[pi] as usize;
            if sc.idom[p] == NONE_U32 {
                continue;
            }
            if iv_contains(sc, h, p) && !after.is_some_and(|a| iv_contains(sc, a, p)) {
                back.push(p);
            } else {
                outside.push(p);
            }
        }
        if outside.len() != 1 || back.is_empty() {
            continue;
        }
        let pre = outside[0];
        let pre_end = sc.blk_end[pre] as usize;
        let pre_off = sc.blk_off[pre] as usize;
        if pre_end <= pre_off
            || sc.inst_op[sc.blk_insts[pre_end - 1] as usize] != OP_BRANCH
            || !iv_contains(sc, pre, h)
        {
            continue;
        }
        let latch = if back.len() == 1 { Some(back[0]) } else { cont };
        out.insert(h, LoopInfoFlat { preheader: pre, latch });
    }
    out
}

type Occ = (usize, usize, u32);
type CrossCand = (u32, u32, Vec<u32>, Vec<Occ>, Vec<u32>);

#[allow(clippy::too_many_arguments)]
fn try_merge(
    sc: &mut V7Scratch,
    nb: usize,
    op: u32,
    ty: u32,
    args: &[u32],
    list: &[Occ],
    ids: &[u32],
    cross_nest: bool,
    gate: &mut Option<V7Gate>,
    gate_ready: &mut bool,
    cap: &mut Option<u32>,
    removed: &mut [u8],
    insert_map: &mut [Vec<u32>],
    hoisted_ids: &mut HashSet<u32>,
    round_alias: &mut Vec<(u32, u32)>,
    deleted: &mut HashSet<u32>,
) -> Option<(usize, Option<(Occ, u32)>)> {
    if list.len() < 2 || ids.iter().any(|&id| removed[id as usize] != 0) {
        return Some((0, None));
    }
    let cur = list[1..].iter().fold(list[0].0, |a, &(b, _, _)| lca_v7(sc, a, b));
    if sc.idom[cur] == NONE_U32 || (!cross_nest && list.iter().any(|&(b, _, _)| !same_nest(sc, b, cur))) {
        return Some((0, None));
    }
    let operands_ok = args.iter().enumerate().all(|(p, &arg)| {
        is_literal_tail(op, p)
            || (!hoisted_ids.contains(&arg) && {
                let d = sc.def_blk.get(arg as usize).copied().unwrap_or(NONE_U32);
                d == NONE_U32 || d as usize == cur || iv_contains(sc, d as usize, cur)
            })
    });
    if !operands_ok {
        return Some((0, None));
    }
    let chosen = list
        .iter()
        .enumerate()
        .filter(|(_, (b, _, _))| *b == cur)
        .min_by_key(|(_, (_, ii, _))| *ii)
        .map(|(k, _)| k)
        .unwrap_or(0);
    let (cb, ci, cid) = list[chosen];
    if cb == cur {
        let (bs, be) = (sc.blk_off[cur] as usize, sc.blk_end[cur] as usize);
        let def_after = args.iter().enumerate().any(|(p, &arg)| {
            !is_literal_tail(op, p)
                && (bs + ci + 1..be).any(|k| inst_def_id_flat(sc, sc.blk_insts[k] as usize) == Some(arg))
        });
        if def_after {
            return Some((0, None));
        }
    } else if is_cheap_address(sc, op, ty, args)
        && list.iter().all(|&(_, _, id)| sc.single_load.get(id as usize).copied().unwrap_or(0) != 0)
    {
        return Some((0, None));
    }
    if !*gate_ready {
        V7Gate::init_into(gate, sc, nb, sc.words[3] as usize, *cap)?;
        *cap = Some(gate.as_ref().unwrap().cap());
        *gate_ready = true;
    }
    if !gate.as_mut().unwrap().admit(sc, nb, cur, (cb == cur).then_some(cid), list, args) {
        return Some((0, None));
    }
    if cb != cur {
        let c_inst = ids[chosen];
        removed[c_inst as usize] = 1;
        insert_map[cur].push(c_inst);
        sc.def_blk[cid as usize] = cur as u32;
        hoisted_ids.insert(cid);
    }
    let mut elim = 0usize;
    for (k, &(_, _, res)) in list.iter().enumerate() {
        if k != chosen {
            removed[ids[k] as usize] = 1;
            round_alias.push((res, cid));
            deleted.insert(res);
            elim += 1;
        }
    }
    Some((elim, (cb == cur).then_some(((cb, ci, cid), ids[chosen]))))
}

pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let out = V7_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let bound = load_words(&mut sc, bytes)?;
        if !parse_v7(&mut sc, bound) || sc.out_meta[4] != 0 {
            return None;
        }
        let glsl_id = sc.out_meta[0];
        let nf = sc.out_meta[3] as usize;
        if nf == 0 {
            return None;
        }
        let allow_umul = super::resolve_hoist::enabled();
        let fns: Vec<(u32, u32)> = (0..nf).map(|i| (sc.fn_start[i], sc.fn_end[i])).collect();
        let mut total = Stats::default();
        let mut deleted: HashSet<u32> = HashSet::new();
        let mut fn_blobs: Vec<(usize, usize, Vec<u32>)> = Vec::with_capacity(nf);
        let mut removed: Vec<u8> = Vec::new();
        let mut new_blk_insts: Vec<u32> = Vec::new();
        let mut list_buf: Vec<(usize, usize, u32)> = Vec::new();
        let mut id_buf: Vec<u32> = Vec::new();
        let mut args_buf: Vec<u32> = Vec::new();
        let mut round_alias: Vec<(u32, u32)> = Vec::new();
        let mut gate_buf: Option<V7Gate> = None;
        let mut fallback = false;

        for &(fs, fe) in &fns {
            let Some(nb) = build_fn_cfg_v7(&mut sc, fs, fe, bound) else {
                fallback = true;
                break;
            };
            if nb == 0 {
                continue;
            }
            let first_lbl = sc.out_misc[0] as usize;
            let ni_fn = (fe - fs) as usize + 1;
            let loops = find_loops_flat(&sc, nb);
            sc.alias[..bound].fill(NONE_U32);
            sc.reserve_single_load(bound);
            removed.clear();
            removed.resize(fe as usize + 1, 0);
            let mut insert_map: Vec<Vec<u32>> = vec![Vec::new(); nb];
            let mut hoisted_ids: HashSet<u32> = HashSet::new();
            let mut cap: Option<u32> = None;
            let mut st = Stats::default();

            for _ in 0..MAX_ROUNDS {
                let n_cx = loop {
                    match spirv_opt_v7::single_load_addrs(&mut sc, nb, bound, OP_USE_INFO.as_slice()) {
                        Some(n) => break n,
                        None => {
                            let n = sc.complex_out.len().max(4096) * 2;
                            sc.complex_out.resize(n, 0);
                        }
                    }
                };
                if n_cx > 0 {
                    fallback = true;
                    break;
                }
                sc.reserve_group(ni_fn);
                let nc = group_exprs_grow(&mut sc, 1, nb, glsl_id, allow_umul);
                let mut gate_ready = false;
                let mut round_changes = 0usize;
                let mut cross_cands: Vec<CrossCand> = Vec::new();
                hoisted_ids.clear();
                round_alias.clear();

                for ci in 0..nc {
                    let g = sc.cand_grps[ci] as usize;
                    list_buf.clear();
                    id_buf.clear();
                    let mut oi = sc.grp_head[g];
                    while oi != NONE_U32 {
                        let u = oi as usize;
                        list_buf.push((sc.occ_blk[u] as usize, sc.occ_pos[u] as usize, sc.occ_res[u]));
                        id_buf.push(sc.occ_id[u]);
                        oi = sc.occ_next[u];
                    }
                    if list_buf.len() < 2 {
                        continue;
                    }
                    let rep_id = id_buf[0] as usize;
                    let (op, at, len) = (sc.inst_op[rep_id], sc.inst_at[rep_id] as usize, sc.inst_len[rep_id] as usize);
                    let ty = sc.words[at + 1];
                    args_buf.clear();
                    for p in 0..(len - 3) {
                        let raw = sc.words[at + 3 + p];
                        args_buf.push(if is_literal_tail(op, p) { raw } else { resolve_u32(&sc.alias, raw) });
                    }
                    if (is_commutative_exact(op) || (op == OP_UMUL_EXTENDED && allow_umul))
                        && args_buf.len() == 2 && args_buf[0] > args_buf[1]
                    {
                        args_buf.swap(0, 1);
                    }
                    let cur = list_buf[1..].iter().fold(list_buf[0].0, |a, &(b, _, _)| lca_v7(&sc, a, b));
                    if list_buf.iter().all(|&(b, _, _)| same_nest(&sc, b, cur)) {
                        let Some((n, _)) = try_merge(
                            &mut sc, nb, op, ty, &args_buf, &list_buf, &id_buf, false,
                            &mut gate_buf, &mut gate_ready, &mut cap, &mut removed, &mut insert_map,
                            &mut hoisted_ids, &mut round_alias, &mut deleted,
                        ) else {
                            fallback = true;
                            break;
                        };
                        st.same_nest_elim += n;
                        round_changes += n;
                    } else {
                        let mut by_nest: BTreeMap<Vec<u32>, Vec<(Occ, u32)>> = BTreeMap::new();
                        for (&item, &iid) in list_buf.iter().zip(id_buf.iter()) {
                            by_nest.entry(nest_slice(&sc, item.0).to_vec()).or_default().push((item, iid));
                        }
                        let (mut rem_l, mut rem_i) = (Vec::new(), Vec::new());
                        for (_, group) in by_nest {
                            if group.len() >= 2 {
                                let (gl, gi): (Vec<_>, Vec<_>) = group.iter().copied().unzip();
                                let Some((n, kept)) = try_merge(
                                    &mut sc, nb, op, ty, &args_buf, &gl, &gi, false,
                                    &mut gate_buf, &mut gate_ready, &mut cap, &mut removed, &mut insert_map,
                                    &mut hoisted_ids, &mut round_alias, &mut deleted,
                                ) else {
                                    fallback = true;
                                    break;
                                };
                                if n > 0 {
                                    st.same_nest_elim += n;
                                    round_changes += n;
                                    if let Some((kl, ki)) = kept {
                                        rem_l.push(kl);
                                        rem_i.push(ki);
                                    }
                                    continue;
                                }
                            }
                            for (it, ii) in group {
                                rem_l.push(it);
                                rem_i.push(ii);
                            }
                        }
                        if fallback {
                            break;
                        }
                        if rem_l.len() >= 2 {
                            cross_cands.push((op, ty, args_buf.clone(), rem_l, rem_i));
                        }
                    }
                }
                if fallback {
                    break;
                }
                for (op, ty, args, rl, ri) in cross_cands {
                    let Some((n, _)) = try_merge(
                        &mut sc, nb, op, ty, &args, &rl, &ri, true,
                        &mut gate_buf, &mut gate_ready, &mut cap, &mut removed, &mut insert_map,
                        &mut hoisted_ids, &mut round_alias, &mut deleted,
                    ) else {
                        fallback = true;
                        break;
                    };
                    st.cross_nest_elim += n;
                    round_changes += n;
                }
                if fallback {
                    break;
                }
                if round_changes == 0 {
                    for bi in 0..nb {
                        if sc.idom[bi] == NONE_U32 || sc.nest_depth[bi] == 0 {
                            continue;
                        }
                        let inner = sc.nest_inner[bi] as usize;
                        let Some(info) = loops.get(&inner) else { continue };
                        if !info.latch.is_some_and(|l| iv_contains(&sc, bi, l)) {
                            continue;
                        }
                        let pre = info.preheader;
                        let (bs, be) = (sc.blk_off[bi] as usize, sc.blk_end[bi] as usize);
                        for k in bs..be {
                            let iid = sc.blk_insts[k];
                            if removed[iid as usize] != 0 {
                                continue;
                            }
                            let idu = iid as usize;
                            let (op, at, len) = (sc.inst_op[idu], sc.inst_at[idu] as usize, sc.inst_len[idu] as usize);
                            if len < 3 {
                                continue;
                            }
                            let (ty, res) = (sc.words[at + 1], sc.words[at + 2]);
                            if !is_licm_guard_op(op, &sc.words[at + 3..at + len], glsl_id)
                                || !is_cse_eligible(op, &sc.words[at + 3..at + len], glsl_id)
                                || sc.dec_state.get(res as usize).copied().unwrap_or(0) >= 2
                            {
                                continue;
                            }
                            args_buf.clear();
                            for p in 0..(len - 3) {
                                let raw = sc.words[at + 3 + p];
                                args_buf.push(if is_literal_tail(op, p) { raw } else { resolve_u32(&sc.alias, raw) });
                            }
                            if is_cheap_address(&sc, op, ty, &args_buf)
                                && sc.single_load.get(res as usize).copied().unwrap_or(0) != 0
                            {
                                continue;
                            }
                            let ok = args_buf.iter().enumerate().all(|(p, &arg)| {
                                is_literal_tail(op, p)
                                    || (!hoisted_ids.contains(&arg) && {
                                        let d = sc.def_blk.get(arg as usize).copied().unwrap_or(NONE_U32);
                                        d == NONE_U32 || d as usize == pre || iv_contains(&sc, d as usize, pre)
                                    })
                            });
                            if !ok {
                                continue;
                            }
                            if !gate_ready {
                                if V7Gate::init_into(&mut gate_buf, &mut sc, nb, bound, cap).is_none() {
                                    fallback = true;
                                    break;
                                }
                                cap = Some(gate_buf.as_ref().unwrap().cap());
                                gate_ready = true;
                            }
                            if !gate_buf.as_mut().unwrap().admit(&mut sc, nb, pre, None, &[(bi, k - bs, res)], &args_buf) {
                                continue;
                            }
                            removed[idu] = 1;
                            insert_map[pre].push(iid);
                            sc.def_blk[res as usize] = pre as u32;
                            hoisted_ids.insert(res);
                            st.loop_hoisted += 1;
                            round_changes += 1;
                        }
                        if fallback {
                            break;
                        }
                    }
                }
                if fallback || round_changes == 0 {
                    break;
                }
                st.rounds += 1;
                for &(from, to) in &round_alias {
                    sc.alias[from as usize] = to;
                }
                compact_blocks(&mut sc, nb, &removed, &mut insert_map, &mut new_blk_insts);
                removed.fill(0);
                rewrite_round(&mut sc, nb);
            }
            if fallback {
                break;
            }
            if st.total() == 0 {
                continue;
            }
            total.same_nest_elim += st.same_nest_elim;
            total.cross_nest_elim += st.cross_nest_elim;
            total.loop_hoisted += st.loop_hoisted;
            total.rounds = total.rounds.max(st.rounds);
            fn_blobs.push((fs as usize, fe as usize, emit_fn_blob(&sc, fs as usize, first_lbl, fe as usize, nb)));
        }

        if fallback {
            return Some(Err(()));
        }
        if total.total() == 0 {
            return Some(Ok(None));
        }
        let mut res = assemble_module(&sc, &fn_blobs, &deleted);
        if let Some(dced) = super::guard_coalesce::pure_dce(&res) {
            res = dced;
        }
        Some(Ok(Some((res, total))))
    });
    match out {
        Some(Ok(v)) => v,
        Some(Err(())) => super::ptr_guard_hoist::run_with_stats_rust(bytes),
        None => None,
    }
}
