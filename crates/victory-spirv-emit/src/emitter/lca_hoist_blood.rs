//! Zero-trap AVX2 Blood backend for [`super::lca_hoist`] (W7-11).
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V7=0|off|false` to restore the Rust path.
//! Produces byte-for-byte identical SPIR-V (not in the translation cache key).

use std::collections::HashSet;

use victory_blood::spirv_opt_v7::NONE_U32;

use super::late_gvn::{is_commutative_exact, is_literal_tail};
use super::spirv_v7_common_blood::{
    MAX_ROUNDS, OP_UMUL_EXTENDED, V7_SCRATCH, V7Gate, assemble_module, build_fn_cfg_v7,
    compact_blocks, emit_fn_blob, group_exprs_grow, is_cheap_address, iv_contains, lca_v7,
    load_words, parse_v7, resolve_u32, rewrite_round, same_nest,
};

pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, super::lca_hoist::Stats)> {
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
        let mut total = super::lca_hoist::Stats::default();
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
            sc.alias[..bound].fill(NONE_U32);
            removed.clear();
            removed.resize(fe as usize + 1, 0);
            let mut insert_map: Vec<Vec<u32>> = vec![Vec::new(); nb];
            let mut cap: Option<u32> = None;
            let mut st = super::lca_hoist::Stats::default();

            for _ in 0..MAX_ROUNDS {
                sc.reserve_group(ni_fn);
                let nc = group_exprs_grow(&mut sc, 0, nb, glsl_id, allow_umul);
                if nc == 0 {
                    break;
                }
                let mut gate_ready = false;
                let (mut round_elim, mut round_hoist) = (0usize, 0usize);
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
                    let mut cur = list_buf[0].0;
                    for &(bi, _, _) in &list_buf[1..] {
                        cur = lca_v7(&sc, cur, bi);
                    }
                    if sc.idom[cur] == NONE_U32 {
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
                        && args_buf.len() == 2
                        && args_buf[0] > args_buf[1]
                    {
                        args_buf.swap(0, 1);
                    }
                    let operands_ok = args_buf.iter().enumerate().all(|(p, &arg)| {
                        if is_literal_tail(op, p) {
                            return true;
                        }
                        let d = sc.def_blk.get(arg as usize).copied().unwrap_or(NONE_U32);
                        d == NONE_U32 || d as usize == cur || iv_contains(&sc, d as usize, cur)
                    });
                    if !operands_ok {
                        continue;
                    }
                    let chosen = list_buf
                        .iter()
                        .enumerate()
                        .filter(|(_, (bi, _, _))| *bi == cur)
                        .min_by_key(|(_, (_, ii, _))| *ii)
                        .map(|(k, _)| k)
                        .unwrap_or(0);
                    let (canon_bi, _, canon_id) = list_buf[chosen];
                    if list_buf.iter().any(|&(bi, _, _)| !same_nest(&sc, bi, cur)) {
                        continue;
                    }
                    if canon_bi != cur && is_cheap_address(&sc, op, ty, &args_buf) {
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
                    if !gate_buf.as_mut().unwrap().admit(
                        &mut sc,
                        nb,
                        cur,
                        (canon_bi == cur).then_some(canon_id),
                        &list_buf,
                        &args_buf,
                    ) {
                        continue;
                    }
                    if canon_bi != cur {
                        let cid = id_buf[chosen];
                        removed[cid as usize] = 1;
                        insert_map[cur].push(cid);
                        sc.def_blk[canon_id as usize] = cur as u32;
                        round_hoist += 1;
                    }
                    for (k, &(_, _, res)) in list_buf.iter().enumerate() {
                        if k == chosen {
                            continue;
                        }
                        removed[id_buf[k] as usize] = 1;
                        round_alias.push((res, canon_id));
                        deleted.insert(res);
                        round_elim += 1;
                    }
                }
                if fallback || round_elim == 0 {
                    break;
                }
                st.eliminated += round_elim;
                st.hoisted += round_hoist;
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
            if st.eliminated == 0 {
                continue;
            }
            total.eliminated += st.eliminated;
            total.hoisted += st.hoisted;
            total.rounds = total.rounds.max(st.rounds);
            fn_blobs.push((fs as usize, fe as usize, emit_fn_blob(&sc, fs as usize, first_lbl, fe as usize, nb)));
        }

        if fallback {
            return Some(Err(()));
        }
        if total.eliminated == 0 {
            return Some(Ok(None));
        }
        let mut result = assemble_module(&sc, &fn_blobs, &deleted);
        if super::guard_coalesce::enabled()
            && let Some(dced) = super::guard_coalesce::pure_dce(&result)
        {
            result = dced;
        }
        Some(Ok(Some((result, total))))
    });
    match out {
        Some(Ok(v)) => v,
        Some(Err(())) => super::lca_hoist::run_with_stats_rust(bytes),
        None => None,
    }
}
