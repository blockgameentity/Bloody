//! Zero-allocation flat CSR + Blood backend for [`super::reg_opt_cfg::cfg_forward`]
//! and [`super::reg_opt_cfg::cfg_dead_stores`].
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V2=0` to restore the original Rust paths.
//! Does not change any SPIR-V word (not in the translation cache key).

use std::sync::LazyLock;

use victory_blood::spirv_opt_v2::{self, RegOptScratch};
use victory_spirv::det::HashMap;
use victory_spirv::opt::defined_id_index;

use super::reg_opt::Stats;
use super::reg_opt_meta::{
    BOT, Meta, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOAD, OP_STORE, Span, resolve,
};

const NONE_U32: u32 = u32::MAX;

static ON: LazyLock<bool> = LazyLock::new(|| {
    super::switch::default_on("VICTORY_BLOOD_SPIRV_OPT_V2") && spirv_opt_v2::supported()
});

#[inline]
pub(super) fn enabled() -> bool {
    *ON
}

fn build_csr(
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    spans: &[Span],
    words: &[u32],
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let nb = blocks.len();
    let mut succ_cnt = vec![0u32; nb];
    let mut pred_cnt = vec![0u32; nb];
    for (b, &(bs, be)) in blocks.iter().enumerate() {
        if bs >= be {
            continue;
        }
        let sp = spans[be - 1];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        let mut count_edge = |tgt: u32| {
            if let Some(&t) = label_to_blk.get(&tgt) {
                succ_cnt[b] += 1;
                pred_cnt[t] += 1;
            }
        };
        if sp.op == OP_BRANCH && !ops.is_empty() {
            count_edge(ops[0]);
        } else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
            count_edge(ops[1]);
            count_edge(ops[2]);
        }
    }
    let mut succ_off = vec![0u32; nb + 1];
    let mut pred_off = vec![0u32; nb + 1];
    for i in 0..nb {
        succ_off[i + 1] = succ_off[i] + succ_cnt[i];
        pred_off[i + 1] = pred_off[i] + pred_cnt[i];
    }
    let ne = succ_off[nb] as usize;
    let mut succ_dst = vec![0u32; ne];
    let mut pred_dst = vec![0u32; ne];
    let mut s_cur = succ_off[..nb].to_vec();
    let mut p_cur = pred_off[..nb].to_vec();
    for (b, &(bs, be)) in blocks.iter().enumerate() {
        if bs >= be {
            continue;
        }
        let sp = spans[be - 1];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        let mut push_edge = |tgt: u32| {
            if let Some(&t) = label_to_blk.get(&tgt) {
                let si = s_cur[b] as usize;
                s_cur[b] += 1;
                succ_dst[si] = t as u32;
                let pi = p_cur[t] as usize;
                p_cur[t] += 1;
                pred_dst[pi] = b as u32;
            }
        };
        if sp.op == OP_BRANCH && !ops.is_empty() {
            push_edge(ops[0]);
        } else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
            push_edge(ops[1]);
            push_edge(ops[2]);
        }
    }
    (succ_off, succ_dst, pred_off, pred_dst)
}

#[inline]
fn var_of(var_dense: &[u32], ptr: u32) -> Option<usize> {
    let v = *var_dense.get(ptr as usize)?;
    (v != NONE_U32).then_some(v as usize)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cfg_forward(
    meta: &Meta,
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    var_dense: &[u32],
    nv: usize,
    spans: &[Span],
    words: &[u32],
    alias: &mut [u32],
    dead: &mut [bool],
    stats: &mut Stats,
) -> bool {
    if !enabled() {
        return false;
    }
    let nb = blocks.len();
    if nb == 0 || nv == 0 || nb >= i32::MAX as usize || nv >= i32::MAX as usize || meta.bound >= i32::MAX as usize {
        return false;
    }
    let (succ_off, succ_dst, pred_off, pred_dst) = build_csr(blocks, label_to_blk, spans, words);
    let mut scratch = RegOptScratch::default();
    let (mut rpo, mut rpo_pos, mut idom, mut tin, mut tout) = (
        vec![0u32; nb],
        vec![NONE_U32; nb],
        vec![NONE_U32; nb],
        vec![NONE_U32; nb],
        vec![NONE_U32; nb],
    );
    let Some(rpo_len) = spirv_opt_v2::reg_opt_dom(
        &succ_off, &succ_dst, &pred_off, &pred_dst,
        &mut scratch, &mut rpo, &mut rpo_pos, &mut idom, &mut tin, &mut tout,
    ) else {
        return false;
    };

    // Build sparse per-variable (blk, kill, gen) events and load queries in one pass.
    let mut def_blk = vec![NONE_U32; meta.bound];
    let mut var_evts: Vec<Vec<(u32, u8, u32)>> = vec![Vec::new(); nv];
    let mut var_qs: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut blk_touch: Vec<(usize, bool, u32)> = Vec::with_capacity(16);
    let mut touch_idx = vec![NONE_U32; nv];

    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        if rpo_pos[bi] == NONE_U32 {
            continue;
        }
        blk_touch.clear();
        for idx in bs..be {
            if dead[idx] {
                continue;
            }
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if let Some(Some(di)) = defined_id_index(sp.op as u16)
                && let Some(&id) = ops.get(di)
                && (id as usize) < meta.bound
            {
                def_blk[id as usize] = bi as u32;
            }
            if sp.op == OP_STORE && ops.len() >= 2 {
                if let Some(k) = var_of(var_dense, ops[0]) {
                    let ti = touch_idx[k];
                    if ti == NONE_U32 {
                        touch_idx[k] = blk_touch.len() as u32;
                        blk_touch.push((k, true, ops[1]));
                    } else {
                        let e = &mut blk_touch[ti as usize];
                        e.1 = true;
                        e.2 = ops[1];
                    }
                }
            } else if sp.op == OP_LOAD && ops.len() >= 3
                && let Some(k) = var_of(var_dense, ops[2]) {
                    let ti = touch_idx[k];
                    if ti == NONE_U32 {
                        touch_idx[k] = blk_touch.len() as u32;
                        blk_touch.push((k, false, ops[1]));
                    } else {
                        let e = &mut blk_touch[ti as usize];
                        if !e.1 && e.2 == 0 {
                            e.2 = ops[1];
                        }
                    }
                    if var_qs[k].last() != Some(&(bi as u32)) {
                        var_qs[k].push(bi as u32);
                    }
                }
        }
        for &(k, kill, gv) in &blk_touch {
            touch_idx[k] = NONE_U32;
            var_evts[k].push((bi as u32, u8::from(kill), gv));
        }
    }

    let mut var_blk_off = Vec::with_capacity(nv + 1);
    let (mut evt_blk, mut evt_kill, mut evt_gen) = (Vec::new(), Vec::new(), Vec::new());
    for es in var_evts {
        var_blk_off.push(evt_blk.len() as u32);
        for (b, k, g) in es {
            evt_blk.push(b);
            evt_kill.push(k);
            evt_gen.push(g);
        }
    }
    var_blk_off.push(evt_blk.len() as u32);

    let mut var_q_off = Vec::with_capacity(nv + 1);
    let mut q_blk = Vec::new();
    for qs in var_qs {
        var_q_off.push(q_blk.len() as u32);
        q_blk.extend(qs);
    }
    var_q_off.push(q_blk.len() as u32);
    let mut q_out = vec![0u32; q_blk.len()];

    if !spirv_opt_v2::reg_opt_forward(
        &pred_off, &pred_dst, &succ_off, &succ_dst,
        &rpo, rpo_len, &rpo_pos, &tin, &tout, &def_blk,
        &var_blk_off, &evt_blk, &evt_kill, &evt_gen,
        &var_q_off, &q_blk, &mut q_out, &mut scratch,
    ) {
        return false;
    }

    // Scatter `(blk, var) -> in_state` into per-block lists for the exact intra-block forward pass.
    let mut blk_in_cnt = vec![0u32; nb];
    for &b in &q_blk {
        blk_in_cnt[b as usize] += 1;
    }
    let mut blk_in_off = vec![0u32; nb + 1];
    for i in 0..nb {
        blk_in_off[i + 1] = blk_in_off[i] + blk_in_cnt[i];
    }
    let mut blk_in_cur = blk_in_off[..nb].to_vec();
    let mut blk_in_kv = vec![(0u32, 0u32); q_blk.len()];
    for k in 0..nv {
        for qi in var_q_off[k] as usize..var_q_off[k + 1] as usize {
            let b = q_blk[qi] as usize;
            let pos = blk_in_cur[b] as usize;
            blk_in_cur[b] += 1;
            blk_in_kv[pos] = (k as u32, q_out[qi]);
        }
    }

    // Exact replay over RPO blocks using epoch-stamped `cur` (zero per-block clears).
    let mut cur_val = vec![BOT; nv];
    let mut cur_gen = vec![0u32; nv];
    let mut epoch = 0u32;
    for &bu in &rpo[..rpo_len] {
        let b = bu as usize;
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            cur_gen.fill(0);
            epoch = 1;
        }
        for &(k, v) in &blk_in_kv[blk_in_off[b] as usize..blk_in_off[b + 1] as usize] {
            cur_val[k as usize] = v;
            cur_gen[k as usize] = epoch;
        }
        let (bs, be) = blocks[b];
        for idx in bs..be {
            if dead[idx] {
                continue;
            }
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if sp.op == OP_LOAD && ops.len() >= 3 {
                let (ty, res, ptr) = (ops[0], ops[1], ops[2]);
                if let Some(k) = var_of(var_dense, ptr)
                    && (res as usize) < meta.bound
                    && !meta.decorated[res as usize]
                {
                    let val = if cur_gen[k] == epoch { cur_val[k] } else { BOT };
                    if val != BOT {
                        let rval = resolve(alias, val);
                        if meta.res_type.get(rval as usize).copied().unwrap_or(0) == ty {
                            alias[res as usize] = rval;
                            dead[idx] = true;
                            stats.forwarded_loads += 1;
                            continue;
                        }
                    }
                    cur_val[k] = res;
                    cur_gen[k] = epoch;
                }
            } else if sp.op == OP_STORE && ops.len() >= 2
                && let Some(k) = var_of(var_dense, ops[0]) {
                    cur_val[k] = resolve(alias, ops[1]);
                    cur_gen[k] = epoch;
                }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cfg_dead_stores(
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    var_dense: &[u32],
    nv: usize,
    spans: &[Span],
    words: &[u32],
    dead: &[bool],
) -> Option<Vec<usize>> {
    if !enabled() {
        return None;
    }
    let nb = blocks.len();
    if nb == 0 || nv == 0 || nb >= i32::MAX as usize || nv >= i32::MAX as usize {
        return None;
    }
    let mut succ_cnt = vec![0u32; nb];
    for (b, &(bs, be)) in blocks.iter().enumerate() {
        if bs >= be {
            continue;
        }
        let sp = spans[be - 1];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if sp.op == OP_BRANCH && !ops.is_empty() {
            if label_to_blk.contains_key(&ops[0]) {
                succ_cnt[b] += 1;
            }
        } else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
            for &tgt in &[ops[1], ops[2]] {
                if label_to_blk.contains_key(&tgt) {
                    succ_cnt[b] += 1;
                }
            }
        }
    }
    let mut succ_off = vec![0u32; nb + 1];
    for i in 0..nb {
        succ_off[i + 1] = succ_off[i] + succ_cnt[i];
    }
    let mut succ_dst = Vec::with_capacity(succ_off[nb] as usize);
    for &(bs, be) in blocks {
        if bs >= be {
            continue;
        }
        let sp = spans[be - 1];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if sp.op == OP_BRANCH && !ops.is_empty() {
            if let Some(&t) = label_to_blk.get(&ops[0]) {
                succ_dst.push(t as u32);
            }
        } else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
            for &tgt in &[ops[1], ops[2]] {
                if let Some(&t) = label_to_blk.get(&tgt) {
                    succ_dst.push(t as u32);
                }
            }
        }
    }

    let mut blk_evt_off = Vec::with_capacity(nb + 1);
    let mut evt_kind_var = Vec::new();
    let mut evt_inst = Vec::new();
    for &(bs, be) in blocks {
        blk_evt_off.push(evt_kind_var.len() as u32);
        for idx in bs..be {
            if dead[idx] {
                continue;
            }
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if sp.op == OP_STORE && !ops.is_empty() {
                if let Some(d) = var_of(var_dense, ops[0]) {
                    evt_kind_var.push(0x8000_0000 | d as u32);
                    evt_inst.push(idx as u32);
                }
            } else if sp.op == OP_LOAD && ops.len() >= 3
                && let Some(d) = var_of(var_dense, ops[2]) {
                    evt_kind_var.push(d as u32);
                    evt_inst.push(idx as u32);
                }
        }
    }
    blk_evt_off.push(evt_kind_var.len() as u32);

    let mut out_dead = vec![0u32; evt_inst.len()];
    let mut scratch = RegOptScratch::default();
    let n = spirv_opt_v2::reg_opt_dead_stores(
        &succ_off, &succ_dst, &blk_evt_off, &evt_kind_var, &evt_inst, nv as u32, &mut scratch, &mut out_dead,
    )?;
    Some(out_dead[..n].iter().map(|&x| x as usize).collect())
}
