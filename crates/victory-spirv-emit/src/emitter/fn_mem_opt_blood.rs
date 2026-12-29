//! Zero-trap AVX2 Blood adapters for [`super::fn_mem_opt`] and [`super::fn_mem_opt_dse`].

use super::super::fn_mem_opt_dse::dominates;
use super::super::reg_opt_meta::{BOT, TOP};

pub(in crate::emitter) struct FmoCsr {
    pub(super) rpo_u32: Vec<u32>,
    pub(super) pred_off: Vec<u32>,
    pub(super) pred_dst: Vec<u32>,
    pub(super) succ_off: Vec<u32>,
    pub(super) succ_dst: Vec<u32>,
}

impl FmoCsr {
    pub(super) fn build(rpo: &[usize], preds: &[Vec<usize>], succ: &[Vec<usize>]) -> Self {
        let nb = preds.len();
        let mut pred_off = Vec::with_capacity(nb + 1);
        let mut pred_dst = Vec::with_capacity(preds.iter().map(Vec::len).sum());
        for ps in preds {
            pred_off.push(pred_dst.len() as u32);
            pred_dst.extend(ps.iter().map(|&p| p as u32));
        }
        pred_off.push(pred_dst.len() as u32);

        let mut succ_off = Vec::with_capacity(nb + 1);
        let mut succ_dst = Vec::with_capacity(succ.iter().map(Vec::len).sum());
        for ss in succ {
            succ_off.push(succ_dst.len() as u32);
            succ_dst.extend(ss.iter().map(|&s| s as u32));
        }
        succ_off.push(succ_dst.len() as u32);

        let rpo_u32 = rpo.iter().map(|&b| b as u32).collect();
        Self { rpo_u32, pred_off, pred_dst, succ_off, succ_dst }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn avail_fixpoint(
    csr: &FmoCsr,
    nb: usize,
    nv: usize,
    bound: usize,
    entry_init: &[u32],
    blk_kill: &[u8],
    blk_gen: &[u32],
    def_blk: &[u32],
    tin: &[u32],
    tout: &[u32],
    state_out: &mut [u32],
    visited: &mut [u8],
    dirty: &mut [u8],
    next_dirty: &mut [u8],
    cur: &mut [u32],
) -> bool {
    victory_blood::spirv_opt_v8::enabled()
        && victory_blood::spirv_opt_v8::fmo_avail_fixpoint(
            nb, nv, bound,
            &csr.rpo_u32,
            &csr.pred_off, &csr.pred_dst,
            &csr.succ_off, &csr.succ_dst,
            entry_init, blk_kill, blk_gen, def_blk, tin, tout,
            state_out, visited, dirty, next_dirty, cur,
        )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::emitter) fn dse_live_fixpoint(
    csr: &FmoCsr,
    nb: usize,
    wlen: usize,
    gen_live: &[u64],
    kill: &[u64],
    live_in: &mut [u64],
    dirty: &mut [u8],
    next_dirty: &mut [u8],
) -> bool {
    victory_blood::spirv_opt_v8::enabled()
        && victory_blood::spirv_opt_v8::fmo_dse_live(
            nb, wlen,
            &csr.succ_off, &csr.succ_dst,
            &csr.pred_off, &csr.pred_dst,
            gen_live, kill, live_in, dirty, next_dirty,
        )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn in_state(
    b: usize, entry_init: &[u32], preds: &[usize], visited: &[bool],
    state_out: &[u32], def_blk: &[usize], tin: &[u32], tout: &[u32], cur: &mut [u32],
) {
    if b == 0 {
        cur.copy_from_slice(entry_init);
        return;
    }
    let nv = cur.len();
    cur.fill(TOP);
    for &p in preds {
        if !visited[p] { continue; }
        let off = p * nv;
        for k in 0..nv {
            let pv = state_out[off + k];
            if pv == BOT { cur[k] = BOT; }
            else if cur[k] == TOP { cur[k] = pv; }
            else if cur[k] != pv { cur[k] = BOT; }
        }
    }
    filter_dom(b, def_blk, tin, tout, cur);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn in_state_u8(
    b: usize, entry_init: &[u32], preds: &[usize], visited: &[u8],
    state_out: &[u32], def_blk: &[usize], tin: &[u32], tout: &[u32], cur: &mut [u32],
) {
    if b == 0 {
        cur.copy_from_slice(entry_init);
        return;
    }
    let nv = cur.len();
    cur.fill(TOP);
    for &p in preds {
        if visited[p] == 0 { continue; }
        let off = p * nv;
        for k in 0..nv {
            let pv = state_out[off + k];
            if pv == BOT { cur[k] = BOT; }
            else if cur[k] == TOP { cur[k] = pv; }
            else if cur[k] != pv { cur[k] = BOT; }
        }
    }
    filter_dom(b, def_blk, tin, tout, cur);
}

fn filter_dom(b: usize, def_blk: &[usize], tin: &[u32], tout: &[u32], cur: &mut [u32]) {
    for v in cur.iter_mut() {
        if *v == TOP {
            *v = BOT;
        } else if *v != BOT {
            let db = def_blk.get(*v as usize).copied().unwrap_or(usize::MAX);
            if db != usize::MAX && (db == b || !dominates(tin, tout, db, b)) {
                *v = BOT;
            }
        }
    }
}
