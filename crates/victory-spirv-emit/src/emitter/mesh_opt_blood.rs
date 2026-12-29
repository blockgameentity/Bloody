//! Flat-pool + zero-trap Blood backend for [`super::mesh_opt`] (W5-16).
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V5=0|off|false` to restore the original Rust paths.
//! Does not change any SPIR-V word (not in the translation cache key).

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use victory_blood::spirv_opt_v5::{self, LicmLoopScratch, MeshLcaScratch};
use victory_spirv::ops::Op;

use super::guard_spv::{Inst, OP_LABEL, rewrite_values};
use super::late_gvn::{is_commutative_exact, is_cse_eligible};
use super::lca_load_hoist_gate::{FlatGate, NONE_U32};
use super::mesh_opt::{Block, Cfg, ModMeta, Stats, build_cfg, def_id_w, forward_mesh_sync};

const MAX_DENSE_ID: usize = 8_000_000;
const OP_PHI: u32 = Op::Phi as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;

static ON: LazyLock<bool> = LazyLock::new(|| {
    super::switch::default_on("VICTORY_BLOOD_SPIRV_OPT_V5") && spirv_opt_v5::supported()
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

/// Exact `mesh_opt::apply_moves` insertion point (before trailing `246..=255 | 4416`).
#[inline]
pub(super) fn insert_pos_idx(list: &[u32], inst_op: &[u32]) -> usize {
    let mut pos = list.len();
    while pos > 0 && matches!(inst_op[list[pos - 1] as usize], 246..=255 | 4416) {
        pos -= 1;
    }
    pos
}

pub(super) struct FlatFn {
    pub(super) nb: usize,
    pub(super) id_len: usize,
    pub(super) idom_u32: Vec<u32>,
    pub(super) reachable: Vec<u8>,
    pub(super) span_s: Vec<u32>,
    pub(super) span_e: Vec<u32>,
    pub(super) euler_blk: Vec<u32>,
    pub(super) nest_id: Vec<u32>,
    pub(super) pred_off: Vec<u32>,
    pub(super) pred_dst: Vec<u32>,
    pub(super) succ_off: Vec<u32>,
    pub(super) succ_dst: Vec<u32>,
    pub(super) id_to_idx: Vec<u32>,
    pub(super) def_blk: Vec<u32>,
    pub(super) alias: Vec<u32>,
    pub(super) inst_op: Vec<u32>,
    pub(super) inst_ty: Vec<u32>,
    pub(super) inst_res: Vec<u32>,
    pub(super) inst_dec: Vec<u8>,
    pub(super) inst_flags: Vec<u8>,
    pub(super) inst_alive: Vec<u8>,
    pub(super) inst_is_phi: Vec<u8>,
    pub(super) inst_def_id: Vec<u32>,
    pub(super) inst_def_val: Vec<u32>,
    pub(super) inst_blk: Vec<u32>,
    pub(super) inst_pos: Vec<u32>,
    pub(super) inst_arg_off: Vec<u32>,
    pub(super) inst_args: Vec<u32>,
    pub(super) inst_use_off: Vec<u32>,
    pub(super) inst_use_raw_id: Vec<u32>,
    pub(super) inst_use_val: Vec<u32>,
    pub(super) inst_use_phi_blk: Vec<u32>,
    pub(super) blk_insts: Vec<Vec<u32>>,
    pub(super) blk_inst_off: Vec<u32>,
    pub(super) blk_insts_flat: Vec<u32>,
    pub(super) words_flat: Vec<Vec<u32>>,
    pub(super) gate: FlatGate,
    pub(super) cap: u32,
}

impl FlatFn {
    fn from_blocks(
        blocks: &mut [Block],
        cfg: &Cfg,
        meta: &ModMeta,
        id_len: usize,
    ) -> Option<Self> {
        let nb = blocks.len();
        let mut idom_u32 = vec![NONE_U32; nb];
        let mut reachable = vec![0u8; nb];
        let mut span_s = vec![NONE_U32; nb];
        let mut span_e = vec![NONE_U32; nb];
        let mut euler_blk = vec![NONE_U32; nb];
        for b in 0..nb {
            reachable[b] = u8::from(cfg.reachable[b]);
            if cfg.idom[b] != usize::MAX {
                idom_u32[b] = cfg.idom[b] as u32;
                let (s, e) = cfg.iv.span(b);
                span_s[b] = s as u32;
                span_e[b] = e as u32;
                if s < nb {
                    euler_blk[s] = b as u32;
                }
            }
        }
        let mut nest_map: HashMap<&[usize], u32> = HashMap::new();
        let mut nest_id = Vec::with_capacity(nb);
        for nv in &cfg.nests {
            let next = nest_map.len() as u32;
            nest_id.push(*nest_map.entry(nv.as_slice()).or_insert(next));
        }

        let mut pred_off = Vec::with_capacity(nb + 1);
        let mut pred_dst = Vec::with_capacity(cfg.preds.iter().map(Vec::len).sum());
        for ps in &cfg.preds {
            pred_off.push(pred_dst.len() as u32);
            pred_dst.extend(ps.iter().map(|&p| p as u32));
        }
        pred_off.push(pred_dst.len() as u32);

        let mut succ_off = Vec::with_capacity(nb + 1);
        let mut succ_dst = Vec::with_capacity(cfg.succs.iter().map(Vec::len).sum());
        for ss in &cfg.succs {
            succ_off.push(succ_dst.len() as u32);
            succ_dst.extend(ss.iter().map(|&s| s as u32));
        }
        succ_off.push(succ_dst.len() as u32);

        let ni: usize = blocks.iter().map(|b| b.insts.len()).sum();
        let mut id_to_idx = vec![NONE_U32; id_len];
        let mut def_blk = vec![NONE_U32; id_len];
        let mut val_def = Vec::new();
        let mut val_w = Vec::new();
        let mut inst_op = Vec::with_capacity(ni);
        let mut inst_ty = Vec::with_capacity(ni);
        let mut inst_res = Vec::with_capacity(ni);
        let mut inst_dec = Vec::with_capacity(ni);
        let mut inst_flags = Vec::with_capacity(ni);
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
                let did = def_id_w(&words);
                inst_def_id.push(did.unwrap_or(NONE_U32));
                if let Some(id) = did && (id as usize) < id_len {
                    def_blk[id as usize] = bi as u32;
                }
                if op != OP_VARIABLE && op != OP_LABEL && let Some(id) = did {
                    if (id as usize) < id_len {
                        id_to_idx[id as usize] = val_def.len() as u32;
                    }
                    inst_def_val.push(val_def.len() as u32);
                    val_def.push(bi as u32);
                    val_w.push(meta.widths.word_of(o[0]));
                } else {
                    inst_def_val.push(NONE_U32);
                }
                let dec = if o.len() >= 2 { meta.dec_state.get(&o[1]).copied().unwrap_or(0) } else { 0 };
                // Exact match to `mesh_opt.rs`: passes `o`, not `&o[2..]`.
                let elig = o.len() >= 2 && is_cse_eligible(op, o, meta.glsl_id) && dec != 2;
                let cheap = elig && meta.widths.cheap_address(op, o[0], &o[2..]);
                inst_ty.push(if o.len() >= 2 { o[0] } else { 0 });
                inst_res.push(if o.len() >= 2 { o[1] } else { NONE_U32 });
                inst_dec.push(dec);
                inst_flags.push(
                    u8::from(elig)
                        | (u8::from(is_commutative_exact(op)) << 1)
                        | (lit_mode_of(op) << 2)
                        | (u8::from(cheap) << 4),
                );
                inst_arg_off.push(inst_args.len() as u32);
                if elig {
                    inst_args.extend_from_slice(&o[2..]);
                }
                words_flat.push(words);
            }
            blk_insts.push(bi_list);
        }
        inst_arg_off.push(inst_args.len() as u32);

        let mut inst_use_off = Vec::with_capacity(ni + 1);
        let mut inst_use_raw_id = Vec::with_capacity(ni * 2);
        let mut inst_use_val = Vec::with_capacity(ni * 2);
        let mut inst_use_phi_blk = Vec::with_capacity(ni * 2);
        for (idx, words) in words_flat.iter().enumerate() {
            inst_use_off.push(inst_use_val.len() as u32);
            if inst_op[idx] == OP_PHI {
                for pair in words[3..].as_chunks::<2>().0.iter() {
                    let (vid, lid) = (pair[0], pair[1]);
                    if let (Some(&vi), Some(&pb)) = (
                        id_to_idx.get(vid as usize).filter(|&&v| v != NONE_U32),
                        cfg.lbl_to_bi.get(&lid),
                    ) {
                        inst_use_raw_id.push(vid);
                        inst_use_val.push(vi);
                        inst_use_phi_blk.push(pb as u32);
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

        let m = val_def.len();
        let gate = FlatGate::new(pred_off.clone(), pred_dst.clone(), nb, m, val_def, val_w, super::hoist_gate::pct());
        let mut f = Self {
            nb, id_len, idom_u32, reachable, span_s, span_e, euler_blk, nest_id,
            pred_off, pred_dst, succ_off, succ_dst, id_to_idx, def_blk,
            alias: (0..id_len as u32).collect(),
            inst_op, inst_ty, inst_res, inst_dec, inst_flags,
            inst_alive: vec![1u8; ni], inst_is_phi, inst_def_id, inst_def_val,
            inst_blk, inst_pos, inst_arg_off, inst_args,
            inst_use_off, inst_use_raw_id, inst_use_val, inst_use_phi_blk,
            blk_insts,
            blk_inst_off: Vec::with_capacity(nb + 1),
            blk_insts_flat: Vec::with_capacity(ni),
            words_flat, gate, cap: 0,
        };
        if !f.rebuild_gate(None) {
            return None;
        }
        f.cap = f.gate.cap;
        Some(f)
    }

    pub(super) fn sync_blk_flat(&mut self) {
        self.blk_inst_off.clear();
        self.blk_insts_flat.clear();
        for list in &self.blk_insts {
            self.blk_inst_off.push(self.blk_insts_flat.len() as u32);
            self.blk_insts_flat.extend_from_slice(list);
        }
        self.blk_inst_off.push(self.blk_insts_flat.len() as u32);
    }

    pub(super) fn rebuild_gate(&mut self, fixed_cap: Option<u32>) -> bool {
        self.sync_blk_flat();
        self.gate.rebuild(
            self.inst_op.len(), self.nb, &self.blk_inst_off, &self.blk_insts_flat,
            &self.inst_alive, &self.inst_blk, &self.inst_pos, &self.inst_is_phi,
            &self.inst_def_val, &self.inst_use_off, &self.inst_use_val, &self.inst_use_phi_blk,
            fixed_cap,
        )
    }
}

/// Fast flat-pool + zero-trap Blood implementation of `mesh_opt::optimize_fn`.
/// Returns `Some(Ok((words, stats)))` on change, `Some(Err(()))` if no change, `None` to fall back.
pub(super) fn optimize_fn(
    w: &[u32],
    slice: &[Inst],
    meta: &ModMeta,
    wg_clean: &HashSet<u32>,
    is_mesh: bool,
    bound: u32,
    deleted: &mut HashSet<u32>,
) -> Option<Result<(Vec<u32>, Stats), ()>> {
    if !enabled() || bound as usize > MAX_DENSE_ID {
        return None;
    }
    let (mut prefix, mut blocks, mut fn_end, mut in_body) = (Vec::new(), Vec::<Block>::new(), Vec::new(), false);
    for &i in slice {
        let words = w[i.at..i.at + i.len].to_vec();
        if i.op == OP_LABEL {
            in_body = true;
            blocks.push(Block { label: words[1], label_words: words, insts: Vec::new() });
        } else if !in_body {
            prefix.push(words);
        } else if i.op == Op::FunctionEnd as u32 {
            fn_end = words;
        } else if let Some(b) = blocks.last_mut() {
            b.insts.push(words);
        }
    }
    if blocks.is_empty() || fn_end.is_empty() {
        return Some(Err(()));
    }
    let cfg = build_cfg(&blocks);
    let mut st = Stats::default();
    if is_mesh {
        st.mesh_sync_loads = forward_mesh_sync(&mut blocks, &cfg, meta, wg_clean, deleted);
    }
    let id_len = bound as usize;
    let mut f = FlatFn::from_blocks(&mut blocks, &cfg, meta, id_len)?;
    let mut lca_sc = MeshLcaScratch::default();
    let mut loop_sc = LicmLoopScratch::default();
    (st.lca_elim, st.lca_hoisted) = f.hoist_lca_deep(&mut lca_sc, deleted)?;
    st.licm_hoisted = f.hoist_pure_licm(&cfg, &mut loop_sc)?;
    if st.licm_hoisted > 0 {
        let (e2, h2) = f.hoist_lca_deep(&mut lca_sc, deleted)?;
        st.lca_elim += e2;
        st.lca_hoisted += h2;
    }
    st.sunk = f.sink_pure_into_branch(&cfg)?;
    if !st.any() {
        return Some(Err(()));
    }
    let do_rewrite = st.lca_elim > 0;
    let mut out = Vec::new();
    for p in prefix {
        out.extend_from_slice(&p);
    }
    for (bi, b) in blocks.into_iter().enumerate() {
        out.extend_from_slice(&b.label_words);
        for &ii in &f.blk_insts[bi] {
            let ws = &mut f.words_flat[ii as usize];
            if do_rewrite {
                rewrite_values(ws[0] & 0xffff, &mut ws[1..], |id| resolve_dense(&f.alias, id));
            }
            out.extend_from_slice(ws);
        }
    }
    out.extend_from_slice(&fn_end);
    Some(Ok((out, st)))
}
