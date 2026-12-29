//! Shared zero-trap AVX2 Blood v7 tables, scratch, CFG, and `V7Gate` helpers for
//! [`super::lca_hoist_blood`], [`super::ptr_guard_hoist_blood`], and
//! [`super::guard_range_coalesce_blood`].
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V7=0|off|false` to restore Rust paths.

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::LazyLock;

use victory_blood::spirv_opt::{self, DomScratch, GateScratch};
use victory_blood::spirv_opt_v7::{self, END_BIT, NONE_U32, V7Scratch};
use victory_spirv::ops::Op;

use super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_ISUB, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH,
    is_id_annotation, rewrite_values, to_bytes,
};
pub(super) use super::spirv_v7_tables_blood::{CLS_DEF0, CLS_DEF1, OP_CLASS, OP_USE_INFO};

pub(super) const MAX_ROUNDS: usize = 8;
pub(super) const OP_UMUL_EXTENDED: u32 = Op::UMulExtended as u32;
const OP_RETURN: u32 = Op::Return as u32;
const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
const OP_KILL: u32 = Op::Kill as u32;
const OP_TERMINATE_INVOCATION: u32 = 4416;

static V7_ON: LazyLock<bool> = LazyLock::new(|| {
    super::switch::default_on("VICTORY_BLOOD_SPIRV_OPT_V7") && spirv_opt_v7::supported()
});

#[inline]
pub(super) fn enabled() -> bool {
    *V7_ON
}

thread_local! {
    pub(super) static V7_SCRATCH: RefCell<V7Scratch> = RefCell::new(V7Scratch::default());
    pub(super) static DOM_SCRATCH: RefCell<DomScratch> = RefCell::new(DomScratch::default());
    pub(super) static GATE_SCRATCH: RefCell<GateScratch> = RefCell::new(GateScratch::default());
}

#[inline]
pub(super) fn iv_contains(sc: &V7Scratch, a: usize, b: usize) -> bool {
    let (sa, ea, sb) = (sc.span_s[a], sc.span_e[a], sc.span_s[b]);
    sa != NONE_U32 && sb != NONE_U32 && sa <= sb && sb < ea
}

#[inline]
pub(super) fn lca_v7(sc: &V7Scratch, mut a: usize, b: usize) -> usize {
    while a != b && !iv_contains(sc, a, b) {
        let p = sc.idom[a];
        if p == NONE_U32 || p as usize == a {
            return 0;
        }
        a = p as usize;
    }
    a
}

#[inline]
pub(super) fn same_nest(sc: &V7Scratch, a: usize, b: usize) -> bool {
    if sc.nest_depth[a] != sc.nest_depth[b] || sc.nest_hash[a] != sc.nest_hash[b] {
        return false;
    }
    let (sa, ea) = (sc.nest_off[a] as usize, sc.nest_off[a + 1] as usize);
    let (sb, eb) = (sc.nest_off[b] as usize, sc.nest_off[b + 1] as usize);
    sc.nest_hdrs[sa..ea] == sc.nest_hdrs[sb..eb]
}

#[inline]
pub(super) fn nest_slice(sc: &V7Scratch, b: usize) -> &[u32] {
    &sc.nest_hdrs[sc.nest_off[b] as usize..sc.nest_off[b + 1] as usize]
}

#[inline]
pub(super) fn resolve_u32(alias: &[u32], mut id: u32) -> u32 {
    let mut steps = 0u32;
    while steps < 1024 {
        let Some(&nxt) = alias.get(id as usize) else { break };
        if nxt == NONE_U32 || nxt == id {
            break;
        }
        id = nxt;
        steps += 1;
    }
    id
}

#[inline]
pub(super) fn is_cheap_address(sc: &V7Scratch, op: u32, ty: u32, args: &[u32]) -> bool {
    const OPS: [u32; 8] = [
        Op::IAdd as u32, OP_ISUB, Op::BitwiseAnd as u32, Op::BitwiseOr as u32,
        Op::BitwiseXor as u32, Op::ShiftLeftLogical as u32,
        Op::ShiftRightLogical as u32, Op::ShiftRightArithmetic as u32,
    ];
    OPS.contains(&op)
        && sc.is_wide.get(ty as usize).copied().unwrap_or(0) != 0
        && args.iter().any(|&a| sc.is_const.get(a as usize).copied().unwrap_or(0) != 0)
}

#[inline]
pub(super) fn inst_def_id_flat(sc: &V7Scratch, inst_id: usize) -> Option<u32> {
    let cls = OP_CLASS[sc.inst_op[inst_id] as usize];
    let at = sc.inst_at[inst_id] as usize;
    let len = sc.inst_len[inst_id] as usize;
    if cls & CLS_DEF0 != 0 && len >= 2 {
        Some(sc.words[at + 1])
    } else if cls & CLS_DEF1 != 0 && len >= 3 {
        Some(sc.words[at + 2])
    } else {
        None
    }
}

#[inline]
pub(super) fn insert_pos_flat(sc: &V7Scratch, blk_slice: &[u32]) -> usize {
    let mut pos = blk_slice.len();
    while pos > 0 {
        let op = sc.inst_op[blk_slice[pos - 1] as usize];
        if matches!(
            op,
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN | OP_RETURN_VALUE
                | OP_UNREACHABLE | OP_KILL | OP_TERMINATE_INVOCATION | OP_SELECTION_MERGE
                | OP_LOOP_MERGE
        ) {
            pos -= 1;
        } else {
            break;
        }
    }
    pos
}

#[inline]
pub(super) fn load_words(sc: &mut V7Scratch, bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 24 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    sc.words.clear();
    sc.words.extend(bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)));
    let bound = (sc.words[3] as usize).max(1);
    let wlen = sc.words.len();
    sc.reserve_module(wlen, bound);
    Some(bound)
}

pub(super) fn parse_v7(sc: &mut V7Scratch, bound: usize) -> bool {
    let hg_bool = std::env::var("HG_BOOL").ok().and_then(|v| v.parse().ok()).unwrap_or(1u32);
    loop {
        match spirv_opt_v7::parse_module(sc, OP_CLASS.as_slice(), bound, hg_bool) {
            Some(v) => return v,
            None => {
                let n = sc.fn_start.len().max(1024) * 2;
                sc.fn_start.resize(n, 0);
                sc.fn_end.resize(n, 0);
            }
        }
    }
}

pub(super) fn build_fn_cfg_v7(
    sc: &mut V7Scratch,
    fstart: u32,
    fend: u32,
    bound: usize,
) -> Option<usize> {
    let est_i = (fend - fstart) as usize + 1;
    let (mut est_b, mut est_e) = ((est_i / 2).max(256), est_i.max(512));
    let nb = loop {
        sc.reserve_fn(est_b, est_e, est_i);
        match spirv_opt_v7::build_fn_blocks(sc, OP_CLASS.as_slice(), fstart, fend, bound) {
            Some(n) => break n,
            None => {
                est_b *= 2;
                est_e *= 2;
            }
        }
    };
    if nb == 0 {
        return Some(0);
    }
    let total_e = sc.out_misc[1] as usize;
    DOM_SCRATCH.with(|cell| {
        let mut ds = cell.borrow_mut();
        if !spirv_opt::cfg_dom_intervals(
            &sc.reachable[..nb],
            &sc.pred_off[..nb + 1],
            &sc.pred_dst[..total_e],
            &mut ds,
            &mut sc.idom[..nb],
            &mut sc.span_s[..nb],
            &mut sc.span_e[..nb],
        ) {
            return None;
        }
        loop {
            match spirv_opt_v7::loop_nests(sc, nb) {
                Some(_) => break,
                None => sc.nest_hdrs.resize(sc.nest_hdrs.len().max(256) * 2, 0),
            }
        }
        let mut pos = 0usize;
        for b in 0..nb {
            sc.blk_off[b] = pos as u32;
            for idx in (sc.blk_bs[b] as usize + 1)..(sc.blk_be[b] as usize) { sc.blk_insts[pos] = idx as u32; pos += 1; }
            sc.blk_end[b] = pos as u32;
        }
        Some(nb)
    })
}

pub(super) fn group_exprs_grow(sc: &mut V7Scratch, mode: u32, nb: usize, glsl_id: u32, allow_umul: bool) -> usize {
    loop {
        match spirv_opt_v7::group_exprs(sc, mode, nb, glsl_id, allow_umul, OP_CLASS.as_slice()) {
            Some(n) => return n,
            None => {
                let h = sc.ht_grp.len().next_power_of_two() * 2;
                sc.ht_grp.resize(h, NONE_U32);
                sc.ht_hash.resize(h, 0);
                let g = sc.grp_rep.len() * 2;
                for v in [&mut sc.grp_rep, &mut sc.grp_head, &mut sc.grp_tail, &mut sc.grp_cnt, &mut sc.occ_blk, &mut sc.occ_pos, &mut sc.occ_id, &mut sc.occ_res, &mut sc.cand_grps] {
                    v.resize(g, 0);
                }
                sc.occ_next.resize(g, NONE_U32);
            }
        }
    }
}

pub(super) struct V7Gate {
    override_idx: Vec<u32>,
    overrides: Vec<Vec<u64>>,
    cap: u32,
    pct: i64,
    m: usize,
    ops_buf: Vec<u32>,
    use_blk_buf: Vec<u32>,
    gone_buf: Vec<u64>,
    moved_buf: Vec<(usize, Vec<u64>)>,
    merged_buf: Vec<u64>,
    dedup_buf: Vec<usize>,
}

#[inline]
fn pack_use(blk: u32, pos: u32) -> u64 {
    ((blk as u64) << 32) | (pos as u64)
}

#[inline]
fn use_blk_word(u: u64) -> u32 {
    let blk = (u >> 32) as u32;
    if u as u32 == NONE_U32 { blk | END_BIT } else { blk }
}

impl V7Gate {
    pub(super) fn init_into(buf: &mut Option<Self>, sc: &mut V7Scratch, nb: usize, bound: usize, cap: Option<u32>) -> Option<()> {
        let total_i = sc.blk_end[nb - 1] as usize;
        let (mut val_cap, mut use_cap) = ((total_i + 64).max(256), (total_i * 4 + 256).max(1024));
        let mut pair_cap = (nb * 16 + 1024).clamp(4096, 4 * 1024 * 1024);
        sc.reserve_live(val_cap, use_cap, pair_cap);
        let m = loop {
            match spirv_opt_v7::build_live_csr(sc, nb, bound, OP_CLASS.as_slice(), OP_USE_INFO.as_slice()) {
                Some((m, _, 0)) => break m,
                Some(_) => return None,
                None => { val_cap *= 2; use_cap *= 2; sc.reserve_live(val_cap, use_cap, pair_cap); }
            }
        };
        let pair_n = loop {
            let pn = spirv_opt_v7::live_gate_init(sc, nb, m)?;
            if pn <= pair_cap { break pn; }
            pair_cap = pn;
            sc.reserve_live(val_cap, use_cap, pair_cap);
        };
        if !spirv_opt_v7::compute_peaks(sc, nb, m, pair_n, OP_CLASS.as_slice(), OP_USE_INFO.as_slice()) { return None; }
        let c = cap.unwrap_or_else(|| sc.peak[..nb].iter().copied().max().unwrap_or(0));
        if let Some(g) = buf.as_mut() {
            if g.override_idx.len() < m { g.override_idx.resize(m, NONE_U32); }
            if !spirv_opt_v7::fill_u32(&mut g.override_idx, NONE_U32, m) { g.override_idx[..m].fill(NONE_U32); }
            g.overrides.clear(); g.cap = c; g.m = m;
        } else {
            *buf = Some(Self {
                override_idx: vec![NONE_U32; m], overrides: Vec::with_capacity(64), cap: c,
                pct: super::hoist_gate::pct(), m, ops_buf: Vec::with_capacity(64),
                use_blk_buf: Vec::with_capacity(256), gone_buf: Vec::with_capacity(16),
                moved_buf: Vec::with_capacity(8), merged_buf: Vec::with_capacity(32), dedup_buf: Vec::with_capacity(8),
            });
        }
        Some(())
    }

    #[inline]
    pub(super) fn cap(&self) -> u32 {
        self.cap
    }

    #[inline]
    fn idx_of(&self, sc: &V7Scratch, id: u32) -> Option<usize> {
        let v = *sc.id_to_idx.get(id as usize)?;
        (v != NONE_U32 && (v as usize) < self.m).then_some(v as usize)
    }

    #[inline]
    fn uses_slice<'a>(ov_idx: &[u32], ovs: &'a [Vec<u64>], off: &[u32], raw: &'a [u64], vi: usize) -> &'a [u64] {
        let ov = ov_idx[vi];
        if ov != NONE_U32 { &ovs[ov as usize] } else { &raw[off[vi] as usize..off[vi + 1] as usize] }
    }

    #[inline]
    fn set_uses(&mut self, vi: usize, list: Vec<u64>) {
        let ov = self.override_idx[vi];
        if ov != NONE_U32 {
            self.overrides[ov as usize] = list;
        } else {
            self.override_idx[vi] = self.overrides.len() as u32;
            self.overrides.push(list);
        }
    }

    pub(super) fn admit(
        &mut self,
        sc: &mut V7Scratch,
        nb: usize,
        home: usize,
        keep: Option<u32>,
        list: &[(usize, usize, u32)],
        args: &[u32],
    ) -> bool {
        let canon = keep.unwrap_or(list[0].2);
        let canon_idx = self.idx_of(sc, canon);
        let w = canon_idx.map_or(0, |ci| sc.val_w[ci] as i32);
        self.ops_buf.clear();
        self.use_blk_buf.clear();
        self.merged_buf.clear();
        for &(_, _, id) in list {
            if let Some(vi) = self.idx_of(sc, id) {
                self.merged_buf.extend_from_slice(Self::uses_slice(&self.override_idx, &self.overrides, &sc.use_off, &sc.use_raw, vi));
            }
        }
        if w != 0 {
            let us = self.use_blk_buf.len() as u32;
            self.use_blk_buf.extend(self.merged_buf.iter().map(|&p| use_blk_word(p)));
            self.ops_buf.extend_from_slice(&[home as u32, us, self.use_blk_buf.len() as u32, w as u32]);
            let neg_w = (-w) as u32;
            for &(b, _, id) in list {
                let us = self.use_blk_buf.len() as u32;
                if let Some(vi) = self.idx_of(sc, id) {
                    for &p in Self::uses_slice(&self.override_idx, &self.overrides, &sc.use_off, &sc.use_raw, vi) {
                        self.use_blk_buf.push(use_blk_word(p));
                    }
                }
                self.ops_buf.extend_from_slice(&[b as u32, us, self.use_blk_buf.len() as u32, neg_w]);
            }
        }
        self.gone_buf.clear();
        for &(b, k, id) in list {
            if Some(id) != keep {
                self.gone_buf.push(pack_use(b as u32, k as u32));
            }
        }
        self.moved_buf.clear();
        self.dedup_buf.clear();
        for &a in args {
            let Some(ai) = self.idx_of(sc, a) else { continue };
            if self.dedup_buf.contains(&ai) {
                continue;
            }
            self.dedup_buf.push(ai);
            let (aw, d) = (sc.val_w[ai] as i32, sc.val_def[ai]);
            let old = Self::uses_slice(&self.override_idx, &self.overrides, &sc.use_off, &sc.use_raw, ai);
            let mut new_u = Vec::with_capacity(old.len() + usize::from(keep.is_none()));
            new_u.extend(old.iter().copied().filter(|u| !self.gone_buf.contains(u)));
            if keep.is_none() {
                new_u.push(pack_use(home as u32, NONE_U32 - 1));
            }
            if aw > 0 {
                let us1 = self.use_blk_buf.len() as u32;
                self.use_blk_buf.extend(old.iter().map(|&p| use_blk_word(p)));
                self.ops_buf.extend_from_slice(&[d, us1, self.use_blk_buf.len() as u32, (-aw) as u32]);
                let us2 = self.use_blk_buf.len() as u32;
                self.use_blk_buf.extend(new_u.iter().map(|&p| use_blk_word(p)));
                self.ops_buf.extend_from_slice(&[d, us2, self.use_blk_buf.len() as u32, aw as u32]);
            }
            self.moved_buf.push((ai, new_u));
        }
        let cap_eff = i64::from(self.cap) * self.pct / 100;
        let ok = GATE_SCRATCH.with(|cell| {
            let mut gs = cell.borrow_mut();
            spirv_opt::live_gate_admit(
                &sc.pred_off[..nb + 1], &sc.pred_dst[..sc.pred_off[nb] as usize],
                &self.ops_buf, &self.use_blk_buf,
                &mut sc.top[..nb], &mut sc.end[..nb], &mut sc.peak[..nb],
                &mut gs, cap_eff,
            ).unwrap_or(false)
        });
        if !ok {
            return false;
        }
        let mut moved = std::mem::take(&mut self.moved_buf);
        for (ai, new_u) in moved.drain(..) {
            self.set_uses(ai, new_u);
        }
        self.moved_buf = moved;
        for &(_, _, id) in list {
            if let Some(vi) = self.idx_of(sc, id) {
                self.set_uses(vi, Vec::new());
            }
        }
        if let Some(ci) = canon_idx {
            let merged = std::mem::take(&mut self.merged_buf);
            self.set_uses(ci, merged);
            sc.val_def[ci] = home as u32;
        }
        true
    }
}

pub(super) fn rewrite_round(sc: &mut V7Scratch, nb: usize) {
    loop {
        match spirv_opt_v7::rewrite_all(sc, nb, OP_USE_INFO.as_slice()) {
            Some(n_cx) => {
                for ci in 0..n_cx {
                    let id = sc.complex_out[ci] as usize;
                    let (op, at, len) = (sc.inst_op[id], sc.inst_at[id] as usize, sc.inst_len[id] as usize);
                    rewrite_values(op, &mut sc.words[at + 1..at + len], |v| resolve_u32(&sc.alias, v));
                }
                return;
            }
            None => {
                let n = sc.complex_out.len().max(4096) * 2;
                sc.complex_out.resize(n, 0);
            }
        }
    }
}

pub(super) fn compact_blocks(
    sc: &mut V7Scratch,
    nb: usize,
    removed: &[u8],
    insert_map: &mut [Vec<u32>],
    new_blk_insts: &mut Vec<u32>,
) {
    new_blk_insts.clear();
    for b in 0..nb {
        let (s, e) = (sc.blk_off[b] as usize, sc.blk_end[b] as usize);
        let start_out = new_blk_insts.len();
        for &id in &sc.blk_insts[s..e] {
            if removed[id as usize] == 0 {
                new_blk_insts.push(id);
            }
        }
        let hoisted = std::mem::take(&mut insert_map[b]);
        if !hoisted.is_empty() {
            let pos = insert_pos_flat(sc, &new_blk_insts[start_out..]);
            new_blk_insts.splice(start_out + pos..start_out + pos, hoisted);
        }
        sc.blk_off[b] = start_out as u32;
        sc.blk_end[b] = new_blk_insts.len() as u32;
    }
    if sc.blk_insts.len() < new_blk_insts.len() {
        sc.blk_insts.resize(new_blk_insts.len(), 0);
    }
    sc.blk_insts[..new_blk_insts.len()].copy_from_slice(new_blk_insts);
}

#[inline]
pub(super) fn copy_words(out: &mut Vec<u32>, src: &[u32], s: usize, e: usize) {
    let n = e - s;
    if n == 0 {
        return;
    }
    let off = out.len();
    out.resize(off + n, 0);
    if !spirv_opt_v7::copy_u32(src, s, out, off, n) {
        out[off..].copy_from_slice(&src[s..e]);
    }
}

pub(super) fn emit_fn_blob(sc: &V7Scratch, fs: usize, first_lbl: usize, fe: usize, nb: usize) -> Vec<u32> {
    let mut blob = Vec::new();
    for i in fs..first_lbl {
        let (at, len) = (sc.inst_at[i] as usize, sc.inst_len[i] as usize);
        copy_words(&mut blob, &sc.words, at, at + len);
    }
    for b in 0..nb {
        let lbl_i = sc.blk_bs[b] as usize;
        let (lat, llen) = (sc.inst_at[lbl_i] as usize, sc.inst_len[lbl_i] as usize);
        copy_words(&mut blob, &sc.words, lat, lat + llen);
        for k in sc.blk_off[b] as usize..sc.blk_end[b] as usize {
            let i = sc.blk_insts[k] as usize;
            let (at, len) = (sc.inst_at[i] as usize, sc.inst_len[i] as usize);
            copy_words(&mut blob, &sc.words, at, at + len);
        }
    }
    let (eat, elen) = (sc.inst_at[fe] as usize, sc.inst_len[fe] as usize);
    copy_words(&mut blob, &sc.words, eat, eat + elen);
    blob
}

pub(super) fn assemble_module(
    sc: &V7Scratch,
    fn_blobs: &[(usize, usize, Vec<u32>)],
    deleted: &HashSet<u32>,
) -> Vec<u8> {
    let ni = sc.out_meta[2] as usize;
    let mut out = Vec::with_capacity(sc.words.len());
    out.extend_from_slice(&sc.words[..5]);
    let (mut bi, mut i) = (0usize, 0usize);
    while i < ni {
        if bi < fn_blobs.len() && i == fn_blobs[bi].0 {
            out.extend_from_slice(&fn_blobs[bi].2);
            i = fn_blobs[bi].1 + 1;
            bi += 1;
            continue;
        }
        let (op, at, len) = (sc.inst_op[i], sc.inst_at[i] as usize, sc.inst_len[i] as usize);
        if is_id_annotation(op) && len >= 2 && deleted.contains(&sc.words[at + 1]) {
            i += 1;
            continue;
        }
        copy_words(&mut out, &sc.words, at, at + len);
        i += 1;
    }
    to_bytes(&out)
}
