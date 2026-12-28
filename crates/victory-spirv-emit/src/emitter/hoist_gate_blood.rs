//! Zero-allocation flat CSR + Blood backend for [`super::hoist_gate::Gate`]
//! and [`super::cfg_dom::Intervals`].
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT=0` to restore the original Rust paths.
//! Does not change any SPIR-V word (not in the translation cache key).

use std::sync::LazyLock;

use victory_blood::spirv_opt::{self, DomScratch, GateScratch};

use super::guard_spv::rewrite_values;

const OP_LABEL: u32 = victory_spirv::ops::Op::Label as u32;
const OP_PHI: u32 = victory_spirv::ops::Op::Phi as u32;
const OP_VARIABLE: u32 = victory_spirv::ops::Op::Variable as u32;
const END_U32: u32 = u32::MAX;
const END_BIT: u32 = 0x8000_0000;
const NONE_U32: u32 = u32::MAX;
const MAX_DENSE_ID: u32 = 8_000_000;

static ON: LazyLock<bool> =
    LazyLock::new(|| super::switch::default_on("VICTORY_BLOOD_SPIRV_OPT") && spirv_opt::supported());

#[inline]
pub(super) fn enabled() -> bool {
    *ON
}

/// Zero-allocation replacement for `hoist_gate::uses_of` (stack buffer for <=32 operands).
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
fn def_of(words: &[u32]) -> Option<u32> {
    let at = victory_spirv::opt::defined_id_index((words[0] & 0xffff) as u16)??;
    words.get(1 + at).copied()
}

#[inline]
fn pack_use(blk: u32, pos: u32) -> u64 {
    ((blk as u64) << 32) | (pos as u64)
}

#[inline]
fn use_blk_word(u: u64) -> u32 {
    let blk = (u >> 32) as u32;
    if u as u32 == END_U32 { blk | END_BIT } else { blk }
}

/// Computes `idom` and Euler-tour half-open intervals `[start, end)` via Blood CSR kernel.
#[allow(clippy::type_complexity)] pub(super) fn cfg_dom_intervals(
    reach: &[bool],
    preds: &[Vec<usize>],
) -> Option<(Vec<(usize, usize)>, Vec<usize>)> {
    if !enabled() {
        return None;
    }
    let n = reach.len();
    if n == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    let total_e: usize = preds.iter().map(Vec::len).sum();
    if n >= i32::MAX as usize || total_e >= i32::MAX as usize {
        return None;
    }
    let mut reach_u8 = vec![0u8; n];
    let mut pred_off = Vec::with_capacity(n + 1);
    let mut pred_dst = Vec::with_capacity(total_e);
    for i in 0..n {
        reach_u8[i] = u8::from(reach[i]);
        pred_off.push(pred_dst.len() as u32);
        for &p in &preds[i] {
            if p >= n {
                return None;
            }
            pred_dst.push(p as u32);
        }
    }
    pred_off.push(pred_dst.len() as u32);

    let mut scratch = DomScratch::default();
    let (mut idom_u32, mut span_s, mut span_e) = (vec![NONE_U32; n], vec![NONE_U32; n], vec![NONE_U32; n]);
    if !spirv_opt::cfg_dom_intervals(&reach_u8, &pred_off, &pred_dst, &mut scratch, &mut idom_u32, &mut span_s, &mut span_e) {
        return None;
    }
    let idom = idom_u32.into_iter().map(|d| if d == NONE_U32 { usize::MAX } else { d as usize }).collect();
    let spans = span_s
        .into_iter()
        .zip(span_e)
        .map(|(s, e)| if s == NONE_U32 { (usize::MAX, usize::MAX) } else { (s as usize, e as usize) })
        .collect();
    Some((spans, idom))
}

/// Fast flat CSR + Blood-backed [`super::hoist_gate::Gate`].
/// Initial per-value uses live in one flat `(use_off, use_raw)` CSR array (zero per-value
/// heap allocations); only values mutated by `admit` spill into `overrides`.
pub(super) struct FastGate {
    pred_off: Vec<u32>,
    pred_dst: Vec<u32>,
    id_to_idx: Vec<u32>,
    val_def: Vec<u32>,
    val_w: Vec<u32>,
    use_off: Vec<u32>,
    use_raw: Vec<u64>,
    override_idx: Vec<u32>,
    overrides: Vec<Vec<u64>>,
    top: Vec<u32>,
    end: Vec<u32>,
    peak: Vec<u32>,
    cap: u32,
    pct: i64,
    scratch: GateScratch,
    ops_buf: Vec<u32>,
    use_blk_buf: Vec<u32>,
    gone_buf: Vec<u64>,
    moved_buf: Vec<(usize, Vec<u64>)>,
    merged_buf: Vec<u64>,
    dedup_buf: Vec<usize>,
}

impl FastGate {
    pub(super) fn new<'a, I>(
        widths_map: &std::collections::HashMap<u32, u32>,
        blocks: &[(u32, I)],
        preds: &[Vec<usize>],
        cap: Option<u32>,
        pct: i64,
    ) -> Option<Self>
    where
        I: Clone + DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator,
    {
        if !enabled() {
            return None;
        }
        let n = blocks.len();
        let total_e: usize = preds.iter().map(Vec::len).sum();
        if n == 0 || n >= END_BIT as usize || total_e >= i32::MAX as usize {
            return None;
        }
        let mut pred_off = Vec::with_capacity(n + 1);
        let mut pred_dst = Vec::with_capacity(total_e);
        for ps in preds {
            pred_off.push(pred_dst.len() as u32);
            for &p in ps {
                if p >= n {
                    return None;
                }
                pred_dst.push(p as u32);
            }
        }
        pred_off.push(pred_dst.len() as u32);

        let mut max_id = 0u32;
        for (lbl, insts) in blocks {
            max_id = max_id.max(*lbl);
            for i in insts.clone() {
                if let Some(id) = def_of(i) {
                    max_id = max_id.max(id);
                }
            }
        }
        if max_id > MAX_DENSE_ID {
            return None;
        }
        let id_len = max_id as usize + 1;
        let mut lbl_to_blk = vec![NONE_U32; id_len];
        for (b, (lbl, _)) in blocks.iter().enumerate() {
            lbl_to_blk[*lbl as usize] = b as u32;
        }

        let mut id_to_idx = vec![NONE_U32; id_len];
        let (mut val_def, mut val_w) = (Vec::with_capacity(n * 4 + 16), Vec::with_capacity(n * 4 + 16));
        for (b, (_, insts)) in blocks.iter().enumerate() {
            for i in insts.clone() {
                let op = i[0] & 0xffff;
                if op != OP_VARIABLE && op != OP_LABEL && let Some(id) = def_of(i) {
                    id_to_idx[id as usize] = val_def.len() as u32;
                    val_def.push(b as u32);
                    val_w.push(widths_map.get(&i[1]).copied().unwrap_or(0));
                }
            }
        }
        let m = val_def.len();

        let (use_off, use_raw, use_blk) = build_uses_csr(blocks, &lbl_to_blk, &id_to_idx, m)?;
        drop(lbl_to_blk);

        let mut scratch = GateScratch::default();
        let (mut top, mut end) = (vec![0u32; n], vec![0u32; n]);
        let mut pair_cap = (n * 16 + 1024).min(4 * 1024 * 1024);
        let (mut pair_blk, mut pair_val) = (vec![0u32; pair_cap], vec![0u32; pair_cap]);
        let mut pair_n = 0usize;
        for attempt in 0..2 {
            top.fill(0);
            end.fill(0);
            pair_n = spirv_opt::live_gate_init(
                &pred_off, &pred_dst, &val_def, &val_w, &use_off, &use_blk,
                &mut scratch, &mut top, &mut end, &mut pair_blk, &mut pair_val,
            )?;
            if pair_n <= pair_cap {
                break;
            }
            if attempt == 1 {
                return None;
            }
            pair_cap = pair_n;
            pair_blk.resize(pair_cap, 0);
            pair_val.resize(pair_cap, 0);
        }
        drop(use_blk);

        let peak = compute_block_peaks(blocks, &id_to_idx, &val_w, &top, &end, &pair_blk[..pair_n], &pair_val[..pair_n]);
        let cap = cap.unwrap_or_else(|| peak.iter().copied().max().unwrap_or(0));
        Some(Self {
            pred_off, pred_dst, id_to_idx, val_def, val_w, use_off, use_raw,
            override_idx: vec![NONE_U32; m],
            overrides: Vec::with_capacity(64),
            top, end, peak, cap, pct, scratch,
            ops_buf: Vec::with_capacity(64),
            use_blk_buf: Vec::with_capacity(256),
            gone_buf: Vec::with_capacity(16),
            moved_buf: Vec::with_capacity(8),
            merged_buf: Vec::with_capacity(32),
            dedup_buf: Vec::with_capacity(8),
        })
    }

    #[inline]
    pub(super) fn cap(&self) -> u32 { self.cap }
    #[cfg(test)]
    pub(super) fn top_slice(&self) -> &[u32] { &self.top }
    #[cfg(test)]
    pub(super) fn end_slice(&self) -> &[u32] { &self.end }
    pub(super) fn peak_slice(&self) -> &[u32] { &self.peak }

    #[inline]
    fn idx_of(&self, id: u32) -> Option<usize> {
        let v = *self.id_to_idx.get(id as usize)?;
        (v != NONE_U32).then_some(v as usize)
    }

    #[inline]
    fn uses_slice<'a>(ov_idx: &[u32], ovs: &'a [Vec<u64>], off: &[u32], raw: &'a [u64], vi: usize) -> &'a [u64] {
        let ov = ov_idx[vi];
        if ov != NONE_U32 { &ovs[ov as usize] } else { &raw[off[vi] as usize..off[vi + 1] as usize] }
    }

    #[inline]
    fn set_uses(ov_idx: &mut [u32], ovs: &mut Vec<Vec<u64>>, vi: usize, list: Vec<u64>) {
        let ov = ov_idx[vi];
        if ov != NONE_U32 {
            ovs[ov as usize] = list;
        } else {
            ov_idx[vi] = ovs.len() as u32;
            ovs.push(list);
        }
    }

    pub(super) fn admit(&mut self, home: usize, keep: Option<u32>, list: &[(usize, usize, u32)], args: &[u32]) -> bool {
        let canon = keep.unwrap_or(list[0].2);
        let canon_idx = self.idx_of(canon);
        let w = canon_idx.map_or(0, |ci| self.val_w[ci] as i32);

        self.ops_buf.clear();
        self.use_blk_buf.clear();
        self.merged_buf.clear();
        for &(_, _, id) in list {
            if let Some(vi) = self.idx_of(id) {
                self.merged_buf.extend_from_slice(Self::uses_slice(&self.override_idx, &self.overrides, &self.use_off, &self.use_raw, vi));
            }
        }
        if w != 0 {
            let us = self.use_blk_buf.len() as u32;
            self.use_blk_buf.extend(self.merged_buf.iter().map(|&p| use_blk_word(p)));
            self.ops_buf.extend_from_slice(&[home as u32, us, self.use_blk_buf.len() as u32, w as u32]);
            let neg_w = (-w) as u32;
            for &(b, _, id) in list {
                let us = self.use_blk_buf.len() as u32;
                if let Some(vi) = self.idx_of(id) {
                    for &p in Self::uses_slice(&self.override_idx, &self.overrides, &self.use_off, &self.use_raw, vi) {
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
            let Some(ai) = self.idx_of(a) else { continue };
            if self.dedup_buf.contains(&ai) {
                continue;
            }
            self.dedup_buf.push(ai);
            let aw = self.val_w[ai] as i32;
            let d = self.val_def[ai];
            let old = Self::uses_slice(&self.override_idx, &self.overrides, &self.use_off, &self.use_raw, ai);
            let mut new_u = Vec::with_capacity(old.len() + usize::from(keep.is_none()));
            new_u.extend(old.iter().copied().filter(|u| !self.gone_buf.contains(u)));
            if keep.is_none() {
                new_u.push(pack_use(home as u32, END_U32 - 1));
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
        let ok = spirv_opt::live_gate_admit(
            &self.pred_off, &self.pred_dst, &self.ops_buf, &self.use_blk_buf,
            &mut self.top, &mut self.end, &mut self.peak, &mut self.scratch, cap_eff,
        )
        .unwrap_or(false);
        if !ok {
            return false;
        }
        let mut moved = std::mem::take(&mut self.moved_buf);
        for (ai, new_u) in moved.drain(..) {
            Self::set_uses(&mut self.override_idx, &mut self.overrides, ai, new_u);
        }
        self.moved_buf = moved;
        for &(_, _, id) in list {
            if let Some(vi) = self.idx_of(id) {
                Self::set_uses(&mut self.override_idx, &mut self.overrides, vi, Vec::new());
            }
        }
        if let Some(ci) = canon_idx {
            let merged = std::mem::take(&mut self.merged_buf);
            Self::set_uses(&mut self.override_idx, &mut self.overrides, ci, merged);
            self.val_def[ci] = home as u32;
        }
        true
    }
}

fn build_uses_csr<'a, I>(
    blocks: &[(u32, I)],
    lbl_to_blk: &[u32],
    id_to_idx: &[u32],
    m: usize,
) -> Option<(Vec<u32>, Vec<u64>, Vec<u32>)>
where
    I: Clone + DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator,
{
    let id_len = id_to_idx.len();
    let mut use_off = vec![0u32; m + 1];
    for (_, insts) in blocks {
        for i in insts.clone() {
            if i[0] & 0xffff == OP_PHI {
                for pair in i[3..].as_chunks::<2>().0.iter() {
                    let (vid, lid) = (pair[0] as usize, pair[1] as usize);
                    if vid < id_len && lid < id_len && lbl_to_blk[lid] != NONE_U32 && id_to_idx[vid] != NONE_U32 {
                        use_off[id_to_idx[vid] as usize + 1] += 1;
                    }
                }
            } else {
                uses_of_fast(i, |id| {
                    if let Some(&idx) = id_to_idx.get(id as usize) && idx != NONE_U32 {
                        use_off[idx as usize + 1] += 1;
                    }
                });
            }
        }
    }
    for i in 0..m {
        use_off[i + 1] += use_off[i];
    }
    let total_u = use_off[m] as usize;
    if total_u >= i32::MAX as usize {
        return None;
    }
    let mut cursor = use_off[..m].to_vec();
    let (mut use_raw, mut use_blk) = (vec![0u64; total_u], vec![0u32; total_u]);
    for (b, (_, insts)) in blocks.iter().enumerate() {
        let b32 = b as u32;
        for (k, i) in insts.clone().enumerate() {
            if i[0] & 0xffff == OP_PHI {
                for pair in i[3..].as_chunks::<2>().0.iter() {
                    let (vid, lid) = (pair[0] as usize, pair[1] as usize);
                    if vid < id_len && lid < id_len {
                        let (idx, p) = (id_to_idx[vid], lbl_to_blk[lid]);
                        if idx != NONE_U32 && p != NONE_U32 {
                            let pos = cursor[idx as usize] as usize;
                            cursor[idx as usize] += 1;
                            use_raw[pos] = pack_use(p, END_U32);
                            use_blk[pos] = p | END_BIT;
                        }
                    }
                }
            } else {
                let k32 = k as u32;
                uses_of_fast(i, |id| {
                    if let Some(&idx) = id_to_idx.get(id as usize) && idx != NONE_U32 {
                        let pos = cursor[idx as usize] as usize;
                        cursor[idx as usize] += 1;
                        use_raw[pos] = pack_use(b32, k32);
                        use_blk[pos] = b32;
                    }
                });
            }
        }
    }
    Some((use_off, use_raw, use_blk))
}

fn compute_block_peaks<'a, I>(
    blocks: &[(u32, I)],
    id_to_idx: &[u32],
    val_w: &[u32],
    top: &[u32],
    end: &[u32],
    pair_blk: &[u32],
    pair_val: &[u32],
) -> Vec<u32>
where
    I: Clone + DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator,
{
    let n = blocks.len();
    let mut end_off = vec![0u32; n + 1];
    for &b in pair_blk {
        end_off[b as usize + 1] += 1;
    }
    for b in 0..n {
        end_off[b + 1] += end_off[b];
    }
    let mut end_cur = end_off[..n].to_vec();
    let mut end_vals = vec![0u32; pair_blk.len()];
    for (&b, &v) in pair_blk.iter().zip(pair_val) {
        let pos = end_cur[b as usize] as usize;
        end_vals[pos] = v;
        end_cur[b as usize] += 1;
    }
    let mut peak = vec![0u32; n];
    let mut in_set = vec![0u32; val_w.len()];
    let mut epoch = 0u32;
    for (b, (_, insts)) in blocks.iter().enumerate() {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            in_set.fill(0);
            epoch = 1;
        }
        for &vi in &end_vals[end_off[b] as usize..end_off[b + 1] as usize] {
            in_set[vi as usize] = epoch;
        }
        let mut now = end[b];
        let mut best = now;
        for i in insts.clone().rev().filter(|i| i[0] & 0xffff != OP_PHI) {
            if let Some(id) = def_of(i)
                && let Some(&vi) = id_to_idx.get(id as usize)
                && vi != NONE_U32
                && in_set[vi as usize] == epoch
            {
                in_set[vi as usize] = 0;
                now -= val_w[vi as usize];
            }
            uses_of_fast(i, |id| {
                if let Some(&vi) = id_to_idx.get(id as usize) && vi != NONE_U32 {
                    let w = val_w[vi as usize];
                    if w > 0 && in_set[vi as usize] != epoch {
                        in_set[vi as usize] = epoch;
                        now += w;
                    }
                }
            });
            best = best.max(now);
        }
        peak[b] = best.max(top[b]);
    }
    peak
}

#[cfg(test)]
#[path = "tests_hoist_gate_blood.rs"]
mod tests;
