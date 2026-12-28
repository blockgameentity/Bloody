//! Reusable flat register-pressure gate for [`super::lca_load_hoist_blood`].
//! Backed by Blood `v4_gate_build_uses`, `live_gate_init`, `v4_gate_peaks`, and `live_gate_admit`.

use victory_blood::spirv_opt::{self, GateScratch};
use victory_blood::spirv_opt_v4;

pub(super) const NONE_U32: u32 = u32::MAX;
const END_U32: u32 = u32::MAX;
const END_BIT: u32 = 0x8000_0000;

#[inline]
fn pack_use(blk: u32, pos: u32) -> u64 {
    ((blk as u64) << 32) | (pos as u64)
}

#[inline]
fn use_blk_word(u: u64) -> u32 {
    let blk = (u >> 32) as u32;
    if u as u32 == END_U32 { blk | END_BIT } else { blk }
}

pub(super) struct FlatGate {
    pred_off: Vec<u32>,
    pred_dst: Vec<u32>,
    pub(super) val_def: Vec<u32>,
    val_w: Vec<u32>,
    use_off: Vec<u32>,
    cursor: Vec<u32>,
    use_raw: Vec<u64>,
    use_blk: Vec<u32>,
    override_idx: Vec<u32>,
    overrides: Vec<Vec<u64>>,
    top: Vec<u32>,
    end: Vec<u32>,
    peak: Vec<u32>,
    pair_blk: Vec<u32>,
    pair_val: Vec<u32>,
    end_off: Vec<u32>,
    end_cur: Vec<u32>,
    end_vals: Vec<u32>,
    in_set: Vec<u32>,
    pub(super) cap: u32,
    pct: i64,
    scratch: GateScratch,
    ops_buf: Vec<u32>,
    use_blk_buf: Vec<u32>,
    gone_buf: Vec<u64>,
    moved_buf: Vec<(usize, Vec<u64>)>,
    merged_buf: Vec<u64>,
    dedup_buf: Vec<usize>,
}

impl FlatGate {
    pub(super) fn new(
        pred_off: Vec<u32>,
        pred_dst: Vec<u32>,
        nb: usize,
        m: usize,
        val_def: Vec<u32>,
        val_w: Vec<u32>,
        pct: i64,
    ) -> Self {
        let pair_cap = (nb * 16 + 1024).min(4 * 1024 * 1024);
        Self {
            pred_off,
            pred_dst,
            val_def,
            val_w,
            use_off: vec![0u32; m + 1],
            cursor: vec![0u32; m],
            use_raw: Vec::new(),
            use_blk: Vec::new(),
            override_idx: vec![NONE_U32; m],
            overrides: Vec::with_capacity(64),
            top: vec![0u32; nb],
            end: vec![0u32; nb],
            peak: vec![0u32; nb],
            pair_blk: vec![0u32; pair_cap],
            pair_val: vec![0u32; pair_cap],
            end_off: vec![0u32; nb + 1],
            end_cur: vec![0u32; nb],
            end_vals: vec![0u32; pair_cap],
            in_set: vec![0u32; m],
            cap: 0,
            pct,
            scratch: GateScratch::default(),
            ops_buf: Vec::with_capacity(64),
            use_blk_buf: Vec::with_capacity(256),
            gone_buf: Vec::with_capacity(16),
            moved_buf: Vec::with_capacity(8),
            merged_buf: Vec::with_capacity(32),
            dedup_buf: Vec::with_capacity(8),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rebuild(
        &mut self,
        ni: usize,
        nb: usize,
        blk_inst_off: &[u32],
        blk_insts: &[u32],
        inst_alive: &[u8],
        inst_blk: &[u32],
        inst_pos: &[u32],
        inst_is_phi: &[u8],
        inst_def_val: &[u32],
        inst_use_off: &[u32],
        inst_use_val: &[u32],
        inst_use_phi_blk: &[u32],
        fixed_cap: Option<u32>,
    ) -> bool {
        let m = self.val_w.len();
        let u_cap = inst_use_val.len();
        if self.use_raw.len() < u_cap {
            self.use_raw.resize(u_cap, 0);
        }
        if self.use_blk.len() < u_cap {
            self.use_blk.resize(u_cap, 0);
        }
        let Some(_total_u) = spirv_opt_v4::gate_build_uses(
            ni, m, inst_alive, inst_blk, inst_pos, inst_use_off, inst_use_val, inst_use_phi_blk,
            &mut self.use_off, &mut self.cursor, &mut self.use_raw, &mut self.use_blk,
        ) else {
            return false;
        };
        let mut pair_n = 0usize;
        for attempt in 0..2 {
            self.top.fill(0);
            self.end.fill(0);
            let Some(pn) = spirv_opt::live_gate_init(
                &self.pred_off, &self.pred_dst, &self.val_def, &self.val_w,
                &self.use_off, &self.use_blk,
                &mut self.scratch, &mut self.top, &mut self.end,
                &mut self.pair_blk, &mut self.pair_val,
            ) else {
                return false;
            };
            pair_n = pn;
            if pair_n <= self.pair_blk.len() {
                break;
            }
            if attempt == 1 {
                return false;
            }
            self.pair_blk.resize(pair_n, 0);
            self.pair_val.resize(pair_n, 0);
            if self.end_vals.len() < pair_n {
                self.end_vals.resize(pair_n, 0);
            }
        }
        if !spirv_opt_v4::gate_peaks(
            nb, m, pair_n, blk_inst_off, blk_insts, inst_is_phi, inst_def_val,
            inst_use_off, inst_use_val, &self.val_w, &self.top, &self.end,
            &self.pair_blk[..pair_n], &self.pair_val[..pair_n],
            &mut self.end_off, &mut self.end_cur, &mut self.end_vals, &mut self.in_set,
            &mut self.peak,
        ) {
            return false;
        }
        self.override_idx.fill(NONE_U32);
        self.overrides.clear();
        self.cap = fixed_cap.unwrap_or_else(|| self.peak.iter().copied().max().unwrap_or(0));
        true
    }

    #[inline]
    fn uses_slice<'a>(
        ov_idx: &[u32],
        ovs: &'a [Vec<u64>],
        off: &[u32],
        raw: &'a [u64],
        vi: usize,
    ) -> &'a [u64] {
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

    pub(super) fn admit(
        &mut self,
        id_to_idx: &[u32],
        home: usize,
        keep: Option<u32>,
        list: &[(usize, usize, u32)],
        args: &[u32],
    ) -> bool {
        let idx_of = |id: u32| -> Option<usize> {
            let v = *id_to_idx.get(id as usize)?;
            (v != NONE_U32).then_some(v as usize)
        };
        let canon = keep.unwrap_or(list[0].2);
        let canon_idx = idx_of(canon);
        let w = canon_idx.map_or(0, |ci| self.val_w[ci] as i32);

        self.ops_buf.clear();
        self.use_blk_buf.clear();
        self.merged_buf.clear();
        for &(_, _, id) in list {
            if let Some(vi) = idx_of(id) {
                self.merged_buf.extend_from_slice(Self::uses_slice(
                    &self.override_idx, &self.overrides, &self.use_off, &self.use_raw, vi,
                ));
            }
        }
        if w != 0 {
            let us = self.use_blk_buf.len() as u32;
            self.use_blk_buf.extend(self.merged_buf.iter().map(|&p| use_blk_word(p)));
            self.ops_buf.extend_from_slice(&[home as u32, us, self.use_blk_buf.len() as u32, w as u32]);
            let neg_w = (-w) as u32;
            for &(b, _, id) in list {
                let us = self.use_blk_buf.len() as u32;
                if let Some(vi) = idx_of(id) {
                    for &p in Self::uses_slice(
                        &self.override_idx, &self.overrides, &self.use_off, &self.use_raw, vi,
                    ) {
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
            let Some(ai) = idx_of(a) else { continue };
            if self.dedup_buf.contains(&ai) {
                continue;
            }
            self.dedup_buf.push(ai);
            let aw = self.val_w[ai] as i32;
            let d = self.val_def[ai];
            let old = Self::uses_slice(
                &self.override_idx, &self.overrides, &self.use_off, &self.use_raw, ai,
            );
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
            if let Some(vi) = idx_of(id) {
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
