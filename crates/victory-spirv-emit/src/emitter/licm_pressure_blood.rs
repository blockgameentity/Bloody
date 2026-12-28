//! Zero-allocation flat CSR + Blood backend for [`super::licm_pressure::block_peaks`].
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V3=0|off|false` to restore the original Rust paths.
//! Does not change any SPIR-V word (not in the translation cache key).

use std::collections::HashMap;
use std::sync::LazyLock;

use victory_blood::spirv_opt_v3::{self, LicmPeaksScratch};
use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

const NONE_U32: u32 = u32::MAX;
const MAX_DENSE_ID: usize = 8_000_000;

static ON: LazyLock<bool> = LazyLock::new(|| {
    super::switch::default_on("VICTORY_BLOOD_SPIRV_OPT_V3") && spirv_opt_v3::supported()
});

#[inline]
pub(super) fn enabled() -> bool {
    *ON
}

/// Computes exact per-block register pressure peaks via `blood/kernels/spirv_opt_v3.blood`.
/// Returns `None` if disabled or if dimensions exceed `u32` CSR limits.
pub(super) fn block_peaks(
    body: &[Instruction<'_>],
    blocks: &[(usize, usize)],
    succ: &[&[usize]],
    index: &HashMap<u32, usize>,
    cost: &[usize],
) -> Option<Vec<usize>> {
    if !enabled() {
        return None;
    }
    let nb = blocks.len();
    let nv = cost.len();
    let ni = body.len();
    if nb == 0 {
        return Some(Vec::new());
    }
    if nv == 0 {
        return Some(vec![0; nb]);
    }
    if nb >= 0x1000_0000 || nv >= i32::MAX as usize || ni >= i32::MAX as usize {
        return None;
    }

    let mut total_cost = 0u64;
    let mut var_cost = Vec::with_capacity(nv);
    for &c in cost {
        let cu = u32::try_from(c).ok()?;
        total_cost = total_cost.checked_add(u64::from(cu))?;
        var_cost.push(cu);
    }
    if total_cost >= u32::MAX as u64 {
        return None;
    }

    // Build dense id -> var_idx and label -> block tables when bound fits in `MAX_DENSE_ID`.
    let mut max_id = 0usize;
    for &(first, _) in blocks {
        if let Some(lbl_i) = first.checked_sub(1).and_then(|k| body.get(k)) {
            if let Some(&l) = lbl_i.operands().first() {
                max_id = max_id.max(l as usize);
            }
        }
    }
    for &id in index.keys() {
        max_id = max_id.max(id as usize);
    }
    if max_id >= MAX_DENSE_ID {
        return None;
    }
    let id_len = max_id + 1;
    let mut lbl_to_blk = vec![NONE_U32; id_len];
    for (b, &(first, _)) in blocks.iter().enumerate() {
        if let Some(lbl_i) = first.checked_sub(1).and_then(|k| body.get(k)) {
            if let Some(&l) = lbl_i.operands().first() {
                lbl_to_blk[l as usize] = b as u32;
            }
        }
    }
    let mut id_to_idx = vec![NONE_U32; id_len];
    for (&id, &vi) in index {
        id_to_idx[id as usize] = vi as u32;
    }

    // Build succ and pred CSR.
    let mut succ_off = Vec::with_capacity(nb + 1);
    let mut pred_cnt = vec![0u32; nb];
    let mut total_succ = 0usize;
    for s in succ {
        succ_off.push(total_succ as u32);
        total_succ += s.len();
        for &t in *s {
            if t >= nb {
                return None;
            }
            pred_cnt[t] += 1;
        }
    }
    if total_succ >= i32::MAX as usize {
        return None;
    }
    succ_off.push(total_succ as u32);
    let mut succ_dst = Vec::with_capacity(total_succ);
    let mut pred_off = vec![0u32; nb + 1];
    for i in 0..nb {
        pred_off[i + 1] = pred_off[i] + pred_cnt[i];
    }
    let mut pred_cur = pred_off[..nb].to_vec();
    let mut pred_dst = vec![0u32; total_succ];
    for (b, s) in succ.iter().enumerate() {
        for &t in *s {
            succ_dst.push(t as u32);
            let pos = pred_cur[t] as usize;
            pred_cur[t] += 1;
            pred_dst[pos] = b as u32;
        }
    }

    // Build flat instruction CSR (`def_val`, `use_off`/`use_val`, `is_phi`) and sparse `phi_pairs`.
    let mut blk_first = Vec::with_capacity(nb);
    let mut blk_end = Vec::with_capacity(nb);
    for &(f, e) in blocks {
        blk_first.push(f as u32);
        blk_end.push(e as u32);
    }

    let mut def_val = vec![NONE_U32; ni];
    let mut is_phi = vec![0u8; ni];
    let mut use_off = Vec::with_capacity(ni + 1);
    let mut use_val = Vec::with_capacity(ni);
    let mut phi_pairs: Vec<(u32, u32)> = Vec::new();
    let lookup = |id: u32| -> u32 {
        id_to_idx.get(id as usize).copied().unwrap_or(NONE_U32)
    };
    let lookup_lbl = |id: u32| -> u32 {
        lbl_to_blk.get(id as usize).copied().unwrap_or(NONE_U32)
    };
    let op_phi = Op::Phi as u32;
    let op_store = Op::Store as u32;
    let op_variable = Op::Variable as u32;
    let op_label = Op::Label as u32;

    for (k, i) in body.iter().enumerate() {
        use_off.push(use_val.len() as u32);
        let o = i.operands();
        if i.op == op_phi {
            is_phi[k] = 1;
            if let Some(&r) = o.get(1) {
                def_val[k] = lookup(r);
            }
            for pair in o[2..].chunks_exact(2) {
                let v = lookup(pair[0]);
                let p = lookup_lbl(pair[1]);
                if v != NONE_U32 && p != NONE_U32 {
                    phi_pairs.push((p, v));
                }
            }
        } else if i.op == op_store {
            if let Some(&ptr) = o.first() {
                let dv = lookup(ptr);
                if dv != NONE_U32 {
                    def_val[k] = dv;
                    if let Some(&src) = o.get(1) {
                        let uv = lookup(src);
                        if uv != NONE_U32 {
                            use_val.push(uv);
                        }
                    }
                }
            }
        } else if i.op != op_variable && i.op != op_label {
            let result = super::licm::has_result(i);
            if result {
                def_val[k] = lookup(o[1]);
            }
            let mut read = |id: u32| {
                let uv = lookup(id);
                if uv != NONE_U32 {
                    use_val.push(uv);
                }
            };
            if !super::compute_opt::visit_value_uses(i.op as u16, o, &mut read) {
                for &w in o.iter().skip(if result { 2 } else { 0 }) {
                    read(w);
                }
            }
        }
    }
    if use_val.len() >= i32::MAX as usize {
        return None;
    }
    use_off.push(use_val.len() as u32);
    drop(lbl_to_blk);
    drop(id_to_idx);

    let (var_blk_off, evt_blk, evt_flags) = build_events(
        nb, nv, &blk_first, &blk_end, &def_val, &use_off, &use_val, &phi_pairs,
    )?;

    let mut scratch = LicmPeaksScratch::default();
    let mut peak_u32 = vec![0u32; nb];
    if !spirv_opt_v3::licm_block_peaks(
        &succ_off, &succ_dst, &pred_off, &pred_dst,
        &var_blk_off, &evt_blk, &evt_flags, &var_cost,
        &blk_first, &blk_end, &def_val, &use_off, &use_val, &is_phi,
        &mut scratch, &mut peak_u32,
    ) {
        return None;
    }
    Some(peak_u32.into_iter().map(|p| p as usize).collect())
}

#[allow(clippy::too_many_arguments)]
fn build_events(
    nb: usize,
    nv: usize,
    blk_first: &[u32],
    blk_end: &[u32],
    def_val: &[u32],
    use_off: &[u32],
    use_val: &[u32],
    phi_pairs: &[(u32, u32)],
) -> Option<(Vec<u32>, Vec<u32>, Vec<u8>)> {
    let mut phi_cnt = vec![0u32; nb];
    for &(b, _) in phi_pairs {
        phi_cnt[b as usize] += 1;
    }
    let mut phi_off = vec![0u32; nb + 1];
    for i in 0..nb {
        phi_off[i + 1] = phi_off[i] + phi_cnt[i];
    }
    let mut phi_cur = phi_off[..nb].to_vec();
    let mut phi_vals = vec![0u32; phi_pairs.len()];
    for &(b, v) in phi_pairs {
        let pos = phi_cur[b as usize] as usize;
        phi_cur[b as usize] += 1;
        phi_vals[pos] = v;
    }

    let mut tag = vec![0u32; nv];
    let mut state = vec![0u8; nv];
    let mut touched: Vec<u32> = Vec::with_capacity(64);
    let mut epoch = 0u32;
    let mut cnt = vec![0u32; nv];
    let cap = use_val.len() + nv;
    let mut flat_var: Vec<u32> = Vec::with_capacity(cap);
    let mut flat_blk: Vec<u32> = Vec::with_capacity(cap);
    let mut flat_fl: Vec<u8> = Vec::with_capacity(cap);

    for b in 0..nb {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            tag.fill(0);
            epoch = 1;
        }
        touched.clear();
        for &v in &phi_vals[phi_off[b] as usize..phi_off[b + 1] as usize] {
            let vi = v as usize;
            if tag[vi] != epoch {
                tag[vi] = epoch;
                state[vi] = 0;
                touched.push(v);
            }
            state[vi] |= 4;
        }
        let first = blk_first[b] as usize;
        let mut k = blk_end[b] as usize;
        while k > first {
            k -= 1;
            let d = def_val[k];
            if d != NONE_U32 {
                let di = d as usize;
                if tag[di] != epoch {
                    tag[di] = epoch;
                    state[di] = 0;
                    touched.push(d);
                }
                state[di] = (state[di] & !2) | 8;
            }
            for &u in &use_val[use_off[k] as usize..use_off[k + 1] as usize] {
                let ui = u as usize;
                if tag[ui] != epoch {
                    tag[ui] = epoch;
                    state[ui] = 0;
                    touched.push(u);
                }
                state[ui] |= 2;
            }
        }
        for &v in &touched {
            let s = state[v as usize];
            let phi_bit = s & 4;
            let gen_bit = s & 2;
            let kill_bit = if gen_bit == 0 && (s & 8) != 0 { 1 } else { 0 };
            let fl = kill_bit | gen_bit | phi_bit;
            if fl != 0 {
                cnt[v as usize] += 1;
                flat_var.push(v);
                flat_blk.push(b as u32);
                flat_fl.push(fl);
            }
        }
    }

    let total = flat_var.len();
    if total >= i32::MAX as usize {
        return None;
    }
    let mut var_blk_off = vec![0u32; nv + 1];
    for v in 0..nv {
        var_blk_off[v + 1] = var_blk_off[v] + cnt[v];
    }
    let mut cur = var_blk_off[..nv].to_vec();
    let mut evt_blk = vec![0u32; total];
    let mut evt_flags = vec![0u8; total];
    for i in 0..total {
        let v = flat_var[i] as usize;
        let pos = cur[v] as usize;
        cur[v] += 1;
        evt_blk[pos] = flat_blk[i];
        evt_flags[pos] = flat_fl[i];
    }
    Some((var_blk_off, evt_blk, evt_flags))
}
