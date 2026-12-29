//! `lane_exact` wave64-on-wave32 `readfirstlane` pattern matcher and reconvergent
//! spine verifier for [`super::barrier`].

use victory_spirv::det::HashMap;
use victory_spirv::enums::StorageClass;

use super::super::ir::{
    Cfg, FnIr, GLSL_FIND_ILSB, ModMeta, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND,
    OP_COMPOSITE_EXTRACT, OP_CONTROL_BARRIER, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED,
    OP_DEMOTE_TO_HELPER, OP_EXT_INST, OP_GROUP_BALLOT, OP_GROUP_SHUFFLE, OP_IADD, OP_IEQUAL,
    OP_IMAGE_WRITE, OP_IN_BOUNDS_AC, OP_INOT_EQ, OP_KILL, OP_LOAD, OP_LOOP_MERGE,
    OP_MEMORY_BARRIER, OP_RETURN, OP_RETURN_VALUE, OP_SELECT, OP_STORE,
    OP_TERMINATE_INVOCATION, OP_UNREACHABLE, is_atomic_op, succ_labels,
};
use super::super::super::guard_spv::{OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE};

const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
pub(super) const BANK_SLOTS: u32 = 32;

/// Recognized `lane_exact` wave64-on-wave32 `readfirstlane` exchange.
pub(super) struct RflExchange {
    pub(super) bi: usize,
    pub(super) store_ii: usize,
    pub(super) barrier_ii: usize,
    pub(super) wg_var: u32,
    pub(super) wg_ptr_ty: u32,
    pub(super) store_ptr: u32,
    pub(super) u32_ty: u32,
    pub(super) bank_base: u32,
    pub(super) tid: u32,
    pub(super) lane_in_32: u32,
    pub(super) pred: u32,
    pub(super) b0: u32,
    pub(super) nz: u32,
    pub(super) lsb: u32,
    pub(super) lane: u32,
    pub(super) packed: Vec<(u32, u32)>,
    pub(super) w0_load_ii: usize,
    pub(super) w0_id: u32,
    pub(super) w0_nz_id: u32,
    pub(super) win_id: u32,
    pub(super) loads: Vec<(u32, usize, u32)>,
}

fn is_wg_array_ge_128(meta: &ModMeta, var: u32) -> bool {
    if meta.var_storage.get(&var) != Some(&(StorageClass::Workgroup as u32)) {
        return false;
    }
    let Some(&pty) = meta.var_ptr_ty.get(&var) else { return false };
    let Some(&aty) = meta.ptr_elem_ty.get(&pty) else { return false };
    meta.array_len.get(&aty).is_some_and(|&len| len >= 128)
}

fn match_add_pair(defs: &HashMap<u32, Vec<u32>>, id: u32) -> Option<(u32, u32)> {
    let iw = defs.get(&id)?;
    if (iw[0] & 0xffff) == OP_IADD && iw.len() == 5 {
        Some((iw[3], iw[4]))
    } else {
        None
    }
}

fn match_wg_ac(defs: &HashMap<u32, Vec<u32>>, ptr: u32) -> Option<(u32, u32, u32)> {
    let iw = defs.get(&ptr)?;
    let op = iw[0] & 0xffff;
    if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC) && iw.len() == 5 {
        Some((iw[1], iw[3], iw[4]))
    } else {
        None
    }
}

fn const_u32(meta: &ModMeta, id: u32) -> Option<u32> {
    meta.const_int
        .get(&id)
        .and_then(|&(ty, v)| (meta.int_width.get(&ty) == Some(&32)).then_some(v as u32))
}

pub(super) fn match_exchange(
    bi: usize,
    barrier_ii: usize,
    fn_ir: &FnIr,
    defs: &HashMap<u32, Vec<u32>>,
    meta: &ModMeta,
) -> Option<RflExchange> {
    let b = &fn_ir.blocks[bi];
    let bar = &b.insts[barrier_ii];
    if (bar[0] & 0xffff) != OP_CONTROL_BARRIER || bar.len() != 4 {
        return None;
    }
    if const_u32(meta, bar[1]) != Some(SCOPE_WORKGROUP)
        || const_u32(meta, bar[2]) != Some(SCOPE_WORKGROUP)
    {
        return None;
    }
    let mut store_ii = None;
    for ii in (0..barrier_ii).rev() {
        let iw = &b.insts[ii];
        let op = iw[0] & 0xffff;
        if op == OP_STORE && iw.len() >= 3 {
            if let Some((_, wg_var, _)) = match_wg_ac(defs, iw[1])
                && is_wg_array_ge_128(meta, wg_var)
            {
                store_ii = Some(ii);
                break;
            }
            if meta.var_storage.get(&iw[1]) == Some(&(StorageClass::Function as u32)) {
                continue;
            }
            return None;
        }
        if matches!(op, OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_LOAD) {
            return None;
        }
    }
    let store_ii = store_ii?;
    let st = &b.insts[store_ii];
    let (wg_ptr_ty, wg_var, store_idx) = match_wg_ac(defs, st[1])?;
    let pack_root = st[2];

    let is_tid = |id: u32| {
        defs.get(&id)
            .and_then(|d| d.get(3).copied())
            .is_some_and(|v| meta.local_inv_idx_vars.contains(&v))
    };
    let (bank_base, tid) = if let Some((a, c)) = match_add_pair(defs, store_idx) {
        if is_tid(c) {
            (a, c)
        } else if is_tid(a) {
            (c, a)
        } else {
            return None;
        }
    } else if is_tid(store_idx) {
        (0, store_idx)
    } else {
        return None;
    };

    let mut cur = pack_root;
    let mut packed: Vec<(u32, u32)> = Vec::new();
    let mut lane_in_32 = 0u32;
    let mut u32_ty = 0u32;
    while let Some(iw) = defs.get(&cur) {
        if (iw[0] & 0xffff) != OP_SELECT || iw.len() != 6 {
            break;
        }
        let cond_iw = defs.get(&iw[3])?;
        if (cond_iw[0] & 0xffff) != OP_IEQUAL || cond_iw.len() != 5 {
            break;
        }
        let (l, r) = (cond_iw[3], cond_iw[4]);
        let (lid, slot) = if let Some(s) = const_u32(meta, r) {
            (l, s)
        } else if let Some(s) = const_u32(meta, l) {
            (r, s)
        } else {
            break;
        };
        if slot == 0 || slot >= BANK_SLOTS {
            return None;
        }
        if lane_in_32 == 0 {
            let liw = defs.get(&lid)?;
            if (liw[0] & 0xffff) != OP_BITWISE_AND || liw.len() != 5 {
                return None;
            }
            let ok = (liw[3] == tid && const_u32(meta, liw[4]) == Some(31))
                || (liw[4] == tid && const_u32(meta, liw[3]) == Some(31));
            if !ok {
                return None;
            }
            lane_in_32 = lid;
            u32_ty = iw[1];
        } else if lid != lane_in_32 {
            return None;
        }
        if packed.iter().any(|&(s, _)| s == slot) {
            return None;
        }
        packed.push((slot, iw[4]));
        cur = iw[5];
    }
    if packed.is_empty() {
        return None;
    }
    packed.reverse();
    let b0 = cur;
    let b0_iw = defs.get(&b0)?;
    if (b0_iw[0] & 0xffff) != OP_COMPOSITE_EXTRACT || b0_iw.len() != 5 || b0_iw[4] != 0 {
        return None;
    }
    let bal_iw = defs.get(&b0_iw[3])?;
    if (bal_iw[0] & 0xffff) != OP_GROUP_BALLOT || bal_iw.len() != 5 {
        return None;
    }
    if const_u32(meta, bal_iw[3]) != Some(SCOPE_SUBGROUP) {
        return None;
    }
    let pred = bal_iw[4];

    let (mut nz, mut lsb, mut lane) = (0u32, 0u32, 0u32);
    for &(_, bits_id) in &packed {
        let mut s_id = bits_id;
        if let Some(bc) = defs.get(&s_id)
            && (bc[0] & 0xffff) == OP_BITCAST
            && bc.len() == 4
        {
            s_id = bc[3];
        }
        let sh = defs.get(&s_id)?;
        if (sh[0] & 0xffff) != OP_GROUP_SHUFFLE
            || sh.len() != 6
            || const_u32(meta, sh[3]) != Some(SCOPE_SUBGROUP)
        {
            return None;
        }
        let l_id = sh[5];
        if lane == 0 {
            let liw = defs.get(&l_id)?;
            if (liw[0] & 0xffff) != OP_SELECT || liw.len() != 6 {
                return None;
            }
            let nziw = defs.get(&liw[3])?;
            let nz_ok = (nziw[0] & 0xffff) == OP_INOT_EQ
                && nziw.len() == 5
                && ((nziw[3] == b0 && const_u32(meta, nziw[4]) == Some(0))
                    || (nziw[4] == b0 && const_u32(meta, nziw[3]) == Some(0)));
            let lsbiw = defs.get(&liw[4])?;
            if !nz_ok
                || (lsbiw[0] & 0xffff) != OP_EXT_INST
                || lsbiw.len() != 6
                || lsbiw[3] != meta.glsl_id
                || lsbiw[4] != GLSL_FIND_ILSB
                || lsbiw[5] != b0
                || const_u32(meta, liw[5]) != Some(0)
            {
                return None;
            }
            nz = liw[3];
            lsb = liw[4];
            lane = l_id;
        } else if l_id != lane {
            return None;
        }
    }

    let (mut w0_load_ii, mut w0_id, mut w0_nz_id, mut win_id) = (0, 0, 0, 0);
    let mut loads: Vec<(u32, usize, u32)> = Vec::new();
    for (ii, iw) in b.insts.iter().enumerate().skip(barrier_ii + 1) {
        let op = iw[0] & 0xffff;
        if matches!(op, OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_STORE) {
            break;
        }
        if op == OP_LOAD && iw.len() >= 4 {
            let Some((_, wgv, idx)) = match_wg_ac(defs, iw[3]) else { continue };
            if wgv != wg_var {
                continue;
            }
            if w0_id == 0 {
                let is_b0 = idx == bank_base
                    || match_add_pair(defs, idx)
                        .is_some_and(|(a, c)| a == bank_base || c == bank_base);
                if is_b0 {
                    w0_load_ii = ii;
                    w0_id = iw[2];
                }
            } else {
                let off = if let Some((a, c)) = match_add_pair(defs, idx) {
                    if a == bank_base {
                        c
                    } else if c == bank_base {
                        a
                    } else {
                        continue;
                    }
                } else if bank_base == 0 {
                    idx
                } else {
                    continue;
                };
                let Some((a, c)) = match_add_pair(defs, off) else { continue };
                let (w, slot) = if let Some(s) = const_u32(meta, c) {
                    (a, s)
                } else if let Some(s) = const_u32(meta, a) {
                    (c, s)
                } else {
                    continue;
                };
                if slot == 0 || slot >= BANK_SLOTS {
                    continue;
                }
                if win_id == 0 {
                    let wi = defs.get(&w)?;
                    if (wi[0] & 0xffff) != OP_SELECT || wi.len() != 6 {
                        continue;
                    }
                    let nz_i = defs.get(&wi[3])?;
                    let ok = (nz_i[0] & 0xffff) == OP_INOT_EQ
                        && nz_i.len() == 5
                        && ((nz_i[3] == w0_id && const_u32(meta, nz_i[4]) == Some(0))
                            || (nz_i[4] == w0_id && const_u32(meta, nz_i[3]) == Some(0)));
                    if !ok {
                        continue;
                    }
                    w0_nz_id = wi[3];
                    win_id = w;
                } else if w != win_id {
                    continue;
                }
                loads.push((slot, ii, iw[2]));
            }
        }
    }
    if w0_id == 0 || win_id == 0 || loads.is_empty() {
        return None;
    }
    Some(RflExchange {
        bi, store_ii, barrier_ii, wg_var, wg_ptr_ty, store_ptr: st[1], u32_ty, bank_base, tid,
        lane_in_32, pred, b0, nz, lsb, lane, packed, w0_load_ii, w0_id, w0_nz_id, win_id, loads,
    })
}

fn inst_is_region_safe(iw: &[u32], meta: &ModMeta, wg_var: u32, allow_ac_id: u32) -> bool {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    match op {
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_LOOP_MERGE | OP_KILL | OP_RETURN
        | OP_RETURN_VALUE | OP_UNREACHABLE | OP_TERMINATE_INVOCATION | OP_DEMOTE_TO_HELPER
        | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE => false,
        x if is_atomic_op(x) => false,
        OP_STORE if !o.is_empty() => {
            meta.var_storage.get(&o[0]) == Some(&(StorageClass::Function as u32))
        }
        OP_LOAD if o.len() >= 3 => {
            meta.var_storage.get(&o[2]) != Some(&(StorageClass::Workgroup as u32))
        }
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC if o.len() >= 3 => {
            o[2] != wg_var || (allow_ac_id != 0 && o[1] == allow_ac_id)
        }
        _ => true,
    }
}

pub(super) fn spine_safe(
    fn_ir: &FnIr,
    cfg: &Cfg,
    meta: &ModMeta,
    e1: &RflExchange,
    e2: &RflExchange,
) -> Option<Vec<(usize, usize, usize)>> {
    let label_to_idx: HashMap<u32, usize> =
        fn_ir.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let wg_var = e1.wg_var;
    let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
    let last_ld_ii = e1.loads.iter().map(|l| l.1).max().unwrap_or(e1.w0_load_ii);
    if e1.bi == e2.bi {
        if last_ld_ii >= e2.store_ii {
            return None;
        }
        for iw in &fn_ir.blocks[e1.bi].insts[last_ld_ii + 1..e2.store_ii] {
            if !inst_is_region_safe(iw, meta, wg_var, e2.store_ptr) {
                return None;
            }
        }
        ranges.push((e1.bi, last_ld_ii + 1, e2.store_ii));
        return Some(ranges);
    }
    let b1 = &fn_ir.blocks[e1.bi];
    for iw in b1.insts.iter().skip(last_ld_ii + 1) {
        if !inst_is_region_safe(iw, meta, wg_var, 0) {
            return None;
        }
    }
    ranges.push((e1.bi, last_ld_ii + 1, b1.insts.len()));

    let mut cur = e1.bi;
    for _ in 0..8 {
        let term = fn_ir.blocks[cur].insts.last()?;
        let top = term[0] & 0xffff;
        if top == OP_BRANCH {
            let nxt = *label_to_idx.get(&term[1])?;
            if nxt == e2.bi {
                for iw in fn_ir.blocks[e2.bi].insts.iter().take(e2.store_ii) {
                    if !inst_is_region_safe(iw, meta, wg_var, e2.store_ptr) {
                        return None;
                    }
                }
                ranges.push((e2.bi, 0, e2.store_ii));
                return Some(ranges);
            }
            if cfg.preds[nxt].len() != 1
                || !fn_ir.blocks[nxt].insts.iter().all(|iw| inst_is_region_safe(iw, meta, wg_var, 0))
            {
                return None;
            }
            ranges.push((nxt, 0, fn_ir.blocks[nxt].insts.len()));
            cur = nxt;
        } else if top == OP_BRANCH_CONDITIONAL {
            let merge_lbl = fn_ir.blocks[cur]
                .insts
                .iter()
                .rev()
                .find(|iw| (iw[0] & 0xffff) == OP_SELECTION_MERGE)
                .map(|iw| iw[1])?;
            let merge_bi = *label_to_idx.get(&merge_lbl)?;
            for lbl in succ_labels(term) {
                let arm_bi = *label_to_idx.get(&lbl)?;
                if arm_bi == merge_bi {
                    continue;
                }
                let arm_term = fn_ir.blocks[arm_bi].insts.last()?;
                if (arm_term[0] & 0xffff) != OP_BRANCH
                    || arm_term[1] != merge_lbl
                    || !fn_ir.blocks[arm_bi]
                        .insts
                        .iter()
                        .all(|iw| inst_is_region_safe(iw, meta, wg_var, 0))
                {
                    return None;
                }
                ranges.push((arm_bi, 0, fn_ir.blocks[arm_bi].insts.len()));
            }
            if merge_bi == e2.bi {
                for iw in fn_ir.blocks[e2.bi].insts.iter().take(e2.store_ii) {
                    if !inst_is_region_safe(iw, meta, wg_var, e2.store_ptr) {
                        return None;
                    }
                }
                ranges.push((e2.bi, 0, e2.store_ii));
                return Some(ranges);
            }
            if !fn_ir.blocks[merge_bi]
                .insts
                .iter()
                .all(|iw| inst_is_region_safe(iw, meta, wg_var, 0))
            {
                return None;
            }
            ranges.push((merge_bi, 0, fn_ir.blocks[merge_bi].insts.len()));
            cur = merge_bi;
        } else {
            return None;
        }
    }
    None
}
