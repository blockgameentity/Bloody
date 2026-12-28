//! Pure instruction classification and dominance-safe sinking (no cloning) for `reg_sink_compute`.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::guard_spv::{OP_EXT_INST, OP_EXT_INST_IMPORT};
use super::hoist_gate::Widths;
use super::reg_sink_compute::Meta;
use super::reg_sink_compute_live::{
    FnIr, OP_PHI, OP_VARIABLE, def_of, first_non_phi_at, for_each_use, merge_insert_at, uses_vec,
};

/// Minimum block peak (in dwords) below which we never sink or rematerialize.
pub(super) const HIGH_PRESSURE: u32 = 96;

/// Cost tier of a pure SSA instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Tier {
    /// Folds into addressing mode, predicate negation, or zero instructions on GPU hardware.
    /// Safe to clone even into a deeper loop nest.
    ZeroCost = 0,
    /// Cheap 1-cycle integer, bitwise, compare, logic, select, extract, construct, or minmax/abs op.
    CheapAlu = 1,
    /// Floating-point multiply/add/sub/fma/convert or integer multiply. Never cloned into a deeper loop nest.
    HeavyPure = 2,
}

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct SinkStats {
    pub(super) sunk: usize,
    pub(super) remat: usize,
    pub(super) clones: usize,
}

fn is_cheap_glsl(inst_num: u32) -> Option<Tier> {
    match inst_num {
        4 | 37..=45 | 73 | 74 | 79 | 80 => Some(Tier::CheapAlu), // FAbs, Min/Max/Clamp, FindILsb/FindUMsb, NMin, NMax
        50 => Some(Tier::HeavyPure),                             // Fma
        _ => None,
    }
}

/// Classifies `inst` as a pure, rematerializable expression with its [`Tier`], or `None` if ineligible.
pub(super) fn classify_pure(inst: &[u32], meta: &Meta) -> Option<Tier> {
    let op = inst[0] & 0xffff;
    let id = def_of(inst)?;
    if meta.other_decorated.contains(&id) {
        return None;
    }
    let w = meta.widths.type_width(inst[1]);
    let has_const = |start: usize| inst[start..].iter().any(|a| meta.const_ids.contains(a));
    match op {
        x if x == Op::Bitcast as u32
            || x == Op::CopyObject as u32
            || x == Op::ConvertUToPtr as u32
            || x == Op::LogicalNot as u32
            || x == Op::CompositeExtract as u32 =>
        {
            Some(Tier::ZeroCost)
        }
        x if x == Op::IAdd as u32
            || x == Op::ISub as u32
            || x == Op::BitwiseAnd as u32
            || x == Op::BitwiseOr as u32
            || x == Op::BitwiseXor as u32
            || x == Op::ShiftLeftLogical as u32
            || x == Op::ShiftRightLogical as u32
            || x == Op::ShiftRightArithmetic as u32
            || x == Op::Not as u32
            || x == Op::UConvert as u32
            || x == Op::SConvert as u32 =>
        {
            if has_const(3) { Some(Tier::ZeroCost) } else { Some(Tier::CheapAlu) }
        }
        x if x == Op::SNegate as u32
            || x == Op::FNegate as u32
            || x == Op::BitFieldUExtract as u32
            || x == Op::BitFieldSExtract as u32
            || x == Op::LogicalAnd as u32
            || x == Op::LogicalOr as u32
            || x == Op::IEqual as u32
            || x == Op::INotEqual as u32
            || x == Op::UGreaterThan as u32
            || x == Op::UGreaterThanEqual as u32
            || x == Op::ULessThan as u32
            || x == Op::ULessThanEqual as u32
            || x == Op::SGreaterThan as u32
            || x == Op::SGreaterThanEqual as u32
            || x == Op::SLessThan as u32
            || x == Op::SLessThanEqual as u32
            || x == Op::FOrdLessThan as u32
            || x == Op::FOrdGreaterThan as u32
            || x == Op::FOrdLessThanEqual as u32
            || x == Op::FOrdGreaterThanEqual as u32
            || x == Op::FOrdEqual as u32
            || x == Op::FOrdNotEqual as u32
            || x == Op::FUnordLessThan as u32
            || x == Op::FUnordEqual as u32
            || x == Op::FUnordNotEqual as u32 =>
        {
            Some(Tier::CheapAlu)
        }
        x if x == Op::Select as u32 => (w <= 2).then_some(Tier::CheapAlu),
        x if x == Op::CompositeConstruct as u32 => (w <= 4).then_some(Tier::CheapAlu),
        x if x == Op::FSub as u32 && inst.len() == 5 && meta.fzero_ids.contains(&inst[3]) => {
            Some(Tier::ZeroCost)
        }
        x if x == Op::FAdd as u32
            || x == Op::FSub as u32
            || x == Op::FMul as u32
            || x == Op::IMul as u32
            || x == Op::ConvertUToF as u32
            || x == Op::ConvertSToF as u32
            || x == Op::ConvertFToU as u32
            || x == Op::ConvertFToS as u32 =>
        {
            Some(Tier::HeavyPure)
        }
        OP_EXT_INST if inst.len() >= 5 && inst[3] == meta.glsl_id => is_cheap_glsl(inst[4]),
        _ => None,
    }
}

/// Whether `fi` performs no non-`Function` writes, atomics, barriers, or calls, so non-volatile
/// `OpLoad` instructions from global memory are pure/invariant across the whole function.
pub(super) fn is_read_only_fn(fi: &FnIr, meta: &Meta) -> bool {
    let mut fn_ptrs: HashSet<u32> = HashSet::new();
    for blk in &fi.blocks {
        for inst in &blk.insts {
            let op = inst[0] & 0xffff;
            if op == OP_VARIABLE && inst.len() >= 4 && inst[3] == victory_spirv::enums::StorageClass::Function as u32 {
                fn_ptrs.insert(inst[2]);
            }
        }
    }
    loop {
        let mut added = false;
        for blk in &fi.blocks {
            for inst in &blk.insts {
                let op = inst[0] & 0xffff;
                if (op == Op::AccessChain as u32 || op == Op::InBoundsAccessChain as u32)
                    && inst.len() >= 4
                    && fn_ptrs.contains(&inst[3])
                    && fn_ptrs.insert(inst[2])
                {
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    for blk in &fi.blocks {
        for inst in &blk.insts {
            let op = inst[0] & 0xffff;
            match op {
                x if x == Op::Store as u32 => {
                    if inst.len() < 2 || !fn_ptrs.contains(&inst[1]) {
                        return false;
                    }
                }
                x if x == Op::ImageWrite as u32
                    || x == Op::ControlBarrier as u32
                    || x == Op::MemoryBarrier as u32
                    || x == Op::FunctionCall as u32
                    || x == Op::CopyMemory as u32
                    || x == Op::CopyMemorySized as u32 =>
                {
                    return false;
                }
                x if (227..=244).contains(&x) || x == Op::AtomicLoad as u32 => return false,
                x if x == Op::Load as u32 => {
                    // Reject Volatile loads (memory access bit 0x1).
                    if inst.len() >= 5 && (inst[4] & 1) != 0 {
                        return false;
                    }
                    let _ = meta;
                }
                _ => {}
            }
        }
    }
    true
}

/// Whether `inst` is a non-volatile `OpLoad` from `PhysicalStorageBuffer`/`StorageBuffer`/`Uniform`.
pub(super) fn is_global_ro_load(inst: &[u32], meta: &Meta, ptr_ty_of: &HashMap<u32, u32>) -> bool {
    if (inst[0] & 0xffff) != Op::Load as u32 || inst.len() < 4 || meta.other_decorated.contains(&inst[2]) {
        return false;
    }
    if inst.len() >= 5 && (inst[4] & 1) != 0 {
        return false;
    }
    let Some(&pty) = ptr_ty_of.get(&inst[3]) else { return false };
    let Some(&sc) = meta.ptr_sc.get(&pty) else { return false };
    matches!(
        sc,
        x if x == victory_spirv::enums::StorageClass::PhysicalStorageBuffer as u32
            || x == victory_spirv::enums::StorageClass::StorageBuffer as u32
            || x == victory_spirv::enums::StorageClass::Uniform as u32
    )
}

/// Pure instructions that may be sunk (without cloning) to a dominated use block.
fn is_sinkable_pure(inst: &[u32], meta: &Meta, ro_fn: bool, ptr_ty_of: &HashMap<u32, u32>) -> bool {
    let op = inst[0] & 0xffff;
    if matches!(op, OP_PHI | OP_VARIABLE | OP_EXT_INST_IMPORT) {
        return false;
    }
    classify_pure(inst, meta).is_some()
        || op == Op::FDiv as u32
        || op == Op::VectorShuffle as u32
        || op == Op::CompositeInsert as u32
        || (ro_fn && is_global_ro_load(inst, meta, ptr_ty_of))
}

/// Phase 1: move pure defs down to the dominator-tree LCA of their uses when doing so never
/// increases loop depth (unless ZeroCost) and reduces pressure across high-pressure blocks.
pub(super) fn sink_pure(fi: &mut FnIr, meta: &Meta, widths: &Widths) -> usize {
    let ro_fn = is_read_only_fn(fi, meta);
    let mut ptr_ty_of: HashMap<u32, u32> = HashMap::new();
    if ro_fn {
        for blk in &fi.blocks {
            for inst in &blk.insts {
                if let Some(id) = def_of(inst) {
                    ptr_ty_of.insert(id, inst[1]);
                }
            }
        }
    }
    let mut total = 0;
    for _round in 0..4 {
        let mut cands: Vec<(u32, usize, usize, u32)> = Vec::new();
        for (&id, &(db, dk)) in &fi.def_pos {
            let w = fi.def_w.get(&id).copied().unwrap_or(0);
            if w == 0 || !fi.reachable[db] {
                continue;
            }
            if !is_sinkable_pure(&fi.blocks[db].insts[dk], meta, ro_fn, &ptr_ty_of) {
                continue;
            }
            if fi.uses.get(&id).is_none_or(|u| u.is_empty()) {
                continue;
            }
            cands.push((id, db, dk, w));
        }
        cands.sort_unstable_by(|a, b| b.3.cmp(&a.3).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2)));
        let mut moved_any = 0;
        let global_peak = fi.max_peak();
        for (id, _, _, w) in cands {
            let Some(&(db, dk)) = fi.def_pos.get(&id) else { continue };
            let Some(ulist) = fi.uses.get(&id) else { continue };
            if ulist.is_empty() {
                continue;
            }
            let mut target = ulist[0].0;
            for &(ub, _) in &ulist[1..] {
                target = fi.lca(target, ub);
            }
            if target == db || !fi.dominates(db, target) {
                continue;
            }
            let inst = fi.blocks[db].insts[dk].clone();
            let tier = classify_pure(&inst, meta);
            if fi.loop_depth[target] > fi.loop_depth[db] && tier != Some(Tier::ZeroCost) {
                continue;
            }
            let (old_top, old_end) = fi.live_blocks(db, ulist.iter().copied());
            let max_span_pk = old_top.iter().chain(old_end.iter()).map(|&b| fi.peak_dw[b]).max().unwrap_or(0);
            if max_span_pk <= HIGH_PRESSURE {
                continue;
            }
            let (new_top, new_end) = fi.live_blocks(target, ulist.iter().copied());
            let mut delta_top: HashMap<usize, i64> = HashMap::new();
            let mut delta_end: HashMap<usize, i64> = HashMap::new();
            for &b in &old_top {
                *delta_top.entry(b).or_default() -= i64::from(w);
            }
            for &b in &old_end {
                *delta_end.entry(b).or_default() -= i64::from(w);
            }
            for &b in &new_top {
                *delta_top.entry(b).or_default() += i64::from(w);
            }
            for &b in &new_end {
                *delta_end.entry(b).or_default() += i64::from(w);
            }
            let mut seen_op = HashSet::new();
            for a in uses_vec(&inst) {
                if !seen_op.insert(a) {
                    continue;
                }
                let (Some(&aw), Some(&(adb, _)), Some(a_uses)) = (fi.def_w.get(&a), fi.def_pos.get(&a), fi.uses.get(&a))
                else {
                    continue;
                };
                if aw == 0 {
                    continue;
                }
                let (a_old_top, a_old_end) = fi.live_blocks(adb, a_uses.iter().copied());
                let mut a_new_uses: Vec<(usize, usize)> =
                    a_uses.iter().copied().filter(|&u| u != (db, dk)).collect();
                a_new_uses.push((target, 0));
                let (a_new_top, a_new_end) = fi.live_blocks(adb, a_new_uses.into_iter());
                for &b in &a_old_top {
                    if !a_new_top.contains(&b) {
                        *delta_top.entry(b).or_default() -= i64::from(aw);
                    }
                }
                for &b in &a_new_top {
                    if !a_old_top.contains(&b) {
                        *delta_top.entry(b).or_default() += i64::from(aw);
                    }
                }
                for &b in &a_old_end {
                    if !a_new_end.contains(&b) {
                        *delta_end.entry(b).or_default() -= i64::from(aw);
                    }
                }
                for &b in &a_new_end {
                    if !a_old_end.contains(&b) {
                        *delta_end.entry(b).or_default() += i64::from(aw);
                    }
                }
            }
            let mut bad = false;
            let mut improved = false;
            let mut touched: HashSet<usize> = delta_top.keys().copied().collect();
            touched.extend(delta_end.keys().copied());
            for &b in &touched {
                let dt = delta_top.get(&b).copied().unwrap_or(0);
                let de = delta_end.get(&b).copied().unwrap_or(0);
                let through = dt.min(de);
                let nt = i64::from(fi.top_dw[b]) + dt;
                let ne = i64::from(fi.end_dw[b]) + de;
                let est = (i64::from(fi.peak_dw[b]) + through).max(nt).max(ne);
                if (dt > 0 || de > 0) && est >= i64::from(global_peak) && est > i64::from(fi.peak_dw[b]) {
                    bad = true;
                    break;
                }
                if fi.peak_dw[b] > HIGH_PRESSURE && through < 0 {
                    improved = true;
                }
            }
            if bad || !improved {
                continue;
            }
            fi.blocks[db].insts.remove(dk);
            let insert_at = {
                let blk = &fi.blocks[target].insts;
                let first_use = blk
                    .iter()
                    .enumerate()
                    .find(|(_, x)| {
                        (x[0] & 0xffff) != OP_PHI && {
                            let mut hit = false;
                            for_each_use(x, |u| {
                                if u == id {
                                    hit = true;
                                }
                            });
                            hit
                        }
                    })
                    .map(|(k, _)| k);
                let base = first_non_phi_at(blk);
                let limit = merge_insert_at(blk);
                first_use.unwrap_or(limit).clamp(base, limit)
            };
            fi.blocks[target].insts.insert(insert_at, inst);
            fi.rebuild_defs_uses(widths);
            fi.unbook_live(id, w, &old_top, &old_end);
            fi.book_live(id, w, &new_top, &new_end);
            fi.rebuild_all_live();
            moved_any += 1;
            total += 1;
            if moved_any >= 64 {
                break;
            }
        }
        if moved_any == 0 {
            break;
        }
    }
    total
}
