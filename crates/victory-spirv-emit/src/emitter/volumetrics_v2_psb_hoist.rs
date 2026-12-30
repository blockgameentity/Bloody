//! Same-4 KiB-page dominator-bracketed sibling `PhysicalStorageBuffer` load hoisting
//! for [`super::gvn`].
//!
//! Soundness (when `!has_buffer_write`, i.e., zero non-local `OpStore` / `OpAtomic*` /
//! `OpCopyMemory*` / `OpFunctionCall` / `*Barrier` in the function):
//! If the same non-volatile `OpLoad %T (base + off)` appears in `>= 2` reachable blocks
//! with nearest common dominator `D`, `base` dominates `D`, and `D` (or a block strictly
//! dominating `D`) unconditionally executes BOTH a non-volatile `OpLoad (base + lo)` AND
//! a non-volatile `OpLoad (base + hi)` such that:
//! - `lo <= off` and `off + size <= hi + hi_size`, and
//! - `lo >> 12 == off >> 12` and `(off + size - 1) >> 12 == (hi + hi_size - 1) >> 12`
//!   (exact same 4 KiB page),
//!
//! then `[base + off, base + off + size)` is proven valid and mapped at `D`.
//!
//! Hoists a single `OpIAdd` + `OpConvertUToPtr` + `OpLoad` into `D` (before any merge or
//! branch op), replaces all dominated occurrences, and commits ONLY if the function's
//! peak live dwords do not exceed `base_peak`.

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::super::guard_spv::{Inst, OP_LOOP_MERGE, OP_SELECTION_MERGE, rewrite_values};
use super::super::super::hoist_gate::Widths;
use super::super::ir::{
    Block, Cfg, MEM_OP_BLOCKED, ModMeta, OP_CONVERT_UTOPTR, OP_LOAD, fn_peak_dwords,
};

const OP_IADD: u32 = Op::IAdd as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const MAX_GROUPS_PER_FN: usize = 64;

#[derive(Clone, PartialEq, Eq, Hash)]
struct PsbKey {
    base: u32,
    off: u64,
    ty: u32,
    tail: Vec<u32>,
}

struct LoadSite {
    bi: usize,
    ii: usize,
    res: u32,
    ptr_ty: u32,
    off_const_id: u32,
}

fn type_byte_size(ty: u32, meta: &ModMeta, vec_info: &HashMap<u32, (u32, u32)>) -> Option<u64> {
    if ty == meta.f32_ty {
        return Some(4);
    }
    if let Some(&bits) = meta.int_width.get(&ty) {
        return Some((bits / 8) as u64);
    }
    if let Some(&(elem, count)) = vec_info.get(&ty) {
        let esz = type_byte_size(elem, meta, vec_info)?;
        return Some(esz * count as u64);
    }
    None
}

fn ncd(cfg: &Cfg, mut a: usize, mut b: usize) -> usize {
    for _ in 0..cfg.idom.len().saturating_add(2) {
        if a == b {
            return a;
        }
        if cfg.iv.contains(a, b) {
            return a;
        }
        if cfg.iv.contains(b, a) {
            return b;
        }
        let na = cfg.idom[a];
        if na == a || na == usize::MAX {
            return 0;
        }
        a = na;
        std::mem::swap(&mut a, &mut b);
    }
    0
}

fn collect_vec_info(w: &[u32], insts: &[Inst]) -> HashMap<u32, (u32, u32)> {
    let mut out = HashMap::default();
    for &i in insts {
        if i.op == OP_TYPE_VECTOR && i.len == 4 {
            out.insert(w[i.at + 1], (w[i.at + 2], w[i.at + 3]));
        }
    }
    out
}

pub(super) fn hoist_bracketed_psb(
    w: &[u32],
    insts: &[Inst],
    blocks: &mut [Block],
    cfg: &Cfg,
    meta: &ModMeta,
    widths: &Widths,
    bound: &mut u32,
) -> usize {
    let vec_info = collect_vec_info(w, insts);
    let mut def_block: HashMap<u32, usize> = HashMap::default();
    let mut u2p_map: HashMap<u32, (u32, u32)> = HashMap::default(); // u2p_id -> (ptr_ty, addr_id)
    let mut add_map: HashMap<u32, (u32, u64, u32)> = HashMap::default(); // add_id -> (base, off, off_const_id)

    for (bi, b) in blocks.iter().enumerate() {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                def_block.insert(o[1], bi);
            }
            if op == OP_CONVERT_UTOPTR && o.len() == 3 && meta.is_psb_ptr_ty(o[0]) {
                u2p_map.insert(o[1], (o[0], o[2]));
            } else if op == OP_IADD && o.len() == 4 && meta.int_width.get(&o[0]) == Some(&64) {
                if let Some(&(_, off)) = meta.const_int.get(&o[3]) {
                    add_map.insert(o[1], (o[2], off, o[3]));
                } else if let Some(&(_, off)) = meta.const_int.get(&o[2]) {
                    add_map.insert(o[1], (o[3], off, o[2]));
                }
            }
        }
    }

    // Group all non-volatile PSB (base + off) loads and record per-block loaded ranges.
    let mut groups: HashMap<PsbKey, Vec<LoadSite>> = HashMap::default();
    let mut blk_ranges: HashMap<(usize, u32), Vec<(u64, u64)>> = HashMap::default();

    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        for (ii, iw) in b.insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op != OP_LOAD || o.len() < 3 {
                continue;
            }
            let mem_ops = if o.len() >= 4 { o[3] } else { 0 };
            if (mem_ops & MEM_OP_BLOCKED) != 0 {
                continue;
            }
            let (ty, res, ptr) = (o[0], o[1], o[2]);
            if meta.other_dec.contains(&res) {
                continue;
            }
            let Some(&(ptr_ty, addr_id)) = u2p_map.get(&ptr) else {
                continue;
            };
            let Some(&(base, off, off_const_id)) = add_map.get(&addr_id) else {
                continue;
            };
            let Some(sz) = type_byte_size(ty, meta, &vec_info) else {
                continue;
            };
            let Some(end) = off.checked_add(sz).or_else(|| {
                let last = off.wrapping_add(sz - 1);
                ((off >> 12) == (last >> 12)).then_some(last.wrapping_add(1))
            }) else {
                continue;
            };
            blk_ranges.entry((bi, base)).or_default().push((off, end));
            groups
                .entry(PsbKey { base, off, ty, tail: o[3..].to_vec() })
                .or_default()
                .push(LoadSite { bi, ii, res, ptr_ty, off_const_id });
        }
    }

    let mut cands: Vec<(PsbKey, Vec<LoadSite>)> =
        groups.into_iter().filter(|(_, v)| v.len() >= 2).collect();
    cands.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.off.cmp(&b.0.off)));
    cands.truncate(MAX_GROUPS_PER_FN);

    let base_peak = fn_peak_dwords(widths, blocks, cfg);
    let mut total_elim = 0usize;
    let mut removed_sites: HashSet<(usize, usize)> = HashSet::default();

    for (key, sites) in cands {
        if sites.iter().any(|s| removed_sites.contains(&(s.bi, s.ii))) {
            continue;
        }
        let Some(sz) = type_byte_size(key.ty, meta, &vec_info) else {
            continue;
        };
        if sz == 0 {
            continue;
        }
        let mut dom = sites[0].bi;
        for s in &sites[1..] {
            dom = ncd(cfg, dom, s.bi);
        }
        if !cfg.reachable[dom] || sites.iter().any(|s| s.bi == dom) {
            continue;
        }
        let base_dom = match def_block.get(&key.base) {
            Some(&db) => cfg.iv.contains(db, dom),
            None => true,
        };
        if !base_dom {
            continue;
        }
        // Require `sites` to be in distinct blocks (if two are in same block, GVN handles them).
        let Some(end) = key.off.checked_add(sz).or_else(|| {
            let last = key.off.wrapping_add(sz - 1);
            ((key.off >> 12) == (last >> 12)).then_some(last.wrapping_add(1))
        }) else {
            continue;
        };
        let pg = key.off >> 12;
        let end_pg = (end.wrapping_sub(1)) >> 12;
        if pg != end_pg {
            continue;
        }
        let mut has_lo = false;
        let mut has_hi = false;
        let mut cur = dom;
        for _ in 0..cfg.idom.len().saturating_add(1) {
            if let Some(ranges) = blk_ranges.get(&(cur, key.base)) {
                for &(lo, hi_end) in ranges {
                    if hi_end == 0 {
                        continue;
                    }
                    if (lo >> 12) == pg && lo <= key.off {
                        has_lo = true;
                    }
                    if ((hi_end - 1) >> 12) == pg && hi_end >= end {
                        has_hi = true;
                    }
                }
            }
            if has_lo && has_hi {
                break;
            }
            let p = cfg.idom[cur];
            if p == cur || p == usize::MAX {
                break;
            }
            cur = p;
        }
        if !(has_lo && has_hi) {
            continue;
        }
        let Some(&u64_ty) = meta.int_width.iter().find(|&(_, &bw)| bw == 64).map(|(t, _)| t) else {
            continue;
        };

        // Snapshot exact modified instructions so rollback is 100% lossless.
        let saved_dom = blocks[dom].insts.clone();
        let saved_bound = *bound;
        let new_add = *bound;
        *bound += 1;
        let new_ptr = *bound;
        *bound += 1;
        let new_ld = *bound;
        *bound += 1;
        let first = &sites[0];
        let mut ld_iw =
            vec![(((4 + key.tail.len()) as u32) << 16) | OP_LOAD, key.ty, new_ld, new_ptr];
        ld_iw.extend_from_slice(&key.tail);
        let add_iw = vec![(5 << 16) | OP_IADD, u64_ty, new_add, key.base, first.off_const_id];
        let ptr_iw = vec![(4 << 16) | OP_CONVERT_UTOPTR, first.ptr_ty, new_ptr, new_add];

        let insert_at = blocks[dom]
            .insts
            .iter()
            .position(|iw| matches!(iw[0] & 0xffff, OP_SELECTION_MERGE | OP_LOOP_MERGE))
            .unwrap_or_else(|| blocks[dom].insts.len().saturating_sub(1));
        blocks[dom].insts.splice(insert_at..insert_at, [add_iw, ptr_iw, ld_iw]);

        // Replace each site load in place with a no-op CopyObject? No, better: replace
        // operands across the function and save every overwritten instruction, then turn
        // removed loads into exact `OpCopyObject`? Wait: if we delete via `saved_rewrites`
        // AND keep indices stable by overwriting with `OpNop` (dropped at end!), indices
        // never shift across candidates!
        let mut saved_rewrites: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let alias: HashMap<u32, u32> = sites.iter().map(|s| (s.res, new_ld)).collect();
        for s in &sites {
            saved_rewrites.push((s.bi, s.ii, blocks[s.bi].insts[s.ii].clone()));
            blocks[s.bi].insts[s.ii] = vec![(1 << 16) | (Op::Nop as u32)];
        }
        for (bi, b) in blocks.iter_mut().enumerate() {
            for (ii, iw) in b.insts.iter_mut().enumerate() {
                let op = iw[0] & 0xffff;
                let before = iw.clone();
                rewrite_values(op, &mut iw[1..], |id| alias.get(&id).copied().unwrap_or(id));
                if *iw != before {
                    saved_rewrites.push((bi, ii, before));
                }
            }
        }

        if fn_peak_dwords(widths, blocks, cfg) <= base_peak {
            total_elim += sites.len() - 1;
            for s in &sites {
                removed_sites.insert((s.bi, s.ii));
            }
        } else {
            // Undo in reverse order (so site OpNop and operand edits both restore cleanly).
            for (bi, ii, old) in saved_rewrites.into_iter().rev() {
                blocks[bi].insts[ii] = old;
            }
            blocks[dom].insts = saved_dom;
            *bound = saved_bound;
        }
    }
    if total_elim > 0 {
        for b in blocks.iter_mut() {
            b.insts.retain(|iw| (iw[0] & 0xffff) != Op::Nop as u32);
        }
    }
    total_elim + hoist_sibling_sb_loads(blocks, cfg, meta, widths, bound)
}

/// When `!has_buffer_write`, any identical non-volatile `StorageBuffer` `OpLoad` whose
/// pointer dominates the nearest common dominator `dom` of its sites can be hoisted to
/// `dom` (no 4 KiB bracketing needed for descriptor-bound SSBO pointers).
fn hoist_sibling_sb_loads(
    blocks: &mut [Block],
    cfg: &Cfg,
    meta: &ModMeta,
    widths: &Widths,
    bound: &mut u32,
) -> usize {
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct SbKey {
        ty: u32,
        ptr: u32,
        tail: Vec<u32>,
    }
    type SbSite = (usize, usize, u32);
    let mut def_block: HashMap<u32, usize> = HashMap::default();
    let mut groups: HashMap<SbKey, Vec<SbSite>> = HashMap::default();
    for (bi, b) in blocks.iter().enumerate() {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                def_block.insert(o[1], bi);
            }
        }
    }
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        for (ii, iw) in b.insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op != OP_LOAD || o.len() < 3 {
                continue;
            }
            let mem_ops = if o.len() >= 4 { o[3] } else { 0 };
            if (mem_ops & MEM_OP_BLOCKED) != 0 {
                continue;
            }
            let (ty, res, ptr) = (o[0], o[1], o[2]);
            let ptr_ty = meta.type_of.get(&ptr).copied().unwrap_or(0);
            if !meta.is_sb_ptr_ty(ptr_ty) || meta.other_dec.contains(&res) {
                continue;
            }
            groups
                .entry(SbKey { ty, ptr, tail: o[3..].to_vec() })
                .or_default()
                .push((bi, ii, res));
        }
    }
    let mut cands: Vec<(SbKey, Vec<SbSite>)> =
        groups.into_iter().filter(|(_, v)| v.len() >= 2).collect();
    cands.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.ptr.cmp(&b.0.ptr)));
    cands.truncate(MAX_GROUPS_PER_FN);
    let base_peak = fn_peak_dwords(widths, blocks, cfg);
    let mut total = 0usize;
    let mut removed: HashSet<(usize, usize)> = HashSet::default();
    let try_sb = |dom: usize,
                      key: &SbKey,
                      sites: &[(usize, usize, u32)],
                      blocks: &mut [Block],
                      removed: &mut HashSet<(usize, usize)>,
                      bound: &mut u32|
     -> usize {
        if sites.len() < 2 || !cfg.reachable[dom] || sites.iter().any(|&(bi, _, _)| bi == dom) {
            return 0;
        }
        if sites.iter().any(|&(bi, ii, _)| removed.contains(&(bi, ii))) {
            return 0;
        }
        if let Some(&pdb) = def_block.get(&key.ptr)
            && !cfg.iv.contains(pdb, dom)
        {
            return 0;
        }
        let saved_dom = blocks[dom].insts.clone();
        let saved_bound = *bound;
        let new_ld = *bound;
        *bound += 1;
        let mut ld_iw =
            vec![(((4 + key.tail.len()) as u32) << 16) | OP_LOAD, key.ty, new_ld, key.ptr];
        ld_iw.extend_from_slice(&key.tail);
        let insert_at = blocks[dom]
            .insts
            .iter()
            .position(|iw| matches!(iw[0] & 0xffff, OP_SELECTION_MERGE | OP_LOOP_MERGE))
            .unwrap_or_else(|| blocks[dom].insts.len().saturating_sub(1));
        blocks[dom].insts.insert(insert_at, ld_iw);

        let mut saved_rw: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let alias: HashMap<u32, u32> = sites.iter().map(|&(_, _, r)| (r, new_ld)).collect();
        for &(bi, ii, _) in sites {
            saved_rw.push((bi, ii, blocks[bi].insts[ii].clone()));
            blocks[bi].insts[ii] = vec![(1 << 16) | (Op::Nop as u32)];
        }
        for (bi, b) in blocks.iter_mut().enumerate() {
            for (ii, iw) in b.insts.iter_mut().enumerate() {
                let op = iw[0] & 0xffff;
                let before = iw.clone();
                rewrite_values(op, &mut iw[1..], |id| alias.get(&id).copied().unwrap_or(id));
                if *iw != before {
                    saved_rw.push((bi, ii, before));
                }
            }
        }
        if fn_peak_dwords(widths, blocks, cfg) <= base_peak {
            for &(bi, ii, _) in sites {
                removed.insert((bi, ii));
            }
            sites.len() - 1
        } else {
            for (bi, ii, old) in saved_rw.into_iter().rev() {
                blocks[bi].insts[ii] = old;
            }
            blocks[dom].insts = saved_dom;
            *bound = saved_bound;
            0
        }
    };
    for (key, sites) in cands {
        let mut dom = sites[0].0;
        for &(bi, _, _) in &sites[1..] {
            dom = ncd(cfg, dom, bi);
        }
        let el = try_sb(dom, &key, &sites, blocks, &mut removed, bound);
        if el > 0 {
            total += el;
            continue;
        }
        // Fallback: hoist within each direct dominator-child subtree of `dom`.
        if sites.len() < 4 {
            continue;
        }
        let mut by_child: HashMap<usize, Vec<(usize, usize, u32)>> = HashMap::default();
        for &s in &sites {
            if s.0 == dom {
                continue;
            }
            let mut cur = s.0;
            while cur != 0 && cfg.idom[cur] != dom && cfg.idom[cur] != cur && cfg.idom[cur] != usize::MAX {
                cur = cfg.idom[cur];
            }
            if cfg.idom[cur] == dom {
                by_child.entry(cur).or_default().push(s);
            }
        }
        for (_, sub) in by_child {
            if sub.len() < 2 {
                continue;
            }
            let mut sd = sub[0].0;
            for &(bi, _, _) in &sub[1..] {
                sd = ncd(cfg, sd, bi);
            }
            if sd != dom {
                total += try_sb(sd, &key, &sub, blocks, &mut removed, bound);
            }
        }
    }
    if total > 0 {
        for b in blocks.iter_mut() {
            b.insts.retain(|iw| (iw[0] & 0xffff) != Op::Nop as u32);
        }
    }
    total
}
