//! Single-lane `PhysicalStorageBuffer` vector `OpLoad` narrowing for
//! [`super::volumetrics_v2`].
//!
//! Many compute shaders load entire 16-byte `v4int`/`v4uint`/`v4float`
//! descriptor words from `PhysicalStorageBuffer` and only extract a single
//! 32-bit lane (e.g. signature dword at lane 0 or flags dword at lane 2),
//! wasting 3 dwords of live register pressure and issuing `LDG.E.128` instead of
//! `LDG.E.32`. Across the W10-15 cluster this frees 69–468 dwords per shader
//! and unlocks `always_exec` LICM in `TAA2` (`225f7456`) and `FinalGather`
//! (`5f4a8014`).
//!
//! Soundness:
//! - Only rewrites non-volatile (`(mem_ops & MEM_OP_BLOCKED) == 0`) `OpLoad`s
//!   whose pointer is an `OpConvertUToPtr` of a `PhysicalStorageBuffer` pointer
//!   type (`StorageClass::PhysicalStorageBuffer`).
//! - Only rewrites when `elem_bytes == 4` (`i32`, `u32`, or `f32`) and every use
//!   of the load result across the entire function is an `OpCompositeExtract`
//!   of the **same** single component index `k`.
//! - Requires the original `OpLoad` to carry explicit `Aligned >= elem_bytes`
//!   (or `0`? No, require explicit `Aligned` >= 4 so `addr + k*4` is strictly
//!   4-byte aligned; for `k == 0`, the original alignment is preserved!).
//! - Since `[addr, addr + vec_bytes)` is already dereferenced by the original
//!   load, `addr + k * 4` is strictly in-bounds and cannot overflow or fault.
//! - If the pointer's address is `OpIAdd %u64 base off_const`, folds
//!   `(base + off_const) + k*4 -> base + (off_const + k*4)` to avoid adding an
//!   extra `OpIAdd`.
//! - Reuses an existing `OpTypePointer PhysicalStorageBuffer %elem` when
//!   present, or mints one in the preamble (along with any needed `u64`
//!   constant).
//! - Always respects `meta.other_dec` (never drops a decorated load result).

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    Inst, OP_FUNCTION, find_functions, rewrite_values, to_words,
};
use super::ir::{
    MEM_OP_BLOCKED, ModMeta, OP_CONVERT_UTOPTR, OP_LOAD, rebuild_module, serialize_fn, split_fn,
};

const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const MEM_OP_VOLATILE: u32 = 0x1;
const MEM_OP_ALIGNED: u32 = 0x2;
const MEM_OP_MAKE_AVAIL_VIS_MASK: u32 = 0x8 | 0x10;
const OP_TYPE_INT: u32 = Op::TypeInt as u32;

#[derive(Clone, Copy, Default)]
pub(super) struct NarrowStats {
    pub(super) loads_narrowed: usize,
    pub(super) dwords_saved: usize,
}

impl NarrowStats {
    pub(super) fn any(self) -> bool {
        self.loads_narrowed > 0
    }
}

fn enc(op: u32, args: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(args.len() + 1);
    v.push((((args.len() + 1) as u32) << 16) | op);
    v.extend_from_slice(args);
    v
}

/// Scans `vec_ty -> (elem_ty, count)` and existing `elem_ty -> psb_ptr_ty` in the preamble.
fn scan_types(
    w: &[u32],
    insts: &[Inst],
    first_fn: usize,
    meta: &ModMeta,
) -> (HashMap<u32, (u32, u32)>, HashMap<u32, u32>) {
    let mut vec_info = HashMap::default();
    let mut psb_scalar_ptr: HashMap<u32, u32> = HashMap::default();
    for &i in insts.iter().take(first_fn) {
        if i.op == OP_TYPE_VECTOR && i.len == 4 {
            let (vty, ety, cnt) = (w[i.at + 1], w[i.at + 2], w[i.at + 3]);
            let is_32b = ety == meta.f32_ty || meta.int_width.get(&ety) == Some(&32);
            if is_32b && (2..=4).contains(&cnt) {
                vec_info.insert(vty, (ety, cnt));
            }
        } else if i.op == OP_TYPE_POINTER
            && i.len == 4
            && w[i.at + 2] == StorageClass::PhysicalStorageBuffer as u32
        {
            psb_scalar_ptr.entry(w[i.at + 3]).or_insert(w[i.at + 1]);
        }
    }
    (vec_info, psb_scalar_ptr)
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, NarrowStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    // Pick the exact unsigned 64-bit integer type (`OpTypeInt 64 0`), never `%long`.
    let u64_ty = insts.iter().take(meta.first_fn).find_map(|i| {
        (i.op == OP_TYPE_INT && i.len == 4 && w[i.at + 2] == 64 && w[i.at + 3] == 0)
            .then_some(w[i.at + 1])
    })?;
    let (vec_info, mut psb_scalar_ptr) = scan_types(&w, &insts, meta.first_fn, &meta);
    if vec_info.is_empty() {
        return None;
    }
    let funcs = find_functions(&insts);
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::default();
    let mut total = NarrowStats::default();

    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };

        // Map `u2p_id -> addr_id` and `iadd_id -> (base, off_u64)`.
        let mut u2p_addr: HashMap<u32, u32> = HashMap::default();
        let mut add_off: HashMap<u32, (u32, u64)> = HashMap::default();
        struct VecLoadInfo {
            bi: usize,
            ii: usize,
            ety: u32,
            cnt: u32,
            addr: u32,
            mem_ops: u32,
            align: u32,
        }
        let mut load_info: HashMap<u32, VecLoadInfo> = HashMap::default();
        for (bi, b) in fd.blocks.iter().enumerate() {
            for (ii, iw) in b.insts.iter().enumerate() {
                let op = iw[0] & 0xffff;
                if op == OP_CONVERT_UTOPTR && iw.len() == 4 && meta.is_psb_ptr_ty(iw[1]) {
                    u2p_addr.insert(iw[2], iw[3]);
                } else if op == OP_IADD && iw.len() == 5 && iw[1] == u64_ty {
                    if let Some(&(_, v)) = meta.const_int.get(&iw[4]) {
                        add_off.insert(iw[2], (iw[3], v));
                    } else if let Some(&(_, v)) = meta.const_int.get(&iw[3]) {
                        add_off.insert(iw[2], (iw[4], v));
                    }
                } else if op == OP_LOAD && iw.len() >= 6 {
                    let (vty, res, ptr, mem_ops) = (iw[1], iw[2], iw[3], iw[4]);
                    if let Some(&(ety, cnt)) = vec_info.get(&vty)
                        && (mem_ops & (MEM_OP_BLOCKED | MEM_OP_VOLATILE | MEM_OP_MAKE_AVAIL_VIS_MASK)) == 0
                        && (mem_ops & MEM_OP_ALIGNED) != 0
                        && iw[5] >= 4
                        && !meta.other_dec.contains(&res)
                        && let Some(&addr) = u2p_addr.get(&ptr)
                        && meta.type_of.get(&addr).copied() == Some(u64_ty)
                    {
                        load_info.insert(
                            res,
                            VecLoadInfo { bi, ii, ety, cnt, addr, mem_ops, align: iw[5] },
                        );
                    }
                }
            }
        }
        if load_info.is_empty() {
            continue;
        }

        // Check that every use of a candidate load is `OpCompositeExtract %ety %res k` with ONE k.
        enum UseState {
            None,
            One(u32),
            Bad,
        }
        let mut use_state: HashMap<u32, UseState> = HashMap::default();
        let mut extract_ids: HashMap<u32, Vec<(usize, usize, u32)>> = HashMap::default();

        for (bi, b) in fd.blocks.iter().enumerate() {
            for (ii, iw) in b.insts.iter().enumerate() {
                let op = iw[0] & 0xffff;
                if op == OP_COMPOSITE_EXTRACT
                    && iw.len() == 5
                    && let Some(li) = load_info.get(&iw[3])
                {
                    let (ety, cnt) = (li.ety, li.cnt);
                    let (ext_ty, ext_res, src, lane) = (iw[1], iw[2], iw[3], iw[4]);
                    let st = use_state.entry(src).or_insert(UseState::None);
                    if ext_ty != ety || lane >= cnt || meta.other_dec.contains(&ext_res) {
                        *st = UseState::Bad;
                    } else {
                        match *st {
                            UseState::None => {
                                *st = UseState::One(lane);
                                extract_ids.entry(src).or_default().push((bi, ii, ext_res));
                            }
                            UseState::One(prev) if prev == lane => {
                                extract_ids.entry(src).or_default().push((bi, ii, ext_res));
                            }
                            _ => *st = UseState::Bad,
                        }
                    }
                    continue;
                }
                // Check all other operand occurrences.
                let start = match defined_id_index(op as u16) {
                    Some(Some(di)) => di + 2,
                    Some(None) | None => 1,
                };
                if op == Op::Phi as u32 {
                    let mut p = 3usize;
                    while p < iw.len() {
                        if load_info.contains_key(&iw[p]) {
                            use_state.insert(iw[p], UseState::Bad);
                        }
                        p += 2;
                    }
                    continue;
                }
                for &id in iw.iter().skip(start.min(iw.len())) {
                    if load_info.contains_key(&id) {
                        use_state.insert(id, UseState::Bad);
                    }
                }
            }
        }

        // Apply narrowings.
        // Only narrow if we already have `psb_scalar_ptr[ety]` OR we can mint one in preamble.
        // (For safety with `last_const_or_type` placement, reusing or minting after `TypePointer` works.)
        struct NarrowPlan<'a> {
            res: u32,
            info: &'a VecLoadInfo,
            lane: u32,
        }
        let mut plan: Vec<NarrowPlan<'_>> = Vec::new();
        for (&res, info) in &load_info {
            let Some(UseState::One(lane)) = use_state.get(&res) else {
                continue;
            };
            let ety = info.ety;
            // Only keep loads when an existing or freshly minted PSB scalar pointer type is valid.
            if let std::collections::hash_map::Entry::Vacant(e) = psb_scalar_ptr.entry(ety) {
                let ptr_ty = bound;
                bound += 1;
                new_consts.push(enc(
                    OP_TYPE_POINTER,
                    &[ptr_ty, StorageClass::PhysicalStorageBuffer as u32, ety],
                ));
                meta.psb_ptr_tys.insert(ptr_ty);
                e.insert(ptr_ty);
            }
            plan.push(NarrowPlan { res, info, lane: *lane });
        }
        if plan.is_empty() {
            continue;
        }
        plan.sort_by_key(|p| (p.info.bi, p.info.ii));

        let mut alias: HashMap<u32, u32> = HashMap::default();
        let mut remove: HashSet<(usize, usize)> = HashSet::default();
        // Per `(bi, ii)` replacement sequence (may prepend OpIAdd + OpConvertUToPtr).
        let mut replacements: HashMap<(usize, usize), Vec<Vec<u32>>> = HashMap::default();
        let mut fn_narrowed = 0usize;
        let mut fn_saved = 0usize;

        for p in plan {
            let NarrowPlan { res, info, lane } = p;
            let &VecLoadInfo { bi, ii, ety, cnt, addr, mem_ops, align } = info;
            let ptr_ty = psb_scalar_ptr[&ety];
            let byte_off = (lane as u64) * 4;
            let (new_addr_opt, new_addr_id) = if byte_off == 0 {
                (None, addr)
            } else if let Some(&(base, c_off)) = add_off.get(&addr) {
                let sum = c_off.wrapping_add(byte_off);
                let Some(cid) =
                    meta.get_or_mint_int_const(u64_ty, sum, &mut bound, &mut new_consts)
                else {
                    continue;
                };
                let aid = bound;
                bound += 1;
                (Some(enc(OP_IADD, &[u64_ty, aid, base, cid])), aid)
            } else {
                let Some(cid) =
                    meta.get_or_mint_int_const(u64_ty, byte_off, &mut bound, &mut new_consts)
                else {
                    continue;
                };
                let aid = bound;
                bound += 1;
                (Some(enc(OP_IADD, &[u64_ty, aid, addr, cid])), aid)
            };
            let new_ptr = bound;
            bound += 1;
            let new_align = if byte_off == 0 { align } else { 4u32 };
            let mut seq = Vec::with_capacity(3);
            if let Some(aiw) = new_addr_opt {
                seq.push(aiw);
            }
            seq.push(enc(OP_CONVERT_UTOPTR, &[ptr_ty, new_ptr, new_addr_id]));
            let mut tail = vec![mem_ops, new_align];
            let orig = &fd.blocks[bi].insts[ii];
            if orig.len() > 6 {
                tail.extend_from_slice(&orig[6..]);
            }
            let mut ld = vec![0u32, ety, res, new_ptr];
            ld.extend_from_slice(&tail);
            ld[0] = ((ld.len() as u32) << 16) | OP_LOAD;
            seq.push(ld);
            replacements.insert((bi, ii), seq);
            if let Some(exts) = extract_ids.get(&res) {
                for &(ebi, eii, eres) in exts {
                    alias.insert(eres, res);
                    remove.insert((ebi, eii));
                }
            }
            fn_narrowed += 1;
            fn_saved += (cnt - 1) as usize;
        }

        if fn_narrowed > 0 {
            for (bi, b) in fd.blocks.iter_mut().enumerate() {
                let mut rebuilt = Vec::with_capacity(b.insts.len() + fn_narrowed);
                for (ii, iw) in b.insts.drain(..).enumerate() {
                    if remove.contains(&(bi, ii)) {
                        continue;
                    }
                    if let Some(seq) = replacements.remove(&(bi, ii)) {
                        rebuilt.extend(seq);
                    } else {
                        rebuilt.push(iw);
                    }
                }
                if !alias.is_empty() {
                    for iw in &mut rebuilt {
                        let op = iw[0] & 0xffff;
                        rewrite_values(op, &mut iw[1..], |id| alias.get(&id).copied().unwrap_or(id));
                    }
                }
                b.insts = rebuilt;
            }
            total.loads_narrowed += fn_narrowed;
            total.dwords_saved += fn_saved;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if !total.any() {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, bound, &new_consts, &fn_out);
    (out != bytes).then_some((out, total))
}
