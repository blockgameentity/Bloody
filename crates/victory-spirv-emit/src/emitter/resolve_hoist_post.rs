//! Post-`resolve_batch` rewrites for [`super::resolve_hoist`] (`VICTORY_RESOLVE_HOIST=1`):
//! 1. [`hoist_root_loads`]: hoists/deduplicates constant-index `OpLoad`s from `NonWritable`
//!    `StorageBuffer` variables across the dominator tree and out of loops.
//! 2. [`fold_const_u64_ops`]: canonicalizes duplicate scalar `u32`/`u64` constants and folds
//!    constant `OpUConvert`, `OpIAdd`, and `OpBitwiseAnd` on `u64`.

use std::collections::{BTreeMap, HashMap, HashSet};

use victory_spirv::enums::{Decoration, memory_access};
use victory_spirv::ops::Op;

use super::guard_spv::{
    OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_FUNCTION, OP_TYPE_INT,
    build_cfg, encode, find_functions, lca, merge_insert_pos, ops_of, to_words,
};
use super::resolve_hoist::{
    OP_LOAD, OP_TYPE_POINTER, SC_STORAGE_BUFFER, block_of_inst, exit_loops, first_non_phi,
    has_storage_buffer_write, loop_headers_by_block, rewrite_module,
};

const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const DEC_NON_WRITABLE: u32 = Decoration::NonWritable as u32;
const DEC_COHERENT: u32 = Decoration::Coherent as u32;
const DEC_VOLATILE: u32 = Decoration::Volatile as u32;

/// Hoists and deduplicates constant-index `OpLoad`s from `NonWritable` `StorageBuffer` variables.
pub(super) fn hoist_root_loads(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    let (efs, efe) = *fns.first()?;
    let first_fn = fns[0].0;
    if has_storage_buffer_write(&w, &insts) {
        return None;
    }

    let mut non_writable_vars: HashSet<u32> = HashSet::new();
    let mut non_writable_members: HashSet<(u32, u32)> = HashSet::new();
    let mut bad_decs: HashSet<u32> = HashSet::new();
    let mut bad_members: HashSet<(u32, u32)> = HashSet::new();
    let mut ptr_to_pointee: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut ssbo_vars: HashMap<u32, u32> = HashMap::new();
    let mut struct_tys: HashSet<u32> = HashSet::new();
    let mut u32_ty = 0u32;
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut any_dec: HashSet<u32> = HashSet::new();
    let mut has_group_dec = false;

    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => has_group_dec = true,
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_CONSTANT if o.len() == 3 && o[0] == u32_ty => _ = const_u32.insert(o[1], o[2]),
            OP_TYPE_STRUCT if !o.is_empty() => _ = struct_tys.insert(o[0]),
            OP_TYPE_POINTER if o.len() == 3 => _ = ptr_to_pointee.insert(o[0], (o[1], o[2])),
            OP_VARIABLE if o.len() >= 3 && o[2] == SC_STORAGE_BUFFER => {
                if let Some(&(_, pointee)) = ptr_to_pointee.get(&o[0]) {
                    ssbo_vars.insert(o[1], pointee);
                }
            }
            OP_DECORATE if o.len() >= 2 => {
                any_dec.insert(o[0]);
                if o[1] == DEC_NON_WRITABLE {
                    non_writable_vars.insert(o[0]);
                } else if o[1] == DEC_COHERENT || o[1] == DEC_VOLATILE {
                    bad_decs.insert(o[0]);
                }
            }
            OP_MEMBER_DECORATE if o.len() >= 3 => {
                if o[2] == DEC_NON_WRITABLE {
                    non_writable_members.insert((o[0], o[1]));
                } else if o[2] == DEC_COHERENT || o[2] == DEC_VOLATILE {
                    bad_members.insert((o[0], o[1]));
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => _ = any_dec.insert(o[0]),
            _ => {}
        }
    }
    if has_group_dec || ssbo_vars.is_empty() {
        return None;
    }

    let mut chains: HashMap<u32, (u32, Vec<u32>, u32)> = HashMap::new();
    #[allow(clippy::needless_range_loop)] for idx in efs + 1..efe {
        let o = ops_of(&w, insts[idx]);
        if insts[idx].op != OP_ACCESS_CHAIN || o.len() < 4 {
            continue;
        }
        let base_chain = if ssbo_vars.contains_key(&o[2]) {
            Some((o[2], Vec::new()))
        } else {
            chains.get(&o[2]).map(|(v, p, _)| (*v, p.clone()))
        };
        let Some((var, mut path)) = base_chain else { continue };
        if !o[3..].iter().all(|id| const_u32.contains_key(id)) {
            continue;
        }
        path.extend_from_slice(&o[3..]);
        chains.insert(o[1], (var, path, o[0]));
    }

    let cfg = build_cfg(&w, &insts, efs + 1, efe)?;
    let blk_of = block_of_inst(&cfg, insts.len());
    let loops = loop_headers_by_block(&w, &insts, &cfg);

    type Key = (u32, Vec<u32>, u32, Vec<u32>);
    let mut groups: BTreeMap<Key, Vec<(usize, usize, u32)>> = BTreeMap::new();
    for idx in efs + 1..efe {
        let o = ops_of(&w, insts[idx]);
        if insts[idx].op != OP_LOAD || o.len() < 3 || any_dec.contains(&o[1]) {
            continue;
        }
        let mem_ops = &o[3..];
        if !matches!(mem_ops, [] | [memory_access::ALIGNED, _]) {
            continue;
        }
        let Some((var, idx_ids, _)) = chains.get(&o[2]) else { continue };
        let Some(&pointee) = ssbo_vars.get(var) else { continue };
        let first_idx = idx_ids.first().and_then(|id| const_u32.get(id)).copied();
        let ro_var = non_writable_vars.contains(var) && !bad_decs.contains(var);
        let ro_mem = struct_tys.contains(&pointee)
            && first_idx.is_some_and(|m| {
                non_writable_members.contains(&(pointee, m)) && !bad_members.contains(&(pointee, m))
            });
        if (!ro_var && !ro_mem) || bad_decs.contains(var) {
            continue;
        }
        let bk = blk_of[idx];
        if bk == usize::MAX || !cfg.reachable[bk] {
            continue;
        }
        let idx_vals: Vec<u32> = idx_ids.iter().map(|id| const_u32[id]).collect();
        groups.entry((*var, idx_vals, o[0], mem_ops.to_vec())).or_default().push((bk, idx, o[1]));
    }

    let (mut bound, mut remove, mut insert_before, mut rename, mut changed) =
        (w[3], HashSet::new(), BTreeMap::<usize, Vec<Vec<u32>>>::new(), HashMap::new(), false);
    for ((var, _idx_vals, load_ty, mem_ops), sites) in groups {
        if sites.len() < 2 {
            continue;
        }
        let mut target = sites.iter().skip(1).fold(sites[0].0, |acc, &(bk, _, _)| lca(&cfg, acc, bk));
        target = exit_loops(&cfg, &loops, target);
        let (_, bs, be) = cfg.blocks[target];
        let insert_at = first_non_phi(&insts, bs, be);
        if insert_at > merge_insert_pos(&insts, bs, be) {
            continue;
        }
        if let Some(&(_, k_idx, k_id)) = sites.iter().find(|&&(bk, _, _)| bk == target) {
            for &(_, idx, id) in &sites {
                if idx != k_idx {
                    remove.insert(idx);
                    rename.insert(id, k_id);
                }
            }
        } else {
            let Some((_, idx_ids, ptr_ty)) = chains.get(&ops_of(&w, insts[sites[0].1])[2]) else { continue };
            let chain_id = bound;
            bound += 1;
            let mut chain_ops = Vec::with_capacity(3 + idx_ids.len());
            chain_ops.extend_from_slice(&[*ptr_ty, chain_id, var]);
            chain_ops.extend_from_slice(idx_ids);
            let load_id = sites[0].2;
            let mut load_ops = Vec::with_capacity(3 + mem_ops.len());
            load_ops.extend_from_slice(&[load_ty, load_id, chain_id]);
            load_ops.extend_from_slice(&mem_ops);
            let entry = insert_before.entry(insert_at).or_default();
            entry.push(encode(OP_ACCESS_CHAIN, &chain_ops));
            entry.push(encode(OP_LOAD, &load_ops));
            for &(_, idx, id) in &sites {
                remove.insert(idx);
                if id != load_id {
                    rename.insert(id, load_id);
                }
            }
        }
        changed = true;
    }

    changed.then(|| rewrite_module(&w, &insts, bound, &[], first_fn, &remove, &insert_before, &rename))
}

/// Canonicalizes duplicate scalar `u32`/`u64` constants and folds constant `OpUConvert`,
/// `OpIAdd`, and `OpBitwiseAnd` on `u64`.
pub(super) fn fold_const_u64_ops(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let (mut u32_ty, mut u64_ty) = (0u32, 0u32);
    let (mut const_u32, mut const_u64) = (HashMap::new(), HashMap::new());
    let (mut u32_id, mut u64_id) = (HashMap::new(), HashMap::new());
    let (mut rename, mut remove, mut decorated) = (HashMap::new(), HashSet::new(), HashSet::new());

    let mut header_used: HashSet<u32> = HashSet::new();
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        if matches!(i.op, OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING) && !o.is_empty() {
            decorated.insert(o[0]);
        } else if !matches!(i.op, super::guard_spv::OP_NAME | super::guard_spv::OP_MEMBER_NAME | OP_MEMBER_DECORATE | OP_CONSTANT) {
            for &id in o {
                header_used.insert(id);
            }
        }
    }
    for (idx, &i) in insts[..first_fn].iter().enumerate() {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 64 && o[2] == 0 => u64_ty = o[0],
            OP_CONSTANT if o.len() == 3 && o[0] == u32_ty => {
                if let Some(&kept) = u32_id.get(&o[2]) {
                    if !decorated.contains(&o[1]) && !header_used.contains(&o[1]) {
                        rename.insert(o[1], kept);
                        remove.insert(idx);
                    }
                } else {
                    u32_id.insert(o[2], o[1]);
                }
                const_u32.insert(o[1], o[2]);
            }
            OP_CONSTANT if o.len() == 4 && o[0] == u64_ty => {
                let val = (o[2] as u64) | ((o[3] as u64) << 32);
                if let Some(&kept) = u64_id.get(&val) {
                    if !decorated.contains(&o[1]) && !header_used.contains(&o[1]) {
                        rename.insert(o[1], kept);
                        remove.insert(idx);
                    }
                } else {
                    u64_id.insert(val, o[1]);
                }
                const_u64.insert(o[1], val);
            }
            _ => {}
        }
    }
    if u64_ty == 0 && rename.is_empty() {
        return None;
    }

    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let get_u64 = |val: u64, u64_id: &mut HashMap<u64, u32>, bound: &mut u32, nc: &mut Vec<Vec<u32>>| -> u32 {
        if let Some(&id) = u64_id.get(&val) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        nc.push(encode(OP_CONSTANT, &[u64_ty, id, val as u32, (val >> 32) as u32]));
        u64_id.insert(val, id);
        id
    };
    let resolve = |mut cur: u32, rename: &HashMap<u32, u32>, map: &HashMap<u32, u64>| -> Option<u64> {
        for _ in 0..8 {
            if let Some(&v) = map.get(&cur) {
                return Some(v);
            }
            cur = *rename.get(&cur)?;
        }
        None
    };
    let resolve_u32 = |mut cur: u32, rename: &HashMap<u32, u32>, map: &HashMap<u32, u32>| -> Option<u32> {
        for _ in 0..8 {
            if let Some(&v) = map.get(&cur) {
                return Some(v);
            }
            cur = *rename.get(&cur)?;
        }
        None
    };

    for (idx, &i) in insts[first_fn..].iter().enumerate() {
        let abs = first_fn + idx;
        let o = ops_of(&w, i);
        if u64_ty == 0 || o.len() < 3 || o[0] != u64_ty || decorated.contains(&o[1]) {
            continue;
        }
        let folded = match i.op {
            OP_UCONVERT if o.len() == 3 => resolve_u32(o[2], &rename, &const_u32).map(|v| v as u64),
            OP_IADD if o.len() == 4 => {
                resolve(o[2], &rename, &const_u64).zip(resolve(o[3], &rename, &const_u64)).map(|(a, b)| a.wrapping_add(b))
            }
            OP_BITWISE_AND if o.len() == 4 => {
                resolve(o[2], &rename, &const_u64).zip(resolve(o[3], &rename, &const_u64)).map(|(a, b)| a & b)
            }
            _ => None,
        };
        if let Some(val) = folded {
            let cid = get_u64(val, &mut u64_id, &mut bound, &mut new_consts);
            const_u64.insert(o[1], val);
            rename.insert(o[1], cid);
            remove.insert(abs);
        }
    }

    (!rename.is_empty() || !remove.is_empty() || !new_consts.is_empty())
        .then(|| rewrite_module(&w, &insts, bound, &new_consts, first_fn, &remove, &BTreeMap::new(), &rename))
}
