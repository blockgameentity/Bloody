//! `VICTORY_ROOT_LOAD_CSE=1` (default off; keyed): deduplicate and hoist read-only
//! `StorageBuffer` root parameter block loads (`block[const_slot]`).
//!
//! `root_param.rs` caches `block[slot]` per basic block, so mesh shaders with many
//! descriptor accesses reload the same root-table slots dozens of times — including
//! inside waterfall loops (`af41f5f8`: 40 loads for 8 slots, 6 in loops; `8c964b1c`:
//! 67 loads for 8 slots, 14 in loops). Because `read_load_cse` only tracks
//! `PhysicalStorageBuffer` loads and `late_gvn` does not merge `OpLoad`, those
//! separate root-slot IDs prevent downstream CSE of `OpSelect`/`OpIAdd`/`OpConvertUToPtr`,
//! `S#`/`T#` descriptor loads, and sampler hashes.
//!
//! Safety (strict, fail-closed):
//! - Only module-scope `StorageBuffer` variables whose struct type has member `0`
//!   decorated `NonWritable` (or the variable itself is decorated `NonWritable`).
//! - Disqualifies any variable or load with `Volatile`/`Coherent`, any module with
//!   decoration groups (`73..=75`), and any variable whose pointer (or derived chain)
//!   escapes to a store, atomic, call, ext-inst, conversion, select, or phi anywhere
//!   in the module.
//! - Only plain `OpLoad`s (`[]` or `[Aligned, _]`) with undecorated result IDs.
//! - Only hoists groups with `>= 2` reachable loads or `>= 1` load inside a natural
//!   loop (no speculation of single non-loop loads).
//! - Places the single load at the dominator-tree LCA of its uses (walked out of any
//!   enclosing natural loop), preserving an existing load when already in that block.
//! - After rewriting, runs `late_gvn` and `pure_dce_with` to collapse newly-equal
//!   address/guard expressions and drop dead `OpAccessChain`s.

use std::collections::{BTreeMap, HashMap, HashSet};

use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::hoist_gate::{Gate, Widths};
use super::guard_spv::{
    FnCfg, Inst, OP_CONSTANT, OP_COPY_OBJECT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_FUNCTION, OP_FUNCTION_END, build_cfg, def_id, encode, find_functions, is_id_annotation,
    lca, merge_insert_pos, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_ARRAY_LENGTH: u32 = Op::ArrayLength as u32;
/// `OpDecorationGroup`, `OpGroupDecorate`, `OpGroupMemberDecorate`.
const DECORATION_GROUPS: std::ops::RangeInclusive<u32> = 73..=75;

const STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;
const DEC_NON_WRITABLE: u32 = Decoration::NonWritable as u32;
const DEC_COHERENT: u32 = Decoration::Coherent as u32;
const DEC_VOLATILE: u32 = Decoration::Volatile as u32;

/// Whether `VICTORY_ROOT_LOAD_CSE=1` is active (default off; keyed in both shader caches).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_ROOT_LOAD_CSE").is_some_and(|v| v == "1")
}

/// Applies [`run`] in place when `VICTORY_ROOT_LOAD_CSE=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GroupKey {
    var: u32,
    load_ty: u32,
    slot: u32,
    mem: Vec<u32>,
    arr_ptr_ty: u32,
    slot_ptr_ty: u32,
}

#[derive(Clone, Copy)]
struct LoadSite {
    inst_idx: usize,
    block: usize,
    load_id: u32,
    const_0_id: u32,
    const_slot_id: u32,
}

#[derive(Default)]
struct Meta {
    ro_vars: HashSet<u32>,
    /// Pointer-to-struct type -> struct type.
    sb_ptr_pointee: HashMap<u32, u32>,
    struct_types: HashSet<u32>,
    int_width: HashMap<u32, (u32, u32)>, // (width, signedness)
    int_consts: HashMap<u32, u32>,       // const_id -> non-negative u32 value (width <= 32)
    decorated_ids: HashSet<u32>,         // OpDecorate / OpDecorateId / OpDecorateString
    entry: Option<u32>,
}

fn plain(access: &[u32]) -> bool {
    matches!(access, [] | [memory_access::ALIGNED, _])
}

fn is_volatile_or_coherent(dec: u32) -> bool {
    dec == DEC_VOLATILE || dec == DEC_COHERENT
}

fn scan_module(w: &[u32], insts: &[Inst]) -> Option<Meta> {
    let mut meta = Meta::default();
    let mut non_writable_vars = HashSet::new();
    let mut non_writable_struct_m0 = HashSet::new();
    let mut bad_vars = HashSet::new();
    let mut bad_structs = HashSet::new();
    let mut sb_vars: Vec<(u32, u32)> = Vec::new();
    let mut inside = false;

    for &i in insts {
        let o = ops_of(w, i);
        if i.op == OP_FUNCTION {
            inside = true;
        }
        if DECORATION_GROUPS.contains(&i.op) {
            return None;
        }
        match i.op {
            OP_ENTRY_POINT if meta.entry.is_none() && o.len() >= 2 => meta.entry = Some(o[1]),
            OP_TYPE_INT if o.len() == 3 => {
                meta.int_width.insert(o[0], (o[1], o[2]));
            }
            OP_TYPE_STRUCT if !o.is_empty() => {
                meta.struct_types.insert(o[0]);
            }
            OP_TYPE_POINTER if o.len() == 3 && o[1] == STORAGE_BUFFER => {
                meta.sb_ptr_pointee.insert(o[0], o[2]);
            }
            OP_CONSTANT if o.len() == 3 => {
                if let Some(&(width, signed)) = meta.int_width.get(&o[0])
                    && width <= 32
                {
                    let val = o[2];
                    if signed == 0 || (val as i32) >= 0 {
                        meta.int_consts.insert(o[1], val);
                    }
                }
            }
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                meta.decorated_ids.insert(o[0]);
                if i.op == OP_DECORATE && o.len() >= 2 {
                    if o[1] == DEC_NON_WRITABLE {
                        non_writable_vars.insert(o[0]);
                    } else if is_volatile_or_coherent(o[1]) {
                        bad_vars.insert(o[0]);
                        bad_structs.insert(o[0]);
                    }
                }
            }
            OP_MEMBER_DECORATE if o.len() >= 3 && o[1] == 0 => {
                if o[2] == DEC_NON_WRITABLE {
                    non_writable_struct_m0.insert(o[0]);
                } else if is_volatile_or_coherent(o[2]) {
                    bad_structs.insert(o[0]);
                }
            }
            OP_VARIABLE if !inside && o.len() >= 3 && o[2] == STORAGE_BUFFER => {
                if let Some(&pointee) = meta.sb_ptr_pointee.get(&o[0]) {
                    sb_vars.push((o[1], pointee));
                }
            }
            _ => {}
        }
    }

    for (var, pointee) in sb_vars {
        if meta.struct_types.contains(&pointee)
            && !bad_vars.contains(&var)
            && !bad_structs.contains(&pointee)
            && (non_writable_vars.contains(&var) || non_writable_struct_m0.contains(&pointee))
        {
            meta.ro_vars.insert(var);
        }
    }

    if meta.ro_vars.is_empty() {
        return Some(meta);
    }

    // Whole-module escape/write check: disqualify any variable whose base or derived
    // pointer is used outside read-only chains, loads, copies, or array-length queries.
    let mut derived: HashMap<u32, u32> = meta.ro_vars.iter().map(|&v| (v, v)).collect();
    let mut disqualified = HashSet::new();
    let mut in_fn = false;
    let mark = |ids: &[u32], derived: &HashMap<u32, u32>, dq: &mut HashSet<u32>| {
        for &id in ids {
            if let Some(&root) = derived.get(&id) {
                dq.insert(root);
            }
        }
    };
    for &i in insts {
        let o = ops_of(w, i);
        if i.op == OP_FUNCTION { in_fn = true; continue; }
        if i.op == OP_FUNCTION_END { in_fn = false; continue; }
        if !in_fn {
            if i.op == OP_VARIABLE { mark(o.get(3..).unwrap_or(&[]), &derived, &mut disqualified); }
            continue;
        }
        match i.op {
            OP_ARRAY_LENGTH => {}
            OP_VARIABLE => mark(o.get(3..).unwrap_or(&[]), &derived, &mut disqualified),
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if o.len() >= 3 => {
                if let Some(&root) = derived.get(&o[2]) {
                    if o[3..].iter().any(|id| derived.contains_key(id)) { disqualified.insert(root); }
                    else { derived.insert(o[1], root); }
                } else {
                    mark(&o[3..], &derived, &mut disqualified);
                }
            }
            OP_COPY_OBJECT if o.len() == 3 => {
                if let Some(&root) = derived.get(&o[2]) { derived.insert(o[1], root); }
            }
            OP_LOAD if o.len() >= 3 => {
                if let Some(&root) = derived.get(&o[2]) {
                    if !plain(&o[3..]) { disqualified.insert(root); }
                } else {
                    mark(&o[3..], &derived, &mut disqualified);
                }
            }
            _ => {
                let mut scratch = o.to_vec();
                let known = rewrite_values(i.op, &mut scratch, |id| {
                    if let Some(&root) = derived.get(&id) { disqualified.insert(root); }
                    id
                });
                if !known { mark(o, &derived, &mut disqualified); }
            }
        }
    }
    meta.ro_vars.retain(|v| !disqualified.contains(v));
    Some(meta)
}

fn predecessors(cfg: &FnCfg) -> Vec<Vec<usize>> {
    let mut preds = vec![Vec::new(); cfg.blocks.len()];
    for (u, to) in cfg.succs.iter().enumerate().filter(|(u, _)| cfg.reachable[*u]) {
        for &v in to.iter().filter(|&&v| cfg.reachable[v]) {
            preds[v].push(u);
        }
    }
    preds
}

fn in_loop_blocks(cfg: &FnCfg, preds: &[Vec<usize>]) -> Vec<bool> {
    let n = cfg.blocks.len();
    let mut in_loop = vec![false; n];
    for (h, from) in preds.iter().enumerate() {
        if !cfg.reachable[h] {
            continue;
        }
        let mut todo: Vec<usize> =
            from.iter().copied().filter(|&p| lca(cfg, h, p) == h).collect();
        if todo.is_empty() {
            continue;
        }
        let mut seen = HashSet::from([h]);
        in_loop[h] = true;
        while let Some(b) = todo.pop() {
            if seen.insert(b) {
                in_loop[b] = true;
                todo.extend(&preds[b]);
            }
        }
    }
    in_loop
}

/// Deduplicates and hoists read-only `StorageBuffer` root-slot loads in `main`.
/// Returns `None` if nothing changed or any safety check fails.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_module(&w, &insts)?;
    if meta.ro_vars.is_empty() {
        return None;
    }
    let entry = meta.entry?;
    let (ms, me) = find_functions(&insts)
        .into_iter()
        .find(|&(s, _)| ops_of(&w, insts[s])[1] == entry)?;
    let cfg = build_cfg(&w, &insts, ms, me)?;
    let preds = predecessors(&cfg);
    let in_loop = in_loop_blocks(&cfg, &preds);

    let mut block_of = HashMap::with_capacity(me - ms);
    for (bi, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
        for idx in bs..be {
            block_of.insert(idx, bi);
        }
    }

    // Track `arr = OpAccessChain(var, const_0)` and `slot_ptr = OpAccessChain(arr, const_slot)`
    // in `main` (for clean DCE afterwards too).
    let mut arr_acs: HashMap<u32, (u32, u32, u32)> = HashMap::new(); // id -> (var, arr_ptr_ty, const_0_id)
    let mut slot_acs: HashMap<u32, (u32, u32, u32, u32, u32, u32)> = HashMap::new(); // id -> (var, arr_ptr_ty, const_0_id, slot_ptr_ty, slot_val, const_slot_id)
    let mut ro_ac_ids: HashSet<u32> = HashSet::new();
    let mut groups: BTreeMap<GroupKey, Vec<LoadSite>> = BTreeMap::new();

    for (idx, &i) in insts.iter().enumerate().take(me).skip(ms) {
        let Some(&bi) = block_of.get(&idx) else { continue };
        let o = ops_of(&w, i);
        match i.op {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if o.len() == 4 => {
                let (ptr_ty, res, base, idx_id) = (o[0], o[1], o[2], o[3]);
                if meta.ro_vars.contains(&base) {
                    ro_ac_ids.insert(res);
                    if meta.int_consts.get(&idx_id) == Some(&0) {
                        arr_acs.insert(res, (base, ptr_ty, idx_id));
                    }
                } else if let Some(&(var, arr_ptr_ty, const_0_id)) = arr_acs.get(&base) {
                    ro_ac_ids.insert(res);
                    if let Some(&slot_val) = meta.int_consts.get(&idx_id) {
                        slot_acs.insert(res, (var, arr_ptr_ty, const_0_id, ptr_ty, slot_val, idx_id));
                    }
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if o.len() == 5 => {
                let (ptr_ty, res, base, idx0, idx1) = (o[0], o[1], o[2], o[3], o[4]);
                if meta.ro_vars.contains(&base) {
                    ro_ac_ids.insert(res);
                    if meta.int_consts.get(&idx0) == Some(&0)
                        && let Some(&slot_val) = meta.int_consts.get(&idx1)
                    {
                        // `arr_ptr_ty == 0` marks a folded single-step `AccessChain(var, 0, slot)`.
                        slot_acs.insert(res, (base, 0, idx0, ptr_ty, slot_val, idx1));
                    }
                }
            }
            OP_LOAD if o.len() >= 3 && cfg.reachable[bi] => {
                let (load_ty, load_id, ptr_id) = (o[0], o[1], o[2]);
                let mem = &o[3..];
                if !plain(mem) || meta.decorated_ids.contains(&load_id) {
                    continue;
                }
                if let Some(&(var, arr_ptr_ty, const_0_id, slot_ptr_ty, slot_val, const_slot_id)) =
                    slot_acs.get(&ptr_id)
                {
                    let key = GroupKey {
                        var,
                        load_ty,
                        slot: slot_val,
                        mem: mem.to_vec(),
                        arr_ptr_ty,
                        slot_ptr_ty,
                    };
                    groups.entry(key).or_default().push(LoadSite {
                        inst_idx: idx,
                        block: bi,
                        load_id,
                        const_0_id,
                        const_slot_id,
                    });
                }
            }
            _ => {}
        }
    }

    let mut bound = w[3];
    let mut replace: HashMap<u32, u32> = HashMap::new();
    let mut dropped_loads: HashSet<u32> = HashSet::new();
    let mut inserts: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    // Cache inserted `(var, arr_ptr_ty)` -> `(block, arr_id)` so one hoisted array chain serves all slots in a block.
    let mut hoisted_arr: HashMap<(u32, u32, usize), u32> = HashMap::new();
    let mut hoisted_count = 0usize;
    let mut gate = {
        let words = |&(label, bs, be): &(u32, usize, usize)| {
            (label, insts[bs..be].iter().map(|i| &w[i.at..i.at + i.len]))
        };
        let blocks: Vec<_> = cfg.blocks.iter().map(words).collect();
        Gate::new(&Widths::of(&w, &insts), &blocks, preds, None)
    };

    for (key, sites) in &groups {
        let needs_hoist = sites.len() >= 2 || sites.iter().any(|s| in_loop[s.block]);
        if !needs_hoist {
            continue;
        }
        let mut home = sites[0].block;
        for s in &sites[1..] {
            home = lca(&cfg, home, s.block);
        }
        while in_loop[home] && home != 0 {
            home = cfg.idom[home];
        }
        let keep = sites.iter().filter(|s| s.block == home).min_by_key(|s| s.inst_idx);
        let copies: Vec<_> = sites.iter().map(|s| (s.block, s.inst_idx - cfg.blocks[s.block].1, s.load_id)).collect();
        // A root slot is one cheap load: not worth a register where the program has none to spare.
        if !gate.admit(home, keep.map(|k| k.load_id), &copies, &[]) {
            continue;
        }
        if let Some(keep) = keep {
            for s in sites {
                if s.load_id != keep.load_id {
                    replace.insert(s.load_id, keep.load_id);
                    dropped_loads.insert(s.load_id);
                }
            }
        } else {
            let (_, bs, be) = cfg.blocks[home];
            let pos = merge_insert_pos(&insts, bs, be);
            let out_at = inserts.entry(pos).or_default();
            if key.arr_ptr_ty == 0 {
                let slot_id = bound;
                let load_id = bound + 1;
                bound += 2;
                out_at.push(encode(
                    OP_ACCESS_CHAIN,
                    &[key.slot_ptr_ty, slot_id, key.var, sites[0].const_0_id, sites[0].const_slot_id],
                ));
                ro_ac_ids.insert(slot_id);
                let mut load_ops = Vec::with_capacity(3 + key.mem.len());
                load_ops.push(key.load_ty);
                load_ops.push(load_id);
                load_ops.push(slot_id);
                load_ops.extend_from_slice(&key.mem);
                out_at.push(encode(OP_LOAD, &load_ops));
                hoisted_count += 1;
                for s in sites {
                    replace.insert(s.load_id, load_id);
                    dropped_loads.insert(s.load_id);
                }
                continue;
            }
            let arr_id = *hoisted_arr
                .entry((key.var, key.arr_ptr_ty, home))
                .or_insert_with(|| {
                    let id = bound;
                    bound += 1;
                    out_at.push(encode(
                        OP_ACCESS_CHAIN,
                        &[key.arr_ptr_ty, id, key.var, sites[0].const_0_id],
                    ));
                    ro_ac_ids.insert(id);
                    id
                });
            let slot_id = bound;
            let load_id = bound + 1;
            bound += 2;
            out_at.push(encode(
                OP_ACCESS_CHAIN,
                &[key.slot_ptr_ty, slot_id, arr_id, sites[0].const_slot_id],
            ));
            ro_ac_ids.insert(slot_id);
            let mut load_ops = Vec::with_capacity(3 + key.mem.len());
            load_ops.push(key.load_ty);
            load_ops.push(load_id);
            load_ops.push(slot_id);
            load_ops.extend_from_slice(&key.mem);
            out_at.push(encode(OP_LOAD, &load_ops));
            hoisted_count += 1;
            for s in sites {
                replace.insert(s.load_id, load_id);
                dropped_loads.insert(s.load_id);
            }
        }
    }

    if dropped_loads.is_empty() && hoisted_count == 0 {
        return None;
    }

    let mut out = w[..5].to_vec();
    out[3] = bound;
    let mut inside = false;
    for (k, &i) in insts.iter().enumerate() {
        inside = inside && i.op != OP_FUNCTION_END || i.op == OP_FUNCTION;
        if let Some(extra) = inserts.get(&k) {
            for words in extra {
                out.extend_from_slice(words);
            }
        }
        if is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|id| dropped_loads.contains(id)) {
            continue;
        }
        if i.op == OP_LOAD && def_id(&w, i).is_some_and(|id| dropped_loads.contains(&id)) {
            continue;
        }
        if inside
            && !rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| {
                replace.get(&id).copied().unwrap_or(id)
            })
        {
            return None;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }

    let mut module = to_bytes(&out);
    if let Some(gvn) = super::late_gvn::run(&module) {
        module = gvn;
    }
    let swept = super::guard_coalesce::pure_dce_with(&module, |op, o| {
        (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN)
            && o.get(1).is_some_and(|id| ro_ac_ids.contains(id))
    });
    if let Some(s) = swept {
        module = s;
    }
    tracing::debug!(dropped = dropped_loads.len(), hoisted = hoisted_count, "root parameter loads CSE'd");
    Some(module)
}

#[cfg(test)]
#[path = "tests_root_load_cse.rs"]
mod tests;
