//! Hoists repeated `OpSpecConstant` sampler descriptor loads to the entry block of `main`,
//! and CSEs dominated `UniformConstant` descriptor `OpAccessChain` / `OpLoad` instructions
//! (`VICTORY_SAMPLER_HOIST`, default on, `=0` off).
//!
//! Two strictly semantics-preserving rewrites:
//! 1. **Spec-constant sampler hoisting** (entry function only): when the same
//!    `(idx_ty, spec_id, arr_var_id, ptr_ty, sampler_ty)` triple
//!    ```spirv
//!    %idx = OpBitcast %idx_ty %spec
//!    %ptr = OpAccessChain %ptr_ty %sampler_array %idx
//!    %smp = OpLoad %sampler_ty %ptr
//!    ```
//!    appears at least twice in `main` (with undecorated results, no memory operands, and
//!    `%sampler_array` a `UniformConstant` array of `OpTypeSampler`), emit one canonical
//!    triple right after the entry block's `OpVariable`s and rewrite all duplicates to reuse
//!    it. The original `OpSpecConstant` and its `OpName` are untouched so
//!    `victory_shader::sampler_spec::entries` continues to match identically.
//! 2. **Dominated `UniformConstant` descriptor CSE**: inside each function's dominator tree
//!    (never hoisting above any branch/guard!), reuse an earlier dominating
//!    `OpAccessChain` (1-index) or `OpLoad` (no memory operands, `OpTypeImage` /
//!    `OpTypeSampledImage` / `OpTypeSampler`) from the same `UniformConstant` array variable
//!    and index SSA value.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_spv::{
    Inst, OP_BITCAST, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_FUNCTION, OP_LABEL,
    OP_SWITCH, OP_TYPE_INT, build_cfg, def_id, encode, find_functions, ops_of, rewrite_values,
    to_bytes, to_words,
};

const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_SPEC_CONSTANT: u32 = Op::SpecConstant as u32;
const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32;
const OP_TYPE_SAMPLER: u32 = Op::TypeSampler as u32;
const OP_TYPE_SAMPLED_IMAGE: u32 = Op::TypeSampledImage as u32;
const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_RUNTIME_ARRAY: u32 = Op::TypeRuntimeArray as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const SC_UNIFORM_CONSTANT: u32 = StorageClass::UniformConstant as u32;

/// Whether `VICTORY_SAMPLER_HOIST` is on (the default; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_SAMPLER_HOIST")
}

/// Applies spec-constant sampler hoisting and dominated `UniformConstant` descriptor CSE
/// (plus `guard_coalesce::pure_dce` to sweep dead `OpAccessChain`s) when enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    let Some(mut cur) = run(spirv) else {
        return;
    };
    if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
        cur = cleaned;
    }
    *spirv = cur;
}

/// Runs both rewrites on raw SPIR-V bytes, returning `Some(new_bytes)` if anything changed.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut cur = bytes.to_vec();
    let mut changed = false;
    if let Some(next) = hoist_spec_samplers(&cur) {
        cur = next;
        changed = true;
    }
    if let Some(next) = cse_dom_uc_desc(&cur) {
        cur = next;
        changed = true;
    }
    changed.then_some(cur)
}

#[derive(Default)]
struct DescMeta {
    main_fn: u32,
    int32_types: HashSet<u32>,
    spec_consts: HashSet<u32>,
    sampler_types: HashSet<u32>,
    desc_types: HashSet<u32>,
    uc_sampler_arrays: HashSet<u32>,
    uc_desc_vars: HashSet<u32>,
    decorated: HashSet<u32>,
    has_group_decorate: bool,
}

fn scan_desc_meta(w: &[u32], insts: &[Inst]) -> DescMeta {
    let mut m = DescMeta::default();
    let mut elem_of_array: HashMap<u32, u32> = HashMap::new();
    let mut ptr_uc_pointee: HashMap<u32, u32> = HashMap::new();
    for &i in insts {
        let o = ops_of(w, i);
        match i.op {
            OP_FUNCTION => break,
            OP_ENTRY_POINT if m.main_fn == 0 && o.len() >= 2 => m.main_fn = o[1],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 => {
                m.int32_types.insert(o[0]);
            }
            OP_SPEC_CONSTANT if o.len() >= 2 => {
                m.spec_consts.insert(o[1]);
            }
            OP_TYPE_SAMPLER if o.len() == 1 => {
                m.sampler_types.insert(o[0]);
                m.desc_types.insert(o[0]);
            }
            OP_TYPE_IMAGE | OP_TYPE_SAMPLED_IMAGE if !o.is_empty() => {
                m.desc_types.insert(o[0]);
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if o.len() >= 2 => {
                elem_of_array.insert(o[0], o[1]);
            }
            OP_TYPE_POINTER if o.len() == 3 && o[1] == SC_UNIFORM_CONSTANT => {
                ptr_uc_pointee.insert(o[0], o[2]);
            }
            OP_VARIABLE if o.len() >= 3 && o[2] == SC_UNIFORM_CONSTANT => {
                if let Some(&pointee) = ptr_uc_pointee.get(&o[0]) {
                    let elem = elem_of_array.get(&pointee).copied().unwrap_or(pointee);
                    if m.desc_types.contains(&elem) {
                        m.uc_desc_vars.insert(o[1]);
                    }
                    if elem_of_array
                        .get(&pointee)
                        .is_some_and(|e| m.sampler_types.contains(e))
                    {
                        m.uc_sampler_arrays.insert(o[1]);
                    }
                }
            }
            OP_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE
            | OP_MEMBER_DECORATE_STRING
                if !o.is_empty() =>
            {
                m.decorated.insert(o[0]);
            }
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => {
                m.has_group_decorate = true;
            }
            _ => {}
        }
    }
    m
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct HoistKey {
    idx_ty: u32,
    spec_id: u32,
    arr_var: u32,
    ptr_ty: u32,
    sampler_ty: u32,
}

fn hoist_spec_samplers(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_desc_meta(&w, &insts);
    if meta.has_group_decorate || meta.main_fn == 0 || meta.uc_sampler_arrays.is_empty() {
        return None;
    }
    let fns = find_functions(&insts);
    let &(fstart, fend) = fns.iter().find(|&&(s, _)| {
        let o = ops_of(&w, insts[s]);
        o.len() >= 2 && o[1] == meta.main_fn
    })?;
    if !insts[fstart..=fend]
        .iter()
        .all(|i| i.op == OP_SWITCH || defined_id_index(i.op as u16).is_some())
    {
        return None;
    }
    // Find entry block insertion point (right after leading OpVariables).
    let entry_lbl = (fstart + 1..fend).find(|&k| insts[k].op == OP_LABEL)?;
    let mut insert_at = entry_lbl + 1;
    while insert_at < fend && insts[insert_at].op == OP_VARIABLE {
        insert_at += 1;
    }

    // Index undecorated OpBitcast %int32 %spec_const and 1-index OpAccessChain on sampler arrays.
    let mut bc_def: HashMap<u32, (usize, u32, u32)> = HashMap::new(); // id -> (idx, idx_ty, spec_id)
    let mut ac_def: HashMap<u32, (usize, u32, u32, u32)> = HashMap::new(); // id -> (idx, ptr_ty, arr_var, bc_id)
    let mut counts: HashMap<HoistKey, usize> = HashMap::new();
    let mut order: Vec<HoistKey> = Vec::new();
    let mut triples: Vec<(HoistKey, usize, usize, u32, u32, u32)> = Vec::new();
    // (key, bc_inst_idx, ld_inst_idx, bc_id, ac_id, ld_id)

    #[allow(clippy::needless_range_loop)] for k in fstart + 1..fend {
        let i = insts[k];
        let o = ops_of(&w, i);
        match i.op {
            OP_BITCAST if o.len() == 3 => {
                let (ty, res, src) = (o[0], o[1], o[2]);
                if meta.int32_types.contains(&ty)
                    && meta.spec_consts.contains(&src)
                    && !meta.decorated.contains(&res)
                {
                    bc_def.insert(res, (k, ty, src));
                }
            }
            OP_ACCESS_CHAIN if o.len() == 4 => {
                let (ptr_ty, res, base, idx) = (o[0], o[1], o[2], o[3]);
                if meta.uc_sampler_arrays.contains(&base)
                    && bc_def.contains_key(&idx)
                    && !meta.decorated.contains(&res)
                {
                    ac_def.insert(res, (k, ptr_ty, base, idx));
                }
            }
            OP_LOAD if o.len() == 3 => {
                let (ty, res, ptr) = (o[0], o[1], o[2]);
                if meta.sampler_types.contains(&ty)
                    && !meta.decorated.contains(&res)
                    && let Some(&(_, ptr_ty, arr_var, bc_id)) = ac_def.get(&ptr)
                    && let Some(&(bc_k, idx_ty, spec_id)) = bc_def.get(&bc_id)
                {
                    let key = HoistKey { idx_ty, spec_id, arr_var, ptr_ty, sampler_ty: ty };
                    let entry = counts.entry(key).or_insert(0);
                    if *entry == 0 {
                        order.push(key);
                    }
                    *entry += 1;
                    triples.push((key, bc_k, k, bc_id, ptr, res));
                }
            }
            _ => {}
        }
    }

    let mut next_id = w[3];
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let mut hoisted: HashMap<HoistKey, (u32, u32)> = HashMap::new(); // key -> (h_bc, h_ld)
    let mut preamble: Vec<u32> = Vec::new();
    for key in order {
        if counts.get(&key).copied().unwrap_or(0) < 2 {
            continue;
        }
        let h_bc = alloc();
        let h_ac = alloc();
        let h_ld = alloc();
        preamble.extend(encode(OP_BITCAST, &[key.idx_ty, h_bc, key.spec_id]));
        preamble.extend(encode(OP_ACCESS_CHAIN, &[key.ptr_ty, h_ac, key.arr_var, h_bc]));
        preamble.extend(encode(OP_LOAD, &[key.sampler_ty, h_ld, h_ac]));
        hoisted.insert(key, (h_bc, h_ld));
    }
    if hoisted.is_empty() {
        return None;
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut drop_inst: HashSet<usize> = HashSet::new();
    for (key, bc_k, ld_k, bc_id, _ac_id, ld_id) in triples {
        if let Some(&(h_bc, h_ld)) = hoisted.get(&key) {
            remap.insert(ld_id, h_ld);
            drop_inst.insert(ld_k);
            // Only rewrite/drop the bitcast if it belongs to a hoisted key and isn't already remapped.
            if remap.insert(bc_id, h_bc).is_none() {
                drop_inst.insert(bc_k);
            }
        }
    }

    for &i in &insts[fstart..=fend] {
        let ops = &mut w[i.at + 1..i.at + i.len];
        let _ = rewrite_values(i.op, ops, |id| remap.get(&id).copied().unwrap_or(id));
    }

    let mut dropped_ids: HashSet<u32> = HashSet::new();
    for &k in &drop_inst {
        if let Some(d) = def_id(&w, insts[k]) {
            dropped_ids.insert(d);
        }
    }
    let mut out = Vec::with_capacity(w.len() + preamble.len());
    out.extend_from_slice(&w[..5]);
    out[3] = next_id;
    for (k, &i) in insts.iter().enumerate() {
        if k == insert_at {
            out.extend_from_slice(&preamble);
        }
        if drop_inst.contains(&k) {
            continue;
        }
        if super::guard_spv::is_id_annotation(i.op)
            && ops_of(&w, i).first().is_some_and(|id| dropped_ids.contains(id))
        {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    Some(to_bytes(&out))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AcKey {
    ptr_ty: u32,
    base: u32,
    idx: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LdKey {
    res_ty: u32,
    ptr: u32,
}

/// Dominator-tree CSE for undecorated 1-index `UniformConstant` descriptor `OpAccessChain`
/// and no-operand `OpLoad` instructions (never hoists above any branch/guard).
fn cse_dom_uc_desc(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_desc_meta(&w, &insts);
    if meta.has_group_decorate || meta.uc_desc_vars.is_empty() {
        return None;
    }
    let fns = find_functions(&insts);
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut any_change = false;

    for (fstart, fend) in fns {
        if !insts[fstart..=fend]
            .iter()
            .all(|i| i.op == OP_SWITCH || defined_id_index(i.op as u16).is_some())
        {
            continue;
        }
        let Some(cfg) = build_cfg(&w, &insts, fstart, fend) else {
            continue;
        };
        let mut ac_canon: HashMap<AcKey, u32> = HashMap::new();
        let mut ld_canon: HashMap<LdKey, u32> = HashMap::new();
        let mut uc_ac_ids: HashSet<u32> = HashSet::new();
        let mut scoped_remap: HashMap<u32, u32> = HashMap::new();
        let mut fn_remap: HashMap<u32, u32> = HashMap::new();

        let mut ac_undo: Vec<(AcKey, Option<u32>)> = Vec::new();
        let mut ld_undo: Vec<(LdKey, Option<u32>)> = Vec::new();
        let mut ac_id_undo: Vec<u32> = Vec::new();
        let mut remap_undo: Vec<u32> = Vec::new();
        let mut stack: Vec<(usize, bool, [usize; 4])> = vec![(0, false, [0; 4])];

        while let Some((bi, exit, [a0, l0, ai0, r0])) = stack.pop() {
            if exit {
                while ac_undo.len() > a0 {
                    if let Some((k, prev)) = ac_undo.pop() {
                        match prev {
                            Some(p) => { ac_canon.insert(k, p); }
                            None => { ac_canon.remove(&k); }
                        }
                    }
                }
                while ld_undo.len() > l0 {
                    if let Some((k, prev)) = ld_undo.pop() {
                        match prev {
                            Some(p) => { ld_canon.insert(k, p); }
                            None => { ld_canon.remove(&k); }
                        }
                    }
                }
                while ac_id_undo.len() > ai0 {
                    if let Some(id) = ac_id_undo.pop() {
                        uc_ac_ids.remove(&id);
                    }
                }
                while remap_undo.len() > r0 {
                    if let Some(id) = remap_undo.pop() {
                        scoped_remap.remove(&id);
                    }
                }
                continue;
            }
            let marks = [ac_undo.len(), ld_undo.len(), ac_id_undo.len(), remap_undo.len()];
            let (_, bs, be) = cfg.blocks[bi];
            #[allow(clippy::needless_range_loop)] for k in bs..be {
                let i = insts[k];
                let o = ops_of(&w, i);
                if i.op == OP_ACCESS_CHAIN && o.len() == 4 {
                    let (ptr_ty, res, base, idx) = (o[0], o[1], o[2], o[3]);
                    if meta.uc_desc_vars.contains(&base) && !meta.decorated.contains(&res) {
                        let ridx = scoped_remap.get(&idx).copied().unwrap_or(idx);
                        let key = AcKey { ptr_ty, base, idx: ridx };
                        if let Some(&prev) = ac_canon.get(&key) {
                            drop_inst.insert(k);
                            scoped_remap.insert(res, prev);
                            remap_undo.push(res);
                            fn_remap.insert(res, prev);
                        } else {
                            let old = ac_canon.insert(key, res);
                            ac_undo.push((key, old));
                            if uc_ac_ids.insert(res) {
                                ac_id_undo.push(res);
                            }
                        }
                    }
                } else if i.op == OP_LOAD && o.len() == 3 {
                    let (res_ty, res, ptr) = (o[0], o[1], o[2]);
                    if meta.desc_types.contains(&res_ty) && !meta.decorated.contains(&res) {
                        let rptr = scoped_remap.get(&ptr).copied().unwrap_or(ptr);
                        if uc_ac_ids.contains(&rptr) {
                            let key = LdKey { res_ty, ptr: rptr };
                            if let Some(&prev) = ld_canon.get(&key) {
                                drop_inst.insert(k);
                                scoped_remap.insert(res, prev);
                                remap_undo.push(res);
                                fn_remap.insert(res, prev);
                            } else {
                                let old = ld_canon.insert(key, res);
                                ld_undo.push((key, old));
                            }
                        }
                    }
                }
            }
            stack.push((bi, true, marks));
            for &child in cfg.children[bi].iter().rev() {
                stack.push((child, false, [0; 4]));
            }
        }
        if fn_remap.is_empty() {
            continue;
        }
        any_change = true;
        for &i in &insts[fstart..=fend] {
            let ops = &mut w[i.at + 1..i.at + i.len];
            let _ = rewrite_values(i.op, ops, |id| fn_remap.get(&id).copied().unwrap_or(id));
        }
    }
    if !any_change {
        return None;
    }
    let mut dropped_ids: HashSet<u32> = HashSet::new();
    for &k in &drop_inst {
        if let Some(d) = def_id(&w, insts[k]) {
            dropped_ids.insert(d);
        }
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (k, &i) in insts.iter().enumerate() {
        if drop_inst.contains(&k) {
            continue;
        }
        if super::guard_spv::is_id_annotation(i.op)
            && ops_of(&w, i).first().is_some_and(|id| dropped_ids.contains(id))
        {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    Some(to_bytes(&out))
}
