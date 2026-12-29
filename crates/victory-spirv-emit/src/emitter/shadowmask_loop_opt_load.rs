//! PhysicalStorageBuffer vector load narrowing for [`super::shadowmask_loop_opt`]
//! (`VICTORY_SHADOWMASK_LOOP_OPT=1`).
//!
//! Shadowmask descriptor/header checks emit 128-bit `OpLoad %v4int` (4 regs)
//! from `PhysicalStorageBuffer` addresses and only extract a single component
//! (`0` or `2`) or a contiguous pair (`(0, 1)` or `(2, 3)`). Narrowing to a
//! 32-bit scalar load (at `addr + 4*c`) or 64-bit `v2` load (at `addr` or
//! `addr + 8`) with `Aligned 4` preserves exact memory semantics while cutting
//! live dwords (4 -> 1 or 4 -> 2) and memory fetch width.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_FUNCTION, encode, find_functions, is_id_annotation,
    ops_of, rewrite_values, to_bytes, to_words,
};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_CONVERT_UTOPTR: u32 = Op::ConvertUToPtr as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_PHI: u32 = Op::Phi as u32;
const MEM_OPERAND_ALIGNED: u32 = 0x2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoadStats {
    pub(crate) narrowed_scalar: usize,
    pub(crate) narrowed_vec2: usize,
}

impl LoadStats {
    pub(crate) fn any(self) -> bool {
        self.narrowed_scalar > 0 || self.narrowed_vec2 > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.narrowed_scalar += o.narrowed_scalar;
        self.narrowed_vec2 += o.narrowed_vec2;
    }
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&n) if n != id => id = n,
            _ => break,
        }
    }
    id
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, LoadStats)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;

    let mut scalar32_tys: HashSet<u32> = HashSet::new();
    let mut int64_tys: HashSet<u32> = HashSet::new();
    let mut vec_info: HashMap<u32, (u32, u32)> = HashMap::new(); // vec_ty -> (elem_ty, count)
    let mut vec2_by_elem: HashMap<u32, u32> = HashMap::new();
    let mut psb_ptr_ty: HashMap<u32, u32> = HashMap::new(); // pointee_ty -> ptr_ty
    let mut psb_ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut u64_const_by_val: HashMap<(u32, u64), u32> = HashMap::new();
    let mut pinned: HashSet<u32> = HashSet::new();

    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 => {
                scalar32_tys.insert(o[0]);
            }
            OP_TYPE_INT if o.len() == 3 && o[1] == 64 => {
                int64_tys.insert(o[0]);
            }
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => {
                scalar32_tys.insert(o[0]);
            }
            OP_TYPE_VECTOR if o.len() == 3 => {
                vec_info.insert(o[0], (o[1], o[2]));
                if o[2] == 2 {
                    vec2_by_elem.insert(o[1], o[0]);
                }
            }
            OP_TYPE_POINTER if o.len() == 3 && o[1] == StorageClass::PhysicalStorageBuffer as u32 => {
                psb_ptr_ty.insert(o[2], o[0]);
                psb_ptr_pointee.insert(o[0], o[2]);
            }
            OP_CONSTANT if o.len() == 4 && int64_tys.contains(&o[0]) => {
                let val = (o[2] as u64) | ((o[3] as u64) << 32);
                u64_const_by_val.insert((o[0], val), o[1]);
            }
            op if is_id_annotation(op) && !o.is_empty() => {
                pinned.insert(o[0]);
            }
            _ => {}
        }
    }

    if vec_info.is_empty() || psb_ptr_pointee.is_empty() {
        return None;
    }

    let mut bound = w[3];
    let mut new_decls: Vec<Vec<u32>> = Vec::new();
    let mut remove: HashSet<usize> = HashSet::new();
    let mut replace: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut stats = LoadStats::default();

    let ensure_psb_ptr = |pointee: u32,
                          bound: &mut u32,
                          map: &mut HashMap<u32, u32>,
                          decls: &mut Vec<Vec<u32>>|
     -> u32 {
        if let Some(&p) = map.get(&pointee) {
            return p;
        }
        let id = *bound;
        *bound += 1;
        decls.push(encode(
            OP_TYPE_POINTER,
            &[id, StorageClass::PhysicalStorageBuffer as u32, pointee],
        ));
        map.insert(pointee, id);
        id
    };
    let ensure_vec2 = |elem: u32,
                       bound: &mut u32,
                       map: &mut HashMap<u32, u32>,
                       decls: &mut Vec<Vec<u32>>|
     -> u32 {
        if let Some(&v) = map.get(&elem) {
            return v;
        }
        let id = *bound;
        *bound += 1;
        decls.push(encode(OP_TYPE_VECTOR, &[id, elem, 2]));
        map.insert(elem, id);
        id
    };
    let ensure_i64_const = |ty: u32,
                            val: u64,
                            bound: &mut u32,
                            map: &mut HashMap<(u32, u64), u32>,
                            decls: &mut Vec<Vec<u32>>|
     -> u32 {
        if let Some(&c) = map.get(&(ty, val)) {
            return c;
        }
        let id = *bound;
        *bound += 1;
        decls.push(encode(OP_CONSTANT, &[ty, id, val as u32, (val >> 32) as u32]));
        map.insert((ty, val), id);
        id
    };

    for (fstart, fend) in find_functions(&insts) {
        // Track def types and OpConvertUToPtr origins inside this function.
        let mut val_ty: HashMap<u32, u32> = HashMap::new();
        let mut ptr_origin: HashMap<u32, (u32, u32)> = HashMap::new(); // ptr_id -> (pointee_ty, addr_id)
        let mut ex_info: HashMap<usize, (u32, u32, u32, u32)> = HashMap::new(); // idx -> (ty, id, agg, comp)
        let mut uses: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut bad_use: HashSet<u32> = HashSet::new();

        for (offset, &i) in insts[fstart..=fend].iter().enumerate() {
            let idx = fstart + offset;
            let o = ops_of(&w, i);
            match i.op {
                OP_CONVERT_UTOPTR if o.len() == 3 => {
                    val_ty.insert(o[1], o[0]);
                    if let Some(&pointee) = psb_ptr_pointee.get(&o[0]) {
                        ptr_origin.insert(o[1], (pointee, o[2]));
                    }
                }
                OP_COMPOSITE_EXTRACT if o.len() == 4 => {
                    val_ty.insert(o[1], o[0]);
                    ex_info.insert(idx, (o[0], o[1], o[2], o[3]));
                }
                _ => {
                    if let Some(Some(1)) = victory_spirv::opt::defined_id_index(i.op as u16)
                        && o.len() >= 2
                    {
                        val_ty.insert(o[1], o[0]);
                    }
                }
            }
            if i.op == OP_PHI && o.len() >= 4 && (o.len() - 2) % 2 == 0 {
                for p in o[2..].as_chunks::<2>().0.iter() {
                    uses.entry(p[0]).or_default().push(idx);
                }
            } else if i.op != OP_FUNCTION {
                let mut tmp = o.to_vec();
                let ok = rewrite_values(i.op, &mut tmp, |v| {
                    uses.entry(v).or_default().push(idx);
                    v
                });
                if !ok {
                    for &v in o {
                        bad_use.insert(v);
                    }
                }
            }
        }

        // Address types can also come from globals/constants/function params.
        for &i in &insts[..first_fn] {
            let o = ops_of(&w, i);
            if (i.op == OP_CONSTANT
                || i.op == Op::ConstantNull as u32
                || i.op == Op::Undef as u32
                || i.op == Op::SpecConstant as u32)
                && o.len() >= 2
            {
                val_ty.insert(o[1], o[0]);
            }
        }

        for (offset, &i) in insts[fstart..=fend].iter().enumerate() {
            let idx = fstart + offset;
            if i.op != OP_LOAD {
                continue;
            }
            let o = ops_of(&w, i);
            // Allow plain OpLoad or OpLoad ... Aligned <mult-of-4 >= 4>.
            let has_aligned = if o.len() == 3 {
                false
            } else if o.len() == 5 && o[3] == MEM_OPERAND_ALIGNED && o[4] >= 4 && o[4] % 4 == 0 {
                true
            } else {
                continue;
            };
            let (ty, load_id, ptr_id) = (o[0], o[1], o[2]);
            if pinned.contains(&load_id) || bad_use.contains(&load_id) {
                continue;
            }
            let Some(&(elem_ty, count)) = vec_info.get(&ty) else { continue };
            if !(2..=4).contains(&count) || !scalar32_tys.contains(&elem_ty) {
                continue;
            }
            let Some(&(pointee, addr_id)) = ptr_origin.get(&ptr_id) else { continue };
            if pointee != ty {
                continue;
            }
            let Some(&addr_ty) = val_ty.get(&addr_id) else { continue };
            if !int64_tys.contains(&addr_ty) {
                continue;
            }
            let Some(ulist) = uses.get(&load_id) else { continue };
            if ulist.is_empty() {
                continue;
            }
            let mut comps: Vec<u32> = Vec::new();
            let mut ok = true;
            for &uidx in ulist {
                if let Some(&(ex_ty, ex_id, agg, c)) = ex_info.get(&uidx)
                    && agg == load_id
                    && ex_ty == elem_ty
                    && c < count
                    && !pinned.contains(&ex_id)
                {
                    if !comps.contains(&c) {
                        comps.push(c);
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            comps.sort_unstable();

            if comps.len() == 1 {
                let c = comps[0];
                let new_ptr_ty = ensure_psb_ptr(elem_ty, &mut bound, &mut psb_ptr_ty, &mut new_decls);
                let mut repl = Vec::with_capacity(3);
                let use_addr = if c == 0 {
                    addr_id
                } else {
                    let off = ensure_i64_const(
                        addr_ty,
                        (c as u64) * 4,
                        &mut bound,
                        &mut u64_const_by_val,
                        &mut new_decls,
                    );
                    let na = bound;
                    bound += 1;
                    repl.push(encode(OP_IADD, &[addr_ty, na, addr_id, off]));
                    na
                };
                let new_ptr = bound;
                bound += 1;
                repl.push(encode(OP_CONVERT_UTOPTR, &[new_ptr_ty, new_ptr, use_addr]));
                let new_load = bound;
                bound += 1;
                if has_aligned {
                    repl.push(encode(OP_LOAD, &[elem_ty, new_load, new_ptr, MEM_OPERAND_ALIGNED, 4]));
                } else {
                    repl.push(encode(OP_LOAD, &[elem_ty, new_load, new_ptr]));
                }
                replace.insert(idx, repl);
                for &uidx in ulist {
                    let (_, ex_id, _, _) = ex_info[&uidx];
                    alias.insert(ex_id, new_load);
                    remove.insert(uidx);
                }
                stats.narrowed_scalar += 1;
            } else if count >= 3 && (comps == [0, 1] || comps == [2, 3]) {
                let base_comp = comps[0];
                let v2_ty = ensure_vec2(elem_ty, &mut bound, &mut vec2_by_elem, &mut new_decls);
                let new_ptr_ty = ensure_psb_ptr(v2_ty, &mut bound, &mut psb_ptr_ty, &mut new_decls);
                let mut repl = Vec::with_capacity(3);
                let use_addr = if base_comp == 0 {
                    addr_id
                } else {
                    let off = ensure_i64_const(
                        addr_ty,
                        (base_comp as u64) * 4,
                        &mut bound,
                        &mut u64_const_by_val,
                        &mut new_decls,
                    );
                    let na = bound;
                    bound += 1;
                    repl.push(encode(OP_IADD, &[addr_ty, na, addr_id, off]));
                    na
                };
                let new_ptr = bound;
                bound += 1;
                repl.push(encode(OP_CONVERT_UTOPTR, &[new_ptr_ty, new_ptr, use_addr]));
                let new_load = bound;
                bound += 1;
                if has_aligned {
                    repl.push(encode(OP_LOAD, &[v2_ty, new_load, new_ptr, MEM_OPERAND_ALIGNED, 4]));
                } else {
                    repl.push(encode(OP_LOAD, &[v2_ty, new_load, new_ptr]));
                }
                replace.insert(idx, repl);
                for &uidx in ulist {
                    let (ex_ty, ex_id, _, c) = ex_info[&uidx];
                    replace.insert(
                        uidx,
                        vec![encode(OP_COMPOSITE_EXTRACT, &[ex_ty, ex_id, new_load, c - base_comp])],
                    );
                }
                stats.narrowed_vec2 += 1;
            }
        }
    }

    if !stats.any() {
        return None;
    }

    let mut out = Vec::with_capacity(w.len() + new_decls.len() * 5 + replace.len() * 8);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == first_fn {
            for d in &new_decls {
                out.extend_from_slice(d);
            }
        }
        if remove.contains(&idx) {
            continue;
        }
        if let Some(repl) = replace.get(&idx) {
            for rw in repl {
                let mut tmp = rw.clone();
                let op = tmp[0] & 0xffff;
                if !alias.is_empty() {
                    rewrite_values(op, &mut tmp[1..], |v| resolve(&alias, v));
                }
                out.extend_from_slice(&tmp);
            }
        } else {
            let mut tmp = w[i.at..i.at + i.len].to_vec();
            if idx >= first_fn && !alias.is_empty() {
                rewrite_values(i.op, &mut tmp[1..], |v| resolve(&alias, v));
            }
            out.extend_from_slice(&tmp);
        }
    }
    Some((to_bytes(&out), stats))
}
