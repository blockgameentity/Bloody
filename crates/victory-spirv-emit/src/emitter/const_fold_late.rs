//! Late exact constant folding and global dead `OpConstant`/`OpConstantNull` sweep
//! (`VICTORY_CONST_FOLD_LATE`, default on, `=0` off).
//!
//! Runs after `scalar_opt`, `cast_join`, and `mem2reg_late`, cleaning up constants exposed
//! by earlier passes:
//! 1. **Constant `OpBitcast` folding**: 32-bit scalar `OpBitcast %dst %src_const` ->
//!    `OpConstant %dst <bits>` (never constructing `OpConstant %float` for NaN payloads).
//! 2. **Exact integer-to-float constant folding**: `OpConvertSToF` / `OpConvertUToF` on
//!    32-bit integer constants whose IEEE-754 conversion to `f32` is exact (including `0 -> +0.0`,
//!    identical under all rounding modes).
//! 3. **Global dead `OpConstant` / `OpConstantNull` sweep**: drops undecorated constants with
//!    zero ID-operand references anywhere in the module (and orphaned `OpName`s).

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_spv::{
    Inst, OP_BITCAST, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST,
    OP_FUNCTION, OP_FUNCTION_END, OP_LABEL, OP_LOOP_MERGE, OP_NAME, OP_SELECTION_MERGE, OP_SWITCH,
    OP_TYPE_INT, def_id, encode, find_functions, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_CONVERT_S_TO_F: u32 = Op::ConvertSToF as u32;
const OP_CONVERT_U_TO_F: u32 = Op::ConvertUToF as u32;
const OP_MEMBER_NAME: u32 = Op::MemberName as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_SPEC_CONSTANT: u32 = Op::SpecConstant as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_COMPOSITE_INSERT: u32 = Op::CompositeInsert as u32;
const OP_VECTOR_SHUFFLE: u32 = Op::VectorShuffle as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
const OP_EXECUTION_MODE_ID: u32 = 331;
const OP_CAPABILITY: u32 = Op::Capability as u32;
const OP_EXTENSION: u32 = Op::Extension as u32;
const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
const OP_MEMORY_MODEL: u32 = Op::MemoryModel as u32;
const OP_STRING: u32 = Op::String as u32;
const OP_SOURCE: u32 = Op::Source as u32;
const OP_SOURCE_CONTINUED: u32 = Op::SourceContinued as u32;
const OP_SOURCE_EXTENSION: u32 = Op::SourceExtension as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32;
const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_MATRIX: u32 = Op::TypeMatrix as u32;
const OP_TYPE_FUNCTION: u32 = Op::TypeFunction as u32;
const OP_TYPE_RUNTIME_ARRAY: u32 = Op::TypeRuntimeArray as u32;
const OP_TYPE_SAMPLED_IMAGE: u32 = Op::TypeSampledImage as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = Op::SpecConstantComposite as u32;

/// Whether `VICTORY_CONST_FOLD_LATE` is on (the default; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_CONST_FOLD_LATE")
}

/// Applies late constant folding and dead constant sweeping when enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Scalar32 {
    I32,
    U32,
    F32,
}

#[inline]
fn is_nan_bits(bits: u32) -> bool {
    (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0
}

#[inline]
fn exact_s32_to_f32(v: i32) -> Option<u32> {
    if v == 0 {
        return Some(0);
    }
    let f = v as f32;
    (f.is_finite() && (f as i64) == (v as i64)).then_some(f.to_bits())
}

#[inline]
fn exact_u32_to_f32(v: u32) -> Option<u32> {
    if v == 0 {
        return Some(0);
    }
    let f = v as f32;
    (f.is_finite() && (f as u64) == (v as u64)).then_some(f.to_bits())
}

/// Runs constant `OpBitcast`, exact `OpConvert[SU]ToF`, and dead `OpConstant`/`OpConstantNull` sweep.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut cur = bytes.to_vec();
    let mut changed = false;
    if let Some(next) = fold_const_casts(&cur) {
        cur = next;
        changed = true;
    }
    if let Some(next) = sweep_dead_consts(&cur) {
        cur = next;
        changed = true;
    }
    changed.then_some(cur)
}

fn fold_const_casts(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let mut ty_kind: HashMap<u32, Scalar32> = HashMap::new();
    let mut const_bits: HashMap<u32, (Scalar32, u32)> = HashMap::new();
    let mut const_by_bits: HashMap<(u32, u32), u32> = HashMap::new(); // (ty_id, bits) -> id
    let mut decorated: HashSet<u32> = HashSet::new();
    let mut has_group_dec = false;
    let mut first_fn = insts.len();

    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(&w, i);
        match i.op {
            OP_FUNCTION => {
                first_fn = idx;
                break;
            }
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 => {
                let kind = if o[2] == 1 { Scalar32::I32 } else { Scalar32::U32 };
                ty_kind.insert(o[0], kind);
            }
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => {
                ty_kind.insert(o[0], Scalar32::F32);
            }
            OP_CONSTANT if o.len() == 3 => {
                if let Some(&kind) = ty_kind.get(&o[0]) {
                    const_bits.insert(o[1], (kind, o[2]));
                    const_by_bits.entry((o[0], o[2])).or_insert(o[1]);
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                if let Some(&kind) = ty_kind.get(&o[0]) {
                    const_bits.insert(o[1], (kind, 0));
                    const_by_bits.entry((o[0], 0)).or_insert(o[1]);
                }
            }
            OP_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE
            | OP_MEMBER_DECORATE_STRING
                if !o.is_empty() =>
            {
                decorated.insert(o[0]);
            }
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => has_group_dec = true,
            _ => {}
        }
    }
    if has_group_dec || first_fn == insts.len() || const_bits.is_empty() {
        return None;
    }

    let mut next_id = w[3];
    let mut new_consts: Vec<u32> = Vec::new();
    let mut ensure_const = |ty: u32, bits: u32| -> u32 {
        if let Some(&id) = const_by_bits.get(&(ty, bits)) {
            return id;
        }
        let id = next_id;
        next_id += 1;
        new_consts.extend(encode(OP_CONSTANT, &[ty, id, bits]));
        const_by_bits.insert((ty, bits), id);
        id
    };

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
        let mut fn_remap: HashMap<u32, u32> = HashMap::new();
        for (k, &i) in insts.iter().enumerate().take(fend).skip(fstart + 1) {
            let o = ops_of(&w, i);
            if o.len() != 3 || decorated.contains(&o[1]) {
                continue;
            }
            let (dst_ty, res, src) = (o[0], o[1], o[2]);
            let Some(&(src_kind, bits)) = const_bits.get(&src) else {
                continue;
            };
            let folded = match i.op {
                OP_BITCAST => match ty_kind.get(&dst_ty).copied() {
                    Some(Scalar32::F32) if is_nan_bits(bits) => None,
                    Some(_) => Some(ensure_const(dst_ty, bits)),
                    None => None,
                },
                OP_CONVERT_S_TO_F
                    if ty_kind.get(&dst_ty) == Some(&Scalar32::F32)
                        && matches!(src_kind, Scalar32::I32 | Scalar32::U32) =>
                {
                    exact_s32_to_f32(bits as i32).map(|fb| ensure_const(dst_ty, fb))
                }
                OP_CONVERT_U_TO_F
                    if ty_kind.get(&dst_ty) == Some(&Scalar32::F32)
                        && matches!(src_kind, Scalar32::I32 | Scalar32::U32) =>
                {
                    exact_u32_to_f32(bits).map(|fb| ensure_const(dst_ty, fb))
                }
                _ => None,
            };
            if let Some(cid) = folded {
                fn_remap.insert(res, cid);
                drop_inst.insert(k);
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
    let mut out = Vec::with_capacity(w.len() + new_consts.len());
    out.extend_from_slice(&w[..5]);
    out[3] = next_id;
    for (k, &i) in insts.iter().enumerate() {
        if k == first_fn {
            out.extend_from_slice(&new_consts);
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

/// Marks every ID operand read by `i` in `used`, avoiding literal words where known.
fn mark_id_uses(w: &[u32], i: Inst, used: &mut [bool]) {
    let mut mark = |id: u32| {
        if let Some(slot) = used.get_mut(id as usize) {
            *slot = true;
        }
    };
    let o = ops_of(w, i);
    match i.op {
        OP_NAME
        | OP_CAPABILITY
        | OP_EXTENSION
        | OP_EXT_INST_IMPORT
        | OP_MEMORY_MODEL
        | OP_STRING
        | OP_SOURCE
        | OP_SOURCE_CONTINUED
        | OP_SOURCE_EXTENSION
        | OP_LABEL
        | OP_BRANCH
        | OP_LOOP_MERGE
        | OP_SELECTION_MERGE
        | OP_TYPE_INT
        | OP_TYPE_FLOAT
        | OP_TYPE_IMAGE
        | OP_FUNCTION_END => {}
        OP_MEMBER_NAME | OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_STRING
        | OP_MEMBER_DECORATE_STRING | OP_EXECUTION_MODE => {
            if let Some(&id) = o.first() {
                mark(id);
            }
        }
        OP_DECORATE_ID => {
            if let Some(&id) = o.first() {
                mark(id);
            }
            for &id in o.get(2..).unwrap_or(&[]) {
                mark(id);
            }
        }
        OP_EXECUTION_MODE_ID => {
            if let Some(&id) = o.first() {
                mark(id);
            }
            for &id in o.get(2..).unwrap_or(&[]) {
                mark(id);
            }
        }
        OP_ENTRY_POINT => {
            if let Some(&id) = o.get(1) {
                mark(id);
            }
            // Skip null-terminated UTF-8 name string starting at o[2], then interface IDs.
            let mut k = 2usize;
            while k < o.len() {
                let word = o[k];
                k += 1;
                if word.to_le_bytes().contains(&0) {
                    break;
                }
            }
            for &id in o.get(k..).unwrap_or(&[]) {
                mark(id);
            }
        }
        OP_CONSTANT | OP_SPEC_CONSTANT => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
        }
        OP_CONSTANT_NULL => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
        }
        OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE | OP_TYPE_STRUCT | OP_TYPE_FUNCTION => {
            for &id in o {
                mark(id);
            }
        }
        OP_TYPE_ARRAY => {
            if o.len() >= 3 {
                mark(o[1]);
                mark(o[2]);
            }
        }
        OP_TYPE_RUNTIME_ARRAY | OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_SAMPLED_IMAGE => {
            if let Some(&id) = o.get(1) {
                mark(id);
            }
        }
        OP_TYPE_POINTER => {
            if let Some(&id) = o.get(2) {
                mark(id);
            }
        }
        OP_VARIABLE => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            for &id in o.get(3..).unwrap_or(&[]) {
                mark(id);
            }
        }
        OP_SWITCH | OP_BRANCH_CONDITIONAL => {
            if let Some(&id) = o.first() {
                mark(id);
            }
        }
        OP_PHI => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            for pair in o.get(2..).unwrap_or(&[]).as_chunks::<2>().0.iter() {
                mark(pair[0]);
            }
        }
        OP_LOAD => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            if let Some(&ptr) = o.get(2) {
                mark(ptr);
            }
        }
        OP_STORE => {
            for &id in o.iter().take(2) {
                mark(id);
            }
        }
        OP_COMPOSITE_EXTRACT => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            if let Some(&src) = o.get(2) {
                mark(src);
            }
        }
        OP_COMPOSITE_INSERT => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            if let Some(&obj) = o.get(2) {
                mark(obj);
            }
            if let Some(&comp) = o.get(3) {
                mark(comp);
            }
        }
        OP_VECTOR_SHUFFLE => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            for &id in o.get(2..4).unwrap_or(&[]) {
                mark(id);
            }
        }
        OP_EXT_INST => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            if let Some(&set) = o.get(2) {
                mark(set);
            }
            for &id in o.get(4..).unwrap_or(&[]) {
                mark(id);
            }
        }
        OP_FUNCTION => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            if let Some(&fty) = o.get(3) {
                mark(fty);
            }
        }
        OP_FUNCTION_CALL => {
            if let Some(&ty) = o.first() {
                mark(ty);
            }
            for &id in o.get(2..).unwrap_or(&[]) {
                mark(id);
            }
        }
        _ => match defined_id_index(i.op as u16) {
            Some(Some(1)) => {
                if let Some(&ty) = o.first() {
                    mark(ty);
                }
                for &id in o.get(2..).unwrap_or(&[]) {
                    mark(id);
                }
            }
            _ => {
                for &id in o {
                    mark(id);
                }
            }
        },
    }
}

fn sweep_dead_consts(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let bound = (w[3] as usize).max(1) + 1;
    let mut used = vec![false; bound];
    let mut decorated = vec![false; bound];
    let mut has_group_dec = false;
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => has_group_dec = true,
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING | OP_MEMBER_DECORATE
            | OP_MEMBER_DECORATE_STRING
                if !o.is_empty() =>
            {
                if let Some(slot) = decorated.get_mut(o[0] as usize) {
                    *slot = true;
                }
            }
            _ => {}
        }
        mark_id_uses(&w, i, &mut used);
    }
    if has_group_dec {
        return None;
    }

    let mut dropped_ids: HashSet<u32> = HashSet::new();
    let mut drop_inst = vec![false; insts.len()];
    for (k, &i) in insts.iter().enumerate() {
        if i.op == OP_FUNCTION {
            break;
        }
        if matches!(i.op, OP_CONSTANT | OP_CONSTANT_NULL)
            && let Some(id) = ops_of(&w, i).get(1).copied()
            && (id as usize) < bound
            && !used[id as usize]
            && !decorated[id as usize]
        {
            drop_inst[k] = true;
            dropped_ids.insert(id);
        }
    }
    if dropped_ids.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (k, &i) in insts.iter().enumerate() {
        if drop_inst[k] {
            continue;
        }
        if i.op == OP_NAME && ops_of(&w, i).first().is_some_and(|id| dropped_ids.contains(id)) {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    Some(to_bytes(&out))
}
