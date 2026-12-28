//! Module metadata, CFG, block splitting, and module rebuilding for [`super::compute_slim_v2`].

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use crate::emitter::cfg_dom::Intervals;
use crate::emitter::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_FUNCTION_END, OP_LABEL, OP_SWITCH,
    encode, is_id_annotation, ops_of, to_bytes,
};

const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;

pub(super) struct ModInfo {
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) f32_ty: u32,
    pub(super) zero_f32: u32,
    pub(super) int_width: HashMap<u32, u32>,
    pub(super) const_int: HashMap<u32, (u32, u64)>,
    pub(super) const_int_key: HashMap<(u32, u64), u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) dec_other: HashSet<u32>,
    pub(super) type_dwords: HashMap<u32, usize>,
    pub(super) struct_members: HashMap<u32, Vec<u32>>,
    pub(super) vec_info: HashMap<u32, (u32, usize)>,
}

impl ModInfo {
    pub(super) fn const_bool(&self, v: bool) -> Option<u32> {
        let id = if v { self.true_id } else { self.false_id };
        (id != 0).then_some(id)
    }

    pub(super) fn ensure_int(
        &mut self,
        ty: u32,
        bits: u64,
        bound: &mut u32,
        new_consts: &mut Vec<Vec<u32>>,
    ) -> Option<u32> {
        let w = *self.int_width.get(&ty)?;
        let masked = if w >= 64 { bits } else { bits & ((1u64 << w) - 1) };
        if let Some(&id) = self.const_int_key.get(&(ty, masked)) {
            return Some(id);
        }
        let id = *bound;
        *bound += 1;
        let inst = if w <= 32 {
            encode(OP_CONSTANT, &[ty, id, masked as u32])
        } else {
            encode(OP_CONSTANT, &[ty, id, masked as u32, (masked >> 32) as u32])
        };
        new_consts.push(inst);
        self.const_int.insert(id, (ty, masked));
        self.const_int_key.insert((ty, masked), id);
        Some(id)
    }

    pub(super) fn ensure_zero_f32(
        &mut self,
        bound: &mut u32,
        new_consts: &mut Vec<Vec<u32>>,
    ) -> Option<u32> {
        if self.zero_f32 != 0 {
            return Some(self.zero_f32);
        }
        if self.f32_ty == 0 {
            return None;
        }
        let id = *bound;
        *bound += 1;
        new_consts.push(encode(OP_CONSTANT, &[self.f32_ty, id, 0]));
        self.zero_f32 = id;
        self.const_f32.insert(id, 0);
        Some(id)
    }

    pub(super) fn is_int_zero(&self, id: u32) -> bool {
        self.const_int.get(&id).is_some_and(|&(_, v)| v == 0)
    }
}

pub(super) struct Blk {
    pub(super) label: u32,
    pub(super) label_w: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
}

pub(super) fn scan_info(w: &[u32], insts: &[Inst]) -> Option<ModInfo> {
    let mut m = ModInfo {
        glsl_id: 0,
        bool_ty: 0,
        true_id: 0,
        false_id: 0,
        f32_ty: 0,
        zero_f32: 0,
        int_width: HashMap::new(),
        const_int: HashMap::new(),
        const_int_key: HashMap::new(),
        const_f32: HashMap::new(),
        dec_other: HashSet::new(),
        type_dwords: HashMap::new(),
        struct_members: HashMap::new(),
        vec_info: HashMap::new(),
    };
    for &i in insts {
        if GROUPS.contains(&i.op) {
            return None;
        }
        if i.op == OP_FUNCTION {
            break;
        }
        let o = ops_of(w, i);
        match i.op {
            OP_EXT_INST_IMPORT
                if o.len() >= 5 && o[1..5] == [0x4c534c47, 0x6474732e, 0x3035342e, 0] =>
            {
                m.glsl_id = o[0];
            }
            OP_DECORATE if o.len() >= 2 => {
                if o[1] != Decoration::NoContraction as u32 {
                    m.dec_other.insert(o[0]);
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                m.dec_other.insert(o[0]);
            }
            OP_TYPE_BOOL if !o.is_empty() => m.bool_ty = o[0],
            OP_TYPE_INT if o.len() == 3 => {
                m.int_width.insert(o[0], o[1]);
                m.type_dwords.insert(o[0], (o[1] as usize).div_ceil(32));
            }
            OP_TYPE_FLOAT if o.len() == 2 => {
                if o[1] == 32 {
                    m.f32_ty = o[0];
                }
                m.type_dwords.insert(o[0], (o[1] as usize).div_ceil(32));
            }
            OP_TYPE_VECTOR if o.len() == 3 => {
                let e = m.type_dwords.get(&o[1]).copied().unwrap_or(1);
                m.type_dwords.insert(o[0], e * o[2] as usize);
                m.vec_info.insert(o[0], (o[1], o[2] as usize));
            }
            OP_TYPE_STRUCT if !o.is_empty() => {
                let mems = o[1..].to_vec();
                let dw: usize = mems.iter().map(|t| m.type_dwords.get(t).copied().unwrap_or(1)).sum();
                m.type_dwords.insert(o[0], dw);
                m.struct_members.insert(o[0], mems);
            }
            OP_TYPE_POINTER if o.len() == 3 => {
                if o[1] == StorageClass::PhysicalStorageBuffer as u32 {
                    m.type_dwords.insert(o[0], 2);
                }
            }
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == m.bool_ty => m.true_id = o[1],
            OP_CONSTANT_FALSE if o.len() == 2 && o[0] == m.bool_ty => m.false_id = o[1],
            OP_CONSTANT if o.len() >= 3 => {
                if let Some(&bw) = m.int_width.get(&o[0]) {
                    let v = if bw <= 32 {
                        u64::from(o[2])
                    } else if o.len() >= 4 {
                        u64::from(o[2]) | (u64::from(o[3]) << 32)
                    } else {
                        continue;
                    };
                    m.const_int.insert(o[1], (o[0], v));
                    if !m.dec_other.contains(&o[1]) {
                        m.const_int_key.entry((o[0], v)).or_insert(o[1]);
                    }
                } else if o[0] == m.f32_ty && o.len() == 3 {
                    m.const_f32.insert(o[1], o[2]);
                    if o[2] == 0 && m.zero_f32 == 0 {
                        m.zero_f32 = o[1];
                    }
                }
            }
            _ => {}
        }
    }
    Some(m)
}

#[allow(clippy::type_complexity)] pub(super) fn split_blocks(w: &[u32], slice: &[Inst]) -> Option<(Vec<Vec<u32>>, Vec<Blk>, Vec<u32>)> {
    let (mut prefix, mut blocks, mut fn_end, mut in_body) =
        (Vec::new(), Vec::<Blk>::new(), Vec::new(), false);
    for &i in slice {
        let words = w[i.at..i.at + i.len].to_vec();
        if i.op == OP_LABEL {
            in_body = true;
            blocks.push(Blk { label: words[1], label_w: words, insts: Vec::new() });
        } else if !in_body {
            prefix.push(words);
        } else if i.op == OP_FUNCTION_END {
            fn_end = words;
        } else if let Some(b) = blocks.last_mut() {
            b.insts.push(words);
        }
    }
    (!blocks.is_empty() && !fn_end.is_empty()).then_some((prefix, blocks, fn_end))
}

#[allow(clippy::type_complexity)] pub(super) fn build_cfg_preds(blocks: &[Blk]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<bool>, Intervals) {
    let n = blocks.len();
    let lbl_to: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let mut succs = vec![Vec::new(); n];
    for (k, b) in blocks.iter().enumerate() {
        let Some(t) = b.insts.last() else { continue };
        let op = t[0] & 0xffff;
        if op == OP_BRANCH && t.len() >= 2 {
            if let Some(&s) = lbl_to.get(&t[1]) {
                succs[k].push(s);
            }
        } else if op == OP_BRANCH_CONDITIONAL && t.len() >= 4 {
            for &l in &[t[2], t[3]] {
                if let Some(&s) = lbl_to.get(&l) && !succs[k].contains(&s) {
                    succs[k].push(s);
                }
            }
        } else if op == OP_SWITCH && t.len() >= 3 {
            if let Some(&s) = lbl_to.get(&t[2]) && !succs[k].contains(&s) {
                succs[k].push(s);
            }
            for &l in t[3..].iter().skip(1).step_by(2) {
                if let Some(&s) = lbl_to.get(&l) && !succs[k].contains(&s) {
                    succs[k].push(s);
                }
            }
        }
    }
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                stack.push(v);
            }
        }
    }
    let mut preds = vec![Vec::new(); n];
    for (u, ss) in succs.iter().enumerate() {
        if !reachable[u] {
            continue;
        }
        for &v in ss {
            if reachable[v] {
                preds[v].push(u);
            }
        }
    }
    let (iv, _, _) = Intervals::build(&reachable, &preds);
    (preds, succs, reachable, iv)
}

#[inline]
pub(super) fn def_id_w(iw: &[u32]) -> Option<u32> {
    let idx = defined_id_index((iw[0] & 0xffff) as u16)??;
    iw.get(1 + idx).copied()
}

pub(super) fn rebuild_module(
    w: &[u32],
    insts: &[Inst],
    first_fn: usize,
    bound: u32,
    new_consts: &[Vec<u32>],
    blobs: &[(usize, usize, Vec<u32>)],
    deleted: &HashSet<u32>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    let (mut bi, mut idx) = (0usize, 0usize);
    while idx < insts.len() {
        if idx == first_fn {
            for c in new_consts {
                out.extend_from_slice(c);
            }
        }
        if bi < blobs.len() && idx == blobs[bi].0 {
            out.extend_from_slice(&blobs[bi].2);
            idx = blobs[bi].1 + 1;
            bi += 1;
            continue;
        }
        let inst = insts[idx];
        if !(is_id_annotation(inst.op) && ops_of(w, inst).first().is_some_and(|t| deleted.contains(t))) {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
        idx += 1;
    }
    to_bytes(&out)
}
