//! Shared SPIR-V module/function IR and pure-instruction helpers for
//! [`super::hair_sim_slim`].

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

pub(super) use super::cfg::{Cfg, after_phis, before_term, remap_func};

pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
pub(super) const OP_DECORATE_STRING: u32 = super::super::guard_spv::OP_DECORATE_STRING;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_PARAMETER: u32 = Op::FunctionParameter as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_FADD: u32 = Op::FAdd as u32;
pub(super) const OP_FSUB: u32 = Op::FSub as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_FDIV: u32 = Op::FDiv as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_SHIFT_RIGHT_LOGICAL: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHIFT_RIGHT_ARITH: u32 = Op::ShiftRightArithmetic as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_NOT: u32 = Op::Not as u32;
pub(super) const OP_BF_UEXTRACT: u32 = Op::BitFieldUExtract as u32;
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_SCONVERT: u32 = Op::SConvert as u32;
pub(super) const OP_CONVERT_UTOF: u32 = Op::ConvertUToF as u32;
pub(super) const OP_CONVERT_STOF: u32 = Op::ConvertSToF as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_IS_NAN: u32 = Op::IsNan as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
pub(super) const OP_UGT: u32 = Op::UGreaterThan as u32;
pub(super) const OP_SGT: u32 = Op::SGreaterThan as u32;
pub(super) const OP_UGE: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
pub(super) const OP_ULT: u32 = Op::ULessThan as u32;
pub(super) const OP_SLT: u32 = Op::SLessThan as u32;
pub(super) const OP_ULE: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_SLE: u32 = Op::SLessThanEqual as u32;
pub(super) const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
pub(super) const OP_FORD_NE: u32 = Op::FOrdNotEqual as u32;
pub(super) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
pub(super) const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
pub(super) const OP_FORD_LE: u32 = Op::FOrdLessThanEqual as u32;
pub(super) const OP_FORD_GE: u32 = Op::FOrdGreaterThanEqual as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
pub(super) const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
pub(super) const OP_LABEL: u32 = Op::Label as u32;
pub(super) const OP_BRANCH: u32 = Op::Branch as u32;
pub(super) const OP_BRANCH_COND: u32 = Op::BranchConditional as u32;
pub(super) const OP_SWITCH: u32 = Op::Switch as u32;
pub(super) const OP_UNREACHABLE: u32 = Op::Unreachable as u32;

pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_RSQRT: u32 = 32;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_PACK_HALF2X16: u32 = 58;
pub(super) const GLSL_UNPACK_HALF2X16: u32 = 62;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;

pub(super) const SC_FUNCTION: u32 = 7;

#[inline]
pub(super) fn inst_op(w: &[u32]) -> u32 {
    w[0] & 0xffff
}

#[inline]
pub(super) fn enc(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(1 + operands.len());
    v.push(((1 + operands.len()) as u32) << 16 | op);
    v.extend_from_slice(operands);
    v
}

#[inline]
pub(super) fn def_id(inst: &[u32]) -> Option<u32> {
    match defined_id_index(inst_op(inst) as u16)? {
        Some(0) => inst.get(1).copied(),
        Some(1) => inst.get(2).copied(),
        _ => None,
    }
}

#[inline]
pub(super) fn res_type(inst: &[u32]) -> Option<u32> {
    match defined_id_index(inst_op(inst) as u16)? {
        Some(1) => inst.get(1).copied(),
        _ => None,
    }
}

pub(super) fn is_terminator(op: u32) -> bool {
    matches!(
        op,
        OP_BRANCH | OP_BRANCH_COND | OP_SWITCH | OP_UNREACHABLE | 253 | 254 | 252 | 4416
    )
}

pub(super) fn term_succs(term: &[u32]) -> Vec<u32> {
    match inst_op(term) {
        OP_BRANCH if term.len() >= 2 => vec![term[1]],
        OP_BRANCH_COND if term.len() >= 4 => vec![term[2], term[3]],
        OP_SWITCH if term.len() >= 3 => {
            let mut out = vec![term[2]];
            for pair in term[3..].as_chunks::<2>().0 {
                out.push(pair[1]);
            }
            out
        }
        _ => Vec::new(),
    }
}

pub(super) fn is_pure_op(inst: &[u32], glsl_id: u32) -> bool {
    match inst_op(inst) {
        OP_COPY_OBJECT
        | OP_BITCAST
        | OP_COMPOSITE_CONSTRUCT
        | OP_COMPOSITE_EXTRACT
        | OP_FNEGATE
        | OP_FADD
        | OP_FSUB
        | OP_FMUL
        | OP_FDIV
        | OP_IADD
        | OP_ISUB
        | OP_IMUL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_SHIFT_LEFT_LOGICAL
        | OP_SHIFT_RIGHT_ARITH
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_BITWISE_AND
        | OP_NOT
        | OP_BF_UEXTRACT
        | OP_UCONVERT
        | OP_SCONVERT
        | OP_CONVERT_UTOF
        | OP_CONVERT_STOF
        | OP_SELECT
        | OP_IS_NAN
        | OP_LOGICAL_OR
        | OP_LOGICAL_AND
        | OP_LOGICAL_NOT
        | OP_IEQUAL
        | OP_INOT_EQUAL
        | OP_UGT
        | OP_SGT
        | OP_UGE
        | OP_SGE
        | OP_ULT
        | OP_SLT
        | OP_ULE
        | OP_SLE
        | OP_FORD_EQ
        | OP_FORD_NE
        | OP_FORD_LT
        | OP_FORD_GT
        | OP_FORD_LE
        | OP_FORD_GE => true,
        OP_EXT_INST if inst.len() >= 5 && inst[3] == glsl_id => matches!(
            inst[4],
            GLSL_FABS
                | GLSL_FLOOR
                | GLSL_CEIL
                | GLSL_TRUNC
                | GLSL_ROUND_EVEN
                | GLSL_SQRT
                | GLSL_RSQRT
                | GLSL_SMAX
                | GLSL_SMIN
                | GLSL_UMAX
                | GLSL_UMIN
                | GLSL_FMA
                | GLSL_PACK_HALF2X16
                | GLSL_UNPACK_HALF2X16
                | GLSL_NMIN
                | GLSL_NMAX
        ),
        _ => false,
    }
}

pub(super) fn visit_uses(inst: &[u32], mut f: impl FnMut(u32)) -> bool {
    let op = inst_op(inst);
    if op == OP_SWITCH {
        if inst.len() >= 2 {
            f(inst[1]);
        }
        return true;
    }
    if op == OP_PHI {
        for pair in inst[3..].as_chunks::<2>().0 {
            f(pair[0]);
        }
        return true;
    }
    if matches!(op, OP_BRANCH | OP_LABEL | OP_SELECTION_MERGE | OP_LOOP_MERGE) {
        return true;
    }
    if op == OP_BRANCH_COND {
        if inst.len() >= 2 {
            f(inst[1]);
        }
        return true;
    }
    if defined_id_index(op as u16).is_none() {
        return false;
    }
    let mut tmp = inst[1..].to_vec();
    let _ = rewrite_uses(op as u16, &mut tmp, |id| {
        f(id);
        id
    });
    true
}

#[derive(Clone, Debug)]
pub(super) struct BlockIr {
    pub(super) label: u32,
    pub(super) insts: Vec<Vec<u32>>,
}

#[derive(Clone, Debug)]
pub(super) struct FuncIr {
    pub(super) head: Vec<Vec<u32>>,
    pub(super) blocks: Vec<BlockIr>,
}

#[derive(Clone, Debug)]
pub(super) struct ModuleIr {
    pub(super) word_header: [u32; 5],
    pub(super) header: Vec<Vec<u32>>,
    pub(super) funcs: Vec<FuncIr>,
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) vec2_f32_ty: u32,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) const_i32: HashMap<u32, i32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) type_of: HashMap<u32, u32>,
    pub(super) fn_ptr_elem: HashMap<u32, u32>,
    pub(super) decorated_non_nc: HashSet<u32>,
    pub(super) nc_ids: HashSet<u32>,
    pub(super) const_insert_at: usize,
}

impl ModuleIr {
    pub(super) fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
            return None;
        }
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        if words[0] != 0x0723_0203 {
            return None;
        }
        let word_header = [words[0], words[1], words[2], words[3], words[4]];
        let mut header = Vec::new();
        let mut funcs = Vec::new();
        let mut at = 5usize;
        let mut cur_func: Option<FuncIr> = None;
        let mut cur_block: Option<BlockIr> = None;
        let mut in_func_head = false;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            if wc == 0 || at + wc > words.len() {
                return None;
            }
            let inst = words[at..at + wc].to_vec();
            let op = inst_op(&inst);
            at += wc;
            if op == OP_FUNCTION {
                cur_func = Some(FuncIr { head: vec![inst], blocks: Vec::new() });
                in_func_head = true;
            } else if let Some(f) = cur_func.as_mut() {
                if op == OP_FUNCTION_END {
                    if let Some(b) = cur_block.take() {
                        f.blocks.push(b);
                    }
                    funcs.push(cur_func.take().unwrap());
                    in_func_head = false;
                } else if in_func_head && op == OP_FUNCTION_PARAMETER {
                    f.head.push(inst);
                } else if op == OP_LABEL {
                    in_func_head = false;
                    if let Some(b) = cur_block.take() {
                        f.blocks.push(b);
                    }
                    cur_block = Some(BlockIr { label: inst[1], insts: Vec::new() });
                } else {
                    cur_block.as_mut()?.insts.push(inst);
                }
            } else {
                header.push(inst);
            }
        }
        if cur_func.is_some() || funcs.is_empty() {
            return None;
        }
        let mut m = Self {
            word_header,
            header,
            funcs,
            glsl_id: 0,
            bool_ty: 0,
            u32_ty: 0,
            i32_ty: 0,
            f32_ty: 0,
            vec2_f32_ty: 0,
            true_id: 0,
            false_id: 0,
            const_u32: HashMap::new(),
            const_i32: HashMap::new(),
            const_f32: HashMap::new(),
            const_bool: HashMap::new(),
            type_of: HashMap::new(),
            fn_ptr_elem: HashMap::new(),
            decorated_non_nc: HashSet::new(),
            nc_ids: HashSet::new(),
            const_insert_at: 0,
        };
        m.index_header();
        Some(m)
    }

    fn index_header(&mut self) {
        self.const_insert_at = self.header.len();
        for inst in &self.header {
            let op = inst_op(inst);
            match op {
                OP_EXT_INST_IMPORT if inst.len() >= 5 => {
                    let s: Vec<u8> = inst[2..]
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .take_while(|&b| b != 0)
                        .collect();
                    if s == b"GLSL.std.450" {
                        self.glsl_id = inst[1];
                    }
                }
                OP_TYPE_BOOL if inst.len() == 2 => self.bool_ty = inst[1],
                OP_TYPE_INT if inst.len() == 4 && inst[2] == 32 && inst[3] == 0 => {
                    self.u32_ty = inst[1];
                }
                OP_TYPE_INT if inst.len() == 4 && inst[2] == 32 && inst[3] == 1 => {
                    self.i32_ty = inst[1];
                }
                OP_TYPE_FLOAT if inst.len() == 3 && inst[2] == 32 => self.f32_ty = inst[1],
                OP_TYPE_POINTER if inst.len() == 4 && inst[2] == SC_FUNCTION => {
                    self.fn_ptr_elem.insert(inst[1], inst[3]);
                }
                OP_DECORATE if inst.len() >= 3 => {
                    if inst[2] == Decoration::NoContraction as u32 {
                        self.nc_ids.insert(inst[1]);
                    } else {
                        self.decorated_non_nc.insert(inst[1]);
                    }
                }
                OP_DECORATE_ID | OP_DECORATE_STRING if inst.len() >= 2 => {
                    self.decorated_non_nc.insert(inst[1]);
                }
                _ => {}
            }
            if let (Some(t), Some(id)) = (res_type(inst), def_id(inst)) {
                self.type_of.insert(id, t);
            }
        }
        for inst in &self.header {
            let op = inst_op(inst);
            match op {
                OP_TYPE_VECTOR
                    if inst.len() == 4
                        && self.f32_ty != 0
                        && inst[2] == self.f32_ty
                        && inst[3] == 2 =>
                {
                    self.vec2_f32_ty = inst[1];
                }
                OP_CONSTANT_TRUE if inst.len() == 3 && inst[1] == self.bool_ty => {
                    self.true_id = inst[2];
                    self.const_bool.insert(inst[2], true);
                }
                OP_CONSTANT_FALSE if inst.len() == 3 && inst[1] == self.bool_ty => {
                    self.false_id = inst[2];
                    self.const_bool.insert(inst[2], false);
                }
                OP_CONSTANT if inst.len() == 4 => {
                    if inst[1] == self.u32_ty && self.u32_ty != 0 {
                        self.const_u32.insert(inst[2], inst[3]);
                    } else if inst[1] == self.i32_ty && self.i32_ty != 0 {
                        self.const_i32.insert(inst[2], inst[3] as i32);
                    } else if inst[1] == self.f32_ty && self.f32_ty != 0 {
                        self.const_f32.insert(inst[2], inst[3]);
                    }
                }
                OP_CONSTANT_NULL if inst.len() == 3 => {
                    if inst[1] == self.u32_ty && self.u32_ty != 0 {
                        self.const_u32.insert(inst[2], 0);
                    } else if inst[1] == self.i32_ty && self.i32_ty != 0 {
                        self.const_i32.insert(inst[2], 0);
                    } else if inst[1] == self.f32_ty && self.f32_ty != 0 {
                        self.const_f32.insert(inst[2], 0);
                    } else if inst[1] == self.bool_ty && self.bool_ty != 0 {
                        self.const_bool.insert(inst[2], false);
                    }
                }
                _ => {}
            }
        }
        for f in &self.funcs {
            for p in &f.head {
                if let (Some(t), Some(id)) = (res_type(p), def_id(p)) {
                    self.type_of.insert(id, t);
                }
            }
            for b in &f.blocks {
                for inst in &b.insts {
                    if let (Some(t), Some(id)) = (res_type(inst), def_id(inst)) {
                        self.type_of.insert(id, t);
                    }
                }
            }
        }
    }

    pub(super) fn alloc_id(&mut self) -> u32 {
        let id = self.word_header[3];
        self.word_header[3] = id.checked_add(1).expect("SPIR-V id overflow");
        id
    }

    pub(super) fn ensure_bool(&mut self, val: bool) -> u32 {
        if val && self.true_id != 0 {
            return self.true_id;
        }
        if !val && self.false_id != 0 {
            return self.false_id;
        }
        let id = self.alloc_id();
        let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        let inst = enc(op, &[self.bool_ty, id]);
        self.header.insert(self.const_insert_at, inst);
        self.const_insert_at += 1;
        self.const_bool.insert(id, val);
        self.type_of.insert(id, self.bool_ty);
        if val {
            self.true_id = id;
        } else {
            self.false_id = id;
        }
        id
    }

    pub(super) fn rebuild(&self) -> Vec<u8> {
        // Collect all live defined IDs so any `OpDecorate %id NoContraction` left
        // behind by a deleted/folded instruction is pruned (prevents spirv-val
        // "forward referenced IDs have not been defined").
        let mut defined: HashSet<u32> = HashSet::with_capacity(self.header.len() + 1024);
        for inst in &self.header {
            if let Some(id) = def_id(inst) {
                defined.insert(id);
            }
        }
        for f in &self.funcs {
            for inst in &f.head {
                if let Some(id) = def_id(inst) {
                    defined.insert(id);
                }
            }
            for b in &f.blocks {
                defined.insert(b.label);
                for inst in &b.insts {
                    if let Some(id) = def_id(inst) {
                        defined.insert(id);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(self.header.len() * 16 + 1024);
        for w in self.word_header {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for inst in &self.header {
            if inst_op(inst) == OP_DECORATE
                && inst.len() >= 3
                && inst[2] == Decoration::NoContraction as u32
                && !defined.contains(&inst[1])
            {
                continue;
            }
            for &w in inst {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for f in &self.funcs {
            for inst in &f.head {
                for &w in inst {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            for b in &f.blocks {
                for w in enc(OP_LABEL, &[b.label]) {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                for inst in &b.insts {
                    for &w in inst {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            for w in enc(OP_FUNCTION_END, &[]) {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }
}
