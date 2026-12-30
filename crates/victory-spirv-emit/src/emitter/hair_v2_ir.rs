//! Shared SPIR-V module/function IR, dominators, loops, liveness, and
//! decoration pruning for [`super::hair_v2`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

pub(super) use super::cfg::{Cfg, after_phis, before_term, prune_dead_pure, remap_func, visit_operands};

pub(super) const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
pub(super) const OP_NAME: u32 = Op::Name as u32;
pub(super) const OP_MEMBER_NAME: u32 = Op::MemberName as u32;
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
pub(super) const OP_DECORATE_STRING: u32 = super::super::guard_spv::OP_DECORATE_STRING;
pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_CONVERT_UTOPTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_CONVERT_UTOF: u32 = Op::ConvertUToF as u32;
pub(super) const OP_CONVERT_STOF: u32 = Op::ConvertSToF as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_FADD: u32 = Op::FAdd as u32;
pub(super) const OP_FSUB: u32 = Op::FSub as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_FDIV: u32 = Op::FDiv as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHIFT_RIGHT_LOGICAL: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
pub(super) const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
pub(super) const OP_FORD_NE: u32 = Op::FOrdNotEqual as u32;
pub(super) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
pub(super) const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
pub(super) const OP_FORD_LE: u32 = Op::FOrdLessThanEqual as u32;
pub(super) const OP_FORD_GE: u32 = Op::FOrdGreaterThanEqual as u32;
pub(super) const OP_FUNORD_EQ: u32 = Op::FUnordEqual as u32;
pub(super) const OP_FUNORD_NE: u32 = Op::FUnordNotEqual as u32;
pub(super) const OP_FUNORD_LT: u32 = Op::FUnordLessThan as u32;
pub(super) const OP_FUNORD_GT: u32 = Op::FUnordGreaterThan as u32;
pub(super) const OP_FUNORD_LE: u32 = Op::FUnordLessThanEqual as u32;
pub(super) const OP_FUNORD_GE: u32 = Op::FUnordGreaterThanEqual as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
pub(super) const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
pub(super) const OP_LABEL: u32 = Op::Label as u32;
pub(super) const OP_BRANCH: u32 = Op::Branch as u32;
pub(super) const OP_BRANCH_COND: u32 = Op::BranchConditional as u32;
pub(super) const OP_SWITCH: u32 = Op::Switch as u32;

pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_FRACT: u32 = 10;
pub(super) const GLSL_SIN: u32 = 13;
pub(super) const GLSL_COS: u32 = 14;
pub(super) const GLSL_EXP2: u32 = 28;
pub(super) const GLSL_LOG2: u32 = 30;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_RSQRT: u32 = 32;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_UNPACK_HALF2X16: u32 = 62;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;

pub(super) const SC_PRIVATE: u32 = 6;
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
        Some(idx) => inst.get(1 + idx).copied(),
        None => None,
    }
}

#[inline]
pub(super) fn is_pure_op(op: u32) -> bool {
    matches!(
        op,
        OP_BITCAST
            | OP_CONVERT_UTOPTR
            | OP_CONVERT_UTOF
            | OP_CONVERT_STOF
            | OP_FNEGATE
            | OP_FADD
            | OP_FSUB
            | OP_FMUL
            | OP_FDIV
            | OP_IADD
            | OP_ISUB
            | OP_IMUL
            | OP_SHIFT_LEFT_LOGICAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_SELECT
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_FORD_EQ
            | OP_FORD_NE
            | OP_FORD_LT
            | OP_FORD_GT
            | OP_FORD_LE
            | OP_FORD_GE
            | OP_FUNORD_EQ
            | OP_FUNORD_NE
            | OP_FUNORD_LT
            | OP_FUNORD_GT
            | OP_FUNORD_LE
            | OP_FUNORD_GE
            | OP_EXT_INST
    ) || matches!(
        op,
        x if x == Op::CopyObject as u32
            || x == Op::CompositeConstruct as u32
            || x == Op::CompositeExtract as u32
            || x == Op::UConvert as u32
            || x == Op::SConvert as u32
            || x == Op::ShiftRightArithmetic as u32
            || x == Op::Not as u32
            || x == Op::BitFieldUExtract as u32
            || (Op::UGreaterThan as u32..=Op::SLessThanEqual as u32).contains(&x)
    )
}

#[inline]
pub(super) fn is_write_or_barrier(op: u32) -> bool {
    op == OP_STORE
        || (Op::AtomicStore as u32..=Op::AtomicXor as u32).contains(&op)
        || op == Op::ControlBarrier as u32
        || op == Op::MemoryBarrier as u32
        || op == Op::FunctionCall as u32
}

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) insts: Vec<Vec<u32>>,
}

pub(super) struct FuncIr {
    pub(super) header: Vec<Vec<u32>>,
    pub(super) blocks: Vec<Block>,
    pub(super) end: Vec<u32>,
}

pub(super) struct ModuleIr {
    pub(super) word_header: [u32; 5],
    pub(super) preamble: Vec<Vec<u32>>,
    pub(super) funcs: Vec<FuncIr>,
    pub(super) glsl_ext: u32,
    pub(super) bool_ty: u32,
    pub(super) uint_ty: u32,
    pub(super) int_ty: u32,
    pub(super) float_ty: u32,
    pub(super) type_of_const: HashMap<u32, u32>,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) f32_by_bits: HashMap<u32, u32>,
    pub(super) u32_by_val: HashMap<u32, u32>,
    pub(super) ptr_info: HashMap<u32, (u32, u32)>, // ptr_ty -> (storage_class, elem_ty)
    pub(super) arr_info: HashMap<u32, (u32, u32)>, // arr_ty -> (elem_ty, len_const_id)
    pub(super) comp_elems: HashMap<u32, Vec<u32>>, // OpConstantComposite id -> elem const ids
    pub(super) scalar_types: HashSet<u32>,
    pub(super) int_width: HashMap<u32, (u32, u32)>, // ty -> (bits, signed)
    pub(super) no_contraction: HashSet<u32>,
    pub(super) removed_globals: HashSet<u32>,
    pub(super) has_denorm_ftz32: bool,
}

impl ModuleIr {
    pub(super) fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 20 || bytes.len() % 4 != 0 {
            return None;
        }
        let nwords = bytes.len() / 4;
        let mut words = Vec::with_capacity(nwords);
        for &c in bytes.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(c));
        }
        if words[0] != 0x0723_0203 {
            return None;
        }
        let word_header = [words[0], words[1], words[2], words[3], words[4]];
        let mut preamble = Vec::new();
        let mut funcs = Vec::new();
        let mut at = 5usize;
        while at < nwords {
            let wc = (words[at] >> 16) as usize;
            if wc == 0 || at + wc > nwords {
                return None;
            }
            let inst = words[at..at + wc].to_vec();
            if inst_op(&inst) != OP_FUNCTION {
                preamble.push(inst);
                at += wc;
                continue;
            }
            let mut header = vec![inst];
            at += wc;
            let mut blocks: Vec<Block> = Vec::new();
            let mut end = Vec::new();
            while at < nwords {
                let wc = (words[at] >> 16) as usize;
                if wc == 0 || at + wc > nwords {
                    return None;
                }
                let fi = words[at..at + wc].to_vec();
                at += wc;
                let op = inst_op(&fi);
                if op == OP_FUNCTION_END {
                    end = fi;
                    break;
                } else if op == OP_LABEL {
                    blocks.push(Block { label: fi[1], insts: Vec::new() });
                } else if let Some(b) = blocks.last_mut() {
                    b.insts.push(fi);
                } else {
                    header.push(fi);
                }
            }
            if end.is_empty() {
                return None;
            }
            funcs.push(FuncIr { header, blocks, end });
        }
        let mut m = Self {
            word_header,
            preamble,
            funcs,
            glsl_ext: 0,
            bool_ty: 0,
            uint_ty: 0,
            int_ty: 0,
            float_ty: 0,
            type_of_const: HashMap::default(),
            const_u32: HashMap::default(),
            const_f32: HashMap::default(),
            const_bool: HashMap::default(),
            true_id: 0,
            false_id: 0,
            f32_by_bits: HashMap::default(),
            u32_by_val: HashMap::default(),
            ptr_info: HashMap::default(),
            arr_info: HashMap::default(),
            comp_elems: HashMap::default(),
            scalar_types: HashSet::default(),
            int_width: HashMap::default(),
            no_contraction: HashSet::default(),
            removed_globals: HashSet::default(),
            has_denorm_ftz32: false,
        };
        m.index_preamble();
        Some(m)
    }

    fn index_preamble(&mut self) {
        let nc = Decoration::NoContraction as u32;
        for inst in &self.preamble {
            let op = inst_op(inst);
            match op {
                OP_EXT_INST_IMPORT if inst.len() >= 3 => {
                    if inst_str(&inst[2..]).as_deref() == Some("GLSL.std.450") {
                        self.glsl_ext = inst[1];
                    }
                }
                OP_TYPE_BOOL if inst.len() == 2 => {
                    self.bool_ty = inst[1];
                    self.scalar_types.insert(inst[1]);
                }
                OP_TYPE_INT if inst.len() == 4 => {
                    self.int_width.insert(inst[1], (inst[2], inst[3]));
                    if inst[2] == 32 {
                        if inst[3] == 0 {
                            self.uint_ty = inst[1];
                        } else {
                            self.int_ty = inst[1];
                        }
                    }
                    self.scalar_types.insert(inst[1]);
                }
                OP_TYPE_FLOAT if inst.len() == 3 => {
                    if inst[2] == 32 {
                        self.float_ty = inst[1];
                    }
                    self.scalar_types.insert(inst[1]);
                }
                OP_TYPE_POINTER if inst.len() == 4 => {
                    self.ptr_info.insert(inst[1], (inst[2], inst[3]));
                }
                OP_TYPE_ARRAY if inst.len() == 4 => {
                    self.arr_info.insert(inst[1], (inst[2], inst[3]));
                }
                OP_DECORATE if inst.len() >= 3 && inst[2] == nc => {
                    self.no_contraction.insert(inst[1]);
                }
                _ if op == Op::ExecutionMode as u32
                    && inst.len() >= 4
                    && inst[2] == victory_spirv::ops::ExecutionMode::DenormFlushToZero as u32
                    && inst[3] == 32 =>
                {
                    self.has_denorm_ftz32 = true;
                }
                _ => {}
            }
        }
        for inst in &self.preamble {
            match inst_op(inst) {
                OP_CONSTANT_TRUE if inst.len() == 3 => {
                    self.true_id = inst[2];
                    self.type_of_const.insert(inst[2], inst[1]);
                    self.const_bool.insert(inst[2], true);
                }
                OP_CONSTANT_FALSE if inst.len() == 3 => {
                    self.false_id = inst[2];
                    self.type_of_const.insert(inst[2], inst[1]);
                    self.const_bool.insert(inst[2], false);
                }
                OP_CONSTANT if inst.len() == 4 => {
                    let (ty, id, val) = (inst[1], inst[2], inst[3]);
                    self.type_of_const.insert(id, ty);
                    if ty == self.float_ty {
                        self.const_f32.insert(id, val);
                        self.f32_by_bits.entry(val).or_insert(id);
                    } else if self.int_width.get(&ty).is_some_and(|&(w, _)| w == 32) {
                        self.const_u32.insert(id, val);
                        if ty == self.uint_ty {
                            self.u32_by_val.entry(val).or_insert(id);
                        }
                    }
                }
                OP_CONSTANT_NULL if inst.len() == 3 => {
                    let (ty, id) = (inst[1], inst[2]);
                    self.type_of_const.insert(id, ty);
                    if ty == self.float_ty {
                        self.const_f32.insert(id, 0);
                        self.f32_by_bits.entry(0).or_insert(id);
                    } else if self.int_width.get(&ty).is_some_and(|&(w, _)| w == 32) {
                        self.const_u32.insert(id, 0);
                        if ty == self.uint_ty {
                            self.u32_by_val.entry(0).or_insert(id);
                        }
                    } else if ty == self.bool_ty {
                        self.const_bool.insert(id, false);
                    }
                }
                OP_CONSTANT_COMPOSITE if inst.len() >= 3 => {
                    self.type_of_const.insert(inst[2], inst[1]);
                    self.comp_elems.insert(inst[2], inst[3..].to_vec());
                }
                _ => {}
            }
        }
    }

    pub(super) fn get_or_add_bool(&mut self, val: bool) -> u32 {
        let cur = if val { self.true_id } else { self.false_id };
        if cur != 0 {
            return cur;
        }
        let id = self.alloc_id();
        let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        let inst = enc(op, &[self.bool_ty, id]);
        self.insert_const(inst);
        if val {
            self.true_id = id;
        } else {
            self.false_id = id;
        }
        self.const_bool.insert(id, val);
        self.type_of_const.insert(id, self.bool_ty);
        id
    }

    pub(super) fn get_or_add_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_by_val.get(&val) {
            return id;
        }
        let id = self.alloc_id();
        let inst = enc(OP_CONSTANT, &[self.uint_ty, id, val]);
        self.insert_const(inst);
        self.u32_by_val.insert(val, id);
        self.const_u32.insert(id, val);
        self.type_of_const.insert(id, self.uint_ty);
        id
    }

    pub(super) fn alloc_id(&mut self) -> u32 {
        let id = self.word_header[3];
        self.word_header[3] += 1;
        id
    }

    pub(super) fn insert_const(&mut self, inst: Vec<u32>) {
        // Insert right after the type/constant block (before the first global OpVariable).
        let pos = self
            .preamble
            .iter()
            .position(|i| inst_op(i) == OP_VARIABLE)
            .unwrap_or(self.preamble.len());
        self.preamble.insert(pos, inst);
    }

    pub(super) fn transfer_nc(&mut self, from: u32, to: u32) {
        if from != to && self.no_contraction.contains(&from) && !self.no_contraction.contains(&to) {
            self.no_contraction.insert(to);
            let nc = Decoration::NoContraction as u32;
            let pos = self
                .preamble
                .iter()
                .rposition(|i| matches!(inst_op(i), OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING))
                .map_or(self.preamble.len(), |i| i + 1);
            self.preamble.insert(pos, enc(OP_DECORATE, &[to, nc]));
        }
    }

    pub(super) fn rebuild(&mut self) -> Vec<u8> {
        let mut live_ids: HashSet<u32> = HashSet::default();
        for inst in &self.preamble {
            let op = inst_op(inst);
            let did = match op {
                OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING | OP_NAME | OP_MEMBER_NAME
                | OP_ENTRY_POINT => None,
                19..=39 | OP_EXT_INST_IMPORT => inst.get(1).copied(), // OpType*, OpExtInstImport
                1 | 41..=52 | OP_VARIABLE => inst.get(2).copied(),    // OpUndef, OpConstant*, OpVariable
                _ => def_id(inst),
            };
            if let Some(id) = did
                && !self.removed_globals.contains(&id)
            {
                live_ids.insert(id);
            }
        }
        for f in &self.funcs {
            for inst in &f.header {
                if let Some(id) = def_id(inst) {
                    live_ids.insert(id);
                }
            }
            for b in &f.blocks {
                live_ids.insert(b.label);
                for inst in &b.insts {
                    if let Some(id) = def_id(inst) {
                        live_ids.insert(id);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(self.preamble.len() * 16 + 1024);
        for w in self.word_header {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let removed = &self.removed_globals;
        for inst in &self.preamble {
            let op = inst_op(inst);
            if matches!(op, OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING | OP_NAME | OP_MEMBER_NAME)
                && inst.len() >= 2
                && !live_ids.contains(&inst[1])
            {
                continue;
            }
            if op == OP_VARIABLE && inst.len() >= 3 && removed.contains(&inst[2]) {
                continue;
            }
            if op == OP_ENTRY_POINT && !removed.is_empty() && inst.len() >= 4 {
                // Skip string literal starting at word 3.
                let mut idx = 3usize;
                while idx < inst.len() {
                    let w = inst[idx];
                    idx += 1;
                    if (w & 0xff) == 0
                        || (w & 0xff00) == 0
                        || (w & 0xff_0000) == 0
                        || (w & 0xff00_0000) == 0
                    {
                        break;
                    }
                }
                let mut filtered = inst[..idx].to_vec();
                for &id in &inst[idx..] {
                    if !removed.contains(&id) {
                        filtered.push(id);
                    }
                }
                filtered[0] = ((filtered.len() as u32) << 16) | op;
                for &w in &filtered {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                continue;
            }
            for &w in inst {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for f in &self.funcs {
            for inst in &f.header {
                for &w in inst {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            for b in &f.blocks {
                let lbl = enc(OP_LABEL, &[b.label]);
                for &w in &lbl {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                for inst in &b.insts {
                    for &w in inst {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            for &w in &f.end {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }
}

fn inst_str(words: &[u32]) -> Option<String> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8(bytes).ok();
            }
            bytes.push(b);
        }
    }
    None
}
