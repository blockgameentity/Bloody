//! Flat O(N) SPIR-V module/function IR helpers for [`super::rt_resolve_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

use super::super::compute_opt::visit_value_uses;
pub(super) use super::super::guard_spv::OP_EXT_INST;
use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_CONSTANT_FALSE, OP_DECORATE,
    OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_FUNCTION_END,
    OP_LABEL, OP_MEMBER_NAME, OP_NAME, OP_SWITCH, OP_TYPE_BOOL, OP_TYPE_INT, to_words,
};

pub(super) use super::dom::{build_cfg, compute_idom, pure_dce_and_prune};
#[allow(unused_imports)]
pub(super) use super::dom::count_dangling_nc;

pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_KILL: u32 = Op::Kill as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_CONVERT_UTOPTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_SCONVERT: u32 = Op::SConvert as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_GROUP_BCAST_FIRST: u32 = Op::GroupNonUniformBroadcastFirst as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
pub(super) const OP_BFU: u32 = Op::BitFieldUExtract as u32;
pub(super) const OP_BFS: u32 = Op::BitFieldSExtract as u32;
pub(super) const OP_IEQ: u32 = Op::IEqual as u32;
pub(super) const OP_INEQ: u32 = Op::INotEqual as u32;
pub(super) const OP_ULT: u32 = Op::ULessThan as u32;
pub(super) const OP_ULE: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_UGT: u32 = Op::UGreaterThan as u32;
pub(super) const OP_UGE: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_SLT: u32 = Op::SLessThan as u32;
pub(super) const OP_SLE: u32 = Op::SLessThanEqual as u32;
pub(super) const OP_SGT: u32 = Op::SGreaterThan as u32;
pub(super) const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
pub(super) const OP_LOG_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOG_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOG_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const DEC_NO_CONTRACTION: u32 = Decoration::NoContraction as u32;

#[inline]
pub(super) fn enc(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(1 + operands.len());
    v.push((((1 + operands.len()) as u32) << 16) | (op & 0xffff));
    v.extend_from_slice(operands);
    v
}

#[inline]
pub(super) fn inst_op(inst: &[u32]) -> u32 {
    inst[0] & 0xffff
}

#[inline]
pub(super) fn inst_def(inst: &[u32]) -> Option<u32> {
    let op = (inst[0] & 0xffff) as u16;
    let idx = defined_id_index(op)??;
    inst.get(1 + idx).copied()
}

#[inline]
pub(super) fn is_pure_val_op(op: u32) -> bool {
    matches!(
        op,
        OP_UCONVERT
            | OP_SCONVERT
            | OP_BITCAST
            | OP_CONVERT_UTOPTR
            | OP_ACCESS_CHAIN
            | OP_IADD
            | OP_ISUB
            | OP_IMUL
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_SHL
            | OP_SHR_L
            | OP_SHR_A
            | OP_BFU
            | OP_BFS
            | OP_IEQ
            | OP_INEQ
            | OP_ULT
            | OP_ULE
            | OP_UGT
            | OP_UGE
            | OP_SLT
            | OP_SLE
            | OP_SGT
            | OP_SGE
            | OP_LOG_AND
            | OP_LOG_OR
            | OP_LOG_NOT
            | OP_SELECT
            | OP_FNEGATE
            | OP_COMPOSITE_EXTRACT
    ) || op == Op::InBoundsAccessChain as u32
        || op == Op::UMulExtended as u32
        || op == Op::FAdd as u32
        || op == Op::FSub as u32
        || op == Op::FMul as u32
        || op == Op::FDiv as u32
        || op == Op::FOrdEqual as u32
        || op == Op::FOrdNotEqual as u32
        || op == Op::FOrdLessThan as u32
        || op == Op::FOrdLessThanEqual as u32
        || op == Op::FOrdGreaterThan as u32
        || op == Op::FOrdGreaterThanEqual as u32
        || op == Op::FUnordEqual as u32
        || op == Op::FUnordNotEqual as u32
        || op == Op::FUnordLessThan as u32
        || op == Op::FUnordLessThanEqual as u32
        || op == Op::FUnordGreaterThan as u32
        || op == Op::FUnordGreaterThanEqual as u32
        || op == Op::Not as u32
        || op == Op::SNegate as u32
        || op == Op::ConvertSToF as u32
        || op == Op::ConvertUToF as u32
        || op == Op::ConvertFToS as u32
        || op == Op::ConvertFToU as u32
        || op == Op::CopyObject as u32
        || op == Op::CompositeConstruct as u32
        || op == Op::VectorShuffle as u32
        || op == Op::BitCount as u32
        || op == Op::BitReverse as u32
        || op == Op::SDiv as u32
        || op == Op::UDiv as u32
        || op == Op::UMod as u32
        || op == Op::SRem as u32
}

#[inline]
pub(super) fn is_pure_ext_id(ext_op: u32) -> bool {
    // GLSL.std.450: RoundEven(2), Trunc(3), FAbs(4), Floor(8), Ceil(9), Fract(10),
    // Exp2(27), Log2(28), Sqrt(31), InverseSqrt(32), FMin(37), UMin(38), SMin(39),
    // FMax(40), UMax(41), SMax(42), FClamp(43), UClamp(44), SClamp(45), Fma(50),
    // PackHalf2x16(58), UnpackHalf2x16(62), FindILsb(73), FindUMsb(75), NMin(79), NMax(80).
    matches!(ext_op, 2..=4 | 8..=10 | 27 | 28 | 31 | 32 | 37..=45 | 50 | 58 | 62 | 73 | 75 | 79 | 80)
}

pub(super) fn is_pure_inst(inst: &[u32], glsl_ext: u32) -> bool {
    let op = inst_op(inst);
    is_pure_val_op(op)
        || (op == OP_EXT_INST && inst.len() >= 5 && inst[3] == glsl_ext && is_pure_ext_id(inst[4]))
}

pub(super) fn term_succs(term: &[u32]) -> Vec<u32> {
    match inst_op(term) {
        OP_BRANCH if term.len() >= 2 => vec![term[1]],
        OP_BRANCH_CONDITIONAL if term.len() >= 4 => vec![term[2], term[3]],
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

pub(super) fn visit_inst_values(inst: &[u32], mut f: impl FnMut(u32)) {
    let op = inst_op(inst);
    if op == OP_PHI {
        let mut i = 3;
        while i < inst.len() {
            f(inst[i]);
            i += 2;
        }
        return;
    }
    if op == OP_SWITCH {
        if inst.len() >= 2 {
            f(inst[1]);
        }
        return;
    }
    let _ = visit_value_uses(op as u16, &inst[1..], f);
}

pub(super) fn rewrite_inst_values(inst: &mut [u32], mut f: impl FnMut(u32) -> u32) {
    let op = inst_op(inst);
    if op == OP_PHI {
        let mut i = 3;
        while i < inst.len() {
            inst[i] = f(inst[i]);
            i += 2;
        }
        return;
    }
    if op == OP_SWITCH {
        if inst.len() >= 2 {
            inst[1] = f(inst[1]);
        }
        return;
    }
    let _ = rewrite_uses(op as u16, &mut inst[1..], f);
}

pub(super) fn rewrite_map(inst: &mut [u32], map: &HashMap<u32, u32>) -> bool {
    if map.is_empty() {
        return false;
    }
    let mut changed = false;
    rewrite_inst_values(inst, |id| {
        let cur = resolve_id(map, id);
        if cur != id {
            changed = true;
        }
        cur
    });
    changed
}

pub(super) fn resolve_id(map: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let mut hops = 0;
    while let Some(&r) = map.get(&id) {
        if r == id || hops >= 256 {
            break;
        }
        id = r;
        hops += 1;
    }
    id
}

pub(super) struct ModIr {
    pub(super) header: [u32; 5],
    pub(super) preamble: Vec<Vec<u32>>,
    pub(super) funcs: Vec<FnIr>,
    pub(super) glsl_ext: u32,
    pub(super) bool_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) u64_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) int_tys: HashMap<u32, (u32, u32)>,
    pub(super) float_tys: HashMap<u32, u32>,
    pub(super) ptr_tys: HashMap<u32, (u32, u32)>,
    pub(super) var_ptr_ty: HashMap<u32, u32>,
    pub(super) const_u64: HashMap<u32, (u32, u64)>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) const_null: HashSet<u32>,
    pub(super) bool_consts: [u32; 2],
    pub(super) const_by_ty_val: HashMap<(u32, u64), u32>,
    pub(super) no_contraction: HashSet<u32>,
    pub(super) new_consts: Vec<Vec<u32>>,
    pub(super) new_nc_ids: Vec<u32>,
}

pub(super) struct FnIr {
    pub(super) header: Vec<Vec<u32>>,
    pub(super) blocks: Vec<(u32, Vec<Vec<u32>>)>,
}

impl ModIr {
    pub(super) fn parse(bytes: &[u8]) -> Option<Self> {
        let (w, insts) = to_words(bytes)?;
        if w.len() < 5 || w[0] != 0x0723_0203 {
            return None;
        }
        let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
        let mut m = Self {
            header: [w[0], w[1], w[2], w[3], w[4]],
            preamble: Vec::with_capacity(first_fn),
            funcs: Vec::new(),
            glsl_ext: 0,
            bool_ty: 0,
            i32_ty: 0,
            u32_ty: 0,
            u64_ty: 0,
            f32_ty: 0,
            int_tys: HashMap::default(),
            float_tys: HashMap::default(),
            ptr_tys: HashMap::default(),
            var_ptr_ty: HashMap::default(),
            const_u64: HashMap::default(),
            const_bool: HashMap::default(),
            const_null: HashSet::default(),
            bool_consts: [0, 0],
            const_by_ty_val: HashMap::default(),
            no_contraction: HashSet::default(),
            new_consts: Vec::new(),
            new_nc_ids: Vec::new(),
        };
        for &i in &insts[..first_fn] {
            let iw = w[i.at..i.at + i.len].to_vec();
            m.record_preamble_inst(&iw);
            m.preamble.push(iw);
        }
        let mut at = first_fn;
        while at < insts.len() {
            if insts[at].op != OP_FUNCTION {
                return None;
            }
            let mut f = FnIr { header: Vec::new(), blocks: Vec::new() };
            let mut in_body = false;
            while at < insts.len() {
                let i = insts[at];
                at += 1;
                if i.op == OP_FUNCTION_END {
                    break;
                }
                let iw = w[i.at..i.at + i.len].to_vec();
                if i.op == OP_LABEL {
                    in_body = true;
                    f.blocks.push((iw[1], Vec::new()));
                } else if in_body {
                    if let Some((_, b)) = f.blocks.last_mut() {
                        b.push(iw);
                    }
                } else {
                    f.header.push(iw);
                }
            }
            m.funcs.push(f);
        }
        Some(m)
    }

    fn record_preamble_inst(&mut self, iw: &[u32]) {
        match inst_op(iw) {
            OP_EXT_INST_IMPORT if iw.len() >= 3 => {
                if iw[2..].iter().any(|&wd| wd == u32::from_le_bytes(*b"GLSL")) {
                    self.glsl_ext = iw[1];
                }
            }
            OP_TYPE_BOOL if iw.len() == 2 => self.bool_ty = iw[1],
            OP_TYPE_INT if iw.len() == 4 => {
                self.int_tys.insert(iw[1], (iw[2], iw[3]));
                if iw[2] == 32 && iw[3] == 1 && self.i32_ty == 0 {
                    self.i32_ty = iw[1];
                } else if iw[2] == 32 && iw[3] == 0 && self.u32_ty == 0 {
                    self.u32_ty = iw[1];
                } else if iw[2] == 64 && iw[3] == 0 && self.u64_ty == 0 {
                    self.u64_ty = iw[1];
                }
            }
            OP_TYPE_FLOAT if iw.len() == 3 => {
                self.float_tys.insert(iw[1], iw[2]);
                if iw[2] == 32 && self.f32_ty == 0 {
                    self.f32_ty = iw[1];
                }
            }
            OP_TYPE_POINTER if iw.len() == 4 => {
                self.ptr_tys.insert(iw[1], (iw[2], iw[3]));
            }
            OP_VARIABLE if iw.len() >= 4 => {
                self.var_ptr_ty.insert(iw[2], iw[1]);
            }
            OP_CONSTANT if iw.len() == 4 => {
                let (ty, id, v) = (iw[1], iw[2], iw[3] as u64);
                self.const_u64.insert(id, (ty, v));
                self.const_by_ty_val.entry((ty, v)).or_insert(id);
            }
            OP_CONSTANT if iw.len() == 5 => {
                let (ty, id) = (iw[1], iw[2]);
                let v = (iw[3] as u64) | ((iw[4] as u64) << 32);
                self.const_u64.insert(id, (ty, v));
                self.const_by_ty_val.entry((ty, v)).or_insert(id);
            }
            OP_CONSTANT_NULL if iw.len() == 3 => {
                let (ty, id) = (iw[1], iw[2]);
                self.const_null.insert(id);
                if self.int_tys.contains_key(&ty) || self.float_tys.contains_key(&ty) {
                    self.const_u64.insert(id, (ty, 0));
                    self.const_by_ty_val.entry((ty, 0)).or_insert(id);
                } else if ty == self.bool_ty {
                    self.const_bool.insert(id, false);
                    if self.bool_consts[0] == 0 {
                        self.bool_consts[0] = id;
                    }
                }
            }
            OP_CONSTANT_TRUE if iw.len() == 3 => {
                self.const_bool.insert(iw[2], true);
                if self.bool_consts[1] == 0 {
                    self.bool_consts[1] = iw[2];
                }
            }
            OP_CONSTANT_FALSE if iw.len() == 3 => {
                self.const_bool.insert(iw[2], false);
                if self.bool_consts[0] == 0 {
                    self.bool_consts[0] = iw[2];
                }
            }
            OP_DECORATE if iw.len() >= 3 && iw[2] == DEC_NO_CONTRACTION => {
                self.no_contraction.insert(iw[1]);
            }
            _ => {}
        }
    }

    pub(super) fn fresh_id(&mut self) -> u32 {
        let id = self.header[3];
        self.header[3] += 1;
        id
    }

    pub(super) fn ensure_bool_const(&mut self, val: bool) -> Option<u32> {
        let slot = usize::from(val);
        if self.bool_consts[slot] != 0 {
            return Some(self.bool_consts[slot]);
        }
        if self.bool_ty == 0 {
            return None;
        }
        let id = self.fresh_id();
        let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        self.new_consts.push(enc(op, &[self.bool_ty, id]));
        self.const_bool.insert(id, val);
        self.bool_consts[slot] = id;
        Some(id)
    }

    pub(super) fn ensure_int_const(&mut self, ty: u32, val: u64) -> Option<u32> {
        let &(w, _) = self.int_tys.get(&ty)?;
        let masked = if w == 32 { val & 0xffff_ffff } else { val };
        if let Some(&id) = self.const_by_ty_val.get(&(ty, masked)) {
            return Some(id);
        }
        let id = self.fresh_id();
        let inst = if w == 32 {
            enc(OP_CONSTANT, &[ty, id, masked as u32])
        } else {
            enc(OP_CONSTANT, &[ty, id, masked as u32, (masked >> 32) as u32])
        };
        self.new_consts.push(inst);
        self.const_u64.insert(id, (ty, masked));
        self.const_by_ty_val.insert((ty, masked), id);
        Some(id)
    }

    pub(super) fn mark_no_contraction(&mut self, id: u32) {
        if self.no_contraction.insert(id) {
            self.new_nc_ids.push(id);
        }
    }

    pub(super) fn finish(self) -> Vec<u8> {
        let mut live_ids: HashSet<u32> = HashSet::default();
        for inst in &self.preamble {
            let op = inst_op(inst);
            // Non-annotation preamble instructions with a result ID (types, constants,
            // globals, ExtInstImport): types/structs return None from `defined_id_index`.
            if matches!(
                op,
                OP_NAME
                    | OP_MEMBER_NAME
                    | OP_DECORATE
                    | OP_DECORATE_ID
                    | OP_DECORATE_STRING
                    | 72 // OpMemberDecorate
                    | 73 // OpDecorationGroup
                    | 74 // OpGroupDecorate
                    | 75 // OpGroupMemberDecorate
                    | 5633 // OpMemberDecorateString
            ) {
                continue;
            }
            if let Some(d) = inst_def(inst) {
                live_ids.insert(d);
            } else if matches!(op, 19..=39 | 41..=53 | 11 | 5 | 7 | 8) && inst.len() >= 2 {
                live_ids.insert(inst[1]);
            }
        }
        for inst in &self.new_consts {
            if let Some(d) = inst_def(inst) {
                live_ids.insert(d);
            }
        }
        for f in &self.funcs {
            for inst in &f.header {
                if let Some(d) = inst_def(inst) {
                    live_ids.insert(d);
                }
            }
            for (lbl, body) in &f.blocks {
                live_ids.insert(*lbl);
                for inst in body {
                    if let Some(d) = inst_def(inst) {
                        live_ids.insert(d);
                    }
                }
            }
        }
        let mut out: Vec<u32> = Vec::with_capacity(self.preamble.len() * 4);
        out.extend_from_slice(&self.header);
        let mut inserted_nc = false;
        let dec_end = self
            .preamble
            .iter()
            .position(|i| matches!(inst_op(i), OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_POINTER | OP_VARIABLE))
            .unwrap_or(self.preamble.len());
        for (idx, inst) in self.preamble.iter().enumerate() {
            if idx == dec_end && !inserted_nc {
                inserted_nc = true;
                for &nc_id in &self.new_nc_ids {
                    if live_ids.contains(&nc_id) {
                        out.extend_from_slice(&enc(OP_DECORATE, &[nc_id, DEC_NO_CONTRACTION]));
                    }
                }
            }
            let op = inst_op(inst);
            if op == OP_DECORATE
                && inst.len() >= 3
                && (inst[2] == DEC_NO_CONTRACTION || inst[2] == Decoration::NonUniform as u32)
                && !live_ids.contains(&inst[1])
            {
                continue;
            }
            if matches!(op, OP_NAME | OP_DECORATE_ID | OP_DECORATE_STRING)
                && inst.len() >= 2
                && !live_ids.contains(&inst[1])
            {
                continue;
            }
            out.extend_from_slice(inst);
        }
        if !inserted_nc {
            for &nc_id in &self.new_nc_ids {
                if live_ids.contains(&nc_id) {
                    out.extend_from_slice(&enc(OP_DECORATE, &[nc_id, DEC_NO_CONTRACTION]));
                }
            }
        }
        for c in &self.new_consts {
            out.extend_from_slice(c);
        }
        for f in &self.funcs {
            for inst in &f.header {
                out.extend_from_slice(inst);
            }
            for (lbl, body) in &f.blocks {
                out.extend_from_slice(&enc(OP_LABEL, &[*lbl]));
                for inst in body {
                    out.extend_from_slice(inst);
                }
            }
            out.push((1 << 16) | OP_FUNCTION_END);
        }
        let mut bytes = Vec::with_capacity(out.len() * 4);
        for w in out {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}
