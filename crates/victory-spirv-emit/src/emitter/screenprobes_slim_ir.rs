//! Shared SPIR-V parsing, CFG, dominator, decoration, and block-rebuild helpers
//! for [`super::screenprobes_slim`].

pub(super) use super::cfg::{FnBlocks, clone_inst_remapped, collect_fn_vars, is_pure_op_for_hoist};

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, to_words,
};

pub(super) const OP_UNREACHABLE: u32 = Op::Unreachable as u32;

pub(super) const OP_RETURN: u32 = Op::Return as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_IMAGE: u32 = Op::Image as u32;
pub(super) const OP_SAMPLED_IMAGE: u32 = Op::SampledImage as u32;
pub(super) const OP_IMAGE_SAMPLE_EXP: u32 = Op::ImageSampleExplicitLod as u32;
pub(super) const OP_IMAGE_FETCH: u32 = Op::ImageFetch as u32;
pub(super) const OP_IMAGE_GATHER: u32 = Op::ImageGather as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u32 = Op::ImageQuerySizeLod as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32;
pub(super) const OP_TYPE_SAMPLER: u32 = Op::TypeSampler as u32;
pub(super) const OP_TYPE_SAMPLED_IMAGE: u32 = Op::TypeSampledImage as u32;
pub(super) const OP_CONVERT_UTOPTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_FADD: u32 = Op::FAdd as u32;
pub(super) const OP_FSUB: u32 = Op::FSub as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_UMUL_EXTENDED: u32 = Op::UMulExtended as u32;
pub(super) const OP_BAND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BOR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BXOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_NOT: u32 = Op::Not as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_LSHR: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_ASHR: u32 = Op::ShiftRightArithmetic as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOTEQUAL: u32 = Op::INotEqual as u32;
pub(super) const OP_ULESS_THAN_EQUAL: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_UGREATER_THAN_EQUAL: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_EXT_FABS: u32 = 4;
pub(super) const OP_EXT_FLOOR: u32 = 8;
pub(super) const OP_EXT_TRUNC: u32 = 3;
pub(super) const OP_EXT_ROUND_EVEN: u32 = 2;
pub(super) const OP_EXT_FRACT: u32 = 10;
pub(super) const OP_EXT_SIN: u32 = 13;
pub(super) const OP_EXT_COS: u32 = 14;
pub(super) const OP_EXT_EXP2: u32 = 29;
pub(super) const OP_EXT_LOG2: u32 = 30;
pub(super) const OP_EXT_SQRT: u32 = 31;
pub(super) const OP_EXT_INVERSE_SQRT: u32 = 32;
pub(super) const OP_EXT_FMIN: u32 = 37;
pub(super) const OP_EXT_FMAX: u32 = 40;
pub(super) const OP_EXT_NMIN: u32 = 79;
pub(super) const OP_EXT_NMAX: u32 = 80;
pub(super) const OP_EXT_FMA: u32 = 50;
pub(super) const OP_EXT_SMIN: u32 = 39;
pub(super) const OP_EXT_SMAX: u32 = 42;
pub(super) const OP_EXT_UMIN: u32 = 38;
pub(super) const OP_EXT_UMAX: u32 = 41;
pub(super) const OP_EXT_PACK_HALF: u32 = 58;
pub(super) const OP_EXT_UNPACK_HALF: u32 = 62;
pub(super) const OP_EXT_FIND_ILSB: u32 = 73;

pub(super) const SC_UNIFORM_CONSTANT: u32 = StorageClass::UniformConstant as u32;
pub(super) const SC_STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;
pub(super) const SC_PSB: u32 = StorageClass::PhysicalStorageBuffer as u32;
pub(super) const SC_FUNCTION: u32 = StorageClass::Function as u32;

#[inline]
pub(super) fn inst_op(iw: &[u32]) -> u32 {
    iw[0] & 0xffff
}

#[inline]
pub(super) fn enc(op: u32, args: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(args.len() + 1);
    v.push((((args.len() + 1) as u32) << 16) | op);
    v.extend_from_slice(args);
    v
}

#[inline]
pub(super) fn inst_def(iw: &[u32]) -> Option<u32> {
    match defined_id_index(inst_op(iw) as u16) {
        Some(Some(idx)) => iw.get(idx + 1).copied(),
        _ => None,
    }
}

#[inline]
pub(super) fn is_atomic_op(op: u32) -> bool {
    (Op::AtomicLoad as u32..=242).contains(&op) || matches!(op, 5614 | 5615 | 6035)
}

/// Calls `f` for every referenced value/type operand ID in `iw` (skipping result ID and literals).
pub(super) fn for_each_ref_id(iw: &[u32], mut f: impl FnMut(u32)) {
    let op = inst_op(iw);
    let o = &iw[1..];
    match op {
        OP_PHI => {
            for &id in o.iter().skip(2) {
                f(id);
            }
        }
        OP_STORE => {
            for (i, &id) in o.iter().enumerate() {
                if i < 2 {
                    f(id);
                }
            }
        }
        OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_SWITCH => {
            if (op == OP_BRANCH_CONDITIONAL || op == OP_SWITCH) && !o.is_empty() {
                f(o[0]);
            }
        }
        OP_EXT_INST => {
            for &id in o.iter().skip(4) {
                f(id);
            }
        }
        OP_RETURN_VALUE => {
            if let Some(&id) = o.first() {
                f(id);
            }
        }
        OP_CALL => {
            // Skip callee id at o[2]; operands start at o[3].
            for &id in o.iter().skip(3) {
                f(id);
            }
        }
        _ => {
            let start = match defined_id_index(op as u16) {
                Some(Some(1)) => 2,
                Some(Some(0)) => 1,
                _ => 0,
            };
            for (p, &id) in o[start..].iter().enumerate() {
                if super::super::late_gvn::is_literal_tail(op, p) {
                    continue;
                }
                f(id);
            }
        }
    }
}

/// Rewrites value operand IDs (never labels of merges/branches, never result IDs, never literal tails).
pub(super) fn remap_value_ids(iw: &mut [u32], map: &HashMap<u32, u32>) -> bool {
    let op = inst_op(iw);
    let mut changed = false;
    let apply = |slot: &mut u32, ch: &mut bool| {
        let mut cur = *slot;
        for _ in 0..16 {
            match map.get(&cur) {
                Some(&next) if next != cur => cur = next,
                _ => break,
            }
        }
        if cur != *slot {
            *slot = cur;
            *ch = true;
        }
    };
    match op {
        OP_PHI => {
            let mut i = 3;
            while i < iw.len() {
                apply(&mut iw[i], &mut changed);
                i += 2;
            }
        }
        OP_STORE => {
            if iw.len() >= 3 {
                apply(&mut iw[1], &mut changed);
                apply(&mut iw[2], &mut changed);
            }
        }
        OP_BRANCH_CONDITIONAL | OP_SWITCH => {
            if iw.len() >= 2 {
                apply(&mut iw[1], &mut changed);
            }
        }
        OP_RETURN_VALUE => {
            if iw.len() >= 2 {
                apply(&mut iw[1], &mut changed);
            }
        }
        OP_BRANCH | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_RETURN | OP_UNREACHABLE => {}
        OP_EXT_INST => {
            for slot in iw.iter_mut().skip(5) {
                apply(slot, &mut changed);
            }
        }
        OP_CALL => {
            for slot in iw.iter_mut().skip(4) {
                apply(slot, &mut changed);
            }
        }
        _ => {
            let start = match defined_id_index(op as u16) {
                Some(Some(1)) => 3,
                Some(Some(0)) => 2,
                _ => 1,
            };
            if start < iw.len() {
                for (p, slot) in iw[start..].iter_mut().enumerate() {
                    if super::super::late_gvn::is_literal_tail(op, p) {
                        continue;
                    }
                    apply(slot, &mut changed);
                }
            }
        }
    }
    changed
}

/// Remaps label IDs in terminators, merges, and `OpPhi` predecessor slots.
pub(super) fn remap_labels(iw: &mut [u32], map: &HashMap<u32, u32>) {
    let op = inst_op(iw);
    let rep = |s: &mut u32| {
        if let Some(&n) = map.get(s) {
            *s = n;
        }
    };
    match op {
        OP_BRANCH => {
            if iw.len() >= 2 {
                rep(&mut iw[1]);
            }
        }
        OP_BRANCH_CONDITIONAL => {
            if iw.len() >= 4 {
                rep(&mut iw[2]);
                rep(&mut iw[3]);
            }
        }
        OP_SELECTION_MERGE => {
            if iw.len() >= 2 {
                rep(&mut iw[1]);
            }
        }
        OP_LOOP_MERGE => {
            if iw.len() >= 3 {
                rep(&mut iw[1]);
                rep(&mut iw[2]);
            }
        }
        OP_SWITCH => {
            if iw.len() >= 3 {
                rep(&mut iw[2]);
                let mut i = 4;
                while i < iw.len() {
                    rep(&mut iw[i]);
                    i += 2;
                }
            }
        }
        OP_PHI => {
            let mut i = 4;
            while i < iw.len() {
                rep(&mut iw[i]);
                i += 2;
            }
        }
        _ => {}
    }
}

pub(super) struct ModInfo {
    pub(super) words: Vec<u32>,
    pub(super) header_end: usize,
    pub(super) header_insts: Vec<(usize, usize)>,
    pub(super) deco_insert_pos: usize,
    pub(super) decos_by_id: HashMap<u32, Vec<Vec<u32>>>,
    pub(super) drop_decos: HashSet<u32>,
    pub(super) extra_decos: Vec<Vec<u32>>,
    pub(super) extra_consts: Vec<Vec<u32>>,
    pub(super) bound: u32,
    pub(super) no_contraction: HashSet<u32>,
    pub(super) non_writable_vars: HashSet<u32>,
    pub(super) non_writable_members: HashSet<(u32, u32)>,
    pub(super) ptr_sc: HashMap<u32, u32>,
    pub(super) ptr_elem_ty: HashMap<u32, u32>,
    pub(super) var_sc: HashMap<u32, u32>,
    pub(super) var_ty: HashMap<u32, u32>,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) const_int_by_ty: HashMap<(u32, u32), u32>,
    pub(super) const_f32_by_ty: HashMap<(u32, u32), u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) const_bool_ids: [Option<u32>; 2],
    pub(super) const_ids: HashSet<u32>,
    pub(super) int_width: HashMap<u32, u32>,
    pub(super) float_ty: HashSet<u32>,
    pub(super) bool_ty: Option<u32>,
    pub(super) opaque_ty: HashSet<u32>,
    pub(super) glsl_ext: Option<u32>,
}

impl ModInfo {
    pub(super) fn parse(bytes: &[u8]) -> Option<(Self, Vec<(usize, usize)>)> {
        let (w, insts) = to_words(bytes)?;
        let header_end = insts.iter().position(|i| i.op == OP_FUNCTION)?;
        let funcs = super::super::guard_spv::find_functions(&insts);
        let mut info = Self {
            words: w.clone(),
            header_end: insts[header_end].at,
            header_insts: insts[..header_end].iter().map(|i| (i.at, i.len)).collect(),
            deco_insert_pos: insts[..header_end]
                .iter()
                .position(|i| {
                    matches!(
                        i.op,
                        op if op == Op::TypeVoid as u32
                            || op == Op::TypeBool as u32
                            || op == Op::TypeInt as u32
                            || op == Op::TypeFloat as u32
                    )
                })
                .unwrap_or(header_end),
            decos_by_id: HashMap::default(),
            drop_decos: HashSet::default(),
            extra_decos: Vec::new(),
            extra_consts: Vec::new(),
            bound: w[3],
            no_contraction: HashSet::default(),
            non_writable_vars: HashSet::default(),
            non_writable_members: HashSet::default(),
            ptr_sc: HashMap::default(),
            ptr_elem_ty: HashMap::default(),
            var_sc: HashMap::default(),
            var_ty: HashMap::default(),
            const_u32: HashMap::default(),
            const_f32: HashMap::default(),
            const_int_by_ty: HashMap::default(),
            const_f32_by_ty: HashMap::default(),
            const_bool: HashMap::default(),
            const_bool_ids: [None, None],
            const_ids: HashSet::default(),
            int_width: HashMap::default(),
            float_ty: HashSet::default(),
            bool_ty: None,
            opaque_ty: HashSet::default(),
            glsl_ext: None,
        };
        let mut u32_tys = HashSet::default();
        let mut f32_tys = HashSet::default();
        for inst in &insts[..header_end] {
            let s = &w[inst.at..inst.at + inst.len];
            match inst.op {
                op if op == Op::ExtInstImport as u32 && s.len() >= 3 => {
                    let bytes: Vec<u8> = s[2..].iter().flat_map(|x| x.to_le_bytes()).collect();
                    if bytes.starts_with(b"GLSL.std.450\0") {
                        info.glsl_ext = Some(s[1]);
                    }
                }
                OP_DECORATE if s.len() >= 3 => {
                    info.decos_by_id.entry(s[1]).or_default().push(s.to_vec());
                    if s[2] == Decoration::NoContraction as u32 {
                        info.no_contraction.insert(s[1]);
                    } else if s[2] == Decoration::NonWritable as u32 {
                        info.non_writable_vars.insert(s[1]);
                    }
                }
                OP_MEMBER_DECORATE if s.len() >= 4 => {
                    if s[3] == Decoration::NonWritable as u32 {
                        info.non_writable_members.insert((s[1], s[2]));
                    }
                }
                OP_TYPE_INT if s.len() == 4 => {
                    info.int_width.insert(s[1], s[2]);
                    if s[2] == 32 {
                        u32_tys.insert(s[1]);
                    }
                }
                OP_TYPE_FLOAT if s.len() == 3 => {
                    info.float_ty.insert(s[1]);
                    if s[2] == 32 {
                        f32_tys.insert(s[1]);
                    }
                }
                OP_TYPE_BOOL if s.len() == 2 => {
                    info.bool_ty = Some(s[1]);
                }
                OP_TYPE_IMAGE | OP_TYPE_SAMPLER | OP_TYPE_SAMPLED_IMAGE if s.len() >= 2 => {
                    info.opaque_ty.insert(s[1]);
                }
                OP_TYPE_POINTER if s.len() == 4 => {
                    info.ptr_sc.insert(s[1], s[2]);
                    info.ptr_elem_ty.insert(s[1], s[3]);
                }
                OP_CONSTANT if s.len() == 4 => {
                    info.const_ids.insert(s[2]);
                    if u32_tys.contains(&s[1]) {
                        info.const_u32.insert(s[2], s[3]);
                        info.const_int_by_ty.entry((s[1], s[3])).or_insert(s[2]);
                    }
                    if f32_tys.contains(&s[1]) {
                        info.const_f32.insert(s[2], s[3]);
                        info.const_f32_by_ty.entry((s[1], s[3])).or_insert(s[2]);
                    }
                }
                OP_CONSTANT_TRUE if s.len() == 3 => {
                    info.const_bool.insert(s[2], true);
                    info.const_bool_ids[1].get_or_insert(s[2]);
                    info.const_ids.insert(s[2]);
                }
                OP_CONSTANT_FALSE if s.len() == 3 => {
                    info.const_bool.insert(s[2], false);
                    info.const_bool_ids[0].get_or_insert(s[2]);
                    info.const_ids.insert(s[2]);
                }
                op if op == Op::ConstantNull as u32 && s.len() == 3 => {
                    info.const_ids.insert(s[2]);
                }
                op if op == Op::SpecConstant as u32 && s.len() >= 3 => {
                    info.const_ids.insert(s[2]);
                }
                OP_VARIABLE if s.len() >= 4 => {
                    info.var_ty.insert(s[2], s[1]);
                    info.var_sc.insert(s[2], s[3]);
                }
                _ => {}
            }
        }
        let ranges = funcs.into_iter().map(|(a, b)| (insts[a].at, insts[b].at + insts[b].len)).collect();
        Some((info, ranges))
    }

    pub(super) fn fresh_id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    /// Returns an existing 32-bit `OpConstant %ty val` ID or appends a new one at the end
    /// of the header (after all `OpType*` declarations, before the first `OpFunction`).
    pub(super) fn ensure_int_const(&mut self, ty: u32, val: u32) -> Option<u32> {
        if self.int_width.get(&ty) != Some(&32) {
            return None;
        }
        if let Some(&id) = self.const_int_by_ty.get(&(ty, val)) {
            return Some(id);
        }
        let id = self.fresh_id();
        self.extra_consts.push(enc(OP_CONSTANT, &[ty, id, val]));
        self.const_u32.insert(id, val);
        self.const_int_by_ty.insert((ty, val), id);
        self.const_ids.insert(id);
        Some(id)
    }

    pub(super) fn finish(&self, fn_words: Vec<Vec<u32>>) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        if self.drop_decos.is_empty() && self.extra_decos.is_empty() && self.extra_consts.is_empty() {
            let mut hdr = self.words[..self.header_end].to_vec();
            hdr[3] = self.bound;
            for w in hdr {
                out.extend_from_slice(&w.to_le_bytes());
            }
        } else {
            for w in &self.words[..5] {
                let val = if std::ptr::eq(w, &self.words[3]) { self.bound } else { *w };
                out.extend_from_slice(&val.to_le_bytes());
            }
            for (idx, &(at, len)) in self.header_insts.iter().enumerate() {
                if idx == self.deco_insert_pos {
                    for d in &self.extra_decos {
                        for &w in d {
                            out.extend_from_slice(&w.to_le_bytes());
                        }
                    }
                }
                let s = &self.words[at..at + len];
                if inst_op(s) == OP_DECORATE && s.len() >= 3 && self.drop_decos.contains(&s[1]) {
                    continue;
                }
                for &w in s {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            if self.deco_insert_pos >= self.header_insts.len() {
                for d in &self.extra_decos {
                    for &w in d {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            for c in &self.extra_consts {
                for &w in c {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        for fw in fn_words {
            for w in fw {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    pub(super) fn is_uniform_constant_ptr(&self, ptr: u32) -> bool {
        self.var_sc.get(&ptr) == Some(&SC_UNIFORM_CONSTANT)
    }

    #[allow(dead_code)]
    pub(super) fn is_opaque_type(&self, ty: u32) -> bool {
        self.opaque_ty.contains(&ty)
    }

    pub(super) fn copy_decos(&mut self, old_id: u32, new_id: u32) {
        if let Some(list) = self.decos_by_id.get(&old_id).cloned() {
            for mut d in list {
                d[1] = new_id;
                if d.len() >= 3 && d[2] == Decoration::NoContraction as u32 {
                    self.no_contraction.insert(new_id);
                }
                self.extra_decos.push(d);
            }
        }
    }
}
