//! Shared lightweight SPIR-V IR, CFG, dominator, decoration, and interprocedural
//! purity/non-negativity/float-range helpers for [`super::pixel_4k_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{Inst, encode, ops_of, rewrite_values};

pub(super) const OP_NAME: u32 = Op::Name as u32;
pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_CONVERT_STOF: u32 = Op::ConvertSToF as u32;
pub(super) const OP_CONVERT_UTOF: u32 = Op::ConvertUToF as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_IMAGE: u32 = Op::Image as u32;
pub(super) const OP_IMAGE_FETCH: u32 = Op::ImageFetch as u32;
pub(super) const OP_IMAGE_GATHER: u32 = Op::ImageGather as u32;
pub(super) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = Op::ImageSampleImplicitLod as u32;
pub(super) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = Op::ImageSampleExplicitLod as u32;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u32 = Op::ImageQuerySizeLod as u32;
pub(super) const OP_IMAGE_QUERY_LEVELS: u32 = Op::ImageQueryLevels as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_KILL: u32 = Op::Kill as u32;
pub(super) const OP_DEMOTE_TO_HELPER: u32 = 5380; // OpDemoteToHelperInvocation
pub(super) const OP_TERMINATE_INVOCATION: u32 = 4416; // OpTerminateInvocation
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
pub(super) const OP_DECORATE_STRING: u32 = 5632; // OpDecorateString
pub(super) const OP_LABEL: u32 = Op::Label as u32;
pub(super) const OP_BRANCH: u32 = Op::Branch as u32;
pub(super) const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
pub(super) const OP_SWITCH: u32 = Op::Switch as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_SHIFT_LEFT: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHIFT_RIGHT_L: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_BITFIELD_UEXTRACT: u32 = Op::BitFieldUExtract as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
pub(super) const OP_ULESS_THAN: u32 = Op::ULessThan as u32;
pub(super) const OP_ULESS_EQUAL: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_UGREATER_THAN: u32 = Op::UGreaterThan as u32;
pub(super) const OP_UGREATER_EQUAL: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_SLESS_THAN: u32 = Op::SLessThan as u32;
pub(super) const OP_SLESS_EQUAL: u32 = Op::SLessThanEqual as u32;
pub(super) const OP_SGREATER_THAN: u32 = Op::SGreaterThan as u32;
pub(super) const OP_SGREATER_EQUAL: u32 = Op::SGreaterThanEqual as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_FADD: u32 = Op::FAdd as u32;
pub(super) const OP_FSUB: u32 = Op::FSub as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
pub(super) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;

pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_FRACT: u32 = 10;
pub(super) const GLSL_EXP2: u32 = 28;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INVERSE_SQRT: u32 = 32;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;

pub(super) fn is_atomic_op(op: u32) -> bool {
    matches!(op, 227..=240 | 242 | 243 | 6014 | 6015 | 6035)
}

pub(super) fn is_barrier_or_side_effect(op: u32) -> bool {
    matches!(
        op,
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_KILL | OP_DEMOTE_TO_HELPER | OP_TERMINATE_INVOCATION
    )
}

pub(super) fn decode_name(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) fn is_immutable_descriptor_name(name: &str) -> bool {
    name == "resolve_table_bounds_root"
        || name == "resolve_table_view_root"
        || name == "ptr_check_root_reach"
        || name == "ptr_check_reach"
}

pub(super) struct ModMeta {
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) first_fn: usize,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) const_i32_bits: HashMap<u32, u32>,
    pub(super) const_f32_bits: HashMap<u32, u32>,
    pub(super) zero_int_by_ty: HashMap<u32, u32>,
    pub(super) type_of: HashMap<u32, u32>,
    pub(super) ptr_storage: HashMap<u32, u32>,
    pub(super) var_storage: HashMap<u32, u32>,
    pub(super) non_writable_vars: HashSet<u32>,
    pub(super) non_writable_types: HashSet<u32>,
    pub(super) no_contraction: HashSet<u32>,
    pub(super) other_decorated: HashSet<u32>,
    pub(super) fn_names: HashMap<u32, String>,
    pub(super) next_bound: u32,
}

pub(super) fn scan_mod_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let mut m = ModMeta {
        glsl_id: 0,
        bool_ty: 0,
        u32_ty: 0,
        i32_ty: 0,
        f32_ty: 0,
        first_fn: insts.len(),
        true_id: 0,
        false_id: 0,
        const_u32: HashMap::default(),
        const_i32_bits: HashMap::default(),
        const_f32_bits: HashMap::default(),
        zero_int_by_ty: HashMap::default(),
        type_of: HashMap::default(),
        ptr_storage: HashMap::default(),
        var_storage: HashMap::default(),
        non_writable_vars: HashSet::default(),
        non_writable_types: HashSet::default(),
        no_contraction: HashSet::default(),
        other_decorated: HashSet::default(),
        fn_names: HashMap::default(),
        next_bound: w.get(3).copied().unwrap_or(1),
    };
    let mut member_nw: HashMap<u32, (usize, usize)> = HashMap::default();
    let mut struct_members: HashMap<u32, usize> = HashMap::default();
    for (idx, &inst) in insts.iter().enumerate() {
        let o = ops_of(w, inst);
        if inst.op == OP_FUNCTION && m.first_fn == insts.len() {
            m.first_fn = idx;
        }
        match inst.op {
            OP_NAME if o.len() >= 2 => {
                m.fn_names.insert(o[0], decode_name(&o[1..]));
            }
            OP_EXT_INST_IMPORT if o.len() >= 2 && decode_name(&o[1..]) == "GLSL.std.450" => {
                m.glsl_id = o[0];
            }
            OP_TYPE_BOOL if o.len() == 1 => m.bool_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => m.u32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => m.i32_ty = o[0],
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => m.f32_ty = o[0],
            OP_TYPE_POINTER if o.len() == 3 => {
                m.ptr_storage.insert(o[0], o[1]);
                m.type_of.insert(o[0], o[2]);
            }
            OP_VARIABLE if o.len() >= 3 => {
                m.var_storage.insert(o[1], o[2]);
            }
            OP_DECORATE if o.len() >= 2 => {
                let dec = o[1];
                if dec == Decoration::NonWritable as u32 {
                    m.non_writable_vars.insert(o[0]);
                } else if dec == Decoration::NoContraction as u32 {
                    m.no_contraction.insert(o[0]);
                } else {
                    m.other_decorated.insert(o[0]);
                }
            }
            OP_MEMBER_DECORATE if o.len() >= 3 && o[2] == Decoration::NonWritable as u32 => {
                member_nw.entry(o[0]).or_insert((0, 0)).0 += 1;
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                m.other_decorated.insert(o[0]);
            }
            x if x == Op::TypeStruct as u32 && !o.is_empty() => {
                struct_members.insert(o[0], o.len() - 1);
            }
            _ => {}
        }
        if matches!(defined_id_index(inst.op as u16), Some(Some(1)))
            && o.len() >= 2
            && inst.op != OP_TYPE_POINTER
        {
            m.type_of.insert(o[1], o[0]);
        }
    }
    for (sty, (nw_cnt, _)) in member_nw {
        if let Some(&total) = struct_members.get(&sty)
            && total > 0
            && nw_cnt == total
        {
            m.non_writable_types.insert(sty);
        }
    }
    for &inst in &insts[..m.first_fn] {
        let o = ops_of(w, inst);
        match inst.op {
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == m.bool_ty => {
                m.true_id = o[1];
                m.type_of.insert(o[1], o[0]);
            }
            OP_CONSTANT_FALSE if o.len() == 2 && o[0] == m.bool_ty => {
                m.false_id = o[1];
                m.type_of.insert(o[1], o[0]);
            }
            OP_CONSTANT if o.len() == 3 => {
                m.type_of.insert(o[1], o[0]);
                if o[0] == m.u32_ty {
                    m.const_u32.insert(o[1], o[2]);
                    if o[2] == 0 {
                        m.zero_int_by_ty.entry(o[0]).or_insert(o[1]);
                    }
                } else if o[0] == m.i32_ty {
                    m.const_i32_bits.insert(o[1], o[2]);
                    if o[2] == 0 {
                        m.zero_int_by_ty.entry(o[0]).or_insert(o[1]);
                    }
                } else if o[0] == m.f32_ty {
                    m.const_f32_bits.insert(o[1], o[2]);
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                m.type_of.insert(o[1], o[0]);
                if o[0] == m.u32_ty {
                    m.const_u32.insert(o[1], 0);
                    m.zero_int_by_ty.entry(o[0]).or_insert(o[1]);
                } else if o[0] == m.i32_ty {
                    m.const_i32_bits.insert(o[1], 0);
                    m.zero_int_by_ty.entry(o[0]).or_insert(o[1]);
                } else if o[0] == m.f32_ty {
                    m.const_f32_bits.insert(o[1], 0);
                }
            }
            _ => {}
        }
    }
    m
}

impl ModMeta {
    pub(super) fn const_int(&self, id: u32) -> Option<u32> {
        self.const_u32.get(&id).or_else(|| self.const_i32_bits.get(&id)).copied()
    }

    pub(super) fn is_non_writable_var(&self, ptr: u32) -> bool {
        self.non_writable_vars.contains(&ptr)
    }

    pub(super) fn var_is_non_writable_type(&self, var_ptr_ty: u32) -> bool {
        self.type_of
            .get(&var_ptr_ty)
            .is_some_and(|pointee| self.non_writable_types.contains(pointee))
    }

    pub(super) fn is_zero_int(&self, id: u32) -> bool {
        self.const_int(id) == Some(0)
    }

    pub(super) fn is_f32_const(&self, id: u32) -> Option<f32> {
        self.const_f32_bits.get(&id).map(|&b| f32::from_bits(b))
    }
}

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) label_words: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
}

pub(super) struct Cfg {
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) rpo: Vec<usize>,
    pub(super) idom: Vec<Option<usize>>,
    pub(super) children: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>,
}

pub(super) fn split_fn(w: &[u32], insts: &[Inst], fstart: usize, fend: usize) -> (Vec<Vec<u32>>, Vec<Block>) {
    let mut header = Vec::new();
    let mut blocks = Vec::new();
    let mut cur_label = 0u32;
    let mut cur_label_words = Vec::new();
    let mut cur_insts = Vec::new();
    let mut in_block = false;
    for &inst in &insts[fstart..fend] {
        let words = w[inst.at..inst.at + inst.len].to_vec();
        if inst.op == OP_LABEL {
            if in_block {
                blocks.push(Block {
                    label: cur_label,
                    label_words: std::mem::take(&mut cur_label_words),
                    insts: std::mem::take(&mut cur_insts),
                });
            }
            cur_label = words[1];
            cur_label_words = words;
            in_block = true;
        } else if in_block {
            cur_insts.push(words);
        } else {
            header.push(words);
        }
    }
    if in_block {
        blocks.push(Block {
            label: cur_label,
            label_words: cur_label_words,
            insts: cur_insts,
        });
    }
    (header, blocks)
}

pub(super) fn serialize_fn(header: &[Vec<u32>], blocks: &[Block]) -> Vec<u32> {
    let mut out = Vec::new();
    for h in header {
        out.extend_from_slice(h);
    }
    for b in blocks {
        out.extend_from_slice(&b.label_words);
        for ins in &b.insts {
            out.extend_from_slice(ins);
        }
    }
    out.extend_from_slice(&encode(OP_FUNCTION_END, &[]));
    out
}

pub(super) fn rebuild_module(
    w: &[u32],
    insts: &[Inst],
    first_fn: usize,
    fns: &[(usize, usize)],
    fn_words: &[Vec<u32>],
    bound: u32,
) -> Vec<u8> {
    let mut out: Vec<u32> = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    out[3] = out[3].max(bound);
    let mut cursor = 0usize;
    for (idx, &inst) in insts.iter().enumerate() {
        if idx < first_fn {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
            continue;
        }
        if cursor < fns.len() && idx == fns[cursor].0 {
            out.extend_from_slice(&fn_words[cursor]);
            cursor += 1;
            continue;
        }
        if cursor > 0 && idx <= fns[cursor - 1].1 {
            continue;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
    }
    out.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let label_to_idx: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (bi, b) in blocks.iter().enumerate() {
        let Some(term) = b.insts.last() else { continue };
        let op = term[0] & 0xffff;
        let targets: Vec<u32> = match op {
            OP_BRANCH if term.len() >= 2 => vec![term[1]],
            OP_BRANCH_CONDITIONAL if term.len() >= 4 => vec![term[2], term[3]],
            OP_SWITCH if term.len() >= 3 => {
                let mut t = vec![term[2]];
                for pair in term[3..].as_chunks::<2>().0.iter() {
                    t.push(pair[1]);
                }
                t
            }
            _ => Vec::new(),
        };
        for t in targets {
            if let Some(&ti) = label_to_idx.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
                preds[ti].push(bi);
            }
        }
    }
    let mut reachable = vec![false; n];
    let mut post = Vec::with_capacity(n);
    if n > 0 {
        let mut stack = vec![(0usize, 0usize)];
        reachable[0] = true;
        while let Some((u, next)) = stack.last_mut() {
            let u = *u;
            if *next < succs[u].len() {
                let v = succs[u][*next];
                *next += 1;
                if !reachable[v] {
                    reachable[v] = true;
                    stack.push((v, 0));
                }
            } else {
                post.push(u);
                stack.pop();
            }
        }
    }
    post.reverse();
    let rpo = post;
    let mut rpo_num = vec![usize::MAX; n];
    for (i, &b) in rpo.iter().enumerate() {
        rpo_num[b] = i;
    }
    let mut idom = vec![None; n];
    if n > 0 {
        idom[0] = Some(0);
    }
    let intersect = |mut a: usize, mut b: usize, idom: &[Option<usize>]| -> usize {
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = idom[a].unwrap_or(0);
            }
            while rpo_num[b] > rpo_num[a] {
                b = idom[b].unwrap_or(0);
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom = None;
            for &p in &preds[b] {
                if idom[p].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(cur, p, &idom),
                    });
                }
            }
            if new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    let mut children = vec![Vec::new(); n];
    for (b, &d) in idom.iter().enumerate() {
        if let Some(p) = d
            && p != b
        {
            children[p].push(b);
        }
    }
    Cfg { succs, rpo, idom, children, reachable }
}

pub(super) use super::facts::{FnFacts, analyze_functions};

pub(super) fn resolve_id(repl: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..16 {
        match repl.get(&id) {
            Some(&next) if next != id => id = next,
            _ => break,
        }
    }
    id
}

pub(super) fn rewrite_inst(ins: &mut [u32], repl: &HashMap<u32, u32>) -> bool {
    if repl.is_empty() || ins.len() <= 1 {
        return false;
    }
    let op = ins[0] & 0xffff;
    rewrite_values(op, &mut ins[1..], |id| resolve_id(repl, id))
}
