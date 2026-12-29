//! Shared IR, CFG, dominator, metadata, and module-rebuild helpers for
//! [`super::tiled_taa_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::Decoration;
use victory_spirv::ops::{ExecutionMode, Op};
use victory_spirv::opt::defined_id_index;

use super::super::cfg_dom::Intervals;
use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_CONSTANT_FALSE, OP_DECORATE,
    OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL, OP_SWITCH,
    ops_of, to_bytes,
};
pub(super) use super::super::guard_spv::OP_EXT_INST;
use super::super::late_gvn::is_commutative_exact;

pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
pub(super) const OP_KILL: u32 = Op::Kill as u32;
pub(super) const OP_RETURN: u32 = Op::Return as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
pub(super) const OP_TERMINATE_INVOCATION: u32 = 4416;
pub(super) const OP_DEMOTE_TO_HELPER: u32 = 5380;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_FNEGATE: u32 = Op::FNegate as u32;
pub(super) const OP_FADD: u32 = Op::FAdd as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_IEQUAL: u32 = Op::IEqual as u32;
pub(super) const OP_INOT_EQ: u32 = Op::INotEqual as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = Op::ImageSampleExplicitLod as u32;
pub(super) const OP_IMAGE_FETCH: u32 = Op::ImageFetch as u32;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u32 = Op::ImageQuerySizeLod as u32;
pub(super) const OP_IMAGE_QUERY_LEVELS: u32 = Op::ImageQueryLevels as u32;
pub(super) const OP_GROUP_BALLOT: u32 = Op::GroupNonUniformBallot as u32;
pub(super) const OP_GROUP_SHUFFLE: u32 = Op::GroupNonUniformShuffle as u32;

pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INV_SQRT: u32 = 32;
pub(super) const GLSL_EXP2: u32 = 27;
pub(super) const GLSL_FIND_ILSB: u32 = 73;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_UNPACK_HALF2X16: u32 = 62;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;

pub(super) const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;

/// Module-level metadata extracted in one linear pass.
#[derive(Default)]
pub(super) struct ModMeta {
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) int_width: HashMap<u32, u32>,
    pub(super) type_of: HashMap<u32, u32>,
    pub(super) const_int: HashMap<u32, (u32, u64)>,
    pub(super) int_const_by_val: HashMap<(u32, u64), u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) ptr_storage: HashMap<u32, u32>,
    pub(super) array_len: HashMap<u32, u64>,
    pub(super) ptr_elem_ty: HashMap<u32, u32>,
    pub(super) nc_ids: HashSet<u32>,
    pub(super) other_dec: HashSet<u32>,
    pub(super) local_inv_idx_vars: HashSet<u32>,
    pub(super) local_size_prod: Option<u64>,
    pub(super) var_storage: HashMap<u32, u32>,
    pub(super) var_ptr_ty: HashMap<u32, u32>,
    pub(super) has_demote_or_kill: bool,
    pub(super) first_fn: usize,
    pub(super) first_const: usize,
}

pub(super) fn scan_mod_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let mut m = ModMeta { first_fn: insts.len(), first_const: insts.len(), ..ModMeta::default() };
    let mut id_const_raw: HashMap<u32, u64> = HashMap::default();
    let mut builtin_ids: HashSet<u32> = HashSet::default();
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        if i.op == OP_FUNCTION && m.first_fn == insts.len() {
            m.first_fn = idx;
        }
        if m.first_const == insts.len()
            && matches!(i.op, OP_CONSTANT | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_CONSTANT_NULL | OP_VARIABLE)
        {
            m.first_const = idx;
        }
        match i.op {
            OP_EXT_INST_IMPORT if o.len() >= 2 => {
                if let Some(s) = decode_str(&o[1..])
                    && s == "GLSL.std.450"
                {
                    m.glsl_id = o[0];
                }
            }
            OP_EXECUTION_MODE if o.len() >= 5 && o[1] == ExecutionMode::LocalSize as u32 => {
                let prod = (o[2] as u64).saturating_mul(o[3] as u64).saturating_mul(o[4] as u64);
                m.local_size_prod = Some(match m.local_size_prod {
                    Some(prev) => prev.max(prod),
                    None => prod,
                });
            }
            OP_TYPE_BOOL if o.len() == 1 => m.bool_ty = o[0],
            OP_TYPE_INT if o.len() == 3 => {
                m.int_width.insert(o[0], o[1]);
                if o[1] == 32 && o[2] == 0 {
                    m.u32_ty = o[0];
                } else if o[1] == 32 && o[2] == 1 {
                    m.i32_ty = o[0];
                }
            }
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => m.f32_ty = o[0],
            OP_TYPE_POINTER if o.len() == 3 => {
                m.ptr_storage.insert(o[0], o[1]);
                m.ptr_elem_ty.insert(o[0], o[2]);
            }
            OP_TYPE_ARRAY if o.len() == 3 => {
                if let Some(&len) = id_const_raw.get(&o[2]) {
                    m.array_len.insert(o[0], len);
                }
            }
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == Decoration::NoContraction as u32 {
                    m.nc_ids.insert(o[0]);
                } else {
                    m.other_dec.insert(o[0]);
                    if o[1] == Decoration::BuiltIn as u32 && o.len() >= 3 && o[2] == BUILTIN_LOCAL_INVOCATION_INDEX {
                        builtin_ids.insert(o[0]);
                    }
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                m.other_dec.insert(o[0]);
            }
            OP_DEMOTE_TO_HELPER | OP_KILL | OP_TERMINATE_INVOCATION => {
                m.has_demote_or_kill = true;
            }
            OP_VARIABLE if o.len() >= 3 => {
                m.var_ptr_ty.insert(o[1], o[0]);
                m.var_storage.insert(o[1], o[2]);
                if builtin_ids.contains(&o[1]) {
                    m.local_inv_idx_vars.insert(o[1]);
                }
            }
            _ => {}
        }
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
            m.type_of.insert(o[1], o[0]);
        }
        match i.op {
            OP_CONSTANT if o.len() == 3 => {
                let (ty, id, bits) = (o[0], o[1], o[2]);
                if m.int_width.get(&ty) == Some(&32) {
                    m.const_int.insert(id, (ty, bits as u64));
                    m.int_const_by_val.entry((ty, bits as u64)).or_insert(id);
                    id_const_raw.insert(id, bits as u64);
                } else if ty == m.f32_ty {
                    m.const_f32.insert(id, bits);
                }
            }
            OP_CONSTANT if o.len() == 4 => {
                let (ty, id) = (o[0], o[1]);
                if m.int_width.get(&ty) == Some(&64) {
                    let bits = (o[2] as u64) | ((o[3] as u64) << 32);
                    m.const_int.insert(id, (ty, bits));
                    m.int_const_by_val.entry((ty, bits)).or_insert(id);
                    id_const_raw.insert(id, bits);
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                let (ty, id) = (o[0], o[1]);
                if m.int_width.contains_key(&ty) {
                    m.const_int.insert(id, (ty, 0));
                    m.int_const_by_val.entry((ty, 0)).or_insert(id);
                    id_const_raw.insert(id, 0);
                } else if ty == m.f32_ty {
                    m.const_f32.insert(id, 0);
                } else if ty == m.bool_ty {
                    m.const_bool.insert(id, false);
                }
            }
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == m.bool_ty => {
                m.const_bool.insert(o[1], true);
            }
            OP_CONSTANT_FALSE if o.len() == 2 && o[0] == m.bool_ty => {
                m.const_bool.insert(o[1], false);
            }
            _ => {}
        }
    }
    m
}

fn decode_str(words: &[u32]) -> Option<String> {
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

pub(super) fn is_atomic_op(op: u32) -> bool {
    (Op::AtomicLoad as u32..=242).contains(&op) || matches!(op, 5614 | 5615 | 6035)
}

pub(super) fn encode_inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(1 + operands.len());
    v.push((((operands.len() + 1) as u32) << 16) | (op & 0xffff));
    v.extend_from_slice(operands);
    v
}

pub(super) fn inst_def(iw: &[u32]) -> Option<u32> {
    let op = iw[0] & 0xffff;
    match defined_id_index(op as u16) {
        Some(Some(idx)) => iw.get(1 + idx).copied(),
        _ => None,
    }
}

pub(super) fn is_comm(op: u32) -> bool {
    is_commutative_exact(op)
}

/// Basic block representation for function-level rewrites.
pub(super) struct Block {
    pub(super) label: u32,
    pub(super) label_words: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
}

/// Parsed function split into header, entry locals, and basic blocks.
pub(super) struct FnIr {
    pub(super) head: Vec<Vec<u32>>,
    pub(super) blocks: Vec<Block>,
    pub(super) end: Vec<u32>,
}

pub(super) fn split_fn(w: &[u32], insts: &[Inst], fstart: usize, fend: usize) -> Option<FnIr> {
    let mut head = Vec::new();
    let mut k = fstart;
    while k < fend && insts[k].op != OP_LABEL {
        head.push(w[insts[k].at..insts[k].at + insts[k].len].to_vec());
        k += 1;
    }
    let mut blocks = Vec::new();
    while k < fend {
        if insts[k].op != OP_LABEL {
            return None;
        }
        let lw = w[insts[k].at..insts[k].at + insts[k].len].to_vec();
        let label = lw[1];
        k += 1;
        let mut binsts = Vec::new();
        while k < fend && insts[k].op != OP_LABEL {
            binsts.push(w[insts[k].at..insts[k].at + insts[k].len].to_vec());
            k += 1;
        }
        blocks.push(Block { label, label_words: lw, insts: binsts });
    }
    if blocks.is_empty() {
        return None;
    }
    let end = w[insts[fend].at..insts[fend].at + insts[fend].len].to_vec();
    Some(FnIr { head, blocks, end })
}

pub(super) fn serialize_fn(fn_ir: &FnIr) -> Vec<u32> {
    let mut out = Vec::new();
    for h in &fn_ir.head {
        out.extend_from_slice(h);
    }
    for b in &fn_ir.blocks {
        out.extend_from_slice(&b.label_words);
        for iw in &b.insts {
            out.extend_from_slice(iw);
        }
    }
    out.extend_from_slice(&fn_ir.end);
    out
}

/// Control-flow graph and dominator tree for a function.
pub(super) struct Cfg {
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) succs: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>,
    pub(super) dom: Intervals,
    pub(super) children: Vec<Vec<usize>>,
}

pub(super) fn succ_labels(term: &[u32]) -> Vec<u32> {
    let (op, o) = (term[0] & 0xffff, &term[1..]);
    let mut out = Vec::new();
    match op {
        OP_BRANCH if !o.is_empty() => out.push(o[0]),
        OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
            out.push(o[1]);
            out.push(o[2]);
        }
        OP_SWITCH if o.len() >= 2 => {
            out.push(o[1]);
            for c in o[2..].chunks(2) {
                if c.len() == 2 {
                    out.push(c[1]);
                }
            }
        }
        _ => {}
    }
    out
}

pub(super) fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let label_to_idx: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (bi, b) in blocks.iter().enumerate() {
        let Some(term) = b.insts.last() else { continue };
        for lbl in succ_labels(term) {
            if let Some(&s) = label_to_idx.get(&lbl)
                && !succs[bi].contains(&s)
            {
                succs[bi].push(s);
                preds[s].push(bi);
            }
        }
    }
    let mut reachable = vec![false; n];
    if n > 0 {
        let mut stack = vec![0usize];
        reachable[0] = true;
        while let Some(bi) = stack.pop() {
            for &s in &succs[bi] {
                if !reachable[s] {
                    reachable[s] = true;
                    stack.push(s);
                }
            }
        }
    }
    let (dom, children, _idom) = Intervals::build(&reachable, &preds);
    Cfg { preds, succs, reachable, dom, children }
}

/// Rebuilds module bytes from original words, instruction spans, extra header/const words,
/// new id bound, and replaced function bodies.
pub(super) fn rebuild_module(
    w: &[u32],
    insts: &[Inst],
    bound: u32,
    extra_consts: &[Vec<u32>],
    insert_const_at: usize,
    fn_repl: &[(usize, usize, Vec<u32>)],
    strip_decs: &HashSet<u32>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() + extra_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    let mut fn_idx = 0usize;
    let mut k = 0usize;
    while k < insts.len() {
        if k == insert_const_at {
            for c in extra_consts {
                out.extend_from_slice(c);
            }
        }
        if fn_idx < fn_repl.len() && k == fn_repl[fn_idx].0 {
            let (_, fend, ref words) = fn_repl[fn_idx];
            out.extend_from_slice(words);
            k = fend + 1;
            fn_idx += 1;
            continue;
        }
        let i = insts[k];
        if i.op == OP_DECORATE && i.len >= 3 && strip_decs.contains(&w[i.at + 1]) {
            k += 1;
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
        k += 1;
    }
    to_bytes(&out)
}
