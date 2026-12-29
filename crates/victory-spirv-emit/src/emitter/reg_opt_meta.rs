//! SPIR-V module metadata, opcode tables, purity, and call-effect classification for [`super::reg_opt`].

use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::Op;
use victory_spirv::opt::visit_uses;
use victory_spirv::parse::read_string;

pub(super) const OP_NAME: u32 = Op::Name as u32;
pub(super) const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_TYPE_UNTYPED_PTR: u32 = Op::TypeUntypedPointerKHR as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT: u32 = Op::Constant as u32;
pub(super) const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
pub(super) const OP_CONSTANT_SAMPLER: u32 = Op::ConstantSampler as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_SPEC_TRUE: u32 = Op::SpecConstantTrue as u32;
pub(super) const OP_SPEC_FALSE: u32 = Op::SpecConstantFalse as u32;
pub(super) const OP_SPEC_CONST: u32 = Op::SpecConstant as u32;
pub(super) const OP_SPEC_COMPOSITE: u32 = Op::SpecConstantComposite as u32;
pub(super) const OP_UNDEF: u32 = Op::Undef as u32;
pub(super) const OP_FUNCTION: u32 = Op::Function as u32;
pub(super) const OP_FUNCTION_PARAMETER: u32 = Op::FunctionParameter as u32;
pub(super) const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_UNTYPED_VARIABLE: u32 = Op::UntypedVariableKHR as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_DECORATE: u32 = Op::Decorate as u32;
pub(super) const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_LABEL: u32 = Op::Label as u32;
pub(super) const OP_BRANCH: u32 = Op::Branch as u32;
pub(super) const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
pub(super) const OP_SWITCH: u32 = Op::Switch as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_ATOMIC_STORE: u32 = Op::AtomicStore as u32;
pub(super) const OP_ATOMIC_EXCHANGE: u32 = Op::AtomicExchange as u32;
pub(super) const OP_ATOMIC_CMP_XCHG: u32 = Op::AtomicCompareExchange as u32;
pub(super) const OP_ATOMIC_IINC: u32 = Op::AtomicIIncrement as u32;
pub(super) const OP_ATOMIC_XOR: u32 = Op::AtomicXor as u32;
pub(super) const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_EMIT_VERTEX: u32 = Op::EmitVertex as u32;
pub(super) const OP_END_PRIMITIVE: u32 = Op::EndPrimitive as u32;
pub(super) const OP_SET_MESH_OUTPUTS: u32 = Op::SetMeshOutputsEXT as u32;
pub(super) const OP_KILL: u32 = Op::Kill as u32;
pub(super) const OP_BEGIN_INTERLOCK: u32 = Op::BeginInvocationInterlockEXT as u32;
pub(super) const OP_END_INTERLOCK: u32 = Op::EndInvocationInterlockEXT as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;

pub(super) const SC_FUNCTION: u32 = StorageClass::Function as u32;
const SC_WORKGROUP: u32 = StorageClass::Workgroup as u32;
const SC_PRIVATE: u32 = StorageClass::Private as u32;
const SC_INPUT: u32 = StorageClass::Input as u32;

pub(super) const TOP: u32 = u32::MAX;
pub(super) const BOT: u32 = 0;

#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) start: usize,
    pub(super) words: usize,
    pub(super) op: u32,
}

pub(super) struct Meta {
    pub(super) bound: usize,
    pub(super) res_type: Vec<u32>,
    pub(super) ptr_storage: Vec<u32>,
    pub(super) bool_const: Vec<u8>,
    pub(super) decorated: Vec<bool>,
    pub(super) glsl_sets: Vec<u32>,
}

pub(super) fn parse_insts(words: &[u32]) -> Option<Vec<Span>> {
    if words.len() < 5 {
        return None;
    }
    let mut out = Vec::with_capacity(words.len() / 3);
    let mut p = 5usize;
    while p < words.len() {
        let wc = (words[p] >> 16) as usize;
        if wc == 0 || p + wc > words.len() {
            return None;
        }
        out.push(Span { start: p, words: wc, op: words[p] & 0xffff });
        p += wc;
    }
    Some(out)
}

pub(super) fn collect_meta(words: &[u32], spans: &[Span]) -> Meta {
    let bound = (words[3] as usize).max(1) + 1;
    let mut meta = Meta {
        bound,
        res_type: vec![0; bound],
        ptr_storage: vec![u32::MAX; bound],
        bool_const: vec![0; bound],
        decorated: vec![false; bound],
        glsl_sets: Vec::new(),
    };
    for &sp in spans {
        let ops = &words[sp.start + 1..sp.start + sp.words];
        match sp.op {
            OP_EXT_INST_IMPORT if ops.len() >= 2 => {
                if read_string(&ops[1..]).as_deref() == Some("GLSL.std.450") {
                    meta.glsl_sets.push(ops[0]);
                }
            }
            OP_DECORATE | OP_DECORATE_ID if !ops.is_empty() => {
                let id = ops[0] as usize;
                if id < bound
                    && !(sp.op == OP_DECORATE && ops.get(1) == Some(&(Decoration::NoContraction as u32)))
                {
                    meta.decorated[id] = true;
                }
            }
            OP_TYPE_POINTER if ops.len() >= 3 && (ops[0] as usize) < bound => {
                meta.ptr_storage[ops[0] as usize] = ops[1];
            }
            OP_TYPE_UNTYPED_PTR if ops.len() >= 2 && (ops[0] as usize) < bound => {
                meta.ptr_storage[ops[0] as usize] = ops[1];
            }
            OP_CONSTANT_FALSE if ops.len() >= 2 && (ops[1] as usize) < bound => {
                meta.res_type[ops[1] as usize] = ops[0];
                meta.bool_const[ops[1] as usize] = 1;
            }
            OP_CONSTANT_TRUE if ops.len() >= 2 && (ops[1] as usize) < bound => {
                meta.res_type[ops[1] as usize] = ops[0];
                meta.bool_const[ops[1] as usize] = 2;
            }
            OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_SAMPLER
            | OP_CONSTANT_NULL
            | OP_SPEC_TRUE
            | OP_SPEC_FALSE
            | OP_SPEC_CONST
            | OP_SPEC_COMPOSITE
            | OP_UNDEF
            | OP_VARIABLE
            | OP_UNTYPED_VARIABLE
                if ops.len() >= 2 && (ops[1] as usize) < bound =>
            {
                meta.res_type[ops[1] as usize] = ops[0];
            }
            _ => {}
        }
        if sp.op == OP_FUNCTION {
            break;
        }
    }
    meta
}

fn is_external_ptr(meta: &Meta, is_fn_var: &[bool], ptr: u32) -> bool {
    let idx = ptr as usize;
    if idx < is_fn_var.len() && is_fn_var[idx] {
        return false;
    }
    let ty = meta.res_type.get(idx).copied().unwrap_or(0) as usize;
    let sc = meta.ptr_storage.get(ty).copied().unwrap_or(u32::MAX);
    sc != SC_FUNCTION
        && sc != SC_WORKGROUP
        && !(cfg!(test) && super::ptr_regs::private_form() && sc == SC_PRIVATE)
}

pub(super) fn resolve(alias: &mut [u32], mut id: u32) -> u32 {
    let start = id;
    while (id as usize) < alias.len() {
        let next = alias[id as usize];
        if next == 0 || next == id {
            break;
        }
        id = next;
    }
    let mut cur = start;
    while cur != id && (cur as usize) < alias.len() {
        let next = alias[cur as usize];
        alias[cur as usize] = id;
        if next == 0 || next == cur {
            break;
        }
        cur = next;
    }
    id
}

pub(super) fn is_pure_op(meta: &Meta, op: u32, ops: &[u32]) -> bool {
    if op == OP_LOAD && ops.len() >= 3 {
        if ops.get(3).is_some_and(|&m| m & memory_access::VOLATILE != 0) {
            return false;
        }
        let ptr_ty = meta.res_type.get(ops[2] as usize).copied().unwrap_or(0) as usize;
        let sc = meta.ptr_storage.get(ptr_ty).copied().unwrap_or(u32::MAX);
        return sc == SC_FUNCTION || sc == SC_INPUT;
    }
    if op == OP_EXT_INST && ops.len() >= 4 {
        return meta.glsl_sets.contains(&ops[2]) && ops[3] != 35 && ops[3] != 51;
    }
    op == Op::AccessChain as u32
        || op == Op::InBoundsAccessChain as u32
        || op == Op::UntypedAccessChainKHR as u32
        || op == Op::VectorExtractDynamic as u32
        || op == Op::VectorInsertDynamic as u32
        || op == Op::VectorShuffle as u32
        || op == Op::CompositeConstruct as u32
        || op == Op::CompositeExtract as u32
        || op == Op::CompositeInsert as u32
        || op == Op::CopyObject as u32
        || op == Op::Transpose as u32
        || op == Op::ArrayLength as u32
        || op == OP_PHI
        || op == Op::GroupNonUniformShuffle as u32
        || op == Op::GroupNonUniformShuffleXor as u32
        || (Op::ConvertFToU as u32..=Op::BitCount as u32).contains(&op)
        || (Op::DPdx as u32..=Op::FwidthCoarse as u32).contains(&op)
}

/// Visits every operand ID read by `op` without heap allocation. Returns `false` for unknown
/// opcodes or `OpSwitch`.
#[inline]
pub(super) fn visit_inst_uses(op: u32, ops: &[u32], f: impl FnMut(u32)) -> bool {
    visit_uses(op as u16, ops, f)
}

/// Collects operand IDs read by `op` (kept for callers outside `reg_opt*`).
pub(super) fn inst_uses(op: u32, ops: &[u32]) -> Option<Vec<u32>> {
    let mut out = Vec::with_capacity(ops.len());
    visit_uses(op as u16, ops, |id| out.push(id)).then_some(out)
}

#[cfg(test)]
thread_local! {
    static KEEP_REGISTERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` with every function's locals counted as its result, whatever it writes: the passes that ask
/// [`fn_has_external_effect`] then keep the last store of each register and leave it a variable. A comparison of final
/// registers needs it: a store whose value was forwarded to its readers is dead at the exit, and without it the
/// variable still holds the register's value before that.
#[cfg(test)]
pub(super) fn keeping_registers<T>(f: impl FnOnce() -> T) -> T {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            KEEP_REGISTERS.set(self.0);
        }
    }
    let _back = Back(KEEP_REGISTERS.replace(true));
    // The builder's own pass drops such stores first, when the module is finished.
    victory_spirv::opt::with_function_variables_kept(f)
}

pub(super) fn fn_has_external_effect(
    meta: &Meta,
    words: &[u32],
    spans: &[Span],
    funcs: &[(usize, usize)],
    is_fn_var: &[bool],
) -> Vec<bool> {
    #[cfg(test)]
    if KEEP_REGISTERS.get() {
        return vec![false; meta.bound];
    }
    let mut has_write = vec![false; meta.bound];
    let mut has_ret = vec![false; meta.bound];
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for &(fs, fe) in funcs {
        let fid = words[spans[fs].start + 2] as usize;
        if fid >= meta.bound {
            continue;
        }
        for sp in &spans[fs + 1..fe] {
            let ops = &words[sp.start + 1..sp.start + sp.words];
            match sp.op {
                OP_RETURN_VALUE => has_ret[fid] = true,
                OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_ATOMIC_STORE if !ops.is_empty() => {
                    if is_external_ptr(meta, is_fn_var, ops[0]) {
                        has_write[fid] = true;
                    }
                }
                OP_ATOMIC_EXCHANGE | OP_ATOMIC_CMP_XCHG | OP_ATOMIC_IINC..=OP_ATOMIC_XOR
                    if ops.len() >= 3 =>
                {
                    if is_external_ptr(meta, is_fn_var, ops[2]) {
                        has_write[fid] = true;
                    }
                }
                OP_IMAGE_WRITE
                | OP_EMIT_VERTEX
                | OP_END_PRIMITIVE
                | OP_SET_MESH_OUTPUTS
                | OP_KILL
                | OP_BEGIN_INTERLOCK
                | OP_END_INTERLOCK => has_write[fid] = true,
                OP_FUNCTION_CALL if ops.len() >= 3 && (ops[2] as usize) < meta.bound => {
                    edges.push((fid, ops[2] as usize));
                }
                _ => {}
            }
        }
    }
    let mut chg = true;
    while chg {
        chg = false;
        for &(caller, callee) in &edges {
            if has_write[callee] && !has_write[caller] {
                has_write[caller] = true;
                chg = true;
            }
        }
    }
    (0..meta.bound).map(|id| has_write[id] || has_ret[id]).collect()
}
