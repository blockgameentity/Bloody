//! Linear-time post-emit SPIR-V optimization pass.
//!
//! Invoked by [`crate::builder::Builder::finish`] right before final module
//! assembly. Operates directly on the raw word sections of [`Module`] without
//! per-instruction heap allocations:
//!
//! 1. **Pass 1 (Forwarding & Algebraic Simplification)**:
//!    - Intra-block store-to-load & redundant-load forwarding for non-escaped
//!      `Function`-storage variables, plus dead overwritten-store elimination.
//!    - `OpBitcast` identity, roundtrip (`Bitcast(T, Bitcast(U, x)) -> x`),
//!      chained bitcast shortening, and intra-block `OpBitcast` CSE.
//!    - `OpSelect` folding (`OpSelect %T %c %x %x -> %x`, constant-bool
//!      conditions) and `OpCopyObject` forwarding.
//!    - Full operand rewrite pass (including `OpPhi` back-edges).
//! 2. **Pass 2 (O(N) Worklist Dead-Code Elimination)**:
//!    - Deletes pure instructions with 0 remaining uses, including dead
//!      non-volatile `OpLoad` from `Function` or `Input` storage (such as dead
//!      `OpLoad %gl_SubgroupLocalInvocationId`), arithmetic, bitwise,
//!      conversions, `OpBitcast`, `OpSelect`, composites, `OpAccessChain`,
//!      `OpPhi`, and pure `GLSL.std.450` `OpExtInst` calls.
//! 3. **Pass 3 (Dead `Function` `OpVariable` Pruning)**:
//!    - Prunes non-escaped `Function` `OpVariable`s with 0 remaining loads (and
//!      their dead stores, cascading into DCE) plus any 0-use `Function`
//!      `OpVariable`s.
//! 4. **Cleanup**:
//!    - Compacts `Section::Function` and strips `OpName` / `OpDecorate` /
//!      `OpDecorateId` annotations targeting deleted IDs so `spirv-val` stays
//!      100% happy.

mod cse;
mod info;
mod liveness;
mod passes;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_liveness;

use crate::enums::{Decoration, StorageClass, memory_access};
use crate::module::{Module, Section};
use crate::ops::Op;
use crate::parse::read_string;

use info::{Inst, InstSoa, OpInfo, for_each_id_pos, op_info, op_kind_lut, visit_memory_access_ids};
use passes::{compute_fn_external_effects, pass_dce_and_prune, pass_forward_and_fold};

/// Module-level metadata extracted before optimizing `Section::Function`.
struct Meta {
    bound: usize,
    res_type: Vec<u32>,
    ptr_storage: Vec<u32>,
    int_width: Vec<u16>,
    bool_const: Vec<u8>,
    decorated: Vec<bool>,
    /// Decorated `NoContraction` only (not in `decorated`): two such values of one
    /// instruction still merge, never with an undecorated twin (the CSE key says which).
    exact: Vec<bool>,
    volatile_or_aliased: Vec<bool>,
    glsl_sets: Vec<u32>,
}

impl Meta {
    fn collect(module: &Module) -> Self {
        let bound = (module.bound().max(1) as usize) + 1;
        let mut meta = Meta {
            bound,
            res_type: vec![0; bound],
            ptr_storage: vec![u32::MAX; bound],
            int_width: vec![0; bound],
            bool_const: vec![0; bound],
            decorated: vec![false; bound],
            exact: vec![false; bound],
            volatile_or_aliased: vec![false; bound],
            glsl_sets: Vec::new(),
        };
        for (op, ops) in walk_section(module.section(Section::ExtInstImport)) {
            if op == Op::ExtInstImport as u32
                && ops.len() >= 2
                && read_string(&ops[1..]).as_deref() == Some("GLSL.std.450")
            {
                meta.glsl_sets.push(ops[0]);
            }
        }
        for (op, ops) in walk_section(module.section(Section::Annotation)) {
            if (op == Op::Decorate as u32 || op == Op::DecorateId as u32) && ops.len() >= 2 {
                let target = ops[0] as usize;
                if target < bound && op == Op::Decorate as u32 && ops.len() == 2 && ops[1] == Decoration::NoContraction as u32 {
                    meta.exact[target] = true;
                } else if target < bound {
                    meta.decorated[target] = true;
                    if op == Op::Decorate as u32
                        && (ops[1] == Decoration::Volatile as u32
                            || ops[1] == Decoration::Aliased as u32
                            || ops[1] == Decoration::Coherent as u32)
                    {
                        meta.volatile_or_aliased[target] = true;
                    }
                }
            }
        }
        for (op, ops) in walk_section(module.section(Section::Type)) {
            match op {
                x if x == Op::TypePointer as u32 && ops.len() >= 3 => {
                    if (ops[0] as usize) < bound {
                        meta.ptr_storage[ops[0] as usize] = ops[1];
                    }
                }
                x if x == Op::TypeUntypedPointerKHR as u32 && ops.len() >= 2 => {
                    if (ops[0] as usize) < bound {
                        meta.ptr_storage[ops[0] as usize] = ops[1];
                    }
                }
                x if x == Op::TypeInt as u32 && ops.len() >= 3 => {
                    if (ops[0] as usize) < bound {
                        meta.int_width[ops[0] as usize] = ops[1] as u16;
                    }
                }
                x if x == Op::ConstantFalse as u32 && ops.len() >= 2 => {
                    if (ops[1] as usize) < bound {
                        meta.res_type[ops[1] as usize] = ops[0];
                        meta.bool_const[ops[1] as usize] = 1;
                    }
                }
                x if x == Op::ConstantTrue as u32 && ops.len() >= 2 => {
                    if (ops[1] as usize) < bound {
                        meta.res_type[ops[1] as usize] = ops[0];
                        meta.bool_const[ops[1] as usize] = 2;
                    }
                }
                x if (x == Op::Constant as u32
                    || x == Op::ConstantComposite as u32
                    || x == Op::ConstantSampler as u32
                    || x == Op::ConstantNull as u32
                    || x == Op::SpecConstantTrue as u32
                    || x == Op::SpecConstantFalse as u32
                    || x == Op::SpecConstant as u32
                    || x == Op::SpecConstantComposite as u32
                    || x == Op::Undef as u32
                    || x == Op::Variable as u32
                    || x == Op::UntypedVariableKHR as u32)
                    && ops.len() >= 2
                    && (ops[1] as usize) < bound =>
                {
                    meta.res_type[ops[1] as usize] = ops[0];
                }
                _ => {}
            }
        }
        meta
    }

    #[inline]
    fn is_pure_inst(&self, inst: Inst, info: OpInfo, buf: &[u32]) -> bool {
        if info.pure {
            return true;
        }
        let ops = inst.ops(buf);
        if u32::from(inst.op) == Op::Load as u32 && ops.len() >= 3 {
            let volatile = ops.get(3).is_some_and(|&m| m & memory_access::VOLATILE != 0);
            if volatile {
                return false;
            }
            let ptr = ops[2] as usize;
            let ptr_ty = self.res_type.get(ptr).copied().unwrap_or(0) as usize;
            let sc = self.ptr_storage.get(ptr_ty).copied().unwrap_or(u32::MAX);
            return sc == StorageClass::Function as u32 || sc == StorageClass::Input as u32;
        }
        if u32::from(inst.op) == Op::ExtInst as u32 && ops.len() >= 4 {
            // GLSL.std.450 Modf (35) and Frexp (51) write through a pointer operand.
            return self.glsl_sets.contains(&ops[2]) && ops[3] != 35 && ops[3] != 51;
        }
        false
    }
}

/// Walks `(opcode, operand_slice)` over a raw section word buffer.
fn walk_section(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut at = 0usize;
    std::iter::from_fn(move || {
        let &head = words.get(at)?;
        let len = (head >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return None;
        }
        let op = head & 0xFFFF;
        let ops = &words[at + 1..at + len];
        at += len;
        Some((op, ops))
    })
}

thread_local! {
    static KEEP_FUNCTION_VARIABLES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with each function's `Function`-variable loads and stores kept intact, as a function
/// with no external write gets. A test that reads register variables back from the
/// interpreter needs them even when the module also stores to `Private` memory.
pub fn with_function_variables_kept<T>(f: impl FnOnce() -> T) -> T {
    let before = KEEP_FUNCTION_VARIABLES.replace(true);
    let out = f();
    KEEP_FUNCTION_VARIABLES.set(before);
    out
}

/// Optimizes `module` in place (copy/algebraic forwarding, local Function-var
/// forwarding, O(N) backward DCE, dead Function `OpVariable` pruning, and
/// annotation cleanup).
pub fn optimize(module: &mut Module) {
    if module.section(Section::Function).is_empty() {
        return;
    }
    let mut meta = Meta::collect(module);
    let Some((insts, infos)) = index_function_section(module.section(Section::Function)) else {
        return;
    };
    let inst_soa = InstSoa::from_insts(&insts);
    let (is_fn_var, simple_var) = classify_fn_vars(
        &mut meta,
        &insts,
        &infos,
        inst_soa.as_ref(),
        module.section(Section::Function),
    );
    let mut fn_external =
        compute_fn_external_effects(&meta, &insts, module.section(Section::Function), &is_fn_var);
    if KEEP_FUNCTION_VARIABLES.get() {
        fn_external.iter_mut().for_each(|e| *e = false);
    }

    let func_buf = module.section_mut(Section::Function);
    let mut dead = vec![false; insts.len()];

    pass_forward_and_fold(
        &meta,
        &insts,
        &infos,
        inst_soa.as_ref(),
        &simple_var,
        &fn_external,
        func_buf,
        &mut dead,
    );
    pass_dce_and_prune(
        &meta,
        &insts,
        &infos,
        &is_fn_var,
        &simple_var,
        &fn_external,
        func_buf,
        &mut dead,
    );

    let mut deleted_id = vec![0u8; meta.bound];
    let mut any_dead = false;
    let mut kept_words = 0usize;
    let mut soa: Option<(Vec<u32>, Vec<u32>)> = None;
    let mut marked_blood = false;
    if insts.len() >= 256 && victory_blood::spirv_opt_v10::enabled() {
        let mut inst_off = Vec::with_capacity(insts.len());
        let mut inst_head = Vec::with_capacity(insts.len());
        let mut all_in_lut = true;
        for &inst in &insts {
            all_in_lut &= (inst.op as usize) < OP_HAS_RES_LEN;
            inst_off.push(inst.offset);
            inst_head.push((u32::from(inst.words) << 16) | u32::from(inst.op));
        }
        // SAFETY: `bool` has size 1, align 1, and only bit patterns 0/1; `infos` shares the same length.
        let dead_u8 = unsafe { std::slice::from_raw_parts(dead.as_ptr().cast::<u8>(), dead.len()) };
        let op_has_res = op_has_res_lut();
        let mut out_meta = [0u32; 3];
        if all_in_lut
            && victory_blood::spirv_opt_v10::mark_deleted_and_count(
                func_buf, &inst_off, &inst_head, op_has_res, dead_u8, &mut deleted_id, &mut out_meta,
            )
        {
            any_dead = out_meta[0] != 0;
            kept_words = out_meta[1] as usize;
            soa = Some((inst_off, inst_head));
            marked_blood = true;
        }
    }
    if !marked_blood {
        for (i, (&inst, &info)) in insts.iter().zip(&infos).enumerate() {
            if dead[i] {
                any_dead = true;
                let ops = inst.ops(func_buf);
                if info.has_res_ty_and_id && ops.len() >= 2 && (ops[1] as usize) < meta.bound {
                    deleted_id[ops[1] as usize] = 1;
                }
            } else {
                kept_words += inst.words as usize;
            }
        }
    }
    if !any_dead {
        return;
    }

    let compacted_blood = if let Some((ref inst_off, ref inst_head)) = soa {
        // SAFETY: `bool` has size 1, align 1, and only bit patterns 0/1.
        let dead_u8 = unsafe { std::slice::from_raw_parts(dead.as_ptr().cast::<u8>(), dead.len()) };
        let mut compacted = vec![0u32; kept_words];
        if victory_blood::spirv_opt_v10::compact_live_words(
            func_buf, inst_off, inst_head, dead_u8, &mut compacted,
        ) == Some(kept_words)
        {
            Some(compacted)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(compacted) = compacted_blood {
        *func_buf = compacted;
    } else {
        let mut compacted = Vec::with_capacity(kept_words);
        for (i, &inst) in insts.iter().enumerate() {
            if !dead[i] {
                let start = inst.offset as usize;
                compacted.extend_from_slice(&func_buf[start..start + inst.words as usize]);
            }
        }
        *func_buf = compacted;
    }

    filter_section_ids(module.section_mut(Section::Debug), &deleted_id, Op::Name as u32, Op::Name as u32);
    filter_section_ids(
        module.section_mut(Section::Annotation),
        &deleted_id,
        Op::Decorate as u32,
        Op::DecorateId as u32,
    );
}

const OP_HAS_RES_LEN: usize = 6144;

fn op_has_res_lut() -> &'static [u8; OP_HAS_RES_LEN] {
    static LUT: std::sync::LazyLock<Box<[u8; OP_HAS_RES_LEN]>> = std::sync::LazyLock::new(|| {
        let mut t = Box::new([0u8; OP_HAS_RES_LEN]);
        for (op, slot) in t.iter_mut().enumerate() {
            if let Some(info) = op_info(op as u16) {
                *slot = u8::from(info.has_res_ty_and_id);
            }
        }
        t
    });
    &LUT
}

fn index_function_section(func_words: &[u32]) -> Option<(Vec<Inst>, Vec<OpInfo>)> {
    let mut insts = Vec::with_capacity(func_words.len() / 4);
    let mut infos = Vec::with_capacity(func_words.len() / 4);
    let mut at = 0usize;
    while at < func_words.len() {
        let head = func_words[at];
        let words = (head >> 16) as usize;
        if words == 0 || at + words > func_words.len() {
            return None;
        }
        let op = (head & 0xFFFF) as u16;
        let info = op_info(op)?;
        insts.push(Inst {
            offset: at as u32,
            words: words as u16,
            op,
        });
        infos.push(info);
        at += words;
    }
    Some((insts, infos))
}

fn classify_fn_vars(
    meta: &mut Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    soa: Option<&InstSoa>,
    func_words: &[u32],
) -> (Vec<bool>, Vec<bool>) {
    let mut is_fn_var = vec![false; meta.bound];
    for (&inst, &info) in insts.iter().zip(infos) {
        let ops = inst.ops(func_words);
        if info.has_res_ty_and_id && ops.len() >= 2 && (ops[1] as usize) < meta.bound {
            meta.res_type[ops[1] as usize] = ops[0];
            if u32::from(inst.op) == Op::Variable as u32
                && ops.get(2) == Some(&(StorageClass::Function as u32))
            {
                is_fn_var[ops[1] as usize] = true;
            }
        }
    }
    let mut simple_var = is_fn_var.clone();
    for (id, simple) in simple_var.iter_mut().enumerate() {
        if *simple && meta.volatile_or_aliased[id] {
            *simple = false;
        }
    }
    let marked_blood = if let Some(s) = soa {
        // SAFETY: `bool` has size 1, align 1, and only bit patterns 0/1.
        let sv_u8 = unsafe {
            std::slice::from_raw_parts_mut(simple_var.as_mut_ptr().cast::<u8>(), simple_var.len())
        };
        let mut special = vec![0u32; (insts.len() / 16).max(64)];
        if let Some(n_sp) = victory_blood::spirv_opt_v12::mark_simple_vars(
            func_words, &s.off, &s.words, &s.op, op_kind_lut(), sv_u8, &mut special,
        ) {
            for &idx in &special[..n_sp] {
                mark_one_simple_var(meta, insts[idx as usize], infos[idx as usize], func_words, &mut simple_var);
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    if !marked_blood {
        for (&inst, &info) in insts.iter().zip(infos) {
            mark_one_simple_var(meta, inst, info, func_words, &mut simple_var);
        }
    }
    (is_fn_var, simple_var)
}

#[inline]
fn mark_one_simple_var(
    meta: &Meta,
    inst: Inst,
    info: OpInfo,
    func_words: &[u32],
    simple_var: &mut [bool],
) {
    let ops = inst.ops(func_words);
    let op = u32::from(inst.op);
    if op == Op::Load as u32 && ops.len() >= 3 {
        let volatile = ops.get(3).is_some_and(|&m| m & memory_access::VOLATILE != 0);
        if volatile && (ops[2] as usize) < meta.bound {
            simple_var[ops[2] as usize] = false;
        }
        visit_memory_access_ids(ops, 3, &mut |idx| {
            if (ops[idx] as usize) < meta.bound {
                simple_var[ops[idx] as usize] = false;
            }
        });
    } else if op == Op::Store as u32 && ops.len() >= 2 {
        let volatile = ops.get(2).is_some_and(|&m| m & memory_access::VOLATILE != 0);
        if volatile && (ops[0] as usize) < meta.bound {
            simple_var[ops[0] as usize] = false;
        }
        if (ops[1] as usize) < meta.bound {
            simple_var[ops[1] as usize] = false;
        }
        visit_memory_access_ids(ops, 2, &mut |idx| {
            if (ops[idx] as usize) < meta.bound {
                simple_var[ops[idx] as usize] = false;
            }
        });
    } else {
        for_each_id_pos(info, ops, &meta.res_type, &meta.int_width, |idx| {
            if (ops[idx] as usize) < meta.bound {
                simple_var[ops[idx] as usize] = false;
            }
        });
    }
}

/// Visits every id an instruction *uses* (result type, result id, and literal words excluded).
/// Returns `false` when the opcode is unknown or is `OpSwitch` (whose literal width requires type
/// tables), in which case no callback invocations occur.
pub fn visit_uses(op: u16, ops: &[u32], mut visit: impl FnMut(u32)) -> bool {
    let Some(info) = op_info(op) else { return false };
    if matches!(info.operands, info::OperandKind::Switch) {
        return false;
    }
    info::for_each_id_pos(info, ops, &[], &[], |idx| visit(ops[idx]));
    true
}

/// For a pass outside the optimizer that copies a function body (the emitter's loop inliner):
/// applies `rewrite` to every id the instruction *uses* (result type and result id excluded;
/// literal words untouched). `false` when the opcode is unknown here or is an `OpSwitch`
/// (whose literal width needs the type tables): nothing was rewritten and the caller must
/// not copy the body.
pub fn rewrite_uses(op: u16, ops: &mut [u32], rewrite: impl FnMut(u32) -> u32) -> bool {
    let Some(info) = op_info(op) else { return false };
    if matches!(info.operands, info::OperandKind::Switch) {
        return false;
    }
    info::rewrite_id_operands(info, ops, &[], &[], rewrite);
    true
}

/// Which operand an instruction of a function body defines a result id at: `Some(Some(i))`
/// (`OpLabel`: 0; value instructions: 1, after the result type), `Some(None)` for one that
/// defines none, `None` for an opcode this module does not know.
pub fn defined_id_index(op: u16) -> Option<Option<usize>> {
    if u32::from(op) == Op::Label as u32 {
        return Some(Some(0));
    }
    op_info(op).map(|i| i.has_res_ty_and_id.then_some(1))
}

fn filter_section_ids(section: &mut Vec<u32>, deleted_id: &[u8], op_a: u32, op_b: u32) {
    if section.is_empty() {
        return;
    }
    if section.len() >= 128 && victory_blood::spirv_opt_v12::enabled() {
        let mut out = vec![0u32; section.len()];
        match victory_blood::spirv_opt_v12::filter_section_ids(
            section, deleted_id, op_a, op_b, &mut out,
        ) {
            victory_blood::spirv_opt_v12::FilterOutcome::Unchanged => return,
            victory_blood::spirv_opt_v12::FilterOutcome::Compacted(n) => {
                out.truncate(n);
                *section = out;
                return;
            }
            victory_blood::spirv_opt_v12::FilterOutcome::Invalid => {}
        }
    }
    filter_section(section, |op, ops| {
        !((op == op_a || op == op_b)
            && !ops.is_empty()
            && deleted_id.get(ops[0] as usize).copied().unwrap_or(0) != 0)
    });
}

fn filter_section(section: &mut Vec<u32>, keep: impl Fn(u32, &[u32]) -> bool) {
    if section.is_empty() {
        return;
    }
    let mut out: Vec<u32> = Vec::new();
    let mut changed = false;
    let mut at = 0usize;
    while at < section.len() {
        let head = section[at];
        let len = (head >> 16) as usize;
        if len == 0 || at + len > section.len() {
            return;
        }
        let op = head & 0xFFFF;
        if keep(op, &section[at + 1..at + len]) {
            if changed {
                out.extend_from_slice(&section[at..at + len]);
            }
        } else if !changed {
            changed = true;
            out = Vec::with_capacity(section.len() - len);
            out.extend_from_slice(&section[..at]);
        }
        at += len;
    }
    if changed {
        *section = out;
    }
}
