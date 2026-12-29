//! Late strict-O(N) dominator-tree GVN/CSE for pure SPIR-V instructions
//! (`VICTORY_LATE_GVN`, default on, `=0` off).
//!
//! Runs after `private_promote`, `mem2reg_late`, `sampler_hoist`, and `const_fold_late`, collapsing
//! identical dominating pure instructions (e.g. duplicate `count > 2` guard checks unlocked by
//! `private_promote`, duplicate `OpBitcast` / `OpCompositeExtract` / `OpExtInst` / `OpSelect` /
//! `OpFOrd*` / integer arithmetic across dominators).
//!
//! Semantics guarantees:
//! - Commutative operand sorting is applied **only** to bit-exact integer, bitwise, logical, and
//!   equality opcodes. Float operands are never reordered (preserving NaN payloads and `-0.0`).
//! - Decorations are matched exactly (`NoContraction` never merges with non-`NoContraction`;
//!   result IDs with any other decoration are never merged).
//! - Uses `cfg_dom::Intervals` (strict O(N) memory/time, no O(N²) bitsets) and an iterative DFS
//!   over the dominator tree with a scoped undo stack.

use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, OP_BITCAST, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_EXTRACT, OP_COPY_OBJECT,
    OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FNEGATE,
    OP_FORD_LT, OP_FUNCTION, OP_ISUB, OP_LABEL, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT,
    OP_SWITCH, OP_UGT_EQ, OP_ULE, OP_ULT, def_id, find_functions, is_id_annotation, ops_of,
    rewrite_values, to_bytes, to_words,
};

const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_UMUL_EXTENDED: u32 = Op::UMulExtended as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_NOT: u32 = Op::Not as u32;
const OP_SNEGATE: u32 = Op::SNegate as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_BFE_S: u32 = Op::BitFieldSExtract as u32;
const OP_BFI: u32 = Op::BitFieldInsert as u32;
const OP_BIT_COUNT: u32 = Op::BitCount as u32;
const OP_BIT_REVERSE: u32 = Op::BitReverse as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_SCONVERT: u32 = Op::SConvert as u32;
const OP_FCONVERT: u32 = Op::FConvert as u32;
const OP_CONVERT_U_TO_F: u32 = Op::ConvertUToF as u32;
const OP_CONVERT_S_TO_F: u32 = Op::ConvertSToF as u32;
const OP_CONVERT_F_TO_U: u32 = Op::ConvertFToU as u32;
const OP_CONVERT_F_TO_S: u32 = Op::ConvertFToS as u32;
const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_CONVERT_PTR_TO_U: u32 = Op::ConvertPtrToU as u32;
const OP_COMPOSITE_INSERT: u32 = Op::CompositeInsert as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_VECTOR_SHUFFLE: u32 = Op::VectorShuffle as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_LOGICAL_EQ: u32 = Op::LogicalEqual as u32;
const OP_LOGICAL_NE: u32 = Op::LogicalNotEqual as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
const OP_FADD: u32 = Op::FAdd as u32;
const OP_FSUB: u32 = Op::FSub as u32;
const OP_FMUL: u32 = Op::FMul as u32;
const OP_FDIV: u32 = Op::FDiv as u32;
const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
const OP_FORD_NE: u32 = Op::FOrdNotEqual as u32;
const OP_FORD_LE: u32 = Op::FOrdLessThanEqual as u32;
const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const OP_FORD_GE: u32 = Op::FOrdGreaterThanEqual as u32;
const OP_FUNORD_EQ: u32 = Op::FUnordEqual as u32;
const OP_FUNORD_NE: u32 = Op::FUnordNotEqual as u32;
const OP_FUNORD_LT: u32 = Op::FUnordLessThan as u32;
const OP_FUNORD_LE: u32 = Op::FUnordLessThanEqual as u32;
const OP_FUNORD_GT: u32 = Op::FUnordGreaterThan as u32;
const OP_FUNORD_GE: u32 = Op::FUnordGreaterThanEqual as u32;
const OP_IS_NAN: u32 = Op::IsNan as u32;
const OP_IS_INF: u32 = Op::IsInf as u32;
const OP_NO_CONTRACTION: u32 = victory_spirv::enums::Decoration::NoContraction as u32;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;

/// Whether `VICTORY_LATE_GVN` is on (default on; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_LATE_GVN")
}

/// Applies [`run`] in place when enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
}

#[inline]
fn is_pure_glsl(ext_op: u32) -> bool {
    matches!(
        ext_op,
        1..=5 | 8..=15 | 27..=31 | 37..=46 | 56..=65 | 73..=75 | 79..=81
    )
    // Covers Round(1), RoundEven(2), Trunc(3), FAbs(4), SAbs(5), Floor(8), Ceil(9),
    // Fract(10), Radians..Cos(11..15), Exp2(29), Log2(30), Sqrt(31), InverseSqrt(32),
    // FMin(37), UMin(38), SMin(39), FMax(40), UMax(41), SMax(42), FClamp(43), UClamp(44),
    // SClamp(45), Mix(46), Pack*/Unpack*(56..65), FindILsb(73), FindSMsb(74), FindUMsb(75),
    // NMin(79), NMax(80), NClamp(81), plus Fma(50) below.
    || matches!(ext_op, 32 | 50)
}

#[inline]
pub(super) fn is_cse_eligible(op: u32, operands: &[u32], glsl_id: u32) -> bool {
    is_cse_eligible_mode(op, operands, glsl_id, false)
}

#[inline]
fn is_cse_eligible_mode(op: u32, operands: &[u32], glsl_id: u32, extended: bool) -> bool {
    if op == OP_EXT_INST {
        return glsl_id != 0
            && operands.len() >= 2
            && operands[0] == glsl_id
            && is_pure_glsl(operands[1]);
    }
    if op == OP_UMUL_EXTENDED {
        return extended || super::resolve_hoist::enabled();
    }
    if extended && matches!(op, 65 | 66) {
        // `OpAccessChain` (65) / `OpInBoundsAccessChain` (66): pure pointer math.
        return true;
    }
    matches!(
        op,
        OP_IADD
            | OP_ISUB
            | OP_IMUL
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_NOT
            | OP_SNEGATE
            | OP_SHL
            | OP_SHR_L
            | OP_SHR_A
            | OP_BFE_U
            | OP_BFE_S
            | OP_BFI
            | OP_BIT_COUNT
            | OP_BIT_REVERSE
            | OP_BITCAST
            | OP_COPY_OBJECT
            | OP_UCONVERT
            | OP_SCONVERT
            | OP_FCONVERT
            | OP_CONVERT_U_TO_F
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_U_TO_PTR
            | OP_CONVERT_PTR_TO_U
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_COMPOSITE_CONSTRUCT
            | OP_VECTOR_SHUFFLE
            | OP_SELECT
            | OP_LOGICAL_NOT
            | OP_LOGICAL_AND
            | OP_LOGICAL_OR
            | OP_LOGICAL_EQ
            | OP_LOGICAL_NE
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_ULT
            | OP_ULE
            | OP_UGT
            | OP_UGT_EQ
            | OP_SLT
            | OP_SLE
            | OP_SGT
            | OP_SGE
            | OP_FADD
            | OP_FSUB
            | OP_FMUL
            | OP_FDIV
            | OP_FNEGATE
            | OP_FORD_EQ
            | OP_FORD_NE
            | OP_FORD_LT
            | OP_FORD_LE
            | OP_FORD_GT
            | OP_FORD_GE
            | OP_FUNORD_EQ
            | OP_FUNORD_NE
            | OP_FUNORD_LT
            | OP_FUNORD_LE
            | OP_FUNORD_GT
            | OP_FUNORD_GE
            | OP_IS_NAN
            | OP_IS_INF
    )
}

#[inline]
pub(super) fn is_commutative_exact(op: u32) -> bool {
    is_commutative_exact_mode(op, false)
}

#[inline]
fn is_commutative_exact_mode(op: u32, extended: bool) -> bool {
    if op == OP_UMUL_EXTENDED {
        return extended || super::resolve_hoist::enabled();
    }
    matches!(
        op,
        OP_IADD
            | OP_IMUL
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_LOGICAL_AND
            | OP_LOGICAL_OR
            | OP_LOGICAL_EQ
            | OP_LOGICAL_NE
            | OP_IEQUAL
            | OP_INOT_EQUAL
    )
}

#[inline]
pub(super) fn is_literal_tail(op: u32, pos: usize) -> bool {
    matches!(
        (op, pos),
        (OP_EXT_INST, 1)
            | (OP_COMPOSITE_EXTRACT, 1..)
            | (OP_COMPOSITE_INSERT, 2..)
            | (OP_VECTOR_SHUFFLE, 2..)
    )
}

#[path = "late_gvn_tbl.rs"]
mod tbl;
pub(super) use tbl::{ExprTable, expr_hash};

/// Runs strict-O(N) dominator-tree GVN/CSE followed by pure DCE.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_impl(bytes, false)
}

/// Extended variant used by `compute_slim`: unconditionally enables `OpUMulExtended`,
/// `OpAccessChain`, and `OpInBoundsAccessChain` CSE.
pub(super) fn run_extended(bytes: &[u8]) -> Option<Vec<u8>> {
    run_impl(bytes, true)
}

fn run_impl(bytes: &[u8], extended: bool) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let bound = (w[3] as usize).max(1) + 1;

    let mut glsl_id = 0u32;
    let mut dec_state = vec![0u8; bound]; // 0=none, 1=NoContraction only, 2=other
    let mut has_group_dec = false;
    for &inst in &insts {
        let o = ops_of(&w, inst);
        match inst.op {
            OP_FUNCTION => break,
            OP_EXT_INST_IMPORT if o.len() >= 2 => {
                // "GLSL.std.450"
                let s = &o[1..];
                if s.len() >= 4
                    && s[0] == u32::from_le_bytes(*b"GLSL")
                    && s[1] == u32::from_le_bytes(*b".std")
                    && s[2] == u32::from_le_bytes(*b".450")
                    && s[3] == 0
                {
                    glsl_id = o[0];
                }
            }
            OP_DECORATE if o.len() >= 2 => {
                let id = o[0] as usize;
                if id < bound {
                    let s = &mut dec_state[id];
                    *s = if o[1] == OP_NO_CONTRACTION && *s <= 1 { 1 } else { 2 };
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                let id = o[0] as usize;
                if id < bound {
                    dec_state[id] = 2;
                }
            }
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => has_group_dec = true,
            _ => {}
        }
    }
    if has_group_dec {
        return None;
    }

    let mut dead = vec![false; insts.len()];
    let mut alias = vec![0u32; bound];
    let mut any_change = false;
    let mut table = ExprTable::with_capacity(insts.len() / 2);
    let mut stack: Vec<(usize, Option<(usize, usize)>)> = Vec::new();
    let mut lbl_to_bi = vec![u32::MAX; bound];

    for &(fs, fe) in &fns {
        let Some((blocks, children)) = build_dom_children_with_lut(&w, &insts, fs, fe, &mut lbl_to_bi) else {
            continue;
        };
        stack.clear();
        stack.push((0, None));

        let mut fn_changed = false;
        while let Some((bi, exit_mark)) = stack.pop() {
            if let Some(mark) = exit_mark {
                table.pop_to(mark);
                continue;
            }
            let mark = table.mark();
            let (_, bs, be) = blocks[bi];
            for (idx, &inst) in insts[bs..be].iter().enumerate() {
                let o = ops_of(&w, inst);
                if o.len() < 2 || !is_cse_eligible_mode(inst.op, &o[2..], glsl_id, extended) {
                    continue;
                }
                let (ty, res) = (o[0], o[1]);
                let res_u = res as usize;
                if res_u >= bound {
                    continue;
                }
                let dec = dec_state[res_u];
                if dec >= 2 {
                    continue;
                }
                let args_off = table.args_pool.len();
                for (p, &a) in o[2..].iter().enumerate() {
                    let ra = if is_literal_tail(inst.op, p) { a } else { resolve_alias(&alias, a) };
                    table.args_pool.push(ra);
                }
                let args_len = o.len() - 2;
                if is_commutative_exact_mode(inst.op, extended)
                    && args_len == 2
                    && table.args_pool[args_off] > table.args_pool[args_off + 1]
                {
                    table.args_pool.swap(args_off, args_off + 1);
                }
                let hash = expr_hash(inst.op, ty, dec, &table.args_pool[args_off..args_off + args_len]);
                if let Some(prev) = table.find_pooled(hash, inst.op, ty, dec, args_off, args_len) {
                    table.args_pool.truncate(args_off);
                    alias[res_u] = prev;
                    dead[bs + idx] = true;
                    fn_changed = true;
                    any_change = true;
                } else {
                    table.insert_pooled(hash, inst.op, ty, dec, args_off, args_len, res);
                }
            }
            stack.push((bi, Some(mark)));
            for &c in children[bi].iter().rev() {
                stack.push((c, None));
            }
        }
        table.pop_to((0, 0));

        if fn_changed {
            for idx in fs..=fe {
                if dead[idx] {
                    continue;
                }
                let inst = insts[idx];
                let ops = &mut w[inst.at + 1..inst.at + inst.len];
                rewrite_values(inst.op, ops, |id| resolve_alias(&alias, id));
            }
        }
    }

    if !any_change {
        return None;
    }

    let mut deleted_ids = vec![false; bound];
    for (idx, &inst) in insts.iter().enumerate() {
        if dead[idx]
            && let Some(id) = def_id(&w, inst)
            && (id as usize) < bound
        {
            deleted_ids[id as usize] = true;
        }
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (idx, &inst) in insts.iter().enumerate() {
        if dead[idx] {
            continue;
        }
        if is_id_annotation(inst.op)
            && let Some(&tgt) = ops_of(&w, inst).first()
            && (tgt as usize) < bound
            && deleted_ids[tgt as usize]
        {
            continue;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
    }
    let mut result = to_bytes(&out);
    if super::guard_coalesce::enabled()
        && let Some(dced) = super::guard_coalesce::pure_dce(&result)
    {
        result = dced;
    }
    Some(result)
}

#[inline]
fn resolve_alias(alias: &[u32], mut id: u32) -> u32 {
    while (id as usize) < alias.len() {
        let next = alias[id as usize];
        if next == 0 || next == id {
            break;
        }
        id = next;
    }
    id
}

/// Builds `(blocks, dom_children)` in strict O(N) time and memory (no O(N²) bitsets).
#[allow(clippy::type_complexity)] pub(super) fn build_dom_children(
    w: &[u32],
    insts: &[Inst],
    start: usize,
    end: usize,
) -> Option<(Vec<(u32, usize, usize)>, Vec<Vec<usize>>)> {
    let bound = (w[3] as usize).max(1) + 1;
    let mut lbl_to_bi = vec![u32::MAX; bound];
    build_dom_children_with_lut(w, insts, start, end, &mut lbl_to_bi)
}

#[allow(clippy::type_complexity)]
fn build_dom_children_with_lut(
    w: &[u32],
    insts: &[Inst],
    start: usize,
    end: usize,
    lbl_to_bi: &mut [u32],
) -> Option<(Vec<(u32, usize, usize)>, Vec<Vec<usize>>)> {
    let mut blocks = Vec::new();
    let mut bi = start;
    while bi < end {
        if insts[bi].op == OP_LABEL {
            let lbl = ops_of(w, insts[bi])[0];
            let mut bj = bi + 1;
            while bj < end && insts[bj].op != OP_LABEL {
                bj += 1;
            }
            if (lbl as usize) < lbl_to_bi.len() {
                lbl_to_bi[lbl as usize] = blocks.len() as u32;
            }
            blocks.push((lbl, bi, bj));
            bi = bj;
        } else {
            bi += 1;
        }
    }
    if blocks.is_empty() {
        return None;
    }
    let n = blocks.len();
    let mut preds = vec![Vec::new(); n];
    let mut succ_cnt = vec![0u32; n];
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(n * 2);
    for (k, &(_, bs, be)) in blocks.iter().enumerate() {
        if be <= bs {
            continue;
        }
        let term = insts[be - 1];
        let o = ops_of(w, term);
        let mut add = |to: u32| {
            let tu = to as usize;
            if tu < lbl_to_bi.len() {
                let t = lbl_to_bi[tu];
                if t != u32::MAX {
                    succ_cnt[k] += 1;
                    edges.push((k as u32, t));
                    preds[t as usize].push(k);
                }
            }
        };
        match term.op {
            OP_BRANCH if !o.is_empty() => add(o[0]),
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                add(o[1]);
                add(o[2]);
            }
            OP_SWITCH if o.len() >= 2 => {
                add(o[1]);
                for pair in o[2..].as_chunks::<2>().0.iter() {
                    add(pair[1]);
                }
            }
            _ => {}
        }
    }
    for &(lbl, _, _) in &blocks {
        if (lbl as usize) < lbl_to_bi.len() {
            lbl_to_bi[lbl as usize] = u32::MAX;
        }
    }
    let mut succ_off = vec![0u32; n + 1];
    for i in 0..n { succ_off[i + 1] = succ_off[i] + succ_cnt[i]; }
    let mut succ_cur = succ_off[..n].to_vec();
    let mut succ_dst = vec![0u32; edges.len()];
    for &(u, v) in &edges {
        let p = succ_cur[u as usize] as usize;
        succ_cur[u as usize] += 1;
        succ_dst[p] = v;
    }
    let mut reachable = vec![false; n];
    let mut q = Vec::with_capacity(n);
    reachable[0] = true;
    q.push(0usize);
    let mut head = 0usize;
    while head < q.len() {
        let u = q[head];
        head += 1;
        for &v in &succ_dst[succ_off[u] as usize..succ_off[u + 1] as usize] {
            if !reachable[v as usize] {
                reachable[v as usize] = true;
                q.push(v as usize);
            }
        }
    }
    let (_, children, _) = super::cfg_dom::Intervals::build(&reachable, &preds);
    Some((blocks, children))
}
