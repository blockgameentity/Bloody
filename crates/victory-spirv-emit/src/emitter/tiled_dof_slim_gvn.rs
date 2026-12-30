//! O(N) scoped dominator-tree GVN (with same-block fallback) for
//! [`super::tiled_dof_slim`].
//!
//! Safety invariants:
//! - Only pure, side-effect-free instructions are value-numbered.
//! - Commutative normalization is restricted strictly to exact integer/boolean
//!   operations (never reorders floating-point operands so NaN payloads remain
//!   bit-exact).
//! - When an eliminated duplicate carried `NoContraction`, the decoration is
//!   transferred onto the surviving dominating instruction in `m.no_contraction`.

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    ModIr, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_BITWISE_XOR, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_F_TO_S,
    OP_CONVERT_F_TO_U, OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F, OP_CONVERT_UTOPTR, OP_EXT_INST,
    OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE, OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE,
    OP_FORD_LT, OP_FORD_NE, OP_FSUB, OP_IADD, OP_IEQUAL, OP_IMUL, OP_IN_BOUNDS_AC,
    OP_INOT_EQUAL, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_NOT, OP_SCONVERT,
    OP_SELECT, OP_SHL, OP_SHR_A, OP_SHR_L, OP_UCONVERT, OP_UGREATER_EQUAL, OP_UGREATER_THAN,
    OP_ULESS_EQUAL, OP_ULESS_THAN, apply_replacements, build_cfg, inst_op, is_pure_glsl_ext,
    resolve_alias,
};

#[derive(Clone, Hash, PartialEq, Eq)]
struct ExprKey {
    op: u32,
    ty: u32,
    ops: Vec<u32>,
}

fn is_comm_int_bool(op: u32) -> bool {
    matches!(
        op,
        OP_IADD
            | OP_IMUL
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_LOGICAL_AND
            | OP_LOGICAL_OR
    )
}

fn is_gvn_eligible(op: u32, iw: &[u32], glsl_id: u32) -> bool {
    if iw.len() < 4 {
        return false;
    }
    if op == OP_EXT_INST {
        return iw.len() >= 5 && iw[3] == glsl_id && is_pure_glsl_ext(iw[4]);
    }
    matches!(
        op,
        OP_IADD
            | OP_ISUB
            | OP_IMUL
            | OP_FADD
            | OP_FSUB
            | OP_FMUL
            | OP_FDIV
            | OP_FNEGATE
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_NOT
            | OP_SHL
            | OP_SHR_L
            | OP_SHR_A
            | OP_BITFIELD_U_EXTRACT
            | OP_LOGICAL_AND
            | OP_LOGICAL_OR
            | OP_LOGICAL_NOT
            | OP_SELECT
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_ULESS_THAN
            | OP_ULESS_EQUAL
            | OP_UGREATER_THAN
            | OP_UGREATER_EQUAL
            | OP_FORD_EQ
            | OP_FORD_NE
            | OP_FORD_LT
            | OP_FORD_LE
            | OP_FORD_GT
            | OP_FORD_GE
            | OP_BITCAST
            | OP_UCONVERT
            | OP_SCONVERT
            | OP_CONVERT_UTOPTR
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_U_TO_F
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_CONSTRUCT
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_AC
    )
}

fn make_key(iw: &[u32], repl: &HashMap<u32, u32>) -> ExprKey {
    let op = inst_op(iw);
    let ty = iw[1];
    let mut ops: Vec<u32> = iw[3..]
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            // Skip literal indices (ExtInst import/opcode, CompositeExtract indices).
            if (op == OP_EXT_INST && k <= 1) || (op == OP_COMPOSITE_EXTRACT && k >= 1) {
                v
            } else {
                resolve_alias(repl, v)
            }
        })
        .collect();
    if is_comm_int_bool(op) && ops.len() == 2 && ops[0] > ops[1] {
        ops.swap(0, 1);
    }
    ExprKey { op, ty, ops }
}

pub(super) fn run(m: &mut ModIr, local_only: bool) -> usize {
    let mut deduped = 0usize;
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let glsl_id = m.glsl_id;

    for fi in 0..m.funcs.len() {
        if m.funcs[fi].blocks.is_empty() {
            continue;
        }
        if local_only {
            for b in &mut m.funcs[fi].blocks {
                let mut seen: HashMap<ExprKey, u32> = HashMap::default();
                let mut drop = HashSet::default();
                for (ii, iw) in b.insts.iter().enumerate() {
                    let op = inst_op(iw);
                    if !is_gvn_eligible(op, iw, glsl_id) {
                        continue;
                    }
                    let key = make_key(iw, &repl);
                    let dst = iw[2];
                    if let Some(&prev) = seen.get(&key) {
                        if m.no_contraction.contains(&dst) {
                            m.no_contraction.insert(prev);
                        }
                        repl.insert(dst, prev);
                        drop.insert(ii);
                        deduped += 1;
                    } else {
                        seen.insert(key, dst);
                    }
                }
                if !drop.is_empty() {
                    let mut out = Vec::with_capacity(b.insts.len());
                    for (ii, iw) in b.insts.drain(..).enumerate() {
                        if !drop.contains(&ii) {
                            out.push(iw);
                        }
                    }
                    b.insts = out;
                }
            }
            continue;
        }

        let cfg = build_cfg(&m.funcs[fi].blocks);
        let mut seen: HashMap<ExprKey, u32> = HashMap::default();
        let mut undo_stack: Vec<Vec<(ExprKey, Option<u32>)>> = Vec::new();
        let mut drop_insts: HashMap<usize, HashSet<usize>> = HashMap::default();
        let mut dfs: Vec<(usize, bool)> = vec![(0, false)];

        while let Some((bi, leaving)) = dfs.pop() {
            if leaving {
                if let Some(undo) = undo_stack.pop() {
                    for (k, prev) in undo {
                        match prev {
                            Some(v) => { seen.insert(k, v); }
                            None => { seen.remove(&k); }
                        }
                    }
                }
                continue;
            }
            dfs.push((bi, true));
            let mut undo: Vec<(ExprKey, Option<u32>)> = Vec::new();
            for (ii, iw) in m.funcs[fi].blocks[bi].insts.iter().enumerate() {
                let op = inst_op(iw);
                if !is_gvn_eligible(op, iw, glsl_id) {
                    continue;
                }
                let key = make_key(iw, &repl);
                let dst = iw[2];
                if let Some(&prev) = seen.get(&key) {
                    if m.no_contraction.contains(&dst) {
                        m.no_contraction.insert(prev);
                    }
                    repl.insert(dst, prev);
                    drop_insts.entry(bi).or_default().insert(ii);
                    deduped += 1;
                } else {
                    let old = seen.insert(key.clone(), dst);
                    undo.push((key, old));
                }
            }
            undo_stack.push(undo);
            for &ch in cfg.dom_children[bi].iter().rev() {
                dfs.push((ch, false));
            }
        }
        for (bi, ds) in drop_insts {
            let mut out = Vec::with_capacity(m.funcs[fi].blocks[bi].insts.len());
            for (ii, iw) in m.funcs[fi].blocks[bi].insts.drain(..).enumerate() {
                if !ds.contains(&ii) {
                    out.push(iw);
                }
            }
            m.funcs[fi].blocks[bi].insts = out;
        }
    }

    apply_replacements(m, &repl);
    deduped
}
