//! Post-`mem2reg` SSA optimizer for compute shaders (`VICTORY_COMPUTE_OPT=1`):
//! - Dominator-scoped algebraic simplification, constant folding, and bool-int
//!   roundtrip elimination ([`super::compute_opt_fold`]).
//! - Dominator-scoped pure value CSE (with `NoContraction` isolation and
//!   commutative integer/bool canonicalization).
//! - Trivial `OpPhi` collapse & constant `OpSelectionMerge` + `OpBranchConditional`
//!   / `OpSwitch` pruning via [`super::compute_opt_dce`], plus
//!   [`super::dead_branches::fold`].

use std::collections::HashMap;

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::{dom_children, dominators_with_idom};
use super::compute_opt::{dominates, parse_spans, rewrite_value_uses, visit_value_uses};
use super::compute_opt_dce::{
    assemble_module, build_cfg, inst_slice_mut, prune_folded_branches, run_dce,
};
use super::compute_opt_fold::{ConstPool, Facts, Fold, fold_inst, mask};

const OP_EXT_INST_IMPORT: u32 = Op::ExtInstImport as u32;
const OP_EXT_INST: u32 = Op::ExtInst as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_TYPE_UNTYPED_PTR: u32 = Op::TypeUntypedPointerKHR as u32;
const OP_FUNCTION: u32 = Op::Function as u32;
const OP_FUNCTION_PARAMETER: u32 = Op::FunctionParameter as u32;
const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_UNTYPED_VAR: u32 = Op::UntypedVariableKHR as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
const OP_LABEL: u32 = Op::Label as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_SWITCH: u32 = Op::Switch as u32;

#[derive(Clone, PartialEq, Eq, Hash)]
struct CseKey {
    op: u32,
    ty: u32,
    exact: bool,
    args: Vec<u32>,
}

pub(crate) fn run(spirv: &[u8]) -> Option<Vec<u8>> {
    run_with(spirv, true)
}

/// [`run`]; `prune`: also fold the branches the pass left constant ([`super::dead_branches::fold`]).
pub(crate) fn run_with(spirv: &[u8], prune: bool) -> Option<Vec<u8>> {
    if spirv.len() < 20 || spirv.len() % 4 != 0 {
        return None;
    }
    let mut words: Vec<u32> = spirv
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let mut any = false;
    for _ in 0..3 {
        let Some(next) = run_round(&words) else {
            break;
        };
        if next.len() <= words.len() {
            words = next;
            any = true;
        } else {
            break;
        }
    }
    let mut bytes: Vec<u8> = if any {
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    } else {
        spirv.to_vec()
    };
    if prune
        && let Some(folded) = super::dead_branches::fold(&bytes)
        && folded.len() <= bytes.len()
    {
        bytes = folded;
        any = true;
    }
    (any && bytes.len() <= spirv.len()).then_some(bytes)
}

fn resolve_alias(alias: &mut [u32], id: u32) -> u32 {
    let mut cur = id;
    while let Some(&next) = alias.get(cur as usize) {
        if next == 0 || next == cur {
            break;
        }
        cur = next;
    }
    let mut p = id;
    while p != cur && (p as usize) < alias.len() {
        let next = alias[p as usize];
        alias[p as usize] = cur;
        if next == 0 || next == cur {
            break;
        }
        p = next;
    }
    cur
}

fn match_switch_case(ops: &[u32], res_type: &[u32], consts: &ConstPool, sv: u64) -> Option<u32> {
    if ops.len() < 2 {
        return None;
    }
    let w = consts.int_width(res_type.get(ops[0] as usize).copied().unwrap_or(0))?;
    let lit_words = if w > 32 { 2 } else { 1 };
    let m = mask(w);
    let mut at = 2usize;
    while at + lit_words < ops.len() {
        let cv = if lit_words == 2 {
            u64::from(ops[at]) | (u64::from(ops[at + 1]) << 32)
        } else {
            u64::from(ops[at])
        };
        if (cv & m) == (sv & m) {
            return Some(ops[at + lit_words]);
        }
        at += lit_words + 1;
    }
    Some(ops[1])
}

fn cse_key(op: u32, ops: &[u32], exact: bool, glsl_sets: &[u32]) -> Option<CseKey> {
    if ops.len() < 3 {
        return None;
    }
    let (ty, mut args) = (ops[0], ops[2..].to_vec());
    let comm = matches!(
        op,
        x if x == Op::IAdd as u32 || x == Op::IMul as u32
            || x == Op::BitwiseAnd as u32 || x == Op::BitwiseOr as u32 || x == Op::BitwiseXor as u32
            || x == Op::IEqual as u32 || x == Op::INotEqual as u32
            || x == Op::LogicalEqual as u32 || x == Op::LogicalNotEqual as u32
            || x == Op::LogicalAnd as u32 || x == Op::LogicalOr as u32
    );
    if comm && args.len() == 2 && args[0] > args[1] {
        args.swap(0, 1);
        return Some(CseKey { op, ty, exact, args });
    }
    let pure_val = comm
        || (op == OP_EXT_INST && ops.len() >= 4 && glsl_sets.contains(&ops[2]) && ops[3] != 35 && ops[3] != 51)
        || (Op::VectorExtractDynamic as u32..=Op::Transpose as u32).contains(&op)
        || (Op::ConvertFToU as u32..=Op::QuantizeToF16 as u32).contains(&op)
        || (Op::Bitcast as u32..=Op::FMod as u32).contains(&op)
        || (Op::Any as u32..=Op::BitCount as u32).contains(&op);
    pure_val.then_some(CseKey { op, ty, exact, args })
}

fn run_round(words: &[u32]) -> Option<Vec<u32>> {
    let spans = parse_spans(words)?;
    let orig_bound = (words[3] as usize).max(1) + 1;
    let mut res_type = vec![0u32; orig_bound];
    let mut ptr_storage = vec![u32::MAX; orig_bound];
    let mut decorated = vec![false; orig_bound];
    let mut exact = vec![false; orig_bound];
    let mut glsl_sets = Vec::new();
    let mut first_fn = None;

    for (idx, sp) in spans.iter().enumerate() {
        if sp.op == OP_FUNCTION {
            first_fn = Some(idx);
            break;
        }
        let ops = &words[sp.start + 1..sp.start + sp.words];
        match sp.op {
            OP_EXT_INST_IMPORT if ops.len() >= 2 => {
                if victory_spirv::parse::read_string(&ops[1..]).as_deref() == Some("GLSL.std.450") {
                    glsl_sets.push(ops[0]);
                }
            }
            OP_DECORATE | OP_DECORATE_ID if !ops.is_empty() && (ops[0] as usize) < orig_bound => {
                if sp.op == OP_DECORATE && ops.len() == 2 && ops[1] == Decoration::NoContraction as u32 {
                    exact[ops[0] as usize] = true;
                } else {
                    decorated[ops[0] as usize] = true;
                }
            }
            OP_TYPE_POINTER if ops.len() >= 3 && (ops[0] as usize) < orig_bound => ptr_storage[ops[0] as usize] = ops[1],
            OP_TYPE_UNTYPED_PTR if ops.len() >= 2 && (ops[0] as usize) < orig_bound => ptr_storage[ops[0] as usize] = ops[1],
            OP_VARIABLE | OP_UNTYPED_VAR if ops.len() >= 2 && (ops[1] as usize) < orig_bound => res_type[ops[1] as usize] = ops[0],
            _ => {}
        }
    }
    let first_fn = first_fn?;
    let mut consts = ConstPool::new(words, &spans, &mut res_type);

    let (mut funcs, mut open) = (Vec::new(), None);
    for (idx, sp) in spans.iter().enumerate() {
        if sp.op == OP_FUNCTION {
            open = Some(idx);
        } else if sp.op == OP_FUNCTION_END {
            funcs.push((open.take()?, idx));
        }
    }
    for &(fs, fe) in &funcs {
        for sp in &spans[fs..=fe] {
            if defined_id_index(sp.op as u16) == Some(Some(1)) && sp.words >= 3 {
                let id = words[sp.start + 2] as usize;
                if id < orig_bound {
                    res_type[id] = words[sp.start + 1];
                }
            }
        }
    }

    let mut out_words = words.to_vec();
    let mut repl: Vec<Option<Vec<u32>>> = vec![None; spans.len()];
    let mut dead = vec![false; spans.len()];
    let mut alias = vec![0u32; orig_bound];
    let mut changed = false;
    let mut safe_funcs = Vec::new();

    for &(fs, fe) in &funcs {
        let safe = spans[fs..=fe].iter().all(|sp| {
            defined_id_index(sp.op as u16).is_some()
                && visit_value_uses(sp.op as u16, &words[sp.start + 1..sp.start + sp.words], |_| {})
        });
        if !safe {
            continue;
        }
        safe_funcs.push((fs, fe));
        let (mut blocks, mut label_to_blk, mut cur) = (Vec::new(), HashMap::new(), None);
        #[allow(clippy::needless_range_loop)] for idx in fs + 1..fe {
            let sp = spans[idx];
            if sp.op == OP_LABEL {
                if let Some(bs) = cur.take() {
                    blocks.push((bs, idx));
                }
                label_to_blk.insert(out_words[sp.start + 1], blocks.len());
                cur = Some(idx + 1);
            }
        }
        if let Some(bs) = cur {
            blocks.push((bs, fe));
        }
        if blocks.is_empty() {
            continue;
        }

        let nb = blocks.len();
        let mut def_blk = vec![usize::MAX; orig_bound];
        for (bi, &(bs, be)) in blocks.iter().enumerate() {
            for sp in &spans[bs..be] {
                if let Some(Some(di)) = defined_id_index(sp.op as u16)
                    && 1 + di < sp.words
                    && (out_words[sp.start + 1 + di] as usize) < orig_bound
                {
                    def_blk[out_words[sp.start + 1 + di] as usize] = bi;
                }
            }
        }

        let (succ, reachable) = build_cfg(&blocks, &label_to_blk, &out_words, &repl, &spans, &dead, &res_type, &consts);
        let mut preds = vec![Vec::new(); nb];
        for (u, sv) in succ.iter().enumerate() {
            if reachable[u] {
                for &v in sv {
                    preds[v].push(u);
                }
            }
        }
        let (_, idom) = dominators_with_idom(&reachable, &preds);
        let children = dom_children(&idom);

        enum Step { Enter(usize), Leave(Vec<CseKey>) }
        let mut cse: HashMap<CseKey, u32> = HashMap::new();
        let mut facts = Facts::default();
        let mut work = vec![Step::Enter(0)];
        let mut folded_branches = Vec::new();

        while let Some(step) = work.pop() {
            match step {
                Step::Leave(keys) => for k in keys { cse.remove(&k); },
                Step::Enter(bi) => {
                    let mut added = Vec::new();
                    let (bs, be) = blocks[bi];
                    for idx in bs..be {
                        let sp = spans[idx];
                        let (s, l, op) = (sp.start, sp.words, sp.op);
                        if op == OP_PHI && l >= 3 {
                            let res = out_words[s + 2];
                            let (mut same, mut uniform) = (None, true);
                            for p in out_words[s + 3..s + l].as_chunks_mut::<2>().0.iter_mut() {
                                let v = resolve_alias(&mut alias, p[0]);
                                if v != p[0] { p[0] = v; changed = true; }
                                let pb = label_to_blk.get(&p[1]).copied().unwrap_or(usize::MAX);
                                if pb < nb && reachable[pb] && v != res {
                                    match same {
                                        None => same = Some(v),
                                        Some(prev) if prev != v => uniform = false,
                                        _ => {}
                                    }
                                }
                            }
                            if uniform && (res as usize) < orig_bound && !decorated[res as usize]
                                && let Some(v) = same
                                && dominates(&idom, def_blk.get(v as usize).copied().unwrap_or(usize::MAX), bi)
                            {
                                alias[res as usize] = v;
                                dead[idx] = true;
                                changed = true;
                            }
                            continue;
                        }
                        if op == OP_BRANCH_CONDITIONAL && l >= 4 {
                            let ops = &mut out_words[s + 1..s + l];
                            let nc = resolve_alias(&mut alias, ops[0]);
                            if nc != ops[0] { ops[0] = nc; changed = true; }
                            if let Some(&c0) = facts.not_src.get(&ops[0]) {
                                ops[0] = c0;
                                ops.swap(1, 2);
                                if ops.len() >= 5 { ops.swap(3, 4); }
                                changed = true;
                            }
                            if let Some(bv) = consts.as_bool(ops[0]) && idx > bs && spans[idx - 1].op == OP_SELECTION_MERGE {
                                dead[idx - 1] = true;
                                repl[idx] = Some(vec![(2 << 16) | OP_BRANCH, if bv { ops[1] } else { ops[2] }]);
                                folded_branches.push(idx);
                            }
                            continue;
                        }
                        if op == OP_SWITCH && l >= 3 {
                            let ops = &mut out_words[s + 1..s + l];
                            let ns = resolve_alias(&mut alias, ops[0]);
                            if ns != ops[0] { ops[0] = ns; changed = true; }
                            if let Some((_, sv)) = consts.as_int(ops[0])
                                && idx > bs && spans[idx - 1].op == OP_SELECTION_MERGE
                                && let Some(chosen) = match_switch_case(ops, &res_type, &consts, sv)
                            {
                                dead[idx - 1] = true;
                                repl[idx] = Some(vec![(2 << 16) | OP_BRANCH, chosen]);
                                folded_branches.push(idx);
                            }
                            continue;
                        }
                        if matches!(
                            op,
                            OP_LABEL | OP_VARIABLE | OP_FUNCTION | OP_FUNCTION_PARAMETER | OP_FUNCTION_END
                                | OP_SELECTION_MERGE | OP_LOOP_MERGE
                        ) {
                            continue;
                        }
                        {
                            let ops = &mut out_words[s + 1..s + l];
                            rewrite_value_uses(op as u16, ops, |u| {
                                let nu = resolve_alias(&mut alias, u);
                                if nu != u { changed = true; }
                                nu
                            });
                        }
                        let ops = &out_words[s + 1..s + l];
                        let has_res = defined_id_index(op as u16) == Some(Some(1)) && ops.len() >= 2;
                        if has_res && (ops[1] as usize) < orig_bound && !decorated[ops[1] as usize] {
                            let (ty, res) = (ops[0], ops[1]);
                            match fold_inst(op, ops, &mut consts, &facts, &mut res_type) {
                                Fold::Alias(target)
                                    if target != res
                                        && res_type.get(target as usize).copied() == Some(ty)
                                        && dominates(&idom, def_blk.get(target as usize).copied().unwrap_or(usize::MAX), bi) =>
                                {
                                    alias[res as usize] = target;
                                    dead[idx] = true;
                                    changed = true;
                                    continue;
                                }
                                Fold::ReplaceInst(new_w) if new_w.len() <= l => {
                                    facts.record(new_w[0] & 0xffff, &new_w[1..], &consts, &res_type);
                                    repl[idx] = Some(new_w);
                                    changed = true;
                                }
                                _ => {
                                    if let Some(key) = cse_key(op, ops, exact[res as usize], &glsl_sets) {
                                        if let Some(&rep) = cse.get(&key) {
                                            alias[res as usize] = rep;
                                            dead[idx] = true;
                                            changed = true;
                                            continue;
                                        }
                                        cse.insert(key.clone(), res);
                                        added.push(key);
                                    }
                                    facts.record(op, ops, &consts, &res_type);
                                }
                            }
                        }
                    }
                    work.push(Step::Leave(added));
                    for &c in children[bi].iter().rev() {
                        work.push(Step::Enter(c));
                    }
                }
            }
        }

        if prune_folded_branches(
            &blocks,
            &label_to_blk,
            &out_words,
            &mut repl,
            &spans,
            &mut dead,
            &res_type,
            &consts,
            &folded_branches,
        ) {
            changed = true;
        }
        #[allow(clippy::needless_range_loop)] for idx in fs + 1..fe {
            if !dead[idx] {
                let (op, ops) = inst_slice_mut(idx, &mut out_words, &mut repl, &spans);
                rewrite_value_uses(op, ops, |u| {
                    let nu = resolve_alias(&mut alias, u);
                    if nu != u { changed = true; }
                    nu
                });
            }
        }
    }

    if run_dce(&safe_funcs, &out_words, &repl, &spans, &mut dead, orig_bound, &decorated, &ptr_storage, &res_type, &glsl_sets) {
        changed = true;
    }
    if !changed {
        return None;
    }
    Some(assemble_module(&out_words, &repl, &spans, &dead, orig_bound, first_fn, consts))
}
