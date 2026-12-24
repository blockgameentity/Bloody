//! Post-`guard_coalesce` SSA finite/nonzero-normal simplification pass
//! (gated by `VICTORY_FINITE_FLOW`).
//!
//! Runs after inlining, `mem2reg`, `dead_branches`, and `guard_view_opt::cse_pure_dom`
//! so it sees resolved `OpPhi`s (e.g. `NMax(0.001, x)` whose other branch was pruned),
//! collapsed `OpBitcast(OpBitcast)` chains, and SPIR-V `OpFDiv`/`Fma`/`OpFAdd`/`OpFSub`/
//! `InverseSqrt`/`Sqrt`/`Exp2` values.
//!
//! Every rule is 100% sound against IEEE-754 / GLSL.std.450 / Vulkan semantics
//! (reusing [`super::finite_flow::Domain`] and its transfer functions):
//! - Folds `OpFOrdLessThan(FAbs(x), c)` -> `false` when `c <= f32::MIN_POSITIVE`
//!   and `dom(x).min_abs >= f32::MIN_POSITIVE` (or `dom(x)` is NaN-only, since
//!   `FOrdLessThan(NaN, c)` is `false`).
//! - Folds `OpFOrdLessThan(a, b)` -> `false` when either is NaN-only, or when
//!   `a.has_non_nan() && b.has_non_nan() && a.lo >= b.hi`.
//! - Cascades `OpLogicalOr(false, y) -> y`, `OpLogicalAnd(false, y) -> false`,
//!   `OpLogicalOr(true, y) -> true`, `OpLogicalAnd(true, y) -> y`,
//!   `OpSelect(false, a, b) -> b`, `OpSelect(true, a, b) -> a`.
//! - Drops now-dead undecorated `GLSL FAbs` instructions and runs
//!   [`super::guard_coalesce::pure_dce`] to clean up dead comparisons, selects,
//!   negates, and bitcasts.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

use super::finite_flow::{
    Domain, add_domain, div_domain, exp2_domain, fma_domain, fract_domain, log2_domain, max_domain,
    min_domain, mul_domain, round_op_domain, rsq_domain, sin_cos_domain, sqrt_domain,
};
use super::guard_spv::{
    Inst, OP_BITCAST, OP_CONSTANT, OP_COPY_OBJECT, OP_EXT_INST, OP_FORD_LT, OP_FNEGATE,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_SWITCH, find_functions, ops_of, scan_meta,
    to_bytes, to_words,
};

const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_FADD: u32 = Op::FAdd as u32;
const OP_FSUB: u32 = Op::FSub as u32;
const OP_FMUL: u32 = Op::FMul as u32;
const OP_FDIV: u32 = Op::FDiv as u32;
const OP_CONVERT_S_TO_F: u32 = Op::ConvertSToF as u32;
const OP_CONVERT_U_TO_F: u32 = Op::ConvertUToF as u32;
const OP_LABEL: u32 = Op::Label as u32;
const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_NAME: u32 = Op::Name as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_DECORATE_STRING: u32 = 5632;

const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMA: u32 = 50;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;
const GLSL_NCLAMP: u32 = 81;

const MAX_ITERS: usize = 24;
const WIDEN_AFTER: u8 = 4;

/// Runs the post-`guard_coalesce` finite/NZN folding pass unless `VICTORY_FINITE_FLOW=0`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !super::finite_flow::enabled() {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
}

/// Runs the pass on raw SPIR-V bytes. Returns `Some(new_bytes)` if modified.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.first_fn_inst >= insts.len() {
        return None;
    }
    let mut f32_ty = 0u32;
    let mut true_id = 0u32;
    let mut type_of: HashMap<u32, u32> = HashMap::new();
    let mut const_f32: HashMap<u32, u32> = HashMap::new();
    let mut bc_src: HashMap<u32, u32> = HashMap::new();
    let mut copy_src: HashMap<u32, u32> = HashMap::new();
    let mut fabs_src: HashMap<u32, u32> = HashMap::new();

    for &i in &insts {
        let o = ops_of(&w, i);
        if i.op == OP_TYPE_FLOAT && o.len() == 2 && o[1] == 32 {
            f32_ty = o[0];
        } else if i.op == OP_CONSTANT_TRUE && o.len() == 2 && o[0] == meta.bool_ty {
            true_id = o[1];
        }
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
            type_of.insert(o[1], o[0]);
        }
    }
    if f32_ty == 0 {
        return None;
    }
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT if o.len() == 3 && o[0] == f32_ty => {
                type_of.insert(o[1], f32_ty);
                const_f32.insert(o[1], o[2]);
            }
            OP_CONSTANT_NULL if o.len() == 2 && o[0] == f32_ty => {
                type_of.insert(o[1], f32_ty);
                const_f32.insert(o[1], 0);
            }
            op if o.len() >= 2
                && matches!(
                    op,
                    x if x == Op::Constant as u32
                        || x == Op::ConstantNull as u32
                        || x == Op::ConstantTrue as u32
                        || x == Op::ConstantFalse as u32
                        || x == Op::ConstantComposite as u32
                        || x == Op::SpecConstant as u32
                        || x == Op::SpecConstantTrue as u32
                        || x == Op::SpecConstantFalse as u32
                        || x == Op::SpecConstantComposite as u32
                        || x == Op::Undef as u32
                ) =>
            {
                type_of.insert(o[1], o[0]);
            }
            OP_COPY_OBJECT if o.len() == 3 => {
                copy_src.insert(o[1], o[2]);
            }
            OP_BITCAST if o.len() == 3 => {
                bc_src.insert(o[1], o[2]);
            }
            OP_EXT_INST
                if o.len() == 5
                    && meta.glsl_id != 0
                    && o[2] == meta.glsl_id
                    && o[3] == GLSL_FABS
                    && o[0] == f32_ty =>
            {
                fabs_src.insert(o[1], o[4]);
            }
            _ => {}
        }
    }

    // Resolve transparent `OpCopyObject` and matching `OpBitcast` chains to an `f32` SSA id.
    let resolve_f32 = |mut id: u32| -> u32 {
        for _ in 0..8 {
            if let Some(&s) = copy_src.get(&id) {
                id = s;
                continue;
            }
            if type_of.get(&id).copied() == Some(f32_ty) {
                break;
            }
            if let Some(&s) = bc_src.get(&id) {
                if type_of.get(&s).copied() == Some(f32_ty) {
                    id = s;
                    break;
                }
                id = s;
                continue;
            }
            break;
        }
        id
    };

    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }

    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut any_change = false;
    let one_sided = super::legacy_one_side::wanted(&w, &insts);
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::new();

    for (fstart, fend) in fns {
        if !insts[fstart..=fend]
            .iter()
            .all(|i| i.op == OP_SWITCH || defined_id_index(i.op as u16).is_some())
        {
            continue;
        }
        let mut dom: HashMap<u32, Domain> = HashMap::new();
        let mut changes: HashMap<u32, u8> = HashMap::new();

        for (&id, &bits) in &const_f32 {
            dom.insert(id, Domain::from_bits(bits));
        }

        // Seed modelled scalar f32 definitions to EMPTY (optimistic GFP) and everything else to TOP.
        let is_modelled = |i: Inst, o: &[u32]| -> bool {
            if o.len() < 2 || o[0] != f32_ty {
                return false;
            }
            match i.op {
                OP_PHI | OP_COPY_OBJECT | OP_BITCAST | OP_FNEGATE | OP_FADD | OP_FSUB | OP_FMUL
                | OP_FDIV | OP_SELECT | OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F => true,
                OP_EXT_INST if o.len() >= 5 && meta.glsl_id != 0 && o[2] == meta.glsl_id => {
                    matches!(
                        o[3],
                        GLSL_FABS
                            | GLSL_NMIN
                            | GLSL_NMAX
                            | GLSL_NCLAMP
                            | GLSL_FMA
                            | GLSL_INVERSE_SQRT
                            | GLSL_SQRT
                            | GLSL_EXP2
                            | GLSL_LOG2
                            | GLSL_FRACT
                            | GLSL_SIN
                            | GLSL_COS
                            | GLSL_FLOOR
                            | GLSL_CEIL
                            | GLSL_TRUNC
                            | GLSL_ROUND_EVEN
                    )
                }
                _ => false,
            }
        };

        let mut modelled_idxs: Vec<usize> = Vec::new();
        for idx in fstart + 1..fend {
            let i = insts[idx];
            let o = ops_of(&w, i);
            if is_modelled(i, o) {
                dom.insert(o[1], Domain::EMPTY);
                modelled_idxs.push(idx);
            }
        }

        let get_d = |dom: &HashMap<u32, Domain>, id: u32| -> Domain {
            if let Some(&bits) = const_f32.get(&id) {
                return Domain::from_bits(bits);
            }
            let r = resolve_f32(id);
            if let Some(&bits) = const_f32.get(&r) {
                return Domain::from_bits(bits);
            }
            dom.get(&r).copied().unwrap_or(Domain::TOP)
        };

        let mut converged = false;
        for _ in 0..MAX_ITERS {
            let mut changed = false;
            for &idx in &modelled_idxs {
                let i = insts[idx];
                let o = ops_of(&w, i);
                let res = o[1];
                let new_d = match i.op {
                    OP_PHI => o[2..]
                        .chunks_exact(2)
                        .fold(Domain::EMPTY, |acc, pair| acc.join(get_d(&dom, pair[0]))),
                    OP_COPY_OBJECT if o.len() == 3 => get_d(&dom, o[2]),
                    OP_BITCAST if o.len() == 3 => {
                        let s = resolve_f32(o[2]);
                        if type_of.get(&s).copied() == Some(f32_ty) {
                            get_d(&dom, s)
                        } else if let Some(&c) = meta.const_u32.get(&s) {
                            Domain::from_bits(c)
                        } else if let Some(&c) = meta.const_i32_bits.get(&s) {
                            Domain::from_bits(c)
                        } else {
                            Domain::TOP
                        }
                    }
                    OP_FNEGATE if o.len() == 3 => get_d(&dom, o[2]).apply_mods(false, true),
                    OP_FADD if o.len() == 4 => add_domain(get_d(&dom, o[2]), get_d(&dom, o[3])),
                    OP_FSUB if o.len() == 4 => {
                        add_domain(get_d(&dom, o[2]), get_d(&dom, o[3]).apply_mods(false, true))
                    }
                    OP_FMUL if o.len() == 4 => {
                        let (a, b) = (get_d(&dom, o[2]), get_d(&dom, o[3]));
                        if o[2] == o[3] && a.has_non_nan() {
                            let mut d = mul_domain(a, a);
                            if d.has_non_nan() {
                                d.lo = if d.lo <= 0.0 { 0.0 } else { d.lo };
                            }
                            d.may_neg_zero = false;
                            d
                        } else {
                            mul_domain(a, b)
                        }
                    }
                    OP_FDIV if o.len() == 4 => div_domain(get_d(&dom, o[2]), get_d(&dom, o[3])),
                    OP_SELECT if o.len() == 5 => {
                        if meta.false_id != 0 && o[2] == meta.false_id {
                            get_d(&dom, o[4])
                        } else if true_id != 0 && o[2] == true_id {
                            get_d(&dom, o[3])
                        } else {
                            get_d(&dom, o[3]).join(get_d(&dom, o[4]))
                        }
                    }
                    OP_CONVERT_S_TO_F if o.len() == 3 => Domain::from_bits(0)
                        .join(Domain::from_bits((-2_147_483_648.0f32).to_bits()))
                        .join(Domain::from_bits(2_147_483_648.0f32.to_bits())),
                    OP_CONVERT_U_TO_F if o.len() == 3 => Domain::from_bits(0)
                        .join(Domain::from_bits(4_294_967_296.0f32.to_bits())),
                    OP_EXT_INST if o.len() >= 5 && meta.glsl_id != 0 && o[2] == meta.glsl_id => {
                        match o[3] {
                            GLSL_FABS if o.len() == 5 => get_d(&dom, o[4]).apply_mods(true, false),
                            GLSL_NMIN if o.len() == 6 => min_domain(get_d(&dom, o[4]), get_d(&dom, o[5])),
                            GLSL_NMAX if o.len() == 6 => max_domain(get_d(&dom, o[4]), get_d(&dom, o[5])),
                            GLSL_NCLAMP if o.len() == 7 => {
                                let lo = get_d(&dom, o[5]);
                                let hi = get_d(&dom, o[6]);
                                min_domain(max_domain(get_d(&dom, o[4]), lo), hi)
                            }
                            GLSL_FMA if o.len() == 7 => {
                                fma_domain(get_d(&dom, o[4]), get_d(&dom, o[5]), get_d(&dom, o[6]))
                            }
                            GLSL_INVERSE_SQRT if o.len() == 5 => rsq_domain(get_d(&dom, o[4])),
                            GLSL_SQRT if o.len() == 5 => sqrt_domain(get_d(&dom, o[4])),
                            GLSL_EXP2 if o.len() == 5 => exp2_domain(get_d(&dom, o[4])),
                            GLSL_LOG2 if o.len() == 5 => log2_domain(get_d(&dom, o[4])),
                            GLSL_FRACT if o.len() == 5 => fract_domain(get_d(&dom, o[4])),
                            GLSL_SIN | GLSL_COS if o.len() == 5 => sin_cos_domain(get_d(&dom, o[4])),
                            GLSL_FLOOR if o.len() == 5 => round_op_domain(get_d(&dom, o[4]), "v_floor_f32"),
                            GLSL_CEIL if o.len() == 5 => round_op_domain(get_d(&dom, o[4]), "v_ceil_f32"),
                            GLSL_TRUNC if o.len() == 5 => round_op_domain(get_d(&dom, o[4]), "v_trunc_f32"),
                            GLSL_ROUND_EVEN if o.len() == 5 => round_op_domain(get_d(&dom, o[4]), "v_rndne_f32"),
                            _ => Domain::TOP,
                        }
                    }
                    _ => Domain::TOP,
                };
                let old = dom.get(&res).copied().unwrap_or(Domain::TOP);
                let count = changes.get(&res).copied().unwrap_or(0);
                let next = if count >= WIDEN_AFTER { old.widen(new_d) } else { old.join(new_d) };
                if next != old {
                    dom.insert(res, next);
                    changes.insert(res, count.saturating_add(1));
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            continue;
        }

        // Fold provably-false `OpFOrdLessThan` plus cascading `LogicalOr`/`LogicalAnd`/`Select`.
        let mut fn_remap: HashMap<u32, u32> = HashMap::new();
        let resolve_b = |id: u32, remap: &HashMap<u32, u32>| -> u32 {
            let mut cur = id;
            for _ in 0..remap.len() {
                if let Some(&n) = remap.get(&cur) {
                    cur = n;
                } else {
                    break;
                }
            }
            cur
        };

        let ensure_false = |meta: &mut super::guard_spv::ModMeta,
                                bound: &mut u32,
                                new_consts: &mut Vec<Vec<u32>>|
         -> u32 { meta.bool_false(bound, new_consts) };

        for _ in 0..4 {
            let mut round = false;
            for idx in fstart + 1..fend {
                if drop_inst.contains(&idx) {
                    continue;
                }
                let i = insts[idx];
                let o = ops_of(&w, i);
                match i.op {
                    OP_FORD_LT if o.len() == 4 && o[0] == meta.bool_ty => {
                        let res = o[1];
                        if meta.decorated.contains(&res) {
                            continue;
                        }
                        if type_of.get(&o[2]).copied() != Some(f32_ty)
                            || type_of.get(&o[3]).copied() != Some(f32_ty)
                        {
                            continue;
                        }
                        let lhs = resolve_f32(o[2]);
                        let rhs = resolve_f32(o[3]);
                        let dl = get_d(&dom, lhs);
                        let dr = get_d(&dom, rhs);
                        let mut always_false = false;
                        // `OpFOrdLessThan` is always false if either operand is NaN-only.
                        if (!dl.has_non_nan() && dl.may_nan) || (!dr.has_non_nan() && dr.may_nan) {
                            always_false = true;
                        } else if let Some(c) = dr.exact_finite_const() {
                            // `FAbs(x) < c` where `c <= f32::MIN_POSITIVE` and `|x| >= f32::MIN_POSITIVE`
                            // (or `|x| >= c` for `c > 0`).
                            if c <= f32::MIN_POSITIVE
                                && let Some(&abs_arg) = fabs_src.get(&lhs)
                            {
                                let da = get_d(&dom, abs_arg);
                                if (!da.may_zero_or_denorm && da.min_abs >= f32::MIN_POSITIVE)
                                    || (da.has_non_nan() && da.min_abs >= c)
                                    || (!da.has_non_nan() && da.may_nan)
                                {
                                    always_false = true;
                                }
                            }
                            if !always_false && dl.has_non_nan() && dl.lo >= c {
                                always_false = true;
                            }
                        } else if dl.has_non_nan() && dr.has_non_nan() && dl.lo >= dr.hi {
                            always_false = true;
                        }
                        if always_false {
                            let fid = ensure_false(&mut meta, &mut bound, &mut new_consts);
                            drop_inst.insert(idx);
                            fn_remap.insert(res, fid);
                            round = true;
                        }
                    }
                    OP_LOGICAL_OR if o.len() == 4 && o[0] == meta.bool_ty => {
                        let res = o[1];
                        if meta.decorated.contains(&res) {
                            continue;
                        }
                        let a = resolve_b(o[2], &fn_remap);
                        let b = resolve_b(o[3], &fn_remap);
                        let repl = if meta.false_id != 0 && a == meta.false_id {
                            Some(b)
                        } else if meta.false_id != 0 && b == meta.false_id {
                            Some(a)
                        } else if true_id != 0 && (a == true_id || b == true_id) {
                            Some(true_id)
                        } else {
                            None
                        };
                        if let Some(r) = repl {
                            drop_inst.insert(idx);
                            fn_remap.insert(res, r);
                            round = true;
                        }
                    }
                    OP_LOGICAL_AND if o.len() == 4 && o[0] == meta.bool_ty => {
                        let res = o[1];
                        if meta.decorated.contains(&res) {
                            continue;
                        }
                        let a = resolve_b(o[2], &fn_remap);
                        let b = resolve_b(o[3], &fn_remap);
                        let repl = if meta.false_id != 0 && (a == meta.false_id || b == meta.false_id) {
                            Some(meta.false_id)
                        } else if true_id != 0 && a == true_id {
                            Some(b)
                        } else if true_id != 0 && b == true_id {
                            Some(a)
                        } else {
                            None
                        };
                        if let Some(r) = repl {
                            drop_inst.insert(idx);
                            fn_remap.insert(res, r);
                            round = true;
                        }
                    }
                    OP_SELECT if o.len() == 5 => {
                        let res = o[1];
                        if meta.decorated.contains(&res) {
                            continue;
                        }
                        let cond = resolve_b(o[2], &fn_remap);
                        let repl = if meta.false_id != 0 && cond == meta.false_id {
                            Some(resolve_b(o[4], &fn_remap))
                        } else if true_id != 0 && cond == true_id {
                            Some(resolve_b(o[3], &fn_remap))
                        } else {
                            None
                        };
                        if let Some(r) = repl {
                            drop_inst.insert(idx);
                            fn_remap.insert(res, r);
                            round = true;
                        }
                    }
                    _ => {}
                }
            }
            if !round {
                break;
            }
        }

        any_change |= !fn_remap.is_empty();
        // Resolve transitive remap chains before rewriting uses.
        let flat: HashMap<u32, u32> = fn_remap
            .keys()
            .map(|&k| (k, resolve_b(k, &fn_remap)))
            .collect();
        for &i in &insts[fstart..=fend] {
            let ops = &mut w[i.at + 1..i.at + i.len];
            if i.op == OP_SWITCH && !ops.is_empty() {
                if let Some(&c) = flat.get(&ops[0]) {
                    ops[0] = c;
                }
            } else {
                let _ = rewrite_uses(i.op as u16, ops, |id| flat.get(&id).copied().unwrap_or(id));
            }
        }
        if one_sided {
            let ids = super::legacy_one_side::Ids { f32_: f32_ty, glsl: meta.glsl_id, consts: &const_f32 };
            let made = super::legacy_one_side::rewrites(&w, &insts, (fstart, fend), &ids, |x| get_d(&dom, x), &mut bound);
            any_change |= !made.is_empty();
            replaced.extend(made.into_iter().filter(|(k, _)| !drop_inst.contains(k)));
        }
    }

    if !any_change {
        return None;
    }

    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == meta.first_fn_inst {
            for c in &new_consts {
                out.extend_from_slice(c);
            }
        }
        if let Some(words) = replaced.get(&idx) {
            out.extend_from_slice(words);
        } else if !drop_inst.contains(&idx) {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    let mut cur = to_bytes(&out);
    if let Some(cleaned) = drop_dead_fabs(&cur) {
        cur = cleaned;
    }
    if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
        cur = cleaned;
    }
    Some(cur)
}

/// Drops dead undecorated `GLSL FAbs` instructions (which `guard_coalesce::pure_dce`
/// does not handle because `OpExtInst` is generally excluded).
fn drop_dead_fabs(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    if meta.glsl_id == 0 {
        return None;
    }
    let bound = (w[3] as usize).max(1) + 1;
    let mut uses = vec![0u32; bound];
    let mut def_at = vec![usize::MAX; bound];
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(&w, i);
        if i.op == OP_EXT_INST
            && o.len() == 5
            && o[2] == meta.glsl_id
            && o[3] == GLSL_FABS
            && (o[1] as usize) < bound
        {
            def_at[o[1] as usize] = idx;
        }
        let bump = |id: u32, uses: &mut [u32]| {
            if (id as usize) < bound {
                uses[id as usize] = uses[id as usize].saturating_add(1);
            }
        };
        match i.op {
            OP_LABEL | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_BRANCH | OP_NAME | OP_DECORATE
            | OP_DECORATE_ID | OP_DECORATE_STRING => {}
            OP_SWITCH | OP_BRANCH_CONDITIONAL => {
                if let Some(&id) = o.first() {
                    bump(id, &mut uses);
                }
            }
            OP_PHI => {
                for pair in o.get(2..).unwrap_or(&[]).chunks_exact(2) {
                    bump(pair[0], &mut uses);
                }
            }
            OP_COMPOSITE_EXTRACT | OP_LOAD => {
                if let Some(&id) = o.get(2) {
                    bump(id, &mut uses);
                }
            }
            OP_STORE => {
                for &id in o.iter().take(2) {
                    bump(id, &mut uses);
                }
            }
            OP_EXT_INST => {
                for &id in o.get(4..).unwrap_or(&[]) {
                    bump(id, &mut uses);
                }
            }
            OP_FUNCTION_CALL | OP_VARIABLE => {
                for &id in o.get(3..).unwrap_or(&[]) {
                    bump(id, &mut uses);
                }
            }
            _ => match defined_id_index(i.op as u16) {
                Some(Some(1)) => {
                    for &id in o.get(2..).unwrap_or(&[]) {
                        bump(id, &mut uses);
                    }
                }
                _ => {
                    for &id in o {
                        bump(id, &mut uses);
                    }
                }
            },
        }
    }
    let mut dead = vec![false; insts.len()];
    let mut work = VecDeque::new();
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(&w, i);
        if i.op == OP_EXT_INST
            && o.len() == 5
            && o[2] == meta.glsl_id
            && o[3] == GLSL_FABS
            && (o[1] as usize) < bound
            && uses[o[1] as usize] == 0
            && !meta.decorated.contains(&o[1])
        {
            work.push_back(idx);
        }
    }
    let mut any = false;
    while let Some(idx) = work.pop_front() {
        if dead[idx] {
            continue;
        }
        dead[idx] = true;
        any = true;
        let o = ops_of(&w, insts[idx]);
        let src = o[4] as usize;
        if src < bound && uses[src] > 0 {
            uses[src] -= 1;
            let s_idx = def_at[src];
            if uses[src] == 0 && s_idx != usize::MAX && !meta.decorated.contains(&o[4]) {
                work.push_back(s_idx);
            }
        }
    }
    if !any {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (idx, &i) in insts.iter().enumerate() {
        if !dead[idx] {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some(to_bytes(&out))
}
