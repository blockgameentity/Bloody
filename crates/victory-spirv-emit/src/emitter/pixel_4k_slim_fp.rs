//! Strictly `NoContraction`-safe FP, `FAbs`, `NMax`, `Fma`, and non-subnormal
//! `legacy_mul` optimizations for [`super::pixel_4k_slim`].
//!
//! Every rule here is bit-exact in IEEE-754 f32 (preserving NaNs, Infs, signed
//! zeros, and subnormals where applicable) and never alters any instruction
//! decorated with `NoContraction` when changing opcode/rounding form:
//! - `NMax(NMax(x, x), y) -> NMax(x, y)` and `NMin(NMax(x, x), y) -> NMin(x, y)`.
//! - `FAbs(FAbs(x)) -> FAbs(x)`, `FAbs(FNegate(x)) -> FAbs(x)`, `FNegate(FNegate(x)) -> x`.
//! - `Fma(-a, -b, c) -> Fma(a, b, c)`.
//! - Non-`NoContraction` `Fma(a, 1.0, c) -> FAdd(a, c)` (or `FSub(a, b)` when `c = -b`).
//! - `FAbs(x) < c` (finite `c > 0`) -> `x < c` when `x >= 0.0` (exact even for `NaN` and `-0.0`).
//! - `FAbs(x) < FLT_MIN` -> `x == 0.0` when `x` is proven non-subnormal
//!   (`ConvertSToF`, `ConvertUToF`, `RoundEven`, `Floor`, `Ceil`, `Trunc`,
//!   non-subnormal const, or `Select`/`Phi` thereof — bit-exact for ALL f32!).
//! - Non-`NoContraction` `legacy_mul` collapse when both factors are proven
//!   finite AND non-subnormal (`Select(cond, +0.0, FMul(a, b))` -> `Fma(a, b, +0.0)`).

use victory_spirv::det::HashMap;

use super::super::guard_spv::{encode, find_functions, to_words};
use super::ir::{
    GLSL_CEIL, GLSL_EXP2, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_FRACT, GLSL_INVERSE_SQRT,
    GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SQRT, GLSL_TRUNC, ModMeta, OP_CONVERT_STOF,
    OP_CONVERT_UTOF, OP_EXT_INST, OP_FADD, OP_FMUL, OP_FNEGATE, OP_FORD_EQ, OP_FORD_LT,
    OP_FSUB, OP_LOGICAL_OR, OP_PHI, OP_SELECT, build_cfg, rebuild_module, rewrite_inst,
    scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Default)]
pub(super) struct FpStats {
    pub(super) nmax_self: usize,
    pub(super) fabs_elim: usize,
    pub(super) fneg_elim: usize,
    pub(super) fma_one: usize,
    pub(super) fma_neg: usize,
    pub(super) legacy_dropped: usize,
}

#[derive(Clone, Copy, Default)]
struct FloatFacts {
    nonneg: bool,
    non_subnormal: bool,
    finite: bool,
}

fn is_pos_zero_f32(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32_bits.get(&id).is_some_and(|&b| b == 0)
}

fn is_one_f32(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32_bits.get(&id).is_some_and(|&b| b == 1.0f32.to_bits())
}

fn is_flt_min_f32(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32_bits
        .get(&id)
        .is_some_and(|&b| b == f32::MIN_POSITIVE.to_bits())
}

fn is_finite_pos_f32(id: u32, meta: &ModMeta) -> bool {
    meta.is_f32_const(id).is_some_and(|v| v.is_finite() && v > 0.0)
}

fn is_finite_nonzero_normal_const(id: u32, meta: &ModMeta) -> bool {
    meta.is_f32_const(id)
        .is_some_and(|v| v.is_finite() && v.abs() >= f32::MIN_POSITIVE)
}

fn facts_of_const(v: f32) -> FloatFacts {
    FloatFacts {
        nonneg: v >= 0.0,
        non_subnormal: !v.is_subnormal(),
        finite: v.is_finite(),
    }
}

fn join_facts(a: FloatFacts, b: FloatFacts) -> FloatFacts {
    FloatFacts {
        nonneg: a.nonneg && b.nonneg,
        non_subnormal: a.non_subnormal && b.non_subnormal,
        finite: a.finite && b.finite,
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FpStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.glsl_id == 0 || meta.f32_ty == 0 || meta.bool_ty == 0 || meta.first_fn >= insts.len() {
        return None;
    }
    let zero_f32_id = meta
        .const_f32_bits
        .iter()
        .find_map(|(&id, &b)| (b == 0).then_some(id))
        .unwrap_or(0);
    let fns = find_functions(&insts);
    let mut stats = FpStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    for &(fstart, fend) in &fns {
        let (mut header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let cfg = build_cfg(&blocks);
        let mut facts: HashMap<u32, FloatFacts> = HashMap::default();
        for (&id, &bits) in &meta.const_f32_bits {
            facts.insert(id, facts_of_const(f32::from_bits(bits)));
        }

        // Two RPO passes to propagate FloatFacts through selects/phis/clamps.
        for _ in 0..2 {
            for &bi in &cfg.rpo {
                for ins in &blocks[bi].insts {
                    let op = ins[0] & 0xffff;
                    let res = match op {
                        OP_CONVERT_UTOF if ins.len() == 4 && ins[1] == meta.f32_ty => {
                            (ins[2], FloatFacts { nonneg: true, non_subnormal: true, finite: true })
                        }
                        OP_CONVERT_STOF if ins.len() == 4 && ins[1] == meta.f32_ty => {
                            (ins[2], FloatFacts { nonneg: false, non_subnormal: true, finite: true })
                        }
                        OP_FNEGATE if ins.len() == 4 && ins[1] == meta.f32_ty => {
                            let f = facts.get(&ins[3]).copied().unwrap_or_default();
                            (ins[2], FloatFacts { nonneg: false, non_subnormal: f.non_subnormal, finite: f.finite })
                        }
                        OP_EXT_INST if ins.len() >= 6 && ins[1] == meta.f32_ty && ins[3] == meta.glsl_id => {
                            let ext = ins[4];
                            match ext {
                                GLSL_FABS if ins.len() == 6 => {
                                    let f = facts.get(&ins[5]).copied().unwrap_or_default();
                                    (ins[2], FloatFacts { nonneg: true, non_subnormal: f.non_subnormal, finite: f.finite })
                                }
                                GLSL_SQRT | GLSL_EXP2 if ins.len() == 6 => {
                                    (ins[2], FloatFacts { nonneg: true, non_subnormal: false, finite: false })
                                }
                                GLSL_FRACT if ins.len() == 6 => {
                                    (ins[2], FloatFacts { nonneg: true, non_subnormal: false, finite: true })
                                }
                                GLSL_INVERSE_SQRT if ins.len() == 6 => {
                                    (ins[2], FloatFacts { nonneg: true, non_subnormal: false, finite: false })
                                }
                                GLSL_ROUND_EVEN | GLSL_TRUNC | GLSL_FLOOR | GLSL_CEIL if ins.len() == 6 => {
                                    let f = facts.get(&ins[5]).copied().unwrap_or_default();
                                    (ins[2], FloatFacts { nonneg: f.nonneg, non_subnormal: true, finite: f.finite })
                                }
                                GLSL_NMAX if ins.len() == 7 => {
                                    let fa = facts.get(&ins[5]).copied().unwrap_or_default();
                                    let fb = facts.get(&ins[6]).copied().unwrap_or_default();
                                    (ins[2], FloatFacts {
                                        nonneg: fa.nonneg || fb.nonneg,
                                        non_subnormal: fa.non_subnormal && fb.non_subnormal,
                                        finite: fa.finite && fb.finite,
                                    })
                                }
                                GLSL_NMIN if ins.len() == 7 => {
                                    let fa = facts.get(&ins[5]).copied().unwrap_or_default();
                                    let fb = facts.get(&ins[6]).copied().unwrap_or_default();
                                    (ins[2], FloatFacts {
                                        nonneg: fa.nonneg && fb.nonneg,
                                        non_subnormal: fa.non_subnormal && fb.non_subnormal,
                                        finite: fa.finite || fb.finite,
                                    })
                                }
                                _ => continue,
                            }
                        }
                        OP_SELECT if ins.len() == 6 && ins[1] == meta.f32_ty => {
                            let fa = facts.get(&ins[4]).copied().unwrap_or_default();
                            let fb = facts.get(&ins[5]).copied().unwrap_or_default();
                            (ins[2], join_facts(fa, fb))
                        }
                        OP_PHI if ins.len() >= 5 && ins[1] == meta.f32_ty => {
                            let mut acc = facts.get(&ins[3]).copied().unwrap_or_default();
                            for &v in ins[5..].iter().step_by(2) {
                                acc = join_facts(acc, facts.get(&v).copied().unwrap_or_default());
                            }
                            (ins[2], acc)
                        }
                        _ => continue,
                    };
                    facts.insert(res.0, res.1);
                }
            }
        }

        // Gather local defs for pattern matching.
        let mut nmax_self_src: HashMap<u32, u32> = HashMap::default();
        let mut fabs_src: HashMap<u32, u32> = HashMap::default();
        let mut fneg_src: HashMap<u32, u32> = HashMap::default();
        let mut eq_zero_of: HashMap<u32, u32> = HashMap::default();
        let mut lt_flt_min_of: HashMap<u32, u32> = HashMap::default();
        let mut or_pair: HashMap<u32, (u32, u32)> = HashMap::default();
        let mut fmul_pair: HashMap<u32, (u32, u32)> = HashMap::default();
        let mut fma_zero_pair: HashMap<u32, (u32, u32)> = HashMap::default();
        let mut repl: HashMap<u32, u32> = HashMap::default();
        let mut fn_changed = false;

        for &bi in &cfg.rpo {
            let mut kept = Vec::with_capacity(blocks[bi].insts.len());
            for mut ins in blocks[bi].insts.drain(..) {
                if !repl.is_empty() {
                    rewrite_inst(&mut ins, &repl);
                }
                let op = ins[0] & 0xffff;
                let res_id = if ins.len() >= 3 { ins[2] } else { 0 };
                let is_nc = res_id != 0 && meta.no_contraction.contains(&res_id);

                // Track patterns before mutating.
                match op {
                    OP_FNEGATE if ins.len() == 4 => {
                        fneg_src.insert(res_id, ins[3]);
                    }
                    OP_FORD_EQ if ins.len() == 5 => {
                        if is_pos_zero_f32(ins[4], &meta) {
                            eq_zero_of.insert(res_id, ins[3]);
                        } else if is_pos_zero_f32(ins[3], &meta) {
                            eq_zero_of.insert(res_id, ins[4]);
                        }
                    }
                    OP_LOGICAL_OR if ins.len() == 5 => {
                        or_pair.insert(res_id, (ins[3], ins[4]));
                    }
                    OP_FMUL if ins.len() == 5 && ins[1] == meta.f32_ty => {
                        fmul_pair.insert(res_id, (ins[3], ins[4]));
                    }
                    OP_EXT_INST if ins.len() == 6 && ins[3] == meta.glsl_id && ins[4] == GLSL_FABS => {
                        fabs_src.insert(res_id, ins[5]);
                    }
                    OP_EXT_INST if ins.len() == 7 && ins[3] == meta.glsl_id && ins[4] == GLSL_NMAX && ins[5] == ins[6] => {
                        nmax_self_src.insert(res_id, ins[5]);
                    }
                    OP_EXT_INST if ins.len() == 8 && ins[3] == meta.glsl_id && ins[4] == GLSL_FMA && is_pos_zero_f32(ins[7], &meta) => {
                        fma_zero_pair.insert(res_id, (ins[5], ins[6]));
                    }
                    _ => {}
                }

                // 1. FNegate(FNegate(x)) -> x (bit-exact)
                if op == OP_FNEGATE && ins.len() == 4
                    && let Some(&orig) = fneg_src.get(&ins[3])
                {
                    repl.insert(res_id, orig);
                    stats.fneg_elim += 1;
                    fn_changed = true;
                    continue;
                }

                // 2. FAbs(FAbs(x)) -> FAbs(x); FAbs(FNegate(x)) -> FAbs(x)
                if op == OP_EXT_INST && ins.len() == 6 && ins[3] == meta.glsl_id && ins[4] == GLSL_FABS {
                    let src = ins[5];
                    if fabs_src.contains_key(&src) {
                        repl.insert(res_id, src);
                        stats.fabs_elim += 1;
                        fn_changed = true;
                        continue;
                    }
                    if let Some(&orig) = fneg_src.get(&src) {
                        ins[5] = orig;
                        fabs_src.insert(res_id, orig);
                        stats.fabs_elim += 1;
                        fn_changed = true;
                    }
                }

                // 3. NMax(NMax(x, x), y) -> NMax(x, y) and NMin(NMax(x, x), y) -> NMin(x, y)
                if op == OP_EXT_INST && ins.len() == 7 && ins[3] == meta.glsl_id
                    && (ins[4] == GLSL_NMAX || ins[4] == GLSL_NMIN)
                {
                    let mut touched = false;
                    if let Some(&orig) = nmax_self_src.get(&ins[5]) {
                        ins[5] = orig;
                        touched = true;
                    }
                    if let Some(&orig) = nmax_self_src.get(&ins[6]) {
                        ins[6] = orig;
                        touched = true;
                    }
                    if touched {
                        stats.nmax_self += 1;
                        fn_changed = true;
                    }
                    if ins[4] == GLSL_NMAX && ins[5] == ins[6] {
                        nmax_self_src.insert(res_id, ins[5]);
                    }
                }

                // 4. Fma(-a, -b, c) -> Fma(a, b, c) (bit-exact)
                //    Non-NC Fma(a, 1.0, c) -> FAdd(a, c) or FSub(a, b) if c == -b.
                if op == OP_EXT_INST && ins.len() == 8 && ins[3] == meta.glsl_id && ins[4] == GLSL_FMA {
                    let (a, b, c) = (ins[5], ins[6], ins[7]);
                    if let (Some(&oa), Some(&ob)) = (fneg_src.get(&a), fneg_src.get(&b)) {
                        ins[5] = oa;
                        ins[6] = ob;
                        stats.fma_neg += 1;
                        fn_changed = true;
                    } else if !is_nc && (is_one_f32(a, &meta) || is_one_f32(b, &meta)) {
                        let x = if is_one_f32(a, &meta) { b } else { a };
                        if let Some(&neg_x) = fneg_src.get(&c) {
                            ins = encode(OP_FSUB, &[ins[1], res_id, x, neg_x]);
                        } else {
                            ins = encode(OP_FADD, &[ins[1], res_id, x, c]);
                        }
                        stats.fma_one += 1;
                        fn_changed = true;
                    }
                }

                // 5. FOrdLessThan(FAbs(x), c)
                //    - if c == FLT_MIN and x is proven non-subnormal: FOrdEqual(x, +0.0) (bit-exact!)
                //    - else if c is finite > 0 and x is proven nonneg (incl. -0.0/NaN): FOrdLessThan(x, c)
                if op == OP_FORD_LT && ins.len() == 5 {
                    let (lhs, rhs) = (ins[3], ins[4]);
                    if let Some(&x) = fabs_src.get(&lhs) {
                        let fx = facts.get(&x).copied().unwrap_or_default();
                        if is_flt_min_f32(rhs, &meta) && fx.non_subnormal && zero_f32_id != 0 {
                            ins = encode(OP_FORD_EQ, &[ins[1], res_id, x, zero_f32_id]);
                            eq_zero_of.insert(res_id, x);
                            lt_flt_min_of.insert(res_id, x);
                            stats.fabs_elim += 1;
                            fn_changed = true;
                        } else if is_finite_pos_f32(rhs, &meta) && fx.nonneg {
                            ins[3] = x;
                            if is_flt_min_f32(rhs, &meta) {
                                lt_flt_min_of.insert(res_id, x);
                            }
                            stats.fabs_elim += 1;
                            fn_changed = true;
                        } else if is_flt_min_f32(rhs, &meta) {
                            lt_flt_min_of.insert(res_id, x);
                        }
                    } else if is_flt_min_f32(rhs, &meta) {
                        let fl = facts.get(&lhs).copied().unwrap_or_default();
                        if fl.nonneg {
                            lt_flt_min_of.insert(res_id, lhs);
                        }
                    }
                }

                // 6. Collapse non-NC legacy_mul Select(cond, +0.0, FMul|Fma(a, b, +0.0))
                //    when both factors are finite and non-subnormal.
                if op == OP_SELECT
                    && ins.len() == 6
                    && ins[1] == meta.f32_ty
                    && !is_nc
                    && is_pos_zero_f32(ins[4], &meta)
                {
                    let (cond, zero_id, prod_id) = (ins[3], ins[4], ins[5]);
                    let prod = fma_zero_pair
                        .get(&prod_id)
                        .copied()
                        .map(|p| (p, true))
                        .or_else(|| {
                            (!meta.no_contraction.contains(&prod_id))
                                .then(|| fmul_pair.get(&prod_id).copied().map(|p| (p, false)))
                                .flatten()
                        });
                    if let Some(((a, b), is_fma_zero)) = prod {
                        let fa = facts.get(&a).copied().unwrap_or_default();
                        let fb = facts.get(&b).copied().unwrap_or_default();
                        let both_finite_normal = fa.finite && fa.non_subnormal && fb.finite && fb.non_subnormal;
                        let guards_ab = cond_guards_pair(
                            cond,
                            a,
                            b,
                            &meta,
                            &eq_zero_of,
                            &lt_flt_min_of,
                            &or_pair,
                        );
                        if both_finite_normal && guards_ab {
                            if is_fma_zero {
                                repl.insert(res_id, prod_id);
                                stats.legacy_dropped += 1;
                                fn_changed = true;
                                continue;
                            } else {
                                ins = encode(
                                    OP_EXT_INST,
                                    &[ins[1], res_id, meta.glsl_id, GLSL_FMA, a, b, zero_id],
                                );
                                fma_zero_pair.insert(res_id, (a, b));
                                stats.legacy_dropped += 1;
                                fn_changed = true;
                            }
                        }
                    }
                }

                kept.push(ins);
            }
            blocks[bi].insts = kept;
        }

        if fn_changed {
            for h in &mut header {
                rewrite_inst(h, &repl);
            }
            for b in &mut blocks {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &repl);
                }
            }
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}

fn cond_guards_pair(
    cond: u32,
    a: u32,
    b: u32,
    meta: &ModMeta,
    eq_zero_of: &HashMap<u32, u32>,
    lt_flt_min_of: &HashMap<u32, u32>,
    or_pair: &HashMap<u32, (u32, u32)>,
) -> bool {
    let guards_one = |c: u32, x: u32| -> bool {
        eq_zero_of.get(&c).copied() == Some(x) || lt_flt_min_of.get(&c).copied() == Some(x)
    };
    if let Some(&(l, r)) = or_pair.get(&cond) {
        return (guards_one(l, a) && guards_one(r, b))
            || (guards_one(l, b) && guards_one(r, a));
    }
    // Single-sided guard when the other operand is a finite non-zero normal constant.
    (guards_one(cond, a) && is_finite_nonzero_normal_const(b, meta))
        || (guards_one(cond, b) && is_finite_nonzero_normal_const(a, meta))
}
