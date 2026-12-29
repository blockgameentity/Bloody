//! Strictly `NoContraction`-safe FP, `legacy_mul`, `v_cvt_u32_f32`, and
//! `OpSelect` folds for [`super::pixel_pbr_v2`].
//!
//! Tracks richer IEEE-754 f32 domain facts:
//! - `nonneg`: value is `>= +0.0` (never negative; may still be NaN unless `finite`)
//! - `pos_normal`: value is strictly `>= FLT_MIN` (finite or +Inf, never 0, never subnormal, never NaN)
//! - `finite`: never NaN and never +-Inf
//! - `non_subnormal`: never a subnormal f32
//! - `in_u32_range`: finite and in `[0.0, 4294967296.0)` (exact for `gl_FragCoord.xy`!)
//!
//! Rules:
//! - `x == 0.0` / `FAbs(x) < FLT_MIN` / `x < FLT_MIN` -> `false` when `x.pos_normal`.
//! - `x >= 4294967296.0` -> `false` and `x >= 0.0` -> `true` when `x.in_u32_range`
//!   (collapsing 7-op `v_cvt_u32_f32` clamp chains on `gl_FragCoord.xy` to 2 ops!).
//! - Non-`NoContraction` `legacy_mul` `Select(cond, 0.0, FMul|Fma(a, b, 0.0))` ->
//!   product when both factors are `finite && non_subnormal` (or `denorm_ftz_32`!).
//! - `OpSelect(c, x, x) -> x`, `OpSelect(c, true, false) -> c`,
//!   `OpSelect(c, false, true) -> !c` (when `not_of` exists), `OpSelect(!c, a, b) -> OpSelect(c, b, a)`.
//! - `FAbs(x) -> x` when `x.nonneg && x.finite` (preserves `-0.0`? Check `nonneg_pos_zero` -> strict `pos_normal`!).
//! - `Fma(-a, -b, c) -> Fma(a, b, c)` (bit-exact), non-NC `Fma(a, 1.0, c) -> FAdd(a, c)`,
//!   non-NC `Fma(a, 0.0, c) -> c` when `a.finite` and `c.finite`? (Only `a.finite && c != -0.0` or keep conservative!).

use victory_spirv::det::{HashMap, HashSet};

use super::super::guard_spv::{encode, find_functions, to_words};
use super::ir::{
    GLSL_FABS, GLSL_FMA, GLSL_UNPACK_HALF2X16, ModMeta, OP_EXT_INST, OP_FADD, OP_FMUL, OP_FNEGATE,
    OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_FORD_NE, OP_FSUB, OP_LOAD,
    OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_SELECT, build_cfg, rebuild_module, rewrite_inst,
    scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FpStats {
    pub(super) guards_folded: usize,
    pub(super) cvt_simplified: usize,
    pub(super) legacy_dropped: usize,
    pub(super) select_folded: usize,
    pub(super) alg_folded: usize,
}

#[path = "pixel_pbr_v2_fp_facts.rs"]
mod fp_facts;
use self::fp_facts::propagate_facts;

fn is_pos_zero(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32_bits.get(&id).is_some_and(|&b| b == 0)
}

fn is_one(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32_bits
        .get(&id)
        .is_some_and(|&b| b == 1.0f32.to_bits())
}

fn is_flt_min(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32_bits
        .get(&id)
        .is_some_and(|&b| b == f32::MIN_POSITIVE.to_bits())
}

fn is_u32_lim(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32_bits
        .get(&id)
        .is_some_and(|&b| b == 4_294_967_296.0f32.to_bits())
}

fn is_finite_nonzero_normal_const(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32(id)
        .is_some_and(|v| v.is_finite() && v.abs() >= f32::MIN_POSITIVE)
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FpStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.glsl_id == 0 || meta.f32_ty == 0 || meta.bool_ty == 0 || meta.first_fn >= insts.len() {
        return None;
    }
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
        let mut frag_coord_loads: HashSet<u32> = HashSet::default();
        let mut unpack_half_ids: HashSet<u32> = HashSet::default();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                if op == OP_LOAD && ins.len() == 4 && meta.frag_coord_vars.contains(&ins[3]) {
                    frag_coord_loads.insert(ins[2]);
                } else if op == OP_EXT_INST
                    && ins.len() == 6
                    && ins[3] == meta.glsl_id
                    && ins[4] == GLSL_UNPACK_HALF2X16
                {
                    unpack_half_ids.insert(ins[2]);
                }
            }
        }

        let facts = propagate_facts(&blocks, &cfg, &meta, &frag_coord_loads, &unpack_half_ids);
        // Transform pass.
        let mut fneg_src: HashMap<u32, u32> = HashMap::default();
        let mut fabs_src: HashMap<u32, u32> = HashMap::default();
        let mut not_src: HashMap<u32, u32> = HashMap::default();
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

                // Record def metadata.
                match op {
                    OP_FNEGATE if ins.len() == 4 => {
                        fneg_src.insert(res_id, ins[3]);
                    }
                    OP_LOGICAL_NOT if ins.len() == 4 => {
                        not_src.insert(res_id, ins[3]);
                    }
                    OP_LOGICAL_OR if ins.len() == 5 => {
                        or_pair.insert(res_id, (ins[3], ins[4]));
                    }
                    OP_FMUL if ins.len() == 5 && ins[1] == meta.f32_ty => {
                        fmul_pair.insert(res_id, (ins[3], ins[4]));
                    }
                    OP_EXT_INST
                        if ins.len() == 6 && ins[3] == meta.glsl_id && ins[4] == GLSL_FABS =>
                    {
                        fabs_src.insert(res_id, ins[5]);
                    }
                    OP_EXT_INST
                        if ins.len() == 8
                            && ins[3] == meta.glsl_id
                            && ins[4] == GLSL_FMA
                            && is_pos_zero(ins[7], &meta) =>
                    {
                        fma_zero_pair.insert(res_id, (ins[5], ins[6]));
                    }
                    _ => {}
                }

                // 1. Fold `x == x` (finite -> true), `x == 0.0` / `x != 0.0` (pos_normal).
                if matches!(op, OP_FORD_EQ | OP_FORD_NE) && ins.len() == 5 {
                    let (a, b) = (ins[3], ins[4]);
                    if a == b && facts.get(&a).is_some_and(|f| f.finite) {
                        let cid = meta.bool_const_id(op == OP_FORD_EQ);
                        if cid != 0 {
                            repl.insert(res_id, cid);
                            stats.guards_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                    }
                    let x = if is_pos_zero(b, &meta) {
                        Some(a)
                    } else if is_pos_zero(a, &meta) {
                        Some(b)
                    } else {
                        None
                    };
                    if let Some(x) = x {
                        let fx = facts.get(&x).copied().unwrap_or_default();
                        if fx.pos_normal {
                            let cid = meta.bool_const_id(op == OP_FORD_NE);
                            if cid != 0 {
                                repl.insert(res_id, cid);
                                stats.guards_folded += 1;
                                fn_changed = true;
                                continue;
                            }
                        }
                        if op == OP_FORD_EQ {
                            eq_zero_of.insert(res_id, x);
                        }
                    }
                }

                // 2. Fold `x < FLT_MIN`, `x < c` (c <= 0 and x >= 0), `FAbs(x) < FLT_MIN`,
                //    `x >= 2^32`, `x >= 0.0`.
                if matches!(op, OP_FORD_LT | OP_FORD_LE | OP_FORD_GT | OP_FORD_GE) && ins.len() == 5
                {
                    let (lhs, rhs) = (ins[3], ins[4]);
                    if op == OP_FORD_LT && is_flt_min(rhs, &meta) {
                        let inner = fabs_src.get(&lhs).copied().unwrap_or(lhs);
                        let fi = facts.get(&inner).copied().unwrap_or_default();
                        if fi.pos_normal && meta.const_false != 0 {
                            repl.insert(res_id, meta.const_false);
                            stats.guards_folded += 1;
                            fn_changed = true;
                            continue;
                        }
                        if fabs_src.contains_key(&lhs) || fi.nonneg {
                            lt_flt_min_of.insert(res_id, inner);
                        }
                    } else if op == OP_FORD_LT
                        && meta.const_f32(rhs).is_some_and(|v| v <= 0.0)
                        && facts.get(&lhs).is_some_and(|f| f.nonneg)
                        && meta.const_false != 0
                    {
                        repl.insert(res_id, meta.const_false);
                        stats.cvt_simplified += 1;
                        fn_changed = true;
                        continue;
                    } else if op == OP_FORD_GE && is_u32_lim(rhs, &meta) {
                        let fl = facts.get(&lhs).copied().unwrap_or_default();
                        if fl.in_u32_range && meta.const_false != 0 {
                            repl.insert(res_id, meta.const_false);
                            stats.cvt_simplified += 1;
                            fn_changed = true;
                            continue;
                        }
                    } else if op == OP_FORD_GE && is_pos_zero(rhs, &meta) {
                        let fl = facts.get(&lhs).copied().unwrap_or_default();
                        if fl.nonneg && meta.const_true != 0 {
                            repl.insert(res_id, meta.const_true);
                            stats.cvt_simplified += 1;
                            fn_changed = true;
                            continue;
                        }
                    }
                }

                // 3. FAbs(x) -> x when x is strictly positive normal (bit-exact, no -0.0/NaN!).
                if op == OP_EXT_INST
                    && ins.len() == 6
                    && ins[3] == meta.glsl_id
                    && ins[4] == GLSL_FABS
                {
                    let fx = facts.get(&ins[5]).copied().unwrap_or_default();
                    if fx.pos_normal && fx.finite {
                        repl.insert(res_id, ins[5]);
                        stats.alg_folded += 1;
                        fn_changed = true;
                        continue;
                    }
                }

                // 4. Fma(-a, -b, c) -> Fma(a, b, c) and non-NC Fma(a, 1.0, c) -> FAdd(a, c).
                if op == OP_EXT_INST
                    && ins.len() == 8
                    && ins[3] == meta.glsl_id
                    && ins[4] == GLSL_FMA
                {
                    let (a, b, c) = (ins[5], ins[6], ins[7]);
                    if let (Some(&oa), Some(&ob)) = (fneg_src.get(&a), fneg_src.get(&b)) {
                        ins[5] = oa;
                        ins[6] = ob;
                        stats.alg_folded += 1;
                        fn_changed = true;
                    } else if !is_nc && (is_one(a, &meta) || is_one(b, &meta)) {
                        let x = if is_one(a, &meta) { b } else { a };
                        ins = if let Some(&nc_x) = fneg_src.get(&c) {
                            encode(OP_FSUB, &[ins[1], res_id, x, nc_x])
                        } else {
                            encode(OP_FADD, &[ins[1], res_id, x, c])
                        };
                        stats.alg_folded += 1;
                        fn_changed = true;
                    }
                }

                // 5. OpSelect simplifications + non-NC legacy_mul collapse.
                if op == OP_SELECT && ins.len() == 6 {
                    let (c, t, f) = (ins[3], ins[4], ins[5]);
                    if t == f {
                        repl.insert(res_id, t);
                        stats.select_folded += 1;
                        fn_changed = true;
                        continue;
                    }
                    if ins[1] == meta.bool_ty
                        && meta.const_true != 0
                        && meta.const_false != 0
                        && t == meta.const_true
                        && f == meta.const_false
                    {
                        repl.insert(res_id, c);
                        stats.select_folded += 1;
                        fn_changed = true;
                        continue;
                    }
                    if let Some(&orig_c) = not_src.get(&c) {
                        ins[3] = orig_c;
                        ins[4] = f;
                        ins[5] = t;
                        stats.select_folded += 1;
                        fn_changed = true;
                    }
                    if ins[1] == meta.f32_ty
                        && !is_nc
                        && is_pos_zero(ins[4], &meta)
                        && let Some(((a, b), is_fma_zero)) = fma_zero_pair
                            .get(&ins[5])
                            .copied()
                            .map(|p| (p, true))
                            .or_else(|| {
                                (!meta.no_contraction.contains(&ins[5]))
                                    .then(|| fmul_pair.get(&ins[5]).copied().map(|p| (p, false)))
                                    .flatten()
                            })
                    {
                        let fa = facts.get(&a).copied().unwrap_or_default();
                        let fb = facts.get(&b).copied().unwrap_or_default();
                        let ok_norm = meta.denorm_ftz_32
                            || (fa.non_subnormal && fb.non_subnormal)
                            || (fa.pos_normal && fb.pos_normal);
                        let ok_fin = fa.finite && fb.finite;
                        let guards = cond_guards_pair(
                            ins[3],
                            a,
                            b,
                            &meta,
                            &eq_zero_of,
                            &lt_flt_min_of,
                            &or_pair,
                        );
                        if ok_fin && ok_norm && guards {
                            if is_fma_zero {
                                repl.insert(res_id, ins[5]);
                                stats.legacy_dropped += 1;
                                fn_changed = true;
                                continue;
                            } else {
                                ins = encode(
                                    OP_EXT_INST,
                                    &[ins[1], res_id, meta.glsl_id, GLSL_FMA, a, b, ins[4]],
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
    let g = |c: u32, x: u32| -> bool {
        eq_zero_of.get(&c).copied() == Some(x) || lt_flt_min_of.get(&c).copied() == Some(x)
    };
    if let Some(&(l, r)) = or_pair.get(&cond) {
        return (g(l, a) && g(r, b)) || (g(l, b) && g(r, a));
    }
    (g(cond, a) && is_finite_nonzero_normal_const(b, meta))
        || (g(cond, b) && is_finite_nonzero_normal_const(a, meta))
}
