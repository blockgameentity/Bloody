//! `VICTORY_LEGACY_MUL_FINITE=1` (default off; keyed in both shader caches):
//! late, 100% sound SPIR-V finiteness/interval dataflow pass that eliminates
//! `v_mul_legacy_f32` zero-test guards (`Select(|a| < 2^-126 || |b| < 2^-126, +0.0, a * b)`
//! and `OpFOrdEqual(x, +0.0)` forms) across ALL shader stages after every other
//! pass has exposed constants, phis, selects, and vector extracts.
//!
//! Soundness (against RDNA2 `v_mul_legacy_f32` and the emitter's exact expansion,
//! reusing [`super::finite_flow::Domain`] and [`super::finite_flow_int::IntInfo`]):
//! - **Both non-zero normal** (`!a.may_zero_or_denorm && !b.may_zero_or_denorm`):
//!   both zero tests are strictly `false` (even for `NaN`/`Inf`). Collapses to
//!   the raw `OpFMul` (or `Fma`).
//! - **Both finite** (`a.is_finite() && b.is_finite()`): `0 * Inf` / `0 * NaN`
//!   cannot occur. Collapses to `Fma(a, b, +0.0)` (exact on FTZ hosts: RTX 4090
//!   `FFMA.FTZ`, RADV/Intel `DenormFlushToZero 32`, and `ARCHDIFF_HOST_FTZ=1`).
//! - **One side finite & non-zero normal**: `f * NaN = NaN`, `f * Inf = Inf`,
//!   `fma(f, +-0/denorm, +0.0) = +0.0`. Collapses to `Fma(a, b, +0.0)`.
//! - **Floored reader**: every reader answers `NaN` as `+0.0`. Collapses to
//!   `Fma(a, b, +0.0)`.
//! - **One side finite (may be zero)**: keeps only the finite factor's own test;
//!   simplifies it to `!c`/`c` for `OpSelect(c, nz_norm, +-0.0)`, or to
//!   `OpFOrdEqual(f, +0.0)` when the factor can never be a nonzero subnormal.
//! - **Standalone zero tests**: folds `|x| < 2^-126` / `x == 0.0` to `false` when
//!   `!x.may_zero_or_denorm`, to `!c`/`c` for `OpSelect(c, nz_norm, +-0.0)`, or
//!   from `|x| < 2^-126` to `x == 0.0` when `x` cannot be a nonzero subnormal.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

#[path = "legacy_mul_finite_dom.rs"]
mod dom;
#[path = "legacy_mul_finite_match.rs"]
pub(super) mod matcher;

use self::dom::{ModFacts, analyze};
use self::matcher::{Ctx, GLSL_FMA, LegacyProduct};
use super::compute_opt::visit_value_uses;
use super::finite_flow::Domain;
use super::finite_flow_spv::drop_dead_fabs;
use super::guard_spv::{
    OP_BITCAST, OP_CONSTANT, OP_COPY_OBJECT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_EXT_INST, OP_FORD_LT, OP_SELECT, OP_SWITCH, def_id, encode, find_functions, in_order,
    ops_of, scan_meta, to_bytes, to_words,
};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const GLSL_FABS: u32 = 4;
const GLSL_UNPACK_HALF2X16: u32 = 62;

/// Whether `VICTORY_LEGACY_MUL_FINITE` is enabled (default on; `=0|off|false` disables).
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_LEGACY_MUL_FINITE").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    })
}

/// Applies [`run`] in place when `VICTORY_LEGACY_MUL_FINITE=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// Runs the pass on raw SPIR-V bytes. Returns `Some(new_bytes)` if modified.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.glsl_id == 0 || meta.first_fn_inst >= insts.len() {
        return None;
    }
    let (mut f32_ty, mut u32_ty, mut i32_ty) = (0u32, 0u32, 0u32);
    let (mut true_id, mut zero_f32_id) = (0u32, 0u32);
    let mut vec_f32_len: HashMap<u32, u8> = HashMap::new();
    let mut type_of: HashMap<u32, u32> = HashMap::new();
    let mut const_f32: HashMap<u32, u32> = HashMap::new();
    let mut const_int: HashMap<u32, u32> = HashMap::new();
    let mut bc_src: HashMap<u32, u32> = HashMap::new();
    let mut copy_src: HashMap<u32, u32> = HashMap::new();
    let mut fabs_src: HashMap<u32, u32> = HashMap::new();
    let mut unpack_half: HashMap<u32, u32> = HashMap::new();
    let mut other_dec: HashSet<u32> = HashSet::new();

    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => f32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => i32_ty = o[0],
            OP_TYPE_VECTOR if o.len() == 3 && f32_ty != 0 && o[1] == f32_ty && (2..=4).contains(&o[2]) => {
                vec_f32_len.insert(o[0], o[2] as u8);
            }
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == meta.bool_ty => true_id = o[1],
            OP_DECORATE if o.len() >= 2 && o[1] != Decoration::NoContraction as u32 => {
                other_dec.insert(o[0]);
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                other_dec.insert(o[0]);
            }
            _ => {}
        }
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
            type_of.insert(o[1], o[0]);
        }
    }
    if f32_ty == 0 {
        return None;
    }
    const_int.extend(&meta.const_u32);
    const_int.extend(&meta.const_i32_bits);
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT if o.len() == 3 && o[0] == f32_ty => {
                type_of.insert(o[1], f32_ty);
                const_f32.insert(o[1], o[2]);
                if o[2] == 0 && zero_f32_id == 0 {
                    zero_f32_id = o[1];
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 && o[0] == f32_ty => {
                type_of.insert(o[1], f32_ty);
                const_f32.insert(o[1], 0);
                if zero_f32_id == 0 {
                    zero_f32_id = o[1];
                }
            }
            OP_CONSTANT_NULL
                if o.len() == 2 && ((u32_ty != 0 && o[0] == u32_ty) || (i32_ty != 0 && o[0] == i32_ty)) =>
            {
                type_of.insert(o[1], o[0]);
                const_int.insert(o[1], 0);
            }
            OP_COPY_OBJECT if o.len() == 3 => {
                copy_src.insert(o[1], o[2]);
            }
            OP_BITCAST if o.len() == 3 => {
                bc_src.insert(o[1], o[2]);
            }
            OP_EXT_INST if o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_FABS && o[0] == f32_ty => {
                fabs_src.insert(o[1], o[4]);
            }
            OP_EXT_INST if o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_UNPACK_HALF2X16 => {
                unpack_half.insert(o[1], o[4]);
            }
            _ => {}
        }
    }

    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let facts = ModFacts {
        f32_ty,
        u32_ty,
        i32_ty,
        glsl_id: meta.glsl_id,
        true_id,
        false_id: meta.false_id,
        vec_f32_len: &vec_f32_len,
        type_of: &type_of,
        const_f32: &const_f32,
        const_int: &const_int,
        copy_src: &copy_src,
        bc_src: &bc_src,
        unpack_half: &unpack_half,
    };

    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut strip_nc_ids: HashSet<u32> = HashSet::new();
    let mut any_change = false;

    for (fstart, fend) in fns {
        if !insts[fstart..=fend]
            .iter()
            .all(|i| i.op == OP_SWITCH || defined_id_index(i.op as u16).is_some())
        {
            continue;
        }
        let mut def: HashMap<u32, usize> = HashMap::new();
        let mut users: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut ok_uses = true;
        for (k, &i) in insts.iter().enumerate().take(fend).skip(fstart) {
            let o = ops_of(&w, i);
            if !visit_value_uses(i.op as u16, o, |x| users.entry(x).or_default().push(k)) {
                ok_uses = false;
                break;
            }
            if let Some(id) = def_id(&w, i) {
                def.insert(id, k);
            }
        }
        if !ok_uses {
            continue;
        }
        let Some(analysis) = analyze(&w, &insts, (fstart, fend), &facts) else {
            continue;
        };
        let get_d = |id: u32| -> Domain {
            if let Some(&b) = const_f32.get(&id) {
                return Domain::from_bits(b);
            }
            let r = facts.resolve_f32(id);
            const_f32
                .get(&r)
                .map_or_else(|| analysis.dom.get(&r).copied().unwrap_or(Domain::TOP), |&b| Domain::from_bits(b))
        };

        let cx = Ctx {
            w: &w,
            insts: &insts,
            f32_ty,
            bool_ty: meta.bool_ty,
            glsl_id: meta.glsl_id,
            const_f32: &const_f32,
            def: &def,
            users: &users,
        };
        let mut products: HashMap<u32, LegacyProduct> = HashMap::new();
        #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
            let (i, o) = (insts[idx], ops_of(&w, insts[idx]));
            if i.op == OP_SELECT
                && o.len() == 5
                && o[0] == f32_ty
                && !other_dec.contains(&o[1])
                && let Some(p) = cx.match_product(i, o)
            {
                products.insert(o[1], p);
            }
        }

        let mut floored_cache: HashMap<u32, bool> = HashMap::new();
        let mut fn_remap: HashMap<u32, u32> = HashMap::new();
        let mut dropped_prods: HashSet<u32> = HashSet::new();
        let mut ensure_zero_f32 = |bound: &mut u32, new_consts: &mut Vec<Vec<u32>>| -> u32 {
            if zero_f32_id == 0 {
                let id = *bound;
                *bound += 1;
                new_consts.push(encode(OP_CONSTANT, &[f32_ty, id, 0]));
                zero_f32_id = id;
            }
            zero_f32_id
        };

        for (&id, p) in in_order(&products) {
            let k = def[&id];
            let (da, db) = (get_d(p.factors[0]), get_d(p.factors[1]));
            let emit_fma = |res_id: u32| {
                encode(OP_EXT_INST, &[f32_ty, res_id, meta.glsl_id, GLSL_FMA, p.factors[0], p.factors[1], p.zero])
            };
            if !da.may_zero_or_denorm && !db.may_zero_or_denorm {
                if p.prod_is_fmul {
                    drop_inst.insert(k);
                    fn_remap.insert(id, p.prod_id);
                } else {
                    replaced.insert(k, emit_fma(id));
                }
                any_change = true;
                continue;
            }
            let one_sure = (da.is_finite() && !da.may_zero_or_denorm) || (db.is_finite() && !db.may_zero_or_denorm);
            if (da.is_finite() && db.is_finite())
                || one_sure
                || cx.floored(id, &products, &get_d, &mut floored_cache)
            {
                replaced.insert(k, emit_fma(id));
                if p.prod_is_fmul {
                    dropped_prods.insert(p.prod_id);
                }
                any_change = true;
                continue;
            }
            let [ma, mc] = p.factors.map(|x| cx.magnitude(x));
            let find_test = |x: u32| p.tests.iter().find(|t| t.0 == x).map(|t| t.1);
            let sides = [(ma, mc), (mc, ma)].map(|(x, y)| (get_d(x), find_test(x), find_test(y), x));
            if let Some((_, Some(own_cond), Some(_), own_mag)) =
                sides.iter().copied().find(|(d, own, other, _)| ma != mc && d.is_finite() && own.is_some() && other.is_some())
            {
                let mut words = Vec::new();
                let test_id = match cx.select_zero_test(own_mag, &get_d, |x| facts.is_zero_const(x)) {
                    Some((cond, false)) => cond,
                    Some((cond, true)) => {
                        let nid = bound;
                        bound += 1;
                        words.extend(encode(OP_LOGICAL_NOT, &[meta.bool_ty, nid, cond]));
                        nid
                    }
                    None if analysis.no_subnorm.contains(&own_mag) => {
                        let tid = bound;
                        bound += 1;
                        let zid = ensure_zero_f32(&mut bound, &mut new_consts);
                        words.extend(encode(OP_FORD_EQ, &[meta.bool_ty, tid, own_mag, zid]));
                        tid
                    }
                    None => own_cond,
                };
                let fid = bound;
                bound += 1;
                words.extend(emit_fma(fid));
                words.extend(encode(OP_SELECT, &[f32_ty, id, test_id, p.zero, fid]));
                replaced.insert(k, words);
                if p.prod_is_fmul {
                    dropped_prods.insert(p.prod_id);
                }
                any_change = true;
            }
        }

        #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
            if drop_inst.contains(&idx) || replaced.contains_key(&idx) {
                continue;
            }
            let (i, o) = (insts[idx], ops_of(&w, insts[idx]));
            if !matches!(i.op, OP_FORD_LT | OP_FORD_EQ) || o.len() != 4 || o[0] != meta.bool_ty || meta.decorated.contains(&o[1]) {
                continue;
            }
            let Some(arg) = cx.zero_test_arg(i, o, &fabs_src) else { continue };
            if !get_d(arg).may_zero_or_denorm {
                let fid = meta.bool_false(&mut bound, &mut new_consts);
                drop_inst.insert(idx);
                fn_remap.insert(o[1], fid);
                any_change = true;
            } else if let Some((cond, negate)) = cx.select_zero_test(arg, &get_d, |x| facts.is_zero_const(x)) {
                if !negate {
                    drop_inst.insert(idx);
                    fn_remap.insert(o[1], cond);
                } else {
                    replaced.insert(idx, encode(OP_LOGICAL_NOT, &[meta.bool_ty, o[1], cond]));
                }
                any_change = true;
            } else if i.op == OP_FORD_LT && analysis.no_subnorm.contains(&arg) {
                let zid = ensure_zero_f32(&mut bound, &mut new_consts);
                replaced.insert(idx, encode(OP_FORD_EQ, &[meta.bool_ty, o[1], arg, zid]));
                any_change = true;
            }
        }

        for mid in dropped_prods {
            if !other_dec.contains(&mid) && users.get(&mid).is_some_and(|u| u.len() == 1) {
                strip_nc_ids.insert(mid);
            }
        }
        if !fn_remap.is_empty() {
            let flat: HashMap<u32, u32> = fn_remap
                .keys()
                .map(|&k| {
                    let mut cur = k;
                    for _ in 0..fn_remap.len() {
                        match fn_remap.get(&cur) {
                            Some(&n) => cur = n,
                            None => break,
                        }
                    }
                    (k, cur)
                })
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
        let o = ops_of(&w, i);
        if i.op == OP_DECORATE && o.len() >= 2 && o[1] == Decoration::NoContraction as u32 && strip_nc_ids.contains(&o[0]) {
            continue;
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
