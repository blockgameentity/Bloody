//! Exact NaN-preserving clamp/med3 collapse, `PackHalf2x16` pair merging,
//! strictly-exact `FLT_MIN` guard simplification, and algebraic identities for
//! [`super::hair_sim_slim`].
//!
//! Every rewrite here is strictly bit-exact for ALL IEEE-754 f32 inputs
//! (including `-0.0`, `+0.0`, subnormals, `±Inf`, and `NaN`) and respects
//! `NoContraction` (never fuses `FMul + FAdd -> Fma` or alters rounding).

use std::collections::{HashMap, HashSet};

use super::math_pat::{match_nan_clamp, match_pack_half_pair};
use super::ir::{
    Cfg, FuncIr, GLSL_FABS, GLSL_NMAX, GLSL_NMIN, GLSL_PACK_HALF2X16, GLSL_SMAX, GLSL_UMIN,
    ModuleIr, OP_BITCAST,
    OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BRANCH_COND, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONVERT_UTOF, OP_EXT_INST, OP_FMUL, OP_FNEGATE, OP_FORD_GE,
    OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_IADD, OP_IMUL, OP_ISUB, OP_SELECT,
    OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, def_id, enc, inst_op, remap_func,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MathStats {
    pub(crate) clamps: usize,
    pub(crate) pack_half: usize,
    pub(crate) flt_min: usize,
    pub(crate) alg: usize,
}

impl MathStats {
    pub(crate) fn any(self) -> bool {
        self.clamps > 0 || self.pack_half > 0 || self.flt_min > 0 || self.alg > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.clamps += o.clamps;
        self.pack_half += o.pack_half;
        self.flt_min += o.flt_min;
        self.alg += o.alg;
    }
}

pub(super) fn run(m: &mut ModuleIr) -> MathStats {
    let mut stats = MathStats::default();
    let false_id = if m.bool_ty != 0 { m.ensure_bool(false) } else { 0 };
    let glsl_id = m.glsl_id;
    let f32_ty = m.f32_ty;
    let vec2_f32_ty = m.vec2_f32_ty;
    let bool_ty = m.bool_ty;
    let mut next_id = m.word_header[3];

    for f in &mut m.funcs {
        let s = run_func(
            f,
            glsl_id,
            f32_ty,
            vec2_f32_ty,
            bool_ty,
            false_id,
            &m.const_f32,
            &m.const_u32,
            &m.const_i32,
            &m.const_bool,
            &m.type_of,
            &m.decorated_non_nc,
            &mut next_id,
        );
        stats.add(s);
    }
    m.word_header[3] = next_id;
    stats
}

#[allow(clippy::too_many_arguments)]
fn run_func(
    f: &mut FuncIr,
    glsl_id: u32,
    f32_ty: u32,
    vec2_f32_ty: u32,
    bool_ty: u32,
    false_id: u32,
    const_f32: &HashMap<u32, u32>,
    const_u32: &HashMap<u32, u32>,
    const_i32: &HashMap<u32, i32>,
    const_bool: &HashMap<u32, bool>,
    type_of: &HashMap<u32, u32>,
    decorated_non_nc: &HashSet<u32>,
    next_id: &mut u32,
) -> MathStats {
    let mut st = MathStats::default();
    let cfg = Cfg::build(&f.blocks);
    let mut def_map: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::new();

    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(id) = def_id(inst) {
                def_map.insert(id, inst.clone());
                def_loc.insert(id, (bi, ii));
            }
        }
    }

    let const_f = |id: u32| -> Option<f32> { const_f32.get(&id).map(|&b| f32::from_bits(b)) };
    let const_u = |id: u32| -> Option<u32> {
        const_u32
            .get(&id)
            .copied()
            .or_else(|| const_i32.get(&id).map(|&v| v as u32))
    };
    let is_flt_min = |id: u32| -> bool {
        const_f32.get(&id).copied() == Some(f32::MIN_POSITIVE.to_bits())
    };
    let is_zero_f = |id: u32| -> bool {
        const_f32
            .get(&id)
            .is_some_and(|&b| (b & 0x7fff_ffff) == 0)
    };

    // Soundly identify f32 values that are STRICTLY finite and have magnitude >= FLT_MIN
    // (or are guaranteed >= eps >= FLT_MIN, never zero/denorm/NaN).
    let mut always_normal: HashSet<u32> = HashSet::new();
    for (&id, &bits) in const_f32 {
        let exp = (bits >> 23) & 0xff;
        if (1..255).contains(&exp) {
            always_normal.insert(id);
        }
    }
    let mut no_subnorm: HashSet<u32> = HashSet::new();
    for (&id, &bits) in const_f32 {
        let exp = (bits >> 23) & 0xff;
        if (bits & 0x7fff_ffff) == 0 || exp >= 1 {
            no_subnorm.insert(id);
        }
    }
    for (&id, inst) in &def_map {
        let op = inst_op(inst);
        if op == OP_EXT_INST && inst.len() == 7 && inst[3] == glsl_id && inst[4] == GLSL_NMAX {
            let (a, b) = (inst[5], inst[6]);
            if const_f(a).is_some_and(|v| v >= f32::MIN_POSITIVE && v.is_finite())
                || const_f(b).is_some_and(|v| v >= f32::MIN_POSITIVE && v.is_finite())
            {
                always_normal.insert(id);
            }
        }
        if op == OP_CONVERT_UTOF && inst.len() == 4 {
            no_subnorm.insert(id);
        }
        if op == OP_FMUL && inst.len() == 5 {
            // `const_normal_big * ConvertUToF(u)` where |const| >= 1e-30 (cannot produce nonzero subnormal).
            let check = |c: u32, u: u32| -> bool {
                const_f(c).is_some_and(|v| v.is_finite() && v.abs() >= 1e-30)
                    && def_map
                        .get(&u)
                        .is_some_and(|di| inst_op(di) == OP_CONVERT_UTOF)
            };
            if check(inst[3], inst[4]) || check(inst[4], inst[3]) {
                no_subnorm.insert(id);
            }
        }
    }

    // Track per-block dominating facts: `id` known strictly non-zero normal (`> 0.0` or `< 0.0`).
    let mut dom_normal: Vec<HashSet<u32>> = vec![HashSet::new(); f.blocks.len()];
    let mut dom_stack: Vec<(usize, HashSet<u32>)> = Vec::new();
    if !f.blocks.is_empty() {
        dom_stack.push((0, HashSet::new()));
    }
    let l2i: HashMap<u32, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label, i))
        .collect();
    while let Some((bi, inherited)) = dom_stack.pop() {
        dom_normal[bi] = inherited;
        for &child in &cfg.dom_children[bi] {
            let mut next = dom_normal[bi].clone();
            if cfg.preds[child].len() == 1
                && cfg.preds[child][0] == bi
                && let Some(term) = f.blocks[bi].insts.last()
                && inst_op(term) == OP_BRANCH_COND
                && term.len() >= 4
                && let Some(cond_inst) = def_map.get(&term[1])
            {
                let (t_lbl, f_lbl) = (term[2], term[3]);
                let is_true = l2i.get(&t_lbl).copied() == Some(child) && t_lbl != f_lbl;
                let is_false = l2i.get(&f_lbl).copied() == Some(child) && t_lbl != f_lbl;
                let cop = inst_op(cond_inst);
                if cond_inst.len() == 5 {
                    let (a, b) = (cond_inst[3], cond_inst[4]);
                    // False arm of `0.0 >= x` implies `x > 0.0` (if x is no_subnorm, x is normal!).
                    if is_false
                        && cop == OP_FORD_GE
                        && is_zero_f(a)
                        && no_subnorm.contains(&b)
                    {
                        next.insert(b);
                    }
                    // True arm of `0.0 < x` implies `x > 0.0`.
                    if is_true
                        && cop == OP_FORD_LT
                        && is_zero_f(a)
                        && no_subnorm.contains(&b)
                    {
                        next.insert(b);
                    }
                    // False arm of `x <= 0.0` implies `x > 0.0`.
                    if is_false
                        && cop == OP_FORD_LE
                        && is_zero_f(b)
                        && no_subnorm.contains(&a)
                    {
                        next.insert(a);
                    }
                    // True arm of `x > 0.0` implies `x > 0.0`.
                    if is_true
                        && cop == OP_FORD_GT
                        && is_zero_f(b)
                        && no_subnorm.contains(&a)
                    {
                        next.insert(a);
                    }
                }
            }
            dom_stack.push((child, next));
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut replace_inst: Vec<(usize, usize, Vec<Vec<u32>>)> = Vec::new();
    let mut drop_inst: Vec<(usize, usize)> = Vec::new();

    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            let Some(res) = def_id(inst) else { continue };
            if decorated_non_nc.contains(&res) {
                continue;
            }

            // 1. 7-op NaN-preserving constant clamp -> `NMin(NMax(x, lo), hi)`.
            if op == OP_SELECT
                && inst.len() == 6
                && inst[1] == f32_ty
                && let Some((x, lo, hi)) =
                    match_nan_clamp(inst, &def_map, glsl_id, const_f)
            {
                let tmp = *next_id;
                *next_id += 1;
                let max_i = enc(OP_EXT_INST, &[f32_ty, tmp, glsl_id, GLSL_NMAX, x, lo]);
                let min_i = enc(OP_EXT_INST, &[f32_ty, res, glsl_id, GLSL_NMIN, tmp, hi]);
                replace_inst.push((bi, ii, vec![max_i, min_i]));
                st.clamps += 1;
                continue;
            }

            // 2. PackHalf2x16 pair merge:
            // `BitwiseOr(ShiftLeftLogical(BitwiseAnd(PackHalf2x16(vec2(hi, 0)), 0xffff), 16),
            //            BitwiseAnd(PackHalf2x16(vec2(lo, 0)), 0xffff))`
            // -> `PackHalf2x16(vec2(lo, hi))`.
            if op == OP_BITWISE_OR
                && inst.len() == 5
                && vec2_f32_ty != 0
                && let Some((lo_f, hi_f)) =
                    match_pack_half_pair(inst[3], inst[4], &def_map, glsl_id, const_u, is_zero_f)
            {
                let vec_id = *next_id;
                *next_id += 1;
                let mk_vec = enc(OP_COMPOSITE_CONSTRUCT, &[vec2_f32_ty, vec_id, lo_f, hi_f]);
                let pk = enc(OP_EXT_INST, &[inst[1], res, glsl_id, GLSL_PACK_HALF2X16, vec_id]);
                replace_inst.push((bi, ii, vec![mk_vec, pk]));
                st.pack_half += 1;
                continue;
            }

            // 3. Strictly-exact `FLT_MIN` check elimination:
            // `FOrdLessThan(FAbs(x), FLT_MIN)` -> `false` when `x` is strictly normal (`|x| >= FLT_MIN`).
            if op == OP_FORD_LT
                && inst.len() == 5
                && inst[1] == bool_ty
                && false_id != 0
                && is_flt_min(inst[4])
                && let Some(fabs_inst) = def_map.get(&inst[3])
                && inst_op(fabs_inst) == OP_EXT_INST
                && fabs_inst.len() == 6
                && fabs_inst[3] == glsl_id
                && fabs_inst[4] == GLSL_FABS
            {
                let x = fabs_inst[5];
                if always_normal.contains(&x) || dom_normal[bi].contains(&x) {
                    remap.insert(res, false_id);
                    drop_inst.push((bi, ii));
                    st.flt_min += 1;
                    continue;
                }
            }

            // 4. Exact algebraic identities.
            if op == OP_SELECT && inst.len() == 6 {
                if inst[4] == inst[5] {
                    remap.insert(res, inst[4]);
                    drop_inst.push((bi, ii));
                    st.alg += 1;
                    continue;
                }
                if let Some(&cv) = const_bool.get(&inst[3]) {
                    remap.insert(res, if cv { inst[4] } else { inst[5] });
                    drop_inst.push((bi, ii));
                    st.alg += 1;
                    continue;
                }
            }
            if op == OP_FNEGATE
                && inst.len() == 4
                && let Some(inner) = def_map.get(&inst[3])
                && inst_op(inner) == OP_FNEGATE
                && inner.len() == 4
            {
                remap.insert(res, inner[3]);
                drop_inst.push((bi, ii));
                st.alg += 1;
                continue;
            }
            if op == OP_EXT_INST
                && inst.len() == 6
                && inst[3] == glsl_id
                && inst[4] == GLSL_FABS
                && let Some(inner) = def_map.get(&inst[5])
            {
                let iop = inst_op(inner);
                if iop == OP_FNEGATE && inner.len() == 4 {
                    replace_inst.push((
                        bi,
                        ii,
                        vec![enc(OP_EXT_INST, &[inst[1], res, glsl_id, GLSL_FABS, inner[3]])],
                    ));
                    st.alg += 1;
                    continue;
                }
                if iop == OP_EXT_INST
                    && inner.len() == 6
                    && inner[3] == glsl_id
                    && inner[4] == GLSL_FABS
                {
                    remap.insert(res, inst[5]);
                    drop_inst.push((bi, ii));
                    st.alg += 1;
                    continue;
                }
            }
            if op == OP_EXT_INST
                && inst.len() == 7
                && inst[3] == glsl_id
                && matches!(inst[4], GLSL_NMIN | GLSL_NMAX | GLSL_SMAX | GLSL_UMIN)
                && inst[5] == inst[6]
            {
                remap.insert(res, inst[5]);
                drop_inst.push((bi, ii));
                st.alg += 1;
                continue;
            }
            if op == OP_BITCAST
                && inst.len() == 4
                && let Some(inner) = def_map.get(&inst[3])
                && inst_op(inner) == OP_BITCAST
                && inner.len() == 4
                && type_of.get(&inner[3]).copied() == Some(inst[1])
            {
                remap.insert(res, inner[3]);
                drop_inst.push((bi, ii));
                st.alg += 1;
                continue;
            }
            if op == OP_COMPOSITE_EXTRACT
                && inst.len() == 5
                && let Some(inner) = def_map.get(&inst[3])
                && inst_op(inner) == OP_COMPOSITE_CONSTRUCT
            {
                let idx = inst[4] as usize;
                if 3 + idx < inner.len() {
                    remap.insert(res, inner[3 + idx]);
                    drop_inst.push((bi, ii));
                    st.alg += 1;
                    continue;
                }
            }
            // Exact integer identities.
            if inst.len() == 5 {
                let (a, bv) = (inst[3], inst[4]);
                let repl = match op {
                    OP_IADD if const_u(a) == Some(0) => Some(bv),
                    OP_IADD if const_u(bv) == Some(0) => Some(a),
                    OP_ISUB if const_u(bv) == Some(0) => Some(a),
                    OP_IMUL if const_u(a) == Some(1) => Some(bv),
                    OP_IMUL if const_u(bv) == Some(1) => Some(a),
                    OP_IMUL if const_u(a) == Some(0) => Some(a),
                    OP_IMUL if const_u(bv) == Some(0) => Some(bv),
                    OP_BITWISE_AND if a == bv => Some(a),
                    OP_BITWISE_AND if const_u(a) == Some(0) => Some(a),
                    OP_BITWISE_AND if const_u(bv) == Some(0) => Some(bv),
                    OP_BITWISE_AND if const_u(a) == Some(u32::MAX) => Some(bv),
                    OP_BITWISE_AND if const_u(bv) == Some(u32::MAX) => Some(a),
                    OP_BITWISE_OR if a == bv => Some(a),
                    OP_BITWISE_OR if const_u(a) == Some(0) => Some(bv),
                    OP_BITWISE_OR if const_u(bv) == Some(0) => Some(a),
                    OP_BITWISE_XOR if const_u(a) == Some(0) => Some(bv),
                    OP_BITWISE_XOR if const_u(bv) == Some(0) => Some(a),
                    OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL
                        if const_u(bv) == Some(0) =>
                    {
                        Some(a)
                    }
                    _ => None,
                };
                if let Some(r) = repl {
                    remap.insert(res, r);
                    drop_inst.push((bi, ii));
                    st.alg += 1;
                    continue;
                }
            }
            let _ = def_loc.get(&res);
        }
    }

    if !replace_inst.is_empty() || !remap.is_empty() || !drop_inst.is_empty() {
        // Apply multi-instruction replacements & drops in reverse order per block.
        type BlockEdit = (usize, Option<Vec<Vec<u32>>>);
        let mut ops_by_blk: HashMap<usize, Vec<BlockEdit>> = HashMap::new();
        for (bi, ii, seq) in replace_inst {
            ops_by_blk.entry(bi).or_default().push((ii, Some(seq)));
        }
        for (bi, ii) in drop_inst {
            ops_by_blk.entry(bi).or_default().push((ii, None));
        }
        for (bi, mut edits) in ops_by_blk {
            edits.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
            edits.dedup_by_key(|e| e.0);
            for (ii, seq) in edits {
                match seq {
                    Some(v) => {
                        f.blocks[bi].insts.splice(ii..=ii, v);
                    }
                    None => {
                        f.blocks[bi].insts.remove(ii);
                    }
                }
            }
        }
        remap_func(f, &remap);
    }
    st
}
