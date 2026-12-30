//! Extra strictly bit-exact math & control-flow rewrites for [`super::hair_v2`]:
//! - `UnpackHalf2x16(u >> 16).x` -> `UnpackHalf2x16(u).y` (dominance-checked)
//! - `Select(c, k1, k2)` fed into `BitwiseAnd`/`IEqual`/`INotEqual` -> `c`/`!c`/const
//! - `OpBranchConditional(LogicalNot(c), t, e)` -> `OpBranchConditional(c, e, t)`
//! - `Fma(-0.0, finite_nonneg, x)` -> `x` and `Fma(+0.0, finite_nonpos, x)` -> `x`
//! - `FOrdLessThan(FAbs(x), c)` -> `FOrdLessThan(x, c)` on `nonneg_or_nan` (`c > 0`)
//! - `FOrdLessThan(x, FLT_MIN)` -> `FOrdEqual(x, +0.0)` on `nonneg_or_nan & no_subnorm`
//! - `FOrdEqual(c * x, 0.0)` -> `FOrdEqual(x, 0.0)` when `|c| >= 1.0` finite and `no_subnorm(x)`
//!   (or `|c| >= 1e-30` finite and `x` is `ConvertUToF`).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::ir::{
    Cfg, FuncIr, GLSL_FABS, GLSL_FMA, GLSL_UNPACK_HALF2X16, ModuleIr, OP_BITCAST, OP_BITWISE_AND,
    OP_BRANCH_COND, OP_CONVERT_UTOF, OP_EXT_INST, OP_FMUL, OP_FORD_EQ, OP_FORD_LT, OP_IEQUAL,
    OP_INOT_EQUAL, OP_LOGICAL_NOT, OP_SELECT, OP_SHIFT_RIGHT_LOGICAL, def_id, enc, inst_op,
    prune_dead_pure, remap_func,
};
use super::math::dom::{FLT_MIN_BITS, compute_finite_f32, compute_no_subnorm, compute_nonneg_or_nan};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExtraMathStats {
    pub(crate) unpack_half_hi: usize,
    pub(crate) sel_int_bool: usize,
    pub(crate) br_not_flip: usize,
    pub(crate) fma_neg_zero: usize,
    pub(crate) fabs_drop: usize,
    pub(crate) fltmin_direct: usize,
    pub(crate) mul_zero_cmp: usize,
}

impl ExtraMathStats {
    pub(crate) fn any(self) -> bool {
        self.unpack_half_hi > 0
            || self.sel_int_bool > 0
            || self.br_not_flip > 0
            || self.fma_neg_zero > 0
            || self.fabs_drop > 0
            || self.fltmin_direct > 0
            || self.mul_zero_cmp > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.unpack_half_hi += o.unpack_half_hi;
        self.sel_int_bool += o.sel_int_bool;
        self.br_not_flip += o.br_not_flip;
        self.fma_neg_zero += o.fma_neg_zero;
        self.fabs_drop += o.fabs_drop;
        self.fltmin_direct += o.fltmin_direct;
        self.mul_zero_cmp += o.mul_zero_cmp;
    }
}

pub(super) fn run(m: &mut ModuleIr) -> ExtraMathStats {
    let mut stats = ExtraMathStats::default();
    let glsl_ext = m.glsl_ext;
    let bool_ty = m.bool_ty;
    let float_ty = m.float_ty;
    let has_ftz = m.has_denorm_ftz32;
    let true_id = if bool_ty != 0 { m.get_or_add_bool(true) } else { 0 };
    let false_id = if bool_ty != 0 { m.get_or_add_bool(false) } else { 0 };
    let zero_f32 = m.f32_by_bits.get(&0).copied().unwrap_or(0);
    let const_f32 = m.const_f32.clone();
    let const_u32 = m.const_u32.clone();
    let mut next_id = m.word_header[3];

    for f in &mut m.funcs {
        let s = run_func(
            f,
            glsl_ext,
            bool_ty,
            float_ty,
            has_ftz,
            zero_f32,
            true_id,
            false_id,
            &const_f32,
            &const_u32,
            &mut next_id,
        );
        stats.add(s);
        prune_dead_pure(f);
    }
    m.word_header[3] = next_id;
    stats
}

#[allow(clippy::too_many_arguments)]
fn run_func(
    f: &mut FuncIr,
    glsl_ext: u32,
    bool_ty: u32,
    float_ty: u32,
    has_ftz: bool,
    zero_f32: u32,
    true_id: u32,
    false_id: u32,
    const_f32: &HashMap<u32, u32>,
    const_u32: &HashMap<u32, u32>,
    next_id: &mut u32,
) -> ExtraMathStats {
    let mut st = ExtraMathStats::default();
    if f.blocks.is_empty() {
        return st;
    }
    let cfg = Cfg::build(f);
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(d) = def_id(inst) {
                defs.insert(d, inst.clone());
                def_loc.insert(d, (bi, ii));
            }
        }
    }

    let unwrap_bitcast = |mut id: u32| -> u32 {
        for _ in 0..4 {
            if let Some(di) = defs.get(&id)
                && inst_op(di) == OP_BITCAST
                && di.len() == 4
            {
                id = di[3];
            } else {
                break;
            }
        }
        id
    };

    // Index existing `UnpackHalf2x16(src)` keyed by bitcast-stripped `src`.
    let mut unpack_by_src: HashMap<u32, Vec<(u32, usize, usize)>> = HashMap::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst_op(inst) == OP_EXT_INST
                && inst.len() == 6
                && inst[3] == glsl_ext
                && inst[4] == GLSL_UNPACK_HALF2X16
            {
                let base = unwrap_bitcast(inst[5]);
                unpack_by_src.entry(base).or_default().push((inst[2], bi, ii));
            }
        }
    }

    let dominates_inst = |d_bi: usize, d_ii: usize, u_bi: usize, u_ii: usize| -> bool {
        if d_bi == u_bi {
            d_ii < u_ii
        } else {
            cfg.dominates(d_bi, u_bi)
        }
    };

    let no_subnorm = compute_no_subnorm(f, glsl_ext, float_ty, has_ftz, const_f32);
    let nonneg = compute_nonneg_or_nan(f, glsl_ext, float_ty, const_f32);
    let finite_f32 = compute_finite_f32(f, glsl_ext, float_ty, const_f32);

    let mut utof_ids: HashSet<u32> = HashSet::default();
    for (&id, di) in &defs {
        if inst_op(di) == OP_CONVERT_UTOF && di.len() >= 4 {
            utof_ids.insert(id);
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut replacements: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut inserts: Vec<(usize, usize, Vec<u32>)> = Vec::new();

    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            // 1. UnpackHalf2x16(u >> 16).x -> UnpackHalf2x16(u).y (dominance-checked).
            if op == Op::CompositeExtract as u32
                && inst.len() == 5
                && inst[4] == 0
                && let Some(ui) = defs.get(&inst[3])
                && inst_op(ui) == OP_EXT_INST
                && ui.len() == 6
                && ui[3] == glsl_ext
                && ui[4] == GLSL_UNPACK_HALF2X16
            {
                let arg = unwrap_bitcast(ui[5]);
                if let Some(si) = defs.get(&arg)
                    && inst_op(si) == OP_SHIFT_RIGHT_LOGICAL
                    && si.len() == 5
                    && const_u32.get(&si[4]) == Some(&16)
                {
                    let orig = unwrap_bitcast(si[3]);
                    if let Some(cands) = unpack_by_src.get(&orig)
                        && let Some(&(lo_unpack_id, _, _)) = cands
                            .iter()
                            .find(|&&(_, dbi, dii)| dominates_inst(dbi, dii, bi, ii))
                    {
                        replacements.push((
                            bi,
                            ii,
                            enc(Op::CompositeExtract as u32, &[inst[1], inst[2], lo_unpack_id, 1]),
                        ));
                        st.unpack_half_hi += 1;
                        continue;
                    }
                }
            }

            // 2. (Select(c, k1, k2) & mask) ==/!= 0 and Select(c, k1, k2) ==/!= k.
            if (op == OP_IEQUAL || op == OP_INOT_EQUAL)
                && inst.len() == 5
                && inst[1] == bool_ty
                && true_id != 0
                && false_id != 0
            {
                let (id, a, e) = (inst[2], inst[3], inst[4]);
                let pair = if let Some(&k) = const_u32.get(&e) {
                    Some((a, k))
                } else if let Some(&k) = const_u32.get(&a) {
                    Some((e, k))
                } else {
                    None
                };
                if let Some((expr, k)) = pair
                    && let Some((c, t_match, e_match)) =
                        eval_sel_cmp(expr, k, op == OP_IEQUAL, &defs, const_u32)
                {
                    match (t_match, e_match) {
                        (true, true) => {
                            remap.insert(id, true_id);
                            st.sel_int_bool += 1;
                            continue;
                        }
                        (false, false) => {
                            remap.insert(id, false_id);
                            st.sel_int_bool += 1;
                            continue;
                        }
                        (true, false) => {
                            remap.insert(id, c);
                            st.sel_int_bool += 1;
                            continue;
                        }
                        (false, true) => {
                            replacements.push((bi, ii, enc(OP_LOGICAL_NOT, &[bool_ty, id, c])));
                            st.sel_int_bool += 1;
                            continue;
                        }
                    }
                }
            }

            // 3. Fma(±0.0, finite_signed, x) -> x (strictly bit-exact).
            if op == OP_EXT_INST
                && inst.len() == 8
                && inst[1] == float_ty
                && inst[3] == glsl_ext
                && inst[4] == GLSL_FMA
            {
                let (id, a, e, c) = (inst[2], inst[5], inst[6], inst[7]);
                let try_zero = |z: u32, other: u32| -> bool {
                    let Some(&zb) = const_f32.get(&z) else {
                        return false;
                    };
                    if zb == 0x8000_0000 {
                        // -0.0 * (+finite, no -0.0) = -0.0, and -0.0 + x == x for ALL x.
                        finite_f32.contains(&other)
                            && (nonneg.contains(&other) && !const_f32.get(&other).is_some_and(|&b| b == 0x8000_0000))
                            && !matches!(defs.get(&other).map(|d| inst_op(d)), Some(OP_EXT_INST) if defs.get(&other).is_some_and(|d| d.len() == 6 && d[3] == glsl_ext && d[4] == 31))
                    } else if zb == 0 {
                        // +0.0 * (-finite < 0) = -0.0, and -0.0 + x == x for ALL x.
                        const_f32
                            .get(&other)
                            .is_some_and(|&b| f32::from_bits(b).is_finite() && f32::from_bits(b) < 0.0)
                    } else {
                        false
                    }
                };
                if try_zero(a, e) || try_zero(e, a) {
                    remap.insert(id, c);
                    st.fma_neg_zero += 1;
                    continue;
                }
            }

            // 4. FOrdLessThan(FAbs(x), c) -> FOrdLessThan(x, c) when c > 0 and x in nonneg_or_nan.
            if op == OP_FORD_LT
                && inst.len() == 5
                && inst[1] == bool_ty
                && let Some(&cb) = const_f32.get(&inst[4])
            {
                let cval = f32::from_bits(cb);
                if cval > 0.0 && !cval.is_nan() {
                    if let Some(ai) = defs.get(&inst[3])
                        && inst_op(ai) == OP_EXT_INST
                        && ai.len() == 6
                        && ai[3] == glsl_ext
                        && ai[4] == GLSL_FABS
                        && nonneg.contains(&ai[5])
                    {
                        replacements.push((
                            bi,
                            ii,
                            enc(OP_FORD_LT, &[bool_ty, inst[2], ai[5], inst[4]]),
                        ));
                        st.fabs_drop += 1;
                        continue;
                    }
                    // 5. FOrdLessThan(x, FLT_MIN) -> FOrdEqual(x, +0.0) when nonneg_or_nan & no_subnorm.
                    if cb == FLT_MIN_BITS
                        && zero_f32 != 0
                        && nonneg.contains(&inst[3])
                        && no_subnorm.contains(&inst[3])
                    {
                        replacements.push((
                            bi,
                            ii,
                            enc(OP_FORD_EQ, &[bool_ty, inst[2], inst[3], zero_f32]),
                        ));
                        st.fltmin_direct += 1;
                        continue;
                    }
                }
            }

            // 6. FOrdEqual(c * x, 0.0) -> FOrdEqual(x, 0.0) when c is finite non-underflowing.
            if op == OP_FORD_EQ
                && inst.len() == 5
                && inst[1] == bool_ty
                && zero_f32 != 0
            {
                let target = if const_f32.get(&inst[4]) == Some(&0) {
                    Some(inst[3])
                } else if const_f32.get(&inst[3]) == Some(&0) {
                    Some(inst[4])
                } else {
                    None
                };
                if let Some(val) = target
                    && let Some(vi) = defs.get(&val)
                {
                    let mul_pair = if inst_op(vi) == OP_FMUL && vi.len() == 5 {
                        Some((vi[3], vi[4]))
                    } else if inst_op(vi) == OP_EXT_INST
                        && vi.len() == 8
                        && vi[3] == glsl_ext
                        && vi[4] == GLSL_FMA
                        && const_f32.get(&vi[7]) == Some(&0)
                    {
                        Some((vi[5], vi[6]))
                    } else {
                        None
                    };
                    if let Some((a, e)) = mul_pair {
                        let check = |c: u32, x: u32| -> bool {
                            let Some(&cb) = const_f32.get(&c) else {
                                return false;
                            };
                            let cv = f32::from_bits(cb);
                            if !cv.is_finite() {
                                return false;
                            }
                            (cv.abs() >= 1.0 && no_subnorm.contains(&x))
                                || (cv.abs() >= 1e-30 && utof_ids.contains(&x))
                        };
                        let x_opt = if check(a, e) {
                            Some(e)
                        } else if check(e, a) {
                            Some(a)
                        } else {
                            None
                        };
                        if let Some(x) = x_opt {
                            replacements.push((
                                bi,
                                ii,
                                enc(OP_FORD_EQ, &[bool_ty, inst[2], x, zero_f32]),
                            ));
                            st.mul_zero_cmp += 1;
                            continue;
                        }
                    }
                }
            }

            // 7. OpBranchConditional(LogicalNot(c), t, e) -> OpBranchConditional(c, e, t).
            if op == OP_BRANCH_COND
                && inst.len() == 4
                && let Some(ci) = defs.get(&inst[1])
                && inst_op(ci) == OP_LOGICAL_NOT
                && ci.len() == 4
            {
                let mut flipped = inst.clone();
                flipped[1] = ci[3];
                flipped[2] = inst[3];
                flipped[3] = inst[2];
                replacements.push((bi, ii, flipped));
                st.br_not_flip += 1;
            }
        }
    }

    let _ = (next_id, &mut inserts);
    for (bi, ii, inst) in replacements {
        f.blocks[bi].insts[ii] = inst;
    }
    if !remap.is_empty() {
        remap_func(f, &remap);
    }
    st
}

fn eval_sel_cmp(
    expr: u32,
    k: u32,
    is_eq: bool,
    defs: &HashMap<u32, Vec<u32>>,
    const_u32: &HashMap<u32, u32>,
) -> Option<(u32, bool, bool)> {
    let di = defs.get(&expr)?;
    let op = inst_op(di);
    if op == OP_SELECT && di.len() == 6 {
        let (c, t, e) = (di[3], di[4], di[5]);
        let (tv, ev) = (const_u32.get(&t).copied()?, const_u32.get(&e).copied()?);
        let tm = if is_eq { tv == k } else { tv != k };
        let em = if is_eq { ev == k } else { ev != k };
        return Some((c, tm, em));
    }
    if op == OP_BITWISE_AND && di.len() == 5 {
        let (sel_id, mask) = if let Some(&m) = const_u32.get(&di[4]) {
            (di[3], m)
        } else if let Some(&m) = const_u32.get(&di[3]) {
            (di[4], m)
        } else {
            return None;
        };
        let si = defs.get(&sel_id)?;
        if inst_op(si) == OP_SELECT && si.len() == 6 {
            let (c, t, e) = (si[3], si[4], si[5]);
            let (tv, ev) = (const_u32.get(&t).copied()?, const_u32.get(&e).copied()?);
            let tm = if is_eq {
                (tv & mask) == k
            } else {
                (tv & mask) != k
            };
            let em = if is_eq {
                (ev & mask) == k
            } else {
                (ev & mask) != k
            };
            return Some((c, tm, em));
        }
    }
    None
}
