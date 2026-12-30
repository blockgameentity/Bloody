//! Strictly bit-exact algebraic cleanups, post-`mem2reg` `FLT_MIN` lowering
//! on `no_subnorm` values, proven-finite `Select(a == 0, 0, Fma(a, b, 0))`
//! elimination, and loop strength reduction for [`super::hair_v2`].

#[path = "hair_v2_math_dom.rs"]
pub(super) mod dom;

use victory_spirv::det::HashMap;
use victory_spirv::ops::Op;

use self::dom::{
    FLT_MIN_BITS, compute_finite_f32, compute_no_subnorm, compute_nonzero_f32,
    compute_nonzero_normal_f32,
};
use super::ir::{
    FuncIr, GLSL_FABS, GLSL_FMA, GLSL_NMAX, GLSL_NMIN, ModuleIr, OP_BITCAST, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_EXT_INST, OP_FNEGATE, OP_FORD_EQ, OP_FORD_LT, OP_IADD, OP_IEQUAL, OP_IMUL,
    OP_INOT_EQUAL, OP_ISUB, OP_LOGICAL_NOT, OP_SELECT, OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_LOGICAL, def_id, enc, inst_op, prune_dead_pure, remap_func,
};
use super::lsr::loop_strength_reduce;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MathStats {
    pub(crate) bitcasts: usize,
    pub(crate) zero_cmp: usize,
    pub(crate) fltmin_lowered: usize,
    pub(crate) finite_fma_sel: usize,
    pub(crate) identities: usize,
    pub(crate) lsr: usize,
}

impl MathStats {
    pub(crate) fn any(self) -> bool {
        self.bitcasts > 0
            || self.zero_cmp > 0
            || self.fltmin_lowered > 0
            || self.finite_fma_sel > 0
            || self.identities > 0
            || self.lsr > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.bitcasts += o.bitcasts;
        self.zero_cmp += o.zero_cmp;
        self.fltmin_lowered += o.fltmin_lowered;
        self.finite_fma_sel += o.finite_fma_sel;
        self.identities += o.identities;
        self.lsr += o.lsr;
    }
}

pub(super) fn run(m: &mut ModuleIr, use_lsr: bool) -> MathStats {
    let mut stats = MathStats::default();
    let glsl_ext = m.glsl_ext;
    let bool_ty = m.bool_ty;
    let float_ty = m.float_ty;
    let has_ftz = m.has_denorm_ftz32;
    let mut const_f32 = m.const_f32.clone();
    let mut const_u32 = m.const_u32.clone();
    let mut type_of_const = m.type_of_const.clone();
    let mut f32_by_bits = m.f32_by_bits.clone();
    let true_id = if bool_ty != 0 { m.get_or_add_bool(true) } else { 0 };
    let false_id = if bool_ty != 0 { m.get_or_add_bool(false) } else { 0 };
    let zero_f32 = f32_by_bits.get(&0).copied().unwrap_or(0);
    let mut scalar_bits: HashMap<u32, u32> = HashMap::default();
    let mut vec_info: HashMap<u32, (u32, u32)> = HashMap::default();
    for inst in &m.preamble {
        let op = inst_op(inst);
        if (op == Op::TypeInt as u32 && inst.len() >= 4)
            || (op == Op::TypeFloat as u32 && inst.len() >= 3)
        {
            scalar_bits.insert(inst[1], inst[2]);
        } else if op == Op::TypeVector as u32
            && inst.len() >= 4
            && let Some(&eb) = scalar_bits.get(&inst[2])
        {
            vec_info.insert(inst[1], (inst[3], eb.saturating_mul(inst[3])));
        }
    }
    let mut next_id = m.word_header[3];
    let mut new_consts: Vec<(u32, u32, u32)> = Vec::new();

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
            &mut const_f32,
            &const_u32,
            &mut type_of_const,
            &mut f32_by_bits,
            &vec_info,
            &mut new_consts,
            &mut next_id,
        );
        stats.add(s);
        if use_lsr {
            stats.lsr += loop_strength_reduce(
                f,
                &mut const_u32,
                &mut type_of_const,
                &mut new_consts,
                &mut next_id,
            );
        }
        prune_dead_pure(f);
    }
    m.word_header[3] = next_id;
    for (ty, id, bits) in new_consts {
        m.insert_const(enc(Op::Constant as u32, &[ty, id, bits]));
        m.type_of_const.insert(id, ty);
        if ty == float_ty {
            m.const_f32.insert(id, bits);
            m.f32_by_bits.entry(bits).or_insert(id);
        } else {
            m.const_u32.insert(id, bits);
        }
    }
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
    const_f32: &mut HashMap<u32, u32>,
    const_u32: &HashMap<u32, u32>,
    type_of_const: &mut HashMap<u32, u32>,
    f32_by_bits: &mut HashMap<u32, u32>,
    vec_info: &HashMap<u32, (u32, u32)>,
    new_consts: &mut Vec<(u32, u32, u32)>,
    next_id: &mut u32,
) -> MathStats {
    let mut st = MathStats::default();
    // Build def map and type map (for Bitcast roundtrip detection).
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut ty_of: HashMap<u32, u32> = type_of_const.clone();
    for inst in &f.header {
        if inst_op(inst) == victory_spirv::ops::Op::FunctionParameter as u32 && inst.len() >= 3 {
            ty_of.insert(inst[2], inst[1]);
        }
    }
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(d) = def_id(inst) {
                defs.insert(d, inst.clone());
                if inst.len() >= 3 {
                    ty_of.insert(d, inst[1]);
                }
            }
        }
    }

    // Compute strictly-IEEE `no_subnorm`, strictly-finite, strictly-nonzero,
    // and strictly-nonzero-normal (`|x| >= FLT_MIN` and not NaN) sets.
    let no_subnorm = compute_no_subnorm(f, glsl_ext, float_ty, has_ftz, const_f32);
    let finite_f32 = compute_finite_f32(f, glsl_ext, float_ty, const_f32);
    let nonzero_f32 = compute_nonzero_f32(f, glsl_ext, float_ty, const_f32);
    let nonzero_norm = compute_nonzero_normal_f32(f, glsl_ext, float_ty, const_f32);

    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut replacements: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let is_f32_zero = |cf: &HashMap<u32, u32>, id: u32| -> bool { cf.get(&id) == Some(&0) };
    let is_f32_fltmin =
        |cf: &HashMap<u32, u32>, id: u32| -> bool { cf.get(&id) == Some(&FLT_MIN_BITS) };

    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            match op {
                OP_BITCAST if inst.len() == 4 => {
                    let (dst_ty, id, src) = (inst[1], inst[2], inst[3]);
                    if ty_of.get(&src) == Some(&dst_ty) {
                        remap.insert(id, src);
                        st.bitcasts += 1;
                    } else if let Some(sinst) = defs.get(&src)
                        && inst_op(sinst) == OP_BITCAST
                        && sinst.len() == 4
                        && ty_of.get(&sinst[3]) == Some(&dst_ty)
                    {
                        remap.insert(id, sinst[3]);
                        st.bitcasts += 1;
                    }
                }
                OP_IADD if inst.len() == 5 => {
                    let (id, a, b) = (inst[2], inst[3], inst[4]);
                    if const_u32.get(&b) == Some(&0) {
                        remap.insert(id, a);
                        st.identities += 1;
                    } else if const_u32.get(&a) == Some(&0) {
                        remap.insert(id, b);
                        st.identities += 1;
                    }
                }
                OP_ISUB if inst.len() == 5 => {
                    if const_u32.get(&inst[4]) == Some(&0) {
                        remap.insert(inst[2], inst[3]);
                        st.identities += 1;
                    }
                }
                OP_IMUL if inst.len() == 5 => {
                    let (id, a, b) = (inst[2], inst[3], inst[4]);
                    if const_u32.get(&b) == Some(&1) {
                        remap.insert(id, a);
                        st.identities += 1;
                    } else if const_u32.get(&a) == Some(&1) {
                        remap.insert(id, b);
                        st.identities += 1;
                    }
                }
                OP_BITWISE_AND if inst.len() == 5 => {
                    let (id, a, b) = (inst[2], inst[3], inst[4]);
                    if const_u32.get(&b) == Some(&u32::MAX) || a == b {
                        remap.insert(id, a);
                        st.identities += 1;
                    } else if const_u32.get(&a) == Some(&u32::MAX) {
                        remap.insert(id, b);
                        st.identities += 1;
                    }
                }
                OP_BITWISE_OR if inst.len() == 5 => {
                    let (id, a, b) = (inst[2], inst[3], inst[4]);
                    if const_u32.get(&b) == Some(&0) || a == b {
                        remap.insert(id, a);
                        st.identities += 1;
                    } else if const_u32.get(&a) == Some(&0) {
                        remap.insert(id, b);
                        st.identities += 1;
                    }
                }
                OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL if inst.len() == 5 => {
                    if const_u32.get(&inst[4]) == Some(&0) {
                        remap.insert(inst[2], inst[3]);
                        st.identities += 1;
                    }
                }
                OP_FNEGATE if inst.len() == 4 => {
                    if let Some(&bits) = const_f32.get(&inst[3])
                        && inst[1] == float_ty
                    {
                        let nbits = bits ^ 0x8000_0000;
                        let cid = if let Some(&id) = f32_by_bits.get(&nbits) {
                            id
                        } else {
                            let id = *next_id;
                            *next_id += 1;
                            f32_by_bits.insert(nbits, id);
                            const_f32.insert(id, nbits);
                            type_of_const.insert(id, float_ty);
                            new_consts.push((float_ty, id, nbits));
                            id
                        };
                        remap.insert(inst[2], cid);
                        st.identities += 1;
                    } else if let Some(sinst) = defs.get(&inst[3])
                        && inst_op(sinst) == OP_FNEGATE
                        && sinst.len() == 4
                    {
                        remap.insert(inst[2], sinst[3]);
                        st.identities += 1;
                    }
                }
                OP_EXT_INST if inst.len() == 6 && inst[3] == glsl_ext && inst[4] == GLSL_FABS => {
                    if let Some(&bits) = const_f32.get(&inst[5])
                        && inst[1] == float_ty
                    {
                        let abits = bits & 0x7fff_ffff;
                        let cid = if let Some(&id) = f32_by_bits.get(&abits) {
                            id
                        } else {
                            let id = *next_id;
                            *next_id += 1;
                            f32_by_bits.insert(abits, id);
                            const_f32.insert(id, abits);
                            type_of_const.insert(id, float_ty);
                            new_consts.push((float_ty, id, abits));
                            id
                        };
                        remap.insert(inst[2], cid);
                        st.identities += 1;
                    } else if let Some(sinst) = defs.get(&inst[5]) {
                        if inst_op(sinst) == OP_FNEGATE && sinst.len() == 4 {
                            replacements.push((bi, ii, enc(OP_EXT_INST, &[inst[1], inst[2], glsl_ext, GLSL_FABS, sinst[3]])));
                            st.identities += 1;
                        } else if inst_op(sinst) == OP_EXT_INST
                            && sinst.len() == 6
                            && sinst[3] == glsl_ext
                            && sinst[4] == GLSL_FABS
                        {
                            remap.insert(inst[2], inst[5]);
                            st.identities += 1;
                        }
                    }
                }
                OP_EXT_INST
                    if inst.len() == 7
                        && inst[3] == glsl_ext
                        && matches!(inst[4], GLSL_NMAX | GLSL_NMIN) =>
                {
                    if inst[5] == inst[6] {
                        remap.insert(inst[2], inst[5]);
                        st.identities += 1;
                    }
                }
                OP_IEQUAL if inst.len() == 5 && inst[1] == bool_ty && inst[3] == inst[4] && true_id != 0 => {
                    remap.insert(inst[2], true_id);
                    st.identities += 1;
                }
                OP_INOT_EQUAL if inst.len() == 5 && inst[1] == bool_ty && inst[3] == inst[4] && false_id != 0 => {
                    remap.insert(inst[2], false_id);
                    st.identities += 1;
                }
                op if op == Op::CompositeConstruct as u32 && inst.len() >= 5 => {
                    // Collapse CompositeConstruct(Bitcast(Extract(v, 0)), ..., Bitcast(Extract(v, k-1)))
                    // into a single OpBitcast %res_ty %v.
                    let elems = &inst[3..];
                    let mut src_vec = 0u32;
                    let mut ok = true;
                    for (idx, &el) in elems.iter().enumerate() {
                        let Some(bci) = defs.get(&el) else { ok = false; break };
                        if inst_op(bci) != OP_BITCAST || bci.len() != 4 { ok = false; break; }
                        let Some(exi) = defs.get(&bci[3]) else { ok = false; break };
                        if inst_op(exi) != Op::CompositeExtract as u32 || exi.len() != 5 || exi[4] as usize != idx {
                            ok = false;
                            break;
                        }
                        if idx == 0 {
                            src_vec = exi[3];
                        } else if exi[3] != src_vec {
                            ok = false;
                            break;
                        }
                    }
                    if ok
                        && src_vec != 0
                        && let Some(&src_ty) = ty_of.get(&src_vec)
                        && let Some(&(src_cnt, src_bits)) = vec_info.get(&src_ty)
                        && let Some(&(dst_cnt, dst_bits)) = vec_info.get(&inst[1])
                        && src_cnt as usize == elems.len()
                        && dst_cnt as usize == elems.len()
                        && src_bits == dst_bits
                    {
                        replacements.push((bi, ii, enc(OP_BITCAST, &[inst[1], inst[2], src_vec])));
                        st.bitcasts += 1;
                    }
                }
                OP_FORD_EQ if inst.len() == 5 && inst[1] == bool_ty => {
                    let (id, a, e) = (inst[2], inst[3], inst[4]);
                    if a == e && finite_f32.contains(&a) && true_id != 0 {
                        remap.insert(id, true_id);
                        st.zero_cmp += 1;
                        continue;
                    }
                    if let (Some(&ab), Some(&eb)) = (const_f32.get(&a), const_f32.get(&e))
                        && true_id != 0
                        && false_id != 0
                    {
                        let eq = f32::from_bits(ab) == f32::from_bits(eb);
                        remap.insert(id, if eq { true_id } else { false_id });
                        st.zero_cmp += 1;
                        continue;
                    }
                    let other = if is_f32_zero(const_f32, e) {
                        Some(a)
                    } else if is_f32_zero(const_f32, a) {
                        Some(e)
                    } else {
                        None
                    };
                    if let Some(x) = other {
                        if nonzero_f32.contains(&x) && false_id != 0 {
                            remap.insert(id, false_id);
                            st.zero_cmp += 1;
                        } else if let Some(xinst) = defs.get(&x) {
                            if inst_op(xinst) == OP_FNEGATE && xinst.len() == 4 && zero_f32 != 0 {
                                replacements.push((bi, ii, enc(OP_FORD_EQ, &[bool_ty, id, xinst[3], zero_f32])));
                                st.zero_cmp += 1;
                            } else if inst_op(xinst) == OP_EXT_INST
                                && xinst.len() == 6
                                && xinst[3] == glsl_ext
                                && xinst[4] == GLSL_FABS
                                && zero_f32 != 0
                            {
                                replacements.push((bi, ii, enc(OP_FORD_EQ, &[bool_ty, id, xinst[5], zero_f32])));
                                st.zero_cmp += 1;
                            } else if inst_op(xinst) == OP_SELECT && xinst.len() == 6 {
                                if is_f32_zero(const_f32, xinst[4]) && nonzero_f32.contains(&xinst[5]) {
                                    remap.insert(id, xinst[3]);
                                    st.zero_cmp += 1;
                                } else if is_f32_zero(const_f32, xinst[5]) && nonzero_f32.contains(&xinst[4]) {
                                    replacements.push((bi, ii, enc(OP_LOGICAL_NOT, &[bool_ty, id, xinst[3]])));
                                    st.zero_cmp += 1;
                                }
                            }
                        }
                    }
                }
                OP_FORD_LT if inst.len() == 5 && inst[1] == bool_ty && zero_f32 != 0 => {
                    let (id, a, e) = (inst[2], inst[3], inst[4]);
                    if is_f32_fltmin(const_f32, e)
                        && let Some(ainst) = defs.get(&a)
                        && inst_op(ainst) == OP_EXT_INST
                        && ainst.len() == 6
                        && ainst[3] == glsl_ext
                        && ainst[4] == GLSL_FABS
                    {
                        if nonzero_norm.contains(&ainst[5]) && false_id != 0 {
                            remap.insert(id, false_id);
                            st.fltmin_lowered += 1;
                        } else if no_subnorm.contains(&ainst[5]) {
                            replacements.push((bi, ii, enc(OP_FORD_EQ, &[bool_ty, id, ainst[5], zero_f32])));
                            st.fltmin_lowered += 1;
                        }
                    }
                }
                op if op == Op::LogicalNot as u32 && inst.len() == 4 && inst[1] == bool_ty => {
                    if let Some(sinst) = defs.get(&inst[3])
                        && sinst.len() == 5
                    {
                        let inv_op = match inst_op(sinst) {
                            x if x == OP_IEQUAL => Some(OP_INOT_EQUAL),
                            x if x == OP_INOT_EQUAL => Some(OP_IEQUAL),
                            x if x == Op::ULessThan as u32 => Some(Op::UGreaterThanEqual as u32),
                            x if x == Op::ULessThanEqual as u32 => Some(Op::UGreaterThan as u32),
                            x if x == Op::UGreaterThan as u32 => Some(Op::ULessThanEqual as u32),
                            x if x == Op::UGreaterThanEqual as u32 => Some(Op::ULessThan as u32),
                            x if x == Op::SLessThan as u32 => Some(Op::SGreaterThanEqual as u32),
                            x if x == Op::SLessThanEqual as u32 => Some(Op::SGreaterThan as u32),
                            x if x == Op::SGreaterThan as u32 => Some(Op::SLessThanEqual as u32),
                            x if x == Op::SGreaterThanEqual as u32 => Some(Op::SLessThan as u32),
                            _ => None,
                        };
                        if let Some(nop) = inv_op {
                            replacements.push((bi, ii, enc(nop, &[bool_ty, inst[2], sinst[3], sinst[4]])));
                            st.identities += 1;
                        }
                    }
                }
                op if op == Op::BitFieldUExtract as u32
                    && inst.len() == 6
                    && const_u32.get(&inst[4]) == Some(&0)
                    && const_u32.get(&inst[5]) == Some(&32) =>
                {
                    if ty_of.get(&inst[3]) == Some(&inst[1]) {
                        remap.insert(inst[2], inst[3]);
                        st.identities += 1;
                    }
                }
                OP_SELECT if inst.len() == 6 && inst[1] == float_ty => {
                    let (id, c, t, e) = (inst[2], inst[3], inst[4], inst[5]);
                    if t == e {
                        remap.insert(id, t);
                        st.identities += 1;
                    } else if is_f32_zero(const_f32, t)
                        && let Some(cinst) = defs.get(&c)
                        && inst_op(cinst) == OP_FORD_EQ
                        && cinst.len() == 5
                        && let Some(x) = if is_f32_zero(const_f32, cinst[4]) {
                            Some(cinst[3])
                        } else if is_f32_zero(const_f32, cinst[3]) {
                            Some(cinst[4])
                        } else {
                            None
                        }
                        && let Some(einst) = defs.get(&e)
                        && inst_op(einst) == OP_EXT_INST
                        && einst.len() == 8
                        && einst[3] == glsl_ext
                        && einst[4] == GLSL_FMA
                        && is_f32_zero(const_f32, einst[7])
                    {
                        // IEEE 754: if x == ±0.0 and other operand is finite, fma(x, other, +0.0) == +0.0.
                        let (fa, fb) = (einst[5], einst[6]);
                        let other_fin = if fa == x {
                            finite_f32.contains(&fb)
                        } else if fb == x {
                            finite_f32.contains(&fa)
                        } else {
                            false
                        };
                        if other_fin {
                            remap.insert(id, e);
                            st.finite_fma_sel += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let _ = next_id;
    for (bi, ii, inst) in replacements {
        f.blocks[bi].insts[ii] = inst;
    }
    if !remap.is_empty() {
        remap_func(f, &remap);
    }
    st
}
