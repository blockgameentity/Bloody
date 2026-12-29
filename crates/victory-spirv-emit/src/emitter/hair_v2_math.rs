//! Strictly bit-exact algebraic cleanups, post-`mem2reg` `FLT_MIN` lowering
//! on `no_subnorm` values, proven-finite `Select(a == 0, 0, Fma(a, b, 0))`
//! elimination, and loop strength reduction for [`super::hair_v2`].

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    FuncIr, GLSL_CEIL, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN,
    GLSL_RSQRT, GLSL_SQRT, GLSL_TRUNC, GLSL_UNPACK_HALF2X16, ModuleIr, OP_BITCAST, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_CONVERT_STOF, OP_CONVERT_UTOF, OP_EXT_INST, OP_FADD, OP_FDIV, OP_FNEGATE,
    OP_FORD_EQ, OP_FORD_LT, OP_IADD, OP_IMUL, OP_ISUB, OP_PHI, OP_SELECT, OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_LOGICAL, def_id, enc, inst_op, prune_dead_pure, remap_func,
};
use super::lsr::loop_strength_reduce;

const FLT_MIN_BITS: u32 = 0x0080_0000; // 1.17549435e-38f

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
    let const_f32 = m.const_f32.clone();
    let const_u32 = m.const_u32.clone();
    let type_of_const = m.type_of_const.clone();
    let false_id = if bool_ty != 0 { m.get_or_add_bool(false) } else { 0 };
    let zero_f32 = m.f32_by_bits.get(&0).copied().unwrap_or(0);
    let mut next_id = m.word_header[3];

    for f in &mut m.funcs {
        let s = run_func(
            f,
            glsl_ext,
            bool_ty,
            float_ty,
            has_ftz,
            zero_f32,
            false_id,
            &const_f32,
            &const_u32,
            &type_of_const,
            &mut next_id,
        );
        stats.add(s);
        if use_lsr {
            stats.lsr += loop_strength_reduce(f, &const_u32, &mut next_id);
        }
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
    false_id: u32,
    const_f32: &HashMap<u32, u32>,
    const_u32: &HashMap<u32, u32>,
    type_of_const: &HashMap<u32, u32>,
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

    // Compute strictly-IEEE `no_subnorm`, strictly-finite, and strictly-nonzero Sets.
    let no_subnorm = compute_no_subnorm(f, glsl_ext, float_ty, has_ftz, const_f32);
    let finite_f32 = compute_finite_f32(f, glsl_ext, float_ty, const_f32);
    let nonzero_f32 = compute_nonzero_f32(f, glsl_ext, float_ty, const_f32);

    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut replacements: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let is_f32_zero = |id: u32| -> bool { const_f32.get(&id) == Some(&0) };
    let is_f32_fltmin = |id: u32| -> bool { const_f32.get(&id) == Some(&FLT_MIN_BITS) };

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
                    if let Some(sinst) = defs.get(&inst[3])
                        && inst_op(sinst) == OP_FNEGATE
                        && sinst.len() == 4
                    {
                        remap.insert(inst[2], sinst[3]);
                        st.identities += 1;
                    }
                }
                OP_EXT_INST if inst.len() == 6 && inst[3] == glsl_ext && inst[4] == GLSL_FABS => {
                    if let Some(sinst) = defs.get(&inst[5]) {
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
                OP_FORD_EQ if inst.len() == 5 && inst[1] == bool_ty => {
                    let (id, a, e) = (inst[2], inst[3], inst[4]);
                    let other = if is_f32_zero(e) {
                        Some(a)
                    } else if is_f32_zero(a) {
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
                            }
                        }
                    }
                }
                OP_FORD_LT if inst.len() == 5 && inst[1] == bool_ty && zero_f32 != 0 => {
                    let (id, a, e) = (inst[2], inst[3], inst[4]);
                    if is_f32_fltmin(e)
                        && let Some(ainst) = defs.get(&a)
                        && inst_op(ainst) == OP_EXT_INST
                        && ainst.len() == 6
                        && ainst[3] == glsl_ext
                        && ainst[4] == GLSL_FABS
                        && no_subnorm.contains(&ainst[5])
                    {
                        replacements.push((bi, ii, enc(OP_FORD_EQ, &[bool_ty, id, ainst[5], zero_f32])));
                        st.fltmin_lowered += 1;
                    }
                }
                OP_SELECT if inst.len() == 6 && inst[1] == float_ty => {
                    let (id, c, t, e) = (inst[2], inst[3], inst[4], inst[5]);
                    if t == e {
                        remap.insert(id, t);
                        st.identities += 1;
                    } else if is_f32_zero(t)
                        && let Some(cinst) = defs.get(&c)
                        && inst_op(cinst) == OP_FORD_EQ
                        && cinst.len() == 5
                        && let Some(x) = if is_f32_zero(cinst[4]) {
                            Some(cinst[3])
                        } else if is_f32_zero(cinst[3]) {
                            Some(cinst[4])
                        } else {
                            None
                        }
                        && let Some(einst) = defs.get(&e)
                        && inst_op(einst) == OP_EXT_INST
                        && einst.len() == 8
                        && einst[3] == glsl_ext
                        && einst[4] == GLSL_FMA
                        && is_f32_zero(einst[7])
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

fn compute_no_subnorm(
    f: &FuncIr,
    glsl_ext: u32,
    float_ty: u32,
    has_ftz: bool,
    const_f32: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let mut set: HashSet<u32> = HashSet::default();
    for (&id, &bits) in const_f32 {
        let exp = (bits >> 23) & 0xff;
        let mant = bits & 0x7f_ffff;
        if exp != 0 || mant == 0 {
            set.insert(id);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.len() < 3 || inst[1] != float_ty || set.contains(&inst[2]) {
                    continue;
                }
                let op = inst_op(inst);
                let ok = match op {
                    OP_CONVERT_UTOF | OP_CONVERT_STOF => true,
                    OP_FNEGATE if inst.len() == 4 => set.contains(&inst[3]),
                    OP_EXT_INST if inst.len() >= 6 && inst[3] == glsl_ext => match inst[4] {
                        GLSL_FLOOR | GLSL_CEIL | GLSL_TRUNC | GLSL_ROUND_EVEN | GLSL_SQRT
                        | GLSL_RSQRT | GLSL_UNPACK_HALF2X16 => true,
                        GLSL_FABS => set.contains(&inst[5]),
                        GLSL_NMIN | GLSL_NMAX if inst.len() == 7 => {
                            set.contains(&inst[5]) && set.contains(&inst[6])
                        }
                        GLSL_FMA if has_ftz => true,
                        _ => false,
                    },
                    OP_SELECT if inst.len() == 6 => set.contains(&inst[4]) && set.contains(&inst[5]),
                    OP_PHI if inst.len() >= 5 => {
                        let mut k = 3;
                        let mut all = true;
                        while k + 1 < inst.len() {
                            if !set.contains(&inst[k]) {
                                all = false;
                                break;
                            }
                            k += 2;
                        }
                        all
                    }
                    _ => has_ftz && matches!(op, OP_FADD | super::ir::OP_FSUB | OP_FDIV),
                };
                if ok {
                    set.insert(inst[2]);
                    changed = true;
                }
            }
        }
    }
    set
}

fn compute_finite_f32(
    f: &FuncIr,
    glsl_ext: u32,
    float_ty: u32,
    const_f32: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let is_fin_bits = |b: u32| ((b >> 23) & 0xff) != 0xff;
    let is_pos_fin = |id: u32| -> bool {
        const_f32
            .get(&id)
            .is_some_and(|&b| f32::from_bits(b) > 0.0 && f32::from_bits(b).is_finite())
    };
    let mut set: HashSet<u32> = HashSet::default();
    let mut pos_lb: HashSet<u32> = HashSet::default();
    for (&id, &bits) in const_f32 {
        if is_fin_bits(bits) {
            set.insert(id);
            if f32::from_bits(bits) > 0.0 {
                pos_lb.insert(id);
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.len() < 3 || inst[1] != float_ty {
                    continue;
                }
                let op = inst_op(inst);
                let id = inst[2];
                if !pos_lb.contains(&id)
                    && op == OP_EXT_INST
                    && inst.len() == 7
                    && inst[3] == glsl_ext
                    && inst[4] == GLSL_NMAX
                    && (is_pos_fin(inst[5]) || is_pos_fin(inst[6]))
                {
                    pos_lb.insert(id);
                    changed = true;
                }
                if set.contains(&id) {
                    continue;
                }
                let ok = match op {
                    OP_CONVERT_UTOF | OP_CONVERT_STOF => true,
                    OP_FNEGATE if inst.len() == 4 => set.contains(&inst[3]),
                    OP_FDIV if inst.len() == 5 => is_fin_bits(const_f32.get(&inst[3]).copied().unwrap_or(0x7f80_0000)) && pos_lb.contains(&inst[4]),
                    OP_EXT_INST if inst.len() >= 6 && inst[3] == glsl_ext => match inst[4] {
                        GLSL_RSQRT => pos_lb.contains(&inst[5]),
                        GLSL_FABS => set.contains(&inst[5]),
                        GLSL_NMIN | GLSL_NMAX if inst.len() == 7 => set.contains(&inst[5]) && set.contains(&inst[6]),
                        _ => false,
                    },
                    OP_SELECT if inst.len() == 6 => set.contains(&inst[4]) && set.contains(&inst[5]),
                    _ => false,
                };
                if ok {
                    set.insert(id);
                    changed = true;
                }
            }
        }
    }
    set
}

fn compute_nonzero_f32(
    f: &FuncIr,
    glsl_ext: u32,
    float_ty: u32,
    const_f32: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let is_pos = |id: u32| -> bool {
        const_f32.get(&id).is_some_and(|&b| f32::from_bits(b) > 0.0)
    };
    let mut set: HashSet<u32> = HashSet::default();
    for (&id, &bits) in const_f32 {
        let v = f32::from_bits(bits);
        if v != 0.0 && !v.is_nan() {
            set.insert(id);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.len() < 3 || inst[1] != float_ty || set.contains(&inst[2]) {
                    continue;
                }
                let ok = match inst_op(inst) {
                    OP_EXT_INST
                        if inst.len() == 7 && inst[3] == glsl_ext && inst[4] == GLSL_NMAX =>
                    {
                        is_pos(inst[5]) || is_pos(inst[6])
                    }
                    OP_FNEGATE if inst.len() == 4 => set.contains(&inst[3]),
                    OP_SELECT if inst.len() == 6 => set.contains(&inst[4]) && set.contains(&inst[5]),
                    _ => false,
                };
                if ok {
                    set.insert(inst[2]);
                    changed = true;
                }
            }
        }
    }
    set
}
