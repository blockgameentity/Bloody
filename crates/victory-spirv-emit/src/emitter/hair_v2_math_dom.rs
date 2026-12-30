//! Strictly-IEEE float domain analyses (`no_subnorm`, `finite_f32`,
//! `nonzero_f32`, `nonzero_normal_f32`) for [`super::math`].

use victory_spirv::det::{HashMap, HashSet};

use super::super::ir::{
    FuncIr, GLSL_CEIL, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN,
    GLSL_RSQRT, GLSL_SQRT, GLSL_TRUNC, GLSL_UNPACK_HALF2X16, OP_CONVERT_STOF, OP_CONVERT_UTOF,
    OP_EXT_INST, OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE, OP_FSUB, OP_PHI, OP_SELECT, inst_op,
};

pub(in super::super) const FLT_MIN_BITS: u32 = 0x0080_0000; // 1.17549435e-38f

pub(in super::super) fn compute_no_subnorm(
    f: &FuncIr,
    glsl_ext: u32,
    float_ty: u32,
    has_ftz: bool,
    const_f32: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let mut set: HashSet<u32> = HashSet::default();
    let mut utof_ids: HashSet<u32> = HashSet::default();
    for (&id, &bits) in const_f32 {
        let exp = (bits >> 23) & 0xff;
        let mant = bits & 0x7f_ffff;
        if exp != 0 || mant == 0 {
            set.insert(id);
        }
    }
    for b in &f.blocks {
        for inst in &b.insts {
            if inst.len() >= 3 && inst[1] == float_ty && inst_op(inst) == OP_CONVERT_UTOF {
                utof_ids.insert(inst[2]);
            }
        }
    }
    let is_c_ge_1e_30 = |id: u32| -> bool {
        const_f32.get(&id).is_some_and(|&b| {
            let v = f32::from_bits(b);
            v.is_finite() && v.abs() >= 1e-30
        })
    };
    let is_pos_norm_c = |id: u32| -> bool {
        const_f32.get(&id).is_some_and(|&b| {
            let v = f32::from_bits(b);
            !v.is_nan() && v >= f32::from_bits(FLT_MIN_BITS)
        })
    };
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
                    OP_FMUL if inst.len() == 5 => {
                        (is_c_ge_1e_30(inst[3]) && utof_ids.contains(&inst[4]))
                            || (is_c_ge_1e_30(inst[4]) && utof_ids.contains(&inst[3]))
                    }
                    OP_EXT_INST if inst.len() >= 6 && inst[3] == glsl_ext => match inst[4] {
                        GLSL_FLOOR | GLSL_CEIL | GLSL_TRUNC | GLSL_ROUND_EVEN | GLSL_SQRT
                        | GLSL_RSQRT | GLSL_UNPACK_HALF2X16 => true,
                        GLSL_FABS => set.contains(&inst[5]),
                        GLSL_NMIN | GLSL_NMAX if inst.len() == 7 => {
                            (set.contains(&inst[5]) && set.contains(&inst[6]))
                                || (inst[4] == GLSL_NMAX
                                    && (is_pos_norm_c(inst[5]) || is_pos_norm_c(inst[6])))
                        }
                        GLSL_FMA if has_ftz => true,
                        GLSL_FMA if inst.len() == 8 && const_f32.get(&inst[7]) == Some(&0) => {
                            (is_c_ge_1e_30(inst[5]) && utof_ids.contains(&inst[6]))
                                || (is_c_ge_1e_30(inst[6]) && utof_ids.contains(&inst[5]))
                        }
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
                    _ => has_ftz && matches!(op, OP_FADD | OP_FSUB | OP_FDIV),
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

/// Values proven to be `>= +0.0`, `-0.0`, `+Inf`, or `NaN` (never strictly `< 0.0`).
/// Sound for `FOrdLessThan(FAbs(x), c) -> FOrdLessThan(x, c)` (for `c > 0`) and
/// `FOrdLessThan(x, FLT_MIN) -> FOrdEqual(x, +0.0)` (when also in `no_subnorm`).
pub(in super::super) fn compute_nonneg_or_nan(
    f: &FuncIr,
    glsl_ext: u32,
    float_ty: u32,
    const_f32: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let mut set: HashSet<u32> = HashSet::default();
    for (&id, &bits) in const_f32 {
        let sign = bits & 0x8000_0000;
        let is_nzero = bits == 0x8000_0000;
        let is_nan = (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0;
        if sign == 0 || is_nzero || is_nan {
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
                    OP_CONVERT_UTOF => true,
                    OP_FMUL | OP_FDIV if inst.len() == 5 => {
                        (op == OP_FMUL && inst[3] == inst[4])
                            || (set.contains(&inst[3]) && set.contains(&inst[4]))
                    }
                    OP_EXT_INST if inst.len() >= 6 && inst[3] == glsl_ext => match inst[4] {
                        GLSL_FABS | GLSL_SQRT | GLSL_RSQRT => true,
                        GLSL_NMAX if inst.len() == 7 => {
                            set.contains(&inst[5]) || set.contains(&inst[6])
                        }
                        GLSL_NMIN if inst.len() == 7 => {
                            set.contains(&inst[5]) && set.contains(&inst[6])
                        }
                        GLSL_FMA if inst.len() == 8 => {
                            set.contains(&inst[5])
                                && set.contains(&inst[6])
                                && set.contains(&inst[7])
                        }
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

pub(in super::super) fn compute_finite_f32(
    f: &FuncIr,
    glsl_ext: u32,
    float_ty: u32,
    const_f32: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let is_fin_bits = |b: u32| ((b >> 23) & 0xff) != 0xff;
    let is_fin_const = |id: u32| const_f32.get(&id).is_some_and(|&b| is_fin_bits(b));
    let is_pos_fin = |id: u32| -> bool {
        const_f32
            .get(&id)
            .is_some_and(|&b| f32::from_bits(b) > 0.0 && f32::from_bits(b).is_finite())
    };
    let nonneg = compute_nonneg_or_nan(f, glsl_ext, float_ty, const_f32);
    let mut set: HashSet<u32> = HashSet::default();
    let mut pos_lb: HashSet<u32> = HashSet::default();
    let mut lo_bounded: HashSet<u32> = HashSet::default();
    let mut hi_bounded: HashSet<u32> = HashSet::default();
    let mut utof_ids: HashSet<u32> = HashSet::default();
    for (&id, &bits) in const_f32 {
        if is_fin_bits(bits) {
            set.insert(id);
            lo_bounded.insert(id);
            hi_bounded.insert(id);
            if f32::from_bits(bits) > 0.0 {
                pos_lb.insert(id);
            }
        }
    }
    for b in &f.blocks {
        for inst in &b.insts {
            if inst.len() >= 3 && inst[1] == float_ty && inst_op(inst) == OP_CONVERT_UTOF {
                utof_ids.insert(inst[2]);
            }
        }
    }
    let is_small_fin_c = |id: u32| -> bool {
        const_f32.get(&id).is_some_and(|&b| {
            let v = f32::from_bits(b);
            v.is_finite() && v.abs() < 1e28
        })
    };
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
                if !lo_bounded.contains(&id)
                    && (nonneg.contains(&id)
                        || (op == OP_EXT_INST
                            && inst.len() == 7
                            && inst[3] == glsl_ext
                            && inst[4] == GLSL_NMAX
                            && (lo_bounded.contains(&inst[5]) || lo_bounded.contains(&inst[6]))))
                {
                    lo_bounded.insert(id);
                    changed = true;
                }
                if !hi_bounded.contains(&id)
                    && op == OP_EXT_INST
                    && inst.len() == 7
                    && inst[3] == glsl_ext
                    && inst[4] == GLSL_NMIN
                    && (hi_bounded.contains(&inst[5]) || hi_bounded.contains(&inst[6]))
                {
                    hi_bounded.insert(id);
                    changed = true;
                }
                if set.contains(&id) {
                    continue;
                }
                let ok = match op {
                    OP_CONVERT_UTOF | OP_CONVERT_STOF => true,
                    OP_FNEGATE if inst.len() == 4 => set.contains(&inst[3]),
                    OP_FMUL if inst.len() == 5 => {
                        (is_small_fin_c(inst[3]) && utof_ids.contains(&inst[4]))
                            || (is_small_fin_c(inst[4]) && utof_ids.contains(&inst[3]))
                    }
                    OP_FDIV if inst.len() == 5 => {
                        is_fin_const(inst[3]) && pos_lb.contains(&inst[4])
                    }
                    OP_EXT_INST if inst.len() >= 6 && inst[3] == glsl_ext => match inst[4] {
                        GLSL_RSQRT => pos_lb.contains(&inst[5]),
                        GLSL_SQRT => set.contains(&inst[5]) && nonneg.contains(&inst[5]),
                        GLSL_FABS => set.contains(&inst[5]),
                        GLSL_NMIN if inst.len() == 7 => {
                            (set.contains(&inst[5]) && set.contains(&inst[6]))
                                || (is_fin_const(inst[5]) && lo_bounded.contains(&inst[6]))
                                || (is_fin_const(inst[6]) && lo_bounded.contains(&inst[5]))
                        }
                        GLSL_NMAX if inst.len() == 7 => {
                            (set.contains(&inst[5]) && set.contains(&inst[6]))
                                || (is_fin_const(inst[5]) && hi_bounded.contains(&inst[6]))
                                || (is_fin_const(inst[6]) && hi_bounded.contains(&inst[5]))
                        }
                        GLSL_FMA if inst.len() == 8 && const_f32.get(&inst[7]) == Some(&0) => {
                            (is_small_fin_c(inst[5]) && utof_ids.contains(&inst[6]))
                                || (is_small_fin_c(inst[6]) && utof_ids.contains(&inst[5]))
                        }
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

pub(super) fn compute_nonzero_f32(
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

pub(super) fn compute_nonzero_normal_f32(
    f: &FuncIr,
    glsl_ext: u32,
    float_ty: u32,
    const_f32: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let is_pos_norm = |id: u32| -> bool {
        const_f32.get(&id).is_some_and(|&b| {
            let v = f32::from_bits(b);
            v >= f32::from_bits(FLT_MIN_BITS)
        })
    };
    let mut set: HashSet<u32> = HashSet::default();
    for (&id, &bits) in const_f32 {
        let v = f32::from_bits(bits);
        if !v.is_nan() && v.abs() >= f32::from_bits(FLT_MIN_BITS) {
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
                        is_pos_norm(inst[5]) || is_pos_norm(inst[6])
                    }
                    OP_EXT_INST
                        if inst.len() == 6 && inst[3] == glsl_ext && inst[4] == GLSL_FABS =>
                    {
                        set.contains(&inst[5])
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
