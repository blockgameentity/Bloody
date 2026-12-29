//! Strictly-IEEE float domain analyses (`no_subnorm`, `finite_f32`,
//! `nonzero_f32`, `nonzero_normal_f32`) for [`super::math`].

use victory_spirv::det::{HashMap, HashSet};

use super::super::ir::{
    FuncIr, GLSL_CEIL, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN,
    GLSL_RSQRT, GLSL_SQRT, GLSL_TRUNC, GLSL_UNPACK_HALF2X16, OP_CONVERT_STOF, OP_CONVERT_UTOF,
    OP_EXT_INST, OP_FADD, OP_FDIV, OP_FNEGATE, OP_FSUB, OP_PHI, OP_SELECT, inst_op,
};

pub(super) const FLT_MIN_BITS: u32 = 0x0080_0000; // 1.17549435e-38f

pub(super) fn compute_no_subnorm(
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

pub(super) fn compute_finite_f32(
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
                    OP_FDIV if inst.len() == 5 => {
                        is_fin_bits(const_f32.get(&inst[3]).copied().unwrap_or(0x7f80_0000))
                            && pos_lb.contains(&inst[4])
                    }
                    OP_EXT_INST if inst.len() >= 6 && inst[3] == glsl_ext => match inst[4] {
                        GLSL_RSQRT => pos_lb.contains(&inst[5]),
                        GLSL_FABS => set.contains(&inst[5]),
                        GLSL_NMIN | GLSL_NMAX if inst.len() == 7 => {
                            set.contains(&inst[5]) && set.contains(&inst[6])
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
