//! IEEE-754 f32 domain fact propagation for [`super::fp`].

use victory_spirv::det::{HashMap, HashSet};

use super::super::ir::{
    Cfg, FnBlock, GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_FRACT,
    GLSL_INVERSE_SQRT, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SIN, GLSL_SQRT, GLSL_TRUNC,
    ModMeta, OP_COMPOSITE_EXTRACT, OP_CONVERT_STOF, OP_CONVERT_UTOF, OP_EXT_INST, OP_FADD,
    OP_FDIV, OP_FMUL, OP_FNEGATE, OP_FSUB, OP_PHI, OP_SELECT,
};

#[derive(Clone, Copy, Default)]
pub(super) struct F32Facts {
    pub(super) nonneg: bool,
    pub(super) pos_normal: bool,
    pub(super) finite: bool,
    pub(super) non_nan: bool,
    pub(super) non_subnormal: bool,
    pub(super) in_u32_range: bool,
}

impl F32Facts {
    fn join(self, o: Self) -> Self {
        Self {
            nonneg: self.nonneg && o.nonneg,
            pos_normal: self.pos_normal && o.pos_normal,
            finite: self.finite && o.finite,
            non_nan: self.non_nan && o.non_nan,
            non_subnormal: self.non_subnormal && o.non_subnormal,
            in_u32_range: self.in_u32_range && o.in_u32_range,
        }
    }
}

fn facts_const(v: f32) -> F32Facts {
    F32Facts {
        nonneg: v.is_finite() && v >= 0.0 && !v.is_sign_negative(),
        pos_normal: v.is_finite() && v >= f32::MIN_POSITIVE,
        finite: v.is_finite(),
        non_nan: !v.is_nan(),
        non_subnormal: !v.is_subnormal(),
        in_u32_range: v.is_finite() && (0.0..4_294_967_296.0).contains(&v),
    }
}

pub(super) fn propagate_facts(
    blocks: &[FnBlock],
    cfg: &Cfg,
    meta: &ModMeta,
    frag_coord_loads: &HashSet<u32>,
    unpack_half_ids: &HashSet<u32>,
) -> HashMap<u32, F32Facts> {
    let mut facts: HashMap<u32, F32Facts> = HashMap::default();
    for (&id, &bits) in &meta.const_f32_bits {
        facts.insert(id, facts_const(f32::from_bits(bits)));
    }
        // Propagate F32Facts in 2 RPO passes.
        for _ in 0..2 {
            for &bi in &cfg.rpo {
                for ins in &blocks[bi].insts {
                    let op = ins[0] & 0xffff;
                    let nf = match op {
                        OP_COMPOSITE_EXTRACT
                            if ins.len() == 5
                                && ins[1] == meta.f32_ty
                                && frag_coord_loads.contains(&ins[3])
                                && (ins[4] == 0 || ins[4] == 1) =>
                        {
                            // gl_FragCoord.x/y are strictly finite screen coordinates in [0, 2^32).
                            (
                                ins[2],
                                F32Facts {
                                    nonneg: true,
                                    pos_normal: true, // pixel centers >= 0.5
                                    finite: true,
                                    non_nan: true,
                                    non_subnormal: true,
                                    in_u32_range: true,
                                },
                            )
                        }
                        OP_COMPOSITE_EXTRACT
                            if ins.len() == 5
                                && ins[1] == meta.f32_ty
                                && unpack_half_ids.contains(&ins[3]) =>
                        {
                            (
                                ins[2],
                                F32Facts {
                                    nonneg: false,
                                    pos_normal: false,
                                    finite: false,
                                    non_nan: false,
                                    non_subnormal: true,
                                    in_u32_range: false,
                                },
                            )
                        }
                        OP_CONVERT_UTOF if ins.len() == 4 && ins[1] == meta.f32_ty => (
                            ins[2],
                            F32Facts {
                                nonneg: true,
                                pos_normal: false,
                                finite: true,
                                non_nan: true,
                                non_subnormal: true,
                                in_u32_range: true,
                            },
                        ),
                        OP_CONVERT_STOF if ins.len() == 4 && ins[1] == meta.f32_ty => (
                            ins[2],
                            F32Facts {
                                nonneg: false,
                                pos_normal: false,
                                finite: true,
                                non_nan: true,
                                non_subnormal: true,
                                in_u32_range: false,
                            },
                        ),
                        OP_FNEGATE if ins.len() == 4 && ins[1] == meta.f32_ty => {
                            let f = facts.get(&ins[3]).copied().unwrap_or_default();
                            (
                                ins[2],
                                F32Facts {
                                    nonneg: false,
                                    pos_normal: false,
                                    finite: f.finite,
                                    non_nan: f.non_nan,
                                    non_subnormal: f.non_subnormal,
                                    in_u32_range: false,
                                },
                            )
                        }
                        OP_FADD if ins.len() == 5 && ins[1] == meta.f32_ty => {
                            let fa = facts.get(&ins[3]).copied().unwrap_or_default();
                            let fb = facts.get(&ins[4]).copied().unwrap_or_default();
                            let pos_normal = (fa.nonneg && fb.pos_normal)
                                || (fb.nonneg && fa.pos_normal);
                            let nonneg = fa.nonneg && fb.nonneg;
                            let non_nan = pos_normal || nonneg || (fa.finite && fb.finite);
                            (
                                ins[2],
                                F32Facts {
                                    nonneg,
                                    pos_normal,
                                    finite: false,
                                    non_nan,
                                    non_subnormal: pos_normal,
                                    in_u32_range: false,
                                },
                            )
                        }
                        OP_FSUB if ins.len() == 5 && ins[1] == meta.f32_ty => {
                            let fa = facts.get(&ins[3]).copied().unwrap_or_default();
                            let fb = facts.get(&ins[4]).copied().unwrap_or_default();
                            (
                                ins[2],
                                F32Facts {
                                    nonneg: false,
                                    pos_normal: false,
                                    finite: false,
                                    non_nan: fa.finite && fb.finite,
                                    non_subnormal: false,
                                    in_u32_range: false,
                                },
                            )
                        }
                        OP_FMUL if ins.len() == 5 && ins[1] == meta.f32_ty => {
                            let fa = facts.get(&ins[3]).copied().unwrap_or_default();
                            let fb = facts.get(&ins[4]).copied().unwrap_or_default();
                            let same_sq = ins[3] == ins[4] && fa.non_nan;
                            let safe_prod =
                                same_sq || (fa.finite && fb.finite) || (fa.pos_normal && fb.pos_normal);
                            let nonneg =
                                same_sq || (safe_prod && fa.nonneg && fb.nonneg);
                            (
                                ins[2],
                                F32Facts {
                                    nonneg,
                                    pos_normal: false,
                                    finite: false,
                                    non_nan: safe_prod,
                                    non_subnormal: false,
                                    in_u32_range: false,
                                },
                            )
                        }
                        OP_FDIV if ins.len() == 5 && ins[1] == meta.f32_ty => {
                            let fa = facts.get(&ins[3]).copied().unwrap_or_default();
                            let fb = facts.get(&ins[4]).copied().unwrap_or_default();
                            let nonneg =
                                fa.pos_normal && fa.finite && fb.pos_normal && fb.finite;
                            (
                                ins[2],
                                F32Facts {
                                    nonneg,
                                    pos_normal: false,
                                    finite: false,
                                    non_nan: nonneg,
                                    non_subnormal: false,
                                    in_u32_range: false,
                                },
                            )
                        }
                        OP_EXT_INST
                            if ins.len() >= 6
                                && ins[1] == meta.f32_ty
                                && ins[3] == meta.glsl_id =>
                        {
                            match ins[4] {
                                GLSL_FABS if ins.len() == 6 => {
                                    let f = facts.get(&ins[5]).copied().unwrap_or_default();
                                    (
                                        ins[2],
                                        F32Facts {
                                            nonneg: f.finite,
                                            pos_normal: false,
                                            finite: f.finite,
                                            non_nan: f.non_nan,
                                            non_subnormal: f.non_subnormal,
                                            in_u32_range: false,
                                        },
                                    )
                                }
                                GLSL_SIN | GLSL_COS if ins.len() == 6 => (
                                    ins[2],
                                    F32Facts {
                                        nonneg: false,
                                        pos_normal: false,
                                        finite: false,
                                        non_nan: false,
                                        non_subnormal: false,
                                        in_u32_range: false,
                                    },
                                ),
                                GLSL_FRACT if ins.len() == 6 => (
                                    ins[2],
                                    F32Facts {
                                        nonneg: true,
                                        pos_normal: false,
                                        finite: true,
                                        non_nan: true,
                                        non_subnormal: false,
                                        in_u32_range: true,
                                    },
                                ),
                                GLSL_EXP2 if ins.len() == 6 => {
                                    let f = facts.get(&ins[5]).copied().unwrap_or_default();
                                    (
                                        ins[2],
                                        F32Facts {
                                            nonneg: f.non_nan,
                                            pos_normal: false,
                                            finite: false,
                                            non_nan: f.non_nan,
                                            non_subnormal: false,
                                            in_u32_range: false,
                                        },
                                    )
                                }
                                GLSL_SQRT | GLSL_INVERSE_SQRT if ins.len() == 6 => {
                                    let f = facts.get(&ins[5]).copied().unwrap_or_default();
                                    (
                                        ins[2],
                                        F32Facts {
                                            nonneg: f.nonneg,
                                            pos_normal: false,
                                            finite: false,
                                            non_nan: f.nonneg,
                                            non_subnormal: false,
                                            in_u32_range: false,
                                        },
                                    )
                                }
                                GLSL_ROUND_EVEN | GLSL_TRUNC | GLSL_FLOOR | GLSL_CEIL
                                    if ins.len() == 6 =>
                                {
                                    let f = facts.get(&ins[5]).copied().unwrap_or_default();
                                    (
                                        ins[2],
                                        F32Facts {
                                            nonneg: f.nonneg,
                                            pos_normal: f.pos_normal,
                                            finite: f.finite,
                                            non_nan: f.non_nan,
                                            non_subnormal: true,
                                            in_u32_range: f.in_u32_range,
                                        },
                                    )
                                }
                                GLSL_FMA if ins.len() == 8 => {
                                    let fa = facts.get(&ins[5]).copied().unwrap_or_default();
                                    let fb = facts.get(&ins[6]).copied().unwrap_or_default();
                                    let fc = facts.get(&ins[7]).copied().unwrap_or_default();
                                    let same_sq = ins[5] == ins[6] && fa.non_nan;
                                    let prod_nonneg = same_sq
                                        || (fa.nonneg
                                            && fb.nonneg
                                            && ((fa.finite && fb.finite)
                                                || (fa.pos_normal && fb.pos_normal)));
                                    let prod_non_nan = prod_nonneg
                                        || (fa.finite && fb.finite)
                                        || (fa.pos_normal && fb.pos_normal);
                                    if prod_nonneg && fc.nonneg {
                                        (
                                            ins[2],
                                            F32Facts {
                                                nonneg: true,
                                                pos_normal: fc.pos_normal,
                                                finite: false,
                                                non_nan: true,
                                                non_subnormal: fc.pos_normal,
                                                in_u32_range: false,
                                            },
                                        )
                                    } else if prod_non_nan && fc.finite {
                                        (
                                            ins[2],
                                            F32Facts {
                                                nonneg: false,
                                                pos_normal: false,
                                                finite: false,
                                                non_nan: true,
                                                non_subnormal: false,
                                                in_u32_range: false,
                                            },
                                        )
                                    } else {
                                        continue;
                                    }
                                }
                                GLSL_NMAX if ins.len() == 7 => {
                                    let fa = facts.get(&ins[5]).copied().unwrap_or_default();
                                    let fb = facts.get(&ins[6]).copied().unwrap_or_default();
                                    let pos_normal = fa.pos_normal || fb.pos_normal;
                                    (
                                        ins[2],
                                        F32Facts {
                                            nonneg: fa.nonneg || fb.nonneg,
                                            pos_normal,
                                            finite: fa.finite && fb.finite,
                                            non_nan: fa.non_nan || fb.non_nan,
                                            non_subnormal: fa.non_subnormal && fb.non_subnormal,
                                            in_u32_range: false,
                                        },
                                    )
                                }
                                GLSL_NMIN if ins.len() == 7 => {
                                    let fa = facts.get(&ins[5]).copied().unwrap_or_default();
                                    let fb = facts.get(&ins[6]).copied().unwrap_or_default();
                                    (
                                        ins[2],
                                        F32Facts {
                                            nonneg: fa.nonneg && fb.nonneg,
                                            pos_normal: fa.pos_normal && fb.pos_normal,
                                            finite: fa.finite || fb.finite,
                                            non_nan: fa.non_nan || fb.non_nan,
                                            non_subnormal: fa.non_subnormal && fb.non_subnormal,
                                            in_u32_range: (fa.nonneg && fb.in_u32_range)
                                                || (fb.nonneg && fa.in_u32_range),
                                        },
                                    )
                                }
                                _ => continue,
                            }
                        }
                        OP_SELECT if ins.len() == 6 && ins[1] == meta.f32_ty => {
                            let fa = facts.get(&ins[4]).copied().unwrap_or_default();
                            let fb = facts.get(&ins[5]).copied().unwrap_or_default();
                            (ins[2], fa.join(fb))
                        }
                        OP_PHI if ins.len() >= 5 && ins[1] == meta.f32_ty => {
                            let mut acc = facts.get(&ins[3]).copied().unwrap_or_default();
                            for &v in ins[5..].iter().step_by(2) {
                                acc = acc.join(facts.get(&v).copied().unwrap_or_default());
                            }
                            (ins[2], acc)
                        }
                        _ => continue,
                    };
                    facts.insert(nf.0, nf.1);
                }
            }
        }

    facts
}
