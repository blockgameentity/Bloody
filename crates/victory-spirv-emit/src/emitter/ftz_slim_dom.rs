//! Fast O(N) `f32` finiteness, non-negativity, and no-subnormal analysis for
//! [`super::ftz_slim`], reusing [`super::super::finite_flow::Domain`].
//!
//! Tracks two distinct `no_subnorm` sets:
//! - [`Analysis::strict_ns`]: 100% IEEE-754 exact (even without FTZ hardware).
//! - [`Analysis::ftz_ns`]: exact under host-FTZ semantics (when the module
//!   declares `DenormFlushToZero 32`, every f32 value entering a compare is
//!   flushed; otherwise only FTZ-ALU outputs and closures over them are
//!   included, excluding bare `OpFMul` per `legacy_facts.rs` and raw loads/bitcasts).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::super::finite_flow::{
    Domain, add_domain, div_domain, exp2_domain, fma_domain, fract_domain, log2_domain,
    max_domain, min_domain, mul_domain, round_op_domain, rsq_domain, sin_cos_domain, sqrt_domain,
};
use super::super::guard_spv::{Inst, OP_BITCAST, OP_COPY_OBJECT, OP_EXT_INST, OP_FNEGATE, OP_SELECT, ops_of};

pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_FADD: u32 = Op::FAdd as u32;
pub(super) const OP_FSUB: u32 = Op::FSub as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_FDIV: u32 = Op::FDiv as u32;
pub(super) const OP_CONVERT_S_TO_F: u32 = Op::ConvertSToF as u32;
pub(super) const OP_CONVERT_U_TO_F: u32 = Op::ConvertUToF as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_DREF_IMPLICIT: u32 = Op::ImageSampleDrefImplicitLod as u32;
pub(super) const OP_DREF_EXPLICIT: u32 = Op::ImageSampleDrefExplicitLod as u32;

pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_FRACT: u32 = 10;
pub(super) const GLSL_SIN: u32 = 13;
pub(super) const GLSL_COS: u32 = 14;
pub(super) const GLSL_EXP2: u32 = 29;
pub(super) const GLSL_LOG2: u32 = 30;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INVERSE_SQRT: u32 = 32;
pub(super) const GLSL_FMIN: u32 = 37;
pub(super) const GLSL_FMAX: u32 = 40;
pub(super) const GLSL_FCLAMP: u32 = 43;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_UNPACK_HALF2X16: u32 = 62;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;
pub(super) const GLSL_NCLAMP: u32 = 81;

const MAX_ITERS: usize = 20;
const WIDEN_AFTER: u8 = 4;

pub(super) struct ModInfo<'a> {
    pub(super) f32_ty: u32,
    pub(super) bool_ty: u32,
    pub(super) glsl_id: u32,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) ftz32: bool,
    pub(super) const_f32: &'a HashMap<u32, u32>,
    pub(super) const_int: &'a HashMap<u32, u32>,
    pub(super) type_of: &'a HashMap<u32, u32>,
    pub(super) unpack_half: &'a HashSet<u32>,
}

pub(super) struct Analysis {
    pub(super) dom: HashMap<u32, Domain>,
    pub(super) strict_ns: HashSet<u32>,
    pub(super) ftz_ns: HashSet<u32>,
}

impl Analysis {
    #[inline]
    pub(super) fn domain(&self, id: u32, const_f32: &HashMap<u32, u32>) -> Domain {
        if let Some(&b) = const_f32.get(&id) {
            return Domain::from_bits(b);
        }
        self.dom.get(&id).copied().unwrap_or(Domain::TOP)
    }
}

#[inline]
fn bit_no_subnorm(bits: u32) -> bool {
    (bits & 0x7fff_ffff) == 0 || ((bits >> 23) & 0xff) != 0
}

fn fmin_dom(a: Domain, b: Domain) -> Domain {
    if a == Domain::EMPTY || b == Domain::EMPTY {
        return Domain::EMPTY;
    }
    let mut d = min_domain(a, b);
    if a.may_nan || b.may_nan {
        d.may_nan = true;
    }
    d
}

fn fmax_dom(a: Domain, b: Domain) -> Domain {
    if a == Domain::EMPTY || b == Domain::EMPTY {
        return Domain::EMPTY;
    }
    let mut d = max_domain(a, b);
    if a.may_nan || b.may_nan {
        d.may_nan = true;
    }
    d
}

fn is_modelled_f32(i: Inst, o: &[u32], glsl_id: u32) -> bool {
    matches!(
        i.op,
        OP_PHI | OP_COPY_OBJECT | OP_BITCAST | OP_FNEGATE | OP_FADD | OP_FSUB | OP_FMUL
            | OP_FDIV | OP_SELECT | OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F
            | OP_DREF_IMPLICIT | OP_DREF_EXPLICIT
    ) || (i.op == OP_COMPOSITE_EXTRACT && o.len() == 4 && o[3] <= 1)
        || (i.op == OP_EXT_INST
            && o.len() >= 5
            && o[2] == glsl_id
            && matches!(
                o[3],
                GLSL_FABS | GLSL_NMIN | GLSL_NMAX | GLSL_NCLAMP | GLSL_FMIN | GLSL_FMAX
                    | GLSL_FCLAMP | GLSL_FMA | GLSL_INVERSE_SQRT | GLSL_SQRT | GLSL_EXP2
                    | GLSL_LOG2 | GLSL_FRACT | GLSL_SIN | GLSL_COS | GLSL_FLOOR | GLSL_CEIL
                    | GLSL_TRUNC | GLSL_ROUND_EVEN
            ))
}

fn transfer_f32(
    i: Inst,
    o: &[u32],
    dom: &HashMap<u32, Domain>,
    info: &ModInfo<'_>,
) -> Domain {
    let get = |id: u32| -> Domain {
        if let Some(&b) = info.const_f32.get(&id) {
            return Domain::from_bits(b);
        }
        dom.get(&id).copied().unwrap_or(Domain::TOP)
    };
    match i.op {
        OP_PHI => o[2..].as_chunks::<2>().0.iter().fold(Domain::EMPTY, |a, p| a.join(get(p[0]))),
        OP_COPY_OBJECT if o.len() == 3 => get(o[2]),
        OP_BITCAST if o.len() == 3 => {
            if info.type_of.get(&o[2]).copied() == Some(info.f32_ty) {
                get(o[2])
            } else if let Some(&c) = info.const_int.get(&o[2]) {
                Domain::from_bits(c)
            } else {
                Domain::TOP
            }
        }
        OP_DREF_IMPLICIT | OP_DREF_EXPLICIT => {
            Domain::from_bits(0).join(Domain::from_bits(1.0f32.to_bits()))
        }
        OP_FNEGATE if o.len() == 3 => get(o[2]).apply_mods(false, true),
        OP_FADD if o.len() == 4 => add_domain(get(o[2]), get(o[3])),
        OP_FSUB if o.len() == 4 => add_domain(get(o[2]), get(o[3]).apply_mods(false, true)),
        OP_FMUL if o.len() == 4 => {
            let (a, b) = (get(o[2]), get(o[3]));
            if o[2] == o[3] && a.has_non_nan() {
                let mut d = mul_domain(a, a);
                if d.has_non_nan() && d.lo <= 0.0 {
                    d.lo = 0.0;
                }
                d.may_neg_zero = false;
                d
            } else {
                mul_domain(a, b)
            }
        }
        OP_FDIV if o.len() == 4 => div_domain(get(o[2]), get(o[3])),
        OP_SELECT if o.len() == 5 => {
            if info.false_id != 0 && o[2] == info.false_id {
                get(o[4])
            } else if info.true_id != 0 && o[2] == info.true_id {
                get(o[3])
            } else {
                get(o[3]).join(get(o[4]))
            }
        }
        OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F if o.len() == 3 => {
            let mut d = Domain::TOP;
            d.may_nan = false;
            d.lo = if i.op == OP_CONVERT_U_TO_F { 0.0 } else { -(2.0f32.powi(31)) };
            d.hi = 2.0f32.powi(32);
            d.may_neg_zero = false;
            d
        }
        OP_COMPOSITE_EXTRACT if o.len() == 4 && o[3] <= 1 && info.unpack_half.contains(&o[2]) => {
            let mut d = Domain::TOP;
            d.lo = -65504.0;
            d.hi = 65504.0;
            d
        }
        OP_EXT_INST if o.len() >= 5 && o[2] == info.glsl_id => match o[3] {
            GLSL_FABS if o.len() == 5 => get(o[4]).apply_mods(true, false),
            GLSL_NMIN if o.len() == 6 => min_domain(get(o[4]), get(o[5])),
            GLSL_NMAX if o.len() == 6 => max_domain(get(o[4]), get(o[5])),
            GLSL_NCLAMP if o.len() == 7 => min_domain(max_domain(get(o[4]), get(o[5])), get(o[6])),
            GLSL_FMIN if o.len() == 6 => fmin_dom(get(o[4]), get(o[5])),
            GLSL_FMAX if o.len() == 6 => fmax_dom(get(o[4]), get(o[5])),
            GLSL_FCLAMP if o.len() == 7 => fmin_dom(fmax_domain(get(o[4]), get(o[5])), get(o[6])),
            GLSL_FMA if o.len() == 7 => fma_domain(get(o[4]), get(o[5]), get(o[6])),
            GLSL_INVERSE_SQRT if o.len() == 5 => rsq_domain(get(o[4])),
            GLSL_SQRT if o.len() == 5 => sqrt_domain(get(o[4])),
            GLSL_EXP2 if o.len() == 5 => exp2_domain(get(o[4])),
            GLSL_LOG2 if o.len() == 5 => log2_domain(get(o[4])),
            GLSL_FRACT if o.len() == 5 => fract_domain(get(o[4])),
            GLSL_SIN | GLSL_COS if o.len() == 5 => sin_cos_domain(get(o[4])),
            GLSL_FLOOR if o.len() == 5 => round_op_domain(get(o[4]), "v_floor_f32"),
            GLSL_CEIL if o.len() == 5 => round_op_domain(get(o[4]), "v_ceil_f32"),
            GLSL_TRUNC if o.len() == 5 => round_op_domain(get(o[4]), "v_trunc_f32"),
            GLSL_ROUND_EVEN if o.len() == 5 => round_op_domain(get(o[4]), "v_rndne_f32"),
            _ => Domain::TOP,
        },
        _ => Domain::TOP,
    }
}

#[inline]
fn fmax_domain(a: Domain, b: Domain) -> Domain {
    fmax_dom(a, b)
}

pub(super) fn analyze(
    w: &[u32],
    insts: &[Inst],
    (fstart, fend): (usize, usize),
    info: &ModInfo<'_>,
) -> Analysis {
    let mut dom: HashMap<u32, Domain> = HashMap::default();
    let mut changes: HashMap<u32, u8> = HashMap::default();
    let mut f_idxs: Vec<usize> = Vec::new();
    for (idx, &i) in insts.iter().enumerate().take(fend).skip(fstart + 1) {
        let o = ops_of(w, i);
        if o.len() >= 2 && o[0] == info.f32_ty && is_modelled_f32(i, o, info.glsl_id) {
            dom.insert(o[1], Domain::EMPTY);
            f_idxs.push(idx);
        }
    }
    for _ in 0..MAX_ITERS {
        let mut chg = false;
        for &idx in &f_idxs {
            let (i, o) = (insts[idx], ops_of(w, insts[idx]));
            let res = o[1];
            let nd = transfer_f32(i, o, &dom, info);
            let old = dom.get(&res).copied().unwrap_or(Domain::TOP);
            let cnt = changes.get(&res).copied().unwrap_or(0);
            let next = if cnt >= WIDEN_AFTER { old.widen(nd) } else { old.join(nd) };
            if next != old {
                dom.insert(res, next);
                changes.insert(res, cnt.saturating_add(1));
                chg = true;
            }
        }
        if !chg {
            break;
        }
    }

    let strict_ns = compute_no_subnorm(w, insts, (fstart, fend), info, false);
    let ftz_ns = compute_no_subnorm(w, insts, (fstart, fend), info, true);
    Analysis { dom, strict_ns, ftz_ns }
}

fn compute_no_subnorm(
    w: &[u32],
    insts: &[Inst],
    (fstart, fend): (usize, usize),
    info: &ModInfo<'_>,
    ftz_alu: bool,
) -> HashSet<u32> {
    let mut ns: HashSet<u32> = HashSet::default();
    for (&id, &b) in info.const_f32 {
        if bit_no_subnorm(b) {
            ns.insert(id);
        }
    }
    let mut cands: Vec<usize> = Vec::new();
    for (idx, &i) in insts.iter().enumerate().take(fend).skip(fstart + 1) {
        let o = ops_of(w, i);
        if o.len() < 2 || o[0] != info.f32_ty {
            continue;
        }
        let res = o[1];
        match i.op {
            OP_CONVERT_U_TO_F | OP_CONVERT_S_TO_F => {
                ns.insert(res);
            }
            OP_DREF_IMPLICIT | OP_DREF_EXPLICIT => {
                ns.insert(res);
            }
            OP_COMPOSITE_EXTRACT if o.len() == 4 && o[3] <= 1 && info.unpack_half.contains(&o[2]) => {
                ns.insert(res);
            }
            // Under host-FTZ, ALU outputs are flushed to zero (never nonzero subnormals).
            // Bare OpFMul is excluded unless the module explicitly declares DenormFlushToZero 32
            // (NVIDIA's FMUL is not always .FTZ, per legacy_facts.rs).
            OP_FADD | OP_FSUB | OP_FDIV if ftz_alu => {
                ns.insert(res);
            }
            OP_FMUL if ftz_alu && info.ftz32 => {
                ns.insert(res);
            }
            OP_BITCAST if o.len() == 3 => {
                if info.const_int.get(&o[2]).is_some_and(|&c| bit_no_subnorm(c)) {
                    ns.insert(res);
                } else if info.type_of.get(&o[2]).copied() == Some(info.f32_ty) {
                    cands.push(idx);
                }
            }
            OP_EXT_INST if o.len() >= 5 && o[2] == info.glsl_id => match o[3] {
                GLSL_FLOOR | GLSL_CEIL | GLSL_TRUNC | GLSL_ROUND_EVEN | GLSL_INVERSE_SQRT
                | GLSL_SQRT => {
                    ns.insert(res);
                }
                GLSL_FMA | GLSL_EXP2 | GLSL_LOG2 | GLSL_SIN | GLSL_COS | GLSL_FRACT if ftz_alu => {
                    ns.insert(res);
                }
                GLSL_FABS | GLSL_NMIN | GLSL_NMAX | GLSL_NCLAMP | GLSL_FMIN | GLSL_FMAX
                | GLSL_FCLAMP => cands.push(idx),
                _ => {}
            },
            OP_FNEGATE | OP_COPY_OBJECT | OP_SELECT | OP_PHI => cands.push(idx),
            _ => {}
        }
    }
    for _ in 0..MAX_ITERS {
        let mut chg = false;
        for &idx in &cands {
            let (i, o) = (insts[idx], ops_of(w, insts[idx]));
            let res = o[1];
            if ns.contains(&res) {
                continue;
            }
            let ok = match i.op {
                OP_FNEGATE | OP_COPY_OBJECT | OP_BITCAST if o.len() == 3 => ns.contains(&o[2]),
                OP_SELECT if o.len() == 5 => ns.contains(&o[3]) && ns.contains(&o[4]),
                OP_PHI if o.len() >= 4 => {
                    let mut any_other = false;
                    let all_ok = o[2..].as_chunks::<2>().0.iter().all(|p| {
                        p[0] == res || {
                            any_other = true;
                            ns.contains(&p[0])
                        }
                    });
                    any_other && all_ok
                }
                OP_EXT_INST if o.len() >= 5 && o[2] == info.glsl_id => match o[3] {
                    GLSL_FABS if o.len() == 5 => ns.contains(&o[4]),
                    GLSL_NMIN | GLSL_NMAX | GLSL_FMIN | GLSL_FMAX if o.len() == 6 => {
                        ns.contains(&o[4]) && ns.contains(&o[5])
                    }
                    GLSL_NCLAMP | GLSL_FCLAMP if o.len() == 7 => {
                        ns.contains(&o[4]) && ns.contains(&o[5]) && ns.contains(&o[6])
                    }
                    _ => false,
                },
                _ => false,
            };
            if ok {
                ns.insert(res);
                chg = true;
            }
        }
        if !chg {
            break;
        }
    }
    ns
}
