//! Scalar/vector `f32` interval, finiteness, and no-subnormal dataflow analysis
//! for [`super::legacy_mul_finite`], reusing [`super::finite_flow::Domain`] and
//! [`super::finite_flow_int::IntInfo`].

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::finite_flow::{
    Domain, add_domain, cvt_f32_f16_domain, div_domain, exp2_domain, fma_domain, fract_domain,
    i32_range_to_f32_domain, known_bits_domain, log2_domain, max_domain, min_domain, mul_domain,
    round_op_domain, rsq_domain, sin_cos_domain, sqrt_domain, u32_range_to_f32_domain,
};
use super::super::finite_flow_int::IntInfo;
use super::super::finite_flow_spv::{
    int_and, int_ashr, int_bf_sextract, int_bf_uextract, int_lshr, int_not, int_or, int_shl,
    int_xor,
};
use super::super::guard_spv::{Inst, OP_BITCAST, OP_COPY_OBJECT, OP_EXT_INST, OP_FNEGATE, OP_SELECT, ops_of};

const OP_PHI: u32 = Op::Phi as u32;
const OP_FADD: u32 = Op::FAdd as u32;
const OP_FSUB: u32 = Op::FSub as u32;
const OP_FMUL: u32 = Op::FMul as u32;
const OP_FDIV: u32 = Op::FDiv as u32;
const OP_DREF_IMPLICIT: u32 = Op::ImageSampleDrefImplicitLod as u32;
const OP_DREF_EXPLICIT: u32 = Op::ImageSampleDrefExplicitLod as u32;
const OP_CONVERT_S_TO_F: u32 = Op::ConvertSToF as u32;
const OP_CONVERT_U_TO_F: u32 = Op::ConvertUToF as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_NOT: u32 = Op::Not as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_LSHR: u32 = Op::ShiftRightLogical as u32;
const OP_ASHR: u32 = Op::ShiftRightArithmetic as u32;
const OP_BF_UEXTRACT: u32 = Op::BitFieldUExtract as u32;
const OP_BF_SEXTRACT: u32 = Op::BitFieldSExtract as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;

const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMA: u32 = 50;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;
const GLSL_NCLAMP: u32 = 81;

const MAX_ITERS: usize = 24;
const WIDEN_AFTER: u8 = 4;

pub(super) struct ModFacts<'a> {
    pub(super) f32_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) glsl_id: u32,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) vec_f32_len: &'a HashMap<u32, u8>,
    pub(super) type_of: &'a HashMap<u32, u32>,
    pub(super) const_f32: &'a HashMap<u32, u32>,
    pub(super) const_int: &'a HashMap<u32, u32>,
    pub(super) copy_src: &'a HashMap<u32, u32>,
    pub(super) bc_src: &'a HashMap<u32, u32>,
    pub(super) unpack_half: &'a HashMap<u32, u32>,
}

impl ModFacts<'_> {
    pub(super) fn is_int32_ty(&self, ty: u32) -> bool {
        (self.u32_ty != 0 && ty == self.u32_ty) || (self.i32_ty != 0 && ty == self.i32_ty)
    }

    pub(super) fn resolve_f32(&self, mut id: u32) -> u32 {
        for _ in 0..8 {
            if let Some(&s) = self.copy_src.get(&id) {
                id = s;
                continue;
            }
            if self.type_of.get(&id).copied() == Some(self.f32_ty) {
                break;
            }
            if let Some(&s) = self.bc_src.get(&id) {
                id = s;
                continue;
            }
            break;
        }
        id
    }

    pub(super) fn is_zero_const(&self, id: u32) -> bool {
        self.const_f32.get(&self.resolve_f32(id)).is_some_and(|&b| (b & 0x7fff_ffff) == 0)
    }
}

pub(super) struct FnAnalysis {
    pub(super) dom: HashMap<u32, Domain>,
    pub(super) no_subnorm: HashSet<u32>,
}

fn bit_no_subnorm(bits: u32) -> bool {
    (bits & 0x7fff_ffff) == 0 || (bits >> 23 & 0xff) != 0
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

pub(super) fn analyze(
    w: &[u32],
    insts: &[Inst],
    (fstart, fend): (usize, usize),
    facts: &ModFacts<'_>,
) -> Option<FnAnalysis> {
    let int_dom = analyze_int(w, insts, (fstart, fend), facts);
    let get_i = |id: u32| -> IntInfo {
        facts
            .const_int
            .get(&id)
            .or_else(|| facts.const_f32.get(&id))
            .map_or_else(|| int_dom.get(&id).copied().unwrap_or(IntInfo::TOP), |&b| IntInfo::exact(b))
    };

    let mut dom: HashMap<u32, Domain> = facts.const_f32.iter().map(|(&k, &b)| (k, Domain::from_bits(b))).collect();
    let mut vdom: HashMap<u32, [Domain; 4]> = HashMap::new();
    let (mut f_changes, mut v_changes): (HashMap<u32, u8>, HashMap<u32, u8>) = Default::default();
    let (mut f_idxs, mut v_idxs): (Vec<usize>, Vec<usize>) = Default::default();

    #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
        let (i, o) = (insts[idx], ops_of(w, insts[idx]));
        if o.len() < 2 {
            continue;
        }
        if o[0] == facts.f32_ty && is_modelled_f32(i, o, facts.glsl_id) {
            dom.insert(o[1], Domain::EMPTY);
            f_idxs.push(idx);
        } else if facts.vec_f32_len.contains_key(&o[0])
            && matches!(i.op, OP_COMPOSITE_CONSTRUCT | OP_PHI | OP_SELECT | OP_COPY_OBJECT)
        {
            vdom.insert(o[1], [Domain::EMPTY; 4]);
            v_idxs.push(idx);
        }
    }

    let get_d = |m: &HashMap<u32, Domain>, id: u32| -> Domain {
        if let Some(&b) = facts.const_f32.get(&id) {
            return Domain::from_bits(b);
        }
        let r = facts.resolve_f32(id);
        facts.const_f32.get(&r).map_or_else(|| m.get(&r).copied().unwrap_or(Domain::TOP), |&b| Domain::from_bits(b))
    };

    let mut converged = false;
    for _ in 0..MAX_ITERS {
        let mut chg = false;
        for &idx in &v_idxs {
            let (i, o) = (insts[idx], ops_of(w, insts[idx]));
            let (res, n) = (o[1], facts.vec_f32_len[&o[0]] as usize);
            let mut nv = [Domain::TOP; 4];
            match i.op {
                OP_COMPOSITE_CONSTRUCT if o.len() == 2 + n => {
                    for c in 0..n {
                        nv[c] = get_d(&dom, o[2 + c]);
                    }
                }
                OP_COPY_OBJECT if o.len() == 3 => {
                    if let Some(&sv) = vdom.get(&o[2]) {
                        nv = sv;
                    }
                }
                OP_SELECT if o.len() == 5 => {
                    let a = vdom.get(&o[3]).copied().unwrap_or([Domain::TOP; 4]);
                    let b = vdom.get(&o[4]).copied().unwrap_or([Domain::TOP; 4]);
                    for c in 0..n {
                        nv[c] = a[c].join(b[c]);
                    }
                }
                OP_PHI => {
                    for c in 0..n {
                        nv[c] = o[2..].as_chunks::<2>().0.iter().fold(Domain::EMPTY, |acc, p| {
                            acc.join(vdom.get(&p[0]).map_or(Domain::TOP, |sv| sv[c]))
                        });
                    }
                }
                _ => {}
            }
            let old = vdom.get(&res).copied().unwrap_or([Domain::TOP; 4]);
            let cnt = v_changes.get(&res).copied().unwrap_or(0);
            let mut next = old;
            let mut any = false;
            for c in 0..n {
                let nc = if cnt >= WIDEN_AFTER { old[c].widen(nv[c]) } else { old[c].join(nv[c]) };
                if nc != old[c] {
                    next[c] = nc;
                    any = true;
                }
            }
            if any {
                vdom.insert(res, next);
                v_changes.insert(res, cnt.saturating_add(1));
                chg = true;
            }
        }
        for &idx in &f_idxs {
            let (i, o) = (insts[idx], ops_of(w, insts[idx]));
            let res = o[1];
            let nd = transfer_f32(i, o, &dom, &vdom, &int_dom, get_i, get_d, facts);
            let old = dom.get(&res).copied().unwrap_or(Domain::TOP);
            let cnt = f_changes.get(&res).copied().unwrap_or(0);
            let next = if cnt >= WIDEN_AFTER { old.widen(nd) } else { old.join(nd) };
            if next != old {
                dom.insert(res, next);
                f_changes.insert(res, cnt.saturating_add(1));
                chg = true;
            }
        }
        if !chg {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }

    let no_subnorm = compute_no_subnorm(w, insts, (fstart, fend), &int_dom, facts);
    Some(FnAnalysis { dom, no_subnorm })
}

fn is_modelled_f32(i: Inst, o: &[u32], glsl_id: u32) -> bool {
    matches!(
        i.op,
        OP_PHI | OP_COPY_OBJECT | OP_BITCAST | OP_FNEGATE | OP_FADD | OP_FSUB | OP_FMUL
            | OP_FDIV | OP_SELECT | OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F
            | OP_DREF_IMPLICIT | OP_DREF_EXPLICIT
    ) || (i.op == OP_COMPOSITE_EXTRACT && o.len() == 4 && o[3] <= 3)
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

#[allow(clippy::too_many_arguments)]
fn transfer_f32(
    i: Inst,
    o: &[u32],
    dom: &HashMap<u32, Domain>,
    vdom: &HashMap<u32, [Domain; 4]>,
    int_dom: &HashMap<u32, IntInfo>,
    get_i: impl Fn(u32) -> IntInfo,
    get_d: impl Fn(&HashMap<u32, Domain>, u32) -> Domain,
    facts: &ModFacts<'_>,
) -> Domain {
    match i.op {
        OP_PHI => o[2..].as_chunks::<2>().0.iter().fold(Domain::EMPTY, |a, p| a.join(get_d(dom, p[0]))),
        OP_COPY_OBJECT if o.len() == 3 => get_d(dom, o[2]),
        OP_BITCAST if o.len() == 3 => {
            let s = facts.resolve_f32(o[2]);
            if facts.type_of.get(&s).copied() == Some(facts.f32_ty) {
                get_d(dom, s)
            } else if let Some(&c) = facts.const_int.get(&s) {
                Domain::from_bits(c)
            } else if let Some(&ii) = int_dom.get(&s) {
                known_bits_domain(ii)
            } else {
                Domain::TOP
            }
        }
        OP_DREF_IMPLICIT | OP_DREF_EXPLICIT => Domain::from_bits(0).join(Domain::from_bits(1.0f32.to_bits())),
        OP_FNEGATE if o.len() == 3 => get_d(dom, o[2]).apply_mods(false, true),
        OP_FADD if o.len() == 4 => add_domain(get_d(dom, o[2]), get_d(dom, o[3])),
        OP_FSUB if o.len() == 4 => add_domain(get_d(dom, o[2]), get_d(dom, o[3]).apply_mods(false, true)),
        OP_FMUL if o.len() == 4 => {
            let (a, b) = (get_d(dom, o[2]), get_d(dom, o[3]));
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
        OP_FDIV if o.len() == 4 => div_domain(get_d(dom, o[2]), get_d(dom, o[3])),
        OP_SELECT if o.len() == 5 => {
            if facts.false_id != 0 && o[2] == facts.false_id {
                get_d(dom, o[4])
            } else if facts.true_id != 0 && o[2] == facts.true_id {
                get_d(dom, o[3])
            } else {
                get_d(dom, o[3]).join(get_d(dom, o[4]))
            }
        }
        OP_CONVERT_S_TO_F if o.len() == 3 => {
            let ii = get_i(o[2]);
            i32_range_to_f32_domain(ii.s_lo, ii.s_hi)
        }
        OP_CONVERT_U_TO_F if o.len() == 3 => {
            let ii = get_i(o[2]);
            u32_range_to_f32_domain(ii.u_lo, ii.u_hi)
        }
        OP_COMPOSITE_EXTRACT if o.len() == 4 && o[3] <= 3 => {
            if let Some(&src) = facts.unpack_half.get(&o[2]) {
                let ii = get_i(src);
                let half = if o[3] == 0 { int_and(ii, IntInfo::exact(0xffff)) } else { int_lshr(ii, 16) };
                cvt_f32_f16_domain(half)
            } else {
                vdom.get(&o[2]).map_or(Domain::TOP, |sv| sv[o[3] as usize])
            }
        }
        OP_EXT_INST if o.len() >= 5 && o[2] == facts.glsl_id => match o[3] {
            GLSL_FABS if o.len() == 5 => get_d(dom, o[4]).apply_mods(true, false),
            GLSL_NMIN if o.len() == 6 => min_domain(get_d(dom, o[4]), get_d(dom, o[5])),
            GLSL_NMAX if o.len() == 6 => max_domain(get_d(dom, o[4]), get_d(dom, o[5])),
            GLSL_NCLAMP if o.len() == 7 => min_domain(max_domain(get_d(dom, o[4]), get_d(dom, o[5])), get_d(dom, o[6])),
            GLSL_FMIN if o.len() == 6 => fmin_dom(get_d(dom, o[4]), get_d(dom, o[5])),
            GLSL_FMAX if o.len() == 6 => fmax_dom(get_d(dom, o[4]), get_d(dom, o[5])),
            GLSL_FCLAMP if o.len() == 7 => fmin_dom(fmax_dom(get_d(dom, o[4]), get_d(dom, o[5])), get_d(dom, o[6])),
            GLSL_FMA if o.len() == 7 => fma_domain(get_d(dom, o[4]), get_d(dom, o[5]), get_d(dom, o[6])),
            GLSL_INVERSE_SQRT if o.len() == 5 => rsq_domain(get_d(dom, o[4])),
            GLSL_SQRT if o.len() == 5 => sqrt_domain(get_d(dom, o[4])),
            GLSL_EXP2 if o.len() == 5 => exp2_domain(get_d(dom, o[4])),
            GLSL_LOG2 if o.len() == 5 => log2_domain(get_d(dom, o[4])),
            GLSL_FRACT if o.len() == 5 => fract_domain(get_d(dom, o[4])),
            GLSL_SIN | GLSL_COS if o.len() == 5 => sin_cos_domain(get_d(dom, o[4])),
            GLSL_FLOOR if o.len() == 5 => round_op_domain(get_d(dom, o[4]), "v_floor_f32"),
            GLSL_CEIL if o.len() == 5 => round_op_domain(get_d(dom, o[4]), "v_ceil_f32"),
            GLSL_TRUNC if o.len() == 5 => round_op_domain(get_d(dom, o[4]), "v_trunc_f32"),
            GLSL_ROUND_EVEN if o.len() == 5 => round_op_domain(get_d(dom, o[4]), "v_rndne_f32"),
            _ => Domain::TOP,
        },
        _ => Domain::TOP,
    }
}

fn analyze_int(w: &[u32], insts: &[Inst], (fstart, fend): (usize, usize), facts: &ModFacts<'_>) -> HashMap<u32, IntInfo> {
    let mut int_dom: HashMap<u32, IntInfo> = facts.const_int.iter().map(|(&k, &b)| (k, IntInfo::exact(b))).collect();
    let mut changes: HashMap<u32, u8> = HashMap::new();
    let mut idxs: Vec<usize> = Vec::new();
    #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
        let (i, o) = (insts[idx], ops_of(w, insts[idx]));
        if o.len() >= 2
            && facts.is_int32_ty(o[0])
            && matches!(
                i.op,
                OP_PHI | OP_COPY_OBJECT | OP_BITCAST | OP_SELECT | OP_BITWISE_AND | OP_BITWISE_OR
                    | OP_BITWISE_XOR | OP_NOT | OP_SHL | OP_LSHR | OP_ASHR | OP_BF_UEXTRACT | OP_BF_SEXTRACT
            )
        {
            int_dom.insert(o[1], IntInfo::EMPTY);
            idxs.push(idx);
        }
    }
    if idxs.is_empty() {
        return int_dom;
    }
    let get_i = |m: &HashMap<u32, IntInfo>, id: u32| -> IntInfo {
        facts
            .const_int
            .get(&id)
            .or_else(|| facts.const_f32.get(&id))
            .map_or_else(|| m.get(&id).copied().unwrap_or(IntInfo::TOP), |&b| IntInfo::exact(b))
    };
    for _ in 0..MAX_ITERS {
        let mut chg = false;
        for &idx in &idxs {
            let (i, o) = (insts[idx], ops_of(w, insts[idx]));
            let res = o[1];
            let ni = match i.op {
                OP_PHI => o[2..].as_chunks::<2>().0.iter().fold(IntInfo::EMPTY, |a, p| a.join(get_i(&int_dom, p[0]))),
                OP_COPY_OBJECT | OP_BITCAST if o.len() == 3 => get_i(&int_dom, o[2]),
                OP_SELECT if o.len() == 5 => {
                    if facts.false_id != 0 && o[2] == facts.false_id {
                        get_i(&int_dom, o[4])
                    } else if facts.true_id != 0 && o[2] == facts.true_id {
                        get_i(&int_dom, o[3])
                    } else {
                        get_i(&int_dom, o[3]).join(get_i(&int_dom, o[4]))
                    }
                }
                OP_BITWISE_AND if o.len() == 4 => int_and(get_i(&int_dom, o[2]), get_i(&int_dom, o[3])),
                OP_BITWISE_OR if o.len() == 4 => int_or(get_i(&int_dom, o[2]), get_i(&int_dom, o[3])),
                OP_BITWISE_XOR if o.len() == 4 => int_xor(get_i(&int_dom, o[2]), get_i(&int_dom, o[3])),
                OP_NOT if o.len() == 3 => int_not(get_i(&int_dom, o[2])),
                OP_SHL if o.len() == 4 => get_i(&int_dom, o[3]).as_const().map_or(IntInfo::TOP, |s| int_shl(get_i(&int_dom, o[2]), s)),
                OP_LSHR if o.len() == 4 => get_i(&int_dom, o[3]).as_const().map_or(IntInfo::TOP, |s| int_lshr(get_i(&int_dom, o[2]), s)),
                OP_ASHR if o.len() == 4 => get_i(&int_dom, o[3]).as_const().map_or(IntInfo::TOP, |s| int_ashr(get_i(&int_dom, o[2]), s)),
                OP_BF_UEXTRACT if o.len() == 5 => match (get_i(&int_dom, o[3]).as_const(), get_i(&int_dom, o[4]).as_const()) {
                    (Some(off), Some(cnt)) => int_bf_uextract(get_i(&int_dom, o[2]), off, cnt),
                    _ => IntInfo::TOP,
                },
                OP_BF_SEXTRACT if o.len() == 5 => match (get_i(&int_dom, o[3]).as_const(), get_i(&int_dom, o[4]).as_const()) {
                    (Some(off), Some(cnt)) => int_bf_sextract(get_i(&int_dom, o[2]), off, cnt),
                    _ => IntInfo::TOP,
                },
                _ => IntInfo::TOP,
            };
            let old = int_dom.get(&res).copied().unwrap_or(IntInfo::TOP);
            let cnt = changes.get(&res).copied().unwrap_or(0);
            let next = if cnt >= WIDEN_AFTER { old.widen(ni) } else { old.join(ni) };
            if next != old {
                int_dom.insert(res, next);
                changes.insert(res, cnt.saturating_add(1));
                chg = true;
            }
        }
        if !chg {
            break;
        }
    }
    int_dom
}

fn compute_no_subnorm(
    w: &[u32],
    insts: &[Inst],
    (fstart, fend): (usize, usize),
    int_dom: &HashMap<u32, IntInfo>,
    facts: &ModFacts<'_>,
) -> HashSet<u32> {
    let mut ns: HashSet<u32> = facts
        .const_f32
        .iter()
        .filter_map(|(&id, &b)| bit_no_subnorm(b).then_some(id))
        .collect();
    let mut cands: Vec<usize> = Vec::new();
    #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
        let (i, o) = (insts[idx], ops_of(w, insts[idx]));
        if o.len() < 2 || o[0] != facts.f32_ty {
            continue;
        }
        let res = o[1];
        match i.op {
            OP_CONVERT_U_TO_F | OP_CONVERT_S_TO_F => {
                ns.insert(res);
            }
            OP_COMPOSITE_EXTRACT if o.len() == 4 && o[3] <= 1 && facts.unpack_half.contains_key(&o[2]) => {
                ns.insert(res);
            }
            OP_BITCAST if o.len() == 3 => {
                let s = facts.resolve_f32(o[2]);
                if facts.const_int.get(&s).is_some_and(|&c| bit_no_subnorm(c))
                    || int_dom.get(&s).is_some_and(|ii| (ii.ones & 0x7f80_0000) != 0 || (ii.zeros & 0x007f_ffff) == 0x007f_ffff)
                {
                    ns.insert(res);
                } else if facts.type_of.get(&s).copied() == Some(facts.f32_ty) {
                    cands.push(idx);
                }
            }
            OP_EXT_INST if o.len() >= 5 && o[2] == facts.glsl_id => match o[3] {
                GLSL_FLOOR | GLSL_CEIL | GLSL_TRUNC | GLSL_ROUND_EVEN | GLSL_INVERSE_SQRT | GLSL_SQRT => {
                    ns.insert(res);
                }
                GLSL_FABS | GLSL_NMIN | GLSL_NMAX | GLSL_NCLAMP | GLSL_FMIN | GLSL_FMAX | GLSL_FCLAMP => cands.push(idx),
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
                OP_FNEGATE | OP_COPY_OBJECT if o.len() == 3 => ns.contains(&o[2]),
                OP_BITCAST if o.len() == 3 => ns.contains(&facts.resolve_f32(o[2])),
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
                OP_EXT_INST if o.len() >= 5 && o[2] == facts.glsl_id => match o[3] {
                    GLSL_FABS if o.len() == 5 => ns.contains(&o[4]),
                    GLSL_NMIN | GLSL_NMAX | GLSL_FMIN | GLSL_FMAX if o.len() == 6 => ns.contains(&o[4]) && ns.contains(&o[5]),
                    GLSL_NCLAMP | GLSL_FCLAMP if o.len() == 7 => ns.contains(&o[4]) && ns.contains(&o[5]) && ns.contains(&o[6]),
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
