//! Integer known-bits / range and `no_subnorm` dataflow helpers for
//! [`super::dom`] (`VICTORY_PBR_SLIM=1`).

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::finite_flow_int::IntInfo;
use super::super::finite_flow_spv::{
    int_and, int_ashr, int_bf_sextract, int_bf_uextract, int_lshr, int_not, int_or, int_shl,
    int_xor,
};
use super::super::guard_spv::{Inst, OP_BITCAST, OP_COPY_OBJECT, OP_EXT_INST, OP_FNEGATE, OP_SELECT, ops_of};
use super::dom::{ABS_MASK, MAX_ITERS, ModFacts, SIGN_BIT, WIDEN_AFTER, is_modelled_int_sign, match_const_mask};

const OP_PHI: u32 = Op::Phi as u32;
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
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;

const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;
const GLSL_NCLAMP: u32 = 81;

fn bit_no_subnorm(bits: u32) -> bool {
    (bits & ABS_MASK) == 0 || (bits >> 23 & 0xff) != 0
}

pub(super) fn analyze_int(
    w: &[u32],
    insts: &[Inst],
    (fstart, fend): (usize, usize),
    facts: &ModFacts<'_>,
) -> HashMap<u32, IntInfo> {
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

pub(super) fn compute_no_subnorm(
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
    for (&id, &b) in facts.const_int {
        if bit_no_subnorm(b) {
            ns.insert(id);
        }
    }
    let mut cands: Vec<usize> = Vec::new();
    #[allow(clippy::needless_range_loop)] for idx in fstart + 1..fend {
        let (i, o) = (insts[idx], ops_of(w, insts[idx]));
        if o.len() < 2 {
            continue;
        }
        let res = o[1];
        if facts.is_int32_ty(o[0]) {
            if is_modelled_int_sign(i, o, facts) {
                cands.push(idx);
            }
            continue;
        }
        if o[0] != facts.f32_ty {
            continue;
        }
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
                } else {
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
                OP_BITCAST if o.len() == 3 => ns.contains(&o[2]) || ns.contains(&facts.resolve_f32(o[2])),
                OP_BITWISE_XOR | OP_BITWISE_OR if o.len() == 4 => {
                    match_const_mask(facts, o[2], o[3], SIGN_BIT).is_some_and(|x| ns.contains(&x))
                }
                OP_BITWISE_AND if o.len() == 4 => {
                    match_const_mask(facts, o[2], o[3], ABS_MASK).is_some_and(|x| ns.contains(&x))
                }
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
