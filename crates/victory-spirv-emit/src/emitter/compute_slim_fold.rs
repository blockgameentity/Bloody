//! Per-instruction bit-exact rewrite rules for [`super::compute_slim`].

use victory_spirv::ops::Op;

use super::compute_slim::{Def, Env, GLSL_SMAX, GLSL_SMIN, GLSL_UMAX, GLSL_UMIN, sign_ext, width_mask};
use super::guard_spv::{
    OP_BITCAST, OP_COPY_OBJECT, OP_EXT_INST, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT,
};

const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_NOT: u32 = Op::Not as u32;
const OP_SNEGATE: u32 = Op::SNegate as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_SCONVERT: u32 = Op::SConvert as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_IEQ: u32 = Op::IEqual as u32;
const OP_INE: u32 = Op::INotEqual as u32;
const OP_ULT: u32 = Op::ULessThan as u32;
const OP_ULE: u32 = Op::ULessThanEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_UGE: u32 = Op::UGreaterThanEqual as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;

pub(super) enum Act {
    Alias(u32),
    Emit(u32, Vec<u32>),
}

fn invert_cmp(op: u32) -> Option<u32> {
    Some(match op {
        OP_IEQ => OP_INE,
        OP_INE => OP_IEQ,
        OP_ULT => OP_UGE,
        OP_UGE => OP_ULT,
        OP_ULE => OP_UGT,
        OP_UGT => OP_ULE,
        OP_SLT => OP_SGE,
        OP_SGE => OP_SLT,
        OP_SLE => OP_SGT,
        OP_SGT => OP_SLE,
        // Exact IEEE NaN-preserving inversions (`FOrd*` <-> `FUnord*`).
        180 => 183, // FOrdEqual <-> FUnordNotEqual
        183 => 180,
        182 => 181, // FOrdNotEqual <-> FUnordEqual
        181 => 182,
        184 => 191, // FOrdLessThan <-> FUnordGreaterThanEqual
        191 => 184,
        188 => 187, // FOrdLessThanEqual <-> FUnordGreaterThan
        187 => 188,
        186 => 189, // FOrdGreaterThan <-> FUnordLessThanEqual
        189 => 186,
        190 => 185, // FOrdGreaterThanEqual <-> FUnordLessThan
        185 => 190,
        _ => return None,
    })
}

pub(super) fn fold_inst(e: &mut Env, id: u32, d: &Def) -> Option<Act> {
    if e.decorated.contains(&id) || d.ty == 0 {
        return None;
    }
    let o = &d.ops;
    match d.op {
        OP_COPY_OBJECT if o.len() == 1 && !e.ptr_tys.contains(&d.ty) && e.ty(o[0]) == d.ty => {
            Some(Act::Alias(o[0]))
        }
        OP_BITCAST if o.len() == 1 => {
            if e.ty(o[0]) == d.ty {
                Some(Act::Alias(o[0]))
            } else {
                let inner = e.def(o[0], OP_BITCAST)?;
                (inner.ops.len() == 1 && e.ty(inner.ops[0]) == d.ty).then_some(Act::Alias(inner.ops[0]))
            }
        }
        OP_UCONVERT | OP_SCONVERT if o.len() == 1 => {
            let (src_ty, raw) = e.val(o[0])?;
            let src_w = e.width(src_ty)?;
            let _dst_w = e.width(d.ty)?;
            let v = if d.op == OP_SCONVERT { sign_ext(raw, src_w) as u64 } else { raw & width_mask(src_w) };
            Some(Act::Alias(e.const_int(d.ty, v)?))
        }
        OP_NOT if o.len() == 1 => {
            let w = e.width(d.ty)?;
            let a = e.k_u64(o[0])?;
            Some(Act::Alias(e.const_int(d.ty, (!a) & width_mask(w))?))
        }
        OP_SNEGATE if o.len() == 1 => {
            let w = e.width(d.ty)?;
            let a = e.k_u64(o[0])?;
            Some(Act::Alias(e.const_int(d.ty, 0u64.wrapping_sub(a) & width_mask(w))?))
        }
        OP_IADD | OP_ISUB | OP_IMUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_SHL | OP_SHR_L | OP_SHR_A
            if o.len() == 2 => fold_int_bin(e, d),
        OP_IEQ | OP_INE | OP_ULT | OP_ULE | OP_UGT | OP_UGE | OP_SLT | OP_SLE | OP_SGT | OP_SGE
            if o.len() == 2 && d.ty == e.bool_ty => fold_int_cmp(e, d),
        OP_LOGICAL_NOT if o.len() == 1 && d.ty == e.bool_ty => fold_not(e, d),
        OP_LOGICAL_AND if o.len() == 2 && d.ty == e.bool_ty => fold_and(e, o[0], o[1]),
        OP_LOGICAL_OR if o.len() == 2 && d.ty == e.bool_ty => fold_or(e, o[0], o[1]),
        OP_SELECT if o.len() == 3 => fold_select(e, d),
        OP_EXT_INST if o.len() == 4 && o[0] == e.glsl_id && e.glsl_id != 0 => fold_ext_minmax(e, d),
        _ => None,
    }
}

fn fold_not(e: &Env, d: &Def) -> Option<Act> {
    let x = d.ops[0];
    if x == e.true_id && e.false_id != 0 {
        return Some(Act::Alias(e.false_id));
    }
    if x == e.false_id && e.true_id != 0 {
        return Some(Act::Alias(e.true_id));
    }
    let inner = e.defs.get(&x)?;
    if inner.op == OP_LOGICAL_NOT && inner.ops.len() == 1 && e.ty(inner.ops[0]) == d.ty {
        return Some(Act::Alias(inner.ops[0]));
    }
    let inv = invert_cmp(inner.op)?;
    (inner.ops.len() == 2).then(|| Act::Emit(inv, inner.ops.clone()))
}

fn fold_and(e: &Env, a: u32, b: u32) -> Option<Act> {
    if a == b || (e.true_id != 0 && b == e.true_id) {
        Some(Act::Alias(a))
    } else if e.true_id != 0 && a == e.true_id {
        Some(Act::Alias(b))
    } else if e.false_id != 0 && (a == e.false_id || b == e.false_id) {
        Some(Act::Alias(e.false_id))
    } else {
        None
    }
}

fn fold_or(e: &Env, a: u32, b: u32) -> Option<Act> {
    if a == b || (e.false_id != 0 && b == e.false_id) {
        Some(Act::Alias(a))
    } else if e.false_id != 0 && a == e.false_id {
        Some(Act::Alias(b))
    } else if e.true_id != 0 && (a == e.true_id || b == e.true_id) {
        Some(Act::Alias(e.true_id))
    } else {
        None
    }
}

fn fold_select(e: &Env, d: &Def) -> Option<Act> {
    let (c, t, f) = (d.ops[0], d.ops[1], d.ops[2]);
    if t == f || (e.true_id != 0 && c == e.true_id) {
        return Some(Act::Alias(t));
    }
    if e.false_id != 0 && c == e.false_id {
        return Some(Act::Alias(f));
    }
    if d.ty == e.bool_ty && e.true_id != 0 && e.false_id != 0 {
        if t == e.true_id && f == e.false_id {
            return Some(Act::Alias(c));
        }
        if t == e.false_id && f == e.true_id {
            return Some(Act::Emit(OP_LOGICAL_NOT, vec![c]));
        }
    }
    if e.ty(c) == e.bool_ty
        && let Some(n) = e.def(c, OP_LOGICAL_NOT)
        && n.ops.len() == 1
    {
        return Some(Act::Emit(OP_SELECT, vec![n.ops[0], f, t]));
    }
    None
}

fn fold_int_bin(e: &mut Env, d: &Def) -> Option<Act> {
    let w = e.width(d.ty)?;
    let m = width_mask(w);
    let (a, b) = (d.ops[0], d.ops[1]);
    if let (Some(ka), Some(kb)) = (e.k_u64(a), e.k_u64(b)) {
        let r = match d.op {
            OP_IADD => ka.wrapping_add(kb) & m,
            OP_ISUB => ka.wrapping_sub(kb) & m,
            OP_IMUL => ka.wrapping_mul(kb) & m,
            OP_BITWISE_AND => ka & kb,
            OP_BITWISE_OR => ka | kb,
            OP_BITWISE_XOR => ka ^ kb,
            OP_SHL if kb < u64::from(w) => (ka << kb) & m,
            OP_SHR_L if kb < u64::from(w) => (ka & m) >> kb,
            OP_SHR_A if kb < u64::from(w) => ((sign_ext(ka, w) >> kb) as u64) & m,
            _ => return None,
        };
        return Some(Act::Alias(e.const_int(d.ty, r)?));
    }
    let (ka, kb) = (e.k_u64(a), e.k_u64(b));
    let same = |id| e.ty(id) == d.ty;
    match d.op {
        OP_IADD => {
            if kb == Some(0) && same(a) { return Some(Act::Alias(a)); }
            if ka == Some(0) && same(b) { return Some(Act::Alias(b)); }
            if let (Some(k2), Some(inner)) = (kb, e.def(a, OP_IADD))
                && let Some(k1) = e.k_u64(inner.ops[1])
                && same(inner.ops[0])
            {
                let x = inner.ops[0];
                let c = e.const_int(d.ty, k1.wrapping_add(k2) & m)?;
                return Some(Act::Emit(OP_IADD, vec![x, c]));
            }
        }
        OP_ISUB => {
            if kb == Some(0) && same(a) { return Some(Act::Alias(a)); }
            if a == b { return Some(Act::Alias(e.const_int(d.ty, 0)?)); }
        }
        OP_IMUL => {
            if ka == Some(0) || kb == Some(0) { return Some(Act::Alias(e.const_int(d.ty, 0)?)); }
            if kb == Some(1) && same(a) { return Some(Act::Alias(a)); }
            if ka == Some(1) && same(b) { return Some(Act::Alias(b)); }
        }
        OP_BITWISE_AND => {
            if ka == Some(0) || kb == Some(0) { return Some(Act::Alias(e.const_int(d.ty, 0)?)); }
            if kb == Some(m) && same(a) { return Some(Act::Alias(a)); }
            if ka == Some(m) && same(b) { return Some(Act::Alias(b)); }
            if a == b && same(a) { return Some(Act::Alias(a)); }
            if let (Some(k2), Some(inner)) = (kb, e.def(a, OP_BITWISE_AND))
                && let Some(k1) = e.k_u64(inner.ops[1])
                && same(inner.ops[0])
            {
                let x = inner.ops[0];
                let c = e.const_int(d.ty, k1 & k2)?;
                return Some(Act::Emit(OP_BITWISE_AND, vec![x, c]));
            }
        }
        OP_BITWISE_OR => {
            if ka == Some(m) || kb == Some(m) { return Some(Act::Alias(e.const_int(d.ty, m)?)); }
            if kb == Some(0) && same(a) { return Some(Act::Alias(a)); }
            if ka == Some(0) && same(b) { return Some(Act::Alias(b)); }
            if a == b && same(a) { return Some(Act::Alias(a)); }
            if let (Some(k2), Some(inner)) = (kb, e.def(a, OP_BITWISE_OR))
                && let Some(k1) = e.k_u64(inner.ops[1])
                && same(inner.ops[0])
            {
                let x = inner.ops[0];
                let c = e.const_int(d.ty, k1 | k2)?;
                return Some(Act::Emit(OP_BITWISE_OR, vec![x, c]));
            }
        }
        OP_BITWISE_XOR => {
            if kb == Some(0) && same(a) { return Some(Act::Alias(a)); }
            if ka == Some(0) && same(b) { return Some(Act::Alias(b)); }
            if a == b { return Some(Act::Alias(e.const_int(d.ty, 0)?)); }
        }
        OP_SHL | OP_SHR_L | OP_SHR_A if kb == Some(0) && same(a) => return Some(Act::Alias(a)),
        _ => {}
    }
    None
}

fn fold_int_cmp(e: &Env, d: &Def) -> Option<Act> {
    let (a, b) = (d.ops[0], d.ops[1]);
    if let (Some((ta, ka)), Some((_, kb))) = (e.val(a), e.val(b))
        && let Some(w) = e.width(ta)
    {
        let (sa, sb) = (sign_ext(ka, w), sign_ext(kb, w));
        let (ua, ub) = (ka & width_mask(w), kb & width_mask(w));
        let r = match d.op {
            OP_IEQ => ua == ub,
            OP_INE => ua != ub,
            OP_ULT => ua < ub,
            OP_ULE => ua <= ub,
            OP_UGT => ua > ub,
            OP_UGE => ua >= ub,
            OP_SLT => sa < sb,
            OP_SLE => sa <= sb,
            OP_SGT => sa > sb,
            _ => sa >= sb,
        };
        return Some(Act::Alias(e.const_bool(r)?));
    }
    if a == b {
        let r = matches!(d.op, OP_IEQ | OP_ULE | OP_UGE | OP_SLE | OP_SGE);
        return Some(Act::Alias(e.const_bool(r)?));
    }
    None
}

fn fold_ext_minmax(e: &mut Env, d: &Def) -> Option<Act> {
    let w = e.width(d.ty)?;
    let m = width_mask(w);
    let smin = if w == 32 { i32::MIN as u32 as u64 } else { i64::MIN as u64 };
    let smax = if w == 32 { i32::MAX as u64 } else { i64::MAX as u64 };
    let (ext, a, b) = (d.ops[1], d.ops[2], d.ops[3]);
    if !matches!(ext, GLSL_UMIN | GLSL_SMIN | GLSL_UMAX | GLSL_SMAX) {
        return None;
    }
    if a == b && e.ty(a) == d.ty {
        return Some(Act::Alias(a));
    }
    if let (Some(ka), Some(kb)) = (e.k_u64(a), e.k_u64(b)) {
        let r = match ext {
            GLSL_UMIN => (ka & m).min(kb & m),
            GLSL_UMAX => (ka & m).max(kb & m),
            GLSL_SMIN => (sign_ext(ka, w).min(sign_ext(kb, w)) as u64) & m,
            _ => (sign_ext(ka, w).max(sign_ext(kb, w)) as u64) & m,
        };
        return Some(Act::Alias(e.const_int(d.ty, r)?));
    }
    let same = |id| e.ty(id) == d.ty;
    for (x, k) in [(a, b), (b, a)] {
        let Some(kv) = e.k_u64(k) else { continue };
        match (ext, kv & m) {
            (GLSL_SMAX, 0) if w == 32 && e.nonneg.contains(&x) && same(x) => return Some(Act::Alias(x)),
            (GLSL_SMAX, v) if v == smin && same(x) => return Some(Act::Alias(x)),
            (GLSL_SMAX, v) if v == smax => return Some(Act::Alias(k)),
            (GLSL_SMIN, v) if v == smax && same(x) => return Some(Act::Alias(x)),
            (GLSL_SMIN, v) if v == smin => return Some(Act::Alias(k)),
            (GLSL_UMIN, 0) => return Some(Act::Alias(k)),
            (GLSL_UMIN, v) if v == m && same(x) => return Some(Act::Alias(x)),
            (GLSL_UMAX, 0) if same(x) => return Some(Act::Alias(x)),
            (GLSL_UMAX, v) if v == m => return Some(Act::Alias(k)),
            _ => {}
        }
    }
    None
}
