//! Bit-exact scalar/vector algebraic identities for `VICTORY_PROBES_SLIM=1`.

use std::collections::HashMap;

use victory_spirv::ops::Op;

use super::super::guard_spv::OP_EXT_INST;
use super::ir::{GLSL_NMAX, GLSL_NMIN, GLSL_UMIN, ModInfo};

#[allow(clippy::too_many_arguments)]
pub(super) fn try_fold_identity(
    inst: &[u32],
    info: &mut ModInfo,
    bitcast_of: &HashMap<u32, (u32, u32)>,
    not_of: &HashMap<u32, u32>,
    nmax_of: &HashMap<u32, (u32, u32)>,
    nmin_of: &HashMap<u32, (u32, u32)>,
    ctor_of: &HashMap<u32, Vec<u32>>,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
) -> Option<u32> {
    let op = inst[0] & 0xFFFF;
    if op == Op::CopyObject as u32 && inst.len() == 4 {
        return Some(inst[3]);
    }
    if op == Op::Bitcast as u32 && inst.len() == 4 {
        let (ty, x) = (inst[1], inst[3]);
        if let Some(&(_, orig)) = bitcast_of.get(&x)
            && info.ty_of_const.get(&orig).copied() == Some(ty)
        {
            return Some(orig);
        }
        return None;
    }
    if op == Op::LogicalNot as u32 && inst.len() == 4 {
        if let Some(&x) = not_of.get(&inst[3]) {
            return Some(x);
        }
        return info
            .const_bool
            .get(&inst[3])
            .copied()
            .and_then(|v| info.get_or_add_bool_const(!v, bound, extra_consts));
    }
    if op == Op::LogicalAnd as u32 && inst.len() == 5 {
        let (a, b) = (inst[3], inst[4]);
        if a == b {
            return Some(a);
        }
        return match (info.const_bool.get(&a).copied(), info.const_bool.get(&b).copied()) {
            (Some(true), _) => Some(b),
            (_, Some(true)) => Some(a),
            (Some(false), _) => Some(a),
            (_, Some(false)) => Some(b),
            _ => None,
        };
    }
    if op == Op::LogicalOr as u32 && inst.len() == 5 {
        let (a, b) = (inst[3], inst[4]);
        if a == b {
            return Some(a);
        }
        return match (info.const_bool.get(&a).copied(), info.const_bool.get(&b).copied()) {
            (Some(false), _) => Some(b),
            (_, Some(false)) => Some(a),
            (Some(true), _) => Some(a),
            (_, Some(true)) => Some(b),
            _ => None,
        };
    }
    if op == Op::Select as u32 && inst.len() == 6 {
        let (ty, c, t, f) = (inst[1], inst[3], inst[4], inst[5]);
        if t == f {
            return Some(t);
        }
        if let Some(cv) = info.const_bool.get(&c).copied() {
            return Some(if cv { t } else { f });
        }
        if ty == info.bool_ty
            && info.const_bool.get(&t) == Some(&true)
            && info.const_bool.get(&f) == Some(&false)
        {
            return Some(c);
        }
        return None;
    }
    if op == Op::BitwiseAnd as u32 && inst.len() == 5 {
        let (a, b) = (inst[3], inst[4]);
        if a == b {
            return Some(a);
        }
        return match (info.const_u32.get(&a).copied(), info.const_u32.get(&b).copied()) {
            (Some(0), _) => Some(a),
            (_, Some(0)) => Some(b),
            (Some(0xFFFF_FFFF), _) => Some(b),
            (_, Some(0xFFFF_FFFF)) => Some(a),
            _ => None,
        };
    }
    if op == Op::BitwiseOr as u32 && inst.len() == 5 {
        let (a, b) = (inst[3], inst[4]);
        if a == b {
            return Some(a);
        }
        return match (info.const_u32.get(&a).copied(), info.const_u32.get(&b).copied()) {
            (Some(0), _) => Some(b),
            (_, Some(0)) => Some(a),
            (Some(0xFFFF_FFFF), _) => Some(a),
            (_, Some(0xFFFF_FFFF)) => Some(b),
            _ => None,
        };
    }
    if op == Op::BitwiseXor as u32 && inst.len() == 5 {
        let (ty, a, b) = (inst[1], inst[3], inst[4]);
        if a == b && info.is_scalar_int32_ty(ty) {
            return Some(info.get_or_add_u32_const(ty, 0, bound, extra_consts));
        }
        return match (info.const_u32.get(&a).copied(), info.const_u32.get(&b).copied()) {
            (Some(0), _) => Some(b),
            (_, Some(0)) => Some(a),
            _ => None,
        };
    }
    if op == Op::IAdd as u32 && inst.len() == 5 {
        let (a, b) = (inst[3], inst[4]);
        return if info.const_u32.get(&a) == Some(&0) {
            Some(b)
        } else if info.const_u32.get(&b) == Some(&0) {
            Some(a)
        } else {
            None
        };
    }
    if op == Op::ISub as u32 && inst.len() == 5 {
        let (ty, a, b) = (inst[1], inst[3], inst[4]);
        if a == b && info.is_scalar_int32_ty(ty) {
            return Some(info.get_or_add_u32_const(ty, 0, bound, extra_consts));
        }
        return if info.const_u32.get(&b) == Some(&0) { Some(a) } else { None };
    }
    if op == Op::IMul as u32 && inst.len() == 5 {
        let (a, b) = (inst[3], inst[4]);
        return match (info.const_u32.get(&a).copied(), info.const_u32.get(&b).copied()) {
            (Some(1), _) => Some(b),
            (_, Some(1)) => Some(a),
            (Some(0), _) => Some(a),
            (_, Some(0)) => Some(b),
            _ => None,
        };
    }
    if (op == Op::ShiftLeftLogical as u32
        || op == Op::ShiftRightLogical as u32
        || op == Op::ShiftRightArithmetic as u32)
        && inst.len() == 5
    {
        return if info.const_u32.get(&inst[4]) == Some(&0) { Some(inst[3]) } else { None };
    }
    if op == Op::CompositeExtract as u32 && inst.len() == 5 {
        return ctor_of.get(&inst[3]).and_then(|elems| elems.get(inst[4] as usize).copied());
    }
    if op == OP_EXT_INST && inst.len() == 7 && inst[3] == info.glsl_ext {
        let (a, b) = (inst[5], inst[6]);
        return match inst[4] {
            GLSL_NMAX => {
                if a == b
                    || nmax_of.get(&a).is_some_and(|&(x, y)| x == b || y == b)
                {
                    Some(a)
                } else if nmax_of.get(&b).is_some_and(|&(x, y)| x == a || y == a) {
                    Some(b)
                } else {
                    None
                }
            }
            GLSL_NMIN => {
                if a == b
                    || nmin_of.get(&a).is_some_and(|&(x, y)| x == b || y == b)
                {
                    Some(a)
                } else if nmin_of.get(&b).is_some_and(|&(x, y)| x == a || y == a) {
                    Some(b)
                } else {
                    None
                }
            }
            GLSL_UMIN => {
                if a == b {
                    return Some(a);
                }
                match (info.const_u32.get(&a).copied(), info.const_u32.get(&b).copied()) {
                    (Some(0), _) => Some(a),
                    (_, Some(0)) => Some(b),
                    (Some(0xFFFF_FFFF), _) => Some(b),
                    (_, Some(0xFFFF_FFFF)) => Some(a),
                    _ => None,
                }
            }
            _ => None,
        };
    }
    None
}
