//! Shift and add/sub reassociation/cancellation simplifications for [`super::alg`].

use super::alg::{emit_bin_const, inst5, same_ty, split_const};
use super::bits::bit_info;
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn fold_shift(
    op: u32,
    ty: u32,
    res: u32,
    a: u32,
    b: u32,
    w: u16,
    cb: Option<u64>,
    consts: &mut ConstPool,
    facts: &Facts,
    res_type: &mut Vec<u32>,
) -> Fold {
    let m = mask(w);
    let Some(sh) = cb else { return Fold::Keep };
    if sh == 0 || sh >= u64::from(w) {
        return Fold::Keep;
    }
    let Some(&(dop, x, y)) = facts.defs.get(&a) else {
        return Fold::Keep;
    };
    match dop {
        OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC => {
            let Some((_, k1)) = consts.as_int(y) else {
                return Fold::Keep;
            };
            if k1 >= u64::from(w) || !same_ty(res_type, x, ty) {
                return Fold::Keep;
            }
            if dop == op {
                if op == OP_SHIFT_RIGHT_ARITHMETIC {
                    return emit_bin_const(
                        op,
                        ty,
                        res,
                        x,
                        (k1 + sh).min(u64::from(w) - 1),
                        consts,
                        res_type,
                    );
                }
                if k1 + sh < u64::from(w) {
                    return emit_bin_const(op, ty, res, x, k1 + sh, consts, res_type);
                }
            } else if matches!(dop, OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL)
                && matches!(op, OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL)
            {
                let lost = if dop == OP_SHIFT_LEFT_LOGICAL {
                    m ^ mask(w - k1 as u16)
                } else {
                    mask(k1 as u16)
                };
                if (bit_info(x, w, consts, facts).maybe_one(m) & lost) == 0 {
                    if k1 == sh {
                        return Fold::Alias(x);
                    }
                    let new_op = if k1 > sh { dop } else { op };
                    return emit_bin_const(new_op, ty, res, x, k1.abs_diff(sh), consts, res_type);
                }
                if k1 == sh {
                    let km = if dop == OP_SHIFT_LEFT_LOGICAL {
                        mask(w - sh as u16)
                    } else {
                        m ^ mask(sh as u16)
                    };
                    return emit_bin_const(OP_BITWISE_AND, ty, res, x, km, consts, res_type);
                }
            }
        }
        OP_BITWISE_AND if op != OP_SHIFT_RIGHT_ARITHMETIC => {
            let keep = if op == OP_SHIFT_RIGHT_LOGICAL {
                m ^ mask(sh as u16)
            } else {
                mask(w - sh as u16)
            };
            if let Some((base, c)) = split_const(x, y, consts)
                && same_ty(res_type, base, ty)
                && (bit_info(base, w, consts, facts).maybe_one(m) & keep & !c) == 0
            {
                return inst5(op, ty, res, base, b);
            }
        }
        OP_BITWISE_OR | OP_BITWISE_XOR if op != OP_SHIFT_RIGHT_ARITHMETIC => {
            let keep = if op == OP_SHIFT_RIGHT_LOGICAL {
                m ^ mask(sh as u16)
            } else {
                mask(w - sh as u16)
            };
            if (bit_info(x, w, consts, facts).maybe_one(m) & keep) == 0 && same_ty(res_type, y, ty)
            {
                return inst5(op, ty, res, y, b);
            }
            if (bit_info(y, w, consts, facts).maybe_one(m) & keep) == 0 && same_ty(res_type, x, ty)
            {
                return inst5(op, ty, res, x, b);
            }
        }
        _ => {}
    }
    Fold::Keep
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fold_add_sub(
    op: u32,
    ty: u32,
    res: u32,
    a: u32,
    b: u32,
    m: u64,
    ca: Option<u64>,
    cb: Option<u64>,
    consts: &mut ConstPool,
    facts: &Facts,
    res_type: &mut Vec<u32>,
) -> Fold {
    if op == OP_IADD {
        if let Some(&(OP_SNEGATE, x, _)) = facts.defs.get(&b)
            && same_ty(res_type, x, ty)
        {
            return inst5(OP_ISUB, ty, res, a, x);
        }
        if let Some(&(OP_SNEGATE, x, _)) = facts.defs.get(&a)
            && same_ty(res_type, x, ty)
        {
            return inst5(OP_ISUB, ty, res, b, x);
        }
        if let Some(&(OP_ISUB, x, y)) = facts.defs.get(&a)
            && y == b
            && same_ty(res_type, x, ty)
        {
            return Fold::Alias(x);
        }
        if let Some(&(OP_ISUB, x, y)) = facts.defs.get(&b)
            && y == a
            && same_ty(res_type, x, ty)
        {
            return Fold::Alias(x);
        }
    } else {
        if let Some(&(OP_SNEGATE, x, _)) = facts.defs.get(&b)
            && same_ty(res_type, x, ty)
        {
            return inst5(OP_IADD, ty, res, a, x);
        }
        if let Some(&(OP_IADD, x, y)) = facts.defs.get(&a) {
            if y == b && same_ty(res_type, x, ty) {
                return Fold::Alias(x);
            }
            if x == b && same_ty(res_type, y, ty) {
                return Fold::Alias(y);
            }
        }
        if let Some(&(OP_IADD, x, y)) = facts.defs.get(&b) {
            if x == a && same_ty(res_type, y, ty) {
                return Fold::ReplaceInst(vec![(4 << 16) | OP_SNEGATE, ty, res, y]);
            }
            if y == a && same_ty(res_type, x, ty) {
                return Fold::ReplaceInst(vec![(4 << 16) | OP_SNEGATE, ty, res, x]);
            }
        }
        if let Some(&(OP_ISUB, x, y)) = facts.defs.get(&b)
            && x == a
            && same_ty(res_type, y, ty)
        {
            return Fold::Alias(y);
        }
        if ca == Some(0)
            && let Some(&(OP_ISUB, x, y)) = facts.defs.get(&b)
            && same_ty(res_type, x, ty)
            && same_ty(res_type, y, ty)
        {
            return inst5(OP_ISUB, ty, res, y, x);
        }
    }
    let emit_add = |base: u32, nc: u64, is_sub_res: bool, cp: &mut ConstPool, rt: &mut Vec<u32>| {
        let nc = nc & m;
        if nc == 0 {
            if is_sub_res {
                Fold::ReplaceInst(vec![(4 << 16) | OP_SNEGATE, ty, res, base])
            } else {
                Fold::Alias(base)
            }
        } else if is_sub_res {
            cp.get_int(ty, nc, rt)
                .map_or(Fold::Keep, |cid| inst5(OP_ISUB, ty, res, cid, base))
        } else {
            emit_bin_const(OP_IADD, ty, res, base, nc, cp, rt)
        }
    };
    if op == OP_IADD
        && let Some((var, c2)) = split_const(a, b, consts)
        && let Some(&(dop, x, y)) = facts.defs.get(&var)
    {
        if dop == OP_IADD
            && let Some((base, c1)) = split_const(x, y, consts)
            && same_ty(res_type, base, ty)
        {
            return emit_add(base, c1.wrapping_add(c2), false, consts, res_type);
        }
        if dop == OP_ISUB {
            if let Some(c1) = consts.as_int(y).map(|c| c.1)
                && same_ty(res_type, x, ty)
            {
                return emit_add(x, c2.wrapping_sub(c1), false, consts, res_type);
            }
            if let Some(c1) = consts.as_int(x).map(|c| c.1)
                && same_ty(res_type, y, ty)
            {
                return emit_add(y, c1.wrapping_add(c2), true, consts, res_type);
            }
        }
    } else if op == OP_ISUB
        && let Some(c2) = cb
        && let Some(&(dop, x, y)) = facts.defs.get(&a)
    {
        if dop == OP_IADD
            && let Some((base, c1)) = split_const(x, y, consts)
            && same_ty(res_type, base, ty)
        {
            return emit_add(base, c1.wrapping_sub(c2), false, consts, res_type);
        }
        if dop == OP_ISUB {
            if let Some(c1) = consts.as_int(y).map(|c| c.1)
                && same_ty(res_type, x, ty)
            {
                let nc = c1.wrapping_add(c2) & m;
                return if nc == 0 {
                    Fold::Alias(x)
                } else {
                    emit_bin_const(OP_ISUB, ty, res, x, nc, consts, res_type)
                };
            }
            if let Some(c1) = consts.as_int(x).map(|c| c.1)
                && same_ty(res_type, y, ty)
            {
                return emit_add(y, c1.wrapping_sub(c2), true, consts, res_type);
            }
        }
    } else if op == OP_ISUB
        && let Some(c2) = ca
        && let Some(&(dop, x, y)) = facts.defs.get(&b)
    {
        if dop == OP_IADD
            && let Some((base, c1)) = split_const(x, y, consts)
            && same_ty(res_type, base, ty)
        {
            return emit_add(base, c2.wrapping_sub(c1), true, consts, res_type);
        }
        if dop == OP_ISUB {
            if let Some(c1) = consts.as_int(y).map(|c| c.1)
                && same_ty(res_type, x, ty)
            {
                return emit_add(x, c2.wrapping_add(c1), true, consts, res_type);
            }
            if let Some(c1) = consts.as_int(x).map(|c| c.1)
                && same_ty(res_type, y, ty)
            {
                return emit_add(y, c2.wrapping_sub(c1), false, consts, res_type);
            }
        }
    }
    Fold::Keep
}
