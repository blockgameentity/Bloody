//! Algebraic address, mask, shift, and width-conversion simplifications for [`super`].

use super::arith::{fold_add_sub, fold_shift};
use super::bits::bit_info;
use super::*;

#[inline]
pub(super) fn inst5(op: u32, ty: u32, res: u32, a: u32, b: u32) -> Fold {
    Fold::ReplaceInst(vec![(5 << 16) | op, ty, res, a, b])
}

#[inline]
pub(super) fn same_ty(res_type: &[u32], id: u32, ty: u32) -> bool {
    ty != 0 && res_type.get(id as usize).copied() == Some(ty)
}

#[inline]
pub(super) fn split_const(a: u32, b: u32, consts: &ConstPool) -> Option<(u32, u64)> {
    consts
        .as_int(b)
        .map(|c| (a, c.1))
        .or_else(|| consts.as_int(a).map(|c| (b, c.1)))
}

pub(super) fn emit_bin_const(
    op: u32,
    ty: u32,
    res: u32,
    base: u32,
    val: u64,
    consts: &mut ConstPool,
    res_type: &mut Vec<u32>,
) -> Fold {
    consts
        .get_int(ty, val, res_type)
        .map_or(Fold::Keep, |cid| inst5(op, ty, res, base, cid))
}

pub(super) fn fold_convert(
    op: u32,
    ty: u32,
    res: u32,
    x: u32,
    consts: &ConstPool,
    facts: &Facts,
    res_type: &[u32],
) -> Fold {
    let Some((dw, ds)) = consts.int_info(ty) else {
        return Fold::Keep;
    };
    let x_ty = res_type.get(x as usize).copied().unwrap_or(0);
    let Some((sw, _)) = consts.int_info(x_ty) else {
        return Fold::Keep;
    };
    if sw == dw {
        return if x_ty == ty {
            Fold::Alias(x)
        } else {
            Fold::ReplaceInst(vec![(4 << 16) | OP_BITCAST, ty, res, x])
        };
    }
    let Some(&(dop, a, b)) = facts.defs.get(&x) else {
        return Fold::Keep;
    };
    if matches!(dop, OP_UCONVERT | OP_SCONVERT) {
        let y_ty = res_type.get(a as usize).copied().unwrap_or(0);
        if let Some((yw, ys)) = consts.int_info(y_ty) {
            if dw < sw && yw >= dw {
                if y_ty == ty {
                    return Fold::Alias(a);
                }
                if yw == dw {
                    return Fold::ReplaceInst(vec![(4 << 16) | OP_BITCAST, ty, res, a]);
                }
                if (op == OP_UCONVERT && ys == 0) || (op == OP_SCONVERT && ys == 1) {
                    return Fold::ReplaceInst(vec![(4 << 16) | op, ty, res, a]);
                }
            } else if ((dw < sw && yw < dw) || (dw > sw && yw <= sw)) && dop == op && ys == ds {
                return Fold::ReplaceInst(vec![(4 << 16) | op, ty, res, a]);
            }
        }
    }
    if dw >= sw {
        return Fold::Keep;
    }
    let dm = mask(dw);
    let trunc_to = |src: u32| -> Fold {
        if !same_ty(res_type, src, x_ty) {
            return Fold::Keep;
        }
        if let Some(&(OP_UCONVERT | OP_SCONVERT, orig, _)) = facts.defs.get(&src)
            && same_ty(res_type, orig, ty)
        {
            return Fold::Alias(orig);
        }
        Fold::ReplaceInst(vec![(4 << 16) | op, ty, res, src])
    };
    match dop {
        OP_BITWISE_AND => {
            if let Some((y, c)) = split_const(a, b, consts)
                && (c & dm) == dm
            {
                return trunc_to(y);
            }
        }
        OP_BITWISE_OR | OP_BITWISE_XOR => {
            if bit_info(a, sw, consts, facts).maybe_one(dm) == 0 {
                return trunc_to(b);
            }
            if bit_info(b, sw, consts, facts).maybe_one(dm) == 0 {
                return trunc_to(a);
            }
        }
        OP_IADD | OP_ISUB => {
            let (ba, bb) = (
                bit_info(a, sw, consts, facts),
                bit_info(b, sw, consts, facts),
            );
            let (_, min_c, max_c) = ba.add_sub(bb, dop == OP_ISUB, mask(sw));
            let bad = if dop == OP_ISUB { !min_c } else { max_c };
            if (bad & dm) == 0 && bb.maybe_one(dm) == 0 {
                return trunc_to(a);
            }
            if dop == OP_IADD && (max_c & dm) == 0 && ba.maybe_one(dm) == 0 {
                return trunc_to(b);
            }
        }
        _ => {}
    }
    Fold::Keep
}

#[allow(clippy::too_many_arguments)] pub(super) fn fold_int_binop_alg(
    op: u32,
    ty: u32,
    res: u32,
    a: u32,
    b: u32,
    w: u16,
    consts: &mut ConstPool,
    facts: &Facts,
    res_type: &mut Vec<u32>,
) -> Fold {
    let m = mask(w);
    let (ca, cb) = (consts.as_int(a).map(|c| c.1), consts.as_int(b).map(|c| c.1));
    let (ba, bb) = (bit_info(a, w, consts, facts), bit_info(b, w, consts, facts));
    let keep_and = |base: u32, c: u64, cid: u32| -> Fold {
        if (bit_info(base, w, consts, facts).maybe_one(m) & !c) == 0 {
            Fold::Alias(base)
        } else {
            inst5(OP_BITWISE_AND, ty, res, base, cid)
        }
    };

    match op {
        OP_BITWISE_AND => {
            if (ba.maybe_one(m) & !bb.ones) == 0 {
                return Fold::Alias(a);
            }
            if (bb.maybe_one(m) & !ba.ones) == 0 {
                return Fold::Alias(b);
            }
            if let Some(&(OP_BITWISE_OR, x, y)) = facts.defs.get(&a)
                && (x == b || y == b)
            {
                return Fold::Alias(b);
            }
            if let Some(&(OP_BITWISE_OR, x, y)) = facts.defs.get(&b)
                && (x == a || y == a)
            {
                return Fold::Alias(a);
            }
            let (var, c, cid) = if let Some(v) = cb {
                (a, v, b)
            } else if let Some(v) = ca {
                (b, v, a)
            } else {
                return Fold::Keep;
            };
            let Some(&(dop, x, y)) = facts.defs.get(&var) else {
                return Fold::Keep;
            };
            match dop {
                OP_BITWISE_AND => {
                    if let Some((base, c1)) = split_const(x, y, consts)
                        && same_ty(res_type, base, ty)
                    {
                        return emit_bin_const(
                            OP_BITWISE_AND,
                            ty,
                            res,
                            base,
                            c & c1,
                            consts,
                            res_type,
                        );
                    }
                    if (c & !bit_info(x, w, consts, facts).ones) == 0 && same_ty(res_type, y, ty) {
                        return keep_and(y, c, cid);
                    }
                    if (c & !bit_info(y, w, consts, facts).ones) == 0 && same_ty(res_type, x, ty) {
                        return keep_and(x, c, cid);
                    }
                }
                OP_BITWISE_OR | OP_BITWISE_XOR => {
                    if (bit_info(x, w, consts, facts).maybe_one(m) & c) == 0
                        && same_ty(res_type, y, ty)
                    {
                        return keep_and(y, c, cid);
                    }
                    if (bit_info(y, w, consts, facts).maybe_one(m) & c) == 0
                        && same_ty(res_type, x, ty)
                    {
                        return keep_and(x, c, cid);
                    }
                }
                OP_IADD | OP_ISUB => {
                    let (bx, by) = (bit_info(x, w, consts, facts), bit_info(y, w, consts, facts));
                    let (_, min_c, max_c) = bx.add_sub(by, dop == OP_ISUB, m);
                    let bad = if dop == OP_ISUB { !min_c } else { max_c };
                    if (bad & c) == 0 && (by.maybe_one(m) & c) == 0 && same_ty(res_type, x, ty) {
                        return keep_and(x, c, cid);
                    }
                    if dop == OP_IADD
                        && (max_c & c) == 0
                        && (bx.maybe_one(m) & c) == 0
                        && same_ty(res_type, y, ty)
                    {
                        return keep_and(y, c, cid);
                    }
                }
                _ => {}
            }
        }
        OP_BITWISE_OR => {
            if (ba.maybe_one(m) & !bb.ones) == 0 {
                return Fold::Alias(b);
            }
            if (bb.maybe_one(m) & !ba.ones) == 0 {
                return Fold::Alias(a);
            }
            if let Some(&(OP_BITWISE_AND, x, y)) = facts.defs.get(&a)
                && (x == b || y == b)
            {
                return Fold::Alias(b);
            }
            if let Some(&(OP_BITWISE_AND, x, y)) = facts.defs.get(&b)
                && (x == a || y == a)
            {
                return Fold::Alias(a);
            }
            if let Some((var, c)) = split_const(a, b, consts)
                && let Some(&(OP_BITWISE_OR, x, y)) = facts.defs.get(&var)
                && let Some((base, c1)) = split_const(x, y, consts)
                && same_ty(res_type, base, ty)
            {
                return emit_bin_const(OP_BITWISE_OR, ty, res, base, c | c1, consts, res_type);
            }
            if let (Some(&(OP_BITWISE_AND, ax, ay)), Some(&(OP_BITWISE_AND, bx, by))) =
                (facts.defs.get(&a), facts.defs.get(&b))
                && let (Some((x1, c1)), Some((x2, c2))) =
                    (split_const(ax, ay, consts), split_const(bx, by, consts))
                && x1 == x2
                && same_ty(res_type, x1, ty)
            {
                return emit_bin_const(OP_BITWISE_AND, ty, res, x1, c1 | c2, consts, res_type);
            }
        }
        OP_BITWISE_XOR => {
            if ba.zeros == m {
                return Fold::Alias(b);
            }
            if bb.zeros == m {
                return Fold::Alias(a);
            }
            if ba.ones == m {
                return facts.bitnot_src.get(&b).map_or_else(
                    || Fold::ReplaceInst(vec![(4 << 16) | OP_NOT, ty, res, b]),
                    |&s| Fold::Alias(s),
                );
            }
            if bb.ones == m {
                return facts.bitnot_src.get(&a).map_or_else(
                    || Fold::ReplaceInst(vec![(4 << 16) | OP_NOT, ty, res, a]),
                    |&s| Fold::Alias(s),
                );
            }
            if let Some((var, c)) = split_const(a, b, consts)
                && let Some(&(OP_BITWISE_XOR, x, y)) = facts.defs.get(&var)
                && let Some((base, c1)) = split_const(x, y, consts)
                && same_ty(res_type, base, ty)
            {
                let nc = (c ^ c1) & m;
                return if nc == 0 {
                    Fold::Alias(base)
                } else {
                    emit_bin_const(OP_BITWISE_XOR, ty, res, base, nc, consts, res_type)
                };
            }
            if let (Some(&(OP_BITWISE_AND, ax, ay)), Some(&(OP_BITWISE_AND, bx, by))) =
                (facts.defs.get(&a), facts.defs.get(&b))
                && let (Some((x1, c1)), Some((x2, c2))) =
                    (split_const(ax, ay, consts), split_const(bx, by, consts))
                && x1 == x2
                && same_ty(res_type, x1, ty)
            {
                let nc = (c1 ^ c2) & m;
                return if nc == 0 {
                    consts
                        .get_int(ty, 0, res_type)
                        .map_or(Fold::Keep, Fold::Alias)
                } else {
                    emit_bin_const(OP_BITWISE_AND, ty, res, x1, nc, consts, res_type)
                };
            }
        }
        OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC => {
            return fold_shift(op, ty, res, a, b, w, cb, consts, facts, res_type);
        }
        OP_IADD | OP_ISUB => {
            return fold_add_sub(op, ty, res, a, b, m, ca, cb, consts, facts, res_type);
        }
        OP_IMUL => {
            if let Some((var, c2)) = split_const(a, b, consts) {
                if c2.is_power_of_two() && c2 > 1 && c2 <= m && same_ty(res_type, var, ty) {
                    return emit_bin_const(
                        OP_SHIFT_LEFT_LOGICAL,
                        ty,
                        res,
                        var,
                        u64::from(c2.trailing_zeros()),
                        consts,
                        res_type,
                    );
                }
                if let Some(&(OP_IMUL, x, y)) = facts.defs.get(&var)
                    && let Some((base, c1)) = split_const(x, y, consts)
                    && same_ty(res_type, base, ty)
                {
                    return emit_bin_const(
                        OP_IMUL,
                        ty,
                        res,
                        base,
                        c1.wrapping_mul(c2) & m,
                        consts,
                        res_type,
                    );
                }
            }
        }
        OP_UDIV | OP_UMOD => {
            if let Some(d) = cb
                && d > 1
                && d.is_power_of_two()
                && same_ty(res_type, a, ty)
            {
                return if op == OP_UDIV {
                    emit_bin_const(
                        OP_SHIFT_RIGHT_LOGICAL,
                        ty,
                        res,
                        a,
                        u64::from(d.trailing_zeros()),
                        consts,
                        res_type,
                    )
                } else {
                    emit_bin_const(OP_BITWISE_AND, ty, res, a, d - 1, consts, res_type)
                };
            }
        }
        _ => {}
    }
    Fold::Keep
}
