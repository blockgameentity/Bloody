//! Bank-index peeling, lane-address matchers, and ballot classifiers for [`super::wave_split_v3`].

use victory_spirv::det::HashMap;

use super::wave_split_v3_ir::*;

/// A bank-relative slot offset guaranteed to stay within `[0, bank_size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LaneOff {
    /// Constant lane offset `k < bank_size`.
    Const(u32),
    /// Dynamic lane SSA ID proven `< bank_size`.
    Id(u32),
    /// Dynamic lane SSA ID plus a constant offset `k` peeled from `bank_size + k` (`k < bank_size`).
    IdPlusConst(u32, u32),
}

impl LaneOff {
    pub(super) fn id_operand(self) -> Option<u32> {
        match self {
            LaneOff::Const(_) => None,
            LaneOff::Id(id) | LaneOff::IdPlusConst(id, _) => Some(id),
        }
    }

    pub(super) fn as_id(self) -> Option<u32> {
        match self {
            LaneOff::Id(id) => Some(id),
            LaneOff::Const(_) | LaneOff::IdPlusConst(_, _) => None,
        }
    }

    /// Emits `(lane_val, insts)` for adding to `cur_bank`.
    pub(super) fn emit_lane(self, ctx: &mut Ctx) -> (u32, Option<Inst>) {
        match self {
            LaneOff::Const(k) => (ctx.u32_const(k), None),
            LaneOff::Id(id) => (id, None),
            LaneOff::IdPlusConst(id, k) => {
                let ck = ctx.u32_const(k);
                let (sum, inst) = ctx.emit(OP_IADD, ctx.u32_ty, &[id, ck]);
                (sum, Some(inst))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum BallotKind {
    None,
    Raw(u32),
    Ff1(u32),
}

pub(super) fn is_li(id: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> bool {
    defs.get(&id).is_some_and(|i| ctx.is_li_load(i))
}

fn is_bank0(id: u32, depth: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> bool {
    if depth == 0 {
        return false;
    }
    let small_c = |x: u32| {
        ctx.const_u32.get(&x).is_some_and(|&c| c < ctx.bank_size)
            || ctx.const_i32.get(&x).is_some_and(|&c| c >= 0 && (c as u32) < ctx.bank_size)
    };
    if small_c(id) {
        return true;
    }
    let Some(d) = defs.get(&id) else { return false };
    if ctx.is_li_load(d) || is_wave_base_id(id, defs, ctx) {
        return true;
    }
    match d.op {
        OP_SELECT if d.ops.len() == 5 => {
            is_bank0(d.ops[3], depth - 1, defs, ctx) && is_bank0(d.ops[4], depth - 1, defs, ctx)
        }
        OP_BITWISE_AND if d.ops.len() == 4 && (small_c(d.ops[2]) || small_c(d.ops[3])) => true,
        OP_BITWISE_XOR | OP_BITWISE_AND if d.ops.len() == 4 => {
            let (a, b) = (d.ops[2], d.ops[3]);
            is_bank0(a, depth - 1, defs, ctx) && is_bank0(b, depth - 1, defs, ctx)
        }
        OP_IADD if d.ops.len() == 4 => {
            let (a, b) = (d.ops[2], d.ops[3]);
            let ca = ctx.const_u32.get(&a).copied();
            let cb = ctx.const_u32.get(&b).copied();
            // Only accept `base + k` when `k < 64` (never folded `bank_size + k`).
            if let Some(k) = cb
                && k < 64
                && is_wave_base_id(a, defs, ctx)
            {
                return true;
            }
            if let Some(k) = ca
                && k < 64
                && is_wave_base_id(b, defs, ctx)
            {
                return true;
            }
            // Reject any constant `>= bank_size` or arbitrary unproved sums.
            ca == Some(0) && is_bank0(b, depth - 1, defs, ctx)
                || cb == Some(0) && is_bank0(a, depth - 1, defs, ctx)
        }
        _ => false,
    }
}

/// Peels a `lane_exact` bank offset (dynamic `(p & 1) << shift` / `(p & 1) * bank`, static `0` /
/// `bank_size`, or constant-folded `bank_size + k` such as `65`, `95`, `97`, `98`) from `idx`.
/// Returns `None` if `idx` cannot be safely proven bank-relative within `[0, bank_size)`.
pub(super) fn peel_bank(idx: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> Option<LaneOff> {
    let shift = ctx.bank_size.trailing_zeros();
    let is_bank_off = |id: u32| -> bool {
        let Some(d) = defs.get(&id) else { return false };
        match d.op {
            OP_SHIFT_LEFT_LOGICAL if d.ops.len() == 4 => {
                ctx.const_u32.get(&d.ops[3]) == Some(&shift)
                    && defs.get(&d.ops[2]).is_some_and(|a| {
                        a.op == OP_BITWISE_AND && a.ops.len() == 4 && ctx.const_u32.get(&a.ops[3]) == Some(&1)
                    })
            }
            OP_IMUL if d.ops.len() == 4 => {
                let chk = |p, c| {
                    ctx.const_u32.get(&c) == Some(&ctx.bank_size)
                        && defs.get(&p).is_some_and(|x| {
                            x.op == OP_BITWISE_AND && x.ops.len() == 4 && ctx.const_u32.get(&x.ops[3]) == Some(&1)
                        })
                };
                chk(d.ops[2], d.ops[3]) || chk(d.ops[3], d.ops[2])
            }
            _ => false,
        }
    };
    if is_bank_off(idx) {
        return Some(LaneOff::Const(0));
    }
    if let Some(&c) = ctx.const_u32.get(&idx) {
        return (c < 2 * ctx.bank_size).then_some(LaneOff::Const(c % ctx.bank_size));
    }
    if let Some(d) = defs.get(&idx)
        && d.op == OP_IADD
        && d.ops.len() == 4
    {
        let (a, b) = (d.ops[2], d.ops[3]);
        if is_bank_off(a) {
            return is_bank0(b, 6, defs, ctx).then_some(LaneOff::Id(b));
        }
        if is_bank_off(b) {
            return is_bank0(a, 6, defs, ctx).then_some(LaneOff::Id(a));
        }
        if let Some(&ca) = ctx.const_u32.get(&a) {
            if ca == 0 || ca == ctx.bank_size {
                return is_bank0(b, 6, defs, ctx).then_some(LaneOff::Id(b));
            }
            if ca > ctx.bank_size && ca < 2 * ctx.bank_size {
                let k = ca - ctx.bank_size;
                return is_bank0(b, 6, defs, ctx).then_some(LaneOff::IdPlusConst(b, k));
            }
        }
        if let Some(&cb) = ctx.const_u32.get(&b) {
            if cb == 0 || cb == ctx.bank_size {
                return is_bank0(a, 6, defs, ctx).then_some(LaneOff::Id(a));
            }
            if cb > ctx.bank_size && cb < 2 * ctx.bank_size {
                let k = cb - ctx.bank_size;
                return is_bank0(a, 6, defs, ctx).then_some(LaneOff::IdPlusConst(a, k));
            }
        }
    }
    is_bank0(idx, 6, defs, ctx).then_some(LaneOff::Id(idx))
}

pub(super) fn is_peer_lane(lane: LaneOff, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> bool {
    let Some(id) = lane.as_id() else { return false };
    let Some(d) = defs.get(&id) else { return false };
    if d.op != OP_BITWISE_XOR || d.ops.len() != 4 {
        return false;
    }
    let (a, b) = (d.ops[2], d.ops[3]);
    (is_li(a, defs, ctx) && ctx.const_u32.get(&b) == Some(&32))
        || (is_li(b, defs, ctx) && ctx.const_u32.get(&a) == Some(&32))
}

/// Returns `true` if `id` equals `LocalInvocationIndex & ~63` (`0xffff_ffc0`).
pub(super) fn is_wave_base_id(id: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> bool {
    let Some(d) = defs.get(&id) else { return false };
    if d.op != OP_BITWISE_AND || d.ops.len() != 4 {
        return false;
    }
    let (a, b) = (d.ops[2], d.ops[3]);
    (is_li(a, defs, ctx) && ctx.const_u32.get(&b) == Some(&0xffff_ffc0))
        || (is_li(b, defs, ctx) && ctx.const_u32.get(&a) == Some(&0xffff_ffc0))
}

/// Returns `Some((base_id, k))` if `lane` is `(li & ~63) + k` for `k in 0..64` (including `k = 0`).
pub(super) fn wave_base_offset(lane: LaneOff, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> Option<(u32, u32)> {
    if let LaneOff::IdPlusConst(id, k) = lane {
        return (is_wave_base_id(id, defs, ctx) && k < 64).then_some((id, k));
    }
    let id = lane.as_id()?;
    if is_wave_base_id(id, defs, ctx) {
        return Some((id, 0));
    }
    let d = defs.get(&id)?;
    if d.op != OP_IADD || d.ops.len() != 4 {
        return None;
    }
    let (a, b) = (d.ops[2], d.ops[3]);
    if is_wave_base_id(a, defs, ctx)
        && let Some(&k) = ctx.const_u32.get(&b)
        && k < 64
    {
        return Some((a, k));
    }
    if is_wave_base_id(b, defs, ctx)
        && let Some(&k) = ctx.const_u32.get(&a)
        && k < 64
    {
        return Some((b, k));
    }
    None
}

fn ballot_pred_of_extract(id: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> Option<u32> {
    let d = defs.get(&id)?;
    if d.op == OP_COMPOSITE_EXTRACT
        && d.ops.len() == 4
        && d.ops[3] == 0
        && let Some(b) = defs.get(&d.ops[2])
        && b.op == OP_GROUP_BALLOT
        && b.ops.len() == 4
        && ctx.const_u32.get(&b.ops[2]) == Some(&3)
    {
        return Some(b.ops[3]);
    }
    None
}

/// Classifies `val` as `Raw(pred)` or `Ff1(pred)`.
pub(super) fn classify_ballot(val: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> BallotKind {
    let Some(d) = defs.get(&val) else {
        return BallotKind::None;
    };
    if let Some(p) = ballot_pred_of_extract(val, defs, ctx) {
        return BallotKind::Raw(p);
    }
    let inner = if d.op == OP_BITCAST && d.ops.len() == 3 { d.ops[2] } else { val };
    let Some(sel1) = defs.get(&inner) else {
        return BallotKind::None;
    };
    if sel1.op != OP_SELECT || sel1.ops.len() != 5 {
        return BallotKind::None;
    }
    let is_neg1 = |x: u32| ctx.const_i32.get(&x) == Some(&-1) || ctx.const_u32.get(&x) == Some(&u32::MAX);
    if !is_neg1(sel1.ops[3]) {
        return BallotKind::None;
    }
    if let Some(add_hi) = defs.get(&sel1.ops[4])
        && add_hi.op == OP_IADD
        && add_hi.ops.len() == 4
        && defs.get(&add_hi.ops[3]).is_some_and(|x| {
            x.op == OP_BITWISE_AND
                && x.ops.len() == 4
                && is_li(x.ops[2], defs, ctx)
                && ctx.const_u32.get(&x.ops[3]) == Some(&32)
        })
        && let Some(sel2) = defs.get(&add_hi.ops[2])
        && sel2.op == OP_SELECT
        && sel2.ops.len() == 5
        && let Some(lsb_lo) = defs.get(&sel2.ops[4])
        && lsb_lo.op == OP_EXT_INST
        && lsb_lo.ops.len() == 5
        && lsb_lo.ops[2] == ctx.glsl_ext
        && lsb_lo.ops[3] == GLSL_FIND_ILSB
    {
        let lo_id = match defs.get(&lsb_lo.ops[4]) {
            Some(bc) if bc.op == OP_BITCAST && bc.ops.len() == 3 => bc.ops[2],
            _ => lsb_lo.ops[4],
        };
        if let Some(p) = ballot_pred_of_extract(lo_id, defs, ctx) {
            return BallotKind::Ff1(p);
        }
    }
    BallotKind::None
}
