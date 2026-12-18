//! Known-bits tracking (`zeros` / `ones`) and comparison folding for [`super`].

use super::*;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct BitInfo {
    pub(super) zeros: u64,
    pub(super) ones: u64,
}

#[inline]
fn bit_ceil_u64(v: u64) -> u32 {
    if v == 0 { 0 } else { 64 - v.leading_zeros() }
}

impl BitInfo {
    #[inline]
    pub(super) fn from_const(v: u64, m: u64) -> Self {
        let val = v & m;
        Self {
            zeros: (!val) & m,
            ones: val,
        }
    }

    #[inline]
    pub(super) fn maybe_one(self, m: u64) -> u64 {
        (!self.zeros) & m
    }

    #[inline]
    fn and(self, o: Self, m: u64) -> Self {
        Self {
            zeros: (self.zeros | o.zeros) & m,
            ones: self.ones & o.ones & m,
        }
    }

    #[inline]
    fn or(self, o: Self, m: u64) -> Self {
        Self {
            zeros: self.zeros & o.zeros & m,
            ones: (self.ones | o.ones) & m,
        }
    }

    #[inline]
    fn xor(self, o: Self, m: u64) -> Self {
        Self {
            zeros: ((self.zeros & o.zeros) | (self.ones & o.ones)) & m,
            ones: ((self.zeros & o.ones) | (self.ones & o.zeros)) & m,
        }
    }

    pub(super) fn add_sub(self, o: Self, is_sub: bool, m: u64) -> (Self, u64, u64) {
        let (a_min, a_max) = (self.ones & m, self.maybe_one(m));
        let b_adj = if is_sub {
            Self {
                zeros: o.ones & m,
                ones: o.zeros & m,
            }
        } else {
            o
        };
        let (b_min, b_max) = (b_adj.ones & m, b_adj.maybe_one(m));
        let cin = u64::from(is_sub);
        let min_sum = a_min.wrapping_add(b_min).wrapping_add(cin);
        let max_sum = a_max.wrapping_add(b_max).wrapping_add(cin);
        let min_carry = (min_sum ^ a_min ^ b_min) & m;
        let max_carry = (max_sum ^ a_max ^ b_max) & m;
        let carry = Self {
            zeros: (!max_carry) & m,
            ones: min_carry,
        };
        (self.xor(b_adj, m).xor(carry, m), min_carry, max_carry)
    }

    pub(super) fn mul(self, o: Self, w: u16, m: u64) -> Self {
        let tz = (!self.zeros).trailing_zeros().min(u32::from(w))
            + (!o.zeros).trailing_zeros().min(u32::from(w));
        if tz >= u32::from(w) {
            return Self { zeros: m, ones: 0 };
        }
        let mut zeros = mask(tz as u16);
        let prod_max = u128::from(self.maybe_one(m)) * u128::from(o.maybe_one(m));
        let bits = 128 - prod_max.leading_zeros();
        if bits < u32::from(w) {
            zeros |= m & !mask(bits as u16);
        }
        Self {
            zeros: zeros & m,
            ones: 0,
        }
    }
}

pub(super) fn bit_info(id: u32, w: u16, consts: &ConstPool, facts: &Facts) -> BitInfo {
    let m = mask(w);
    if let Some((_, v)) = consts.as_int(id) {
        return BitInfo::from_const(v, m);
    }
    facts.bits.get(&id).map_or(BitInfo::default(), |b| BitInfo {
        zeros: b.zeros & m,
        ones: b.ones & m,
    })
}

pub(super) fn compute_bits(
    op: u32,
    ops: &[u32],
    consts: &ConstPool,
    facts: &Facts,
    res_type: &[u32],
) -> Option<BitInfo> {
    let ty = *ops.first()?;
    let w = consts.int_width(ty)?;
    let m = mask(w);
    let b = |id| bit_info(id, w, consts, facts);
    Some(match op {
        OP_BITCAST if ops.len() >= 3 => {
            let sty = res_type.get(ops[2] as usize).copied().unwrap_or(0);
            if consts.int_width(sty) == Some(w) {
                b(ops[2])
            } else {
                return None;
            }
        }
        OP_UCONVERT | OP_SCONVERT if ops.len() >= 3 => {
            let sty = res_type.get(ops[2] as usize).copied().unwrap_or(0);
            let (sw, _) = consts.int_info(sty)?;
            let src = bit_info(ops[2], sw, consts, facts);
            let sm = mask(sw);
            if w <= sw {
                BitInfo {
                    zeros: src.zeros & m,
                    ones: src.ones & m,
                }
            } else if op == OP_UCONVERT {
                BitInfo {
                    zeros: (src.zeros | (m & !sm)) & m,
                    ones: src.ones & sm,
                }
            } else {
                let sbit = 1u64 << (sw - 1);
                let ext = m & !sm;
                BitInfo {
                    zeros: ((src.zeros & sm) | if (src.zeros & sbit) != 0 { ext } else { 0 }) & m,
                    ones: ((src.ones & sm) | if (src.ones & sbit) != 0 { ext } else { 0 }) & m,
                }
            }
        }
        OP_SELECT if ops.len() >= 5 => {
            let (ba, bb) = (b(ops[3]), b(ops[4]));
            BitInfo {
                zeros: ba.zeros & bb.zeros & m,
                ones: ba.ones & bb.ones & m,
            }
        }
        OP_NOT if ops.len() >= 3 => {
            let ba = b(ops[2]);
            BitInfo {
                zeros: ba.ones & m,
                ones: ba.zeros & m,
            }
        }
        OP_SNEGATE if ops.len() >= 3 => BitInfo::from_const(0, m).add_sub(b(ops[2]), true, m).0,
        OP_BIT_COUNT if ops.len() >= 3 => {
            let sty = res_type.get(ops[2] as usize).copied().unwrap_or(0);
            let (sw, _) = consts.int_info(sty)?;
            let max_c = u64::from(
                bit_info(ops[2], sw, consts, facts)
                    .maybe_one(mask(sw))
                    .count_ones(),
            );
            let top = bit_ceil_u64(max_c);
            BitInfo {
                zeros: if top < u32::from(w) {
                    m & !mask(top as u16)
                } else {
                    0
                },
                ones: 0,
            }
        }
        OP_BITWISE_AND if ops.len() >= 4 => b(ops[2]).and(b(ops[3]), m),
        OP_BITWISE_OR if ops.len() >= 4 => b(ops[2]).or(b(ops[3]), m),
        OP_BITWISE_XOR if ops.len() >= 4 => b(ops[2]).xor(b(ops[3]), m),
        OP_IADD if ops.len() >= 4 => {
            let mut bi = b(ops[2]).add_sub(b(ops[3]), false, m).0;
            if ops[2] == ops[3] {
                bi.zeros |= 1;
            }
            bi
        }
        OP_ISUB if ops.len() >= 4 => b(ops[2]).add_sub(b(ops[3]), true, m).0,
        OP_IMUL if ops.len() >= 4 => b(ops[2]).mul(b(ops[3]), w, m),
        OP_UDIV | OP_UMOD if ops.len() >= 4 => {
            let (_, d) = consts.as_int(ops[3])?;
            if d == 0 {
                return None;
            }
            let max_a = b(ops[2]).maybe_one(m);
            let max_v = if op == OP_UDIV {
                max_a / d
            } else {
                max_a.min(d - 1)
            };
            let top = bit_ceil_u64(max_v);
            BitInfo {
                zeros: if top < u32::from(w) {
                    m & !mask(top as u16)
                } else {
                    0
                },
                ones: 0,
            }
        }
        OP_SHIFT_LEFT_LOGICAL if ops.len() >= 4 => {
            let ba = b(ops[2]);
            if ba.zeros == m {
                return Some(BitInfo { zeros: m, ones: 0 });
            }
            let sh = consts.as_int(ops[3])?.1;
            if sh >= u64::from(w) {
                return None;
            }
            BitInfo {
                zeros: ((ba.zeros << sh) | mask(sh as u16)) & m,
                ones: (ba.ones << sh) & m,
            }
        }
        OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC if ops.len() >= 4 => {
            let ba = b(ops[2]);
            if ba.zeros == m {
                return Some(BitInfo { zeros: m, ones: 0 });
            }
            let sh = consts.as_int(ops[3])?.1;
            if sh >= u64::from(w) {
                return None;
            }
            let high = if sh == 0 { 0 } else { m ^ mask(w - sh as u16) };
            if op == OP_SHIFT_RIGHT_LOGICAL {
                BitInfo {
                    zeros: ((ba.zeros >> sh) | high) & m,
                    ones: (ba.ones >> sh) & m,
                }
            } else {
                let sbit = 1u64 << (w - 1);
                let hz = if (ba.zeros & sbit) != 0 { high } else { 0 };
                let ho = if (ba.ones & sbit) != 0 { high } else { 0 };
                BitInfo {
                    zeros: ((ba.zeros >> sh) | hz) & m,
                    ones: ((ba.ones >> sh) | ho) & m,
                }
            }
        }
        _ => return None,
    })
}

pub(super) fn record_extra(
    facts: &mut Facts,
    op: u32,
    ops: &[u32],
    consts: &ConstPool,
    res_type: &[u32],
) {
    let res = ops[1];
    if let Some(bi) = compute_bits(op, ops, consts, facts, res_type)
        && (bi.zeros != 0 || bi.ones != 0)
    {
        facts.bits.insert(res, bi);
    }
    if ops.len() >= 3
        && matches!(
            op,
            OP_BITCAST
                | OP_UCONVERT
                | OP_SCONVERT
                | OP_SNEGATE
                | OP_NOT
                | OP_IADD
                | OP_ISUB
                | OP_IMUL
                | OP_SHIFT_LEFT_LOGICAL
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_SHIFT_RIGHT_ARITHMETIC
                | OP_BITWISE_AND
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
        )
    {
        facts
            .defs
            .insert(res, (op, ops[2], ops.get(3).copied().unwrap_or(0)));
    }
}

pub(super) fn fold_known_const(
    op: u32,
    ops: &[u32],
    consts: &mut ConstPool,
    facts: &Facts,
    res_type: &mut Vec<u32>,
) -> Option<u32> {
    if op == OP_COPY_OBJECT {
        return None;
    }
    let ty = ops[0];
    let w = consts.int_width(ty)?;
    let bi = compute_bits(op, ops, consts, facts, res_type)?;
    if (bi.zeros | bi.ones) == mask(w) {
        return consts.get_int(ty, bi.ones, res_type);
    }
    None
}

pub(super) fn fold_cmp_bits(
    op: u32,
    w: u16,
    a: u32,
    b: u32,
    consts: &ConstPool,
    facts: &Facts,
) -> Option<bool> {
    let (m, ba, bb) = (
        mask(w),
        bit_info(a, w, consts, facts),
        bit_info(b, w, consts, facts),
    );
    if ((ba.ones & bb.zeros) | (ba.zeros & bb.ones)) != 0 {
        if op == OP_IEQUAL {
            return Some(false);
        }
        if op == OP_INOT_EQUAL {
            return Some(true);
        }
    }
    let (amin, amax) = (ba.ones & m, ba.maybe_one(m));
    let (bmin, bmax) = (bb.ones & m, bb.maybe_one(m));
    match op {
        OP_UGREATER_THAN if amin > bmax => Some(true),
        OP_UGREATER_THAN if amax <= bmin => Some(false),
        OP_UGREATER_THAN_EQUAL if amin >= bmax => Some(true),
        OP_UGREATER_THAN_EQUAL if amax < bmin => Some(false),
        OP_ULESS_THAN if amax < bmin => Some(true),
        OP_ULESS_THAN if amin >= bmax => Some(false),
        OP_ULESS_THAN_EQUAL if amax <= bmin => Some(true),
        OP_ULESS_THAN_EQUAL if amin > bmax => Some(false),
        _ => None,
    }
}
