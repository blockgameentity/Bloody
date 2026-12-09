//! Scalar (uniform) instructions: SOP1, SOP2 and SOPC.

use crate::bits::{
    absdiff_i32, ashr32, ashr64, bfe, bfe_i32, bfe_u32, bfm_b32, lshr32, lshr64, reverse_bits32,
    shl32, shl64, sign_extend,
};
use crate::op::Op;
use crate::run::{Field, Operands, Outputs};

/// The instructions whose result is an SGPR pair, evaluated on 64 bits.
///
/// They are kept apart from the single-word arms so that none of the 32-bit
/// rules above have to carry a width they were never written for. Source 0 is
/// the pair or the value, source 1 the scalar operand, exactly as each
/// mnemonic spells it.
fn pair_value(op: Op, operands: &Operands) -> Option<u64> {
    use Op::*;
    let a = operands.qword(0);
    let b = operands.word(1);
    Some(match op {
        SMovB64 => a,
        SBitset0B64 => a & !(1u64 << (b & 63)),
        SBitset1B64 => a | (1u64 << (b & 63)),
        SLshlB64 => shl64(a, b),
        SAndB64 => a & operands.qword(1),
        SOrB64 => a | operands.qword(1),
        SXorB64 => a ^ operands.qword(1),
        SAndn2B64 => a & !operands.qword(1),
        SOrn2B64 => a | !operands.qword(1),
        SNandB64 => !(a & operands.qword(1)),
        SNorB64 => !(a | operands.qword(1)),
        SXnorB64 => !(a ^ operands.qword(1)),
        SNotB64 => !a,
        SCselectB64 => {
            if operands.scc {
                a
            } else {
                operands.qword(1)
            }
        }
        // `s_wqm`: every quad of four bits becomes all-ones if any bit of it is set.
        SWqmB64 => wqm(a, 64),
        SLshrB64 => lshr64(a, b),
        SAshrI64 => ashr64(a as i64, b) as u64,
        _ => return None,
    })
}

/// Evaluate one scalar instruction, writing its result into `out`.
pub(super) fn eval(op: Op, operands: &Operands, _field: Field, out: &mut Outputs) {
    use Op::*;
    if let Some(value) = pair_value(op, operands) {
        out.scalar = value as u32;
        out.pair = value;
        // SCC = (D != 0) over the whole 64-bit result, for every pair op that
        // writes it (the shifts, the bitwise forms; `s_mov`/`s_bitset` do not).
        if op.info().writes_scc {
            out.scc = value != 0;
        }
        return;
    }
    let (a, b) = (operands.word(0), operands.word(1));
    let (sa, sb) = (a as i32, b as i32);
    // `s_cmpk_*` compares one scalar against the instruction's immediate.
    let (ka, kb) = (a, operands.literal);
    let (ksa, ksb) = (ka as i32, kb as i32);

    let (value, scc) = match op {
        SMovB32 => (a, None),
        SNotB32 => (!a, None),
        SBreveB32 => (reverse_bits32(a), None),
        // `s_cselect_b32` takes the first source when SCC is set (`SCC ? S0 : S1`).
        SCselectB32 => (if operands.scc { a } else { b }, None),
        // `s_absdiff_i32` answers all-ones when the difference is `INT_MIN`'s
        // magnitude; its SCC is the result's (`D != 0`, below).
        SAbsdiffI32 => (absdiff_i32(sa, sb), None),
        SSextI32I8 => (sign_extend(a, 8), None),
        SSextI32I16 => (sign_extend(a, 16), None),
        SBitset0B32 => (a & !(1 << (b & 31)), None),
        SBitset1B32 => (a | (1 << (b & 31)), None),
        SWqmB32 => (wqm(u64::from(a), 32) as u32, Some(wqm(u64::from(a), 32) != 0)),
        // `s_ff1_i32`: the index of the first set bit from the LSB, -1 if none.
        SFf1I32B32 => (if a == 0 { u32::MAX } else { a.trailing_zeros() }, None),
        SFf1I32B64 => {
            let q = operands.qword(0);
            (if q == 0 { u32::MAX } else { q.trailing_zeros() }, None)
        }
        SMulkI32 => (sa.wrapping_mul(i32::from(operands.literal as u16 as i16)) as u32, None),
        // `v_readlane_b32 sdst, vsrc0, ssrc1`: the word lane `ssrc1` holds.
        // The index is an SGPR, so it reaches a lane above 31 in a wave64
        // wave; masking it to the widest wave is the whole rule.
        VReadlaneB32 => (operands.sources[0].lane(crate::lane::readlane(b)), None),
        // `v_readfirstlane_b32`: the lowest lane EXEC enables, which is 32 or
        // more once the low half is disabled.
        VReadfirstlaneB32 => (
            operands.sources[0].lane(crate::lane::first_active(operands.exec)),
            None,
        ),

        // Wrapping add/sub; carry out (unsigned) and overflow (signed) both
        // land in SCC on GFX10.
        SAddU32 => {
            let (sum, carry) = a.overflowing_add(b);
            (sum, Some(carry))
        }
        SSubU32 => {
            let (diff, borrow) = a.overflowing_sub(b);
            (diff, Some(borrow))
        }
        // The signed forms set SCC on signed overflow, not on the carry
        // (RDNA2 ISA: `SCC = S0[31] == S1[31] && S0[31] != D[31]` for add).
        SAddI32 => {
            let (sum, over) = sa.overflowing_add(sb);
            (sum as u32, Some(over))
        }
        SSubI32 => {
            let (diff, over) = sa.overflowing_sub(sb);
            (diff as u32, Some(over))
        }
        SAddcU32 => {
            let (partial, c1) = a.overflowing_add(b);
            let (sum, c2) = partial.overflowing_add(u32::from(operands.scc));
            (sum, Some(c1 || c2))
        }
        SSubbU32 => {
            let (partial, c1) = a.overflowing_sub(b);
            let (diff, c2) = partial.overflowing_sub(u32::from(operands.scc));
            (diff, Some(c1 || c2))
        }

        // SCC = whether S0 was the one chosen (`S0 < S1` for min).
        SMinI32 => (sa.min(sb) as u32, Some(sa < sb)),
        SMinU32 => (a.min(b), Some(a < b)),
        SMaxI32 => (sa.max(sb) as u32, Some(sa > sb)),
        SMaxU32 => (a.max(b), Some(a > b)),

        SAndB32 => (a & b, None),
        SOrB32 => (a | b, None),
        SXorB32 => (a ^ b, None),
        SAndn2B32 => (a & !b, None),
        SOrn2B32 => (a | !b, None),
        SNandB32 => (!(a & b), None),
        SNorB32 => (!(a | b), None),
        SXnorB32 => (!(a ^ b), None),

        SLshlB32 => (shl32(a, b), None),
        SLshrB32 => (lshr32(a, b), None),
        SAshrI32 => (ashr32(sa, b) as u32, None),

        SBfeU32 => {
            let (offset, size) = bfe(b);
            (bfe_u32(a, offset, size), None)
        }
        SBfeI32 => {
            let (offset, size) = bfe(b);
            (bfe_i32(a, offset, size), None)
        }
        SBfmB32 => (bfm_b32(a, b), None),
        // `s_mul_hi_*`: the high word of the 64-bit product, unsigned and
        // signed.
        SMulHiU32 => (((u64::from(a) * u64::from(b)) >> 32) as u32, None),
        SMulHiI32 => (((i64::from(sa) * i64::from(sb)) >> 32) as u32, None),
        // `s_pack_ll_b32_b16`: the low half of each source, the second above
        // the first.
        SPackLlB32B16 => ((b & 0xffff) << 16 | (a & 0xffff), None),

        SMulI32 => (sa.wrapping_mul(sb) as u32, None),
        // `tmp = (S0 << n) + S1; SCC = tmp >= 2^32` (RDNA2 ISA), on 64 bits.
        SLshl1AddU32 | SLshl2AddU32 | SLshl3AddU32 | SLshl4AddU32 => {
            let n = match op {
                SLshl1AddU32 => 1,
                SLshl2AddU32 => 2,
                SLshl3AddU32 => 3,
                _ => 4,
            };
            let tmp = (u64::from(a) << n) + u64::from(b);
            (tmp as u32, Some(tmp >> 32 != 0))
        }
        // SOPK: `D += sext(imm16)`; SCC = signed overflow.
        SAddkI32 => {
            let (sum, over) = sa.overflowing_add(i32::from(operands.literal as u16 as i16));
            (sum as u32, Some(over))
        }
        SAbsI32 => (sa.unsigned_abs(), None),
        SBcnt0I32B32 => (a.count_zeros(), None),
        SBcnt1I32B32 => (a.count_ones(), None),

        SCmpEqI32 => (0, Some(sa == sb)),
        SCmpLgI32 => (0, Some(sa != sb)),
        SCmpGtI32 => (0, Some(sa > sb)),
        SCmpGeI32 => (0, Some(sa >= sb)),
        SCmpLtI32 => (0, Some(sa < sb)),
        SCmpLeI32 => (0, Some(sa <= sb)),
        SCmpEqU32 => (0, Some(a == b)),
        SCmpLgU32 => (0, Some(a != b)),
        SCmpGtU32 => (0, Some(a > b)),
        SCmpGeU32 => (0, Some(a >= b)),
        SCmpLtU32 => (0, Some(a < b)),
        SCmpLeU32 => (0, Some(a <= b)),
        SCmpkEqI32 => (0, Some(ksa == ksb)),
        SCmpkLgI32 => (0, Some(ksa != ksb)),
        SCmpkGtI32 => (0, Some(ksa > ksb)),
        SCmpkGeI32 => (0, Some(ksa >= ksb)),
        SCmpkLtI32 => (0, Some(ksa < ksb)),
        SCmpkLeI32 => (0, Some(ksa <= ksb)),
        SCmpkEqU32 => (0, Some(ka == kb)),
        SCmpkLgU32 => (0, Some(ka != kb)),
        SCmpkGtU32 => (0, Some(ka > kb)),
        SCmpkGeU32 => (0, Some(ka >= kb)),
        SCmpkLtU32 => (0, Some(ka < kb)),
        SCmpkLeU32 => (0, Some(ka <= kb)),

        // A vector opcode reached through the scalar path is a caller error;
        // `run_one` dispatches on `Op::info().dest`, so this cannot happen.
        _ => unreachable!("{} is not a scalar instruction", op.name()),
    };

    // Bitwise, shift, bit-field and absolute-difference results set SCC when
    // they are not zero (RDNA2 ISA: `SCC = (D != 0)`).
    let scc = scc.or_else(|| {
        matches!(
            op,
            SNotB32
                | SAndB32
                | SOrB32
                | SXorB32
                | SAndn2B32
                | SOrn2B32
                | SNandB32
                | SNorB32
                | SXnorB32
                | SLshlB32
                | SLshrB32
                | SAshrI32
                | SBfeU32
                | SBfeI32
                | SAbsdiffI32
                | SAbsI32
                | SBcnt0I32B32
                | SBcnt1I32B32
        )
        .then_some(value != 0)
    });
    out.scalar = value;
    if let Some(scc) = scc {
        out.scc = scc;
    }
}

/// `s_wqm_*`: each aligned group of four bits of `x` (of `width` bits) becomes
/// all ones when any bit of it is set.
fn wqm(x: u64, width: u32) -> u64 {
    (0..width / 4).fold(0, |r, q| if x >> (4 * q) & 0xf != 0 { r | 0xf << (4 * q) } else { r })
}
