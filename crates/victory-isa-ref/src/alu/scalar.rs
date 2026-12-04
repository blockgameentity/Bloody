//! Scalar (uniform) instructions: SOP1, SOP2 and SOPC.

use crate::bits::{ashr32, bfe, bfm_b32, lshr32, shl32, sign_extend};
use crate::op::Op;
use crate::run::{Field, Operands, Outputs};

/// Evaluate one scalar instruction, writing its result into `out`.
pub(super) fn eval(op: Op, operands: &Operands, _field: Field, out: &mut Outputs) {
    use Op::*;
    let (a, b) = (operands.word(0), operands.word(1));
    let (sa, sb) = (a as i32, b as i32);
    // `s_cmpk_*` compares one scalar against the instruction's immediate.
    let (ka, kb) = (a, operands.literal);
    let (ksa, ksb) = (ka as i32, kb as i32);

    let (value, scc) = match op {
        SMovB32 => (a, None),
        SNotB32 => (!a, None),
        SSextI32I8 => (sign_extend(a, 8), None),
        SSextI32I16 => (sign_extend(a, 16), None),
        SBitset0B32 => (a & !(1 << (b & 31)), None),
        SBitset1B32 => (a | (1 << (b & 31)), None),

        // Wrapping add/sub; carry out (unsigned) and overflow (signed) both
        // land in SCC on GFX10.
        SAddU32 | SAddI32 => {
            let (sum, carry) = a.overflowing_add(b);
            (sum, Some(carry))
        }
        SSubU32 | SSubI32 => {
            let (diff, borrow) = a.overflowing_sub(b);
            (diff, Some(borrow))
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

        SMinI32 => (sa.min(sb) as u32, None),
        SMinU32 => (a.min(b), None),
        SMaxI32 => (sa.max(sb) as u32, None),
        SMaxU32 => (a.max(b), None),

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
            (lshr32(a, offset) & bfm_b32(size, 0), None)
        }
        SBfeI32 => {
            let (offset, size) = bfe(b);
            let field = lshr32(a, offset) & bfm_b32(size, 0);
            (sign_extend(field, size), None)
        }
        SBfmB32 => (bfm_b32(a, b), None),

        SMulI32 => (sa.wrapping_mul(sb) as u32, None),
        SLshl1AddU32 => (shl32(a, 1).wrapping_add(b), None),
        SLshl2AddU32 => (shl32(a, 2).wrapping_add(b), None),
        SLshl3AddU32 => (shl32(a, 3).wrapping_add(b), None),
        SLshl4AddU32 => (shl32(a, 4).wrapping_add(b), None),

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

    out.scalar = value;
    if let Some(scc) = scc {
        out.scc = scc;
    }
}
