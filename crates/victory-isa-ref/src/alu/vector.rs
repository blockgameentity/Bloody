//! Vector instructions: VOP1, VOP2, VOP3 and VOPC, one lane at a time.
//!
//! `run_one` is called once per field position, so each of these is the manual's
//! per-lane definition applied at `operands.field.lane`. The lane mask is
//! carried out of the instruction as `Outputs::vector` plus the wave's EXEC: a
//! lane outside EXEC is not executed and keeps its old value, which
//! [`Outputs::masked`] applies on the caller's side.

use crate::bits::{
    alignbit_b32, alignbyte_b32, ashr32, bfe, bfm_b32, lshr32, med_u32, perm_b32, reverse_bits32,
    shl32, sign_extend,
};
use crate::op::{Dest, Op};
use crate::reg::{Mask, WAVE_LANES};
use crate::run::{Field, Operands, Outputs};

/// Evaluate one vector instruction at the field's lane.
pub(super) fn eval(op: Op, operands: &Operands, field: Field, out: &mut Outputs) {
    use Op::*;
    let lane = field.lane;
    let (a, b, c) = (operands.word(0), operands.word(1), operands.word(2));
    let (sa, sb, sc) = (a as i32, b as i32, c as i32);

    // A compare is not a per-lane instruction: its result is the whole wave's
    // mask, so it is evaluated over every lane at once.
    if matches!(op.info().dest, Dest::Vcc | Dest::Exec) {
        compare(op, operands, out);
        return;
    }

    let (value, vcc) = match op {
        VMovB32 => (a, None),
        VNotB32 => (!a, None),
        VBfrevB32 => (reverse_bits32(a), None),

        VAddNcU32 => (a.wrapping_add(b), None),
        VSubNcU32 => (a.wrapping_sub(b), None),
        VSubrevNcU32 => (b.wrapping_sub(a), None),
        // `_co_` writes the carry out of the 32-bit result to VCC.
        VAddCoU32 => (a.wrapping_add(b), Some(a.checked_add(b).is_none())),
        VSubCoU32 => (a.wrapping_sub(b), Some(a < b)),
        VSubrevCoU32 => (b.wrapping_sub(a), Some(b < a)),
        VAndB32 => (a & b, None),
        VOrB32 => (a | b, None),
        VXorB32 => (a ^ b, None),
        VXnorB32 => (!(a ^ b), None),
        VMinI32 => (sa.min(sb) as u32, None),
        VMaxI32 => (sa.max(sb) as u32, None),
        VMinU32 => (a.min(b), None),
        VMaxU32 => (a.max(b), None),

        // The `*rev` forms take the shift count in the first source.
        VLshlrevB32 => (shl32(b, a), None),
        VLshrrevB32 => (lshr32(b, a), None),
        VAshrrevI32 => (ashr32(sb, a) as u32, None),
        VMulLoU32 => (a.wrapping_mul(b), None),
        VMulHiU32 => (((a as u64 * b as u64) >> 32) as u32, None),
        VMulHiI32 => (((sa as i64 * sb as i64) >> 32) as u32, None),
        // `v_cndmask_b32`: the second source when VCC's lane bit is clear, the
        // third when it is set.
        VCndmaskB32 => (if operands.vcc_bit() { c } else { b }, None),

        VAdd3U32 => (a.wrapping_add(b).wrapping_add(c), None),
        VLshlAddU32 => (shl32(b, a).wrapping_add(c), None),
        VAddLshlU32 => (shl32(a.wrapping_add(b), c), None),
        VXadU32 => ((a ^ b).wrapping_add(c), None),
        VLshlOrB32 => (shl32(b, a) | c, None),
        VAndOrB32 => ((a & b) | c, None),
        VOr3B32 => (a | b | c, None),
        VBfeU32 => {
            let (offset, size) = bfe(b);
            (lshr32(a, offset) & bfm_b32(size, 0), None)
        }
        VBfeI32 => {
            let (offset, size) = bfe(b);
            let field = lshr32(a, offset) & bfm_b32(size, 0);
            (sign_extend(field, size), None)
        }
        VBfmB32 => (bfm_b32(a, b), None),
        // `v_bfi_b32`: the bits `b` selects, from `a` where clear and `c` where
        // set.
        VBfiB32 => ((a & !b) | (c & b), None),
        VAlignbitB32 => (alignbit_b32(a, b, c), None),
        VAlignbyteB32 => (alignbyte_b32(a, b, c), None),
        VPermB32 => (perm_b32(a, b, c), None),
        VMin3I32 => (sa.min(sb).min(sc) as u32, None),
        VMin3U32 => (a.min(b).min(c), None),
        VMax3I32 => (sa.max(sb).max(sc) as u32, None),
        VMax3U32 => (a.max(b).max(c), None),
        VMed3I32 => (sa.max(sb).min(sa.min(sb).max(sc)) as u32, None),
        VMed3U32 => (med_u32(a, b, c), None),

        _ => unreachable!("{} is not a vector value instruction", op.name()),
    };

    out.vector[lane] = value;
    if let Some(vcc) = vcc {
        out.vcc = (u64::from(vcc) << lane) | (out.vcc & !(1u64 << lane));
    }
}

/// The manual's integer compare predicate, on one lane's pair of words.
fn predicate(op: Op, a: u32, b: u32) -> bool {
    use Op::*;
    let (sa, sb) = (a as i32, b as i32);
    match op {
        VCmpEqI32 | VCmpxEqI32 => sa == sb,
        VCmpLgI32 | VCmpxLgI32 => sa != sb,
        VCmpLtI32 | VCmpxLtI32 => sa < sb,
        VCmpLeI32 | VCmpxLeI32 => sa <= sb,
        VCmpGtI32 | VCmpxGtI32 => sa > sb,
        VCmpGeI32 | VCmpxGeI32 => sa >= sb,
        VCmpEqU32 | VCmpxEqU32 => a == b,
        VCmpLgU32 | VCmpxLgU32 => a != b,
        VCmpLtU32 | VCmpxLtU32 => a < b,
        VCmpLeU32 | VCmpxLeU32 => a <= b,
        VCmpGtU32 | VCmpxGtU32 => a > b,
        VCmpGeU32 | VCmpxGeU32 => a >= b,
        _ => unreachable!("{} is not a compare", op.name()),
    }
}

/// A `v_cmp_*` writes VCC and a `v_cmpx_*` narrows EXEC, both over the whole
/// wave: a lane outside EXEC does not execute, so its VCC bit is left alone, and
/// a `v_cmpx_*` result is ANDed into the running EXEC.
fn compare(op: Op, operands: &Operands, out: &mut Outputs) {
    let mut mask: Mask = 0;
    for lane in 0..WAVE_LANES {
        if !crate::mask::active(operands.exec, lane) {
            continue;
        }
        let (a, b) = (operands.sources[0].lane(lane), operands.sources[1].lane(lane));
        if predicate(op, a, b) {
            mask |= 1 << lane;
        }
    }
    let kept = operands.vcc & !operands.exec;
    out.vcc = kept | mask;
    if matches!(op.info().dest, Dest::Exec) {
        out.exec = operands.exec & mask;
    }
}
