//! The packed 16-bit forms (VOP3P `v_pk_*`): one instruction over the two
//! 16-bit lanes of a dword.
//!
//! The destination's low half is the operation on the low lane and its high
//! half the same on the high lane. Which half of a *source* each lane reads is
//! the instruction's `op_sel`/`op_sel_hi` bit for that source
//! ([`Operands::from_high`]). Both default to zero, which means **the low half
//! for both lanes** — the hardware's rule, not a packed pair's intuition — so
//! the assembled form of a `v_pk_*` sets `op_sel_hi` to `0b111` to read the
//! high halves in the high lane. [`Operands::half_select`] is where a harness
//! says which it wants.
//!
//! All of these are 16 bits wide. A shift count of 16 or more zeroes the
//! result (`v_pk_lshlrev_b16`, `v_pk_lshrrev_b16`) or fills it from the sign
//! bit (`v_pk_ashrrev_i16`), and the arithmetic wraps at 16 bits — the same
//! rule [`crate::bits`] applies at 32, one width down. An `i16` operation is
//! the same bits as its `u16` counterpart (two's complement addition, a
//! product's low half), so those pairs share an arm.

use crate::bits::{ashr32, lshr32};
use crate::half::{self, Mode};
use crate::op::Op;
use crate::run::{Field, Operands, Outputs};

/// `v_pk_mad_*16`: `a * b + c` at 16 bits, the product wrapping before the
/// sum is added.
fn mad16(a: u16, b: u16, c: u16) -> u16 {
    ((u32::from(a) * u32::from(b)) as u16).wrapping_add(c)
}

/// `a >> b` of a 16-bit field, zero when `b >= 16`.
fn lshr16(a: u16, b: u32) -> u16 {
    lshr32(u32::from(a), b) as u16
}

/// `a >> b` of a 16-bit signed field, the sign filling when `b >= 16`.
fn ashr16(a: u16, b: u32) -> u16 {
    ashr32(i32::from(a as i16), b) as u16
}

/// Every opcode [`eval`] answers: the VOP3P `v_pk_*` forms this crate
/// implements. [`crate::alu::eval`] routes these here rather than through the
/// per-word vector path, because each one reads two 16-bit lanes of every
/// source.
pub(crate) const OPS: &[Op] = &[
    Op::VPkMadI16,
    Op::VPkMulLoU16,
    Op::VPkAddI16,
    Op::VPkSubI16,
    Op::VPkLshlrevB16,
    Op::VPkLshrrevB16,
    Op::VPkAshrrevI16,
    Op::VPkMaxI16,
    Op::VPkMinI16,
    Op::VPkMadU16,
    Op::VPkAddU16,
    Op::VPkSubU16,
    Op::VPkMaxU16,
    Op::VPkMinU16,
    Op::VPkFmaF16,
    Op::VPkAddF16,
    Op::VPkMulF16,
    Op::VPkMinF16,
    Op::VPkMaxF16,
];

/// Evaluate one packed instruction at the field's lane, writing the dword to
/// `out`.
pub(super) fn eval(op: Op, operands: &Operands, field: Field, out: &mut Outputs) {
    use Op::*;
    let lane = field.lane;
    // Source `i`'s half for the destination's low (`high = false`) or high
    // lane.
    let read = |i: usize, high: bool| -> u16 {
        let word = operands.sources[i].lane(lane);
        let upper = operands.from_high(i, high);
        if upper { (word >> 16) as u16 } else { word as u16 }
    };
    let mode: Mode = operands.half_mode();
    // The answer for one of the two lanes, over sources 0..count.
    let one = |high: bool| -> u32 {
        match op {
            VPkAddI16 | VPkAddU16 => {
                read(0, high).wrapping_add(read(1, high)) as u32
            }
            VPkSubI16 | VPkSubU16 => {
                read(0, high).wrapping_sub(read(1, high)) as u32
            }
            VPkMadI16 | VPkMadU16 => {
                mad16(read(0, high), read(1, high), read(2, high)) as u32
            }
            // The low 16 bits of the product, signed or unsigned.
            VPkMulLoU16 => read(0, high).wrapping_mul(read(1, high)) as u32,
            // The `*rev` shifts take the count in the first source.
            VPkLshlrevB16 => {
                let (shift, value) = (read(0, high), read(1, high));
                if u32::from(shift) >= 16 { 0 } else { u32::from(value) << shift }
            }
            VPkLshrrevB16 => {
                lshr16(read(1, high), read(0, high).into()).into()
            }
            VPkAshrrevI16 => ashr16(read(1, high), read(0, high).into()).into(),
            VPkMaxI16 => (read(0, high) as i16).max(read(1, high) as i16) as u16 as u32,
            VPkMinI16 => (read(0, high) as i16).min(read(1, high) as i16) as u16 as u32,
            VPkMaxU16 => read(0, high).max(read(1, high)).into(),
            VPkMinU16 => read(0, high).min(read(1, high)).into(),

            // The halves, over the same IEEE binary16 rules as the `f32` ops.
            VPkAddF16 => half::add(read(0, high), read(1, high), mode).into(),
            VPkMulF16 => half::mul(read(0, high), read(1, high), mode).into(),
            VPkFmaF16 => half::fma(read(0, high), read(1, high), read(2, high), mode).into(),
            VPkMinF16 => half::min(read(0, high), read(1, high), mode).into(),
            VPkMaxF16 => half::max(read(0, high), read(1, high), mode).into(),
            _ => unreachable!("{} is not a packed 16-bit instruction", op.name()),
        }
    };
    out.vector[lane] = half::pack(one(false) as u16, one(true) as u16);
}
