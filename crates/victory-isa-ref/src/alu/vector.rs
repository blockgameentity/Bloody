//! Vector instructions: VOP1, VOP2, VOP3 and VOPC, one lane at a time.
//!
//! `run_one` is called once per field position, so each of these is the manual's
//! per-lane definition applied at `operands.field.lane`. The lane mask is
//! carried out of the instruction as `Outputs::vector` plus the wave's EXEC: a
//! lane outside EXEC is not executed and keeps its old value, which
//! [`Outputs::masked`] applies on the caller's side.

use crate::bits::{
    alignbit_b32, alignbyte_b32, ashr32, bfe_i32, bfe_u32, bfm_b32, lshr32, med_u32, perm_b32,
    reverse_bits32, shl32,
};
use crate::float::{clamp_01, frexp_exp, frexp_mant, ldexp, max_num, min_num, mul_legacy};
use crate::op::{Dest, Op};
use crate::reg::{Mask, WAVE_LANES};
use crate::run::{Field, Operands, Outputs};

/// Evaluate one vector instruction at the field's lane.
pub(super) fn eval(op: Op, operands: &Operands, field: Field, out: &mut Outputs) {
    use Op::*;
    let lane = field.lane;
    let (a, b, c) = (operands.word(0), operands.word(1), operands.word(2));
    // The `f32` denormal mode: a flushing one reads every denormal float source
    // as the zero of its sign (`v_ldexp_f32`'s second source is an integer).
    let (a, b, c) = if operands.flushes_f32_inputs() && reads_f32(op) {
        (flush_bits(a), if op == VLdexpF32 { b } else { flush_bits(b) }, flush_bits(c))
    } else {
        (a, b, c)
    };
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
        // The carry-in forms fold VCC's lane bit in: the sum is over both
        // halves, and the carry out is set when *either* add carried. That is
        // the case a plain `(a + b + carry) > a` test gets wrong, because it
        // asks whether the second add carried on its own.
        VAddcU32 => {
            let (partial, c1) = a.overflowing_add(b);
            let (sum, c2) = partial.overflowing_add(u32::from(operands.vcc_bit()));
            (sum, Some(c1 || c2))
        }
        VSubbU32 => {
            let (partial, b1) = a.overflowing_sub(b);
            let (diff, b2) = partial.overflowing_sub(u32::from(operands.vcc_bit()));
            (diff, Some(b1 || b2))
        }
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
        // `v_cndmask_b32 vdst, src0, src1, vcc`: src1 when VCC's lane bit is
        // set, src0 when it is clear (AMD RDNA2 ISA: `D.u = VCC[i] ? S1.u : S0.u`).
        VCndmaskB32 => (if operands.vcc_bit() { b } else { a }, None),
        // `v_mbcnt_lo_u32_b32` counts the set bits of `a` (lanes 0..31) below
        // this lane and adds `b`; `v_mbcnt_hi_u32_b32` does the same for `a`
        // placed at lanes 32..63 (`(a as u64) << 32`).
        VMbcntLoU32B32 => (mbcnt(u64::from(a), lane).wrapping_add(b), None),
        VMbcntHiU32B32 => (mbcnt(u64::from(a) << 32, lane).wrapping_add(b), None),

        VAdd3U32 => (a.wrapping_add(b).wrapping_add(c), None),
        // `v_lshl_add_u32` is `(S0 << S1[4:0]) + S2` -- the *first* source is
        // the value. There is no `rev` in the name, and the reversed reading
        // is what `v_lshlrev_b32` is for; this had `(S1 << S0) + S2`.
        VLshlAddU32 => (shl32(a, b).wrapping_add(c), None),
        VPermlanex16B32 => (operands.sources[0].lane(crate::lane::permlanex16(b, c, lane)), None),
        VAddLshlU32 => (shl32(a.wrapping_add(b), c), None),
        VXadU32 => ((a ^ b).wrapping_add(c), None),
        VLshlOrB32 => (shl32(a, b) | c, None),
        VAndOrB32 => ((a & b) | c, None),
        VOr3B32 => (a | b | c, None),
        VBfeU32 => (bfe_u32(a, b & 31, c & 31), None),
        VBfeI32 => (bfe_i32(a, b & 31, c & 31), None),
        VBfmB32 => (bfm_b32(a, b), None),
        // `v_bfi_b32` is `D = (S0 & S1) | (~S0 & S2)`: **S0 is the mask**, S1
        // the bits inserted where it is set, S2 the bits kept where it is
        // clear.
        VBfiB32 => ((a & b) | (!a & c), None),
        VAlignbitB32 => (alignbit_b32(a, b, c), None),
        VAlignbyteB32 => (alignbyte_b32(a, b, c), None),
        VPermB32 => (perm_b32(a, b, c), None),
        VMin3I32 => (sa.min(sb).min(sc) as u32, None),
        VMin3U32 => (a.min(b).min(c), None),
        VMax3I32 => (sa.max(sb).max(sc) as u32, None),
        VMax3U32 => (a.max(b).max(c), None),
        VMed3I32 => (sa.max(sb).min(sa.min(sb).max(sc)) as u32, None),
        VMed3U32 => (med_u32(a, b, c), None),

        // --- float ----------------------------------------------------------
        // Exact IEEE-754: `+`, `-` and `*` round once to nearest-even, which is
        // what the manual says these do, and `mul_add` is `v_fma_f32`'s single
        // rounding. Min/max are *not* Rust's builtins — see [`crate::float`] —
        // and the legacy multiply flushes denormals where `v_mul_f32` does not.
        VAddF32 => (
            finish(operands, f32::from_bits(a) + f32::from_bits(b)),
            None,
        ),
        VSubF32 => (
            finish(operands, f32::from_bits(a) - f32::from_bits(b)),
            None,
        ),
        VMulF32 => (
            finish(operands, f32::from_bits(a) * f32::from_bits(b)),
            None,
        ),
        VMulLegacyF32 => (
            finish(operands, mul_legacy(f32::from_bits(a), f32::from_bits(b))),
            None,
        ),
        // `minNum`/`maxNum`: a NaN is ignored unless both are, and -0.0 sorts
        // below +0.0.
        VMinF32 => (
            finish(operands, min_num(f32::from_bits(a), f32::from_bits(b))),
            None,
        ),
        VMaxF32 => (
            finish(operands, max_num(f32::from_bits(a), f32::from_bits(b))),
            None,
        ),
        // `v_fma_f32` multiplies and adds with one rounding; `v_mad_f32` rounds
        // the product before adding. They differ only where the fused one is
        // not already exact, which is the whole reason both exist.
        VFmaF32 => {
            let (x, y, z) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
            (finish(operands, x.mul_add(y, z)), None)
        }
        VMadF32 => {
            let (x, y, z) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
            (finish(operands, x * y + z), None)
        }
        // `frexp`'s two halves, and the scaling that undoes them. The mantissa
        // keeps the sign and is in `[0.5, 1)`; the exponent is a signed count
        // in the low half of the destination word.
        VFrexpMantF32 => (finish(operands, frexp_mant(f32::from_bits(a))), None),
        VFrexpExpI32F32 => (frexp_exp(f32::from_bits(a)) as u32, None),
        // `v_ldexp_f32 vdst, src0, src1`: `S0 * 2^S1` (value is S0, exponent is S1).
        VLdexpF32 => (finish(operands, ldexp(f32::from_bits(a), b as i32)), None),
        // `min3`/`max3`/`med3`: the same `minNum`/`maxNum` as the two-input
        // forms, so a NaN is dropped where it would have been kept.
        VMin3F32 => {
            let (x, y, z) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
            (finish(operands, min_num(min_num(x, y), z)), None)
        }
        VMax3F32 => {
            let (x, y, z) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
            (finish(operands, max_num(max_num(x, y), z)), None)
        }
        VMed3F32 => {
            let (x, y, z) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
            // A NaN anywhere makes it `v_min3_f32` (ISA manual, V_MED3_F32; LLVM's `fmed3` fold).
            let med = if x.is_nan() || y.is_nan() || z.is_nan() {
                min_num(min_num(x, y), z)
            } else {
                max_num(min_num(x, y), min_num(max_num(x, y), z))
            };
            (finish(operands, med), None)
        }

        // Conversions and one-input float ops. Integer-to-float rounds to
        // nearest even; float-to-integer saturates and maps NaN to zero.
        VSubrevF32 => (finish(operands, f32::from_bits(b) - f32::from_bits(a)), None),
        // The 24-bit multiplies read the low 24 bits of each source (signed
        // forms sign-extend bit 23); the product is 32 bits (`_hi` is separate).
        VMulU32U24 => ((a & 0xff_ffff).wrapping_mul(b & 0xff_ffff), None),
        VMadU32U24 => ((a & 0xff_ffff).wrapping_mul(b & 0xff_ffff).wrapping_add(c), None),
        VMulI32I24 => (i24(a).wrapping_mul(i24(b)) as u32, None),
        VMadI32I24 => (i24(a).wrapping_mul(i24(b)).wrapping_add(sc) as u32, None),
        VCvtF32U32 => (finish(operands, a as f32), None),
        VCvtF32I32 => (finish(operands, sa as f32), None),
        VCvtU32F32 => (f32::from_bits(a) as u32, None),
        VCvtI32F32 => (f32::from_bits(a) as i32 as u32, None),
        // RDNA2 ISA: `D.i = (int)floor(S0.f)` and `D.i = (int)floor(S0.f + 0.5)` (round half up, not to
        // even; the sum is exact in f64), saturating, NaN -> 0 like the plain conversion.
        VCvtFlrI32F32 => (f32::from_bits(a).floor() as i32 as u32, None),
        VCvtRpiI32F32 => ((f64::from(f32::from_bits(a)) + 0.5).floor() as i32 as u32, None),
        VCvtPkU8F32 => {
            // Only A is float. Denormals round to zero even with flushing disabled.
            let mut bytes = c.to_le_bytes();
            bytes[(b & 3) as usize] = f32::from_bits(a).round_ties_even() as u8;
            (u32::from_le_bytes(bytes), None)
        }
        VCvtF32Ubyte0 => (finish(operands, (a & 0xff) as f32), None),
        VCvtF32Ubyte1 => (finish(operands, (a >> 8 & 0xff) as f32), None),
        VCvtF32Ubyte2 => (finish(operands, (a >> 16 & 0xff) as f32), None),
        VCvtF32Ubyte3 => (finish(operands, (a >> 24) as f32), None),
        VTruncF32 => (finish(operands, f32::from_bits(a).trunc()), None),
        VFloorF32 => (finish(operands, f32::from_bits(a).floor()), None),
        VCeilF32 => (finish(operands, f32::from_bits(a).ceil()), None),
        VRndneF32 => (finish(operands, f32::from_bits(a).round_ties_even()), None),
        VFractF32 => {
            let x = f32::from_bits(a);
            (finish(operands, x - x.floor()), None)
        }
        VRcpF32 | VRcpIflagF32 => (finish(operands, (1.0 / f64::from(f32::from_bits(a))) as f32), None),
        VRsqF32 => (finish(operands, (1.0 / f64::from(f32::from_bits(a)).sqrt()) as f32), None),
        VSqrtF32 => (finish(operands, f64::from(f32::from_bits(a)).sqrt() as f32), None),
        VExpF32 => (finish(operands, f64::from(f32::from_bits(a)).exp2() as f32), None),
        VLogF32 => (finish(operands, f64::from(f32::from_bits(a)).log2() as f32), None),
        // `v_sin_f32`/`v_cos_f32` take their input in revolutions.
        VSinF32 => (finish(operands, turns(f32::from_bits(a), 0)), None),
        VCosF32 => (finish(operands, turns(f32::from_bits(a), 1)), None),

        _ => unreachable!("{} is not a vector value instruction", op.name()),
    };

    out.vector[lane] = value;
    if let Some(vcc) = vcc {
        // A carry out lands in this lane's VCC bit only; every other lane keeps
        // what it had, so running each lane in turn leaves the whole wave's
        // carry mask in `out.vcc`.
        out.vcc = (operands.vcc & !(1u64 << lane)) | (u64::from(vcc) << lane);
    }
}

/// A float result on its way to a VGPR: the VOP3 clamp bit, then the bits.
///
/// The clamp is `min(1.0, max(0.0, x))` on the hardware's own min/max, so a
/// NaN result clamps to `0.0` rather than passing through.
fn finish(operands: &Operands, value: f32) -> u32 {
    let value = if operands.clamp() {
        clamp_01(value)
    } else {
        value
    };
    if operands.flushes_f32_results() { flush_bits(value.to_bits()) } else { value.to_bits() }
}

/// An `f32` denormal as the zero of its sign; any other word unchanged.
fn flush_bits(w: u32) -> u32 {
    if w & 0x7f80_0000 == 0 { w & 0x8000_0000 } else { w }
}

/// The vector instructions that read their sources as `f32` values, so a
/// flushing denormal mode applies to them. Moves, selects and bit operations
/// carry the bits and are not here, nor is the class compare (it reports a
/// denormal as one).
fn reads_f32(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        VAddF32
            | VSubF32
            | VSubrevF32
            | VMulF32
            | VMinF32
            | VMaxF32
            | VFmaF32
            | VMadF32
            | VFrexpMantF32
            | VFrexpExpI32F32
            | VLdexpF32
            | VMin3F32
            | VMax3F32
            | VMed3F32
            | VCvtU32F32
            | VCvtI32F32
            | VCvtFlrI32F32
            | VCvtRpiI32F32
            | VTruncF32
            | VFloorF32
            | VCeilF32
            | VRndneF32
            | VFractF32
            | VRcpF32
            | VRcpIflagF32
            | VRsqF32
            | VSqrtF32
            | VExpF32
            | VLogF32
            | VSinF32
            | VCosF32
    )
}

/// An `f32` compare other than the class test: its sources are flushed under a
/// flushing denormal mode.
fn compares_f32(op: Op) -> bool {
    let name = op.name();
    name.ends_with("_f32") && !name.contains("class")
}

/// The bits of `mask` below `lane`: the `v_mbcnt_*` count.
fn mbcnt(mask: u64, lane: usize) -> u32 {
    (mask & below(lane)).count_ones()
}

/// A mask of the lanes strictly below `lane`.
fn below(lane: usize) -> u64 {
    (1u64 << lane.min(63)) - 1
}

/// The manual's integer compare predicate, on one lane's pair of words.
fn predicate(op: Op, a: u32, b: u32) -> bool {
    use Op::*;
    let (sa, sb) = (a as i32, b as i32);
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    match op {
        VCmpFI32 | VCmpxFI32 | VCmpFU32 | VCmpxFU32 => false,
        VCmpTI32 | VCmpxTI32 | VCmpTU32 | VCmpxTU32 => true,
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
        // The `f32` rows. An IEEE compare is false for a NaN, so the ordered
        // rows are false and `o`/`u` are the ordered/unordered pair; the `n`
        // rows are the negation of their counterpart, which is why
        // `v_cmp_nge_f32` is true for a NaN and `v_cmp_ge_f32` is not. -0.0
        // and +0.0 compare equal, as IEEE says.
        VCmpFF32 | VCmpxFF32 => false,
        VCmpTF32 | VCmpxTF32 => true,
        VCmpLtF32 | VCmpxLtF32 => x < y,
        VCmpEqF32 | VCmpxEqF32 => x == y,
        VCmpLeF32 | VCmpxLeF32 => x <= y,
        VCmpGtF32 | VCmpxGtF32 => x > y,
        // `lg` is *less or greater* -- the ordered not-equal, false for a NaN --
        // which is why it is written out here and `neq` is a row of its own.
        VCmpLgF32 | VCmpxLgF32 => !unordered(x, y) && x != y,
        VCmpGeF32 | VCmpxGeF32 => x >= y,
        VCmpOF32 | VCmpxOF32 => !unordered(x, y),
        VCmpUF32 | VCmpxUF32 => unordered(x, y),
        VCmpNgeF32 | VCmpxNgeF32 => unordered(x, y) || x < y,
        VCmpNlgF32 | VCmpxNlgF32 => unordered(x, y) || x == y,
        VCmpNgtF32 | VCmpxNgtF32 => unordered(x, y) || x <= y,
        VCmpNleF32 | VCmpxNleF32 => unordered(x, y) || x > y,
        VCmpNeqF32 | VCmpxNeqF32 => unordered(x, y) || x != y,
        VCmpNltF32 | VCmpxNltF32 => unordered(x, y) || x >= y,
        // Bits of `b`: 0 signaling NaN, 1 quiet NaN, 2 -inf, 3 -normal, 4 -denormal,
        // 5 -0, 6 +0, 7 +denormal, 8 +normal, 9 +inf.
        VCmpClassF32 | VCmpxClassF32 => b >> float_class(a) & 1 != 0,
        _ => unreachable!("{} is not a compare", op.name()),
    }
}

/// The class number (0..=9) of an f32 as `v_cmp_class_f32` numbers them.
fn float_class(bits: u32) -> u32 {
    let x = f32::from_bits(bits);
    let neg = bits >> 31 != 0;
    if x.is_nan() {
        return if bits >> 22 & 1 == 0 { 0 } else { 1 };
    }
    match (x.classify(), neg) {
        (std::num::FpCategory::Infinite, true) => 2,
        (std::num::FpCategory::Normal, true) => 3,
        (std::num::FpCategory::Subnormal, true) => 4,
        (std::num::FpCategory::Zero, true) => 5,
        (std::num::FpCategory::Zero, false) => 6,
        (std::num::FpCategory::Subnormal, false) => 7,
        (std::num::FpCategory::Normal, false) => 8,
        _ => 9,
    }
}

/// Whether either operand is a NaN: the `u` row, and the prefix of every `n`.
///
/// The `n` rows are "not ordered and ..." rather than "not (...)", which is
/// the difference on a NaN -- so they are spelt with this and not by negating
/// the row above.
fn unordered(x: f32, y: f32) -> bool {
    x.is_nan() || y.is_nan()
}

/// The manual's predicate, on the 64-bit unsigned family: each source is a pair
/// of words that names one 64-bit value, so the comparison is on 64 bits and not
/// lexicographic on two 32-bit ones.
fn predicate_u64(op: Op, a: u64, b: u64) -> bool {
    use Op::*;
    match op {
        VCmpFU64 | VCmpxFU64 => false,
        VCmpTU64 | VCmpxTU64 => true,
        VCmpLtU64 | VCmpxLtU64 => a < b,
        VCmpEqU64 | VCmpxEqU64 => a == b,
        VCmpLeU64 | VCmpxLeU64 => a <= b,
        VCmpGtU64 | VCmpxGtU64 => a > b,
        VCmpLgU64 | VCmpxLgU64 => a != b,
        VCmpGeU64 | VCmpxGeU64 => a >= b,
        _ => unreachable!("{} is not a 64-bit compare", op.name()),
    }
}

/// Whether this compare's sources are 64-bit pairs.
fn wide(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        VCmpFU64
            | VCmpLtU64
            | VCmpEqU64
            | VCmpLeU64
            | VCmpGtU64
            | VCmpLgU64
            | VCmpGeU64
            | VCmpTU64
            | VCmpxFU64
            | VCmpxLtU64
            | VCmpxEqU64
            | VCmpxLeU64
            | VCmpxGtU64
            | VCmpxLgU64
            | VCmpxGeU64
            | VCmpxTU64
    )
}

/// A `v_cmp_*` writes VCC and a `v_cmpx_*` narrows EXEC, both over the whole
/// wave: a lane outside EXEC does not execute, so its VCC bit is left alone, and
/// a `v_cmpx_*` result is ANDed into the running EXEC.
fn compare(op: Op, operands: &Operands, out: &mut Outputs) {
    let mut mask: Mask = 0;
    let wide = wide(op);
    for lane in 0..WAVE_LANES {
        if !crate::mask::active(operands.exec, lane) {
            continue;
        }
        let hit = if wide {
            predicate_u64(op, operands.qword_at(0, lane), operands.qword_at(1, lane))
        } else {
            let (x, y) = (operands.sources[0].lane(lane), operands.sources[1].lane(lane));
            let (x, y) = if operands.flushes_f32_inputs() && compares_f32(op) {
                (flush_bits(x), flush_bits(y))
            } else {
                (x, y)
            };
            predicate(op, x, y)
        };
        if hit {
            mask |= 1 << lane;
        }
    }
    let kept = operands.vcc & !operands.exec;
    out.vcc = kept | mask;
    if matches!(op.info().dest, Dest::Exec) {
        out.exec = operands.exec & mask;
    }
}

/// Bits 23:0 of a word, sign-extended from bit 23.
fn i24(x: u32) -> i32 {
    ((x << 8) as i32) >> 8
}

/// The sine of `x` turns (`quarter` 0) or its cosine (1), exact at the quarter turns: `cos(0.25)` is 0, where the cosine
/// of a rounded `pi / 2` is 6e-17, and a program that divides by it or stores it has something else.
fn turns(x: f32, quarter: i64) -> f32 {
    if x == 0.0 && quarter == 0 {
        return x; // RDNA2 ISA, V_SIN_F32: sin(-0) is -0
    }
    let t = f64::from(x) - f64::from(x).round();
    let q = (t * 4.0).round();
    let (sin, cos) = ((t - q / 4.0) * std::f64::consts::TAU).sin_cos();
    let v = match (q as i64 + quarter).rem_euclid(4) {
        0 => sin,
        1 => cos,
        2 => -sin,
        _ => -cos,
    };
    (v + 0.0) as f32
}

#[test]
fn quarter_turns_are_exact() {
    let all = |q| [0.0, 0.25, 0.5, 0.75, 1.0, -0.25, 7.5].map(|x| turns(x, q));
    assert_eq!(all(0), [0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0]);
    assert_eq!(all(1), [1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0]);
    assert!(turns(-0.0, 0).is_sign_negative());
    assert!((turns(0.1, 0) - 0.587_785_24).abs() < 1e-6 && (turns(1.9, 1) - 0.809_017).abs() < 1e-6);
}
