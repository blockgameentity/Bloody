//! The packed 16-bit forms and the `f16` value rules under them: subnormals,
//! the canonical NaN, `+-0`, `Inf`, a 16-bit shift count, and the `op_sel`
//! lane selectors.
//!
//! Every expected value below is the ISA's, written as bits: a half is
//! compared as a `u16`, so `-0.0` and `+0.0` are different answers and a NaN
//! payload is visible.

use crate::half::{self, DenormMode, Mode, QUIET_NAN};
use crate::op::Op;
use crate::run::{Operands, Source, run_wave};

/// The value of an exactly representable constant, as half bits, so the tables
/// below read as the manual rather than as hex.
fn f(v: f32) -> u16 {
    // The constants used here are all exactly representable, and each is
    // asserted against the converter in `the_conversion_rounds_to_nearest`.
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7f_ffff;
    if bits & 0x7fff_ffff == 0 {
        return sign;
    }
    if exp > 15 {
        return sign | 0x7c00;
    }
    sign | (((exp + 15) as u16) << 10) | (mant >> 13) as u16
}

/// `+0.0`, `-0.0`, `1.0`, `1.5`, `Inf`, the largest finite half, the smallest
/// normal, and two subnormals.
const ZERO: u16 = 0x0000;
const NZERO: u16 = 0x8000;
const ONE: u16 = 0x3c00;
const ONE_HALF: u16 = 0x3800;
const INF: u16 = 0x7c00;
const MAX: u16 = 0x7bff;
const MIN_NORMAL: u16 = 0x0400;
const MIN_SUBNORMAL: u16 = 0x0001;
const TWO_SUBNORMALS: u16 = 0x0002;

/// The default mode: `f16` subnormals computed exactly, the hardware's NaN.
const M: Mode = Mode {
    denorm: DenormMode::Dependent,
    canonical_nan: true,
    clamp: false,
};

/// Run a packed op at lane 0 over uniform sources, and answer the dword. The
/// sources are `u32` dwords (an integer pair) or `u16` halves (a `f16` one),
/// as the instruction reads them.
fn pk(op: Op, a: impl Into<u32>, b: impl Into<u32>) -> u32 {
    packet(op, &[Source::of(a.into()), Source::of(b.into())])
}

fn pk3(op: Op, a: impl Into<u32>, b: impl Into<u32>, c: impl Into<u32>) -> u32 {
    packet(
        op,
        &[
            Source::of(a.into()),
            Source::of(b.into()),
            Source::of(c.into()),
        ],
    )
}

/// Run a packed op at lane 0 and answer the dword, with the half selectors an
/// assembler emits for a `v_pk_*`: the high lane reads the high halves.
fn packet(op: Op, sources: &[Source]) -> u32 {
    run_wave(
        op,
        &Operands::with(sources).exec(1).half_select(0, 0b111),
        32,
    )
    .vector[0]
}

fn low(word: u32) -> u16 {
    half::low(word)
}

fn high(word: u32) -> u16 {
    half::high(word)
}

// --- the conversion, which every table below is written against -------------

#[test]
fn the_conversion_rounds_to_nearest() {
    // A constant used by the tables round-trips.
    assert_eq!(f(1.0), ONE);
    assert_eq!(f(-0.0), NZERO);
    assert_eq!(f(f32::INFINITY), INF);
    assert_eq!(f(65504.0), MAX);
    // Ties to even: at exponent 0 the half grid's step is 2^-10, so 1.0 +
    // 2^-11 (0x3f80_1000) is exactly between two halves and the even one
    // (1.0) wins. One bit more rounds up, and so does 1.0 + 3*2^-11, which
    // sits on the tie between the odd 1 + 2^-10 and the even 1 + 2^-9.
    assert_eq!(half::to_f16_bits(f32::from_bits(0x3f80_1000), true), ONE);
    assert_eq!(
        half::to_f16_bits(f32::from_bits(0x3f80_1001), true),
        ONE + 1
    );
    assert_eq!(
        half::to_f16_bits(f32::from_bits(0x3f80_0c00), true),
        ONE,
        "below the tie"
    );
    assert_eq!(
        half::to_f16_bits(f32::from_bits(0x3f80_3000), true),
        ONE + 2,
        "a tie, up to even"
    );
    // Just past the largest half is an infinity, not a wrap.
    assert_eq!(half::to_f16_bits(65536.0, true), INF);
    assert_eq!(half::to_f16_bits(-65536.0, true), 0x8000 | INF);
    // The subnormal grid: 2^-25 is half of the smallest subnormal and ties to
    // even, which is zero; 1.5 subnormals ties to even, which is two.
    assert_eq!(half::to_f16_bits(f32::from_bits(0x3300_0000), true), 0);
    assert_eq!(
        half::to_f16_bits(f32::from_bits(0x33c0_0000), true),
        TWO_SUBNORMALS
    );
    assert_eq!(half::to_f16_bits(2.0f32.powi(-24), true), MIN_SUBNORMAL);
    assert_eq!(half::to_f32(MIN_SUBNORMAL), 2.0f32.powi(-24));
    assert_eq!(half::to_f32(MIN_NORMAL), 2.0f32.powi(-14));
    // An f32 subnormal is far under the grid: a zero, with the sign kept.
    assert_eq!(half::to_f16_bits(f32::from_bits(1), true), 0);
    assert_eq!(half::to_f16_bits(f32::from_bits(0x8000_0001), true), NZERO);
}

// --- add/sub/mul/fma over the interesting halves --------------------------

#[test]
fn half_arithmetic_over_the_edge_values() {
    // +-0: a sum of the two zeroes keeps the sign of -0.0 + -0.0 only.
    assert_eq!(low(pk(Op::VPkAddF16, ZERO, NZERO)), ZERO);
    assert_eq!(low(pk(Op::VPkAddF16, NZERO, NZERO)), NZERO, "-0 + -0 is -0");
    assert_eq!(
        low(pk(Op::VPkMulF16, 0x8000 | ONE, ZERO)),
        NZERO,
        "-1 * +0 is -0"
    );
    // Inf and NaN.
    assert_eq!(low(pk(Op::VPkAddF16, INF, INF)), INF);
    assert_eq!(
        low(pk(Op::VPkAddF16, 0x8000 | INF, INF)),
        QUIET_NAN,
        "inf - inf"
    );
    assert_eq!(low(pk(Op::VPkMulF16, INF, ZERO)), QUIET_NAN, "inf * 0");
    assert_eq!(low(pk(Op::VPkMulF16, INF, 0x8000 | ONE)), 0x8000 | INF);
    // A sum that overflows the largest half is an infinity, either way.
    assert_eq!(low(pk(Op::VPkAddF16, MAX, MAX)), INF);
    assert_eq!(
        low(pk(Op::VPkAddF16, 0x8000 | MAX, 0x8000 | MAX)),
        0x8000 | INF
    );
    // ... and one that cancels is a zero, not an infinity.
    assert_eq!(low(pk(Op::VPkAddF16, 0x8000 | MAX, MAX)), ZERO);
    // Rounding on a sum: 1.0 + 2^-11 is a tie and rounds to even (1.0).
    let tiny = f(2.0f32.powi(-11));
    assert_eq!(low(pk(Op::VPkAddF16, ONE, tiny)), ONE);
    assert_eq!(low(pk(Op::VPkAddF16, ONE, tiny + 1)), ONE + 1);
}

#[test]
fn half_fma_rounds_once_and_mul_then_add_twice() {
    // a = 1 + 2^-10, so a * a is 1 + 2^-9 + 2^-20. The product is not a half:
    // it rounds to 1 + 2^-9, losing the 2^-20. Subtracting 1 + 2^-9 then
    // answers 2^-20 fused and zero unfused, which is the whole difference
    // between the two roundings.
    let a = ONE + 1;
    let negated = 0x8000 | (ONE + 2);
    let fused = low(pk3(Op::VPkFmaF16, a, a, negated));
    let split = low(pk(Op::VPkAddF16, low(pk(Op::VPkMulF16, a, a)), negated));
    assert_eq!(fused, 0x0010, "2^-20 survived the fused rounding");
    assert_eq!(split, ZERO, "the product rounded it away");
    // Where the product is exact anyway the two agree.
    assert_eq!(
        pk3(Op::VPkFmaF16, ONE, f(3.0), f(2.0)),
        pk(Op::VPkAddF16, low(pk(Op::VPkMulF16, ONE, f(3.0))), f(2.0))
    );
    // A NaN through any source.
    for (a, b, c) in [
        (QUIET_NAN, ONE, ONE),
        (ONE, QUIET_NAN, ONE),
        (ONE, ONE, QUIET_NAN),
    ] {
        assert_eq!(low(pk3(Op::VPkFmaF16, a, b, c)), QUIET_NAN);
    }
}

// --- subnormals and the denormal mode -------------------------------------

#[test]
fn half_subnormals_are_exact_until_the_mode_flushes_them() {
    // Mode 0 computes a subnormal sum exactly.
    assert_eq!(
        low(pk(Op::VPkAddF16, MIN_SUBNORMAL, MIN_SUBNORMAL)),
        TWO_SUBNORMALS
    );
    assert_eq!(low(pk(Op::VPkMulF16, MIN_SUBNORMAL, ONE)), MIN_SUBNORMAL);
    assert_eq!(
        low(pk(Op::VPkMulF16, MIN_NORMAL, f(0.5))),
        MIN_NORMAL >> 1,
        "a subnormal result"
    );
    // Mode 1 flushes both the input and the result to a signed zero.
    let flush = Mode {
        denorm: DenormMode::Flush,
        ..M
    };
    assert_eq!(half::add(MIN_SUBNORMAL, MIN_SUBNORMAL, flush), ZERO);
    assert_eq!(
        half::mul(0x8000 | MIN_SUBNORMAL, ONE, flush),
        NZERO,
        "the sign survives"
    );
    assert_eq!(
        half::mul(MIN_NORMAL, f(0.5), flush),
        ZERO,
        "a subnormal result flushes"
    );
    // Mode 2 is the same for the halves.
    let zero = Mode {
        denorm: DenormMode::Zero,
        ..M
    };
    assert_eq!(half::add(MIN_SUBNORMAL, MIN_SUBNORMAL, zero), ZERO);
    // Through the instruction, with the operand carrying the mode.
    let out = run_wave(
        Op::VPkAddF16,
        &Operands::with(&[
            Source::of(u32::from(MIN_SUBNORMAL)),
            Source::of(u32::from(MIN_SUBNORMAL)),
        ])
        .exec(1)
        .float_mode(DenormMode::Flush, true),
        32,
    );
    assert_eq!(low(out.vector[0]), ZERO);
    // The smallest normal times 2^-10 is the smallest subnormal, and exact.
    assert_eq!(half::mul(MIN_NORMAL, f(2.0f32.powi(-10)), M), MIN_SUBNORMAL);
}

// --- min/max over NaN and the two zeroes ----------------------------------

#[test]
fn half_min_and_max_ignore_one_nan() {
    assert_eq!(low(pk(Op::VPkMinF16, QUIET_NAN, ONE)), ONE);
    assert_eq!(low(pk(Op::VPkMinF16, ONE, QUIET_NAN)), ONE);
    assert_eq!(low(pk(Op::VPkMaxF16, QUIET_NAN, ONE)), ONE);
    assert_eq!(low(pk(Op::VPkMaxF16, ONE, QUIET_NAN)), ONE);
    // Both NaN: a NaN survives.
    assert_eq!(low(pk(Op::VPkMinF16, QUIET_NAN, QUIET_NAN)), QUIET_NAN);
    // -0.0 is below +0.0 for min/max, and equal in arithmetic.
    assert_eq!(low(pk(Op::VPkMinF16, ZERO, NZERO)), NZERO);
    assert_eq!(low(pk(Op::VPkMinF16, NZERO, ZERO)), NZERO);
    assert_eq!(low(pk(Op::VPkMaxF16, ZERO, NZERO)), ZERO);
    assert_eq!(low(pk(Op::VPkMaxF16, NZERO, ZERO)), ZERO);
    // The canonical NaN of the hardware, asserted as bits.
    assert_eq!(QUIET_NAN, 0xfe00);
}

#[test]
fn half_nan_form_follows_the_mode() {
    // A NaN result is answered in one of two forms: the hardware's canonical
    // 0xfe00, or the `f32`'s own high half with its quiet bit set. The two
    // differ, which is the whole reason the flag exists — an emitter follows
    // one convention and the hardware the other.
    let quiet_nan = f32::from_bits(0x7f80_2000);
    assert_eq!(half::store(quiet_nan, M), QUIET_NAN);
    let propagate = Mode {
        canonical_nan: false,
        ..M
    };
    assert_eq!(
        half::store(quiet_nan, propagate),
        0x7f80,
        "the input's bits, quieted"
    );
    // An infinity is not a NaN, in either mode.
    assert_eq!(half::store(f32::INFINITY, propagate), INF);
    assert_eq!(half::store(f32::INFINITY, M), INF);
}

// --- 16-bit integer forms: wrap and shift count ---------------------------

#[test]
fn packed_integer_arithmetic_wraps_at_sixteen_bits() {
    // {1, 2} + {0xffff, 0xffff}: the low lane wraps to 0, the high to 1.
    let a = half::pack(1, 2);
    let b = half::pack(0xffff, 0xffff);
    assert_eq!(pk(Op::VPkAddU16, a, b), half::pack(0, 1));
    assert_eq!(pk(Op::VPkAddI16, a, b), half::pack(0, 1));
    assert_eq!(
        pk(Op::VPkSubU16, half::pack(0, 0), half::pack(1, 1)),
        half::pack(0xffff, 0xffff)
    );
    // Unsigned 0xffff is -1 signed, so min/max disagree on the same words.
    let (x, y) = (half::pack(0xffff, 0x8000), half::pack(0, 0x7fff));
    assert_eq!(pk(Op::VPkMinU16, x, y), half::pack(0, 0x7fff));
    assert_eq!(pk(Op::VPkMaxU16, x, y), half::pack(0xffff, 0x8000));
    assert_eq!(pk(Op::VPkMinI16, x, y), half::pack(0xffff, 0x8000));
    assert_eq!(pk(Op::VPkMaxI16, x, y), half::pack(0, 0x7fff));
    // The product's low half, wrapping: 0xffff * 2 is 0x1_fffe -> 0xfffe.
    assert_eq!(
        pk(
            Op::VPkMulLoU16,
            half::pack(0xffff, 0x1000),
            half::pack(2, 0x10)
        ),
        half::pack(0xfffe, 0)
    );
    // mad: the product wraps before the addend is added.
    assert_eq!(
        pk3(
            Op::VPkMadU16,
            half::pack(0xffff, 1),
            half::pack(2, 1),
            half::pack(1, 1)
        ),
        half::pack(0xffff, 2)
    );
}

#[test]
fn packed_shift_counts_mask_to_four_bits() {
    // RDNA2 VOP3P 16-bit shifts mask the per-lane count to `S0[3:0]` (& 15).
    for count in [16u16, 17, 31, 0xffff] {
        let shift = count & 15;
        let c = half::pack(count, count);
        assert_eq!(
            pk(Op::VPkLshlrevB16, c, half::pack(0xffff, 0x1234)),
            half::pack(0xffffu16 << shift, 0x1234u16 << shift),
            "shl {count}"
        );
        assert_eq!(
            pk(Op::VPkLshrrevB16, c, half::pack(0xffff, 0x1234)),
            half::pack(0xffffu16 >> shift, 0x1234u16 >> shift),
            "lshr {count}"
        );
        assert_eq!(
            pk(Op::VPkAshrrevI16, c, half::pack(0x8000, 0x7fff)),
            half::pack(
                ((0x8000u16 as i16) >> shift) as u16,
                ((0x7fffu16 as i16) >> shift) as u16,
            ),
            "ashr {count}"
        );
    }
    // 15 is the last real one.
    assert_eq!(
        pk(
            Op::VPkLshrrevB16,
            half::pack(15, 15),
            half::pack(0x8000, 0x8000)
        ),
        half::pack(1, 1)
    );
    assert_eq!(
        pk(Op::VPkLshlrevB16, half::pack(15, 15), half::pack(1, 1)),
        half::pack(0x8000, 0x8000)
    );
    assert_eq!(
        pk(
            Op::VPkAshrrevI16,
            half::pack(1, 1),
            half::pack(0x8001, 0x7fff)
        ),
        half::pack(0xc000, 0x3fff)
    );
    // A shift of 0 is the value itself, high bits and all.
    assert_eq!(
        pk(
            Op::VPkLshrrevB16,
            half::pack(0, 0),
            half::pack(0x8001, 0x1234)
        ),
        half::pack(0x8001, 0x1234)
    );
}

// --- op_sel: which half of a source each lane reads ------------------------

#[test]
fn op_sel_picks_the_source_half_per_lane() {
    let a = half::pack(3, 5);
    let b = half::pack(4, 6);
    let add = |op_sel: u8, op_sel_hi: u8| {
        run_wave(
            Op::VPkAddU16,
            &Operands::with(&[Source::of(a), Source::of(b)])
                .exec(1)
                .half_select(op_sel, op_sel_hi),
            32,
        )
        .vector[0]
    };
    // The hardware's reset state: both lanes read the low halves, so the two
    // lanes of a packed pair are the same sum.
    assert_eq!(add(0, 0), half::pack(7, 7));
    // An assembler's `v_pk_*`: the high lane reads the high halves.
    assert_eq!(add(0, 0b111), half::pack(7, 11));
    // op_sel 0b10: source 1's low lane reads its *high* half (6, not 4).
    assert_eq!(add(0b10, 0b111), half::pack(9, 11));
    // op_sel_hi 0b001: only source 1's high lane reads a low half (4, not 6).
    assert_eq!(add(0, 0b001), half::pack(7, 9));
    assert_eq!(add(0b10, 0b001), half::pack(9, 9));
    // op_sel applies to the low lane alone, op_sel_hi to the high one: source
    // 0's high half (5) in the low lane, both sources' high halves in the high.
    assert_eq!(add(0b01, 0b111), half::pack(9, 11));
}

// --- the wave-level entry point -------------------------------------------

#[test]
fn a_packed_op_runs_per_lane_under_exec() {
    let a = Source {
        scalar: 0,
        lanes: [half::pack(1, 1); 64],
        high: [0; 64],
    };
    let b = Source::of(half::pack(2, 3));
    let operands = Operands::with(&[a, b]).exec(0b1010).half_select(0, 0b111);
    let out = run_wave(Op::VPkAddU16, &operands, 32);
    assert_eq!(out.vector[1], half::pack(3, 4));
    assert_eq!(out.vector[3], half::pack(3, 4));
    assert_eq!(out.vector[0], half::pack(1, 1), "lane 0 does not execute");
    assert_eq!(out.vector[2], half::pack(1, 1));
}

// --- the 16-bit constant helper the tables are written with ----------------

#[test]
fn the_table_constants_are_the_halves_they_name() {
    for (bits, value) in [
        (ZERO, 0.0f32),
        (NZERO, -0.0),
        (ONE, 1.0),
        (ONE_HALF, 0.5),
        (INF, f32::INFINITY),
        (MAX, 65504.0),
        (0x8000 | MAX, -65504.0),
        (MIN_NORMAL, 2.0f32.powi(-14)),
        (MIN_SUBNORMAL, 2.0f32.powi(-24)),
        (TWO_SUBNORMALS, 2.0f32.powi(-23)),
        (0xfe00u16, f32::from_bits(0xffc0_0000)),
    ] {
        assert_eq!(half::to_f16_bits(value, true), bits, "{value}");
        assert_eq!(half::to_f32(bits).to_bits(), value.to_bits(), "{bits:#06x}");
    }
    assert_eq!(
        half::pack(0x1234, 0x5678),
        0x5678_1234,
        "the low lane first"
    );
    assert_eq!(low(0x5678_1234), 0x1234);
    assert_eq!(high(0x5678_1234), 0x5678);
}
