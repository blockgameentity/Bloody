//! The edges of the forms added with the scalar and 64-bit halves of the set:
//! a carry in of 0 and of 1, a shift of exactly 64, `bfe` at width 0 and 32,
//! `mbcnt` under a full and a partial EXEC, and every compare predicate pinned
//! on the pairs a transposition would swap.

use crate::mask;
use crate::op::Op;
use crate::reg::{ALL_LANES, Lanes, WAVE_LANES};
use crate::run::{Operands, Source, run_one};

const INT_MIN: u32 = 0x8000_0000;
const INT_MAX: i32 = 0x7fff_ffff;

fn one(op: Op, sources: &[u32]) -> u32 {
    let srcs: Vec<Source> = sources.iter().map(|w| Source::of(*w)).collect();
    run_one(op, &Operands::with(&srcs)).scalar
}

fn lane(op: Op, sources: &[u32], field: usize) -> u32 {
    let srcs: Vec<Source> = sources.iter().map(|w| Source::of(*w)).collect();
    run_one(op, &Operands::with(&srcs).lane(field)).vector[field]
}

fn qword(op: Op, a: u64, b: u32) -> u64 {
    run_one(op, &Operands::with(&[Source::pair(a), Source::of(b)])).pair
}

fn scc(op: Op, a: u32, b: u32) -> bool {
    run_one(op, &Operands::with(&[a.into(), b.into()])).scc
}

// --- the scalar forms the vector ops already had ---------------------------

#[test]
fn scalar_forms_are_the_uniform_vector_ops() {
    let (a, b) = (0xdead_beefu32, 0x0f0f_0f0fu32);
    assert_eq!(one(Op::SAndB32, &[a, b]), lane(Op::VAndB32, &[a, b], 0));
    assert_eq!(one(Op::SOrB32, &[a, b]), lane(Op::VOrB32, &[a, b], 0));
    assert_eq!(one(Op::SXorB32, &[a, b]), lane(Op::VXorB32, &[a, b], 0));
    assert_eq!(one(Op::SMinU32, &[a, b]), b);
    assert_eq!(
        one(Op::SMinI32, &[a, b]),
        a,
        "0xdead_beef is negative as i32"
    );
    assert_eq!(one(Op::SNotB32, &[a]), !a);
    assert_eq!(one(Op::SBreveB32, &[1]), INT_MIN);
    assert_eq!(one(Op::SBreveB32, &[0x1234_5678]), 0x1e6a_2c48);
    // s_cselect_b32 reads SCC: set takes the first source (S0), clear the second (S1).
    let out = run_one(
        Op::SCselectB32,
        &Operands::with(&[7.into(), 9.into()]).scc(true),
    );
    assert_eq!(out.scalar, 7);
    let out = run_one(
        Op::SCselectB32,
        &Operands::with(&[7.into(), 9.into()]).scc(false),
    );
    assert_eq!(out.scalar, 9);
    // s_absdiff_i32 sets SCC when the result is not zero (RDNA2 ISA:
    // `SCC = (D != 0)`).
    assert_eq!(one(Op::SAbsdiffI32, &[5, 2]), 3);
    assert!(scc(Op::SAbsdiffI32, 5, 2));
    assert_eq!(one(Op::SAbsdiffI32, &[2, 5]), 3);
    assert!(scc(Op::SAbsdiffI32, 2, 5));
    assert_eq!(one(Op::SAbsdiffI32, &[7, 7]), 0);
    assert!(!scc(Op::SAbsdiffI32, 7, 7));
    // The difference of the two extremes is one bit wider than either: it
    // saturates at all ones instead of wrapping to 1.
    assert_eq!(
        one(Op::SAbsdiffI32, &[INT_MIN, INT_MAX as u32]),
        0xffff_ffff
    );
    assert!(
        scc(Op::SAbsdiffI32, INT_MIN, INT_MAX as u32),
        "the saturated difference is not zero"
    );
    assert!(
        scc(Op::SAbsdiffI32, INT_MAX as u32, INT_MIN),
        "in either order"
    );
    // s_pack_ll_b32_b16: the low half of each, the second above the first.
    assert_eq!(
        one(Op::SPackLlB32B16, &[0x1234_5678, 0xdead_beef]),
        0xbeef_5678
    );
    assert_eq!(one(Op::SPackLlB32B16, &[0xffff_ffff, 0]), 0x0000_ffff);
    // s_mul_hi_* is the high word of the 64-bit product.
    assert_eq!(one(Op::SMulHiU32, &[0xffff_ffff, 0xffff_ffff]), 0xffff_fffe);
    assert_eq!(one(Op::SMulHiI32, &[0xffff_ffff, 0xffff_ffff]), 0);
    assert_eq!(one(Op::SMulHiI32, &[INT_MIN, INT_MIN]), 0x4000_0000);
    // The scalar compares against an immediate compare one word against it.
    let out = run_one(Op::SCmpkGeI32, &Operands::with(&[2.into()]).literal(2));
    assert!(out.scc, "2 >= 2");
    let out = run_one(
        Op::SCmpkGtU32,
        &Operands::with(&[INT_MIN.into()]).literal(0),
    );
    assert!(out.scc, "unsigned, so INT_MIN is above zero");
    let out = run_one(
        Op::SCmpkLtI32,
        &Operands::with(&[INT_MIN.into()]).literal(0),
    );
    assert!(out.scc, "signed, so INT_MIN is below zero");
}

// --- carry in at 0 and at 1 ------------------------------------------------

#[test]
fn carry_in_at_zero_and_one() {
    let with = |a: u32, b: u32, scc: bool| {
        run_one(
            Op::SAddcU32,
            &Operands::with(&[a.into(), b.into()]).scc(scc),
        )
    };
    // 0xffff_ffff + 0 is the value itself; the carry in is what overflows it.
    assert_eq!(with(0xffff_ffff, 0, false).scalar, 0xffff_ffff);
    assert!(!with(0xffff_ffff, 0, false).scc);
    assert_eq!(with(0xffff_ffff, 0, true).scalar, 0);
    assert!(with(0xffff_ffff, 0, true).scc);
    // Both halves can carry, and the first one alone is enough.
    assert_eq!(with(0xffff_ffff, 1, false).scalar, 0);
    assert!(with(0xffff_ffff, 1, false).scc);
    assert_eq!(with(0xffff_fffe, 1, true).scalar, 0);
    assert!(with(0xffff_fffe, 1, true).scc);
    assert_eq!(with(0xffff_fffe, 1, false).scalar, 0xffff_ffff);
    assert!(!with(0xffff_fffe, 1, false).scc);

    let vaddc = |a: u32, b: u32, carry: bool| {
        let vcc = if carry { 1u64 << 3 } else { 0 };
        run_one(
            Op::VAddcU32,
            &Operands::with(&[a.into(), b.into()]).lane(3).vcc(vcc),
        )
    };
    let out = vaddc(0xffff_ffff, 0, false);
    assert_eq!(out.vector[3], 0xffff_ffff);
    assert_eq!(out.vcc >> 3 & 1, 0);
    let out = vaddc(0xffff_ffff, 0, true);
    assert_eq!(out.vector[3], 0);
    assert_eq!(out.vcc >> 3 & 1, 1);
    // Carry in 1 with a carry out of the first add: still one carry out.
    let out = vaddc(0xffff_fffe, 1, true);
    assert_eq!(out.vector[3], 0);
    assert_eq!(out.vcc >> 3 & 1, 1);
    // A carry out lands only in this lane: the other bits survive.
    let out = run_one(
        Op::VAddcU32,
        &Operands::with(&[0xffff_ffff.into(), 1.into()])
            .lane(3)
            .vcc(0xffff_ffff_ffff_ffff),
    );
    assert_eq!(out.vcc, ALL_LANES, "every other lane's carry is untouched");
    let out = run_one(
        Op::VAddcU32,
        &Operands::with(&[1.into(), 1.into()]).lane(3).vcc(ALL_LANES),
    );
    assert_eq!(out.vcc >> 3 & 1, 0, "no carry, so lane 3 clears");
    assert_eq!(out.vcc.count_ones(), 63);

    let vsubb = |a: u32, b: u32, borrow: bool| {
        let vcc = if borrow { 1u64 << 3 } else { 0 };
        run_one(
            Op::VSubbU32,
            &Operands::with(&[a.into(), b.into()]).lane(3).vcc(vcc),
        )
    };
    let out = vsubb(0, 0, false);
    assert_eq!(out.vector[3], 0);
    assert_eq!(out.vcc >> 3 & 1, 0);
    let out = vsubb(0, 0, true);
    assert_eq!(out.vector[3], 0xffff_ffff);
    assert_eq!(out.vcc >> 3 & 1, 1);
    let out = vsubb(5, 2, true);
    assert_eq!(out.vector[3], 2);
    assert_eq!(out.vcc >> 3 & 1, 0);
    let out = vsubb(0, 1, false);
    assert_eq!(out.vector[3], 0xffff_ffff);
    assert_eq!(out.vcc >> 3 & 1, 1);
}

// --- a shift of exactly 64, on the pair forms ------------------------------

#[test]
fn shift_of_exactly_sixty_four() {
    let value = 0x8000_0000_0000_0001u64;
    // RDNA2 64-bit scalar shifts mask the count to 6 bits (& 63): 64 == 0, 65 == 1.
    assert_eq!(qword(Op::SLshrB64, value, 64), value);
    assert_eq!(qword(Op::SLshlB64, value, 64), value);
    assert_eq!(qword(Op::SAshrI64, value, 64), value);
    assert_eq!(qword(Op::SLshrB64, value, 65), value >> 1);
    assert_eq!(qword(Op::SLshlB64, value, 65), value << 1);
    assert_eq!(qword(Op::SAshrI64, value, 65), ((value as i64) >> 1) as u64);
    assert_eq!(qword(Op::SLshrB64, u64::MAX, 63), 1);
    assert_eq!(qword(Op::SLshlB64, 1, 63), 1u64 << 63);
    assert_eq!(
        qword(Op::SAshrI64, 0xffff_ffff_0000_0000, 4),
        0xffff_ffff_f000_0000
    );
    // 32 is a whole word, not a masked zero.
    assert_eq!(qword(Op::SLshrB64, 0xffff_ffff_0000_0000, 32), 0xffff_ffff);
    assert_eq!(qword(Op::SLshlB64, 0xffff_ffff, 32), 0xffff_ffff_0000_0000);
}

#[test]
fn pair_moves_and_bitsets() {
    let out = run_one(
        Op::SMovB64,
        &Operands::with(&[Source::pair(0x1122_3344_5566_7788)]),
    );
    assert_eq!(out.pair, 0x1122_3344_5566_7788);
    assert_eq!(
        out.scalar, 0x5566_7788,
        "the low word is the first register"
    );
    assert_eq!(qword(Op::SBitset1B64, 0, 63), 1u64 << 63);
    assert_eq!(
        qword(Op::SBitset1B64, 0, 64),
        1,
        "the index is taken modulo 64"
    );
    assert_eq!(qword(Op::SBitset0B64, u64::MAX, 0), u64::MAX - 1);
    assert_eq!(qword(Op::SBitset0B64, u64::MAX, 63), u64::MAX >> 1);
}

// --- bfe at width 0 and width 32 -------------------------------------------

#[test]
fn bfe_width_zero_and_thirty_two() {
    // Width 0 extracts nothing, signed or unsigned, and does not shift by 32.
    for op in [Op::VBfeI32, Op::VBfeU32] {
        assert_eq!(lane(op, &[0xffff_ffff, 0, 0], 0), 0, "{} width 0", op.name());
        assert_eq!(
            lane(op, &[0xffff_ffff, 7, 0], 0),
            0,
            "{} width 0 at offset 7",
            op.name()
        );
        // `v_bfe_*` masks width to 5 bits, so width=32 is width=0.
        assert_eq!(lane(op, &[0xffff_ffff, 0, 32], 0), 0, "{} width 32", op.name());
    }
    for op in [Op::SBfeI32, Op::SBfeU32] {
        assert_eq!(one(op, &[0xffff_ffff, 0]), 0, "{} width 0", op.name());
    }
    // `s_bfe_*` has a 7-bit width capped at 32: width 32 is the whole word.
    let wide = 32 << 16;
    assert_eq!(one(Op::SBfeU32, &[0x8000_0000, wide]), INT_MIN);
    assert_eq!(one(Op::SBfeI32, &[0x8000_0000, wide]), INT_MIN);
    assert_eq!(one(Op::SBfeI32, &[0x7fff_ffff, wide]), 0x7fff_ffff);
    // A width above 32 is capped at 32 in `s_bfe_*`.
    assert_eq!(one(Op::SBfeI32, &[0xffff_ffff, 40 << 16]), 0xffff_ffff);
    // When `offset + width >= 32`, signed BFE arithmetic-shifts from bit 31 of S0.
    assert_eq!(
        one(Op::SBfeI32, &[0xffff_ffff, (40 << 16) | 4]),
        0xffff_ffff
    );
    assert_eq!(
        lane(Op::VBfeI32, &[0x8000_0000, 24, 16], 0),
        0xffff_ff80
    );
    assert_eq!(
        one(Op::SBfeI32, &[0x8000_0000, (16 << 16) | 24]),
        0xffff_ff80
    );
    // The offset is five bits, so 32 is offset 0.
    assert_eq!(lane(Op::VBfeU32, &[0xffff_ffff, 32, 8], 0), 0xff);
    assert_eq!(one(Op::SBfeI32, &[0x0000_abcd, 16 << 16]), 0xffff_abcd);
    assert_eq!(one(Op::SBfeI32, &[0x0000_abcd, 0]), 0);
}

// --- mbcnt under a full and a partial EXEC ---------------------------------

#[test]
fn mbcnt_counts_the_mask_below_the_lane() {
    let full = Source::pair(u64::MAX);
    for field in 0..WAVE_LANES {
        let out = run_one(
            Op::VMbcntLoU32B32,
            &Operands::with(&[full, Source::of(0)]).lane(field),
        );
        let expect = field.min(32) as u32;
        assert_eq!(out.vector[field], expect, "lo at lane {field}");
        let out = run_one(
            Op::VMbcntHiU32B32,
            &Operands::with(&[full, Source::of(0)]).lane(field),
        );
        let expect = field.saturating_sub(32) as u32;
        assert_eq!(out.vector[field], expect, "hi at lane {field}");
    }
    // The count is of the mask operand, so a partial EXEC changes nothing: the
    // lanes outside it simply do not execute.
    let low = Source::pair(0x0000_0000_0000_00ff);
    let exec = 0b1111_0000;
    let before: Lanes = [0xdead; WAVE_LANES];
    let mut after = before;
    for (field, slot) in after.iter_mut().enumerate() {
        if !mask::active(exec, field) {
            continue;
        }
        *slot = run_one(
            Op::VMbcntLoU32B32,
            &Operands::with(&[low, Source::of(0)]).exec(exec).lane(field),
        )
        .vector[field];
    }
    let merged = mask::merge(exec, &before, &after);
    assert_eq!(merged[0], 0xdead, "lane 0 is not executing");
    assert_eq!(merged[4], 4, "bits 0..3 are below lane 4");
    assert_eq!(merged[7], 7, "bits 0..6 are below lane 7");
    // The second source is added (wrapping) to the count, which is how `lo`
    // and `hi` compose a full 64-lane popcount below the lane.
    let mut after = before;
    after[7] = run_one(
        Op::VMbcntLoU32B32,
        &Operands::with(&[Source::of(0b1111_1111), Source::of(3)]).lane(7),
    )
    .vector[7];
    assert_eq!(after[7], 10, "7 bits below lane 7 + 3 = 10 (not 7 | 3 = 7)");
    let wrapped = run_one(
        Op::VMbcntLoU32B32,
        &Operands::with(&[Source::of(0b1111_1111), Source::of(u32::MAX)]).lane(7),
    )
    .vector[7];
    assert_eq!(wrapped, 6, "wrapping_add(u32::MAX)");
}

// --- min3/max3/med3 with equal operands ------------------------------------

#[test]
fn min3_max3_med3_with_equal_operands() {
    for op in [Op::VMin3U32, Op::VMax3U32, Op::VMed3U32] {
        assert_eq!(lane(op, &[5, 5, 5], 0), 5, "{} all equal", op.name());
        assert_eq!(
            lane(op, &[7, 7, 3], 0),
            if op == Op::VMin3U32 { 3 } else { 7 }
        );
        assert_eq!(
            lane(op, &[3, 7, 7], 0),
            if op == Op::VMin3U32 { 3 } else { 7 }
        );
    }
    for op in [Op::VMin3I32, Op::VMax3I32, Op::VMed3I32] {
        assert_eq!(lane(op, &[5, 5, 5], 0), 5, "{} all equal", op.name());
    }
    // The parity rows a med of equal operands can be built from.
    // Unsigned, so 0x8000_0000 is the largest of the three, not the smallest.
    assert_eq!(lane(Op::VMin3U32, &[INT_MIN, INT_MIN, 1], 0), 1);
    assert_eq!(lane(Op::VMax3U32, &[INT_MIN, 0, 0], 0), INT_MIN);
    assert_eq!(lane(Op::VMed3U32, &[4, 4, 9], 0), 4);
    assert_eq!(lane(Op::VMed3U32, &[9, 4, 4], 0), 4);
    assert_eq!(lane(Op::VMed3I32, &[INT_MIN, INT_MIN, 0], 0), INT_MIN);
    assert_eq!(lane(Op::VMed3I32, &[INT_MIN, 0, 0], 0), 0);
}

// --- the whole predicate table, on the pairs a transposition swaps ---------

/// VCC's lane 0 after comparing `a` with `b`, which for uniform sources is the
/// whole wave's answer.
fn cmp(op: Op, a: u32, b: u32) -> bool {
    run_one(op, &Operands::with(&[a.into(), b.into()])).vcc & 1 != 0
}

#[test]
fn every_predicate_row_on_less_equal_greater() {
    // (a, b) pairs that separate LT from LE and GT from GE.
    let cases = [(1u32, 2u32), (2, 1), (2, 2)];
    let lt = [true, false, false];
    let le = [true, false, true];
    let gt = [false, true, false];
    let ge = [false, true, true];
    let eq = [false, false, true];
    let ne = [true, true, false];
    for (i, (a, b)) in cases.iter().enumerate() {
        let (a, b) = (*a, *b);
        for (name, op) in [
            ("lt", Op::VCmpLtU32),
            ("le", Op::VCmpLeU32),
            ("gt", Op::VCmpGtU32),
            ("ge", Op::VCmpGeU32),
            ("eq", Op::VCmpEqU32),
            ("ne", Op::VCmpLgU32),
        ] {
            let expect = match name {
                "lt" => lt[i],
                "le" => le[i],
                "gt" => gt[i],
                "ge" => ge[i],
                "eq" => eq[i],
                _ => ne[i],
            };
            assert_eq!(cmp(op, a, b), expect, "{} on ({a}, {b})", op.name());
        }
        // The signed rows agree on these positives.
        for (op, expect) in [
            (Op::VCmpLtI32, lt[i]),
            (Op::VCmpLeI32, le[i]),
            (Op::VCmpGtI32, gt[i]),
            (Op::VCmpGeI32, ge[i]),
            (Op::VCmpEqI32, eq[i]),
            (Op::VCmpLgI32, ne[i]),
        ] {
            assert_eq!(cmp(op, a, b), expect, "{} on ({a}, {b})", op.name());
        }
    }
    // The always-false and always-true rows.
    for op in [Op::VCmpFU32, Op::VCmpFI32] {
        assert!(!cmp(op, 1, 1), "{} is never true", op.name());
    }
    for op in [Op::VCmpTU32, Op::VCmpTI32] {
        assert!(cmp(op, 1, 1), "{} is always true", op.name());
    }
    // Signedness is the whole difference between the two families here.
    assert!(cmp(Op::VCmpLtI32, INT_MIN, 0));
    assert!(!cmp(Op::VCmpLtU32, INT_MIN, 0));
    assert!(cmp(Op::VCmpGeU32, INT_MIN, 0));
    assert!(!cmp(Op::VCmpGeI32, INT_MIN, 0));
    // The `v_cmpx_*` rows are the same predicates, narrowed into EXEC.
    let exec = 0b1111u64;
    let narrow = |op: Op, a: u32, b: u32| {
        run_one(op, &Operands::with(&[a.into(), b.into()]).exec(exec)).exec
    };
    assert_eq!(narrow(Op::VCmpxLeI32, 2, 2), exec, "le is true on equality");
    assert_eq!(narrow(Op::VCmpxLtI32, 2, 2), 0, "lt is not");
    assert_eq!(narrow(Op::VCmpxGeI32, 2, 2), exec);
    assert_eq!(narrow(Op::VCmpxGtI32, 2, 2), 0);
    assert_eq!(narrow(Op::VCmpxFU32, 2, 2), 0);
    assert_eq!(narrow(Op::VCmpxTU32, 2, 2), exec);
}

#[test]
fn the_sixty_four_bit_compare_is_not_lexicographic_on_halves() {
    let c = |op: Op, a: u64, b: u64| {
        run_one(op, &Operands::with(&[Source::pair(a), Source::pair(b)])).vcc & 1 != 0
    };
    // High halves equal: the low half decides.
    assert!(c(Op::VCmpLtU64, 5, 7));
    assert!(!c(Op::VCmpLtU64, 7, 5));
    assert!(c(Op::VCmpLeU64, 7, 7));
    assert!(!c(Op::VCmpLtU64, 7, 7));
    assert!(c(Op::VCmpGeU64, 7, 7));
    assert!(!c(Op::VCmpGtU64, 7, 7));
    // A high half one apart beats any low half.
    assert!(c(
        Op::VCmpGtU64,
        0x0000_0001_0000_0000,
        0x0000_0000_ffff_ffff
    ));
    assert!(c(
        Op::VCmpLtU64,
        0x0000_0000_ffff_ffff,
        0x0000_0001_0000_0000
    ));
    assert!(c(Op::VCmpEqU64, u64::MAX, u64::MAX));
    assert!(c(Op::VCmpLgU64, u64::MAX, u64::MAX - 1));
    assert!(!c(Op::VCmpFU64, 1, 1));
    assert!(c(Op::VCmpTU64, 1, 1));
    // A lane-varying pair reads both registers of the pair at that lane.
    let low: Lanes = [9; WAVE_LANES];
    let high: Lanes = [0; WAVE_LANES];
    let out = run_one(
        Op::VCmpLtU64,
        &Operands::with(&[Source::pair_of(&low, &high), Source::pair(11)]).lane(4),
    );
    assert_eq!(out.vcc, ALL_LANES, "9 < 11 at every lane");
    let out = run_one(
        Op::VCmpxGeU64,
        &Operands::with(&[Source::pair_of(&low, &high), Source::pair(11)]),
    );
    assert_eq!(out.exec, 0, "no lane is at or above 11");
}
