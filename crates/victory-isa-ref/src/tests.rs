//! Edge cases: the ones a host language gets wrong by default.
//!
//! Shift counts of 32 and more, `INT_MIN` negation, wrapping overflow, hex edge
//! values in every bitfield op, and lane masking under a partial EXEC.

use crate::mask;
use crate::op::{Dest, Op};
use crate::reg::{ALL_LANES, Lanes, WAVE_LANES};
use crate::run::{Field, Operands, Source, run_one, run_wave};

const INT_MIN: u32 = 0x8000_0000;

fn one(op: Op, sources: &[u32]) -> u32 {
    let srcs: Vec<Source> = sources.iter().map(|w| Source::of(*w)).collect();
    run_one(op, &Operands::with(&srcs)).scalar
}

fn lane(op: Op, sources: &[u32], field: usize) -> u32 {
    let srcs: Vec<Source> = sources.iter().map(|w| Source::of(*w)).collect();
    run_one(op, &Operands::with(&srcs).lane(field)).vector[field]
}

fn scc(op: Op, a: u32, b: u32) -> bool {
    run_one(op, &Operands::with(&[a.into(), b.into()])).scc
}

/// Run a vector instruction at every lane EXEC selects, over a whole register
/// line — the shape the per-op fuzz harness uses.
fn wave(op: Op, sources: &[Source], exec: u64, before: &Lanes) -> Lanes {
    let mut after = *before;
    for field in 0..WAVE_LANES {
        if !mask::active(exec, field) {
            continue;
        }
        let out = run_one(op, &Operands::with(sources).exec(exec).lane(field));
        after[field] = out.vector[field];
    }
    mask::merge(exec, before, &after)
}

// --- shifts: RDNA2 masks 32-bit shift counts to the low 5 bits (& 31) ------

#[test]
fn shifts_mask_count_to_five_bits() {
    // lshr: count & 31.
    assert_eq!(lane(Op::VLshrrevB32, &[32, 0xffff_ffff], 0), 0xffff_ffff);
    assert_eq!(lane(Op::VLshrrevB32, &[33, 0xffff_ffff], 0), 0x7fff_ffff);
    // shl: count & 31.
    assert_eq!(lane(Op::VLshlrevB32, &[32, 0xffff_ffff], 0), 0xffff_ffff);
    assert_eq!(
        lane(Op::VLshlrevB32, &[0xffff_ffff, 1], 0),
        INT_MIN,
        "0xffff_ffff & 31 == 31"
    );
    // ashr: count & 31.
    assert_eq!(lane(Op::VAshrrevI32, &[32, 0x8000_0001], 0), 0x8000_0001);
    assert_eq!(lane(Op::VAshrrevI32, &[64, INT_MIN], 0), INT_MIN);
    assert_eq!(lane(Op::VAshrrevI32, &[33, 0x7fff_ffff], 0), 0x3fff_ffff);
    // The scalar forms follow the same rule.
    assert_eq!(one(Op::SLshrB32, &[0xffff_ffff, 32]), 0xffff_ffff);
    assert_eq!(one(Op::SLshlB32, &[0xffff_ffff, 32]), 0xffff_ffff);
    assert_eq!(one(Op::SAshrI32, &[0x8000_0001, 32]), 0x8000_0001);
    assert_eq!(one(Op::SAshrI32, &[INT_MIN, 31]), 0xffff_ffff);
}

#[test]
fn shift_of_31_is_the_last_real_one() {
    assert_eq!(one(Op::SLshrB32, &[INT_MIN, 31]), 1);
    assert_eq!(one(Op::SLshlB32, &[1, 31]), INT_MIN);
    assert_eq!(lane(Op::VAshrrevI32, &[31, INT_MIN], 0), 0xffff_ffff);
}

// --- arithmetic: wrapping, and INT_MIN which has no positive negation ------

#[test]
fn add_and_sub_wrap() {
    assert_eq!(one(Op::SAddU32, &[0xffff_ffff, 1]) as i32, 0);
    assert_eq!(one(Op::SSubU32, &[0, 1]) as i32, -1);
    assert_eq!(lane(Op::VAddNcU32, &[0xffff_ffff, 1], 0), 0);
    assert_eq!(lane(Op::VSubNcU32, &[0, 1], 0), 0xffff_ffff);
    assert_eq!(lane(Op::VSubrevNcU32, &[1, 0], 0), 0xffff_ffff);
    // INT_MIN negated is INT_MIN: wrapping, not a panic.
    assert_eq!(lane(Op::VSubNcU32, &[0, INT_MIN], 0), INT_MIN);
    assert_eq!(one(Op::SSubI32, &[0, INT_MIN]), INT_MIN);
    assert_eq!(lane(Op::VAdd3U32, &[0xffff_ffff, 1, 1], 0), 1);
    assert_eq!(lane(Op::VXadU32, &[0xff, 0xff, 1], 0), 1);
    assert_eq!(one(Op::SMulI32, &[INT_MIN, -1i32 as u32]), INT_MIN);
}

#[test]
fn carry_and_borrow_land_in_scc_and_vcc() {
    assert!(scc(Op::SAddU32, 0xffff_ffff, 1));
    assert!(!scc(Op::SAddU32, 1, 1));
    assert!(scc(Op::SSubU32, 0, 1));
    // s_addc_u32 folds the incoming carry in.
    let out = run_one(
        Op::SAddcU32,
        &Operands::with(&[0xffff_ffff.into(), 0.into()]).scc(true),
    );
    assert_eq!(out.scalar, 0);
    assert!(out.scc);
    let out = run_one(
        Op::SSubbU32,
        &Operands::with(&[0.into(), 0.into()]).scc(true),
    );
    assert_eq!(out.scalar, 0xffff_ffff);
    assert!(out.scc);
    // The vector carries go to VCC's lane bit, not to SCC.
    let out = run_one(
        Op::VAddCoU32,
        &Operands::with(&[0xffff_ffff.into(), 1.into()]).lane(3),
    );
    assert_eq!(out.vector[3], 0);
    assert_eq!(out.vcc >> 3 & 1, 1);
    assert!(!out.scc);
}

#[test]
fn mul_hi_is_the_wide_product() {
    assert_eq!(
        lane(Op::VMulHiU32, &[0xffff_ffff, 0xffff_ffff], 0),
        0xffff_fffe
    );
    assert_eq!(lane(Op::VMulHiU32, &[0xffff_ffff, 2], 0), 1);
    assert_eq!(lane(Op::VMulLoU32, &[0xffff_ffff, 2], 0), 0xffff_fffe);
    // All-ones squared as a signed product is +1, so the high word is zero.
    assert_eq!(lane(Op::VMulHiI32, &[0xffff_ffff, 0xffff_ffff], 0), 0);
    assert_eq!(lane(Op::VMulHiI32, &[INT_MIN, INT_MIN], 0), 0x4000_0000);
}

// --- hex edge values through every bitfield op ----------------------------

#[test]
fn bitwise_ops_on_alternating_patterns() {
    let (a, b) = (0xdead_beefu32, 0x0f0f_0f0fu32);
    assert_eq!(lane(Op::VAndB32, &[a, b], 0), 0x0e0d_0e0f);
    assert_eq!(lane(Op::VOrB32, &[a, b], 0), 0xdfaf_bfef);
    assert_eq!(lane(Op::VXorB32, &[a, b], 0), 0xd1a2_b1e0);
    assert_eq!(lane(Op::VXnorB32, &[a, b], 0), 0x2e5d_4e1f);
    assert_eq!(lane(Op::VNotB32, &[a], 0), 0x2152_4110);
    assert_eq!(lane(Op::VOr3B32, &[a, b, 1], 0), 0xdfaf_bfef);
    assert_eq!(lane(Op::VAndOrB32, &[a, b, 1], 0), 0x0e0d_0e0f);
    assert_eq!(one(Op::SAndn2B32, &[a, b]), 0xd0a0_b0e0);
    assert_eq!(one(Op::SOrn2B32, &[a, b]), 0xfefd_feff);
    assert_eq!(one(Op::SNandB32, &[a, b]), 0xf1f2_f1f0);
    assert_eq!(one(Op::SNorB32, &[a, b]), 0x2050_4010);
    assert_eq!(one(Op::SXnorB32, &[a, b]), 0x2e5d_4e1f);
}

#[test]
fn bitfield_extract_insert_and_field_mask() {
    // offset 0, width 16 of 0x0000abcd, signed: the top bit of the field is set.
    let control = 16 << 16;
    assert_eq!(lane(Op::VBfeU32, &[0x0000_abcd, 0, 16], 0), 0xabcd);
    assert_eq!(lane(Op::VBfeI32, &[0x0000_abcd, 0, 16], 0), 0xffff_abcd);
    assert_eq!(one(Op::SBfeU32, &[0x0000_abcd, control]), 0xabcd);
    assert_eq!(one(Op::SBfeI32, &[0x0000_abcd, control]), 0xffff_abcd);
    // shift `a` right by 4, size 4
    assert_eq!(lane(Op::VBfeU32, &[0x0000_00f0, 4, 4], 0), 0xf);
    assert_eq!(lane(Op::VBfeI32, &[0x0000_00f0, 4, 4], 0), 0xffff_ffff);
    // size 0 extracts nothing; v_bfe masks width to 5 bits, s_bfe caps 7-bit width at 32.
    assert_eq!(lane(Op::VBfeU32, &[0xffff_ffff, 0, 0], 0), 0);
    assert_eq!(lane(Op::VBfeU32, &[0xffff_ffff, 0, 32], 0), 0);
    assert_eq!(one(Op::SBfeU32, &[0xffff_ffff, 0x7f << 16]), 0xffff_ffff);
    // offset + width >= 32: signed BFE arithmetic-shifts from bit 31 of S0.
    assert_eq!(lane(Op::VBfeI32, &[0x8000_0000, 24, 16], 0), 0xffff_ff80);
    assert_eq!(one(Op::SBfeI32, &[0x8000_0000, (16 << 16) | 24]), 0xffff_ff80);
    // v_bfm_b32(size, offset): size and offset are both masked to 5 bits (& 31).
    assert_eq!(lane(Op::VBfmB32, &[8, 8], 0), 0x0000_ff00);
    assert_eq!(lane(Op::VBfmB32, &[32, 0], 0), 0);
    assert_eq!(lane(Op::VBfmB32, &[33, 4], 0), 0x0000_0010);
    assert_eq!(lane(Op::VBfmB32, &[0, 5], 0), 0);
    assert_eq!(one(Op::SBfmB32, &[4, 28]), 0xf000_0000);
    assert_eq!(one(Op::SBfmB32, &[32, 0]), 0);
    // v_bfi_b32(mask, insert, keep): `(S0 & S1) | (~S0 & S2)`, so the *first*
    // source is the mask.
    assert_eq!(
        lane(Op::VBfiB32, &[0xffff_0000, 0x0f0f_0f0f, 0x0000_ffff], 0),
        0x0f0f_ffff
    );
    assert_eq!(
        lane(Op::VBfiB32, &[0xff00_ff00, 0xdead_beef, 0x1234_5678], 0),
        0xde34_be78
    );
    assert_eq!(
        lane(Op::VBfiB32, &[0, 0xffff_ffff, 0xabcd_1234], 0),
        0xabcd_1234
    );
    assert_eq!(
        lane(Op::VBfiB32, &[0xffff_ffff, 0, 0xabcd_1234], 0),
        0
    );
    assert_eq!(
        lane(Op::VBfiB32, &[0x7fff_ffff, 1.0f32.to_bits(), (-2.5f32).to_bits()], 0),
        (-1.0f32).to_bits()
    );
    // s_bitset0/1 take the bit index from the second source, modulo 32.
    assert_eq!(one(Op::SBitset1B32, &[0, 31]), INT_MIN);
    assert_eq!(one(Op::SBitset0B32, &[0xffff_ffff, 31]), 0x7fff_ffff);
    assert_eq!(
        one(Op::SBitset1B32, &[0, 32]),
        1,
        "index is taken modulo 32"
    );
    // s_sext
    assert_eq!(one(Op::SSextI32I8, &[0x80]), 0xffff_ff80);
    assert_eq!(one(Op::SSextI32I16, &[0x8000]), 0xffff_8000);
    assert_eq!(one(Op::SSextI32I8, &[0x7f]), 0x7f);
}

#[test]
fn permute_and_align() {
    // RDNA2 `{S0, S1}`: `a` = S0 (high bytes 4..7), `b` = S1 (low bytes 0..3).
    let (a, b) = (0x1122_3344u32, 0x5566_7788u32);
    assert_eq!(lane(Op::VPermB32, &[a, b, 0x0302_0100], 0), b);
    assert_eq!(lane(Op::VPermB32, &[a, b, 0x0706_0504], 0), a);
    assert_eq!(lane(Op::VPermB32, &[a, b, 0x0001_0203], 0), 0x8877_6655);
    assert_eq!(lane(Op::VPermB32, &[a, b, 0x0405_0607], 0), 0x4433_2211);
    // Mesh vertex unpack pattern: `v_perm_b32(hi << 8, lo, 0x0C06_0500)`.
    let (lo, hi) = (0x3322_1100u32, 0x7766_5544u32);
    assert_eq!(
        lane(Op::VPermB32, &[hi << 8, lo, 0x0C06_0500], 0),
        0x0055_4400
    );
    // Selectors 0x08..=0x0B: sign-extension of S1[15], S1[31], S0[15], S0[31].
    assert_eq!(
        lane(Op::VPermB32, &[0x8000_0000, 0x0000_8000, 0x0B0A_0908], 0),
        0xff00_00ff
    );
    assert_eq!(
        lane(Op::VPermB32, &[0x0000_8000, 0x8000_0000, 0x0B0A_0908], 0),
        0x00ff_ff00
    );
    // Selector 0x0C -> 0x00; >= 0x0D (0x0D..=0xFF) -> 0xFF.
    assert_eq!(lane(Op::VPermB32, &[a, b, 0x0F0E_0D0C], 0), 0xffff_ff00);
    assert_eq!(lane(Op::VPermB32, &[a, b, 0xFF80_0D0C], 0), 0xffff_ff00);
    // v_alignbit_b32(S0=a, S1=b, shift) is ({a, b} >> (shift & 31)) as u32.
    assert_eq!(lane(Op::VAlignbitB32, &[a, b, 0], 0), b);
    assert_eq!(lane(Op::VAlignbitB32, &[a, b, 32], 0), b);
    assert_eq!(lane(Op::VAlignbitB32, &[a, b, 8], 0), 0x4455_6677);
    assert_eq!(lane(Op::VAlignbitB32, &[a, b, 40], 0), 0x4455_6677);
    assert_eq!(
        lane(Op::VAlignbitB32, &[a, b, 4], 0),
        (b >> 4) | (a << 28)
    );
    // v_alignbyte_b32(S0=a, S1=b, shift) is ({a, b} >> ((shift & 3) * 8)) as u32.
    assert_eq!(lane(Op::VAlignbyteB32, &[a, b, 0], 0), b);
    assert_eq!(lane(Op::VAlignbyteB32, &[a, b, 1], 0), (b >> 8) | (a << 24));
    assert_eq!(lane(Op::VAlignbyteB32, &[a, b, 2], 0), (b >> 16) | (a << 16));
    assert_eq!(lane(Op::VAlignbyteB32, &[a, b, 3], 0), (b >> 24) | (a << 8));
    assert_eq!(lane(Op::VAlignbyteB32, &[a, b, 4], 0), b);
}

#[test]
fn reverse_bits_is_a_full_word() {
    assert_eq!(lane(Op::VBfrevB32, &[1], 0), INT_MIN);
    assert_eq!(lane(Op::VBfrevB32, &[0x1234_5678], 0), 0x1e6a_2c48);
    assert_eq!(lane(Op::VBfrevB32, &[0xffff_ffff], 0), 0xffff_ffff);
}

// --- min/max/median, signed and unsigned --------------------------------

#[test]
fn min_max_median_signed_is_not_unsigned() {
    let (a, b) = (INT_MIN, 1);
    assert_eq!(lane(Op::VMinI32, &[a, b], 0), INT_MIN);
    assert_eq!(lane(Op::VMaxI32, &[a, b], 0), 1);
    assert_eq!(lane(Op::VMinU32, &[a, b], 0), 1);
    assert_eq!(lane(Op::VMaxU32, &[a, b], 0), INT_MIN);
    assert_eq!(one(Op::SMinI32, &[a, b]), INT_MIN);
    assert_eq!(one(Op::SMaxU32, &[a, b]), INT_MIN);
    // Median, signed and unsigned disagree on the same three words.
    let (x, y, z) = (INT_MIN, 0u32, 1u32);
    assert_eq!(lane(Op::VMed3I32, &[x, y, z], 0), 0);
    assert_eq!(lane(Op::VMed3U32, &[x, y, z], 0), 1);
    assert_eq!(lane(Op::VMed3U32, &[5, 5, 5], 0), 5);
    assert_eq!(
        lane(Op::VMed3U32, &[0xffff_ffff, 0, 0x8000_0000], 0),
        0x8000_0000
    );
    assert_eq!(lane(Op::VMin3I32, &[x, y, z], 0), INT_MIN);
    assert_eq!(lane(Op::VMax3I32, &[x, y, z], 0), 1);
}

// --- shift-add ----------------------------------------------------------

#[test]
fn shift_add_is_shift_of_the_first_source() {
    // v_lshl_add_u32(value, shift, addend) = (value << shift) + addend
    assert_eq!(lane(Op::VLshlAddU32, &[1, 4, 3], 0), 19);
    assert_eq!(
        lane(Op::VLshlAddU32, &[1, 32, 7], 0),
        8,
        "shift 32 masks to 0: (1 << 0) + 7 = 8"
    );
    assert_eq!(lane(Op::VLshlAddU32, &[0xffff_ffff, 0, 1], 0), 0);
    assert_eq!(lane(Op::VAddLshlU32, &[0xffff_ffff, 1, 1], 0), 0);
    assert_eq!(lane(Op::VLshlOrB32, &[1, 4, 3], 0), 19);
    assert_eq!(lane(Op::VLshlrevB32, &[4, 1], 0), 16);
    assert_eq!(one(Op::SLshl3AddU32, &[1, 2]), 10);
    assert_eq!(one(Op::SLshl4AddU32, &[0x1000_0000, 0]), 0, "wrapping");
}

// --- compares ------------------------------------------------------------

#[test]
fn compares_set_the_scalar_bit_and_the_lane_mask() {
    assert!(scc(Op::SCmpEqI32, 7, 7));
    assert!(!scc(Op::SCmpLgI32, 7, 7));
    assert!(scc(Op::SCmpLtI32, INT_MIN, 0));
    assert!(!scc(Op::SCmpLtU32, INT_MIN, 0));
    assert!(scc(Op::SCmpGeU32, INT_MIN, 0));
    assert!(scc(Op::SCmpLeI32, -1i32 as u32, 0));

    // A compare is a whole-wave instruction: VCC holds the predicate's mask.
    let out = run_one(Op::VCmpEqI32, &Operands::with(&[5.into(), 5.into()]));
    assert_eq!(out.vcc, u64::MAX, "5 == 5 is true at every lane");
    let out = run_one(Op::VCmpLtU32, &Operands::with(&[5.into(), 5.into()]));
    assert_eq!(out.vcc, 0);
    // Lanes outside EXEC do not execute, so their VCC bit keeps its old value.
    let out = run_one(
        Op::VCmpEqI32,
        &Operands::with(&[5.into(), 5.into()])
            .exec(0b1111)
            .vcc(u64::MAX & !0b1111),
    );
    assert_eq!(out.vcc, u64::MAX);
    let out = run_one(
        Op::VCmpEqI32,
        &Operands::with(&[5.into(), 6.into()]).exec(0b1111),
    );
    assert_eq!(out.vcc, 0);

    // s_cmpk_* compares one scalar against the immediate.
    let out = run_one(Op::SCmpkGtI32, &Operands::with(&[3.into()]).literal(2));
    assert!(out.scc);
    let out = run_one(Op::SCmpkLtU32, &Operands::with(&[3.into()]).literal(2));
    assert!(!out.scc);
}

// --- lane masking under a partial exec mask -------------------------------

#[test]
fn lanes_outside_exec_keep_their_value() {
    let vgpr = Source {
        scalar: 0,
        lanes: [10; WAVE_LANES],
        high: [0; WAVE_LANES],
    };
    let addend = Source::of(1);
    let before: Lanes = [0; WAVE_LANES];
    let exec: u64 = 0b1011;
    let after = wave(Op::VAddNcU32, &[vgpr, addend], exec, &before);
    assert_eq!(after[0], 11);
    assert_eq!(after[1], 11);
    assert_eq!(after[2], 0, "lane 2 is not executing");
    assert_eq!(after[3], 11);
    assert_eq!(after[4], 0);
    assert_eq!(after[63], 0);
}

#[test]
fn lanes_above_31_of_a_wave64_are_masked_too() {
    let mut src = Source::of(7);
    src.lanes[40] = 100;
    let exec = 1u64 << 40;
    let after = wave(Op::VNotB32, &[src], exec, &[0; WAVE_LANES]);
    assert_eq!(after[40], !100);
    assert_eq!(after[39], 0);
    assert_eq!(after[41], 0);
}

#[test]
fn cmpx_narrows_exec_and_cndmask_reads_vcc() {
    // v_cmpx_* ANDs a whole-wave predicate into EXEC, so only matching lanes
    // keep executing.
    let exec: u64 = 0b1111;
    let sources = [Source::of(5), Source::of(5)];
    let out = run_one(Op::VCmpxEqI32, &Operands::with(&sources).exec(exec));
    assert_eq!(out.exec, exec, "every executing lane matches");
    let sources = [Source::of(5), Source::of(6)];
    let out = run_one(Op::VCmpxEqI32, &Operands::with(&sources).exec(exec));
    assert_eq!(out.exec, 0, "no lane matches, so none keeps executing");
    assert_eq!(out.vcc, 0, "v_cmpx_* writes EXEC, not VCC");
    // A per-lane pattern: (0, 1, 2, 3) == 1 selects only lane 1.
    let a: Source = Source {
        scalar: 0,
        lanes: [0, 1, 2, 3]
            .into_iter()
            .chain([0; 60])
            .collect::<Vec<_>>()
            .try_into()
            .unwrap(),
        high: [0; WAVE_LANES],
    };
    let out = run_one(
        Op::VCmpxEqI32,
        &Operands::with(&[a, Source::of(1)]).exec(exec),
    );
    assert_eq!(out.exec, 0b0010);

    // `v_cndmask_b32 vdst, src0, src1, vcc`: two values, and VCC as the
    // operand the manual spells last.
    let sources = [Source::of(0xaa), Source::of(0xbb)];
    let out = run_one(
        Op::VCndmaskB32,
        &Operands::with(&sources).lane(2).vcc(1 << 2),
    );
    assert_eq!(out.vector[2], 0xbb, "VCC set picks src1");
    let out = run_one(
        Op::VCndmaskB32,
        &Operands::with(&sources).lane(2).vcc(1 << 1),
    );
    assert_eq!(out.vector[2], 0xaa, "VCC clear picks src0");
}

// --- the API the fuzz harness will use ------------------------------------

#[test]
fn every_op_round_trips_through_its_mnemonic() {
    let mut seen = std::collections::HashSet::new();
    for op in Op::ALL {
        let info = op.info();
        assert!(!info.name.is_empty());
        assert!(info.sources <= 3, "{} has too many sources", info.name);
        assert!(seen.insert(info.name), "{} is listed twice", info.name);
        assert_eq!(Op::from_name(info.name), Some(*op));
        assert!(Dest::Sgpr.is_scalar() && !Dest::Vgpr.is_scalar());
        // Only the scalar forms carry a condition code: the compares write it
        // as their result, the adds and shifts as their carry.
        assert!(!info.writes_scc || matches!(info.dest, Dest::Sgpr | Dest::Scc));
        assert!(!info.pair || info.dest == Dest::Sgpr);
    }
    assert_eq!(Op::from_name("v_not_an_opcode"), None);
}

#[test]
fn every_opcode_runs_through_the_wave_entry_point() {
    // A fuzz harness hands an opcode, its operand values and a lane count to
    // `run_wave` — no encoding, no register file. An opcode with no arm behind
    // it panics here rather than answering, so this is the completeness check
    // the API's doc comment promises.
    let sources = [Source::of(0x3f80_0000), Source::of(2), Source::of(3)];
    for op in Op::ALL {
        let out = run_wave(*op, &Operands::with(&sources), 32);
        // A lane above the wave's width is never written, whatever EXEC says:
        // it keeps the first source's word there. Only a value instruction
        // writes lanes at all.
        if op.info().dest != Dest::Vgpr {
            continue;
        }
        for lane in 32..WAVE_LANES {
            assert_eq!(
                out.vector[lane],
                sources[0].lanes[lane],
                "{} wrote lane {lane} of a wave32",
                op.name()
            );
        }
    }
}

#[test]
fn run_wave_answers_lanes_scc_vcc_and_exec() {
    // A value instruction: one word per executing lane, the rest untouched.
    let a: Source = Source {
        scalar: 0,
        lanes: [7; WAVE_LANES],
        high: [0; WAVE_LANES],
    };
    let out = run_wave(Op::VNotB32, &Operands::with(&[a]).exec(0b101), 64);
    assert_eq!(out.vector[0], !7);
    assert_eq!(out.vector[1], 7, "lane 1 does not execute");
    assert_eq!(out.vector[2], !7);
    // A scalar compare: the condition code, whatever EXEC says.
    let out = run_wave(
        Op::SCmpLtU32,
        &Operands::with(&[1.into(), 2.into()]).exec(0),
        32,
    );
    assert!(out.scc, "a scalar instruction is uniform");
    // A vector compare: VCC over the wave, lanes outside EXEC keeping theirs.
    let out = run_wave(
        Op::VCmpEqU32,
        &Operands::with(&[5.into(), 5.into()])
            .exec(0b111)
            .vcc(1u64 << 9),
        32,
    );
    assert_eq!(out.vcc, 0b111 | 1 << 9);
    // ... and a wave32 compare cannot set a lane above 31.
    let out = run_wave(Op::VCmpEqU32, &Operands::with(&[5.into(), 5.into()]), 32);
    assert_eq!(out.vcc, 0xffff_ffff);
    // A `v_cmpx_*` narrows EXEC.
    let out = run_wave(
        Op::VCmpxLtU32,
        &Operands::with(&[1.into(), 2.into()]).exec(0b1111),
        32,
    );
    assert_eq!(out.exec, 0b1111);
    // The carries fold from lane to lane: 0xffff_ffff + 1 at every lane is
    // zero with every lane carrying.
    let out = run_wave(
        Op::VAddCoU32,
        &Operands::with(&[0xffff_ffff.into(), 1.into()]),
        64,
    );
    assert!(out.vector.iter().all(|&word| word == 0));
    assert_eq!(out.vcc, u64::MAX);
    // A lane count past the wave's width is clamped, and zero is clamped up.
    assert_eq!(run_wave(Op::VCmpTU32, &Operands::new(), 999).vcc, u64::MAX);
    assert_eq!(run_wave(Op::VCmpTU32, &Operands::new(), 0).vcc, 1);
}

#[test]
fn exec_default_is_every_lane() {
    assert_eq!(Operands::new().exec, ALL_LANES);
    assert_eq!(Field::default().lane, 0);
}
