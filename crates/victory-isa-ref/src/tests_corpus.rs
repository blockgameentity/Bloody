//! The corpus, and bit-exact tables for the instructions that had no edge
//! fixture: the `v_cmpx_*` rows, the scalar compares not yet pinned, the
//! borrow forms, and the two packed integer forms nothing else reached.
//!
//! Every expected value is the ISA's, written as bits or as a boolean.

use crate::corpus::{
    Case, Lcg, Mismatch, SEED, Tally, cases, edge_halves, edge_words, exec_masks, shift_counts,
};
use crate::half;
use crate::op::Op;
use crate::reg::{Mask, WAVE_LANES};
use crate::run::{Operands, Source, run_one, run_wave};

fn one(op: Op, sources: &[u32]) -> u32 {
    let srcs: Vec<Source> = sources.iter().map(|w| Source::of(*w)).collect();
    run_one(op, &Operands::with(&srcs)).scalar
}

fn scc(op: Op, a: u32, b: u32) -> bool {
    run_one(op, &Operands::with(&[a.into(), b.into()])).scc
}

/// `s_cmpk_*`: one scalar against the immediate.
fn cmpk(op: Op, a: u32, k: u32) -> bool {
    run_one(op, &Operands::with(&[a.into()]).literal(k)).scc
}

/// A `v_cmpx_*`'s new EXEC under a four-lane mask.
fn narrow(op: Op, a: u32, b: u32) -> Mask {
    run_one(
        op,
        &Operands::with(&[Source::of(a), Source::of(b)]).exec(0b1111),
    )
    .exec
}

fn narrow64(op: Op, a: u64, b: u64) -> Mask {
    run_one(
        op,
        &Operands::with(&[Source::pair(a), Source::pair(b)]).exec(0b1111),
    )
    .exec
}

/// Run a packed op at lane 0 with the half selectors an assembler emits, and
/// answer the dword.
fn pk(op: Op, sources: &[u32]) -> u32 {
    let srcs: Vec<Source> = sources.iter().map(|w| Source::of(*w)).collect();
    run_wave(op, &Operands::with(&srcs).exec(1).half_select(0, 0b111), 32).vector[0]
}

// --- the corpus itself: fixed, and biased to the edges ---------------------

#[test]
fn the_generator_is_fixed_by_its_seed() {
    // The seed is a constant of the crate: a case index a harness printed
    // months ago has to mean the same inputs today.
    assert_eq!(SEED, 0x9e37_79b9_7f4a_7c15);
    assert_eq!(cases(Lcg::new(SEED), 64), cases(Lcg::seeded(), 64));
    assert_ne!(cases(Lcg::new(SEED), 64), cases(Lcg::new(SEED ^ 1), 64));
    // A prefix of a longer run is that run's prefix, so a case index is a
    // statement about one list and not about how far the generator was read.
    let long = cases(Lcg::new(SEED), 16);
    let short = cases(Lcg::new(SEED), 8);
    assert_eq!(short[..], long[..8]);
    // A generator drawn from directly repeats only when the seed does.
    let mut a = Lcg::new(SEED);
    let mut b = Lcg::new(SEED);
    for _ in 0..8 {
        assert_eq!(a.next_u32(), b.next_u32());
    }
    assert_eq!(Lcg::new(0).next_u64(), 1442695040888963407);
    assert_eq!(Lcg::new(SEED).below(0), 0, "zero draws zero");
}

#[test]
fn the_corpus_names_every_edge_the_plan_asks_for() {
    let words = edge_words();
    for want in [
        0x0000_0000u32, // +0
        0x8000_0000,    // -0
        0x0000_0001,    // a subnormal
        0x0080_0000,    // the smallest normal
        0x7f80_0000,    // +Inf
        0xff80_0000,    // -Inf
        0x7fc0_0000,    // a quiet NaN
        0x7f80_0001,    // a signaling NaN
    ] {
        assert!(words.contains(&want), "{want:#010x} is not in the corpus");
    }
    // The packed pairs are the halves they name, not a separate table.
    assert!(words.contains(&half::pack(0x7c00, 0xfc00)));
    assert!(words.contains(&half::pack(0xfe00, 0x7e00)));
    assert!(words.contains(&half::pack(0x0001, 0x03ff)));
    assert!(
        words.contains(&half::pack(0x0010, 0x0020)),
        "half shift counts of 16 and 32"
    );
    // The f16 edges, and the two zeroes among them.
    for want in [0x0000u16, 0x8000, 0x0400, 0x7bff, 0x7c00, 0xfe00, 0x0001] {
        assert!(
            edge_halves().contains(&want),
            "{want:#06x} is not a half edge"
        );
    }
    // Shift counts past the width, and an EXEC with no lanes.
    for want in [0u32, 31, 32, 33, 64, 0xffff_ffff] {
        assert!(shift_counts().contains(&want), "no shift count {want}");
    }
    let masks = exec_masks();
    assert!(masks.contains(&0), "an EXEC with no lanes");
    assert!(masks.contains(&Mask::MAX), "and the full one");
    assert!(
        masks.iter().any(|&m| m != 0 && m >> 32 == 0),
        "a wave32-shaped mask"
    );
}

#[test]
fn the_generator_draws_edges_most_of_the_time_and_still_wanders() {
    let mut lcg = Lcg::seeded();
    let edges = edge_words();
    let (mut on_edge, mut off_edge) = (0, 0);
    for _ in 0..256 {
        if edges.contains(&lcg.word()) {
            on_edge += 1;
        } else {
            off_edge += 1;
        }
    }
    assert!(on_edge > 128, "only {on_edge} of 256 draws were edges");
    assert!(off_edge > 0, "the generator never left the edge list");
}

// --- an EXEC with no lanes: nothing is written, and a scalar still runs -----

#[test]
fn no_lane_executing_writes_no_vector_lane() {
    let case = Case {
        sources: [0xdead_beef, 0x3f80_0000, 0xffff_ffff],
        high: [0, 0, 0],
        exec: 0,
        vcc: 0x5555_5555_5555_5555,
        scc: true,
    };
    let sources = case.sources();
    // A value instruction writes no lane, and VCC is not its output.
    for op in [
        Op::VAddNcU32,
        Op::VNotB32,
        Op::VMulF32,
        Op::VPkAddU16,
        Op::VFrexpExpI32F32,
    ] {
        let out = run_wave(
            op,
            &Operands::with(&sources).exec(case.exec).vcc(case.vcc),
            32,
        );
        for lane in 0..WAVE_LANES {
            assert_eq!(
                out.vector[lane],
                sources[0].lanes[lane],
                "{} wrote lane {lane}",
                op.name()
            );
        }
        assert_eq!(out.vcc, case.vcc, "{} left VCC alone", op.name());
    }
    // A compare keeps the VCC bit of every lane it did not execute, so with no
    // lane executing VCC comes back whole; a `v_cmpx_*` narrows EXEC to
    // nothing, and writes VCC not at all.
    let out = run_wave(
        Op::VCmpEqU32,
        &Operands::with(&sources).exec(case.exec).vcc(case.vcc),
        32,
    );
    assert_eq!(
        out.vcc,
        case.vcc & 0xffff_ffff,
        "v_cmp_eq_u32 kept VCC below lane 32"
    );
    let out = run_wave(
        Op::VCmpxEqU32,
        &Operands::with(&sources).exec(case.exec).vcc(case.vcc),
        32,
    );
    assert_eq!(out.exec, 0, "v_cmpx_* narrowed EXEC to nothing");
    // A scalar instruction is uniform: it answers whatever EXEC says.
    let out = run_wave(
        Op::SCmpLtU32,
        &Operands::with(&[1.into(), 2.into()]).exec(0),
        32,
    );
    assert!(out.scc, "a scalar compare under an empty EXEC");
}

#[test]
fn the_reporter_names_the_case_that_failed() {
    let mismatch = Mismatch {
        op: "v_sub_co_u32",
        case: 17,
        lane: 3,
        oracle: 0xffff_fffe,
        card: 2,
    };
    assert_eq!(
        mismatch.line(),
        "v_sub_co_u32 case 17 lane 3: oracle 0xfffffffe, card 0x00000002"
    );
    let mut tally = Tally::default();
    tally.record(32, 0);
    tally.record(32, 1);
    assert_eq!(tally.cases, 2);
    assert_eq!(tally.lanes, 64);
    assert_eq!(tally.summary(), "2 cases, 64 lane words, 1 mismatches");
}

// --- s_*: the rows and forms with no fixture -------------------------------

#[test]
fn scalar_moves_adds_and_field_shifts() {
    assert_eq!(one(Op::SMovB32, &[0xdead_beef]), 0xdead_beef);
    assert_eq!(
        one(Op::SMovB32, &[0, 0xffff_ffff]),
        0,
        "the first source is the value"
    );
    // s_add_i32 wraps, and SCC is signed overflow (RDNA2 ISA:
    // `SCC = S0[31] == S1[31] && S0[31] != D[31]`), not the carry.
    assert_eq!(one(Op::SAddI32, &[0x7fff_ffff, 1]), 0x8000_0000);
    assert!(
        scc(Op::SAddI32, 0x7fff_ffff, 1),
        "INT_MAX + 1 overflows as signed"
    );
    assert_eq!(one(Op::SAddI32, &[0xffff_ffff, 1]), 0);
    assert!(!scc(Op::SAddI32, 0xffff_ffff, 1), "-1 + 1 carries but does not overflow");
    assert_eq!(one(Op::SAddI32, &[1, 2]), 3);
    assert!(!scc(Op::SAddI32, 1, 2));
    // s_max_i32 is signed: INT_MIN is below everything.
    assert_eq!(one(Op::SMaxI32, &[0x8000_0000, 1]), 1);
    assert_eq!(one(Op::SMaxI32, &[0xffff_ffff, 0]), 0);
    assert_eq!(one(Op::SMaxI32, &[7, 7]), 7);
    // `s_lshlN_add_u32`: the shift wraps out of the top, the add is unsigned.
    assert_eq!(one(Op::SLshl1AddU32, &[1, 3]), 5);
    assert_eq!(one(Op::SLshl1AddU32, &[0x4000_0000, 0]), 0x8000_0000);
    assert_eq!(
        one(Op::SLshl1AddU32, &[0x8000_0000, 1]),
        1,
        "the shift wraps away"
    );
    assert_eq!(one(Op::SLshl2AddU32, &[0x4000_0000, 0]), 0);
    assert_eq!(
        one(Op::SLshl2AddU32, &[0x2000_0000, 0xffff_ffff]),
        0x7fff_ffff
    );
}

#[test]
fn the_scalar_compare_rows_left_unpinned() {
    // (a, b) and the rows that separate each of them, written out rather than
    // derived: a table read as the manual can be checked against the manual.
    for (a, b, gt, ge, eq, ne) in [
        (1u32, 2u32, false, false, false, true),
        (2, 1, true, true, false, true),
        (2, 2, false, true, true, false),
    ] {
        for (op, want) in [
            (Op::SCmpGtI32, gt),
            (Op::SCmpGeI32, ge),
            (Op::SCmpGtU32, gt),
            (Op::SCmpLeU32, !gt),
            (Op::SCmpEqU32, eq),
            (Op::SCmpLgU32, ne),
        ] {
            assert_eq!(scc(op, a, b), want, "{} on ({a}, {b})", op.name());
        }
    }
    // INT_MIN against 0: signed it is below, unsigned it is the largest.
    assert!(!scc(Op::SCmpGtI32, 0x8000_0000, 0));
    assert!(!scc(Op::SCmpGeI32, 0x8000_0000, 0));
    assert!(scc(Op::SCmpGtU32, 0x8000_0000, 0));
    assert!(scc(Op::SCmpGeU32, 0x8000_0000, 0));
    // The immediate forms, the same rows one word against an immediate.
    assert!(cmpk(Op::SCmpkEqU32, 5, 5));
    assert!(!cmpk(Op::SCmpkEqU32, 5, 6));
    assert!(cmpk(Op::SCmpkLgU32, 5, 6));
    assert!(cmpk(Op::SCmpkLeU32, 5, 5));
    assert!(!cmpk(Op::SCmpkLeU32, 6, 5));
    assert!(cmpk(Op::SCmpkGeU32, 0x8000_0000, 0));
    assert!(!cmpk(Op::SCmpkGeI32, 0x8000_0000, 0));
    assert!(cmpk(Op::SCmpkEqI32, 0xffff_ffff, 0xffff_ffff));
    assert!(cmpk(Op::SCmpkLgI32, 0xffff_ffff, 0));
    assert!(!cmpk(Op::SCmpkLeI32, 1, 0));
    assert!(cmpk(Op::SCmpkLeI32, 0xffff_ffff, 0), "signed, so -1 <= 0");
}

// --- the borrow forms ------------------------------------------------------

#[test]
fn subtract_with_borrow_lands_in_vcc() {
    // `v_sub_co_u32 vdst, vsrc0, vsrc1, vcc`: src0 - src1, a borrow when src0
    // is below src1.
    let sub = |op: Op, a: u32, b: u32| run_one(op, &Operands::with(&[a.into(), b.into()]).lane(2));
    for (op, a, b, want, borrow) in [
        (Op::VSubCoU32, 5u32, 3u32, 2u32, false),
        (Op::VSubCoU32, 3, 5, 0xffff_fffe, true),
        (Op::VSubCoU32, 0, 0, 0, false),
        (Op::VSubCoU32, 0, 1, 0xffff_ffff, true),
        (Op::VSubCoU32, 0x8000_0000, 0x7fff_ffff, 1, false),
        // The `*rev` form takes the operands the other way round.
        (Op::VSubrevCoU32, 3, 5, 2, false),
        (Op::VSubrevCoU32, 5, 3, 0xffff_fffe, true),
        (Op::VSubrevCoU32, 0, 0, 0, false),
    ] {
        let out = sub(op, a, b);
        assert_eq!(out.vector[2], want, "{} on ({a}, {b})", op.name());
        assert_eq!(out.vcc >> 2 & 1, u64::from(borrow), "{} borrow", op.name());
        assert!(!out.scc, "{} borrows into VCC, not SCC", op.name());
    }
    // Over a wave, every lane's borrow is its own bit.
    let mut src = Source::of(0);
    src.lanes[0] = 5;
    src.lanes[1] = 3;
    let out = run_wave(Op::VSubCoU32, &Operands::with(&[src, Source::of(4)]), 32);
    assert_eq!(out.vector[0], 1);
    assert_eq!(out.vector[1], 0xffff_ffff);
    assert_eq!(out.vcc & 0b11, 0b10, "lane 1 borrowed and lane 0 did not");
}

// --- the packed integer forms with no fixture ------------------------------

#[test]
fn packed_mad_and_sub_wrap_at_sixteen_bits() {
    // The product wraps to 16 bits before the addend is added: 0xffff * 2 is
    // 0x1_fffe, so the low lane is 0xfffe + 1 = 0xffff; 0x8000 * 2 is
    // 0x1_0000, so the high lane is 0 + 1.
    assert_eq!(
        pk(
            Op::VPkMadI16,
            &[
                half::pack(0xffff, 0x8000),
                half::pack(2, 2),
                half::pack(1, 1)
            ]
        ),
        half::pack(0xffff, 1)
    );
    // 0x7fff * 0x7fff = 0x3fff_0001, whose low half is 1 in both lanes.
    assert_eq!(
        pk(
            Op::VPkMadI16,
            &[
                half::pack(0x7fff, 0x7fff),
                half::pack(0x7fff, 0x7fff),
                half::pack(0, 0)
            ]
        ),
        half::pack(1, 1)
    );
    // Signedness is not part of a product's low half, nor of a sum.
    assert_eq!(
        pk(
            Op::VPkMadI16,
            &[half::pack(3, 3), half::pack(4, 4), half::pack(1, 1)]
        ),
        pk(
            Op::VPkMadU16,
            &[half::pack(3, 3), half::pack(4, 4), half::pack(1, 1)]
        )
    );
    // v_pk_sub_i16 over the two extremes.
    assert_eq!(
        pk(
            Op::VPkSubI16,
            &[half::pack(0x8000, 0x7fff), half::pack(1, 1)]
        ),
        half::pack(0x7fff, 0x7ffe)
    );
    assert_eq!(
        pk(
            Op::VPkSubI16,
            &[half::pack(0, 0), half::pack(0x8000, 0x7fff)]
        ),
        half::pack(0x8000, 0x8001)
    );
}

// --- the whole v_cmpx_* family, on a mask narrower than EXEC ---------------

#[test]
fn every_cmpx_row_narrows_exec_and_leaves_vcc_alone() {
    let exec: Mask = 0b1111;
    let cases = [
        (Op::VCmpxFI32, 1u32, 2u32, false),
        (Op::VCmpxTI32, 1, 2, true),
        (Op::VCmpxEqI32, 2, 2, true),
        (Op::VCmpxEqI32, 1, 2, false),
        (Op::VCmpxLgI32, 1, 2, true),
        (Op::VCmpxLgI32, 2, 2, false),
        (Op::VCmpxLtI32, 1, 2, true),
        (Op::VCmpxLtI32, 2, 2, false),
        (Op::VCmpxLeI32, 2, 2, true),
        (Op::VCmpxGtI32, 2, 1, true),
        (Op::VCmpxGeI32, 2, 2, true),
        // 0x8000_0000 is below zero signed and above it unsigned.
        (Op::VCmpxLtI32, 0x8000_0000, 0, true),
        (Op::VCmpxLtU32, 0x8000_0000, 0, false),
        (Op::VCmpxGeU32, 0x8000_0000, 0, true),
        (Op::VCmpxEqU32, 5, 5, true),
        (Op::VCmpxLgU32, 5, 5, false),
        (Op::VCmpxLeU32, 5, 6, true),
        (Op::VCmpxGtU32, 5, 6, false),
        (Op::VCmpxGeU32, 5, 5, true),
        (Op::VCmpxFU32, 5, 5, false),
        (Op::VCmpxTU32, 5, 5, true),
    ];
    for (op, a, b, want) in cases {
        let out = run_one(
            op,
            &Operands::with(&[Source::of(a), Source::of(b)]).exec(exec),
        );
        assert_eq!(
            out.exec,
            if want { exec } else { 0 },
            "{} on ({a}, {b})",
            op.name()
        );
        assert_eq!(
            op.info().dest,
            crate::op::Dest::Exec,
            "{} narrows EXEC",
            op.name()
        );
    }
    // A narrower EXEC keeps only the lanes that were already executing and
    // match: all of them here, because the sources are uniform.
    let out = run_one(
        Op::VCmpxLtU32,
        &Operands::with(&[1.into(), 2.into()])
            .exec(0b0110)
            .vcc(0b1111),
    );
    assert_eq!(out.exec, 0b0110);
}

#[test]
fn the_sixty_four_bit_cmpx_rows() {
    let cases = [
        (Op::VCmpxFU64, 5u64, 7u64, false),
        (Op::VCmpxTU64, 5, 7, true),
        (Op::VCmpxLtU64, 5, 7, true),
        (Op::VCmpxLtU64, 7, 5, false),
        (Op::VCmpxEqU64, 7, 7, true),
        (Op::VCmpxLeU64, 7, 7, true),
        (Op::VCmpxGtU64, 7, 7, false),
        (Op::VCmpxLgU64, 7, 6, true),
        (Op::VCmpxGeU64, 7, 7, true),
        // A high half one apart beats any low half, so this is not a compare
        // of two 32-bit words.
        (
            Op::VCmpxGtU64,
            0x0000_0001_0000_0000,
            0x0000_0000_ffff_ffff,
            true,
        ),
        (
            Op::VCmpxLtU64,
            0x0000_0000_ffff_ffff,
            0x0000_0001_0000_0000,
            true,
        ),
    ];
    for (op, a, b, want) in cases {
        assert_eq!(
            narrow64(op, a, b),
            if want { 0b1111 } else { 0 },
            "{} on ({a:#x}, {b:#x})",
            op.name()
        );
    }
}

#[test]
fn every_float_cmpx_row() {
    const NAN: u32 = 0x7fc0_0000;
    let (one_bits, two_bits) = (1.0f32.to_bits(), 2.0f32.to_bits());
    let cases = [
        (Op::VCmpxFF32, one_bits, two_bits, false),
        (Op::VCmpxTF32, one_bits, two_bits, true),
        (Op::VCmpxLtF32, one_bits, two_bits, true),
        (Op::VCmpxLtF32, two_bits, one_bits, false),
        (Op::VCmpxEqF32, one_bits, one_bits, true),
        (Op::VCmpxEqF32, one_bits, two_bits, false),
        (Op::VCmpxLeF32, one_bits, one_bits, true),
        (Op::VCmpxGtF32, two_bits, one_bits, true),
        (Op::VCmpxLgF32, one_bits, two_bits, true),
        (Op::VCmpxLgF32, one_bits, one_bits, false),
        (Op::VCmpxGeF32, one_bits, one_bits, true),
        (Op::VCmpxOF32, one_bits, two_bits, true),
        (Op::VCmpxUF32, one_bits, two_bits, false),
        (Op::VCmpxNgeF32, one_bits, one_bits, false),
        (Op::VCmpxNgeF32, one_bits, two_bits, true),
        (Op::VCmpxNgeF32, two_bits, one_bits, false),
        (Op::VCmpxNlgF32, one_bits, one_bits, true),
        (Op::VCmpxNlgF32, one_bits, two_bits, false),
        (Op::VCmpxNgtF32, one_bits, two_bits, true),
        (Op::VCmpxNleF32, two_bits, one_bits, true),
        (Op::VCmpxNleF32, one_bits, two_bits, false),
        (Op::VCmpxNeqF32, one_bits, two_bits, true),
        (Op::VCmpxNeqF32, one_bits, one_bits, false),
        (Op::VCmpxNltF32, two_bits, one_bits, true),
        (Op::VCmpxNltF32, one_bits, two_bits, false),
    ];
    for (op, a, b, want) in cases {
        assert_eq!(
            narrow(op, a, b),
            if want { 0b1111 } else { 0 },
            "{} on ({a:#x}, {b:#x})",
            op.name()
        );
    }
    // A NaN: every ordered row false, `u` and every `n` row true.
    for (op, want) in [
        (Op::VCmpxLtF32, false),
        (Op::VCmpxEqF32, false),
        (Op::VCmpxLeF32, false),
        (Op::VCmpxGtF32, false),
        (Op::VCmpxLgF32, false),
        (Op::VCmpxGeF32, false),
        (Op::VCmpxOF32, false),
        (Op::VCmpxUF32, true),
        (Op::VCmpxNgeF32, true),
        (Op::VCmpxNlgF32, true),
        (Op::VCmpxNgtF32, true),
        (Op::VCmpxNleF32, true),
        (Op::VCmpxNeqF32, true),
        (Op::VCmpxNltF32, true),
    ] {
        assert_eq!(
            narrow(op, NAN, one_bits),
            if want { 0b1111 } else { 0 },
            "{} with a NaN",
            op.name()
        );
        assert_eq!(
            narrow(op, one_bits, NAN),
            if want { 0b1111 } else { 0 },
            "{} with a NaN src1",
            op.name()
        );
    }
}

#[test]
fn every_opcode_answers_every_corpus_case() {
    // The completeness check the harness relies on: an opcode with no arm
    // behind it panics here rather than on the card, over the generated list.
    let list = cases(Lcg::seeded(), 8);
    for op in Op::ALL {
        for (index, case) in list.iter().enumerate() {
            let sources = case.sources();
            let operands = Operands::with(&sources)
                .exec(case.exec)
                .vcc(case.vcc)
                .scc(case.scc);
            let out = run_wave(*op, &operands, 32);
            // A value instruction writes no lane above a wave32's width, and a
            // mask instruction sets no bit for a lane the wave does not have.
            // `Outputs` carries the other fields at their initial value, so
            // only the one the Dest names is read.
            match op.info().dest {
                crate::op::Dest::Vgpr => {
                    for lane in 32..WAVE_LANES {
                        assert_eq!(
                            out.vector[lane],
                            sources[0].lanes[lane],
                            "{} case {index} wrote lane {lane}",
                            op.name()
                        );
                    }
                }
                crate::op::Dest::Vcc => {
                    assert_eq!(
                        out.vcc >> 32,
                        0,
                        "{} case {index} set a laneless VCC bit",
                        op.name()
                    );
                }
                crate::op::Dest::Exec => {
                    assert_eq!(
                        out.exec >> 32,
                        0,
                        "{} case {index} set a laneless EXEC bit",
                        op.name()
                    );
                }
                _ => {}
            }
        }
    }
}
