//! The cross-lane permutations at 64 lanes: what a wave64 program reads where
//! a 32-lane host would read its own half, from the ISA manual.

use crate::lane::{dpp_writes, dpp8, dpp16, first_active, permlanex16, quad_perm, readlane, swizzle};
use crate::op::Op;
use crate::reg::{Lanes, WAVE_LANES};
use crate::run::{Operands, Source, run_wave};

/// Lane `n` holds `0x100 + n`, so a wrong source lane is a wrong value and not
/// just a wrong bit.
fn counting() -> Lanes {
    let mut values = [0u32; WAVE_LANES];
    for (lane, value) in values.iter_mut().enumerate() {
        *value = 0x100 + lane as u32;
    }
    values
}

fn counting_source() -> Source {
    Source::pair_of(&counting(), &[0; WAVE_LANES])
}

/// The lanes `from..to` read, as a list.
fn reads(ctrl: u16, from: usize, to: usize) -> Vec<usize> {
    (from..to)
        .map(|n| dpp16(ctrl, n, false).expect("this control writes every lane"))
        .collect()
}

// --- ds_swizzle_b32 ---------------------------------------------------------

/// `offset:0x8039` is quad mode with selectors 1,2,3,0: lane `n` of a quad
/// reads lane `n+1` of it, wrapping at the quad's end. A 64-lane wave has
/// sixteen quads, and the last one permutes exactly as the first.
#[test]
fn swizzle_quad_mode_permutes_inside_every_quad_of_a_64_lane_wave() {
    assert_eq!(
        (0..4).map(|n| swizzle(0x8039, n)).collect::<Vec<_>>(),
        vec![1, 2, 3, 0]
    );
    assert_eq!(
        (60..64).map(|n| swizzle(0x8039, n)).collect::<Vec<_>>(),
        vec![61, 62, 63, 60]
    );
    // The mode bit is what makes it quad mode: 0x0039 is bitmask mode with the
    // same low byte (`and`=0x19, `or`=1, `xor`=0) and answers something else.
    assert_eq!(swizzle(0x0039, 0), 1);
    assert_eq!(swizzle(0x0039, 31), 25);
}

/// `offset:0x041f` is bitmask mode with `and`=0x1f, `or`=0, `xor`=1: every lane
/// reads the lane below it xor 1, inside its group of 32. Lane 32 reads lane
/// 33 and not lane 1 — the group base is kept, so a wave64 wave does not fold
/// its two halves together.
#[test]
fn swizzle_bitmask_mode_stays_inside_the_lane_32_lane_group() {
    assert_eq!(swizzle(0x041F, 0), 1);
    assert_eq!(swizzle(0x041F, 31), 30);
    assert_eq!(swizzle(0x041F, 32), 33);
    assert_eq!(swizzle(0x041F, 63), 62);
    // `and`=0x1f, `or`=0, `xor`=0 is the identity, whole wave; `and`=0 is the
    // broadcast of lane 0 of each group instead, which is the same three
    // fields with one of them empty.
    for n in 0..64 {
        assert_eq!(swizzle(0x001F, n), n);
        assert_eq!(swizzle(0x0000, n), n & !31);
    }
}

// --- DPP16 ------------------------------------------------------------------

/// `quad_perm` control 0x39 (selectors 1,2,3,0) at 64 lanes: sixteen quads.
#[test]
fn dpp_quad_perm_permutes_every_quad_of_a_64_lane_wave() {
    assert_eq!(reads(0x0039, 0, 8), vec![1, 2, 3, 0, 5, 6, 7, 4]);
    assert_eq!(dpp16(0x0039, 63, false), Some(60));
    // A quad never crosses a row of 16, so lane 15 stays inside its quad.
    assert_eq!(dpp16(0x0039, 15, false), Some(12));
    assert_eq!(quad_perm(0x39, 44), 45);
}

/// `row_bcast15` (0x142) reads lane 15 of each row: four rows in a wave64
/// wave, so lanes 32-47 see lane 47's value and not lane 15's.
#[test]
fn dpp_row_bcast15_broadcasts_lane_15_of_each_of_the_four_rows() {
    assert_eq!(reads(0x142, 0, 16), vec![15; 16]);
    assert_eq!(reads(0x142, 16, 32), vec![31; 16]);
    assert_eq!(reads(0x142, 32, 48), vec![47; 16]);
    assert_eq!(reads(0x142, 48, 64), vec![63; 16]);
}

/// `row_bcast31` (0x143) reads lane 31 of the wave: in a 64-lane wave that is
/// the last lane of the *low half*, so all 64 lanes see lane 31's value. It is
/// the one permutation where a 31 is a lane and not a group size.
#[test]
fn dpp_row_bcast31_broadcasts_lane_31_of_the_whole_wave() {
    assert_eq!(reads(0x143, 0, 64), vec![31; 64]);
    // And the value lane 31 holds is its own, not lane 63's.
    let out = run_wave(
        Op::VMovB32,
        &Operands::with(&[counting_source()]).exec(u64::MAX),
        64,
    );
    assert_eq!(out.vector[31], 0x100 + 31);
}

/// `row_share` (0x15n) gives every lane of a row lane `n` of it, and
/// `row_xmask` (0x16n) lane `n ^ mask`; both keep the row's lane numbers.
#[test]
fn dpp_row_share_and_xmask_keep_the_row_a_lane_is_in() {
    assert_eq!(reads(0x150, 32, 36), vec![32; 4]);
    assert_eq!(reads(0x153, 48, 52), vec![51; 4]);
    // `row_xmask` with a mask of zero is the identity; with 1 it swaps
    // neighbouring lanes inside the row, and lane 32 is not lane 33.
    assert_eq!(dpp16(0x160, 33, false), Some(33));
    assert_eq!(dpp16(0x161, 33, false), Some(32));
    assert_eq!(dpp16(0x161, 34, false), Some(35));
    assert_eq!(dpp16(0x161, 32, false), Some(33));
}

/// A `row_shl`/`row_shr` whose source leaves the row writes nothing, and one
/// that stays reads its neighbour: the boundary is the row's, not the wave's.
#[test]
fn dpp_row_shift_stops_at_the_row_boundary() {
    assert_eq!(dpp16(0x101, 3, false), Some(4));
    assert_eq!(dpp16(0x101, 15, false), None);
    assert_eq!(dpp16(0x101, 63, false), None);
    assert_eq!(dpp16(0x111, 4, false), Some(3));
    assert_eq!(dpp16(0x111, 16, false), None);
    assert_eq!(dpp16(0x111, 63, false), Some(62));
    // `row_ror` wraps, so it writes every lane.
    assert_eq!(dpp16(0x121, 16, false), Some(31));
    assert_eq!(dpp16(0x121, 63, false), Some(62));
    // An unknown control is not a permutation at all.
    assert_eq!(dpp16(0x0FF0, 0, false), None);
    assert_eq!(dpp16(0x0FF0, 0, true), None);
}

/// With `bound_ctrl` set the shift writes every lane, and a lane whose source
/// left the row reads the row's clamped edge — lane 15 of it for `row_shl:1`,
/// lane 0 of it for `row_shr:1` — which the caller zeroes. At 64 lanes that is
/// four rows of 16, and lane 63 is in the last one.
#[test]
fn dpp_row_shift_with_bound_ctrl_reads_the_row_edge() {
    // `row_shl:1`: lanes 15, 31, 47, 63 read lane 15 of their own row.
    assert_eq!(dpp16(0x101, 15, true), Some(15));
    assert_eq!(dpp16(0x101, 31, true), Some(31));
    assert_eq!(dpp16(0x101, 47, true), Some(47));
    assert_eq!(dpp16(0x101, 63, true), Some(63));
    // The lanes that stay inside the row are unaffected by the flag.
    for n in (0..64).filter(|n| n & 15 != 15) {
        assert_eq!(dpp16(0x101, n, true), dpp16(0x101, n, false));
    }
    // `row_shr:1`: lanes 0, 16, 32, 48 read lane 0 of their own row.
    assert_eq!(dpp16(0x111, 0, true), Some(0));
    assert_eq!(dpp16(0x111, 16, true), Some(16));
    assert_eq!(dpp16(0x111, 32, true), Some(32));
    assert_eq!(dpp16(0x111, 48, true), Some(48));
    assert_eq!(dpp16(0x111, 1, true), Some(0));
    for n in (0..64).filter(|n| n & 15 != 0) {
        assert_eq!(dpp16(0x111, n, true), dpp16(0x111, n, false));
    }
    // A shift whose source leaves the row by two lanes clamps the same way.
    assert_eq!(dpp16(0x102, 14, true), Some(15));
    assert_eq!(dpp16(0x102, 13, true), Some(15));
    assert_eq!(dpp16(0x102, 30, true), Some(31));
    assert_eq!(dpp16(0x112, 17, true), Some(16));
    // A shift of zero has no encoding of its own: 0x100 and 0x110 are outside
    // every arm, so neither control is a permutation with the flag either.
    assert_eq!(dpp16(0x100, 63, true), None);
    assert_eq!(dpp16(0x110, 63, true), None);
}

/// The masks decide which rows and banks a DPP writes: four rows of 16 and
/// four banks of 4 across a 64-lane wave.
#[test]
fn dpp_row_and_bank_masks_cover_four_rows_of_a_64_lane_wave() {
    assert!(dpp_writes(0b1111, 0b1111, 63));
    assert!(!dpp_writes(0b0111, 0b1111, 48));
    assert!(dpp_writes(0b1000, 0b1111, 48));
    // Lane 33 is in bank 0 (`33 >> 2 & 3`), lane 34 in bank 0 too, lane 32 in
    // bank 0, lane 36 in bank 1.
    assert!(!dpp_writes(0b1111, 0b0010, 33));
    assert!(dpp_writes(0b1111, 0b0001, 33));
    assert!(!dpp_writes(0b1111, 0b0001, 36));
}

/// A DPP8 selector's group is eight lanes and never crosses a row of 16.
#[test]
fn dpp8_groups_of_eight_stay_inside_their_row() {
    // Every selector is 3: lane `n` reads lane 3 of its group of eight.
    let sel = (0..8).fold(0u32, |acc, n| acc | 3 << (3 * n));
    let mut expected = vec![3; 8];
    expected.extend(vec![11; 8]);
    assert_eq!((0..16).map(|n| dpp8(sel, n)).collect::<Vec<_>>(), expected);
    assert_eq!(dpp8(sel, 40), 43);
    assert_eq!(dpp8(sel, 63), 59);
}

// --- v_readlane / v_readfirstlane ------------------------------------------

/// `v_readlane_b32` reads the lane its SGPR names, and in a wave64 program
/// that is a lane above 31: the low half is not a stand-in for the wave.
#[test]
fn readlane_reads_a_lane_above_31() {
    assert_eq!(readlane(33), 33);
    assert_eq!(readlane(0x21), 33);
    assert_eq!(readlane(63), 63);
    let out = run_wave(
        Op::VReadlaneB32,
        &Operands::with(&[counting_source(), Source::of(33)]),
        64,
    );
    assert_eq!(out.scalar, 0x100 + 33);
    let out = run_wave(
        Op::VReadlaneB32,
        &Operands::with(&[counting_source(), Source::of(63)]),
        64,
    );
    assert_eq!(out.scalar, 0x100 + 63);
}

/// A `v_readlane` whose index is 32 or more in a 32-lane wave has no lane to
/// read; the interpreter answers the lane's word and says so here, so a wave32
/// surprise is a written decision rather than an accident.
#[test]
fn readlane_of_lane_33_in_a_32_lane_wave_is_the_32_lane_word() {
    let out = run_wave(
        Op::VReadlaneB32,
        &Operands::with(&[counting_source(), Source::of(33)]),
        32,
    );
    assert_eq!(out.scalar, 0x100 + 33);
}

/// `v_readfirstlane_b32` reads the lowest lane EXEC selects: with the low half
/// disabled that is a lane above 31.
#[test]
fn readfirstlane_takes_the_lowest_active_lane_above_31() {
    assert_eq!(first_active(u64::MAX), 0);
    assert_eq!(first_active(1 << 40), 40);
    assert_eq!(first_active(0xFFFF_FFFF_0000_0000), 32);
    let out = run_wave(
        Op::VReadfirstlaneB32,
        &Operands::with(&[counting_source()]).exec(1 << 40),
        64,
    );
    assert_eq!(out.scalar, 0x100 + 40);
}

// --- ballot and exec-mask width --------------------------------------------

/// A compare's mask is the wave's ballot: 64 bits, and bits 32-63 are the
/// lanes a 32-wide lowering would have folded onto 0-31.
#[test]
fn a_compare_ballots_all_64_lanes() {
    let source = counting_source();
    let out = run_wave(
        Op::VCmpGeU32,
        &Operands::with(&[source, Source::of(0x120)]),
        64,
    );
    assert_eq!(
        out.vcc, 0xFFFF_FFFF_0000_0000,
        "lanes 32-63 compare >= 0x120"
    );
    let out = run_wave(
        Op::VCmpLtU32,
        &Operands::with(&[source, Source::of(0x120)]),
        64,
    );
    assert_eq!(out.vcc, 0x0000_0000_FFFF_FFFF);
}

/// A ballot under a partial EXEC keeps the bits of the lanes that did not
/// execute, and a `v_cmpx_*` narrows EXEC to the same mask.
#[test]
fn a_ballot_under_a_partial_exec_keeps_its_lanes() {
    let source = counting_source();
    let exec = 0xFFFF_0000_FFFF_0000u64;
    // `n > 16`, inside the lanes EXEC selects.
    let expected = 0xFFFF_FFFF_FFFE_0000u64 & exec;
    let out = run_wave(
        Op::VCmpGtU32,
        &Operands::with(&[source, Source::of(0x110)]).exec(exec),
        64,
    );
    assert_eq!(out.vcc, expected);
    let narrowed = run_wave(
        Op::VCmpxGtU32,
        &Operands::with(&[source, Source::of(0x110)]).exec(exec),
        64,
    );
    assert_eq!(narrowed.exec, expected);
}

/// `v_mbcnt_lo_u32_b32`/`v_mbcnt_hi_u32_b32` count a *mask*'s set bits below
/// the lane: the low word covers lanes 0-31, the high word 32-63, so the pair
/// composes a full 64-lane popcount and neither is a dword truncation.
#[test]
fn mbcnt_counts_a_64_lane_mask_below_the_lane() {
    // Low mask has bit 0 set; lane 31 sees 1 set bit below it.
    let out_lo = run_wave(
        Op::VMbcntLoU32B32,
        &Operands::with(&[Source::of(0x0000_0001), Source::of(0)]).lane(31),
        64,
    );
    assert_eq!(
        out_lo.vector[31], 1,
        "one set bit of the low word below lane 31"
    );
    // High mask `a = 0x0000_0008` places bit 3 at lane 35; lane 40 sees 1 set bit,
    // and chaining `b = 5` adds (not ORs) to yield 6.
    let out_hi = run_wave(
        Op::VMbcntHiU32B32,
        &Operands::with(&[Source::of(0x0000_0008), Source::of(5)]).lane(40),
        64,
    );
    assert_eq!(out_hi.vector[40], 6);
}

/// Every test above is 64 lanes wide, and the register file is that wide: a
/// lane above 31 is a lane, not an alias.
#[test]
fn the_wave_is_64_lanes_wide() {
    assert_eq!(WAVE_LANES, 64);
    let values = counting();
    assert_eq!(values[63], 0x100 + 63);
    assert_ne!(values[0], values[32]);
}

// --- v_permlanex16_b32 -------------------------------------------------------

/// Each lane reads the opposite row of its 32-lane half, at the selector's
/// position: selectors `0x76543210` / `0xfedcba98` are the identity, `-1` is
/// lane 15 of the other row for every lane, and the pairs are (0,1) and (2,3).
#[test]
fn permlanex16_swaps_rows_inside_each_32_lane_half() {
    for lane in 0..64usize {
        assert_eq!(permlanex16(0x7654_3210, 0xfedc_ba98, lane), (lane ^ 16), "identity {lane}");
        assert_eq!(permlanex16(!0, !0, lane), ((lane ^ 16) & !15) | 15, "all 15s {lane}");
        assert_eq!(permlanex16(0, 0, lane), (lane ^ 16) & !15, "all 0s {lane}");
    }
    assert_eq!(permlanex16(!0, !0, 40), 63);
    let out = run_wave(
        Op::VPermlanex16B32,
        &Operands::with(&[counting_source(), Source::of(!0), Source::of(!0)]),
        64,
    );
    assert_eq!(out.vector[40], 0x100 + 63);
}
