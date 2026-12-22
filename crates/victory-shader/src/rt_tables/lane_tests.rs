//! The per-lane part of the check on hand-made programs: lanes with `v0 == 0` run the walk
//! (one block writing v5), the others skip it.

use super::flow::{Cut, check};
use super::types::{Site, Tmin};
use crate::ir;

const LOAD_VIEW: [u32; 2] = [0xF408_0100, 0xFA00_0000]; // s_load_dwordx4 s[4:7], s[0:1], 0
const CMP: u32 = 0x7D84_0080; // v_cmp_eq_u32 vcc, 0, v0
const SAVE: u32 = 0xBE82_3C6A; // s_and_saveexec_b32 s2, vcc_lo
const SKIP: u32 = 0xBF88_0001; // s_cbranch_execz over the walk
const WALK: u32 = 0x7E0A_0281; // v_mov_b32 v5, 1
const OTHERS: u32 = 0x8A7E_7E02; // s_andn2_b32 exec_lo, s2, exec_lo: the lanes that skipped
const ALL: u32 = 0xBEFE_0302; // s_mov_b32 exec_lo, s2
const READ: u32 = 0x7E0E_0305; // v_mov_b32 v7, v5
const WRITE: u32 = 0x7E0A_0280; // v_mov_b32 v5, 0
const END: u32 = 0xBF81_0000;

/// `s_cbranch_scc1` back over `words` words.
fn again(words: u16) -> u32 {
    0xBF85_0000 | u32::from((words + 1).wrapping_neg())
}

static SITE: Site = Site {
    entry: 0x14,
    exit: 0x18,
    test: 0x14,
    bottom: None,
    ray: [10, 11, 12, 13, 14, 15, 16],
    view: 0,
    roots: &[],
    flags: 0,
    mask: 0xff,
    tmin: Tmin::Const(0.0),
    outputs: &[],
    loads: &[],
    body: None,
    pair: None,
};

/// The verdict on the walk followed by `after`.
fn verdict(after: &[u32]) -> Result<(), String> {
    let mut words = LOAD_VIEW.to_vec();
    words.extend([CMP, SAVE, SKIP, WALK]);
    words.extend(after);
    words.push(END);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let walk = p.blocks.iter().map(|b| b.offset == SITE.entry).collect();
    check(&p, &[Cut { site: &SITE, walk, body: None }])
}

fn refused(after: &[u32]) {
    let why = verdict(after).expect_err("must be refused");
    assert!(why.contains("V(5)"), "{why}");
}

#[test]
fn a_lane_that_skipped_the_walk_may_read_what_it_writes() {
    verdict(&[OTHERS, READ]).unwrap();
}

#[test]
fn a_lane_that_ran_the_walk_may_not() {
    refused(&[READ]);
    refused(&[ALL, READ]);
}

#[test]
fn the_walk_lanes_overwriting_it_ends_it_for_all() {
    verdict(&[WRITE, ALL, READ]).unwrap();
    // The other lanes overwriting it ends nothing of the walk's.
    refused(&[OTHERS, WRITE, ALL, READ]);
}

#[test]
fn a_loop_whose_mask_stays_among_the_skipping_lanes_is_let_through() {
    verdict(&[OTHERS, READ, again(1)]).unwrap();
}

#[test]
fn a_loop_whose_later_turn_adds_walk_lanes_is_refused() {
    // The first turn reads with the skipping lanes, the next with all.
    refused(&[OTHERS, READ, ALL, again(2)]);
}

#[test]
fn a_lane_the_wave_carries_through_a_write_still_holds_what_it_held() {
    // The other lanes write under their EXEC, a branch to the end if there are none; then
    // every lane reads. The walk's lanes went through the write with EXEC off.
    refused(&[OTHERS, 0xBF88_0003, WRITE, ALL, READ]);
}

const SHRINK: u32 = 0x877E_6A7E; // s_and_b32 exec_lo, exec_lo, vcc_lo
const GROW: u32 = 0x887E_027E; // s_or_b32 exec_lo, exec_lo, s2
const WHILE_EXEC: u32 = 0xBF89_FFFD; // s_cbranch_execnz two words back

#[test]
fn a_loop_whose_mask_only_shrinks_stays_among_the_lanes_it_began_with() {
    verdict(&[OTHERS, READ, SHRINK, WHILE_EXEC]).unwrap();
}

#[test]
fn a_loop_whose_mask_grows_is_refused() {
    refused(&[OTHERS, READ, GROW, again(2)]);
}
