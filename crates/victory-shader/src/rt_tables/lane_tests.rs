//! The per-lane part of the check on hand-made programs: lanes with `v0 == 0` run the walk
//! (one block writing v5), the others skip it.

use super::body::Range;
use super::flow::{Cut, check};
use super::types::{Ends, Body, Commit, Meaning, Site, Tmin};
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

static SITE: Site = Site { entry: 0x14, exit: 0x18, test: 0x14, ..PLAIN };

const PLAIN: Site = Site {
    entry: 0,
    exit: 0,
    test: 0,
    bottom: None,
    ray: [10, 11, 12, 13, 14, 15, 16],
    view: 0,
    roots: &[],
    flags: 0,
    mask: 0xff, mask_reg: None,
    tmin: Tmin::Const(0.0),
    outputs: &[],
    loads: &[],
    body: None,
    pair: None,
    ends: Ends::Proven,
    limits: &[],
};

/// The verdict on the walk followed by `after`.
fn verdict(after: &[u32]) -> Result<(), String> {
    verdict_in(false, SAVE, after)
}

fn verdict_in(wave64: bool, save: u32, after: &[u32]) -> Result<(), String> {
    let mut words = LOAD_VIEW.to_vec();
    words.extend([CMP, save, SKIP, WALK]);
    words.extend(after);
    words.push(END);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, wave64, 256).expect("builds");
    let walk = p.blocks.iter().map(|b| b.offset == SITE.entry).collect();
    check(&p, &[Cut { site: &SITE, walk, body: None }])
}

// The wave64 forms of SAVE, OTHERS and ALL.
const SAVE64: u32 = 0xBE82_246A; // s_and_saveexec_b64 s[2:3], vcc
const OTHERS64: u32 = 0x8AFE_7E02; // s_andn2_b64 exec, s[2:3], exec
const ALL64: u32 = 0xBEFE_0402; // s_mov_b64 exec, s[2:3]
const HALF_OTHER: u32 = 0xBE83_0308; // s_mov_b32 s3, s8

fn wide(after: &[u32]) -> Result<(), String> {
    verdict_in(true, SAVE64, after)
}

#[test]
fn a_wave64_wave_is_split_by_its_pairs() {
    wide(&[OTHERS64, READ]).unwrap();
    wide(&[WRITE, ALL64, READ]).unwrap();
    assert!(wide(&[READ]).is_err());
    assert!(wide(&[ALL64, READ]).is_err());
}

#[test]
fn a_wave64_mask_half_written_is_refused() {
    // The `_b32` forms leave the upper lanes as they were.
    assert!(wide(&[OTHERS, READ]).is_err());
    // The saved pair's high dword replaced before it is used.
    assert!(wide(&[HALF_OTHER, OTHERS64, READ]).is_err());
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

const WALK2: u32 = 0x7E0C_0281; // v_mov_b32 v6, 1
const SKIP_BODY: u32 = 0xBF88_0005; // s_cbranch_execz over the second walk
const LOAD_MASK: [u32; 2] = [0xF400_0200, 0xFA00_0000]; // s_load_dword s8, s[0:1], 0
const AS_LOADED: u32 = 0xBEFE_0308; // s_mov_b32 exec_lo, s8

static SECOND: Site = Site { entry: 0x20, exit: 0x34, test: 0x20, ..PLAIN };

/// The first walk, then `lanes`, then a second walk whose body reads `v5` under a mask the
/// walk loaded: nothing in the code ties that mask to the lanes that entered it.
fn body_read(lanes: u32) -> Result<(), String> {
    let mut words = LOAD_VIEW.to_vec();
    words.extend([CMP, SAVE, SKIP, WALK, lanes, SKIP_BODY, WALK2]);
    words.extend(LOAD_MASK);
    words.extend([AS_LOADED, READ, ALL, END]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let at = |o| p.blocks.iter().position(|b| b.offset == o).expect("block");
    let walk = |o| (0..p.blocks.len()).map(|b| b == at(o)).collect::<Vec<bool>>();
    let second = at(SECOND.entry);
    let body = Range { c: (second, 3), j: (second, 4), blocks: walk(SECOND.entry), compare: (0, 0) };
    let cuts = [
        Cut { site: &SITE, walk: walk(SITE.entry), body: None },
        Cut { site: &SECOND, walk: walk(SECOND.entry), body: Some(body) },
    ];
    check(&p, &cuts)
}

#[test]
fn a_body_runs_only_in_lanes_that_entered_its_walk() {
    body_read(OTHERS).unwrap();
}

#[test]
fn a_body_may_not_read_what_an_earlier_walk_left_in_its_own_lanes() {
    let why = body_read(ALL).expect_err("must be refused");
    assert!(why.contains("V(5)"), "{why}");
}

/// Two walks in a row, the second entered under a mask the first one loaded. Its body reads
/// `v5`, which the first walk wrote and only the second's query gives.
fn candidate_read(candidates: &'static [(u8, Meaning)]) -> Result<(), String> {
    let mut words = LOAD_VIEW.to_vec();
    words.extend([CMP, SAVE, 0xBF88_0004, WALK]);
    words.extend(LOAD_MASK);
    words.extend([AS_LOADED, WALK2, READ, END]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let at = |o| p.blocks.iter().position(|b| b.offset == o).expect("block");
    let walk = |o| (0..p.blocks.len()).map(|b| b == at(o)).collect::<Vec<bool>>();
    let second = at(0x24);
    let body = Body { c: 0x28, j: 0x2c, decision: 7, commit: Commit::Eq(0), candidates, loads: &[] };
    let site = Site { entry: 0x24, exit: 0x2c, test: 0x24, body: Some(body), ..PLAIN };
    let range = Range { c: (second, 1), j: (second, 2), blocks: walk(0x24), compare: (0, 0) };
    let cuts = [
        Cut { site: &SITE, walk: walk(SITE.entry), body: None },
        Cut { site: &site, walk: walk(0x24), body: Some(range) },
    ];
    check(&p, &cuts)
}

#[test]
fn a_body_finds_its_candidate_registers_written_by_its_query() {
    candidate_read(&[(5, Meaning::Zero)]).unwrap();
}

#[test]
fn a_register_that_is_no_candidate_is_not_written_for_a_body() {
    let why = candidate_read(&[]).expect_err("must be refused");
    assert!(why.contains("V(5)"), "{why}");
}

const KEEP: u32 = 0xBE8A_037E; // s_mov_b32 s10, exec_lo
const NOT_KEPT: u32 = 0x8A7E_0A02; // s_andn2_b32 exec_lo, s2, s10
const KEPT: u32 = 0xBEFE_030A; // s_mov_b32 exec_lo, s10
const READ6: u32 = 0x7E0E_0306; // v_mov_b32 v7, v6

/// The skipping lanes run a second walk whose body, under a loaded mask, has the candidate
/// register `v6`; then `lanes` read it.
fn candidate_after(lanes: u32) -> Result<(), String> {
    let mut words = LOAD_VIEW.to_vec();
    words.extend([CMP, SAVE, SKIP, WALK, OTHERS, KEEP, 0xBF88_0005, WALK2]);
    words.extend(LOAD_MASK);
    words.extend([AS_LOADED, READ, lanes, READ6, END]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let at = |o| p.blocks.iter().position(|b| b.offset == o).expect("block");
    let walk = |o| (0..p.blocks.len()).map(|b| b == at(o)).collect::<Vec<bool>>();
    let second = at(0x24);
    let body = Body { c: 0x34, j: 0x38, decision: 7, commit: Commit::Eq(0), candidates: &[(6, Meaning::Zero)], loads: &[] };
    let site = Site { entry: 0x24, exit: 0x38, test: 0x24, body: Some(body), ..PLAIN };
    let range = Range { c: (second, 3), j: (second, 4), blocks: walk(0x24), compare: (0, 0) };
    let cuts = [
        Cut { site: &SITE, walk: walk(SITE.entry), body: None },
        Cut { site: &site, walk: walk(0x24), body: Some(range) },
    ];
    check(&p, &cuts)
}

#[test]
fn a_candidate_register_is_untouched_in_lanes_that_never_entered_the_walk() {
    candidate_after(NOT_KEPT).unwrap();
}

#[test]
fn a_candidate_register_may_not_be_read_outside_its_body_by_the_lanes_that_entered() {
    let why = candidate_after(KEPT).expect_err("must be refused");
    assert!(why.contains("V(6)"), "{why}");
}

const CMP1: u32 = 0x7D84_0280; // v_cmp_eq_u32 vcc, 0, v1
const SAVE12: u32 = 0xBE8C_3C6A; // s_and_saveexec_b32 s12, vcc_lo
const AS_CMP: u32 = 0xBEFE_036A; // s_mov_b32 exec_lo, vcc_lo
const AS_BODY: u32 = 0xBEFE_030C; // s_mov_b32 exec_lo, s12

/// A walk whose body, under a loaded mask, writes `v5` in the lanes of a compare behind a
/// branch that skips the write where there are none; then `lanes` read it.
fn body_branch(lanes: u32) -> Result<(), String> {
    let mut words = LOAD_VIEW.to_vec();
    words.extend([CMP, SAVE, SKIP, WALK, ALL, 0xBF88_000A, WALK2]);
    words.extend(LOAD_MASK);
    words.extend([AS_LOADED, CMP1, SAVE12, SKIP, WRITE, lanes, READ, ALL, END]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let at = |o| p.blocks.iter().position(|b| b.offset == o).expect("block");
    let (second, write, join) = (at(0x20), at(0x3c), at(0x40));
    let walk: Vec<bool> = (0..p.blocks.len()).map(|b| [second, write, join].contains(&b)).collect();
    let body = Range { c: (second, 3), j: (join, 2), blocks: walk.clone(), compare: (0, 0) };
    let first = (0..p.blocks.len()).map(|b| b == at(SITE.entry)).collect();
    let cuts = [
        Cut { site: &SITE, walk: first, body: None },
        Cut { site: &SECOND, walk, body: Some(body) },
    ];
    check(&p, &cuts)
}

#[test]
fn a_bodys_skipped_block_is_skipped_only_where_no_lane_would_write() {
    body_branch(AS_CMP).unwrap();
}

#[test]
fn a_bodys_lanes_outside_the_branch_still_hold_what_they_held() {
    let why = body_branch(AS_BODY).expect_err("must be refused");
    assert!(why.contains("V(5)"), "{why}");
}

const FIRST: u32 = 0x7E28_0505; // v_readfirstlane_b32 s20, v5
const IF_ANY: u32 = 0xBF88_0001; // s_cbranch_execz over one word
const NONE: u32 = 0xBEFE_0380; // s_mov_b32 exec_lo, 0
const SAVE_EXEC: u32 = 0xBE9A_037E; // s_mov_b32 s26, exec_lo
const RESTORE: u32 = 0xBEFE_031A; // s_mov_b32 exec_lo, s26

#[test]
fn the_first_lane_of_a_mask_that_is_not_empty_is_one_of_its_lanes() {
    verdict(&[OTHERS, IF_ANY, FIRST]).unwrap();
    // Saved where it held a lane, and set back.
    verdict(&[OTHERS, 0xBF88_0004, SAVE_EXEC, NONE, RESTORE, FIRST]).unwrap();
}

#[test]
fn the_first_lane_may_be_any_where_the_mask_may_be_empty_or_holds_walk_lanes() {
    refused(&[OTHERS, FIRST]);
    refused(&[ALL, IF_ANY, FIRST]);
    // Set anew after the branch.
    refused(&[OTHERS, 0xBF88_0002, OTHERS, FIRST]);
    // Saved where it may be empty.
    refused(&[OTHERS, SAVE_EXEC, NONE, RESTORE, FIRST]);
    // The saved mask written over.
    refused(&[OTHERS, 0xBF88_0005, SAVE_EXEC, 0xBE9A_0380, NONE, RESTORE, FIRST]);
}

const SAVE_INNER: u32 = 0xBE9B_037E; // s_mov_b32 s27, exec_lo
const RESTORE_INNER: u32 = 0xBEFE_031B; // s_mov_b32 exec_lo, s27

/// Two loops, each saving EXEC, narrowing it and setting `back`; then a read.
fn nested(back: u32) -> [u32; 9] {
    [OTHERS, SAVE_EXEC, SAVE_INNER, SHRINK, RESTORE_INNER, again(3), back, again(6), READ]
}

#[test]
fn a_mask_only_carried_round_loops_is_the_mask_that_went_in() {
    verdict(&nested(RESTORE)).unwrap();
}

#[test]
fn a_loop_that_sets_another_mask_is_refused() {
    refused(&nested(ALL));
}
