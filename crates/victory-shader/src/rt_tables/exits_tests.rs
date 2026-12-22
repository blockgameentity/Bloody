//! [`super::exits`] and [`super::limits`] on a hand-made walk: the loop from E pops its
//! stack under the mask s20 and runs a bottom level loop under the mask s7; X follows.

use super::exits::check;
use super::limits::{Limit, found};
use crate::ir::{self, Reg, VCC};

const TOP: [u32; 2] = [0xF198_9F01, 0x0000_2814];
const BOTTOM: [u32; 2] = [0xF198_9F01, 0x0000_283C];
const EXEC: u32 = 126;
/// The constant 1.
const ONE: u32 = 129;

/// `s_andn2_b32 s<d>, s<d>, <mask>`.
fn drop_of(d: u32, mask: u32) -> u32 {
    0x8000_0000 | 0x14 << 23 | d << 16 | mask << 8 | d
}

/// `s_cmpk_<op>_i32 s<s>, <imm>`.
fn cmpk(op: u32, s: u32, imm: u32) -> u32 {
    0xB000_0000 | op << 23 | s << 16 | imm
}

/// `s_cmp_eq_u32 s50, s51`, of which nothing is known.
const ANY: u32 = 0xBF00_0000 | 6 << 16 | 51 << 8 | 50;
/// `s_cmp_lt_i32 s41, 1`: the stack is empty.
const EMPTY_STACK: u32 = 0xBF00_0000 | 4 << 16 | ONE << 8 | 41;
/// `v_cmp_eq_u32 vcc, v4, v5`: the commit select's mask.
const COMMIT: u32 = 0x7C00_0000 | 0xC2 << 17 | 5 << 9 | 260;

/// `v_cmp_gt_u32 vcc, <count>, v40` and `s_and_b32 s20, s20, vcc`: a lane at `count`
/// passes or more is dropped.
fn budget(count: u32) -> Vec<u32> {
    vec![0x7C00_0000 | 0xC4 << 17 | 40 << 9 | 255, count, 0x8000_0000 | 0x0E << 23 | 20 << 16 | 106 << 8 | 20]
}

/// A place of the walk: its end, the bottom level loop, or right after it.
#[derive(Default)]
struct Extra {
    /// Compares that leave the walk where SCC is set.
    leaves: Vec<u32>,
    bottom: Vec<u32>,
    top: Vec<u32>,
    /// The bottom loop's mask is never set.
    unentered: bool,
    /// The pop's mask is made from another register, not from EXEC.
    stranger: bool,
    /// The pop's mask is EXEC or 0 by a compare nothing is known of; `guarded`: the walk
    /// is skipped where it is 0.
    selected: bool,
    guarded: bool,
}

/// The exit rule's verdict on the walk with `extra`, and the limits found in it.
fn verdict(extra: &Extra) -> (Result<(), String>, Vec<Limit>) {
    // ds_read2_b32 v1, v2, v0 and v_and_b32 v1, s20, v1
    let mut body = vec![TOP[0], TOP[1], 0xD8DC_0000, 0x0100_0000, 0x1B << 25 | 1 << 17 | 1 << 9 | 20];
    if !extra.unentered {
        body.push(0xBE80_0300 | 7 << 16 | EXEC); // s_mov_b32 s7, exec_lo
    }
    body.push(0xBE80_0300 | 11 << 16 | EXEC); // s_mov_b32 s11, exec_lo
    let head = body.len();
    if !extra.unentered {
        body.push(0xBE80_0300 | EXEC << 16 | 7); // s_mov_b32 exec_lo, s7
    }
    body.extend(BOTTOM);
    body.push(0x7C00_0000 | 0x84 << 17 | 3 << 9 | ONE); // v_cmp_gt_i32 vcc, 1, v3
    body.push(0xBE80_3C00 | 10 << 16 | 106); // s_and_saveexec_b32 s10, vcc
    body.extend(&extra.bottom);
    body.push(drop_of(7, EXEC));
    body.push(0xBE80_0300 | EXEC << 16 | 10); // s_mov_b32 exec_lo, s10
    body.push(0xBF85_0000 | u32::from(((body.len() - head + 1) as u16).wrapping_neg()));
    body.push(0xBE80_0300 | EXEC << 16 | 11); // s_mov_b32 exec_lo, s11
    body.extend([COMMIT, drop_of(20, 106)]);
    body.extend(&extra.top);
    let mut branches = Vec::new();
    for &compare in &extra.leaves {
        body.push(compare);
        branches.push(body.len());
        body.push(0xBF85_0000); // s_cbranch_scc1 to X
    }
    body.push(0xBF82_0000 | u32::from(((body.len() + 1) as u16).wrapping_neg())); // s_branch E
    for at in branches {
        body[at] |= (body.len() - at - 1) as u32;
    }
    // s_mov_b32 s20, <exec_lo, or s55>
    let from = if extra.stranger { 55 } else { EXEC };
    let mut words = vec![0xBE80_0300 | 20 << 16 | from];
    let mut guard = None;
    if extra.selected {
        // s_cselect_b32 s56, exec_lo, 0 and s_and_b32 s20, s56, exec_lo
        words = vec![0x8000_0000 | 0x0A << 23 | 56 << 16 | 128 << 8 | EXEC];
        words.push(0x8000_0000 | 0x0E << 23 | 20 << 16 | EXEC << 8 | 56);
        if extra.guarded {
            words.push(0xBF00_0000 | 6 << 16 | 128 << 8 | 20); // s_cmp_eq_u32 s20, 0
            guard = Some(words.len());
            words.push(0xBF85_0000); // s_cbranch_scc1 to X
        }
    }
    words.push(0xBF82_0000); // s_branch to E
    let entry = 4 * words.len();
    words.extend(&body);
    let exit = 4 * words.len();
    words.push(0xBF81_0000);
    if let Some(at) = guard {
        words[at] |= (exit / 4 - at - 1) as u32;
    }
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let at = |test: [u32; 2]| entry + 4 * body.windows(2).position(|w| w == test).expect("a test");
    let block = |offset| p.blocks.iter().position(|b| b.offset == offset).expect("a block");
    let w: Vec<bool> = p.blocks.iter().map(|b| (entry..exit).contains(&b.offset)).collect();
    let commit = p
        .blocks
        .iter()
        .enumerate()
        .find_map(|(b, x)| Some((b, x.insts.iter().position(|i| i.name() == "v_cmp_eq_u32")?)))
        .expect("the commit");
    let x = p.blocks.iter().position(|b| b.offset == exit).unwrap_or(p.blocks.len());
    let commits = [(commit, Reg::S(VCC), true)];
    let result = check(&p, &w, (block(entry), x), (at(TOP), at(BOTTOM)), &commits);
    (result, found(&p, &w))
}

fn refusal(extra: Extra) -> String {
    verdict(&extra).0.expect_err("refused")
}

#[test]
fn an_empty_stack_a_commit_and_the_budget_may_end_the_walk() {
    let (result, limits) = verdict(&Extra { leaves: vec![EMPTY_STACK], top: budget(0xFFFF), ..Extra::default() });
    result.unwrap();
    assert!(matches!(limits[..], [Limit::Passes(_)]), "{limits:?}");
}

#[test]
fn the_stack_depth_guard_is_listed() {
    // s_cmpk_gt_i32 s40, 256
    let (_, limits) = verdict(&Extra { top: vec![cmpk(5, 40, 256)], ..Extra::default() });
    assert!(matches!(limits[..], [Limit::Depth(_)]), "{limits:?}");
}

#[test]
fn another_way_out_of_the_walk_is_refused() {
    let why = refusal(Extra { leaves: vec![ANY], ..Extra::default() });
    assert!(why.contains("can end at"), "{why}");
    // ... and so is a count that is no listed budget.
    let why = refusal(Extra { top: budget(100), ..Extra::default() });
    assert!(why.contains("may take a lane"), "{why}");
}

#[test]
fn a_lane_dropped_by_another_condition_is_refused_at_each_level() {
    for extra in [
        Extra { top: vec![drop_of(20, 52)], ..Extra::default() },
        Extra { bottom: vec![drop_of(20, 52)], ..Extra::default() },
        Extra { bottom: vec![drop_of(7, 52)], ..Extra::default() },
    ]
    .into_iter()
    .enumerate()
    {
        let why = verdict(&extra.1).0.err().unwrap_or_else(|| panic!("case {} passed", extra.0));
        assert!(why.contains("may take a lane"), "{why}");
    }
}

#[test]
fn a_bottom_loop_whose_mask_may_not_hold_the_lane_is_refused() {
    let why = refusal(Extra { unentered: true, ..Extra::default() });
    assert!(why.contains("out of the loop's mask"), "{why}");
}

#[test]
fn a_lane_that_may_be_missing_at_a_stack_pop_is_refused() {
    let why = refusal(Extra { stranger: true, ..Extra::default() });
    assert!(why.contains("at the stack pop"), "{why}");
}

#[test]
fn a_selected_pop_mask_counts_only_past_the_branch_that_skips_an_empty_one() {
    verdict(&Extra { selected: true, guarded: true, ..Extra::default() }).0.unwrap();
    let why = refusal(Extra { selected: true, ..Extra::default() });
    assert!(why.contains("at the stack pop"), "{why}");
}
