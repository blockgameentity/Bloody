//! [`super::holding_entry`] where the entry lanes are those a loop before E kept.

use super::holding_entry;
use crate::ir::{self, Reg};

const EXEC: u32 = 126;

/// `s_mov_b32 s<d>, <s>`.
fn mov(d: u32, s: u32) -> u32 {
    0xBE80_0300 | d << 16 | s
}

/// Whether s20 = EXEC | s58 holds the entry lanes; `inside`: it is made anew each round of
/// the loop, whose lanes of the round before are the ones that leave it.
fn holds(inside: bool) -> bool {
    // s_or_b32 s20, exec_lo, s58
    let or = 0x8000_0000 | 0x10 << 23 | 20 << 16 | 58 << 8 | EXEC;
    let mut words = vec![mov(30, EXEC)];
    if !inside {
        words.push(or);
    }
    let head = words.len();
    if inside {
        words.push(or);
    }
    words.extend([mov(31, 30), mov(30, 20)]);
    // s_cbranch_scc1 back to the head
    words.push(0xBF85_0000 | u32::from(((words.len() - head + 1) as u16).wrapping_neg()));
    words.extend([mov(EXEC, 31), 0xBF82_0000]);
    let entry = 4 * words.len();
    words.extend([mov(40, 20), 0xBF81_0000]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let e = p.blocks.iter().position(|b| b.offset == entry).expect("E starts a block");
    let w: Vec<bool> = (0..p.blocks.len()).map(|b| b == e).collect();
    holding_entry(&p, &w, e, [Reg::S(20)].into_iter()) == [Reg::S(20)]
}

#[test]
fn a_loop_phi_is_not_followed_against_a_mask_made_in_the_loop() {
    assert!(holds(false));
    assert!(!holds(true));
}

#[test]
fn an_or_of_two_other_masks_is_not_taken_to_hold_the_lanes() {
    // s_or_b32 s20, s57, s58 and, the lanes in one side, s_or_b32 s20, exec_lo, s58
    for (side, held) in [(57, false), (EXEC, true)] {
        let words = [0x8000_0000 | 0x10 << 23 | 20 << 16 | 58 << 8 | side, 0xBF82_0000, mov(40, 20), 0xBF81_0000];
        let code: Vec<u8> = words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 256).expect("builds");
        let e = p.blocks.iter().position(|b| b.offset == 8).expect("E starts a block");
        let w: Vec<bool> = (0..p.blocks.len()).map(|b| b == e).collect();
        assert_eq!(holding_entry(&p, &w, e, [Reg::S(20)].into_iter()) == [Reg::S(20)], held, "side {side}");
    }
}
