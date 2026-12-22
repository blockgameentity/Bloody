//! [`super::stop`] on hand-made loops: a block saving EXEC, then a loop that restores it from
//! the live mask `s4`, runs a "node test" and commits on `vcc`. A `v_mov_b32` stands for the
//! node test.

use std::collections::HashSet;

use super::stop::ends_at_commit;
use crate::ir::{self, Reg, VCC};

const LIVE_IS_EXEC: u32 = 0xBE84_037E; // s_mov_b32 s4, exec_lo
const EXEC_IS_LIVE: u32 = 0xBEFE_0304; // s_mov_b32 exec_lo, s4
const SAVE: u32 = 0xBE87_037E; // s_mov_b32 s7, exec_lo
const SAVE_OTHER: u32 = 0xBE87_0308; // s_mov_b32 s7, s8
const RESTORE: u32 = 0xBEFE_0307; // s_mov_b32 exec_lo, s7
const TEST: u32 = 0x7E12_0281; // v_mov_b32 v9, 1
const CMP: u32 = 0x7D84_0080; // v_cmp_eq_u32 vcc, 0, v0
const LEAVE: u32 = 0x8A04_6A04; // s_andn2_b32 s4, s4, vcc_lo
const LEAVE_EXEC: u32 = 0x8A04_7E04; // s_andn2_b32 s4, s4, exec_lo
const OTHER_MASK: u32 = 0x8A06_6A06; // s_andn2_b32 s6, s6, vcc_lo
const END: u32 = 0xBF81_0000;

/// Whether the loop of `body` (between `s4`'s setup and the branch back on SCC) ends a
/// lane's walk at its commit.
fn ends(body: &[u32]) -> bool {
    ends_in(false, [LIVE_IS_EXEC, EXEC_IS_LIVE], body)
}

fn ends_in(wave64: bool, head_words: [u32; 2], body: &[u32]) -> bool {
    let mut words = head_words.to_vec();
    words.extend(body);
    // s_cbranch_scc1 back to the loop's first word
    words.push(0xBF85_0000 | u32::from((body.len() as u16 + 2).wrapping_neg()));
    words.push(END);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, wave64, 256).expect("builds");
    let end = 4 * (words.len() - 1);
    let walk: Vec<bool> = p.blocks.iter().map(|b| (4..end).contains(&b.offset)).collect();
    let head = p.blocks.iter().position(|b| b.offset == 4).expect("the loop's head");
    let offset = |w: u32| 4 * words.iter().position(|&x| x == w).expect("in the body");
    let cmp = p
        .blocks
        .iter()
        .enumerate()
        .find_map(|(b, k)| k.insts.iter().position(|i| i.machine.offset == offset(CMP)).map(|i| (b, i)))
        .expect("the compare");
    ends_at_commit(&p, &walk, head, &HashSet::from([offset(TEST)]), &[(cmp, Reg::S(VCC), true)])
}

#[test]
fn a_lane_taken_out_of_the_live_mask_ends() {
    assert!(ends(&[TEST, CMP, LEAVE]));
}

#[test]
fn a_lane_left_in_the_live_mask_goes_on() {
    assert!(!ends(&[TEST, CMP, OTHER_MASK]));
}

#[test]
fn a_saved_exec_holds_the_committing_lane() {
    assert!(ends(&[SAVE, TEST, CMP, RESTORE, LEAVE_EXEC]));
    // The break: the restored mask is not one that held EXEC.
    assert!(!ends(&[SAVE_OTHER, TEST, CMP, RESTORE, LEAVE_EXEC]));
}

#[test]
fn wave64_masks_are_followed_as_pairs() {
    // s_mov_b64 s4, exec / exec, s4
    let head = [0xBE84_047E, 0xBEFE_0404];
    // s_andn2_b64 s4, s4, vcc ends; the other mask does not.
    assert!(ends_in(true, head, &[TEST, CMP, 0x8A84_6A04]));
    assert!(!ends_in(true, head, &[TEST, CMP, 0x8A86_6A06]));
    // Half the mask taken out proves nothing.
    assert!(!ends_in(true, head, &[TEST, CMP, LEAVE]));
    // s_mov_b64 s[8:9], exec, restored and taken out; the break: only the low dword saved.
    assert!(ends_in(true, head, &[0xBE88_047E, TEST, CMP, 0xBEFE_0408, 0x8A84_7E04]));
    // s_mov_b32 s8, exec_lo
    assert!(!ends_in(true, head, &[0xBE88_037E, TEST, CMP, 0xBEFE_0408, 0x8A84_7E04]));
}
