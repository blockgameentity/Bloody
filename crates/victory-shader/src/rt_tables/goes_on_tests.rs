//! [`super::goes_on`] on hand-made loops: the lanes of `s4` run a node test on v20..v30 and
//! commit where `v0 == 0`.

use std::collections::HashSet;

use super::goes_on::{Commits, independent};
use crate::ir;

const LIVE_IS_EXEC: u32 = 0xBE84_037E; // s_mov_b32 s4, exec_lo
const EXEC_IS_LIVE: u32 = 0xBEFE_0304; // s_mov_b32 exec_lo, s4
const TEST: [u32; 2] = [0xF198_9F01, 0x0000_2814]; // image_bvh_intersect_ray v40, v20.., s0
const CMP: u32 = 0x7D84_0080; // v_cmp_eq_u32 vcc, 0, v0
const KEEP: u32 = 0x020A_0D05; // v_cndmask_b32 v5, v5, v6, vcc
const POINTER: u32 = 0x0228_0D14; // v_cndmask_b32 v20, v20, v6, vcc
const EXTENT: u32 = 0x022E_0D17; // v_cndmask_b32 v23, v23, v6, vcc
const LEAVE: u32 = 0x8A04_6A04; // s_andn2_b32 s4, s4, vcc_lo
const REUSE: u32 = 0x7E0A_0280; // v_mov_b32 v5, 0
const USE: u32 = 0x7E28_0305; // v_mov_b32 v20, v5
const SAVE: u32 = 0xBE82_3C6A; // s_and_saveexec_b32 s2, vcc_lo
const BODY: u32 = 0x7E28_0306; // v_mov_b32 v20, v6
const OUTPUT: u32 = 0x7E0A_0306; // v_mov_b32 v5, v6
const RESTORE: u32 = 0xBEFE_0302; // s_mov_b32 exec_lo, s2
const RESTORE_OR: u32 = 0x887E_027E; // s_or_b32 exec_lo, exec_lo, s2
const OR_OTHER: u32 = 0x887E_087E; // s_or_b32 exec_lo, exec_lo, s8
const END: u32 = 0xBF81_0000;

/// The verdict on the loop with `effect` after its commit compare; `distance`: the word
/// whose value is the committed t.
fn follow(wave64: bool, head: [u32; 2], effect: &[u32], distance: Option<u32>) -> Result<(), String> {
    let mut words = head.to_vec();
    words.extend(TEST);
    words.push(CMP);
    words.extend(effect);
    // s_cmp_eq_u32 0, 0, then s_cbranch_scc1 back to the loop's first word
    words.push(0xBF06_8080);
    words.push(0xBF85_0000 | u32::from((effect.len() as u16 + 6).wrapping_neg()));
    words.push(END);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, wave64, 256).expect("builds");
    let end = 4 * (words.len() - 1);
    let walk: Vec<bool> = p.blocks.iter().map(|b| (4..end).contains(&b.offset)).collect();
    let entry = p.blocks.iter().position(|b| walk[p.blocks.iter().position(|x| x == b).unwrap()]).expect("the walk");
    let offset = |w: u32| 4 * words.iter().position(|&x| x == w).expect("in the body");
    let find = |o: usize| {
        let mut all = p.blocks.iter().enumerate();
        all.find_map(|(b, k)| k.insts.iter().position(|i| i.machine.offset == o).map(|i| (b, i))).expect("an instruction")
    };
    let test = find(offset(TEST[0]));
    let test = p.blocks[test.0].insts[test.1].name();
    assert!(test.starts_with("image_bvh"), "{test}: {:?}", p.blocks);
    let distances = distance.map(|w| {
        let (b, i) = find(offset(w));
        p.blocks[b].insts[i].writes[0].1
    });
    let commits = Commits { masks: HashSet::from([find(offset(CMP))]), distances: distances.into_iter().collect() };
    independent(&p, &walk, entry, &commits)
}

fn narrow(effect: &[u32]) -> Result<(), String> {
    follow(false, [LIVE_IS_EXEC, EXEC_IS_LIVE], effect, None)
}

#[test]
fn a_commit_that_only_keeps_values_leaves_the_walk_alone() {
    narrow(&[KEEP]).unwrap();
    narrow(&[SAVE, OUTPUT, RESTORE]).unwrap();
    narrow(&[SAVE, OUTPUT, RESTORE_OR, TEST[0], TEST[1]]).unwrap();
}

#[test]
fn a_commit_that_reaches_the_node_test_is_refused() {
    assert!(narrow(&[POINTER]).unwrap_err().contains("node test"));
    // Out of the live mask, so the next turn's EXEC is the commit's.
    assert!(narrow(&[LEAVE]).unwrap_err().contains("node test"));
    assert!(narrow(&[SAVE, BODY, RESTORE]).unwrap_err().contains("node test"));
    // EXEC not restored from what held it before.
    assert!(narrow(&[SAVE, OUTPUT, OR_OTHER, TEST[0], TEST[1]]).unwrap_err().contains("node test"));
}

#[test]
fn the_committed_t_may_clip_the_ray_and_nothing_else_may() {
    follow(false, [LIVE_IS_EXEC, EXEC_IS_LIVE], &[EXTENT], Some(EXTENT)).unwrap();
    assert!(narrow(&[EXTENT]).is_err());
}

#[test]
fn a_temporary_of_the_commit_reused_is_not_the_commit() {
    narrow(&[KEEP, REUSE, USE]).unwrap();
    // Without the reuse the value is the commit's.
    assert!(narrow(&[KEEP, USE]).is_err());
}

#[test]
fn a_branch_out_of_the_walk_on_the_commit_is_refused() {
    // s_cbranch_vccnz to the end, over the branch back
    assert!(narrow(&[0xBF87_0002]).unwrap_err().contains("branch out"));
}

#[test]
fn half_a_wave64_mask_is_not_followed_as_a_mask() {
    // s_mov_b64 s4, exec / exec, s4
    let head = [0xBE84_047E, 0xBEFE_0404];
    follow(true, head, &[KEEP], None).unwrap();
    // s_andn2_b64 s4, s4, vcc reaches the test; so does the half one.
    assert!(follow(true, head, &[0x8A84_6A04], None).is_err());
    assert!(follow(true, head, &[LEAVE], None).is_err());
}
