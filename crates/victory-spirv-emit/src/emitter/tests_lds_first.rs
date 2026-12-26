//! `VICTORY_LDS_NO_SKIP`: a branch on a `v_readfirstlane_b32` the exact plan exchanges goes one way for the
//! whole workgroup (`lds_no_skip::exchanged_first`), so LDS phases behind it get their barriers.
//! `vfx_proj_decal_vbuffer:CS_ProjDecalReduceClassification_Vectorized` (679f9d1bb02f1622).

use victory_shader::native::NativeProgram;

use super::lds_no_skip::uniform_blocks;
use super::tests_lds_no_skip::{missed, planned, program, straight, sums};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_CBRANCH_SCC0: u32 = 0xBF84_0000;
const S_CBRANCH_VCCZ: u32 = 0xBF86_0000;
/// `v_mov_b32` v1 = 0, v2 = 0, v4 = 1.
const START: [u32; 3] = [0x7E02_0280, 0x7E04_0280, 0x7E08_0281];
const V_READFIRSTLANE_S2_V0: u32 = 0x7E04_0500;
const V_READFIRSTLANE_S2_V6: u32 = 0x7E04_0506;
const V_MOV_V6_S6: u32 = 0x7E0C_0206;
const S_MEMTIME_S6: [u32; 2] = [0xF490_0180, 0xFA00_0000];
const S_CMP_EQ_S2_0: u32 = 0xBF06_8002;

/// `head; if (s2 == 0) { lds = 0; lds += 1; v3 = lds }`.
fn behind(head: &[u32]) -> Vec<u32> {
    let body = straight();
    let mut w = head.to_vec();
    w.extend([S_CMP_EQ_S2_0, S_CBRANCH_SCC0 | body.len() as u32]);
    w.extend(body);
    w
}

fn whole(body: &[u32]) -> NativeProgram {
    let mut w = START.to_vec();
    w.extend(body);
    w.push(S_ENDPGM);
    program(&w, [64, 1, 1])
}

/// Whether the block that holds the LDS accesses counts as uniform.
fn lds_block_uniform(p: &NativeProgram) -> bool {
    let (ir, st) = planned(p);
    let holds = |b: &victory_shader::ir::Block| b.insts.iter().any(|i| i.name().starts_with("ds_"));
    let at = ir.blocks.iter().position(holds).expect("an LDS block");
    uniform_blocks(p, &ir, &st)[at]
}

#[test]
fn phases_behind_an_exchanged_first_lane_read_are_ordered() {
    let p = whole(&behind(&[V_READFIRSTLANE_S2_V0]));
    assert!(lds_block_uniform(&p));
    assert!(sums(&p, false, 32).0.iter().any(|&v| v != 64), "the race this is about");
    let (on, notes) = sums(&p, true, 32);
    assert!(missed(&notes).is_empty(), "{notes:?}");
    assert_eq!(on, vec![64; 64]);
}

/// `s_cbranch_vccz` asks the console wave. The exact plan, which the lane read brings, exchanges that
/// answer, so the arm is the whole workgroup's (lanes 0..6 alone hold the bit) and its phases are ordered.
#[test]
fn a_first_lane_read_behind_a_wave_test_is_the_whole_groups() {
    let arm = behind(&[V_READFIRSTLANE_S2_V0]);
    // `v_cmp_gt_u32 vcc, 7, v0`.
    let mut w = vec![0x7D88_0000 | (128 + 7), S_CBRANCH_VCCZ | arm.len() as u32];
    w.extend(arm);
    let p = whole(&w);
    assert!(lds_block_uniform(&p));
    let (on, notes) = sums(&p, true, 32);
    assert!(missed(&notes).is_empty(), "{notes:?}");
    assert_eq!(on, vec![64; 64]);
}

/// The read of a `v_mov` copy is no exchange, it is the SGPR: here a clock, each half's own.
#[test]
fn a_first_lane_read_of_a_tainted_copy_stays_tainted() {
    let mut head = S_MEMTIME_S6.to_vec();
    head.extend([V_MOV_V6_S6, V_READFIRSTLANE_S2_V6]);
    assert!(!lds_block_uniform(&whole(&behind(&head))));
}
