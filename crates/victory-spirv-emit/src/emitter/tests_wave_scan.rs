//! `wave_scan.rs`: which programs are the console's whole-wave prefix sum, and which are not.
//! What the replacement computes is checked in `archdiff/tests_wave_scan.rs`.

use victory_shader::ir;

use super::tests_valu::{V0, vop1};
use super::wave_scan::WaveScan;

/// `CS_GenerateShaderBinOffsets` (`fc788bafe4e1a25e`): the sum of `v5` over the lanes of EXEC
/// before this one, in `v2`; `v1` and `v3` are scratch, `s10` holds the lower half's total.
pub(super) const SCAN: [u32; 28] = [
    0xBE82_25C1, // 0: s_or_saveexec_b64 s[2:3], -1
    0xD501_0001, 0x000A_0A80, // 1: v_cndmask_b32 v1, 0, v5, s[2:3]
    0x7E04_0301, // 3: v_mov_b32 v2, v1
    0x4A04_04FA, 0xFF09_1102, // 4: v_add_nc_u32 v2, v2, v2 row_shr:1 bound_ctrl:1
    0x4A04_04FA, 0xFF01_1202, // 6: row_shr:2
    0x4A04_04FA, 0xFF01_1402, // 8: row_shr:4
    0x4A04_04FA, 0xFF01_1802, // 10: row_shr:8
    0xBEFE_03FF, 0xFFFF_0000, // 12: s_mov_b32 exec_lo, 0xffff0000
    0xBEFF_03FF, 0xFFFF_0000, // 14: s_mov_b32 exec_hi, 0xffff0000
    0xD778_4803, 0x0305_8302, // 16: v_permlanex16_b32 v3, v2, -1, -1 fi:1
    0x4A04_0503, // 18: v_add_nc_u32 v2, v3, v2
    0xD760_000A, 0x0001_3F02, // 19: v_readlane_b32 s10, v2, 31
    0xBEFE_0380, // 21: s_mov_b32 exec_lo, 0
    0xBEFF_03C1, // 22: s_mov_b32 exec_hi, -1
    0x4A04_040A, // 23: v_add_nc_u32 v2, s10, v2
    0xBEFE_03C1, // 24: s_mov_b32 exec_lo, -1
    0xBEFF_03C1, // 25: s_mov_b32 exec_hi, -1
    0x4C04_0302, // 26: v_sub_nc_u32 v2, v2, v1
    0xBEFE_0402, // 27: s_mov_b64 exec, s[2:3]
];

/// Whether the plan replaces anything in `words`, every block being uniform or none.
fn replaced(words: &[u32], uniform: bool) -> bool {
    let mut words = words.to_vec();
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ir = ir::build(&code, true, 16).expect("it decodes");
    !WaveScan::find(&ir, &vec![uniform; ir.blocks.len()]).is_empty()
}

/// `SCAN` with one word changed.
fn with(at: usize, word: u32) -> Vec<u32> {
    let mut words = SCAN.to_vec();
    assert_ne!(words[at], word);
    words[at] = word;
    words
}

#[test]
fn the_wave_scan_of_the_title_is_found() {
    assert!(replaced(&SCAN, true));
}

#[test]
fn a_wave_scan_some_invocation_may_miss_is_left_alone() {
    assert!(!replaced(&SCAN, false));
}

#[test]
fn a_wave_scan_with_any_step_changed_is_left_alone() {
    for (what, at, word) in [
        ("EXEC is not made whole", 0, 0xBE82_2480), // s_and_saveexec_b64 s[2:3], 0
        ("masked-off lanes add -1", 2, 0x000A_0AC1),
        ("the masked-off lanes come from another mask", 2, 0x0012_0A80), // s[4:5]
        ("the sum starts from another register", 3, 0x7E04_0305),
        ("the first shift is by 2", 5, 0xFF09_1202),
        ("the first shift is to the left", 5, 0xFF09_0102),
        ("a shift leaves a row out", 7, 0x7F01_1202),
        ("a shift leaves a bank out", 7, 0xF701_1202),
        ("lane 16 is not in the cross-row mask", 13, 0xFFFE_0000),
        ("lane 32 is in the cross-row mask", 15, 0xFFFF_0001),
        ("the permlane may not read masked-off lanes", 16, 0xD778_4003),
        ("the permlane reads lane 0 of the row", 17, 0x0301_0102),
        ("the lane read is not of lane 31", 20, 0x0001_3D02),
        ("the low total is added in the low half too", 21, 0xBEFE_03C1),
        ("the high half does not get the low total", 22, 0xBEFF_0380),
        ("another scalar is added", 23, 0x4A04_040B),
        ("the last step misses the low half", 24, 0xBEFE_0380),
        ("another value is taken off", 26, 0x4C04_0102),
    ] {
        assert!(!replaced(&with(at, word), true), "{what}");
    }
}

#[test]
fn a_wave_scan_with_a_step_missing_is_left_alone() {
    for steps in [4..6, 6..8, 8..10, 10..12, 18..19, 23..24, 26..27] {
        let mut words = SCAN.to_vec();
        words.drain(steps.clone());
        assert!(!replaced(&words, true), "without words {steps:?}");
    }
}

/// The permlane's register is no longer written, so nothing may read it afterwards.
#[test]
fn a_wave_scan_whose_scratch_is_read_later_is_left_alone() {
    let read = vop1(1, 8, V0 + 3); // v_mov_b32 v8, v3
    assert!(!replaced(&[SCAN.as_slice(), &read].concat(), true));
    // The second scan's permlane keeps the first one's word in the lanes outside its mask.
    assert!(!replaced(&[SCAN.as_slice(), &SCAN, &read].concat(), true));
}

/// A second scan reads the first one's scratch only as the lanes its partial write keeps.
#[test]
fn a_wave_scan_whose_scratch_is_only_overwritten_is_found() {
    assert!(replaced(&[SCAN.as_slice(), &SCAN].concat(), true));
    // Every lane written before the read: v_mov_b32 v3, 0 with EXEC whole.
    let mut words = SCAN.to_vec();
    words.pop();
    words.extend(vop1(1, 3, 128));
    assert!(replaced(&words, true));
}
