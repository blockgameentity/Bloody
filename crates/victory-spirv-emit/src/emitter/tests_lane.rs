//! The cross-lane instructions of a wave64 program, op by op: `v_readlane` is
//! a shuffle to an SGPR's lane and not a broadcast of the first active one,
//! and every DPP control the manual lists reaches a shuffle at all.

use victory_spirv::ops::Op;

use super::tests::{compute_module, count};
use super::tests_valu::{V0, smov, vop1, vop3};

/// `v_readlane_b32 s2, v0, s4` names lane `s4`: one
/// `OpGroupNonUniformShuffle` and no broadcast. It shared the
/// `v_readfirstlane_b32` arm, so it read the *first active* lane's word, and
/// lane 33 of a wave64 program came back as lane 0's.
#[test]
fn v_readlane_is_a_shuffle_to_the_lane_its_sgpr_names() {
    let mut words = smov(4, 33);
    words.extend(vop3(0x360, 2, [V0, 4, 0]));
    words.push(0xBF81_0000); // s_endpgm
    let module = compute_module(&words, 8);
    assert_eq!(
        count(&module, Op::GroupNonUniformShuffle),
        1,
        "one shuffle to lane s4"
    );
    assert_eq!(count(&module, Op::GroupNonUniformBroadcastFirst), 0);
}

/// `v_readfirstlane_b32` stays the broadcast: it names no lane, it takes the
/// lowest one EXEC enables.
#[test]
fn v_readfirstlane_is_a_broadcast() {
    let mut words = vop1(0x002, 2, V0);
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    assert_eq!(count(&module, Op::GroupNonUniformBroadcastFirst), 1);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
}

/// `v_mov_b32 v1, v2 row_shr:1`: the source index is selected, never
/// `lane - step`. That subtraction read a lane of the row *below* when the
/// source left the row, so the index is now `OpSelect`ed against the row's
/// first lane, and the write itself is selected against the old destination in
/// the lanes the control does not write.
#[test]
fn dpp_row_shr_does_not_emit_an_unguarded_subtract() {
    let mut words = Vec::new();
    // `v_mov_b32 v1, v0`: src0's field is `0xFA` (DPP16) so the real operand is
    // the next dword's low byte, which is `v0`. Both masks are all-ones, so
    // every lane is written and only the index select is on the module.
    words.push(0x7E00_0000 | 1 << 17 | 0x001 << 9 | 0xFA);
    words.push(0x111 << 8 | 0x0F << 24 | 0x0F << 28);
    words.push(0xBF81_0000); // s_endpgm
    let module = compute_module(&words, 8);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1, "one shuffle");
    // The bound predicate (`within < step`) is one select on the index and,
    // because the masks write every lane, nothing else needs selecting.
    let selects = count(&module, Op::Select);
    assert!(selects >= 1, "the index is selected, got {selects}");
}

/// With `bound_ctrl` set the same instruction still selects — the bounded
/// lane reads zero rather than the row's edge — and with the column masks
/// narrowed the lanes outside them are selected back to the old word.
#[test]
fn dpp_row_shl_selects_the_lanes_the_control_does_not_write() {
    let mut words = Vec::new();
    // `v_mov_b32 v1, v0 row_shl:2` with `row_mask:0x1` (only the wave's first
    // row of 16) and `bank_mask:0x5` (banks 0 and 2), `bound_ctrl` set.
    words.push(0x7E00_0000 | 1 << 17 | 0x001 << 9 | 0xFA);
    words.push(0x102 << 8 | 1 << 19 | 0x5 << 24 | 0x1 << 28);
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1);
    // One select zeroes the bounded lanes, one restores the old word outside
    // the row and bank masks.
    let selects = count(&module, Op::Select);
    assert!(
        selects >= 2,
        "bound and write masks both selected, got {selects}"
    );
}

/// `row_bcast15` (0x142) and `row_bcast31` (0x143) were not `dpp::known`, so a
/// DPP carrying either was dropped: the source was read as the lane's own
/// value, with no permutation and no refusal. Both are now permutations,
/// because neither depends on a host subgroup's width — `row_bcast15` reads
/// lane 15 of each of the wave's four rows and `row_bcast31` lane 31.
#[test]
fn dpp_row_broadcasts_are_known_controls() {
    for ctrl in [0x142u16, 0x143] {
        assert!(super::dpp::known(ctrl), "ctrl {ctrl:#05x} is a permutation");
    }
    // The controls that are deliberately not known: DPP16 has no encoding
    // above 0x16f, and an unknown one still refuses rather than guesses.
    assert!(!super::dpp::known(0x0FF0));
}

fn try_compute(words: &[u32], vgprs: u16) -> Result<Vec<u8>, crate::Error> {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    let program = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    crate::driver::translate_program(&program).map(|t| t.spirv)
}

/// On a 32-lane host (NVIDIA RTX), `v_readlane_b32 s3, v8, 63` in a wave64
/// compute shader (`CS_DefragHeap_ComputeRelocations`, `#ff50dc44dd404070`)
/// would read past `SubgroupSize` and spin forever in a loop waiting for lane
/// 63. `lane_past_host_wave` must refuse it by name.
#[test]
fn v_readlane_of_lane_63_refused_on_wave32_host() {
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    // `v_readlane_b32 s3, v8, 63` (VOP3 0x360, src0=v8 (0x108), src1=inline 63 (0xbf)).
    words.extend(vop3(0x360, 3, [V0 + 8, 128 + 63, 0]));
    words.push(0xBF81_0000); // s_endpgm
    let err = try_compute(&words, 8).expect_err("lane 63 must be refused on wave32");
    victory_shader::emit::set_host_max_wave(0);
    let msg = err.to_string();
    assert!(
        msg.contains("v_readlane_b32 of lane 63 on a host of 32-lane waves"),
        "unexpected error: {msg}"
    );
}

/// Lanes 0..31 stay inside one host subgroup on a 32-lane GPU and still
/// translate cleanly to `OpGroupNonUniformShuffle`.
#[test]
fn v_readlane_of_lane_31_allowed_on_wave32_host() {
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    // `v_readlane_b32 s3, v8, 31` (inline 31 = 128 + 31).
    words.extend(vop3(0x360, 3, [V0 + 8, 128 + 31, 0]));
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1);
}

/// `v_writelane_b32` targeting lane >= 32 is likewise refused on a 32-lane host.
#[test]
fn v_writelane_of_lane_32_refused_on_wave32_host() {
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    // `v_writelane_b32 v8, s3, 32` (VOP3 0x361, vdst=8, src0=s3, src1=inline 32).
    words.extend(vop3(0x361, 8, [3, 128 + 32, 0]));
    words.push(0xBF81_0000);
    let err = try_compute(&words, 8).expect_err("lane 32 writelane must be refused");
    victory_shader::emit::set_host_max_wave(0);
    let msg = err.to_string();
    assert!(
        msg.contains("v_writelane_b32 of lane 32 on a host of 32-lane waves"),
        "unexpected error: {msg}"
    );
}

/// A dynamic SGPR lane index (`v_readlane_b32 s2, v0, s4`) masks to 31 on a
/// 32-lane host so `OpGroupNonUniformShuffle` can never receive an OOB index.
#[test]
fn v_readlane_dynamic_sgpr_masks_to_host_lanes() {
    victory_shader::emit::set_host_max_wave(32);
    let mut words = smov(4, 33);
    words.extend(vop3(0x360, 2, [V0, 4, 0]));
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1);
    let parsed = victory_spirv::parse::parse(&module).expect("valid SPIR-V");
    let has_31 = parsed
        .iter()
        .any(|inst| inst.op == Op::Constant as u32 && inst.operands.get(2) == Some(&31));
    assert!(has_31, "expected lane mask constant 31 on 32-lane host");
}
