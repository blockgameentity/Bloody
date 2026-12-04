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
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1, "one shuffle to lane s4");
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
