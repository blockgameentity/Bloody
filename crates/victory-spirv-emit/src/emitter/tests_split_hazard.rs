//! Split-wave hazards (`split_hazard.rs`): a wave64 program on a 32-lane host
//! records each cross-lane read that can see one host subgroup only, says
//! whether its operand is wave-uniform, and `VICTORY_SPLIT_STRICT=1` refuses
//! the lane-varying ones by name. This is the unit gate on *silent* hazards:
//! a lane-varying `v_readfirstlane_b32` is either recorded (and refused under
//! the switch) or the test fails.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::split_hazard::{SplitHazard, collect};
use super::tests_valu::{V0, V1, smov, vop1};

const S_ENDPGM: u32 = 0xBF81_0000;

fn program(words: &[u32]) -> NativeProgram {
    // These tests are about the recorder; the exact exchange (`lane_exact.rs`) answers a
    // 64-invocation workgroup's readfirstlane without a hazard, so it is off here.
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LANE_EXACT", "0") };
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        // Thread id x in v0.
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn hazards(words: &[u32], host: u32) -> (bool, Vec<SplitHazard>) {
    let p = program(words);
    collect(|| victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(&p).is_ok()))
}

/// `v_readfirstlane_b32 s2, v0` of the thread id.
fn lane_varying() -> Vec<u32> {
    let mut w = vop1(0x002, 2, V0);
    w.push(S_ENDPGM);
    w
}

/// `s_mov_b32 s4, 7; v_mov_b32 v1, s4; v_readfirstlane_b32 s2, v1`.
fn uniform() -> Vec<u32> {
    let mut w = smov(4, 7);
    w.extend(vop1(0x001, 1, 4));
    w.extend(vop1(0x002, 2, V1));
    w.push(S_ENDPGM);
    w
}

#[test]
fn a_lane_varying_readfirstlane_is_a_recorded_hazard() {
    let (ok, seen) = hazards(&lane_varying(), 32);
    assert!(ok, "translates without the switch");
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert_eq!((seen[0].kind, seen[0].uniform), ("readfirstlane", false));
}

#[test]
fn a_uniform_readfirstlane_is_recorded_as_uniform() {
    // The recorder, not the lane-free proof (`lane_free.rs`), is under test.
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_READFIRST_PURE", "0") };
    let (_, seen) = hazards(&uniform(), 32);
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert!(seen[0].uniform, "{seen:?}");
}

/// A read of a chain of SGPRs and constants is lane free: no exchange, so no hazard to record.
#[test]
fn a_lane_free_readfirstlane_is_no_hazard() {
    let (ok, seen) = hazards(&uniform(), 32);
    assert!(ok && seen.is_empty(), "{seen:?}");
}

#[test]
fn a_64_lane_host_has_no_split_hazard() {
    assert!(hazards(&lane_varying(), 64).1.is_empty());
}

#[test]
fn strict_refuses_the_lane_varying_one_and_names_it() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_SPLIT_STRICT", "1") };
    let p = program(&lane_varying());
    let err = victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&p)).err().expect("refused");
    assert!(err.to_string().contains("VICTORY_SPLIT_STRICT"), "{err}");
    let p = program(&uniform());
    assert!(victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&p)).is_ok(), "a uniform one passes");
    unsafe { std::env::remove_var("VICTORY_SPLIT_STRICT") };
}
