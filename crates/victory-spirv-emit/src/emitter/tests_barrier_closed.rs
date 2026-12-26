//! `VICTORY_BARRIER_CLOSED` (`barrier_flow`): an `s_barrier` behind a uniform branch inside a divergent
//! arm, run in the simulator as two 32-lane subgroups.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_shader::structure;

use super::barrier_flow::{BarrierFlow, classify};
use super::sim::{group, mem};
use super::tests::validate;

const S_BARRIER: u32 = 0xBF8A_0000;
const S_ENDPGM: u32 = 0xBF81_0000;
const V_MOV_V5_0: u32 = 0x7E0A_0280;
/// `s_cbranch_scc1 +1`, `+4`.
const S_CBRANCH_SCC1_1: u32 = 0xBF85_0001;
const S_CBRANCH_SCC1_4: u32 = 0xBF85_0004;

/// `s_cmp_eq_u32 s4, n`: the group id, one answer for the whole workgroup.
fn group_is(n: u32) -> u32 {
    0xBF06_8004 | n << 8
}

/// `if (outer) { if (group != 3) { s_barrier } v5 = 0 }`; `outer` is a test and a branch over 4 words.
fn nested(outer: [u32; 2]) -> NativeProgram {
    let words = [outer[0], outer[1], group_is(3), S_CBRANCH_SCC1_1, S_BARRIER, V_MOV_V5_0, S_ENDPGM];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        // 4 user SGPRs, the group id x in s4, the thread id x in v0.
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 11 | 1 << 7 | 4 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The outer arm is taken by lanes 0..7: `v_cmp_gt_u32 vcc, 7, v0; s_cbranch_vccz +4`.
fn in_a_divergent_arm() -> NativeProgram {
    nested([0x7D88_0087, 0xBF86_0004])
}

/// The outer arm is taken by the whole group, or by none of it.
fn in_a_uniform_arm() -> NativeProgram {
    nested([group_is(2), S_CBRANCH_SCC1_4])
}

fn set(name: &str, value: Option<&str>) {
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        match value {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
    }
}

fn flow(p: &NativeProgram) -> BarrierFlow {
    let ir = victory_shader::spill::build(p).expect("ir");
    let st = structure::structure(&ir).expect("structure");
    classify(p, &ir, &st)
}

/// The module, whether it is the state machine, and the simulator's notes of barriers some invocations miss.
fn run(p: &NativeProgram) -> (Vec<u8>, bool, Vec<String>) {
    victory_shader::emit::set_host_max_wave(32);
    let t = crate::driver::translate_program(p).expect("translates");
    if let Some(e) = validate(&t.spirv) {
        panic!("spirv-val failed: {e}");
    }
    let inv: Vec<_> = (0..64).map(|i| group::builtins(i, [64, 1, 1], [0, 0, 0], 32)).collect();
    let run = group::run_group(&t.spirv, &inv, 32, 32, &mut mem::NoMemory);
    let missed = run.notes.into_iter().filter(|n| n.starts_with("barrier")).collect();
    (t.spirv, t.machine, missed)
}

#[test]
fn a_barrier_in_a_divergent_arm_is_met_by_every_invocation_when_closed() {
    let p = in_a_divergent_arm();
    set("VICTORY_LDS_NO_SKIP", None);
    set("VICTORY_BARRIER_CLOSED", Some("0"));
    assert_eq!(flow(&p), BarrierFlow::Uniform);
    let (_, machine, missed) = run(&p);
    assert!(!machine);
    assert!(!missed.is_empty(), "the defect: 7 lanes wait, 57 have ended");

    set("VICTORY_BARRIER_CLOSED", Some("1"));
    assert_eq!(flow(&p), BarrierFlow::Divergent);
    let (_, machine, missed) = run(&p);
    assert!(machine);
    assert!(missed.is_empty(), "{missed:?}");
}

#[test]
fn a_barrier_in_nested_uniform_arms_keeps_its_module() {
    let p = in_a_uniform_arm();
    set("VICTORY_LDS_NO_SKIP", None);
    set("VICTORY_BARRIER_CLOSED", Some("0"));
    let (open, _, missed) = run(&p);
    assert!(missed.is_empty(), "{missed:?}");
    set("VICTORY_BARRIER_CLOSED", Some("1"));
    assert_eq!(flow(&p), BarrierFlow::Uniform);
    let (closed, machine, _) = run(&p);
    assert!(!machine);
    assert!(open == closed, "byte-identical");
}

/// Unset it follows `VICTORY_LDS_NO_SKIP`; `0` takes the two apart.
#[test]
fn unset_follows_the_lds_switch() {
    let p = in_a_divergent_arm();
    set("VICTORY_BARRIER_CLOSED", None);
    for (lds, want) in [(None, BarrierFlow::Uniform), (Some("1"), BarrierFlow::Divergent)] {
        set("VICTORY_LDS_NO_SKIP", lds);
        assert_eq!(flow(&p), want, "{lds:?}");
    }
    set("VICTORY_BARRIER_CLOSED", Some("0"));
    assert_eq!(flow(&p), BarrierFlow::Uniform);
}
