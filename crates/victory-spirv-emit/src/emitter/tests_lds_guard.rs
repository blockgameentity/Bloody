//! `VICTORY_LDS_NO_SKIP`: LDS phases under one lane guard of a straight-line block
//! (`lds_barrier_splits_guard`). The guard is closed, the barrier emitted, the guard opened again.
//! `sr_denoising:CS_TemporalResolve1_Alpha` (d2c255927b75aa6f), block 0.

use victory_shader::native::NativeProgram;
use victory_spirv::ops::Op;

use super::tests::count;
use super::tests_lds_no_skip::{missed, module, program, sums};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_CBRANCH_VCCZ: u32 = 0xBF86_0000;
const S_AND_SAVEEXEC_S0_VCC: u32 = 0xBE80_246A;
const S_AND_SAVEEXEC_S2_VCC: u32 = 0xBE82_246A;
const S_MOV_EXEC_S2: u32 = 0xBEFE_0402;
const V_CMP_EQ_VCC_0_V0: u32 = 0x7D84_0080;
const V_MOV_V1_0: u32 = 0x7E02_0280;
const V_MOV_V2_0: u32 = 0x7E04_0280;
const V_MOV_V5_0: u32 = 0x7E0A_0280;
const DS_WRITE_V1_V2: [u32; 2] = [0xD800_0000 | 0x0D << 18, 0x0000_0201];
/// `ds_or_b32 v1, v0`: the thread id into the word.
const DS_OR_V1_V0: [u32; 2] = [0xD800_0000 | 0x0A << 18, 0x0000_0001];
const DS_READ_V3_V1: [u32; 2] = [0xD800_0000 | 0x36 << 18, 0x0300_0001];

/// `v_cmp_gt_u32 vcc, n, v0`: the lanes below `n`.
fn lanes_below(n: u32) -> u32 {
    0x7D88_0000 | (128 + n)
}

/// `if (lane < n) { lds = 0; lds |= lane; v3 = lds }` by EXEC alone, no branch: one guard.
fn one_guard(n: u32) -> Vec<u32> {
    let mut w = vec![lanes_below(n), S_AND_SAVEEXEC_S0_VCC];
    w.extend([DS_WRITE_V1_V2, DS_OR_V1_V0, DS_READ_V3_V1].concat());
    w
}

fn whole(body: &[u32]) -> NativeProgram {
    let mut w = vec![V_MOV_V1_0, V_MOV_V2_0];
    w.extend(body);
    w.push(S_ENDPGM);
    program(&w, [64, 1, 1])
}

/// Two barriers with the switch, none without; every lane of the group meets both (24 of them are outside
/// the guard), and lanes 0..40 read the OR of all 40 ids.
fn ordered_by_two_barriers(p: &NativeProgram) {
    victory_shader::emit::set_host_max_wave(32);
    assert_eq!(count(&module(p, false), Op::ControlBarrier), 0, "today's module");
    assert_eq!(count(&module(p, true), Op::ControlBarrier), 2);
    let (off, _) = sums(p, false, 32);
    assert!(off[..40].iter().any(|&v| v != 63), "the race this is about: {off:?}");
    let (on, notes) = sums(p, true, 32);
    assert!(missed(&notes).is_empty(), "{notes:?}");
    assert_eq!(on[..40], [63; 40]);
}

#[test]
fn phases_under_one_guard_get_a_barrier_between_two_selections() {
    ordered_by_two_barriers(&whole(&one_guard(40)));
}

/// The real program's shape: lane 0 writes under its own guard, a VALU instruction opens the next guard,
/// and the `ds_or` finds it open.
#[test]
fn a_guard_opened_before_the_atomic_is_closed_for_the_barrier() {
    let mut body = vec![V_CMP_EQ_VCC_0_V0, S_AND_SAVEEXEC_S2_VCC];
    body.extend(DS_WRITE_V1_V2);
    body.extend([S_MOV_EXEC_S2, lanes_below(40), S_AND_SAVEEXEC_S0_VCC, V_MOV_V5_0]);
    body.extend([DS_OR_V1_V0, DS_READ_V3_V1].concat());
    ordered_by_two_barriers(&whole(&body));
}

/// Only some lanes reach the block: a barrier there would never be released.
#[test]
fn one_guard_inside_a_divergent_arm_gets_no_barrier() {
    victory_shader::emit::set_host_max_wave(32);
    let arm = one_guard(3);
    let mut body = vec![lanes_below(7), S_CBRANCH_VCCZ | arm.len() as u32];
    body.extend(&arm);
    let p = whole(&body);
    let on = module(&p, true);
    assert_eq!(count(&on, Op::ControlBarrier), 0);
    assert!(on == module(&p, false));
}

/// Accesses of one kind are one phase: the guard stays open.
#[test]
fn one_phase_under_one_guard_keeps_its_module() {
    victory_shader::emit::set_host_max_wave(32);
    let mut body = vec![lanes_below(40), S_AND_SAVEEXEC_S0_VCC];
    body.extend([DS_OR_V1_V0, DS_OR_V1_V0].concat());
    let p = whole(&body);
    assert!(module(&p, true) == module(&p, false));
}
