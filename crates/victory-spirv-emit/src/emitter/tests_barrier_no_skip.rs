//! `VICTORY_BARRIER_NO_SKIP` (`barrier_no_skip`): a mask skip over `s_barrier`s is given up where a wave
//! with no lane in EXEC may walk the body; everything unproved stays on the state machine.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;

use super::sim::{group, mem};
use super::tests::{count, validate};

const S_BARRIER: u32 = 0xBF8A_0000;
const S_ENDPGM: u32 = 0xBF81_0000;
const V_MOV_V1_0: u32 = 0x7E02_0280;
const V_CMP_EQ_VCC_0_V0: u32 = 0x7D84_0080;
const S_AND_SAVEEXEC_S0_VCC: u32 = 0xBE80_246A;
const S_MOV_EXEC_S0: u32 = 0xBEFE_0400;
const S_CBRANCH_EXECZ: u32 = 0xBF88_0000;
const S_CBRANCH_VCCZ: u32 = 0xBF86_0000;

/// Two console waves; only lane 0 passes `v0 == 0`, so the second wave's EXEC is empty.
const THREADS: [u32; 3] = [128, 1, 1];

/// `if (v0 == 0) { body }; tail; s_endpgm`, the skip jumping to `tail`.
fn skipped(body: &[u32], tail: &[u32]) -> NativeProgram {
    let mut words = vec![V_CMP_EQ_VCC_0_V0, S_AND_SAVEEXEC_S0_VCC, S_CBRANCH_EXECZ | body.len() as u32];
    words.extend(body);
    words.extend(tail);
    words.push(S_ENDPGM);
    program(&words)
}

fn program(words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        // 4 user SGPRs (s0..s3), thread id x in v0.
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 11 | 4 << 1, threads: THREADS }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The module with the switch at `value` (`None`: unset), valid.
fn module(p: &NativeProgram, value: Option<&str>) -> Vec<u8> {
    // SAFETY: nextest runs each test in its own process.
    match value {
        Some(v) => unsafe { std::env::set_var("VICTORY_BARRIER_NO_SKIP", v) },
        None => unsafe { std::env::remove_var("VICTORY_BARRIER_NO_SKIP") },
    }
    let spirv = crate::driver::translate_program(p).expect("translates").spirv;
    if let Some(err) = validate(&spirv) {
        panic!("spirv-val failed: {err}");
    }
    spirv
}

/// The switch changes nothing: the program is still the state machine it was.
fn refused(p: &NativeProgram, why: &str) {
    let off = module(p, None);
    assert_eq!(count(&off, Op::Switch), 1, "{why}: not on the machine to begin with");
    assert!(module(p, Some("1")) == off, "{why}: must be refused");
}

/// The matmul kernels' shape: nested saveexec/restore between two barriers.
fn matmul_shape() -> NativeProgram {
    skipped(
        &[
            V_MOV_V1_0,
            S_BARRIER,
            0xBE82_047E,           // s_mov_b64 s[2:3], exec
            0x7DA8_0081,           // v_cmpx_gt_u32 exec, 1, v0
            S_CBRANCH_EXECZ | 1,   // over the mov
            V_MOV_V1_0,
            0xBEFE_0402,           // s_mov_b64 exec, s[2:3]
            S_BARRIER,
            V_MOV_V1_0,
        ],
        &[],
    )
}

#[test]
fn a_mask_skip_over_barriers_to_the_end_is_structured() {
    let p = matmul_shape();
    for wave in [32, 64] {
        victory_shader::emit::set_host_max_wave(wave);
        assert_eq!(count(&module(&p, None), Op::Switch), 1, "the machine without the switch");
        let on = module(&p, Some("1"));
        assert_eq!(count(&on, Op::Switch), 0, "host {wave}: structured");
        assert_eq!(count(&on, Op::ControlBarrier), 2, "host {wave}: the program's own barriers only");
        // The second console wave has no lane in EXEC and must still arrive.
        let inv: Vec<_> = (0..THREADS[0]).map(|i| group::builtins(i, THREADS, [0; 3], wave)).collect();
        let run = group::run_group(&on, &inv, wave, wave as usize, &mut mem::NoMemory);
        assert!(run.notes.is_empty(), "host {wave}: {:?}", run.notes);
    }
}

#[test]
fn a_barrier_behind_a_second_lane_branch_is_refused() {
    let body = [V_CMP_EQ_VCC_0_V0, S_CBRANCH_VCCZ | 1, S_BARRIER, V_MOV_V1_0];
    refused(&skipped(&body, &[]), "the inner vccz still parts the workgroup");
}

#[test]
fn what_a_dead_wave_would_notice_is_refused() {
    // The outer mask restored in the body wakes the lanes of the dead wave.
    refused(&skipped(&[S_MOV_EXEC_S0, S_BARRIER, V_MOV_V1_0], &[]), "EXEC restored");
    // `s_mov_b32 s2, 1` in the body, `v_mov_b32 v1, s2` behind it.
    refused(&skipped(&[0xBE82_0381, S_BARRIER], &[0x7E02_0202]), "a scalar used after the body");
    // The console pairs the dead wave's barrier with the body's.
    refused(&skipped(&[S_BARRIER, V_MOV_V1_0], &[S_BARRIER]), "a barrier after the body");
}

#[test]
fn a_barrier_loop_in_the_body_is_refused() {
    let body = [
        0xBE84_0380, // s_mov_b32 s4, 0
        S_BARRIER,
        0x8004_8184, // s_add_u32 s4, s4, 1
        0xBF0A_0204, // s_cmp_lt_u32 s4, s2
        0xBF85_FFFC, // s_cbranch_scc1 -4 -> the barrier
    ];
    refused(&skipped(&body, &[]), "a loop");
}

#[test]
fn the_switch_off_is_the_old_module() {
    // Off by default, and `0` is off.
    let p = matmul_shape();
    let plain = module(&p, None);
    assert!(module(&p, Some("0")) == plain);
    assert!(module(&p, Some("1")) != plain, "the comparison can fail");
    // Barriers already in uniform flow are not touched either way: s_cmp_eq_u32 s2, 0; s_cbranch_scc1.
    let uniform = program(&[0xBF06_8002, 0xBF85_0001, V_MOV_V1_0, S_BARRIER, S_ENDPGM]);
    assert!(module(&uniform, Some("1")) == module(&uniform, None));
}

const S_CBRANCH_SCC0: u32 = 0xBF84_0000;
const S_CBRANCH_SCC1: u32 = 0xBF85_0000;

/// The module with the switch, and the simulator's notes of barriers some of the 128 invocations miss.
fn lifted(p: &NativeProgram) -> (Vec<u8>, Vec<String>) {
    victory_shader::emit::set_host_max_wave(32);
    let on = module(p, Some("1"));
    let inv: Vec<_> = (0..THREADS[0]).map(|i| group::builtins(i, THREADS, [0; 3], 32)).collect();
    let run = group::run_group(&on, &inv, 32, 32, &mut mem::NoMemory);
    (on, run.notes.into_iter().filter(|n| n.starts_with("barrier")).collect())
}

/// Every invocation meets every barrier, because the program stays on the machine.
fn left_on_the_machine(p: &NativeProgram, why: &str) {
    let (on, missed) = lifted(p);
    assert!(missed.is_empty(), "{why}: {missed:?}");
    assert_eq!(count(&on, Op::Switch), 1, "{why}");
    refused(p, why);
}

/// `before; if (v0 == 0) { s_barrier; body }`, group id x in s4.
fn behind(before: &[u32], body: &[u32]) -> NativeProgram {
    let mut w = before.to_vec();
    w.extend([V_CMP_EQ_VCC_0_V0, S_AND_SAVEEXEC_S0_VCC, S_CBRANCH_EXECZ | (body.len() + 1) as u32, S_BARRIER]);
    w.extend(body);
    w.push(S_ENDPGM);
    super::tests_lds_no_skip::program(&w, THREADS)
}

/// `if (lane) { if (group == 0) { s_barrier } }`: the inner branch is uniform, its arm is one lane's.
#[test]
fn a_barrier_behind_a_uniform_branch_in_a_lanes_arm_is_refused() {
    let inner = [super::tests_lds_holes::s_cmp_eq(4, 0), S_CBRANCH_SCC0 | 1, S_BARRIER, V_MOV_V1_0];
    let mut body = vec![V_CMP_EQ_VCC_0_V0, S_CBRANCH_VCCZ | inner.len() as u32];
    body.extend(inner);
    body.push(V_MOV_V1_0);
    left_on_the_machine(&behind(&[], &body), "control dependence is not closed");
    // Control: without the lane's branch around it, the barrier is met by all.
    let (on, missed) = lifted(&behind(&[], &inner));
    assert!(missed.is_empty(), "{missed:?}");
    assert_eq!(count(&on, Op::Switch), 0);
}

/// Half the lanes spend the budget of all loops, so a uniform loop before the barrier ends early in them.
#[test]
fn a_barrier_after_a_spent_loop_budget_is_refused() {
    use super::tests_lds_holes::{limited, s_cmp_eq, spender, uniform_loop};
    limited();
    let mut before = spender();
    before.extend(uniform_loop(6, 3, &[]));
    let body = [s_cmp_eq(6, 3), S_CBRANCH_SCC0 | 1, S_BARRIER, V_MOV_V1_0];
    left_on_the_machine(&behind(&before, &body), "a loop before the barrier");
}

/// Each subgroup loads the word itself, and a faster one may have stored it by then.
#[test]
fn a_barrier_behind_a_word_the_program_stores_is_refused() {
    use super::tests_lds_holes::{LOAD_VIEW_AND_WORD, STORE_V4, s_cmp_eq, table};
    victory_shader::emit::set_host_max_wave(32);
    let with = |first: &[u32], last: &[u32]| {
        let mut w = LOAD_VIEW_AND_WORD.to_vec();
        w.extend([V_CMP_EQ_VCC_0_V0, S_AND_SAVEEXEC_S0_VCC]);
        let mut body = first.to_vec();
        body.extend([S_BARRIER, s_cmp_eq(12, 0), S_CBRANCH_SCC1 | 1, S_BARRIER, V_MOV_V1_0]);
        body.extend(last);
        w.push(S_CBRANCH_EXECZ | body.len() as u32);
        w.extend(body);
        w.push(S_ENDPGM);
        NativeProgram { layout: table(), ..super::tests_lds_no_skip::program(&w, THREADS) }
    };
    refused(&with(&STORE_V4, &[]), "a store between two subgroups' loads");
    // Control, and the matmul kernels' order: the store comes behind a barrier, so behind every load.
    assert_eq!(count(&module(&with(&[], &STORE_V4), Some("1")), Op::Switch), 0);
}

/// The LDS plan's own barrier in a block that nests only with a copy for each arm.
#[test]
fn a_block_with_an_lds_barrier_is_not_copied() {
    let join = super::tests_lds_no_skip::shared_join();
    let words: Vec<u32> = join.code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let p = behind(&[], &words[..words.len() - 1]);
    let (on, missed) = lifted(&p);
    assert!(missed.is_empty(), "{missed:?}");
    if count(&on, Op::Switch) == 0 {
        assert_eq!(count(&on, Op::ControlBarrier), 2, "the program's and the join's, once each");
    }
}

/// What the default already runs structured is not the switch's: same module, right or wrong.
#[test]
fn a_program_the_machine_does_not_hold_is_not_touched() {
    victory_shader::emit::set_host_max_wave(32);
    for (name, p) in super::tests_barrier_flow::programs() {
        let off = module(&p, None);
        if count(&off, Op::Switch) == 0 {
            assert!(module(&p, Some("1")) == off, "{name}");
        }
    }
}
