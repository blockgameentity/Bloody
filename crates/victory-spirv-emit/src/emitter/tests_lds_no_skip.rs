//! `VICTORY_LDS_NO_SKIP` (`lds_no_skip`): the implicit LDS phases of a one-wave workgroup behind a mask
//! skip, run in the simulator as two 32-lane subgroups. `ds_write`, `ds_add`, `ds_read`, as in
//! `RayBudgeting_Cull_RayBinning`.

use victory_shader::ir::{self, Reg};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_shader::structure::{self, Structured};
use victory_spirv::ops::Op;

use super::barrier_flow::{BarrierFlow, classify};
use super::cfg_norm::NormKind;
use super::lane_flow::Flow;
use super::lds_barrier::SplitWaveLdsPlan;
use super::sim::{Val, group, mem};
use super::tests::{count, validate};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_CBRANCH_SCC0: u32 = 0xBF84_0000;
const S_CBRANCH_VCCZ: u32 = 0xBF86_0000;
const S_CBRANCH_EXECZ: u32 = 0xBF88_0000;
const S_AND_SAVEEXEC_S0_VCC: u32 = 0xBE80_246A;
const S_AND_SAVEEXEC_S2_VCC: u32 = 0xBE82_246A;
const S_MOV_EXEC_S2: u32 = 0xBEFE_0402;
/// `v_cmp_gt_u32 vcc, <inline constant>, v0`.
const V_CMP_GT_VCC_V0: u32 = 0x7D88_0000;
const DS_WRITE_V1_V2: [u32; 2] = [0xD800_0000 | 0x0D << 18, 0x0000_0201];
const DS_ADD_V1_V4: [u32; 2] = [0xD800_0000, 0x0000_0401];
const DS_READ_V3_V1: [u32; 2] = [0xD800_0000 | 0x36 << 18, 0x0300_0001];
const V_READFIRSTLANE_S2_V0: u32 = 0x7E04_0500;

pub(super) fn program(words: &[u32], threads: [u32; 3]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        // 4 user SGPRs (s0..s3), the group id x in s4, thread id x in v0.
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 11 | 1 << 7 | 4 << 1, threads }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `if (lane == 0) lds = 0; if (lane != 5) lds += 1; v3 = lds`, each `if` behind its own skip.
fn phases() -> Vec<u32> {
    let mut w = vec![
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E08_0281, // v_mov_b32 v4, 1
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        S_AND_SAVEEXEC_S2_VCC,
        S_CBRANCH_EXECZ | 2,
    ];
    w.extend(DS_WRITE_V1_V2);
    w.extend([S_MOV_EXEC_S2, 0x7D8A_0085, S_AND_SAVEEXEC_S2_VCC, S_CBRANCH_EXECZ | 2]); // v_cmp_ne_u32 vcc, 5, v0
    w.extend(DS_ADD_V1_V4);
    w.push(S_MOV_EXEC_S2);
    w.extend(DS_READ_V3_V1);
    w
}

/// `if (lane < limit) { body }`, `limit` at most 64, by an EXEC mask skip.
pub(super) fn skipped(limit: u32, body: &[u32], threads: [u32; 3]) -> NativeProgram {
    let mut w = vec![V_CMP_GT_VCC_V0 | (128 + limit), S_AND_SAVEEXEC_S0_VCC, S_CBRANCH_EXECZ | body.len() as u32];
    w.extend(body);
    w.push(S_ENDPGM);
    program(&w, threads)
}

fn set(on: bool) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LDS_NO_SKIP", if on { "1" } else { "0" }) };
}

pub(super) fn module(p: &NativeProgram, on: bool) -> Vec<u8> {
    set(on);
    let spirv = crate::driver::translate_program(p).expect("translates").spirv;
    if let Some(e) = validate(&spirv) {
        panic!("spirv-val failed: {e}");
    }
    spirv
}

/// `v3` of each of the 64 invocations, one host subgroup after the other, and the simulator's notes.
pub(super) fn sums(p: &NativeProgram, on: bool, host: u32) -> (Vec<u32>, Vec<String>) {
    sums_in(p, on, host, 0)
}

/// [`sums`] in thread group `group` (s4).
fn sums_in(p: &NativeProgram, on: bool, host: u32, group_x: u32) -> (Vec<u32>, Vec<String>) {
    victory_shader::emit::set_host_max_wave(host);
    set(on);
    let (spirv, registers) = crate::driver::translate_with_registers(p).expect("translates");
    if let Some(e) = validate(&spirv) {
        panic!("spirv-val failed: {e}");
    }
    let v3 = registers.iter().find(|(r, _)| *r == Reg::V(3)).expect("v3").1;
    let inv: Vec<_> = (0..64).map(|i| group::builtins(i, [64, 1, 1], [group_x, 0, 0], host)).collect();
    let run = group::run_group(&spirv, &inv, host, host as usize, &mut mem::NoMemory);
    let word = |vars: &std::collections::HashMap<u32, Val>| match vars.get(&v3) {
        Some(Val::Int(v)) => *v,
        // A lane outside EXEC never writes it.
        _ => u32::MAX,
    };
    (run.vars.iter().map(word).collect(), run.notes)
}

/// The sum is the whole wave's with the switch, and is not without it.
fn wrong_then_right(p: &NativeProgram) {
    let (off, _) = sums(p, false, 32);
    assert!(off.iter().any(|&v| v != 63), "the race this is about: {off:?}");
    let (on, notes) = sums(p, true, 32);
    assert_eq!(on, vec![63; 64]);
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(sums(p, false, 64).0, vec![63; 64], "control: a 64-lane host needs nothing");
}

#[test]
fn a_per_lane_skip_over_lds_phases_becomes_the_waves() {
    wrong_then_right(&skipped(64, &phases(), [64, 1, 1]));
}

/// A lane read in the body: the exact plan has made the skip the wave's test (the real kernels' case).
#[test]
fn phases_behind_a_wave_test_of_the_exact_plan_are_ordered() {
    let mut body = vec![V_READFIRSTLANE_S2_V0];
    body.extend(phases());
    wrong_then_right(&skipped(64, &body, [64, 1, 1]));
}

/// Only the lower half has lanes in EXEC (then none has): every invocation still meets every barrier.
#[test]
fn a_half_with_no_lane_arrives_at_the_barriers() {
    let (on, notes) = sums(&skipped(32, &phases(), [64, 1, 1]), true, 32);
    assert_eq!(on[..32], [31; 32]);
    assert!(notes.is_empty(), "{notes:?}");
    let (_, notes) = sums(&skipped(0, &phases(), [64, 1, 1]), true, 32);
    assert!(notes.is_empty(), "{notes:?}");
}

/// One block of LDS phases with no branch of its own.
pub(super) fn straight() -> Vec<u32> {
    [DS_WRITE_V1_V2, DS_ADD_V1_V4, DS_READ_V3_V1].concat()
}

#[test]
fn a_divergent_branch_gets_no_barrier() {
    victory_shader::emit::set_host_max_wave(32);
    // `s_cbranch_vccz` on a lane compare is no mask skip.
    let body = straight();
    let mut w = vec![V_CMP_GT_VCC_V0 | (128 + 7), S_CBRANCH_VCCZ | body.len() as u32];
    w.extend(&body);
    w.push(S_ENDPGM);
    let p = program(&w, [64, 1, 1]);
    let on = module(&p, true);
    assert_eq!(count(&on, Op::ControlBarrier), 0);
    assert!(on == module(&p, false));
}

/// A uniform branch inside a divergent arm: only that arm's lanes get there. The default analysis is not
/// closed over nested branches; the switch's is.
#[test]
fn a_uniform_branch_inside_a_divergent_arm_gets_no_barrier() {
    victory_shader::emit::set_host_max_wave(32);
    let body = straight();
    let mut w = vec![
        V_CMP_GT_VCC_V0 | (128 + 7),
        S_CBRANCH_VCCZ | (body.len() + 3) as u32,
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        S_CBRANCH_SCC0 | body.len() as u32,
    ];
    w.extend(&body);
    w.push(0x7E0A_0280); // v_mov_b32 v5, 0: the arm's own join
    w.push(S_ENDPGM);
    assert_eq!(count(&module(&program(&w, [64, 1, 1]), true), Op::ControlBarrier), 0);
}

#[test]
fn a_loop_in_the_body_is_left_to_the_tables_switch() {
    victory_shader::emit::set_host_max_wave(32);
    let mut body = vec![0x7E02_0280, 0x7E04_0280, 0xBE84_0380]; // v1 = v2 = s4 = 0
    body.extend(DS_WRITE_V1_V2);
    body.extend(DS_READ_V3_V1);
    body.extend([
        0x8004_8184, // s_add_u32 s4, s4, 1
        0xBF0A_0204, // s_cmp_lt_u32 s4, s2
        0xBF85_FFF9, // s_cbranch_scc1 -7 -> the write
    ]);
    let p = skipped(64, &body, [64, 1, 1]);
    super::tests_lds_tables::with_tables("0", || assert!(module(&p, true) == module(&p, false)));
    // With `VICTORY_LDS_TABLES` the loop's own phases are ordered: every lane runs its trips together.
    let (_, mut notes) = sums(&p, true, 32);
    // Not about registers nobody set.
    notes.retain(|n| !n.starts_with("undefined"));
    assert!(notes.is_empty(), "{notes:?}");
    assert!(count(&module(&p, true), Op::ControlBarrier) > 0);
}

#[test]
fn other_shapes_keep_their_module() {
    let p = skipped(64, &phases(), [64, 1, 1]);
    victory_shader::emit::set_host_max_wave(64);
    assert!(module(&p, true) == module(&p, false), "a 64-lane host");
    victory_shader::emit::set_host_max_wave(32);
    assert!(module(&p, true) != module(&p, false), "the comparison can fail");
    let two = skipped(64, &phases(), [128, 1, 1]);
    assert!(module(&two, true) == module(&two, false), "two console waves");
}

const S_CBRANCH_SCC1: u32 = 0xBF85_0000;
const S_BRANCH: u32 = 0xBF82_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const V_MOV_V1_0: u32 = 0x7E02_0280;
const V_MOV_V2_1: u32 = 0x7E04_0281;
const V_MOV_V5_0: u32 = 0x7E0A_0280;

/// `s_cmp_eq_u32 s4, n`: a branch on the group id, one answer for the whole workgroup.
fn group_is(n: u32) -> u32 {
    0xBF06_8004 | n << 8
}

/// The review's graph: 0 uniform -> 1|5; 1 uniform -> 2|6; 2 divergent -> 3|4; 3, 4, 5 -> 7; 6 -> 8;
/// 7 -> 8. Block 4 (lanes 32..63) writes LDS, block 7 reads it. In group 0 every lane passes 2.
pub(super) fn shared_join() -> NativeProgram {
    let mut w = vec![V_MOV_V1_0, V_MOV_V2_1, group_is(3), S_CBRANCH_SCC1 | 9]; // 0
    w.extend([group_is(1), S_CBRANCH_SCC1 | 9]); // 1
    w.extend([V_CMP_GT_VCC_V0 | (128 + 32), S_CBRANCH_VCCZ | 2]); // 2
    w.extend([V_MOV_V5_0, S_BRANCH | 7]); // 3
    w.extend(DS_WRITE_V1_V2); // 4
    w.push(S_BRANCH | 4);
    w.extend([V_MOV_V5_0, S_BRANCH | 2]); // 5
    w.extend([V_MOV_V5_0, S_BRANCH | 2]); // 6
    w.extend(DS_READ_V3_V1); // 7
    w.push(S_ENDPGM); // 8
    program(&w, [64, 1, 1])
}

/// Two ends: groups other than 3 meet in a last block (4) shared by the arms 2 and 3 of a divergent branch.
/// It reads what lanes 32..63 wrote, and it does not post-dominate the entry.
fn shared_last_block() -> NativeProgram {
    let mut w = vec![V_MOV_V1_0, V_MOV_V2_1, group_is(3), S_CBRANCH_SCC1 | 9]; // 0
    w.extend([V_CMP_GT_VCC_V0 | (128 + 32), S_CBRANCH_VCCZ | 2]); // 1
    w.extend([V_MOV_V5_0, S_BRANCH | 2]); // 2
    w.extend(DS_WRITE_V1_V2); // 3
    w.extend(DS_READ_V3_V1); // 4
    w.extend([S_ENDPGM, S_ENDPGM]); // 4, 5
    program(&w, [64, 1, 1])
}

/// Two skips over LDS phases. The second lies behind `s_cbranch_vccz` on a compare of the group id: the
/// barrier analysis knows it goes one way (`barrier_uniform`), the exact plan does not, so its wave test
/// would get no exchange.
fn one_skip_without_a_site() -> NativeProgram {
    const RESTORE: u32 = 0xBEFE_0400; // s_mov_b64 exec, s[0:1]
    let skip = |body: &[u32]| {
        let mut w = vec![V_CMP_GT_VCC_V0 | (128 + 64), S_AND_SAVEEXEC_S0_VCC, S_CBRANCH_EXECZ | body.len() as u32];
        w.extend(body);
        w.push(RESTORE);
        w
    };
    let mut w = vec![0x7E0C_0204]; // v_mov_b32 v6, s4
    w.extend(skip(&phases()));
    let second = skip(&straight());
    w.extend([0x7D84_0C80, S_CBRANCH_VCCZ | second.len() as u32]); // v_cmp_eq_u32 vcc, 0, v6
    w.extend(second);
    w.push(S_ENDPGM);
    program(&w, [64, 1, 1])
}

/// A uniform branch inside a divergent arm, around LDS phases.
fn uniform_in_divergent() -> NativeProgram {
    let body = straight();
    let mut w = vec![V_MOV_V1_0, V_MOV_V2_1, 0x7E08_0281]; // v_mov_b32 v4, 1
    w.extend([V_CMP_GT_VCC_V0 | (128 + 7), S_CBRANCH_VCCZ | (body.len() + 3) as u32]);
    w.extend([group_is(3), S_CBRANCH_SCC1 | body.len() as u32]);
    w.extend(&body);
    w.extend([V_MOV_V5_0, S_ENDPGM]);
    program(&w, [64, 1, 1])
}

/// The IR and the final structure, with the switch on, on a 32-lane host.
pub(super) fn planned(p: &NativeProgram) -> (ir::Program, Structured) {
    victory_shader::emit::set_host_max_wave(32);
    set(true);
    let ir = victory_shader::spill::build(p).expect("ir");
    let io = victory_shader::io::raise(&ir, p).expect("io");
    let st = super::exact_structure(p, &ir, &io).expect("structure");
    (ir, st)
}

/// Notes of barriers some invocations miss, or at which they wait apart (races are not asked about here).
pub(super) fn missed(notes: &[String]) -> Vec<&String> {
    notes.iter().filter(|n| n.starts_with("barrier")).collect()
}

/// Defect 1: block 7 gets a barrier, and `cfg_norm` gave the edges 3 -> 7 and 4 -> 7 a copy each.
#[test]
fn a_block_with_a_barrier_is_not_copied() {
    use super::structure::{EARLY_JOIN, EARLY_JOIN_SPLIT, SINK_FIRST};
    let p = shared_join();
    let (ir, st) = planned(&p);
    assert_eq!(ir.blocks.len(), 9);
    let held = SplitWaveLdsPlan::analyze(&p, &ir, &st, 32).emits;
    assert!(held[7], "{held:?}");
    let copies = |level: u8, held: &[bool]| {
        let cfg = super::structure::Structured::of_with(&ir.blocks, &st.exits, level, held);
        cfg.norm.nodes.iter().filter(|n| n.kind == NormKind::Block(7)).count()
    };
    assert!(copies(0, &[]) > 1, "the copying this is about");
    for level in [0, 1, 2, SINK_FIRST, EARLY_JOIN, EARLY_JOIN_SPLIT] {
        assert_eq!(copies(level, &held), 1, "level {level}");
    }
}

/// Defect 1, run: every lane waits at the same barrier and reads what the upper half wrote.
#[test]
fn lanes_of_two_arms_meet_at_one_barrier() {
    let (v3, notes) = sums(&shared_join(), true, 32);
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(v3, vec![1; 64]);
}

/// The held block is sunk, not copied: the program must not pay for its barrier with the state machine.
#[test]
fn a_held_join_stays_structured() {
    victory_shader::emit::set_host_max_wave(32);
    let on = module(&shared_join(), true);
    assert_eq!(count(&on, Op::Switch), 0);
    assert_eq!(count(&on, Op::ControlBarrier), 1);
}

/// Defect 2: the barrier of a last block shared by two arms was refused.
#[test]
fn a_shared_last_block_keeps_its_barrier() {
    let p = shared_last_block();
    let (v3, notes) = sums(&p, true, 32);
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(v3, vec![1; 64]);
    assert_eq!(count(&module(&p, true), Op::ControlBarrier), 1);
}

/// Defect 3: one candidate without an exchange took the other one with it.
#[test]
fn a_candidate_without_an_exchange_is_dropped_alone() {
    let p = one_skip_without_a_site();
    let (ir, st) = planned(&p);
    let skips: Vec<usize> = (0..ir.blocks.len()).filter(|&b| structure::mask_skip(&ir, b)).collect();
    let (first, last) = (skips[0], skips[skips.len() - 1]);
    // Both are candidates of the first round.
    let uniform = super::lds_no_skip::uniform_blocks(&p, &ir, &st);
    assert!(uniform[first] && uniform[last], "{uniform:?}");
    assert!(st.wave_skips.contains_key(&first), "the skip with an exchange is the wave's");
    assert!(!st.wave_skips.contains_key(&last), "the one without stays per lane");
}

/// Defect 4, for `s_barrier`: the closed relation decides whether it may stay in structured flow.
#[test]
fn an_s_barrier_behind_a_uniform_branch_in_a_divergent_arm_is_divergent() {
    let p = program(
        &[
            V_CMP_GT_VCC_V0 | (128 + 7),
            S_CBRANCH_VCCZ | 4,
            group_is(3),
            S_CBRANCH_SCC1 | 1,
            S_BARRIER,
            V_MOV_V5_0, // the arm's own join
            S_ENDPGM,
        ],
        [64, 1, 1],
    );
    let ir = victory_shader::spill::build(&p).expect("ir");
    let st = structure::structure(&ir).expect("structure");
    for on in [false, true] {
        set(on);
        assert_eq!(classify(&p, &ir, &st), BarrierFlow::Uniform, "the default relation, not closed");
    }
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_BARRIER_CLOSED", "1") };
    assert_eq!(classify(&p, &ir, &st), BarrierFlow::Divergent);
}

/// The programs [`no_barrier_is_under_a_lane_dependent_branch`] looks at.
pub(super) fn programs() -> Vec<(&'static str, NativeProgram)> {
    let whole = [64, 1, 1];
    let mut exact = vec![V_READFIRSTLANE_S2_V0];
    exact.extend(phases());
    vec![
        ("phases, all lanes", skipped(64, &phases(), whole)),
        ("phases, lower half", skipped(32, &phases(), whole)),
        ("phases, some lanes", skipped(7, &phases(), whole)),
        ("phases, no lane", skipped(0, &phases(), whole)),
        ("exact plan", skipped(40, &exact, whole)),
        ("one block", skipped(7, &straight(), whole)),
        ("shared join", shared_join()),
        ("shared last block", shared_last_block()),
        ("one skip without a site", one_skip_without_a_site()),
        ("uniform in divergent", uniform_in_divergent()),
    ]
}

/// No barrier under a lane-dependent branch, for every program of this file: by the control dependence
/// `lane_flow` closes on its own, and in the simulator, where all 64 lanes must arrive at each one together.
#[test]
fn no_barrier_is_under_a_lane_dependent_branch() {
    let mut barriers = 0;
    for (name, p) in &programs() {
        let (ir, st) = planned(p);
        let emits = SplitWaveLdsPlan::analyze(p, &ir, &st, 32).emits;
        let flow = Flow::of(&ir, &st);
        for (b, by) in flow.deciders().iter().enumerate().filter(|(b, _)| emits[*b]) {
            // Block 6 of this program branches on a compare of the group id, one way for all lanes, which `lane_flow`
            // does not know (see its comment). The runs below show that every lane arrives, in groups 0 and 1..=3.
            let by_group = |x: usize| name == &"one skip without a site" && x == 6;
            let lane_dependent: Vec<usize> = by.iter().copied().filter(|&x| flow.divergent[x] && !by_group(x)).collect();
            assert!(lane_dependent.is_empty(), "{name}: block {b} is decided by {lane_dependent:?}");
        }
        for group_x in 0..4 {
            let (_, notes) = sums_in(p, true, 32, group_x);
            assert!(missed(&notes).is_empty(), "{name}, group {group_x}: {notes:?}");
        }
        barriers += count(&module(p, true), Op::ControlBarrier);
    }
    assert!(barriers > 0, "there is something to check");
}

/// `v_readfirstlane_b32 s2, v8` and `v_add_nc_u32 v8, 5, v0`: the wave's word is 5, lane 32's own is 37.
const V_READFIRSTLANE_S2_V8: u32 = 0x7E04_0508;
const V_ADD_V8_5_V0: u32 = 0x4A10_0085;
/// `v_add_nc_u32 v3, s2, v3`.
const V_ADD_V3_S2_V3: u32 = 0x4A06_0602;

/// [`shared_join`] with the lane read in block 7 and the LDS read in block 8: the uniform block between the
/// two phases, which groups 1 and 3 may skip. The test in block 2 is the wave's (the lane read brings the
/// exact plan): no lane holds the bit, so all of group 0 writes. Without `phases`, moves stand in for the
/// LDS accesses: the same graph, and no barrier of the LDS plan.
fn lane_read_between(phases: bool) -> NativeProgram {
    let lds = |access: [u32; 2]| if phases { access } else { [V_MOV_V5_0; 2] };
    let mut w = vec![V_MOV_V1_0, V_MOV_V2_1, V_ADD_V8_5_V0, group_is(3), S_CBRANCH_SCC1 | 9]; // 0
    w.extend([group_is(1), S_CBRANCH_SCC1 | 9]); // 1
    w.extend([V_CMP_GT_VCC_V0 | 128, S_CBRANCH_VCCZ | 2]); // 2
    w.extend([V_MOV_V5_0, S_BRANCH | 7]); // 3
    w.extend(lds(DS_WRITE_V1_V2)); // 4
    w.push(S_BRANCH | 4);
    w.extend([V_MOV_V5_0, S_BRANCH | 2]); // 5
    w.extend([V_MOV_V5_0, S_BRANCH | 1]); // 6
    w.push(V_READFIRSTLANE_S2_V8); // 7
    w.extend(lds(DS_READ_V3_V1)); // 8
    w.extend([V_ADD_V3_S2_V3, S_ENDPGM]);
    program(&w, [64, 1, 1])
}

/// The blocks held on the way to the module, and the LDS plan's share of them.
fn held(p: &NativeProgram) -> (ir::Program, Structured, Vec<bool>, Vec<bool>) {
    let (ir, st) = planned(p);
    let io = victory_shader::io::raise(&ir, p).expect("io");
    let res = victory_shader::resource::track(&ir, &p.layout, p.stage, Some(&st)).expect("resources");
    let (held, emits) = {
        let mut e = super::Emitter::new(p, &ir, &st, &io, &res);
        e.plan_mask_words();
        (super::lds_no_skip::held_blocks(&e, 0), e.lds_plan.emits.clone())
    };
    (ir, st, held, emits)
}

#[test]
fn a_block_with_a_lane_exchange_is_not_copied() {
    use super::structure::{EARLY_JOIN, EARLY_JOIN_SPLIT, SINK_FIRST};
    let (ir, st, held, emits) = held(&lane_read_between(false));
    assert_eq!(ir.blocks.len(), 9);
    assert!(!emits.get(7).copied().unwrap_or(false), "no barrier of the LDS plan: {emits:?}");
    assert!(held[7], "{held:?}");
    let copies = |level: u8, held: &[bool]| {
        let cfg = super::structure::Structured::of_with(&ir.blocks, &st.exits, level, held);
        cfg.norm.nodes.iter().filter(|n| n.kind == NormKind::Block(7)).count()
    };
    assert!(copies(0, &emits) > 1, "the copying this is about");
    for level in [0, 1, 2, SINK_FIRST, EARLY_JOIN, EARLY_JOIN_SPLIT] {
        assert_eq!(copies(level, &held), 1, "level {level}");
    }
}

/// Run: both halves take the first lane's word and read what the upper half wrote.
#[test]
fn a_lane_exchange_between_two_phases_is_met_by_every_lane() {
    let p = lane_read_between(true);
    for group_x in 0..4 {
        let (v3, notes) = sums_in(&p, true, 32, group_x);
        assert!(missed(&notes).is_empty(), "group {group_x}: {notes:?}");
        if group_x == 0 {
            // (The other groups read an LDS word nobody wrote.)
            assert!(notes.is_empty(), "{notes:?}");
            assert_eq!(v3, vec![6; 64]);
        }
    }
    assert_eq!(count(&module(&p, true), Op::Switch), 0, "still structured");
}

/// `skipped(phases)`, then a branch whose two arms each go to either of two last blocks, both with a lane
/// read (`lane_reads`) or without. Every branch is uniform, but the graph nests only with the ends copied.
fn crossed_ends(lane_reads: bool) -> NativeProgram {
    let end = if lane_reads { V_READFIRSTLANE_S2_V0 } else { V_MOV_V5_0 };
    let body = phases();
    let mut w = vec![V_CMP_GT_VCC_V0 | (128 + 64), S_AND_SAVEEXEC_S0_VCC, S_CBRANCH_EXECZ | body.len() as u32];
    w.extend(body);
    w.push(0xBEFE_0400); // s_mov_b64 exec, s[0:1]
    w.extend([group_is(3), S_CBRANCH_SCC1 | 3]); // d -> a | b
    w.extend([group_is(1), S_CBRANCH_SCC1 | 5, S_BRANCH | 2]); // b -> p | t
    w.extend([group_is(2), S_CBRANCH_SCC1 | 2]); // a -> p | t
    w.extend([end, S_ENDPGM]); // t
    w.extend([end, S_ENDPGM]); // p
    program(&w, [64, 1, 1])
}

/// Where a block cannot be held, the whole program is the old plan's: not the state machine, and not the
/// new plan with the exchange copied.
#[test]
fn a_program_whose_exchange_cannot_be_held_keeps_the_old_plan() {
    victory_shader::emit::set_host_max_wave(32);
    let p = crossed_ends(true);
    let on = module(&p, true);
    assert_eq!(count(&on, Op::Switch), 0, "no state machine");
    assert!(on == module(&p, false), "the module of the switch off");
    // Control: with nothing to hold in the two ends the same graph takes the new plan.
    let free = crossed_ends(false);
    assert!(module(&free, true) != module(&free, false));
    // The switch is back for the next program of this thread.
    let next = skipped(64, &phases(), [64, 1, 1]);
    assert!(module(&next, true) != module(&next, false));
}
