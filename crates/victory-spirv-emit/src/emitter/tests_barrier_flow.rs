//! Which `s_barrier` compute programs leave the state machine
//! (`barrier_flow`): uniform flow is structured, lane-dependent flow stays on
//! the machine, and every module passes `spirv-val`.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use victory_shader::{ir, structure};
use victory_spirv::ops::Op;

use super::barrier_flow::{BarrierFlow, classify};
use super::tests::{count, validate};

const S_BARRIER: u32 = 0xBF8A_0000;
const S_ENDPGM: u32 = 0xBF81_0000;
const V_MOV_V1_0: u32 = 0x7E02_0280;
const V_ADD_V4_1: u32 = 0x4A08_0881;
const V_CMP_EQ_VCC_V0: u32 = 0x7D84_0080;
const V_CMP_GT_VCC_2_V4: u32 = 0x7D08_0882;
const S_CMP_EQ_S2_0: u32 = 0xBF06_8002;

fn program(words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            // 4 user SGPRs (s0..s3 workgroup-uniform), as a title program sets.
            rsrc2: 1 << 11 | 4 << 1,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn program_threads(words: &[u32], threads: [u32; 3]) -> NativeProgram {
    let mut p = program(words);
    p.io = StageIo::Cs(ComputeIo { rsrc2: 1 << 11 | 4 << 1, threads });
    p
}

fn flow(program: &NativeProgram) -> BarrierFlow {
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structured");
    classify(program, &p, &st)
}

/// Translates and returns `(switches, barriers)` after `spirv-val`.
fn shape(program: &NativeProgram) -> (usize, usize) {
    let t = crate::driver::translate_program(program).expect("translates");
    if let Some(err) = validate(&t.spirv) {
        panic!("spirv-val failed: {err}");
    }
    (count(&t.spirv, Op::Switch), count(&t.spirv, Op::ControlBarrier))
}

#[test]
fn barrier_after_a_scalar_uniform_diamond_is_structured() {
    let p = program(&[
        S_CMP_EQ_S2_0,
        0xBF85_0001, // s_cbranch_scc1 +1 -> the barrier
        V_MOV_V1_0,
        S_BARRIER,
        S_ENDPGM,
    ]);
    assert_eq!(flow(&p), BarrierFlow::Uniform);
    let (switches, barriers) = shape(&p);
    assert_eq!(switches, 0, "uniform flow must not use the state machine");
    assert_eq!(barriers, 1);
}

#[test]
fn barrier_inside_a_uniform_scalar_arm_is_structured() {
    let p = program(&[
        S_CMP_EQ_S2_0,
        0xBF85_0002, // s_cbranch_scc1 +2 -> end
        S_BARRIER,
        V_MOV_V1_0,
        S_ENDPGM,
    ]);
    // The arm depends on a branch every lane takes alike.
    assert_eq!(flow(&p), BarrierFlow::Uniform);
    assert_eq!(shape(&p).0, 0);
}

#[test]
fn barrier_under_a_vcc_branch_stays_on_the_machine() {
    let p = program(&[
        V_CMP_EQ_VCC_V0,
        0xBF86_0001, // s_cbranch_vccz +1 -> the mov
        S_BARRIER,
        V_MOV_V1_0,
        S_ENDPGM,
    ]);
    assert_eq!(flow(&p), BarrierFlow::Divergent);
    let (switches, _) = shape(&p);
    assert_eq!(switches, 1, "divergent barrier must run as a state machine");
}

#[test]
fn barrier_under_a_readfirstlane_branch_stays_on_the_machine() {
    // `v_readfirstlane_b32 s4, v0` is wave-uniform but not workgroup-uniform.
    let p = program(&[
        0x7E08_0500, // v_readfirstlane_b32 s4, v0
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0xBF85_0002, // s_cbranch_scc1 +2 -> end
        S_BARRIER,
        V_MOV_V1_0,
        S_ENDPGM,
    ]);
    assert_eq!(flow(&p), BarrierFlow::Divergent);
    assert_eq!(shape(&p).0, 1);
}

#[test]
fn uniform_scalar_loop_with_a_barrier_is_structured() {
    let p = program(&[
        0xBE84_0380, // s_mov_b32 s4, 0
        S_BARRIER,   // loop header
        0x8004_8184, // s_add_u32 s4, s4, 1
        0xBF0A_0204, // s_cmp_lt_u32 s4, s2
        0xBF85_FFFC, // s_cbranch_scc1 -4 -> the barrier
        S_ENDPGM,
    ]);
    assert_eq!(flow(&p), BarrierFlow::UniformLoop);
    let (switches, barriers) = shape(&p);
    assert_eq!(switches, 0);
    assert_eq!(barriers, 1);
}

#[test]
fn lane_dependent_loop_with_a_barrier_stays_on_the_machine() {
    let p = program(&[
        0x7E08_0300, // v_mov_b32 v4, v0 (the thread id)
        S_BARRIER,
        V_ADD_V4_1,
        V_CMP_GT_VCC_2_V4,
        0xBF87_FFFC, // s_cbranch_vccnz -4 -> the barrier
        S_ENDPGM,
    ]);
    assert_eq!(flow(&p), BarrierFlow::Divergent);
    assert_eq!(shape(&p).0, 1);
}

#[test]
fn barrier_under_an_uninitialized_sgpr_branch_stays_on_the_machine() {
    // s8 is above the 4 user SGPRs: whatever the previous wave left, so it
    // may differ between the waves of one group.
    let p = program(&[
        0xBF06_8008, // s_cmp_eq_u32 s8, 0
        0xBF85_0002, // s_cbranch_scc1 +2 -> end
        S_BARRIER,
        V_MOV_V1_0,
        S_ENDPGM,
    ]);
    assert_eq!(flow(&p), BarrierFlow::Divergent);
    assert_eq!(shape(&p).0, 1);
}

#[test]
fn barrier_under_an_exec_count_branch_stays_on_the_machine() {
    // 96 threads: the last wave of the group starts with a partial EXEC.
    let p = program_threads(&[
        0xBE84_107E, // s_bcnt1_i32_b64 s4, exec
        0xBF06_C004, // s_cmp_eq_u32 s4, 64
        0xBF85_0002, // s_cbranch_scc1 +2 -> end
        S_BARRIER,
        V_MOV_V1_0,
        S_ENDPGM,
    ], [96, 1, 1]);
    assert_eq!(flow(&p), BarrierFlow::Divergent);
    assert_eq!(shape(&p).0, 1);
}

/// `v_cmp_lt_f32 s[0:1], s2, 0; s_and_b64 vcc, exec, s[0:1]; s_cbranch_vccnz`
/// over a barrier: the console's test of a uniform float. Every lane computes
/// the same bit, so (default; `VICTORY_BARRIER_SCALAR_CMP=0` = off) the barrier is reached
/// by the whole workgroup or by none of it.
fn scalar_compare_exit(vector: bool) -> NativeProgram {
    let cmp: &[u32] = if vector {
        &[V_CMP_EQ_VCC_V0, 0xBF87_0002]
    } else {
        &[0xD401_0000, 0x0001_0002, 0x87EA_007E, 0xBF87_0002]
    };
    let mut words = cmp.to_vec();
    words.extend([S_BARRIER, V_MOV_V1_0, S_ENDPGM]);
    program(&words)
}

#[test]
fn barrier_behind_a_scalar_compare_exit_is_structured_by_default() {
    let p = scalar_compare_exit(false);
    assert_eq!(flow(&p), BarrierFlow::Uniform, "on by default");
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_BARRIER_SCALAR_CMP", "0") };
    assert_eq!(flow(&p), BarrierFlow::Divergent, "=0 restores the old classification");
    unsafe { std::env::remove_var("VICTORY_BARRIER_SCALAR_CMP") };
    let (switches, barriers) = shape(&p);
    assert_eq!(switches, 0, "uniform flow must not use the state machine");
    assert_eq!(barriers, 1);
    // A compare of a VGPR (the thread id) stays divergent.
    assert_eq!(flow(&scalar_compare_exit(true)), BarrierFlow::Divergent);
}

// `VICTORY_BARRIER_UNIFORM_VALU` (`barrier_uniform`): a loop count loaded through a uniform address.
const S_LOAD_X4_S8_S2_0X20: [u32; 2] = [0xF408_0201, 0xFA00_0020]; // s_load_dwordx4 s[8:11], s[2:3], 0x20
const V_MOV_V0_0: u32 = 0x7E00_0280;
const LOAD_D16_X_V3_V0: [u32; 2] = [0xE200_2000, 0x8002_0300]; // buffer_load_format_d16_x v3, v0, s[8:11], 0 idxen
const STORE_D16_X_V3_V0: [u32; 2] = [0xE210_2000, 0x8002_0300]; // buffer_store_format_d16_x v3, v0, s[8:11], 0 idxen
const S_MOV_S4_0: u32 = 0xBE84_0380;
const S_ADD_S4_1: u32 = 0x8004_8184;
const V_CMP_LT_S4_V3: u32 = 0x7D02_0604; // v_cmp_lt_i32 vcc, s4, v3

/// `s_load` descriptor, `[v_mov_b32 v0, 0]` uniform index, `buffer_load v3`, then a loop of
/// `s_barrier; [store]; s_add s4; v_cmp s4 < v3; s_cbranch_vccnz`.
fn counted_by_a_loaded_vgpr(uniform_index: bool, store_to_it: bool) -> NativeProgram {
    let mut words = S_LOAD_X4_S8_S2_0X20.to_vec();
    if uniform_index {
        words.push(V_MOV_V0_0);
    }
    words.extend(LOAD_D16_X_V3_V0);
    words.extend([S_MOV_S4_0, S_BARRIER]);
    let mut back = 0xFFFC_u32; // -4: barrier, add, cmp, branch
    if store_to_it {
        words.extend(STORE_D16_X_V3_V0);
        back -= 2;
    }
    words.extend([S_ADD_S4_1, V_CMP_LT_S4_V3, 0xBF87_0000 | back, S_ENDPGM]);
    let mut p = program(&words);
    p.layout = vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 0 }];
    p
}

#[test]
fn barrier_loop_counted_by_a_uniform_load_is_structured_by_default() {
    let p = counted_by_a_loaded_vgpr(true, false);
    assert_eq!(flow(&p), BarrierFlow::UniformLoop, "the count is the same words in every lane");
    let (switches, barriers) = shape(&p);
    assert_eq!(switches, 0);
    assert_eq!(barriers, 1);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_BARRIER_UNIFORM_VALU", "0") };
    assert_eq!(flow(&p), BarrierFlow::Divergent, "=0 restores the old classification");
    assert!(shape(&p).0 > 0, "the machine has a switch");
    unsafe { std::env::remove_var("VICTORY_BARRIER_UNIFORM_VALU") };
}

#[test]
fn barrier_loop_counted_by_a_thread_indexed_load_stays_on_the_machine() {
    // v0 is the thread id: every lane reads its own element.
    let p = counted_by_a_loaded_vgpr(false, false);
    assert_eq!(flow(&p), BarrierFlow::Divergent);
    assert!(shape(&p).0 > 0, "the machine has a switch");
}

#[test]
fn barrier_loop_counted_by_a_load_the_loop_stores_to_stays_on_the_machine() {
    // The same descriptor is stored through in the loop: another lane's store may change the count.
    let p = counted_by_a_loaded_vgpr(true, true);
    assert_eq!(flow(&p), BarrierFlow::Divergent);
}

/// Loops around an `s_barrier` and a branch over one, for the module comparison of `tests_lds_holes`.
pub(super) fn programs() -> Vec<(&'static str, NativeProgram)> {
    vec![
        ("scalar compare exit", scalar_compare_exit(false)),
        ("vector compare exit", scalar_compare_exit(true)),
        ("loop, uniform load", counted_by_a_loaded_vgpr(true, false)),
        ("loop, thread load", counted_by_a_loaded_vgpr(false, false)),
        ("loop, stored load", counted_by_a_loaded_vgpr(true, true)),
    ]
}
