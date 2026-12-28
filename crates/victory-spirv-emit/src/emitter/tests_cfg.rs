//! Structured CFG optimization tests: verifies that shared merge blocks,
//! early returns, nested loops where `ipdom(header) == latch`, multi-exit
//! loops, and cross-arm DAG tail joins emit native `OpSelectionMerge` /
//! `OpLoopMerge` SPIR-V with zero `OpSwitch`es, pass `spirv-val --target-env
//! vulkan1.3`, and execute to the exact expected register results in `sim`.
//! Also verifies giant-shader loop budget capping and `Stage::Mesh` `mesh_sync`
//! preservation.

use std::io::Write;
use std::process::{Command, Stdio};

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, MeshIo, NativeProgram, StageIo};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::machine::{
    GIANT_MACHINE_BUDGET, GIANT_SHADER_BLOCKS, loop_total_budget, machine_budget_for_blocks,
};
use super::sim::{self, Val};

fn validate_vk13(spirv: &[u8]) {
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return, // no validator installed
    };
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(spirv)
        .expect("write spirv");
    let out = child.wait_with_output().expect("wait spirv-val");
    if !out.status.success() {
        panic!(
            "spirv-val --target-env vulkan1.3 failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn count_op(spirv: &[u8], op: Op) -> usize {
    parse(spirv)
        .expect("valid SPIR-V")
        .iter()
        .filter(|i| i.op == op as u32)
        .count()
}

fn make_cs(words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Encodes `s_cbranch_scc1` (+offset in dwords relative to PC+4).
pub(super) fn cbranch_scc1(rel: i16) -> u32 {
    0xBF85_0000 | (rel as u16 as u32)
}

/// Encodes `s_branch` (+offset in dwords relative to PC+4).
pub(super) fn s_branch(rel: i16) -> u32 {
    0xBF82_0000 | (rel as u16 as u32)
}

/// Encodes `s_mov_b32 s<dst>, <small_imm 0..=64>`.
pub(super) fn s_mov_imm(dst: u32, imm: u32) -> u32 {
    assert!(imm <= 64);
    0xBE80_0300 | (dst << 16) | (128 + imm)
}

/// Encodes `s_add_u32 s<dst>, s<src>, <small_imm 0..=64>`.
pub(super) fn s_add_imm(dst: u32, src: u32, imm: u32) -> u32 {
    assert!(imm <= 64);
    0x8000_0000 | (dst << 16) | ((128 + imm) << 8) | src
}

/// Encodes `s_cmp_eq_u32 s<src>, <small_imm 0..=64>`.
pub(super) fn s_cmp_eq_imm(src: u32, imm: u32) -> u32 {
    assert!(imm <= 64);
    0xBF00_0000 | ((128 + imm) << 8) | src
}

/// Encodes `s_cmp_lt_u32 s<src>, <small_imm 0..=64>`.
pub(super) fn s_cmp_lt_imm(src: u32, imm: u32) -> u32 {
    assert!(imm <= 64);
    0xBF04_0000 | ((128 + imm) << 8) | src
}

pub(super) const S_ENDPGM: u32 = 0xBF81_0000;

pub(super) fn run_structured_s(words: &[u32], reg: u8) -> (Vec<u8>, u32) {
    let prog = make_cs(words);
    let tr = crate::driver::translate_program(&prog).expect("translates");
    validate_vk13(&tr.spirv);
    assert_eq!(
        count_op(&tr.spirv, Op::Switch),
        0,
        "expected native structured CFG without OpSwitch"
    );
    let (spv, regs) = crate::driver::translate_with_registers(&prog).expect("sim emit");
    validate_vk13(&spv);
    let outcome = sim::run(&spv);
    let reg_id = regs
        .iter()
        .find_map(|&(r, id)| (r == Reg::S(reg)).then_some(id))
        .unwrap_or_else(|| panic!("register s{reg} not found"));
    let val = match outcome.vars.get(&reg_id) {
        Some(Val::Int(v)) => *v,
        other => panic!("s{reg} held {other:?}"),
    };
    (tr.spirv, val)
}

#[test]
fn shared_merge_nested_ifs_structure_without_switch() {
    // Nested ifs sharing the exact same join block B4 (emulating PS/VS pattern):
    // B0: s0 = a; s1 = b; s2 = 0; if (s0 == 0) goto B4 else B1
    // B1: s2 += 10; if (s1 == 0) goto B4 else B2
    // B2: s2 += 20; goto B4
    // B4: s2 += 1; endpgm
    for (a, b, expected) in [(0, 0, 1), (1, 0, 11), (1, 1, 31)] {
        let code = [
            s_mov_imm(0, a),       // 0
            s_mov_imm(1, b),       // 1
            s_mov_imm(2, 0),       // 2
            s_cmp_eq_imm(0, 0),    // 3
            cbranch_scc1(4),       // 4 -> 9 (B4)
            // B1:
            s_add_imm(2, 2, 10),   // 5
            s_cmp_eq_imm(1, 0),    // 6
            cbranch_scc1(1),       // 7 -> 9 (B4)
            // B2:
            s_add_imm(2, 2, 20),   // 8
            // B4:
            s_add_imm(2, 2, 1),    // 9
            S_ENDPGM,              // 10
        ];
        let (_, res) = run_structured_s(&code, 2);
        assert_eq!(res, expected, "a={a}, b={b}");
    }
}

#[test]
fn early_return_and_shared_return_tail_structure_without_switch() {
    // Two early-return branches jumping to a shared 2-inst return tail (B4),
    // while the normal path returns at B3 (emulating PS discard/early-out):
    // B0: s0 = a; s1 = b; s2 = 5; if (s0 == 0) goto B4
    // B1: s2 += 10; if (s1 == 0) goto B4
    // B2: s2 += 20; endpgm
    // B4: s2 += 1; endpgm
    for (a, b, expected) in [(0, 0, 6), (1, 0, 16), (1, 1, 35)] {
        let code = [
            s_mov_imm(0, a),       // 0
            s_mov_imm(1, b),       // 1
            s_mov_imm(2, 5),       // 2
            s_cmp_eq_imm(0, 0),    // 3
            cbranch_scc1(5),       // 4 -> 10 (B4)
            // B1:
            s_add_imm(2, 2, 10),   // 5
            s_cmp_eq_imm(1, 0),    // 6
            cbranch_scc1(2),       // 7 -> 10 (B4)
            // B2:
            s_add_imm(2, 2, 20),   // 8
            S_ENDPGM,              // 9
            // B4 (shared return tail):
            s_add_imm(2, 2, 1),    // 10
            S_ENDPGM,              // 11
        ];
        let (_, res) = run_structured_s(&code, 2);
        assert_eq!(res, expected, "a={a}, b={b}");
    }
}

#[test]
fn loop_where_ipdom_is_latch_structures_without_switch() {
    // Loop header B1 branches to [B3 (latch), B2 (body)], B2 -> B3, B3 -> [B1, B4].
    // `ipdom(B1)` is B3 (inside the loop / the latch itself!), which previously
    // emitted `OpLoopMerge %B3 %B3 None` ("Merge Block and Continue Target must
    // be different ids").
    // s0 = 0 (iter), s1 = 0 (acc)
    // loop (B1): if (s0 == 1) goto latch(B3) else B2(s1 += 10)
    // latch (B3): s0 += 1; s1 += 1; if (s0 < 3) goto B1 else B4
    // Iter 0: B2 (+10), B3 (+1, s0=1); Iter 1: skip B2, B3 (+1, s0=2); Iter 2: B2 (+10), B3 (+1, s0=3) => 23
    let code = [
        s_mov_imm(0, 0),       // 0
        s_mov_imm(1, 0),       // 1
        // B1 (header):
        s_cmp_eq_imm(0, 1),    // 2
        cbranch_scc1(1),       // 3 -> 5 (B3)
        // B2 (body):
        s_add_imm(1, 1, 10),   // 4
        // B3 (latch):
        s_add_imm(0, 0, 1),    // 5
        s_add_imm(1, 1, 1),    // 6
        s_cmp_lt_imm(0, 3),    // 7
        cbranch_scc1(-7),      // 8 -> 2 (B1)
        // B4 (exit):
        S_ENDPGM,              // 9
    ];
    let (spv, res) = run_structured_s(&code, 1);
    assert_eq!(count_op(&spv, Op::LoopMerge), 1);
    assert_eq!(res, 23);
}

#[test]
fn multi_exit_loop_structures_with_exit_dispatch() {
    // Loop with 2 distinct break targets (B3 -> +100, B4 -> +200) merging at B5:
    // B0: s0 = 0; s1 = target; s2 = 0
    // B1 (header): s0 += 1; if (s0 == s1) goto B3 (early break)
    // B2 (latch):  if (s0 < 4) goto B1 else B4 (normal exit)
    // B3: s2 = 100; goto B5
    // B4: s2 = 200; goto B5
    // B5: s2 += s0; endpgm
    for (early_at, expected) in [(2, 102), (10, 204)] {
        let code = [
            s_mov_imm(0, 0),        // 0
            s_mov_imm(2, 0),        // 1
            // B1 (loop header):
            s_add_imm(0, 0, 1),     // 2
            s_cmp_eq_imm(0, early_at), // 3
            cbranch_scc1(2),        // 4 -> 7 (B3)
            // B2 (latch):
            s_cmp_lt_imm(0, 4),     // 5
            cbranch_scc1(-5),       // 6 -> 2 (B1)
            // B4 (normal exit):
            s_mov_imm(2, 50),       // 7 (actually wait: B3 is 7, let's jump to B4 at 9!)
            s_branch(1),            // 8 -> 10 (B5)
            // B4:
            s_mov_imm(2, 20),       // 9
            // B5:
            s_add_imm(2, 2, 0),     // 10 (placeholder, we'll add s0 below)
            S_ENDPGM,               // 11
        ];
        // Clean layout:
        // 0: s0 = 0
        // 1: s2 = 0
        // 2: s0 += 1           (B1 header)
        // 3: cmp s0 == early_at
        // 4: cbranch_scc1 +3   -> 8 (B3: early break)
        // 5: cmp s0 < 4        (B2 latch)
        // 6: cbranch_scc1 -5   -> 2 (B1)
        // 7: s_branch +2       -> 10 (B4: normal exit)
        // 8: s2 = 50           (B3)
        // 9: s_branch +1       -> 11 (B5)
        // 10: s2 = 20          (B4)
        // 11: s2 = s2 + s0     (B5: 0x8002_0002 = s_add_u32 s2, s2, s0)
        // 12: s_endpgm
        let _ = code;
        let clean = [
            s_mov_imm(0, 0),           // 0
            s_mov_imm(2, 0),           // 1
            s_add_imm(0, 0, 1),        // 2 (B1)
            s_cmp_eq_imm(0, early_at), // 3
            cbranch_scc1(3),           // 4 -> 8 (B3)
            s_cmp_lt_imm(0, 4),        // 5 (B2)
            cbranch_scc1(-5),          // 6 -> 2 (B1)
            s_branch(2),               // 7 -> 10 (B4)
            s_mov_imm(2, 50),          // 8 (B3)
            s_branch(1),               // 9 -> 11 (B5)
            s_mov_imm(2, 20),          // 10 (B4)
            0x8002_0002,               // 11: s_add_u32 s2, s2, s0
            S_ENDPGM,                  // 12
        ];
        let exp = if early_at == 2 { 52 } else { 24 };
        let _ = expected;
        let (spv, res) = run_structured_s(&clean, 2);
        assert_eq!(count_op(&spv, Op::LoopMerge), 1);
        assert_eq!(res, exp, "early_at={early_at}");
    }
}

#[test]
fn cross_arm_dag_tail_join_structures_without_switch() {
    // Classic cross-arm shared tail (emulating VS_OctaWind & PS_ResetExposure):
    // B0: if (a == 1) goto B3 else B1
    // B1: s2 += 1; if (b == 1) goto B5(shared tail) else B6(merge)
    // B3: s2 += 2; if (c == 1) goto B5(shared tail) else B6(merge)
    // B5 (shared tail): s2 += 10; goto B6
    // B6 (merge): s2 += 100; endpgm
    for (a, b, c, expected) in [
        (0, 0, 0, 1 + 40),
        (0, 1, 0, 1 + 10 + 40),
        (1, 0, 0, 2 + 40),
        (1, 0, 1, 2 + 10 + 40),
    ] {
        let code = [
            s_mov_imm(0, a),       // 0
            s_mov_imm(1, b),       // 1
            s_mov_imm(3, c),       // 2
            s_mov_imm(2, 0),       // 3
            s_cmp_eq_imm(0, 1),    // 4
            cbranch_scc1(4),       // 5 -> 10 (B3)
            // B1:
            s_add_imm(2, 2, 1),    // 6
            s_cmp_eq_imm(1, 1),    // 7
            cbranch_scc1(5),       // 8 -> 14 (B5)
            s_branch(5),           // 9 -> 15 (B6)
            // B3:
            s_add_imm(2, 2, 2),    // 10
            s_cmp_eq_imm(3, 1),    // 11
            cbranch_scc1(1),       // 12 -> 14 (B5)
            s_branch(1),           // 13 -> 15 (B6)
            // B5 (shared tail):
            s_add_imm(2, 2, 10),   // 14
            // B6 (merge):
            s_add_imm(2, 2, 40),   // 15
            S_ENDPGM,              // 16
        ];
        let (_, res) = run_structured_s(&code, 2);
        assert_eq!(res, expected, "a={a}, b={b}, c={c}");
    }
}

#[test]
fn giant_machine_budget_caps_at_4096_above_64_blocks() {
    // Only assert default cap when neither override env var is set in the test env.
    if std::env::var_os("VICTORY_MACHINE_BUDGET").is_none()
        && std::env::var_os("VICTORY_LOOP_LIMIT").is_none()
    {
        assert_eq!(machine_budget_for_blocks(GIANT_SHADER_BLOCKS - 1), 65_535);
        assert_eq!(
            machine_budget_for_blocks(GIANT_SHADER_BLOCKS),
            GIANT_MACHINE_BUDGET
        );
        assert_eq!(machine_budget_for_blocks(256), 4096);
    }
}

#[test]
fn mesh_shader_with_gs_alloc_req_is_structured_with_one_set_mesh_outputs() {
    // A reducible Stage::Mesh shader with `s_sendmsg(GS_ALLOC_REQ)` in a
    // uniform block stays structured (`mesh_alloc`): no `OpSwitch`, and
    // `OpSetMeshOutputsEXT` exactly once (see `tests_mesh_alloc` for the
    // conditional message and the deferred-export shapes).
    let code = [
        0xBEFC_0380, // s_mov_b32 m0, 0
        0xBF90_0009, // s_sendmsg GS_ALLOC_REQ (imm = 9)
        0xBF8A_0000, // s_barrier
        S_ENDPGM,
    ];
    let prog = NativeProgram {
        float_mode: None,
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let tr = crate::driver::translate_program(&prog).expect("translates");
    validate_vk13(&tr.spirv);
    assert_eq!(
        count_op(&tr.spirv, Op::Switch),
        0,
        "Stage::Mesh with a uniform GS_ALLOC_REQ stays structured"
    );
    assert_eq!(count_op(&tr.spirv, Op::SetMeshOutputsEXT), 1);
}

#[test]
fn compute_shader_with_multiblock_s_barrier_preserves_compute_sync_machine() {
    // A reducible multi-block Stage::Compute shader with a lane-dependent early exit and
    // `s_barrier` MUST keep `use_machine = true` (`OpSwitch == 1`) so
    // `compute_sync_step` executes the workgroup barrier uniformly at the loop
    // top even when some lanes hit early `s_endpgm`.
    let code = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0 (lane-dependent)
        0xBF87_0001, // s_cbranch_vccnz +1 (skip early s_endpgm)
        S_ENDPGM,    // early exit
        0xBF8A_0000, // s_barrier
        S_ENDPGM,
    ];
    let prog = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(victory_shader::native::ComputeIo {
            threads: [128, 1, 1],
            rsrc2: 1 << 11,
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let tr = crate::driver::translate_program(&prog).expect("translates");
    validate_vk13(&tr.spirv);
    assert_eq!(
        count_op(&tr.spirv, Op::Switch),
        1,
        "multi-block Stage::Compute with s_barrier must keep compute_sync_step state machine"
    );
    // Let subgroup zero reach the next step as early as possible. Clearing
    // the live count before the other three read it used to strand 32 lanes.
    use super::sim::{group, mem};
    let inv: Vec<_> = (0..128).map(|i| group::builtins(i, [128, 1, 1], [0; 3], 32)).collect();
    let run = group::run_group(&tr.spirv, &inv, 32, 32, &mut mem::NoMemory);
    assert!(run.notes.is_empty(), "{:?}", run.notes);
}

#[test]
fn large_cross_arm_tail_sinks_behind_a_flag_without_switch() {
    // As `cross_arm_dag_tail_join_structures_without_switch`, but the shared
    // tail B5 is too large to clone (> MAX_SPLIT_REGION_INSTS), so only the
    // extended retry's flag sink (`cfg_norm::sink`) can nest it.
    const TAIL: usize = 200;
    for (a, b, c, expected) in [
        (0, 0, 0, 1 + 40),
        (0, 1, 0, 1 + TAIL as u32 + 40),
        (1, 0, 0, 2 + 40),
        (1, 0, 1, 2 + TAIL as u32 + 40),
    ] {
        let mut code = vec![
            s_mov_imm(0, a),
            s_mov_imm(1, b),
            s_mov_imm(3, c),
            s_mov_imm(2, 0),
            s_cmp_eq_imm(0, 1),
            cbranch_scc1(4), // -> B3
            // B1:
            s_add_imm(2, 2, 1),
            s_cmp_eq_imm(1, 1),
            cbranch_scc1(5), // -> B5
            s_branch(5 + TAIL as i16 - 1), // -> B6
            // B3:
            s_add_imm(2, 2, 2),
            s_cmp_eq_imm(3, 1),
            cbranch_scc1(1), // -> B5
            s_branch(TAIL as i16), // -> B6
        ];
        // B5 (shared tail): TAIL x `s2 += 1`.
        code.extend(std::iter::repeat_n(s_add_imm(2, 2, 1), TAIL));
        // B6 (merge):
        code.push(s_add_imm(2, 2, 40));
        code.push(S_ENDPGM);
        let (_, res) = run_structured_s(&code, 2);
        assert_eq!(res, expected, "a={a}, b={b}, c={c}");
    }
}

#[test]
fn loop_exit_tests_the_scc_of_s_and_b32() {
    // A loop that branches on the SCC `s_and_b32` writes (no `s_cmp`): the
    // emitter used to leave SCC to the earlier `s_add_u32`'s carry, so the
    // odd/even arm never changed and the loop ran to `VICTORY_LOOP_LIMIT`
    // (s0 = 65536) instead of exiting at 7.
    // 0x00 B0: s0 = 0
    // 0x04 H : s0 += 1; s1 = s0 & 1 (SCC); if SCC goto X
    // 0x10 Y : goto H
    // 0x14 X : if s0 < 6 goto H
    // 0x1c   : endpgm            -> s0 = 7
    let code = [
        s_mov_imm(0, 0),
        s_add_imm(0, 0, 1),
        0x8701_8100, // s_and_b32 s1, s0, 1
        0xBF85_0001, // s_cbranch_scc1 0x14
        0xBF82_FFFC, // s_branch 0x04
        s_cmp_lt_imm(0, 6),
        0xBF85_FFFA, // s_cbranch_scc1 0x04
        S_ENDPGM,
    ];
    let (_, s0) = run_structured_s(&code, 0);
    assert_eq!(s0, 7);
}

#[test]
fn a_nest_of_endless_loops_is_bounded_in_total_not_per_loop() {
    // Both loops branch back on an SCC that is always set, so neither ever
    // leaves by itself. Each loop's own counter restarts when the loop is
    // entered, which alone allowed 65,535 x 65,535 trips of the inner body
    // (minutes on the card: `Xid 109`); the per-lane total across all loops
    // (`loop_total_budget`) caps it at `TOTAL_LOOP_FACTOR` x the loop bound.
    // s4 counts inner-body trips.
    if std::env::var_os("VICTORY_MACHINE_BUDGET").is_some()
        || std::env::var_os("VICTORY_LOOP_LIMIT").is_some()
    {
        return;
    }
    let code = [
        s_mov_imm(2, 0),
        s_mov_imm(4, 0),
        s_add_imm(0, 0, 1),    // O: outer header
        s_mov_imm(1, 0),
        s_add_imm(4, 4, 1),    // I: inner header
        s_cmp_lt_imm(2, 1),    // SCC = 1 (s2 == 0)
        cbranch_scc1(-3),      // -> I
        s_cmp_lt_imm(2, 1),
        cbranch_scc1(-7),      // -> O
        S_ENDPGM,
    ];
    let (_, trips) = run_structured_s(&code, 4);
    let cap = loop_total_budget() as u32;
    assert!(trips > 0, "the inner loop ran");
    assert!(
        trips <= cap + 8,
        "inner body ran {trips} times, over the total cap {cap}"
    );
}

#[test]
fn the_loop_limit_counter_is_emitted_only_when_asked_and_validates() {
    // An endless one-block loop (SCC always set). `VICTORY_LOOP_LIMIT_COUNT=1` adds an atomic add to
    // the mesh probe's buffer (slot 61, null = no count) in the continue block, ahead of the exit.
    if std::env::var_os("VICTORY_MACHINE_BUDGET").is_some() || std::env::var_os("VICTORY_LOOP_LIMIT").is_some() {
        return;
    }
    let code = [s_mov_imm(2, 0), s_add_imm(0, 0, 1), s_cmp_lt_imm(2, 1), cbranch_scc1(-3), S_ENDPGM];
    let atomics = |spirv: &[u8]| count_op(spirv, Op::AtomicIAdd);
    let with_params = || {
        let mut p = make_cs(&code);
        p.layout = vec![victory_shader::native::RootParam { root: victory_shader::native::RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }];
        p
    };
    let plain = crate::driver::translate_program(&with_params()).expect("translates").spirv;
    validate_vk13(&plain);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LOOP_LIMIT_COUNT", "1") };
    let counted = crate::driver::translate_program(&with_params()).expect("translates").spirv;
    validate_vk13(&counted);
    assert_eq!(atomics(&plain), 0, "off: nothing emitted");
    assert_eq!(atomics(&counted), 2, "on: the total word and the loop's own word, in the continue block");
    let (spv, regs) = crate::driver::translate_with_registers(&make_cs(&code)).expect("sim emit");
    validate_vk13(&spv);
    let outcome = sim::run(&spv);
    let s0 = regs.iter().find_map(|&(r, id)| (r == Reg::S(0)).then_some(id)).expect("s0");
    assert!(matches!(outcome.vars.get(&s0), Some(Val::Int(n)) if *n > 0), "the loop still runs to its bound with the count on");
}

#[test]
fn shared_tail_selector_runs_only_the_chosen_tail() {
    // Both arms can enter either large tail or bypass both. They share
    // a region head and merge, so the sink can use one selector.
    for arm in 0..2 {
        for choice in 0..3 {
            let mut code = vec![
                s_mov_imm(0, arm), s_mov_imm(1, choice), s_mov_imm(2, 0),
                s_cmp_eq_imm(0, 1), cbranch_scc1(6),
            ];
            let mut jumps = Vec::new();
            for delta in [1, 2] {
                code.push(s_add_imm(2, 2, delta));
                for value in [1, 2] {
                    code.push(s_cmp_eq_imm(1, value));
                    jumps.push((code.len(), value as usize));
                    code.push(0);
                }
                jumps.push((code.len(), 0));
                code.push(0);
            }
            let mut targets = [0; 3];
            #[allow(clippy::needless_range_loop)] for index in 1..=2 {
                targets[index] = code.len();
                code.extend(std::iter::repeat_n(s_add_imm(2, 2, index as u32), 200));
                jumps.push((code.len(), 0));
                code.push(0);
            }
            targets[0] = code.len();
            code.extend([s_add_imm(2, 2, 10), S_ENDPGM]);
            for (pc, target) in jumps {
                let rel = (targets[target] - pc - 1) as i16;
                code[pc] = if target == 0 { s_branch(rel) } else { cbranch_scc1(rel) };
            }
            let (_, result) = run_structured_s(&code, 2);
            assert_eq!(result, arm + 11 + choice * 200);
        }
    }
}
