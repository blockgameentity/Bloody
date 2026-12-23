//! A compute program's system registers (`compute_inputs`), and the loop
//! that showed they were missing.
//!
//! `TAA_Utilities:CS_Disocclusion` (`fdec2a4f5a462aae`) starts a loop at
//! `v7 = v1 * 8 + v0` and counts up by 64 until it passes 99. With `v0`/`v1`
//! never written its start was undefined and its lanes ran to the 65,535 loop
//! bound (~900 ms a dispatch, `world-rel-70`).

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::enums::BuiltIn;

use super::sim::{self, Val};
use super::tests_valu::{V0, V1, mov, vop1};

/// `COMPUTE_PGM_RSRC2` as CS_Disocclusion has it: 6 user SGPRs, group ids x
/// and y (so in `s6`, `s7`), thread ids x and y (`v0`, `v1`).
const RSRC2: u32 = 6 << 1 | 1 << 7 | 1 << 8 | 1 << 11;

/// Runs `words` as an 8x8 wave64 compute program, with the lane's thread id
/// and group id given, and reads `regs` back (0 for one the module never
/// names).
fn run(words: &[u32], thread: [u32; 3], group: [u32; 3], regs: &[Reg]) -> Vec<u32> {
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: RSRC2,
            threads: [8, 8, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) =
        crate::driver::translate_with_registers(&program).expect("it translates");
    let uvec = |v: [u32; 3]| Val::Comp(v.iter().map(|&c| Val::Int(c)).collect());
    let outcome = sim::run_with(
        &module,
        &[
            (BuiltIn::LocalInvocationId as u32, uvec(thread)),
            (BuiltIn::WorkgroupId as u32, uvec(group)),
        ],
    );
    regs.iter()
        .map(|&reg| {
            let Some(id) = registers.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id) else {
                return 0;
            };
            match outcome.vars.get(&id) {
                Some(Val::Int(v)) => *v,
                Some(Val::Float(v)) => v.to_bits(),
                other => panic!("{reg:?} holds {other:?}"),
            }
        })
        .collect()
}

/// `v0`/`v1` are the lane's thread id in the group and `s6`/`s7` its group
/// id, as the hardware loads them.
#[test]
fn a_compute_program_reads_its_thread_and_group_id() {
    let mut words = Vec::new();
    words.extend(vop1(0x001, 3, V0)); // v_mov_b32 v3, v0
    words.extend(vop1(0x001, 4, V1)); // v_mov_b32 v4, v1
    words.extend(vop1(0x001, 5, 6)); // v_mov_b32 v5, s6
    words.extend(vop1(0x001, 6, 7)); // v_mov_b32 v6, s7
    words.push(0xBF81_0000); // s_endpgm
    let got = run(
        &words,
        [5, 3, 0],
        [11, 2, 0],
        &[Reg::V(3), Reg::V(4), Reg::V(5), Reg::V(6)],
    );
    assert_eq!(got, [5, 3, 11, 2]);
}

/// CS_Disocclusion's prologue and first loop (`0x054..0x150`, its image load
/// and LDS store taken out): the start comes from the thread id, and each lane
/// leaves once its counter passes 99.
fn disocclusion(words_before: &[u32]) -> Vec<u32> {
    let mut w = words_before.to_vec();
    w.extend([
        0xD746_0007, 0x0401_0701, // 0: v_lshl_add_u32 v7, v1, 3, v0
        0x7D08_0EFF, 0x0000_0064, // 2: v_cmp_gt_i32 vcc, 100, v7
        0xBEBE_246A, // 4: s_and_saveexec_b64 s[62:63], vcc
        0xBF88_000E, // 5: s_cbranch_execz done (20)
        0x7E08_0307, // 6: v_mov_b32 v4, v7
        0xBEC0_047E, // 7: s_mov_b64 s[64:65], exec
        0xBEC2_047E, // 8: s_mov_b64 s[66:67], exec
        0xBF82_0002, // 9: s_branch body (12)
        0x87FE_4244, // 10: back: s_and_b64 exec, s[68:69], s[66:67]
        0xBF80_0000, // 11: s_nop 0
        0xBEC4_047E, // 12: body: s_mov_b64 s[68:69], exec
        0x4A08_08C0, // 13: v_add_nc_u32 v4, 64, v4
        0x4A0A_0A81, // 14: v_add_nc_u32 v5, 1, v5 (the test's trip count)
        0x7D22_08FF, 0x0000_0063, // 15: v_cmpx_lt_i32 exec, 99, v4
        0xBF80_0000, // 17: s_nop 0
        0x8AC2_7E42, // 18: s_andn2_b64 s[66:67], s[66:67], exec
        0xBF85_FFF6, // 19: s_cbranch_scc1 back (10)
        0xBEFE_043E, // 20: done: s_mov_b64 exec, s[62:63]
        0xBF81_0000, // 21: s_endpgm
    ]);
    w
}

#[test]
fn disocclusions_loop_starts_at_the_thread_id_and_ends() {
    // (thread x, y) -> v7 = y * 8 + x; the body runs until v4 passes 99.
    for ([x, y], trips) in [([0, 0], 2u32), ([5, 3], 2), ([3, 4], 2), ([4, 4], 1), ([7, 7], 1)] {
        let start = y * 8 + x;
        let got = run(&disocclusion(&[]), [x, y, 0], [0, 0, 0], &[Reg::V(4), Reg::V(5)]);
        assert_eq!(got, [start + 64 * trips, trips], "thread ({x}, {y})");
    }
}

/// The loop shape alone, from a counter the program sets itself: each lane
/// leaves when its own bit of the live mask (`s_andn2_b64 live, live, exec;
/// s_cbranch_scc1`) clears.
#[test]
fn a_lane_leaves_the_live_mask_loop_when_its_bit_clears() {
    for (start, trips) in [(0u32, 2u32), (35, 2), (36, 1), (63, 1)] {
        // `v_lshl_add_u32 v7, v1, 3, v0` with both ids 0 adds 0 to the start:
        // the program's own move sets v0.
        let got = run(&disocclusion(&mov(0, start)), [9, 0, 0], [0, 0, 0], &[Reg::V(4), Reg::V(5)]);
        assert_eq!(got, [start + 64 * trips, trips], "start {start}");
    }
}
