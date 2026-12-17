//! `wave_branches.rs` against the console reference (`wg::compare`): a lane elected behind an
//! `s_cbranch_vccnz` is one lane of the console's wave, also where the host runs it as two halves.
//!
//! The shape of `hair:CS_HairTileClassify`, which appended every hair tile twice: a compare every lane
//! answers alike, the branch on it, then `s_ff1_i32_b64 s3, exec`. Per lane, the block behind the branch is
//! no point both halves are known to reach, so the upper half elected its own lane 32.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

/// `s4 = value`; with `s4 != 0`, `v3 = ff1(exec)` over a wave64 that is the whole workgroup.
fn program(value: u32) -> NativeProgram {
    let words = [
        0xBE84_0380 + value, // s_mov_b32 s4, value
        0x7E04_0204,         // v_mov_b32 v2, s4
        0x7E06_02C1,         // v_mov_b32 v3, -1
        0x7D84_0480,         // v_cmp_eq_u32 vcc, 0, v2
        0xBF87_0002,         // s_cbranch_vccnz end
        0xBE83_147E,         // s_ff1_i32_b64 s3, exec
        0x7E06_0203,         // v_mov_b32 v3, s3
        0xBF81_0000,         // end: s_endpgm
    ];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect(),
    }
}

#[test]
fn a_lane_elected_behind_a_mask_branch_is_the_whole_waves() {
    // SAFETY: nextest runs each test in its own process; this one is single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_NO_UB", "1") };
    for value in [0, 1] {
        for host in [32u32, 64] {
            let v = wg::compare(&program(value), 7, host, None);
            assert!(matches!(v, WgVerdict::Match { .. }), "s4 = {value}, host {host}: {v:?}");
        }
    }
    fixed_lane_loop();
    unsafe { std::env::set_var("VICTORY_WAVE_BRANCHES", "0") };
    let old = wg::compare(&program(1), 7, 32, None);
    assert!(matches!(old, WgVerdict::Mismatch(_)), "each half elects its own lane without the change: {old:?}");
}

// Run before the negative control switches wave branches off in this process.
// Lane zero votes to exit. If each half votes alone, the upper half spins.
fn fixed_lane_loop() {
    let mut p = program(0);
    let words: [u32; 8] = [
        0x7E02_0300,              // v_mov_b32 v1, v0
        0xD760_000A, 0x0001_4101, // loop: v_readlane_b32 s10, v1, 32
        0x7E04_020A,              // v_mov_b32 v2, s10
        0x7D84_0080,              // v_cmp_eq_u32 vcc, 0, v0
        0xBF86_FFFB,              // s_cbranch_vccz loop
        0x7E06_0302,              // v_mov_b32 v3, v2
        0xBF81_0000,              // s_endpgm
    ];
    p.code = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let (loops, end) = super::tests_rt_loops::translated_trips(&p, 7).unwrap();
    assert!(end.starts_with("ended"), "{end}");
    assert!(loops.iter().any(|(_, f, n, _)| f == "entry" && *n == 1), "{loops:?}");
    assert!(loops.iter().all(|(_, _, n, _)| *n <= 1), "{loops:?}");
    for host in [32, 64] {
        let v = wg::compare(&p, 7, host, None);
        assert!(matches!(v, WgVerdict::Match { .. }), "host {host}: {v:?}");
    }
}
