//! `v_mov_b32 v1, s9` + `v_readfirstlane_b32 s4, v1` in a scalar bit loop on a wave64 whose upper
//! half has no lane in EXEC (`readfirst_mov.rs`; `ptfx_CS_lightAtlas_Sprite` 5b5e531f at `0x3978`).
//! Lanes 0-31 are in EXEC, lanes 32-63 are not, so the host's second subgroup has an empty ballot:
//! its read answered lane 0's `v1`, which the `v_mov` never wrote there, `s4` never changed and the
//! "more than one bit left" branch ran that half to `VICTORY_LOOP_LIMIT`.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::WgVerdict;

const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const V0: u32 = 256;
const V1: u32 = 257;
fn int(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}
fn sopc(op: u32, a: u32, b: u32) -> u32 {
    0xBF00_0000 | op << 16 | b << 8 | a
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}

/// `copy_in_loop`: the `v_mov` is the loop's first instruction (the light loop's shape); otherwise
/// it is before the loop and the read is the loop's first (nothing for the peephole to take).
pub(super) fn program() -> NativeProgram {
    let words = [
        0x7C00_0000 | 0xC4 << 17 | (V0 - 256) << 9 | int(32), // v_cmp_gt_u32 vcc, 32, v0
        sop1(0x03, 9, int(11)),                               // s_mov_b32 s9, 0b1011
        sop1(0x24, 10, VCC_LO),                               // s_and_saveexec_b64 s[10:11], vcc
        // loop (word 3):
        vop1(0x01, 1, 9),                // v_mov_b32 v1, s9
        vop1(0x02, 4, V1),               // v_readfirstlane_b32 s4, v1
        sop1(0x13, 6, 4),                // s_ff1_i32_b32 s6, s4
        sop2(0x1E, 7, int(1), 6),        // s_lshl_b32 s7, 1, s6
        sop2(0x12, 9, 7, 4),             // s_xor_b32 s9, s7, s4
        sopc(0x07, 4, 7),                // s_cmp_lg_u32 s4, s7
        0xBF85_0000 | (-7i16 as u16 as u32), // s_cbranch_scc1 loop
        sop2(0x11, EXEC_LO, EXEC_LO, 10), // s_or_b64 exec, exec, s[10:11]
        0xBF81_0000,                     // s_endpgm
    ];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn verdict(host: u32) -> WgVerdict {
    // A bit loop that does not end is 65,535 trips of ~10 simulator steps.
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_STEPS", "200000");
        std::env::set_var("ARCHDIFF_NO_UB", "1");
    }
    super::wg::compare(&program(), 7, host, None)
}

#[test]
fn a_half_with_no_lane_in_exec_leaves_a_scalar_bit_loop() {
    for host in [32u32, 64] {
        let v = verdict(host);
        println!("host {host}: {v:?}");
        assert!(matches!(v, WgVerdict::Match { .. }), "host {host}: {v:?}");
    }
}

/// The old behaviour (`VICTORY_READFIRST_MOV=0`) on host 32: the empty half never leaves the loop
/// (the simulator's step limit stops it), so the program is not the reference's.
#[test]
fn without_the_peephole_the_empty_half_does_not_leave() {
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_READFIRST_MOV", "0") };
    // The narrow lane plan (default since 2026-12-14) fixes the empty half on its own: test the old plan.
    unsafe { std::env::set_var("VICTORY_LANE_EXACT_LOOPS", "0") };
    let v = verdict(32);
    assert!(!matches!(v, WgVerdict::Match { .. }), "{v:?}");
}
