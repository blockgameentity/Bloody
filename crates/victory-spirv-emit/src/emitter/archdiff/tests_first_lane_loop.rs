//! A loop over the set bits of a mask read with `v_readfirstlane_b32`, inside an `if` that
//! narrowed EXEC (`standard_vehicle_2lyr:CS_RaytracingResolve` e8304d77c6dc1a7d at `0x9d38`, the
//! `CS_RaytracingResolve` family of the b4 hang):
//!
//! ```text
//! loop: v_readfirstlane_b32 s44, v114   ; the mask, the same in every EXEC lane
//!       s_ff1_i32_b32 s71, s44          ; its lowest bit
//!       s_lshl_b32 s20, 1, s71
//!       ...                             ; v114 = s44 ^ s20 (a VALU write: EXEC lanes only)
//!       s_cmp_lg_u32 s44, s20           ; more than one bit left?
//!       s_cbranch_scc1 loop
//! ```
//!
//! On the console the branch is the wave's: every lane leaves when the EXEC lanes' mask is down
//! to one bit. In the translation every invocation runs the scalar code with its own copy of the
//! SGPRs, but the read itself is guarded by EXEC (not a collective plan): an invocation outside
//! EXEC keeps a stale s44 that the loop never updates and runs the loop to `VICTORY_LOOP_LIMIT`
//! (65,535 iterations) while the EXEC lanes leave after a few. Measured 2026-12-12: the same with
//! `VICTORY_LANE_NATIVE` on and off (the modules are identical), so not the b4 regression; a
//! per-warp cost wherever a scalar loop condition comes from a lane read under a partial EXEC.
//! `#[ignore]`d until the read hands every invocation the EXEC lanes' word (then it must pass).

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::WgVerdict;

/// Operand codes.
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
fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | dst << 17 | vsrc1 << 9 | src0
}

/// The loop above, wave32: lanes 0-15 in EXEC with the mask `0b1011`, lanes 16-31 out of it
/// holding `lane | 3` (two or more bits) in v1.
fn program() -> NativeProgram {
    let words = [
        0x7C00_0000 | 0xC4 << 17 | (V0 - 256) << 9 | int(16), // v_cmp_gt_u32 vcc, 16, v0
        vop2(0x1C, 1, int(3), 0),                             // v_or_b32 v1, 3, v0
        sop1(0x03, 5, int(11)),                               // s_mov_b32 s5, 0b1011
        sop1(0x3C, 8, VCC_LO),                                // s_and_saveexec_b32 s8, vcc_lo
        vop1(0x01, 1, 5),                                     // v_mov_b32 v1, s5
        // loop (word 5):
        vop1(0x02, 4, V1),               // v_readfirstlane_b32 s4, v1
        sop1(0x13, 6, 4),                // s_ff1_i32_b32 s6, s4
        sop2(0x1E, 7, int(1), 6),        // s_lshl_b32 s7, 1, s6
        sop2(0x12, 9, 7, 4),             // s_xor_b32 s9, s7, s4
        vop1(0x01, 1, 9),                // v_mov_b32 v1, s9
        sopc(0x07, 4, 7),                // s_cmp_lg_u32 s4, s7
        0xBF85_0000 | (-7i16 as u16 as u32), // s_cbranch_scc1 loop
        sop2(0x10, EXEC_LO, EXEC_LO, 8), // s_or_b32 exec_lo, exec_lo, s8
        0xBF81_0000,                     // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `VICTORY_LANE_NATIVE` off, then on.
fn set(on: bool) {
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        if on {
            std::env::remove_var("VICTORY_LANE_NATIVE");
        } else {
            std::env::set_var("VICTORY_LANE_NATIVE", "0");
        }
    }
}

#[test]
#[ignore = "known: lanes outside EXEC run a first-lane loop to the loop limit (module docs)"]
fn a_first_lane_bit_loop_ends_for_lanes_outside_exec() {
    if let Ok(dir) = std::env::var("FIRST_LANE_DUMP") {
        for on in [false, true] {
            set(on);
            let m = victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&program())).expect("translates");
            std::fs::write(format!("{dir}/fl-{on}.spv"), &m.spirv).unwrap();
        }
    }
    for host in [32u32, 64] {
        let v = super::wg_ab::translated_ab(&program(), 7, host, &set);
        println!("host {host}: {v:?}");
        assert!(matches!(v, WgVerdict::Match { .. }), "host {host}: {v:?}");
    }
}
