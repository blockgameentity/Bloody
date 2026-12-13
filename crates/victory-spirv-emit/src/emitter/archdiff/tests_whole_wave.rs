//! `whole_wave.rs` against the console reference (`wg::compare`): an `s_cbranch_execz` region
//! that switches to whole-wave mode runs its whole-wave section in every lane of the console
//! wave once one lane is in EXEC, and is skipped only when none is.
//!
//! The program (`program`): lanes with `tid < lanes` in EXEC, then over an `s_cbranch_execz`
//! `s4 = 2`, `s_or_saveexec s10, -1`, `v2 = s10 ? tid + 1 : 0`, `v2 += v2[lane - 1]` (DPP
//! `row_shr:1`), `s3 = v2[20]` (a lane outside EXEC), EXEC back, `v3 = s3`. A console wave with
//! no lane in EXEC keeps `s4 = 1`; one with lanes 0-19 in EXEC reads lane 20's `20` into `s3`.
//! Before the change lane 20 jumped over the region, so the readlane read an invocation that is
//! not there.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
fn int(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}
fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | dst << 17 | vsrc1 << 9 | src0
}

/// The program for a console wave of 32 or 64 lanes and a workgroup of `threads`.
pub(super) fn program(wave64: bool, lanes: u32, threads: u32) -> NativeProgram {
    // The `_b64` forms of `s_and_saveexec`, `s_or_saveexec`, `s_mov` exec and `s_or` exec.
    let (and_saveexec, or_saveexec, mov, or) = if wave64 { (0x24, 0x25, 0x04, 0x11) } else { (0x3C, 0x3D, 0x03, 0x10) };
    let words = [
        0x7C00_0000 | 0xC4 << 17 | int(lanes), // v_cmp_gt_u32 vcc, lanes, v0
        vop2(0x25, 1, int(1), 0),              // v_add_nc_u32 v1, 1, v0
        sop1(0x03, 4, int(1)),                 // s_mov_b32 s4, 1
        sop1(and_saveexec, 8, VCC_LO),         // s_and_saveexec s8, vcc
        0xBF88_000A,                           // s_cbranch_execz end (10 words)
        sop1(0x03, 4, int(2)),                 // s_mov_b32 s4, 2
        sop1(or_saveexec, 10, 0xC1),           // s_or_saveexec s10, -1
        0xD501_0002,                           // v_cndmask_b32 v2, 0, v1, s10
        0x002A_0280,
        0x4A04_04FA, // v_add_nc_u32 v2, v2, v2 row_shr:1 bound_ctrl:1
        0xFF09_1102,
        0xD760_0003, // v_readlane_b32 s3, v2, 20
        0x0001_2902,
        sop1(mov, EXEC_LO, 10),        // s_mov exec, s10
        vop1(0x01, 3, 3),              // v_mov_b32 v3, s3
        sop2(or, EXEC_LO, EXEC_LO, 8), // end: s_or exec, exec, s8
        0xBF81_0000,                   // s_endpgm
    ];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [threads, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

pub(super) fn set_switch(on: bool) {
    // SAFETY: nextest runs each test in its own process; these tests are single-threaded.
    unsafe {
        if on {
            std::env::remove_var("VICTORY_WHOLE_WAVE_SKIP");
        } else {
            std::env::set_var("VICTORY_WHOLE_WAVE_SKIP", "0");
        }
    }
}

fn spirv_val(program: &NativeProgram, host: u32) {
    let m = victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(program)).expect("translates");
    if let Some(reason) = crate::validate::validate(&m.spirv).reason() {
        panic!("host {host}: spirv-val: {reason}");
    }
}

/// Matches with the change, and differs from the console without it.
fn proves(program: &NativeProgram, host: u32, what: &str) {
    set_switch(true);
    spirv_val(program, host);
    for seed in [7u64, 8, 9] {
        let v = wg::compare(program, seed, host, None);
        println!("{what} host {host} seed {seed}: {v:?}");
        assert!(matches!(v, WgVerdict::Match { .. }), "{what}, host {host}, seed {seed}: {v:?}");
    }
    set_switch(false);
    let old = wg::compare(program, 7, host, None);
    println!("{what} host {host} old: {old:?}");
    assert!(matches!(old, WgVerdict::Mismatch(_)), "{what}, host {host}: the per-lane skip should differ: {old:?}");
}

/// Two console waves of 32: lanes 0-19 of the first in EXEC, none of the second (a whole host
/// subgroup inactive, which must skip the region: `s4` stays 1 there).
#[test]
fn a_wave32_scan_in_a_skipped_region_runs_in_every_lane() {
    let program = program(false, 20, 64);
    for host in [32u32, 64] {
        proves(&program, host, "wave32");
    }
}

/// The same with a wave64 on a 64-lane host (one subgroup per console wave), two console waves.
#[test]
fn a_wave64_scan_in_a_skipped_region_runs_in_every_lane_on_a_64_lane_host() {
    // SAFETY: as `set_switch`. The compares leave mask high dwords unstored (one dword a lane bit).
    unsafe { std::env::set_var("ARCHDIFF_NO_UB", "1") };
    proves(&program(true, 20, 128), 64, "wave64");
}

/// No lane of any wave in EXEC: the region is skipped everywhere (`s4` stays 1), before and after.
#[test]
fn a_region_no_lane_enters_is_skipped() {
    set_switch(true);
    let program = program(false, 0, 64);
    for host in [32u32, 64] {
        let v = wg::compare(&program, 7, host, None);
        assert!(matches!(v, WgVerdict::Match { .. }), "host {host}: {v:?}");
    }
}

/// A split wave64 that is the whole workgroup (the exact plan, `lane_exact.rs`): every region
/// was entered by every invocation, so the whole-wave section also ran in a wave with no lane in
/// EXEC (`s4 = 2`). Now the region's test is the two halves' counts exchanged at its branch:
/// the upper half empty (20), both halves (40) and no lane at all (0) match the console.
#[test]
fn a_split_wave64_workgroup_skips_only_when_the_whole_wave_is_outside() {
    // SAFETY: as `set_switch`.
    unsafe { std::env::set_var("ARCHDIFF_NO_UB", "1") };
    // The old split plan: the narrow lane plan (default since 2026-12-14) has its own skip rule.
    unsafe { std::env::set_var("VICTORY_LANE_EXACT_LOOPS", "0") };
    for lanes in [20u32, 40] {
        let program = program(true, lanes, 64);
        set_switch(true);
        spirv_val(&program, 32);
        for seed in [7u64, 8] {
            let v = wg::compare(&program, seed, 32, None);
            println!("split {lanes} seed {seed}: {v:?}");
            assert!(matches!(v, WgVerdict::Match { .. }), "{lanes} lanes, seed {seed}: {v:?}");
        }
    }
    proves(&program(true, 0, 64), 32, "split wave64, no lane in EXEC");
}

