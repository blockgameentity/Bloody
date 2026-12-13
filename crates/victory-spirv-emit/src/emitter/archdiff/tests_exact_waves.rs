//! The exact lane plan on a workgroup of several console waves (`lane_exact::waves_wanted`),
//! against the console reference (`wg::compare`, host subgroups of 32).
//!
//! The idiom is `CS_ShadowRenderTiled*`'s (cascadeshadows_rendering, 8 x 16 / 16 x 16 threads,
//! vodka `by_hash/whole.rs` `LanePairs`): `v_cmp .. vcc; s_bcnt1_i32_b64 s, vcc;
//! s_cbranch_scc0 skip` takes a path for the whole console wave when any lane of it asks. Lane 40
//! (the upper host subgroup of console wave 0) is the only one asking: the console runs the path
//! in all 64 lanes of wave 0 and in none of wave 1. A host subgroup that counts only its own 32
//! lanes skips it in lanes 0-31.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

const VCC_LO: u32 = 106;
fn int(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}
fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | dst << 17 | vsrc1 << 9 | src0
}

fn make(words: &[u32], threads: [u32; 3]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Invocation 40 alone asks (`v_cmp_eq_u32 vcc, 40, v0`: wave 0's upper half), the count
/// branches, the path writes `v3 = 7`.
fn count_program(threads: [u32; 3]) -> NativeProgram {
    make(
        &[
            0x7C00_0000 | 0xC2 << 17 | int(40), // v_cmp_eq_u32 vcc, 40, v0
            sop1(0x10, 2, VCC_LO),              // s_bcnt1_i32_b64 s2, vcc
            0xBF84_0001,                        // s_cbranch_scc0 +1
            vop1(0x01, 3, int(7)),              // v_mov_b32 v3, 7
            0xBF81_0000,                        // s_endpgm
        ],
        threads,
    )
}

/// `v_readlane_b32 s3, v1, 40` in every console wave: its own lane 40, not wave 0's.
fn readlane_program(threads: [u32; 3]) -> NativeProgram {
    make(
        &[
            vop2(0x25, 1, int(1), 0), // v_add_nc_u32 v1, 1, v0
            0xD760_0003,
            0x0001_5101,              // v_readlane_b32 s3, v1, 40
            vop1(0x01, 3, 3),         // v_mov_b32 v3, s3
            0xBF81_0000,
        ],
        threads,
    )
}

fn validates(program: &NativeProgram) {
    let m = victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(program)).expect("translates");
    if let Some(reason) = crate::validate::validate(&m.spirv).reason() {
        panic!("spirv-val: {reason}");
    }
}

fn set_waves(on: bool) {
    // SAFETY: nextest runs each test in its own process; these tests are single-threaded.
    unsafe {
        if on {
            std::env::remove_var("VICTORY_LANE_EXACT_WAVES");
        } else {
            std::env::set_var("VICTORY_LANE_EXACT_WAVES", "0");
        }
        std::env::set_var("ARCHDIFF_NO_UB", "1");
    }
}

#[test]
fn a_wave_count_is_the_console_waves_in_a_workgroup_of_several() {
    for threads in [[128, 1, 1], [256, 1, 1]] {
        let program = count_program(threads);
        set_waves(true);
        validates(&program);
        for seed in [7u64, 8, 9] {
            let v = wg::compare(&program, seed, 32, None);
            println!("{threads:?} seed {seed}: {v:?}");
            assert!(matches!(v, WgVerdict::Match { .. }), "{threads:?} seed {seed}: {v:?}");
        }
        // The old plan: each host subgroup counts its own lanes (lanes 0-31 of wave 0 skip it).
        set_waves(false);
        let old = wg::compare(&program, 7, 32, None);
        println!("{threads:?} old: {old:?}");
        assert!(matches!(old, WgVerdict::Mismatch(_)), "{threads:?}: the half-wave count should differ: {old:?}");
    }
}

#[test]
fn a_readlane_of_the_upper_half_reads_its_own_console_wave() {
    for threads in [[128, 1, 1], [256, 1, 1]] {
        let program = readlane_program(threads);
        set_waves(true);
        validates(&program);
        for seed in [7u64, 8] {
            let v = wg::compare(&program, seed, 32, None);
            println!("{threads:?} seed {seed}: {v:?}");
            assert!(matches!(v, WgVerdict::Match { .. }), "{threads:?} seed {seed}: {v:?}");
        }
    }
}
