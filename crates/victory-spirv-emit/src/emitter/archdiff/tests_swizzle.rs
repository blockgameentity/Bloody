//! `ds_swizzle_b32` / `ds_bpermute_b32` read 0 from a source lane outside EXEC
//! (`Emitter::shuffle_from_exec`): the whole-workgroup differential, native
//! model against the translated module on a 32-lane host.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

/// EXEC = lanes 32..39 of the wave; then `v2 = swizzle(v1, xor 8)` (sources
/// 40..47: outside EXEC), `v5 = swizzle(v1, xor 1)` (sources inside), and
/// `v3 = bpermute(v1 from lane l + 8)` (outside again).
fn program() -> NativeProgram {
    let words: [u32; 19] = [
        0x7E04_0280, // v_mov_b32 v2, 0 (and v3..v5: every lane ends with them defined)
        0x7E06_0280,
        0x7E08_0280,
        0x7E0A_0280,
        0xD746_0001, // v_lshl_add_u32 v1, v0, 4, 7
        0x021D_0900,
        0x2C0C_0083, // v_lshrrev_b32 v6, 3, v0
        0x7DA4_0C84, // v_cmpx_eq_u32 exec, 4, v6 (lanes 32..39)
        0xD8D4_201F, // ds_swizzle_b32 v2, v1 offset:0x201f (bitmask: lane ^ 8)
        0x0200_0001,
        0xD8D4_041F, // ds_swizzle_b32 v5, v1 offset:0x041f (bitmask: lane ^ 1)
        0x0500_0001,
        0xD746_0004, // v_lshl_add_u32 v4, v0, 2, 32
        0x0281_0500,
        0xDACC_0000, // ds_bpermute_b32 v3, v4, v1
        0x0300_0104,
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xBF81_0000, // s_endpgm
        0xBF81_0000,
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

#[test]
fn the_module_passes_spirv_val() {
    set(true);
    victory_shader::emit::set_host_max_wave(32);
    let m = crate::driver::translate_program(&program()).expect("translates").spirv;
    victory_shader::emit::set_host_max_wave(0);
    if let Some(e) = crate::emitter::tests::validate(&m) {
        panic!("invalid SPIR-V: {e}");
    }
}

fn set(on: bool) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_SWIZZLE_EXEC", if on { "1" } else { "0" }) };
}

#[test]
fn reads_from_lanes_outside_exec_are_zero_as_on_the_console() {
    set(true);
    for seed in 1..4 {
        match wg::compare(&program(), seed, 32, None) {
            WgVerdict::Match { .. } => {}
            other => {
                println!("seed {seed}: {other:?}");
                panic!("seed {seed}: {other:?}")
            }
        }
    }
}

#[test]
fn the_plain_shuffle_reads_stale_registers() {
    set(false);
    let differs = (1..4).any(|seed| matches!(wg::compare(&program(), seed, 32, None), WgVerdict::Mismatch(_)));
    assert!(differs, "without the rule the inactive sources' registers show through");
}

/// Every lane names lane `l + 40` (the other half for lanes 0..23 and 32..55):
/// GFX10 wave64 `ds_bpermute_b32` permutes within each half of 32 lanes, so it
/// reads lane `(l & 32) | (l + 8) & 31`, in the native model and in the
/// translation alike, on both host widths.
#[test]
fn bpermute_stays_in_its_half_of_the_wave() {
    set(true);
    let words: [u32; 9] = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0xD746_0001, // v_lshl_add_u32 v1, v0, 4, 7
        0x021D_0900,
        0x4A08_00A8, // v_add_nc_u32 v4, 40, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xDACC_0000, // ds_bpermute_b32 v3, v4, v1
        0x0300_0104,
        0xBF81_0000, // s_endpgm
        0xBF81_0000,
    ];
    let p = NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..program() };
    for host in [32, 64] {
        for seed in 1..3 {
            match wg::compare(&p, seed, host, None) {
                WgVerdict::Match { .. } => {}
                other => panic!("host {host} seed {seed}: {other:?}"),
            }
        }
    }
}
