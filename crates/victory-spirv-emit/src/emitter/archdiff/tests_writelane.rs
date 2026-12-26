//! `guard::ignores_exec` against the console reference: `v_writelane_b32` writes its lane whatever EXEC holds.

use super::wg::{self, WgVerdict};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

const END: u32 = 0xBF81_0000;

pub(super) fn program(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xFA00_0000,
        0x3404_0083, // v_lshlrev_b32 v2, 3, v0
    ];
    words.extend(body);
    words.push(END);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7 | 2 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

const NARROW: [u32; 2] = [
    0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
    0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
];

/// `ptfx_CS_FarScatter_*` at 0x1fd4: the EXEC to come back to, spilled where 56 lanes are off.
fn spilled_mask() -> NativeProgram {
    let mut code = NARROW.to_vec();
    code.extend([
        0xD761_0003, 0x0001_0006, // v_writelane_b32 v3, s6, 0
        0xD761_0003, 0x0001_0207, // v_writelane_b32 v3, s7, 1
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBE87_0380, // s_mov_b32 s7, 0
        0xD760_0006, 0x0001_0103, // v_readlane_b32 s6, v3, 0
        0xD760_0007, 0x0001_0303, // v_readlane_b32 s7, v3, 1
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xE070_1000, 0x8002_0002, // buffer_store_dword v0, v2, s[8:11], 0 offen
    ]);
    program(&code)
}

/// A lane outside EXEC of a register that also holds vector data.
fn written_lane() -> NativeProgram {
    let mut code = vec![
        0xBE8C_0385, // s_mov_b32 s12, 5
        0x7E06_0300, // v_mov_b32 v3, v0
    ];
    code.extend(NARROW);
    code.extend([
        0xD761_0003, 0x0001_280C, // v_writelane_b32 v3, s12, 20
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xE070_1000, 0x8002_0302, // buffer_store_dword v3, v2, s[8:11], 0 offen
    ]);
    program(&code)
}

#[test]
fn a_writelane_under_a_narrow_exec_writes_its_lane() {
    let programs = [spilled_mask(), written_lane()];
    for p in &programs {
        for host in [32, 64] {
            for seed in 7..10 {
                let v = wg::compare(p, seed, host, None);
                assert!(matches!(v, WgVerdict::Match { stores: 64, .. }), "host {host} seed {seed}: {v:?}");
            }
        }
    }
    crate::emitter::switch::off_in_this_test("VICTORY_WRITELANE_NO_EXEC");
    for p in &programs {
        let v = wg::compare(p, 7, 32, None);
        assert!(matches!(v, WgVerdict::Mismatch(_)), "the guarded form loses the write: {v:?}");
    }
}

/// `v3[0] = 0; if (lane < 8) { v3[0] = 5 }`, the region behind an `s_cbranch_execz` that is not taken; every lane stores the word.
fn spilled_behind_a_skip() -> NativeProgram {
    let mut code = vec![
        0xBE8C_0385, // s_mov_b32 s12, 5
        0xBE8D_0380, // s_mov_b32 s13, 0
        0xD761_0003, 0x0001_000D, // v_writelane_b32 v3, s13, 0
    ];
    code.extend(NARROW);
    code.extend([
        0xBF88_0002, // s_cbranch_execz +2
        0xD761_0003, 0x0001_000C, // v_writelane_b32 v3, s12, 0
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD760_000D, 0x0001_0103, // v_readlane_b32 s13, v3, 0
        0x7E08_020D, // v_mov_b32 v4, s13
        0xE070_1000, 0x8002_0402, // buffer_store_dword v4, v2, s[8:11], 0 offen
    ]);
    program(&code)
}

fn stale_lanes(value: &str) {
    // SAFETY: nextest runs each test in its own process; this one is single-threaded.
    unsafe { std::env::set_var("VICTORY_STALE_LANES", value) };
}

#[test]
fn a_writelane_in_a_region_some_lanes_skip_is_seen_by_all() {
    stale_lanes("1");
    let p = spilled_behind_a_skip();
    for host in [32, 64] {
        let v = wg::compare(&p, 7, host, None);
        assert!(matches!(v, WgVerdict::Match { stores: 64, .. }), "host {host}: {v:?}");
    }
    stale_lanes("0");
    let v = wg::compare(&p, 7, 32, None);
    assert!(matches!(v, WgVerdict::Mismatch(_)), "the lanes that skip keep the old word: {v:?}");
}

#[test]
fn a_region_that_writes_another_lane_keeps_its_skip() {
    stale_lanes("1");
    let mut p = spilled_behind_a_skip();
    // The region's `v_writelane_b32 v3, s12, 0` (word 11) writes lane 1; lane 0 is read.
    let at = p.code.windows(4).rposition(|w| w == 0x0001_000Cu32.to_le_bytes()).expect("the region's write");
    p.code[at..at + 4].copy_from_slice(&0x0001_020Cu32.to_le_bytes());
    let on = crate::driver::translate_program(&p).expect("translates").spirv;
    stale_lanes("0");
    let off = crate::driver::translate_program(&p).expect("translates").spirv;
    assert!(on == off, "no lane reads a word it missed");
}
