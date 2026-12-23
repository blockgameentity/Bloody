//! The cascade search of `PS_AlphaPrepass` (7450116f6475494a at `0x1400..0x1508`, the same
//! words in 9b657489bb885339 at `0x1400..0x1510`), run as one whole wave64 workgroup on both
//! sides with the constant buffer as a bounded table view (`fake::VIEW0`).
//!
//! ```text
//! s11 = 0; c = cb[0x4b0]; w = cb[0x50c]
//! loop: p = (c.w * v16 + c.x, c.w * v15 + c.y, w * v14 + c.z)
//!       out = any |p| > 1                       ; per lane
//!       go  = out && (cb[0x72c] - 1) >u s11     ; unsigned: a count of 0 never stops it
//!       lanes = lanes & go; if none: exit
//!       s11 += 1; c = cb[0x4b0 + 16 s11]; w = cb[0x50c + 16 s11]
//! ```
//!
//! The only data-dependent exit besides the count is the lanes coming in range. On the console
//! an `s_buffer_load` past the view's `NUM_RECORDS` reads 0, so `p = (0, 0, 0)`: every lane is
//! in range at the first record past the end, whatever the count says. Without a range check
//! the translation reads the bytes behind the view (its neighbour in the upload ring) and the
//! loop runs as long as they keep a lane out of range: up to `VICTORY_LOOP_LIMIT` (65,535)
//! iterations per invocation, two guarded SMEM reads each.
//!
//! The case built here: a 0x800-byte constant buffer (a 0x730-byte layout rounded to the CBV's
//! 256) whose count dword (0x72c) is 0 and every other byte `0x41` (12.08 as a float), and the
//! same bytes behind it. The console leaves at `s11 = 53` (`0x4b0 + 16 * 53 = 0x800`).

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

use super::fake::{Mem, PATTERN, VIEW0, View0};
use super::wg::{self, WgVerdict};
use crate::emitter::smem_bounds::SmemMode;

/// Iterations the translation may run (the default is 65,535: slow on the simulator).
const LIMIT: u32 = 400;

/// The native loop, verbatim (7450116f6475494a `0x1400..0x150c`).
const LOOP: &[u32] = &[
    0xF428_001A, 0xFA00_04B0, // s_buffer_load_dwordx4 s[0:3], s[52:55], 0x4b0
    0xF420_011A, 0xFA00_050C, // s_buffer_load_dword s4, s[52:55], 0x50c
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x0E00_1913, // v_mul_legacy_f32 v0, v19, v12
    0xBE86_047E, // s_mov_b64 s[6:7], exec
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xD54B_0006, 0x0002_2003, // v_fma_f32 v6, s3, v16, s0
    0xD54B_0012, 0x000A_1C04, // v_fma_f32 v18, s4, v14, s2
    0xD54B_0011, 0x0006_1E03, // v_fma_f32 v17, s3, v15, s1
    0xBE84_047E, // s_mov_b64 s[4:5], exec
    0xBF82_0013, // s_branch 0x1490
    0x87FE_0600, // 0x1448: s_and_b64 exec, s[0:1], s[6:7]
    0x810B_810B, // s_add_i32 s11, s11, 1
    0x8F00_840B, // s_lshl_b32 s0, s11, 4
    0x8101_FF00, 0x0000_04B0, // s_add_i32 s1, s0, 0x4b0
    0x810A_FF00, 0x0000_050C, // s_add_i32 s10, s0, 0x50c
    0xF428_001A, 0x0200_0000, // s_buffer_load_dwordx4 s[0:3], s[52:55], s1
    0xF420_029A, 0x1400_0000, // s_buffer_load_dword s10, s[52:55], s10
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xD54B_0006, 0x0002_2003, // v_fma_f32 v6, s3, v16, s0
    0xD54B_0011, 0x0006_1E03, // v_fma_f32 v17, s3, v15, s1
    0xD54B_0012, 0x000A_1C0A, // v_fma_f32 v18, s10, v14, s2
    0xBEFD_0380, // 0x1490: s_mov_b32 null, 0
    0xD404_0100, 0x0001_E506, // v_cmp_gt_f32 s[0:1], |v6|, 1.0
    0xD404_0102, 0x0001_E511, // v_cmp_gt_f32 s[2:3], |v17|, 1.0
    0x7E04_020B, // v_mov_b32 v2, s11
    0x7E26_0280, // v_mov_b32 v19, 0
    0x8880_0200, // s_or_b64 s[0:1], s[0:1], s[2:3]
    0xD404_0102, 0x0001_E512, // v_cmp_gt_f32 s[2:3], |v18|, 1.0
    0x8880_0200, // s_or_b64 s[0:1], s[0:1], s[2:3]
    0xD501_0001, 0x0001_8280, // v_cndmask_b32 v1, 0, -1, s[0:1]
    0xBE80_2400, // s_and_saveexec_b64 s[0:1], s[0:1]
    0xBF88_0009, // s_cbranch_execz 0x14f0
    0xBF80_0000, // s_nop
    0xF420_009A, 0xFA00_072C, // s_buffer_load_dword s2, s[52:55], 0x72c
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8102_C102, // s_add_i32 s2, s2, -1
    0xBF08_0B02, // s_cmp_gt_u32 s2, s11
    0x8502_80C1, // s_cselect_b32 s2, -1, 0
    0x7E26_0202, // v_mov_b32 v19, s2
    0xBF80_0000, // s_nop
    0xBEFE_0400, // 0x14f0: s_mov_b64 exec, s[0:1]
    0x7D84_26C1, // v_cmp_eq_u32 vcc, -1, v19
    0x8980_C16A, // s_xor_b64 s[0:1], vcc, -1
    0xBE80_2400, // s_and_saveexec_b64 s[0:1], s[0:1]
    0x8A86_7E06, // s_andn2_b64 s[6:7], s[6:7], exec
    0xBF85_FFD0, // s_cbranch_scc1 0x1448
    0xBEFE_0404, // s_mov_b64 exec, s[4:5]
];

/// The loop in a wave64 compute program: the view in `s[52:55]` (table descriptor 0), the
/// lane's direction `v14 = v15 = v16 = lane` (so every lane starts out of range), and the
/// iteration it left at (`v2`), its out-of-range mask (`v1`) and two coordinates stored per lane.
fn program() -> NativeProgram {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0D02, // s_load_dwordx4 s[52:55], s[4:5], 0x0   (the constant buffer)
        0xFA00_0000,
        0xF408_0302, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (where results go)
        0xFA00_0020,
        0x3406_0084, // v_lshlrev_b32 v3, 4, v0
        0x7E1C_0D00, // v_cvt_f32_u32 v14, v0
        0x7E1E_030E, // v_mov_b32 v15, v14
        0x7E20_030E, // v_mov_b32 v16, v14
        0x7E18_0280, // v_mov_b32 v12, 0   (read by the loop's first `v_mul_legacy_f32`)
        0x7E26_0280, // v_mov_b32 v19, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    words.extend_from_slice(LOOP);
    words.extend_from_slice(&[
        0x7E28_0302, // v_mov_b32 v20, v2
        0x7E2A_0301, // v_mov_b32 v21, v1
        0x7E2C_0306, // v_mov_b32 v22, v6
        0x7E2E_0311, // v_mov_b32 v23, v17
        0xE078_1000, // buffer_store_dwordx4 v[20:23], v3, s[12:15], 0 offen
        0x8003_1403,
        0xBF81_0000, // s_endpgm
    ]);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7 | 2 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Memory: every byte `0x41`, except the count dword at constant-buffer offset `0x72c`, 0.
fn pattern() -> &'static [u32] {
    let mut words = vec![0x4141_4141u32; 4096];
    // The view's data base (table 0, descriptor 0) is 2 bytes off a word: the count straddles two words.
    let at = Mem::data_base(0, 1) + 0x72c;
    for w in [at & !3, (at & !3) + 4] {
        let k = (w / 4) as usize % words.len();
        let keep = if w < at { 0x0000_ffffu32 } else { 0xffff_0000 };
        words[k] &= keep;
    }
    Box::leak(words.into_boxed_slice())
}

/// The whole-workgroup verdict at host wave 32, with the SMEM range check as given and a
/// constant buffer of `len` bytes.
fn run(mode: SmemMode, len: u32) -> WgVerdict {
    crate::emitter::smem_bounds::force(Some(mode));
    crate::emitter::load_bounds::force(Some(false));
    PATTERN.with(|p| p.set(Some(pattern())));
    VIEW0.with(|v| v.set(Some(View0 { stride: 4, byte_len: len, raw: true })));
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    // `ARCHDIFF_NO_UB`: a wave64 compare leaves the mask's high dword unstored (one bit per
    // lane is one dword), which the simulator notes as undefined reads (`tests_sgpr_uniform`).
    unsafe {
        std::env::set_var("VICTORY_LOOP_LIMIT", LIMIT.to_string());
        std::env::set_var("ARCHDIFF_NO_UB", "1");
    }
    let v = wg::compare(&program(), 7, 32, None);
    VIEW0.with(|v| v.set(None));
    PATTERN.with(|p| p.set(None));
    crate::emitter::load_bounds::force(None);
    crate::emitter::smem_bounds::force(None);
    v
}

#[test]
fn the_cascade_loop_ends_on_the_console_and_runs_to_the_limit_unchecked() {
    crate::emitter::switch::off_in_this_test("VICTORY_SPIRV_MEM2REG");
    let listing = victory_shader::gfx10::decode(&program().code).unwrap();
    let text: Vec<String> = listing.iter().map(|i| i.text(true)).collect();
    assert!(text.iter().any(|t| t.starts_with("s_cmp_gt_u32")), "{text:#?}");
    assert!(text.iter().any(|t| t.starts_with("s_cbranch_scc1")), "{text:#?}");

    // 0x800 bytes: the count (0x72c) is in the view and 0; the array runs out at s11 = 53.
    // 0x500 bytes: the count itself is past the view (0 on the console); out at s11 = 5.
    for (len, exit) in [(0x800u32, 53u32), (0x500, 5)] {
        let unchecked = run(SmemMode::Off, len);
        println!("{len:#x} unchecked: {unchecked:?}");
        let WgVerdict::Mismatch(m) = &unchecked else { panic!("unchecked: {unchecked:?}") };
        let all = format!("{m:?}");
        assert!(all.contains(&format!("native {exit:#x}")), "the console leaves at the record past the view: {all}");
        assert!(
            all.contains(&format!("translated {LIMIT:#x}")) || all.contains(&format!("translated {:#x}", LIMIT + 1)),
            "the translation runs to the loop limit: {all}"
        );
        for mode in [SmemMode::Whole, SmemMode::Exact] {
            let checked = run(mode, len);
            println!("{len:#x} {mode:?}: {checked:?}");
            assert!(matches!(checked, WgVerdict::Match { stores, .. } if stores > 0), "{len:#x} {mode:?}: {checked:?}");
        }
    }
}
