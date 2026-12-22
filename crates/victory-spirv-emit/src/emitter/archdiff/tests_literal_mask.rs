//! `literal_mask.rs` against the console reference: a `v_cndmask_b32` on a constant SGPR mask.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

/// `s7 = 0xaaaaaaaa; v1 = 5; v2 = s7 ? v1 : 0; v3 = v2 + v0`, one wave32.
fn program() -> NativeProgram {
    let words: [u32; 8] = [
        0xBE87_03FF, // s_mov_b32 s7, lit
        0xAAAA_AAAA,
        0x7E02_0285, // v_mov_b32 v1, 5
        0xD501_0002, // v_cndmask_b32 v2, 0, v1, s7
        0x001E_0280,
        0x4A06_0102, // v_add_nc_u32 v3, v2, v0
        0x7E08_0303, // v_mov_b32 v4, v3
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn a_constant_mask_selects_by_the_lanes_bit() {
    let fixed = wg::compare(&program(), 7, 32, None);
    assert!(matches!(fixed, WgVerdict::Match { registers, .. } if registers > 0), "{fixed:?}");
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LITERAL_MASK", "0") };
    let old = wg::compare(&program(), 7, 32, None);
    assert!(matches!(old, WgVerdict::Mismatch(_)), "{old:?}");
}
