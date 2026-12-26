//! `VICTORY_SAMPLER_HEAP`: a sampler heap and a descriptor table that share layout slot 0, against the console.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

use super::run::{Verdict, compare};

/// Stores dword 4 of the sampler heap (`s2`) through the view in slot 0 of the table (`s0`).
fn program() -> NativeProgram {
    let words: [u32; 13] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0302, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[4:5], 0x0
        0xBE86_0302, // s_mov_b32 s6, s2
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF400_0203, 0xFA00_0010, // s_load_dword s8, s[6:7], 0x10
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_0208, // v_mov_b32 v1, s8
        0xE070_0000, 0x8003_0100, // buffer_store_dword v1, off, s[12:15], 0
        0xBF81_0000, // s_endpgm
    ];
    let param = |root, user_data| RootParam { root, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot: 0 };
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![param(RootType::SamplerHeap, 2), param(RootType::Table, 0)],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1 | 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn a_sampler_heap_beside_a_table_is_read_from_the_heap() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_SAMPLER_HEAP", "0") };
    let off = compare(&program(), 7, 0);
    assert!(matches!(off, Verdict::Mismatch(_)), "off reads the table's words: {off:?}");
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_SAMPLER_HEAP", "1") };
    for seed in 0..8 {
        let on = compare(&program(), seed, 0);
        assert!(matches!(on, Verdict::Match { stores, .. } if stores > 0), "seed {seed}: {on:?}");
    }
}
