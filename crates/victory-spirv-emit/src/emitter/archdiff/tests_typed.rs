//! Typed buffer fetches (`tbuffer_load_format_*`) of the formats the world's
//! mesh programs use (`MS_VS_Transform*`, `MSNC_VS_Cable*`, shadows:
//! 16_16_SNORM, 8_8_8_8_UNORM, 8_8_8_8_UINT, 2_10_10_10_UNORM) and their
//! siblings, translated and run on the simulator against the reference, over
//! edge-value data the seeded memory almost never holds: -32768 (SNORM's
//! clamp to -1), full and empty 10-bit fields, the 2-bit alpha, sign bits.
//! The loaded channels are stored, so a difference is a store difference.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

use super::fake::PATTERN;
use super::run::{self, Verdict};

const EDGES: [u32; 16] = [
    0x8000_8000, 0x7fff_8001, 0x0001_ffff, 0xffff_0000, 0x8000_7fff, 0xdead_beef, 0x3fff_ffff, 0xc000_0200,
    0xffff_ffff, 0x8080_8080, 0x7f7f_7f7f, 0x0000_0000, 0x4010_0401, 0x2008_0201, 0x0000_03ff, 0x1234_5678,
];

/// `s_load` a V# from the table at s0, `tbuffer_load_format_<op> v[4:7]` at
/// `v2 = tid * 8` (offen), `buffer_store_dwordx4 v[4:7]` 0x100 further on.
fn program(format: u32, op: u32) -> NativeProgram {
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xFA00_0000,
        0x3404_0083, // v_lshlrev_b32 v2, 3, v0
        0x7E08_0280, // v_mov_b32 v4..v7, 0
        0x7E0A_0280,
        0x7E0C_0280,
        0x7E0E_0280,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE800_1000 | format << 19 | op << 16, // tbuffer_load_format_<op> v[4:..], v2, s[8:11], 0 offen
        0x8002_0402,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_1100, // buffer_store_dwordx4 v[4:7], v2, s[8:11], 0 offen offset:0x100
        0x8002_0402,
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7 | 2 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn typed_fetches_agree_with_the_reference_on_edge_values() {
    // (format index, name): every format the mesh programs fetch with, then its siblings.
    let formats = [
        (24, "16_16_SNORM"),
        (56, "8_8_8_8_UNORM"),
        (60, "8_8_8_8_UINT"),
        (50, "2_10_10_10_UNORM"),
        (51, "2_10_10_10_SNORM"),
        (54, "2_10_10_10_UINT"),
        (55, "2_10_10_10_SINT"),
        (57, "8_8_8_8_SNORM"),
        (61, "8_8_8_8_SINT"),
        (23, "16_16_UNORM"),
        (27, "16_16_UINT"),
        (28, "16_16_SINT"),
    ];
    let listing = victory_shader::gfx10::decode(&program(24, 1).code).unwrap();
    let text: Vec<String> = listing.iter().map(|i| i.text(true)).collect();
    assert!(text.iter().any(|t| t.contains("tbuffer_load_format_xy") && t.contains("16_16_SNORM")), "{text:#?}");
    assert!(text.iter().any(|t| t.starts_with("buffer_store_dwordx4")), "{text:#?}");
    PATTERN.with(|p| p.set(Some(&EDGES)));
    let mut failures = Vec::new();
    let mut compared = 0;
    for (format, name) in formats {
        for op in 0..4 {
            // Lanes 0..8 read words 0..16 of the pattern (8 bytes apart: both dwords).
            for lane in 0..8 {
                match run::compare(&program(format, op), 7, lane) {
                    Verdict::Match { stores, .. } => {
                        assert!(stores > 0, "{name} op {op}: nothing stored");
                        compared += 1;
                    }
                    other => failures.push(format!("{name} op {op} lane {lane}: {other:?}")),
                }
            }
        }
    }
    PATTERN.with(|p| p.set(None));
    for f in &failures {
        println!("{f}");
    }
    println!("{compared} agreed, {} differ", failures.len());
    assert!(failures.is_empty(), "{compared} agreed, {} differ:\n{}", failures.len(), failures.join("\n"));
}
