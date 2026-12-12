//! `buffer_atomic_*` (dword forms, with and without `glc`) of the translation
//! against the reference, one lane at a time over the seeded memory: the word
//! each atomic leaves and the old value it returns (stored for comparison).

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

use super::run::{self, Verdict};

/// `v2 = tid * 4`, `v4 = tid + 3`, `v5 = 5` (cmpswap's compare), `buffer_atomic_<op> v[4:5]`
/// at `v2` (offen), then `buffer_store_dword v4` 0x100 further on (the returned old value
/// with `glc`, the operand without).
fn program(op: u32, glc: bool) -> NativeProgram {
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xFA00_0000,
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x4A08_0083, // v_add_nc_u32 v4, 3, v0
        0x7E0A_0285, // v_mov_b32 v5, 5
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE000_1000 | op << 18 | u32::from(glc) << 14, // buffer_atomic_<op> v[4:5], v2, s[8:11], 0 offen
        0x8002_0402,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1100, // buffer_store_dword v4, v2, s[8:11], 0 offen offset:0x100
        0x8002_0402,
        0xBF81_0000, // s_endpgm
    ];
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

#[test]
fn buffer_atomics_agree_with_the_reference() {
    let ops = [
        (0x30, "swap"), (0x31, "cmpswap"), (0x32, "add"), (0x33, "sub"), (0x35, "smin"), (0x36, "umin"),
        (0x37, "smax"), (0x38, "umax"), (0x39, "and"), (0x3a, "or"), (0x3b, "xor"), (0x3c, "inc"), (0x3d, "dec"),
    ];
    let mut failures = Vec::new();
    let mut compared = 0;
    for (op, name) in ops {
        for glc in [false, true] {
            let p = program(op, glc);
            let listing = victory_shader::gfx10::decode(&p.code).unwrap();
            let text: Vec<String> = listing.iter().map(|i| i.text(true)).collect();
            assert!(text.iter().any(|t| t.starts_with(&format!("buffer_atomic_{name}"))), "{name}: {text:#?}");
            for seed in 0..6 {
                for lane in [0, 1, 7, 33] {
                    match run::compare(&p, seed, lane) {
                        Verdict::Match { stores, .. } => {
                            assert!(stores > 0, "{name} glc {glc}: nothing stored");
                            compared += 1;
                        }
                        other => failures.push(format!("{name} glc {glc} seed {seed} lane {lane}: {other:?}")),
                    }
                }
            }
        }
    }
    for f in &failures {
        println!("{f}");
    }
    println!("{compared} agreed, {} differ", failures.len());
    assert!(failures.is_empty(), "{compared} agreed, {} differ:\n{}", failures.len(), failures.join("\n"));
}
