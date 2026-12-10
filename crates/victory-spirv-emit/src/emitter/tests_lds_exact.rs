//! `VICTORY_LDS_EXACT`: the `Workgroup` array is the program's own LDS size,
//! a power of two, and every access reads and writes what the 64 KiB form does.

use super::lds_size::lds_dwords_for;
use super::memory::LDS_DWORDS;
use super::sim;
use super::tests_valu::*;
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

const WRITE_B32: u32 = 0x0D;
const READ_B32: u32 = 0x36;

fn ds(op: u32, vdst: u32, vaddr: u32, data0: u32, offset: u32) -> Vec<u32> {
    vec![
        0xD800_0000 | op << 18 | (offset >> 8) << 8 | (offset & 0xFF),
        vaddr | data0 << 8 | vdst << 24,
    ]
}

fn program(lds_granules: u32, parts: &[Vec<u32>]) -> NativeProgram {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7 | lds_granules << 15, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn read_back(p: &NativeProgram, reg: u8) -> u32 {
    let (module, registers) = crate::driver::translate_with_registers(p).expect("translates");
    if let Some(e) = super::tests::validate(&module) {
        panic!("invalid SPIR-V: {e}");
    }
    let out = sim::run(&module);
    let id = registers.iter().find(|(r, _)| *r == Reg::V(reg)).map(|(_, id)| *id).expect("reg");
    match out.vars.get(&id) {
        Some(sim::Val::Int(v)) => *v,
        other => panic!("v{reg} holds {other:?}"),
    }
}

#[test]
fn the_array_is_the_headers_size_as_a_power_of_two() {
    // One test fn owns the env var: nextest isolates processes, `cargo test` is banned.
    unsafe { std::env::remove_var("VICTORY_LDS_EXACT") };
    assert_eq!(lds_dwords_for(&program(6, &[])), LDS_DWORDS, "off by default");
    unsafe { std::env::set_var("VICTORY_LDS_EXACT", "1") };
    assert_eq!(lds_dwords_for(&program(6, &[])), 1024, "3072 B -> 768 dwords -> 1024");
    assert_eq!(lds_dwords_for(&program(1, &[])), 128);
    assert_eq!(lds_dwords_for(&program(0, &[])), LDS_DWORDS, "no size in the header");
    assert_eq!(lds_dwords_for(&program(128, &[])), LDS_DWORDS);
}

#[test]
fn in_range_accesses_match_the_full_size_array_and_out_of_range_wraps() {
    let body = |at: u32| {
        vec![
            mov(0, at),
            mov(1, 0xAABB_CCDD),
            ds(WRITE_B32, 0, 0, 1, 0),
            mov(2, 8),
            ds(READ_B32, 4, 2, 0, 0),
        ]
    };
    for exact in ["0", "1"] {
        unsafe { std::env::set_var("VICTORY_LDS_EXACT", exact) };
        // 512 B of LDS (128 dwords); byte 8 is inside.
        assert_eq!(read_back(&program(1, &body(8)), 4), 0xAABB_CCDD, "exact={exact}");
    }
    // Byte 520 is one array length past byte 8: the exact array wraps onto it,
    // the 64 KiB one keeps it apart (and byte 8 reads zero).
    unsafe { std::env::set_var("VICTORY_LDS_EXACT", "0") };
    assert_eq!(read_back(&program(1, &body(520)), 4), 0);
    unsafe { std::env::set_var("VICTORY_LDS_EXACT", "1") };
    assert_eq!(read_back(&program(1, &body(520)), 4), 0xAABB_CCDD);
}
