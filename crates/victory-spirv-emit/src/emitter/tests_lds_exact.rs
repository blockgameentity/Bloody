//! `VICTORY_LDS_EXACT`: the `Workgroup` array is the program's own LDS size
//! plus one spare dword; in range it reads and writes what the 64 KiB form
//! does, past the allocation a read is 0 and a write is dropped (RDNA), and the
//! emitter's own shared memory never lives in the title's array.

use super::lds_size::lds_dwords_for;
use super::memory::LDS_DWORDS;
use super::sim;
use super::tests_valu::*;
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

const WRITE_B32: u32 = 0x0D;
const READ_B32: u32 = 0x36;
const ADD_RTN_U32: u32 = 0x20;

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
        float_mode: None,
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

fn set_exact(on: bool) {
    // SAFETY: nextest runs each test in its own process; one test fn owns the var at a time.
    unsafe { std::env::set_var("VICTORY_LDS_EXACT", if on { "1" } else { "0" }) };
}

#[test]
fn the_array_is_the_allocation_plus_a_spare_dword() {
    set_exact(false);
    assert_eq!(lds_dwords_for(&program(6, &[])), LDS_DWORDS, "off by default");
    set_exact(true);
    assert_eq!(lds_dwords_for(&program(6, &[])), 769, "3072 B = 768 dwords + 1");
    assert_eq!(lds_dwords_for(&program(1, &[])), 129);
    assert_eq!(lds_dwords_for(&program(0, &[])), LDS_DWORDS, "no size in the header");
    assert_eq!(lds_dwords_for(&program(128, &[])), LDS_DWORDS + 1);
}

/// 512 B allocated (128 dwords): write `0xAABBCCDD` at byte `at`, then read byte 8.
fn write_then_read8(at: u32) -> Vec<Vec<u32>> {
    vec![
        mov(0, 8),
        mov(1, 0x1111_2222),
        ds(WRITE_B32, 0, 0, 1, 0), // byte 8 = 0x11112222
        mov(0, at),
        mov(1, 0xAABB_CCDD),
        ds(WRITE_B32, 0, 0, 1, 0),
        mov(2, 8),
        ds(READ_B32, 4, 2, 0, 0),
    ]
}

#[test]
fn in_range_accesses_match_the_full_size_array() {
    for exact in [false, true] {
        set_exact(exact);
        // Byte 8 overwritten by an in-range write at 8 itself.
        assert_eq!(read_back(&program(1, &write_then_read8(8)), 4), 0xAABB_CCDD, "exact={exact}");
        assert_eq!(read_back(&program(1, &write_then_read8(12)), 4), 0x1111_2222, "exact={exact}");
    }
}

#[test]
fn past_the_allocation_a_write_is_dropped_and_a_read_is_zero() {
    set_exact(true);
    // Byte 520 would alias byte 8 if wrapped; byte 512 is the first dword out.
    for at in [512, 520, 0x8000] {
        assert_eq!(read_back(&program(1, &write_then_read8(at)), 4), 0x1111_2222, "write at {at} dropped");
    }
    let read_oob = |at: u32| {
        let parts = vec![
            mov(0, at),
            mov(1, 0xAABB_CCDD),
            ds(WRITE_B32, 0, 0, 1, 0),
            ds(READ_B32, 4, 0, 0, 0),
            // The dropped write must not show through a second out-of-range read.
            mov(5, at + 4),
            ds(READ_B32, 6, 5, 0, 0),
        ];
        (read_back(&program(1, &parts), 4), read_back(&program(1, &parts), 6))
    };
    assert_eq!(read_oob(512), (0, 0));
    assert_eq!(read_oob(4096), (0, 0));
}

#[test]
fn an_out_of_range_atomic_returns_zero_and_touches_nothing() {
    set_exact(true);
    let parts = vec![
        mov(0, 8),
        mov(1, 7),
        ds(WRITE_B32, 0, 0, 1, 0),
        mov(2, 600),
        ds(ADD_RTN_U32, 3, 2, 1, 0), // ds_add_rtn_u32 past the end
        ds(ADD_RTN_U32, 5, 2, 1, 0), // twice: the spare dword must not accumulate into a return
        ds(READ_B32, 6, 0, 0, 0),
    ];
    let p = program(1, &parts);
    assert_eq!((read_back(&p, 3), read_back(&p, 5), read_back(&p, 6)), (0, 0, 7));
    // In range the old value comes back as before.
    let parts = vec![mov(0, 8), mov(1, 7), ds(WRITE_B32, 0, 0, 1, 0), ds(ADD_RTN_U32, 3, 0, 1, 0)];
    assert_eq!(read_back(&program(1, &parts), 3), 7);
}

/// The emitter's own shared memory (the lane exchange and rendezvous arrays,
/// here) are `Workgroup` variables of their own: the title's array keeps its
/// declared length and none of them is the same variable.
#[test]
fn the_emitters_own_workgroup_memory_is_not_the_titles_array() {
    set_exact(true);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "rendezvous") };
    victory_shader::emit::set_host_max_wave(32);
    let mut p = program(1, &[]);
    // v_readlane_b32 s3, v8, 63, then an LDS write.
    let mut ordered = vop3(0x360, 3, [V0 + 8, 128 + 63, 0]);
    ordered.extend(ds(WRITE_B32, 0, 0, 1, 0));
    ordered.push(0xBF81_0000);
    p.code = ordered.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = crate::driver::translate_program(&p).expect("translates").spirv;
    victory_shader::emit::set_host_max_wave(0);
    if let Some(e) = super::tests::validate(&module) {
        panic!("invalid SPIR-V: {e}");
    }
    let insts = parse(&module).expect("parses");
    let const_of = |id: u32| {
        insts.iter().find(|i| i.op == Op::Constant as u32 && i.operands.get(1) == Some(&id)).map(|i| i.operands[2])
    };
    let array_len = |ty: u32| {
        insts.iter().find(|i| i.op == Op::TypeArray as u32 && i.operands[0] == ty).and_then(|i| const_of(i.operands[2]))
    };
    let pointee = |ptr: u32| {
        insts.iter().find(|i| i.op == Op::TypePointer as u32 && i.operands[0] == ptr).map(|i| i.operands[2])
    };
    let lens: Vec<(u32, Option<u32>)> = insts
        .iter()
        .filter(|i| i.op == Op::Variable as u32 && i.operands[2] == 4)
        .map(|i| (i.operands[1], pointee(i.operands[0]).and_then(array_len)))
        .collect();
    assert!(lens.len() >= 3, "title LDS + exchange + rendezvous arrays: {lens:?}");
    let titles: Vec<_> = lens.iter().filter(|(_, n)| *n == Some(129)).collect();
    assert_eq!(titles.len(), 1, "exactly one array is the title's LDS: {lens:?}");
    assert!(lens.iter().filter(|(_, n)| *n != Some(129)).all(|(id, _)| *id != titles[0].0));
}

/// The 64 KiB array (no size in the header) is checked too: an address past
/// 64 KiB (a float's bits in an idle lane's address register) reads 0, an
/// address inside reads what was written, and the index never leaves the array.
#[test]
fn the_full_size_array_reads_zero_past_64_kib() {
    set_exact(true);
    let parts = |at: u32| {
        vec![
            mov(0, 8),
            mov(1, 0x1234_5678),
            ds(WRITE_B32, 0, 0, 1, 0),
            mov(2, at),
            ds(READ_B32, 4, 2, 0, 0),
        ]
    };
    assert_eq!(read_back(&program(0, &parts(8)), 4), 0x1234_5678);
    for at in [0x1_0000, 0x3F80_0000, 0xFFFF_FFFC] {
        assert_eq!(read_back(&program(0, &parts(at)), 4), 0, "read at {at:#x}");
    }
    set_exact(false);
    assert_eq!(read_back(&program(6, &parts(0x3F80_0000)), 4), 0, "VICTORY_LDS_EXACT=0");
    assert_eq!(read_back(&program(6, &parts(8)), 4), 0x1234_5678);
}
