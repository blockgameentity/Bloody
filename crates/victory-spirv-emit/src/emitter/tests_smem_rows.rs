//! `VICTORY_SMEM_ROWS`: the shared range checks read what the per-dword ones read, wherever a view ends that the
//! container's granule allows, and only the loads they may decide lose their compares.

use victory_shader::ir::{self, Reg};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo, UsedResource};
use victory_shader::{ResourceType, RootType};
use victory_spirv::ops::Op;

use super::super::tests::{count, validate};
use super::super::tests_ptr::with_guard;
use super::super::tests_view_direct::{DATA, HEADER, Mem, layout};
use super::super::{load_bounds, sim, smem_bounds};
use super::{Granule, Phases};

fn used(kind: ResourceType, stride: u32) -> UsedResource {
    UsedResource { kind, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride, dwords: 4, user_data: 0, slot: 0 }
}

/// `s[12:15] = s_buffer_load_dwordx4(view, offset + computed)`, each word stored to the view's first dword. `computed`
/// (0 or 16) is `(view[0] >> 29 or 28) << 4`: known to the translator only as a multiple of 16.
fn module(offset: u32, computed: Option<u32>, used: Vec<UsedResource>) -> Vec<u8> {
    let mut code = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF420_0444, 0xFA00_0000, // s_buffer_load_dword s17, s[8:11], 0x0
        if computed == Some(0) { 0x9012_9D11 } else { 0x9012_9C11 }, // s_lshr_b32 s18, s17, 29 or 28
        0x8F10_8412,              // s_lshl_b32 s16, s18, 4
        0xF428_0304, if computed.is_some() { 0x2000_0000 } else { 0xFA00_0000 } | offset,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    for k in 0..4 {
        // v_mov_b32 v4, s(12+k); buffer_store_dword v4, off, s[8:11], 0
        code.extend([0x7E08_020C + k, 0xE070_0000, 0x8002_0400, 0xBF8C_0000]);
    }
    code.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: layout(),
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    load_bounds::force(Some(true));
    smem_bounds::force(Some(smem_bounds::SmemMode::Exact));
    let m = with_guard(true, false, || crate::driver::translate_program(&program).expect("it translates").spirv);
    assert_eq!(validate(&m), None);
    m
}

/// The four words the load gave, for a view of `len` bytes.
fn loaded(m: &[u8], len: u32) -> Vec<u64> {
    let mut mem = Mem::new(len, true, true, DATA);
    sim::run_hooked(m, &[], &mut mem);
    let stored: Vec<u64> = mem.stores.into_iter().filter(|s| s.0 != HEADER + 12).map(|s| s.1).collect();
    assert_eq!(stored.len() % 4, 0, "every store lands");
    stored[..4].to_vec()
}

fn rows(on: bool) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_SMEM_ROWS", if on { "1" } else { "0" }) };
}

/// The console's answer: word `k` of the view, or 0 past its end.
fn console(offset: u32, len: u32) -> Vec<u64> {
    (0..4).map(|k| offset + 4 * k).map(|at| if at + 4 <= len { 0x1111_1111 * u64::from(at / 4 + 1) } else { 0 }).collect()
}

#[test]
fn a_view_that_ends_on_a_granule_reads_as_the_console_does() {
    for (kind, stride, lens) in [(ResourceType::Cbv, 0, [16, 32]), (ResourceType::Srv, 8, [24, 16]), (ResourceType::Srv, 12, [24, 12])] {
        for (offset, computed) in [(0, None), (4, None), (8, None), (12, None), (16, None), (0, Some(16)), (0, Some(0)), (8, Some(0)), (12, Some(0))] {
            rows(true);
            let shared = module(offset, computed, vec![used(kind, stride)]);
            rows(false);
            let each = module(offset, computed, vec![used(kind, stride)]);
            for len in lens {
                let want = console(offset + computed.unwrap_or(0), len);
                assert_eq!(loaded(&each, len), want, "per dword: {kind:?} {stride} +{offset} len {len}");
                assert_eq!(loaded(&shared, len), want, "shared: {kind:?} {stride} +{offset} len {len}");
            }
        }
    }
}

fn wide(on: bool) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_WIDE_LOADS", if on { "1" } else { "0" }) };
}

/// How many loads of a vector claim `align` bytes.
fn claims(m: &[u8], align: u32) -> usize {
    let list = victory_spirv::parse::parse(m).expect("it parses");
    let vectors: Vec<u32> = list.iter().filter(|i| i.op == Op::TypeVector as u32).map(|i| i.operands[0]).collect();
    list.iter()
        .filter(|i| i.op == Op::Load as u32 && i.operands.len() == 5 && i.operands[3] == 2 && i.operands[4] == align)
        .filter(|i| vectors.contains(&i.operands[0]))
        .count()
}

/// `VICTORY_WIDE_LOADS`: a constant buffer's rows and the records are read whole, from any start in a row, and give the
/// words of the narrow loads; a buffer that is not one keeps its dword alignment.
#[test]
fn rows_read_whole_are_the_words_read_one_by_one() {
    rows(true);
    crate::emitter::wide_loads::force_floor();
    for (offset, computed) in [(0, None), (4, None), (8, None), (12, None), (16, None), (0, Some(16)), (4, Some(0)), (8, Some(0)), (12, Some(0))] {
        let side = |on| {
            wide(on);
            module(offset, computed, vec![used(ResourceType::Cbv, 0)])
        };
        let (old, new) = (side(false), side(true));
        assert_eq!((claims(&old, 16), claims(&old, 8)), (0, 0));
        assert_eq!(claims(&new, 4), 0, "+{offset}");
        for len in [0, 16, 32, 48] {
            assert_eq!(loaded(&new, len), loaded(&old, len), "+{offset} {computed:?} len {len}");
        }
        // A buffer that breaks the rule: the row below it, never a load off its alignment. (The fixture imports 32
        // bytes: from +16 such a buffer is refused.)
        if computed.is_none() && offset < 16 {
            let mut mem = Mem::new(48, true, true, DATA + 4);
            sim::run_hooked(&new, &[], &mut mem);
            let got: Vec<u64> = mem.stores.into_iter().filter(|s| s.0 != HEADER + 12).map(|s| s.1).take(4).collect();
            assert_eq!(got, console(offset, 48), "+{offset}");
        }
        let records = claims(&{ wide(true); module(offset, computed, vec![used(ResourceType::Srv, 16)]) }, 16);
        assert!(claims(&new, 16) + claims(&new, 8) > records, "+{offset}: more than the records'");
    }
}

/// A view that ends inside a row: what is in range is never lost, and the rest of the row is the memory there.
#[test]
fn a_view_that_ends_inside_a_row_keeps_every_dword_in_range() {
    rows(true);
    let m = module(0, None, vec![used(ResourceType::Cbv, 0)]);
    assert_eq!(loaded(&m, 20), console(0, 16));
    let m = module(16, None, vec![used(ResourceType::Cbv, 0)]);
    assert_eq!(loaded(&m, 20), console(16, 32));
    assert_eq!(loaded(&m, 16), [0; 4], "the row past the end");
}

#[test]
fn only_a_known_granule_and_residue_share_a_check() {
    let selects = |offset, computed, used: Vec<UsedResource>| count(&module(offset, computed, used), Op::Select);
    let cbv = || vec![used(ResourceType::Cbv, 0)];
    rows(false);
    let (each, each_computed) = (selects(0, None, cbv()), selects(0, Some(16), cbv()));
    rows(true);
    // The first dword's row is the bound itself: nothing is left to select.
    assert_eq!(selects(0, None, cbv()) + 3, each);
    assert_eq!(selects(0, Some(16), cbv()) + 3, each_computed);
    // Two rows touched: the second one's condition still selects its two dwords.
    assert_eq!(selects(8, None, cbv()) + 1, each);
    // A raw buffer (one of 260 bytes is live), an unnamed slot, one slot under two strides: per dword.
    assert_eq!(selects(0, None, vec![used(ResourceType::Srv, 4)]), each);
    assert_eq!(selects(0, None, vec![]), each);
    assert_eq!(selects(0, None, vec![used(ResourceType::Srv, 16), used(ResourceType::Srv, 48)]), each);
    assert_eq!(selects(0, None, vec![used(ResourceType::Uav, 16)]), each);
    // 12-byte elements and a computed offset: only its residue modulo 4 is known.
    assert_eq!(selects(0, Some(16), vec![used(ResourceType::Srv, 12)]), each_computed);
}

#[test]
fn a_leader_is_the_first_dword_of_its_granule() {
    assert_eq!(Granule::leaders(16, 0, 8), [0, 0, 0, 0, 4, 4, 4, 4]);
    assert_eq!(Granule::leaders(16, 12, 4), [0, 1, 1, 1]);
    assert_eq!(Granule::leaders(12, 4, 4), [0, 0, 2, 2]);
    assert_eq!(Granule::leaders(4, 0, 3), [0, 1, 2]);
    assert_eq!(Granule::new(ResourceType::Srv, 136), Granule { bytes: 136, pow2: 8, cbuffer: false });
}

/// A loop's counter keeps its residue when the step is a multiple of the modulus, and only then.
#[test]
fn a_loop_counter_has_the_residue_its_step_keeps() {
    // s0 = start; do { s0 += step } while (s0 != 4)
    let residue = |start: u32, step: u32| {
        let code = [0xBE80_0380 + start, 0x8000_8000 | step << 8, 0xBF07_8400, 0xBF85_FFFD, 0xBF81_0000];
        let bytes: Vec<u8> = code.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        let p = ir::build(&bytes, true, 8).expect("ir");
        let phi = p.blocks.iter().flat_map(|b| &b.phis).find(|p| p.reg == Reg::S(0)).expect("the counter");
        Phases::new(&p.blocks).of(&p.blocks, phi.value, 16)
    };
    assert_eq!(residue(0, 16), Some(0));
    assert_eq!(residue(8, 48), Some(8));
    assert_eq!(residue(0, 8), None);
}
