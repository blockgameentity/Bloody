//! `VICTORY_UNTAGGED`: what a load through a table slot without the view tag reads, per mode.
//! Slot 0 is untagged, slot 1 is a tagged view whose address (`SINK`) the result is stored to.
use std::collections::BTreeMap;

use victory_shader::native::{RootParam, RootType};

use super::sim::{self, mem::Hooks};
use super::tests::compute_module_with;
use super::untagged::{Mode, force};

const TABLE: u64 = 0x7100_0000;
const DATA: u64 = 0x7300_0000;
const SINK: u64 = 0x7500_0000;

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

/// `v0 = v_mov(offset)`; `s[8:11]`, `s[12:15]` = table slots 0 and 1; `v4 = load(slot 0, v0)`; store `v4`
/// through slot 1.
fn program(offset: u32, load: [u32; 2]) -> Vec<u32> {
    vec![
        0x7E00_0280 | (0x80 + offset),
        0x7E08_0280,
        0xBE84_0300, 0xBE85_0380,
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302, 0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0xBF8C_C07F,
        load[0], load[1],
        0xBF8C_0000,
        0xE070_0000, 0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0
        0xBF8C_0000,
        0xBF81_0000,
    ]
}

const LOAD_OFFEN: [u32; 2] = [0xE030_1000, 0x8002_0400]; // buffer_load_dword v4, v0, s[8:11], 0 offen
const LOAD_IDXEN: [u32; 2] = [0xE030_2000, 0x8002_0400]; // buffer_load_dword v4, v0, s[8:11], 0 idxen

struct Mem {
    bytes: BTreeMap<u64, u8>,
    stores: Vec<(u64, u64)>,
}

impl Mem {
    /// Slot 0 untagged and holding a V# (`records`, `stride`) over `DATA`, or all zero.
    fn new(vsharp: bool, records: u32, stride: u32) -> Mem {
        let mut m = Mem { bytes: BTreeMap::new(), stores: Vec::new() };
        let mut set = |a: u64, n: u64, v: u64| (0..n).for_each(|k| { let _ = m.bytes.insert(a + k, (v >> (8 * k)) as u8); });
        if vsharp {
            set(TABLE, 4, DATA & 0xffff_ffff);
            set(TABLE + 4, 4, (DATA >> 32) | u64::from(stride) << 16);
            set(TABLE + 8, 4, u64::from(records));
        }
        set(TABLE + 32, 4, 0x4549_5676);
        set(TABLE + 32 + 16, 8, SINK);
        for k in 0..8u64 {
            set(DATA + 4 * k, 4, 0x1111_1111 * (k + 1));
        }
        m
    }
}

impl Hooks for Mem {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.bytes.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, address: u64, _: u32, value: u64) {
        self.stores.push((address, value));
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn read(mode: Mode, offset: u32, load: [u32; 2], mut mem: Mem) -> Vec<(u64, u64)> {
    force(Some(mode));
    super::load_bounds::force(Some(false));
    super::smem_bounds::force(Some(super::smem_bounds::SmemMode::Off));
    let m = super::tests_ptr::with_ptr_check(false, || compute_module_with(&program(offset, load), 8, layout()));
    force(None);
    sim::run_hooked(&m, &[], &mut mem);
    mem.stores
}

#[test]
fn table_zero_and_vsharp_read_three_things() {
    // Byte 8 of the slot: `table` reads the slot's own word 2 (num_records, 64), `zero` the
    // console's 0, `vsharp` byte 8 of the buffer the V# names.
    assert_eq!(read(Mode::Table, 8, LOAD_OFFEN, Mem::new(true, 64, 0)), vec![(SINK, 64)]);
    assert_eq!(read(Mode::Zero, 8, LOAD_OFFEN, Mem::new(true, 64, 0)), vec![(SINK, 0)]);
    assert_eq!(read(Mode::Vsharp, 8, LOAD_OFFEN, Mem::new(true, 64, 0)), vec![(SINK, 0x3333_3333)]);
}

#[test]
fn a_zero_slot_reads_zero_under_vsharp_and_zero_but_the_neighbour_under_table() {
    assert_eq!(read(Mode::Vsharp, 8, LOAD_OFFEN, Mem::new(false, 0, 0)), vec![(SINK, 0)]);
    assert_eq!(read(Mode::Zero, 8, LOAD_OFFEN, Mem::new(false, 0, 0)), vec![(SINK, 0)]);
    // num_records 0 is no buffer even when the base words are set.
    assert_eq!(read(Mode::Vsharp, 8, LOAD_OFFEN, Mem::new(true, 0, 0)), vec![(SINK, 0)]);
}

#[test]
fn vsharp_takes_the_stride_from_word_one() {
    // idxen, index 1: stride 8 -> byte 8 of the buffer; the default stride (4) -> byte 4.
    assert_eq!(read(Mode::Vsharp, 1, LOAD_IDXEN, Mem::new(true, 64, 8)), vec![(SINK, 0x3333_3333)]);
    assert_eq!(read(Mode::Zero, 1, LOAD_IDXEN, Mem::new(true, 64, 8)), vec![(SINK, 0)]);
}

#[test]
fn the_view_direct_path_has_the_untagged_branch_too() {
    // Under the guard with `VICTORY_VIEW_DIRECT` (default) the resolve is `resolve_table_view`;
    // its untagged answer follows the mode: three different modules.
    let build = |mode: Mode| {
        force(Some(mode));
        super::view_direct::force(Some(true));
        super::load_bounds::force(Some(false));
        let m = super::tests_ptr::with_ptr_check(true, || compute_module_with(&program(8, LOAD_OFFEN), 8, layout()));
        force(None);
        super::view_direct::force(None);
        m
    };
    let (table, zero, vsharp) = (build(Mode::Table), build(Mode::Zero), build(Mode::Vsharp));
    assert_ne!(table, zero);
    assert_ne!(table, vsharp);
    assert_ne!(zero, vsharp);
}

fn build(mode: Mode, root: RootType) -> Vec<u8> {
    force(Some(mode));
    super::load_bounds::force(Some(false));
    super::smem_bounds::force(Some(super::smem_bounds::SmemMode::Off));
    let mut l = layout();
    l[0].root = root;
    let mut p = program(8, LOAD_OFFEN);
    if root == RootType::Descriptor {
        p[3] = 0xBE85_0301; // s5 = s1: a root descriptor's high half is read
    }
    let m = super::tests_ptr::with_ptr_check(false, || compute_module_with(&p, 8, l));
    force(None);
    m
}

#[test]
fn auto_is_zero_for_a_descriptor_table_root() {
    let mut mem = Mem::new(true, 64, 0);
    sim::run_hooked(&build(Mode::Auto, RootType::Table), &[], &mut mem);
    assert_eq!(mem.stores, vec![(SINK, 0)]);
    assert_eq!(build(Mode::Auto, RootType::Table), build(Mode::Zero, RootType::Table));
}

#[test]
fn auto_keeps_the_table_base_when_the_table_is_a_root_descriptor() {
    assert_eq!(build(Mode::Auto, RootType::Descriptor), build(Mode::Table, RootType::Descriptor));
    assert_ne!(build(Mode::Auto, RootType::Descriptor), build(Mode::Zero, RootType::Descriptor));
}

#[test]
fn auto_is_zero_for_a_bindless_heap_root_too() {
    // b27: the PS_Textured_Eight family declares a SamplerHeap parameter; `auto` kept `table` for it.
    for root in [RootType::ResourceHeap, RootType::SamplerHeap] {
        assert_eq!(build(Mode::Auto, root), build(Mode::Zero, root), "{root:?}");
        assert_ne!(build(Mode::Auto, root), build(Mode::Table, root), "{root:?}");
    }
}
