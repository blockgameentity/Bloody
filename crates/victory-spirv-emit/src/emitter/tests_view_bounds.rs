//! `VICTORY_VIEW_BOUNDED_LOADS`: a load through a table view past the view's stamped byte length
//! reads zero with the switch on and the neighbouring bytes with it off; inside the view both
//! read the data; a slot without the view tag keeps the raw fallback.
use std::collections::BTreeMap;

use victory_shader::native::{RootParam, RootType};

use super::sim::{self, mem::Hooks};
use super::tests::compute_module_with;

const TABLE: u64 = 0x7100_0000;
const DATA: u64 = 0x7300_0000;

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

/// `v0 = offset`; descriptor `s[8:11]` from table slot 0; `v4 = load(view + v0)`, then
/// `store(view + 0) = v4` (inside the view, so the store lands whatever the switch).
fn program(offset: u32, load: [u32; 2]) -> Vec<u32> {
    vec![
        0x7E00_0280 | (0x80 + offset), // v_mov_b32 v0, offset (inline constant)
        0x7E08_0280,                   // v_mov_b32 v4, 0
        0xBE84_0300, 0xBE85_0380,      // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000,      // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,                   // s_waitcnt lgkmcnt(0)
        load[0], load[1],
        0xBF8C_0000,                   // s_waitcnt
        0xE070_0000, 0x8002_0400,      // buffer_store_dword v4, off, s[8:11], 0
        0xBF8C_0000,
        0xBF81_0000,                   // s_endpgm
    ]
}

const LOAD_DWORD_OFFEN: [u32; 2] = [0xE030_1000, 0x8002_0400]; // buffer_load_dword v4, v0, s[8:11], 0 offen
const LOAD_UBYTE_OFFEN: [u32; 2] = [0xE020_1000, 0x8002_0400]; // buffer_load_ubyte v4, v0, s[8:11], 0 offen

fn with_switch<T>(on: bool, body: impl FnOnce() -> T) -> T {
    let before = std::env::var_os("VICTORY_VIEW_BOUNDED_LOADS");
    // SAFETY: the emitter reads the variable; tests that set it emit through here.
    unsafe {
        if on {
            std::env::set_var("VICTORY_VIEW_BOUNDED_LOADS", "1");
        } else {
            std::env::remove_var("VICTORY_VIEW_BOUNDED_LOADS");
        }
    }
    // The per-dword checks (`VICTORY_LOAD_BOUNDS`, `VICTORY_SMEM_BOUNDS`) would bound the off side too.
    super::load_bounds::force(Some(false));
    super::smem_bounds::force(Some(super::smem_bounds::SmemMode::Off));
    let out = super::tests_ptr::with_ptr_check(false, body);
    // SAFETY: as above.
    unsafe {
        match before {
            Some(v) => std::env::set_var("VICTORY_VIEW_BOUNDED_LOADS", v),
            None => std::env::remove_var("VICTORY_VIEW_BOUNDED_LOADS"),
        }
    }
    out
}

struct Mem {
    bytes: BTreeMap<u64, u8>,
    stores: Vec<(u64, u64)>,
}

impl Mem {
    /// A view slot of `len` bytes at [`DATA`] (tagged when `tag`), and data words 0x1111_1111 * (k + 1).
    fn new(len: u32, tag: bool) -> Mem {
        let mut m = Mem { bytes: BTreeMap::new(), stores: Vec::new() };
        let mut set = |a: u64, n: u64, v: u64| (0..n).for_each(|k| { let _ = m.bytes.insert(a + k, (v >> (8 * k)) as u8); });
        set(TABLE, 4, if tag { 0x4549_5676 } else { 0 });
        set(TABLE + 12, 4, u64::from(len));
        set(TABLE + 16, 8, DATA);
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

/// What the program stored at the view's start after loading at `offset`.
fn loaded(on: bool, offset: u32, load: [u32; 2], len: u32, tag: bool) -> Vec<(u64, u64)> {
    let m = with_switch(on, || compute_module_with(&program(offset, load), 8, layout()));
    let mut mem = Mem::new(len, tag);
    sim::run_hooked(&m, &[], &mut mem);
    mem.stores
}

#[test]
fn a_load_past_the_view_reads_zero_only_with_the_switch() {
    // 8-byte view: dword 1 (bytes 4..8) is inside, dword 2 (8..12) is past the end.
    assert_eq!(loaded(false, 4, LOAD_DWORD_OFFEN, 8, true), vec![(DATA, 0x2222_2222)]);
    assert_eq!(loaded(true, 4, LOAD_DWORD_OFFEN, 8, true), vec![(DATA, 0x2222_2222)], "inside the view");
    assert_eq!(loaded(false, 8, LOAD_DWORD_OFFEN, 8, true), vec![(DATA, 0x3333_3333)], "off: the neighbour's bytes");
    assert_eq!(loaded(true, 8, LOAD_DWORD_OFFEN, 8, true), vec![(DATA, 0)], "on: the console's zero");
    assert_eq!(loaded(true, 6, LOAD_DWORD_OFFEN, 8, true), vec![(DATA, 0)], "a dword straddling the end: whole-access");
}

#[test]
fn a_sub_dword_load_is_bounded_by_its_own_width() {
    // The last byte of a 7-byte view is byte 6; byte 7 is past it.
    assert_eq!(loaded(true, 6, LOAD_UBYTE_OFFEN, 7, true), vec![(DATA, 0x22)]);
    assert_eq!(loaded(true, 7, LOAD_UBYTE_OFFEN, 7, true), vec![(DATA, 0)]);
}

/// `s_buffer_load_dword s12, s[8:11], offset`; `v4 = s12` (the scalar path, a CBV).
fn scalar_load(offset: u32) -> [u32; 4] {
    [0xF420_0304, 0xFA00_0000 | offset, 0xBF8C_C07F, 0x7E08_020C]
}

#[test]
fn a_scalar_buffer_load_past_the_view_reads_zero_only_with_the_switch() {
    let run = |on: bool, offset: u32| {
        let mut words = program(0, [0xBF80_0000, 0xBF80_0000]); // s_nop in the vector load's place
        let at = words.iter().position(|w| *w == 0xBF80_0000).unwrap();
        words.splice(at..at + 2, scalar_load(offset));
        let m = with_switch(on, || compute_module_with(&words, 8, layout()));
        let mut mem = Mem::new(8, true);
        sim::run_hooked(&m, &[], &mut mem);
        mem.stores
    };
    assert_eq!(run(true, 4), vec![(DATA, 0x2222_2222)]);
    assert_eq!(run(false, 8), vec![(DATA, 0x3333_3333)]);
    assert_eq!(run(true, 8), vec![(DATA, 0)]);
}

#[test]
fn an_unknown_length_or_an_untagged_slot_is_not_bounded() {
    // Length 0 = unknown: no check (as the stores).
    assert_eq!(loaded(true, 8, LOAD_DWORD_OFFEN, 0, true), vec![(DATA, 0x3333_3333)]);
    // No view tag: the load reads the table slot itself (the raw fallback), with the switch on as off.
    let off = loaded(false, 8, LOAD_DWORD_OFFEN, 8, false);
    assert_eq!(loaded(true, 8, LOAD_DWORD_OFFEN, 8, false), off);
}
