//! `VICTORY_COUNTED_VIEWS`: a V# loaded from a table slot has its record count in
//! dword 2 (console `num_records`), so `s_cmp_eq_u32 s2, 0` sees an empty view
//! as empty (`CS_MinTimestepReduce`'s early exit) and a structured view counts
//! elements, not bytes. Run on the interpreter over a fake table slot.
use std::collections::BTreeMap;

use victory_shader::native::{RootParam, RootType};

use super::sim::{self, Val, mem::Hooks};
use super::tests::compute_module_with;

const TABLE: u64 = 0x7100_0000;
const TAG: u32 = 0x4549_5676;

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

/// `s_load_dwordx4 s[8:11]` from table `+0`, then `s12 = s10 == 0 ? 7 : 9` and
/// `s13 = s10` (`s_mov_b32`).
fn program() -> Vec<u32> {
    vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0xBF06_800A,              // s_cmp_eq_u32 s10, 0
        0x850C_8987,              // s_cselect_b32 s12, 7, 9
        0xBE8D_030A,              // s_mov_b32 s13, s10
        0xBF81_0000,              // s_endpgm
    ]
}

struct Slot(BTreeMap<u64, u8>);

impl Slot {
    fn new(words: [(u64, u32); 5]) -> Slot {
        let mut m = BTreeMap::new();
        for (off, v) in words {
            for k in 0..4 {
                m.insert(TABLE + off + k, (v >> (8 * k)) as u8);
            }
        }
        Slot(m)
    }
}

impl Hooks for Slot {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.0.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {}
    fn lane(&self) -> u32 {
        0
    }
}

fn with_switch<T>(on: bool, body: impl FnOnce() -> T) -> T {
    let before = std::env::var_os("VICTORY_COUNTED_VIEWS");
    // SAFETY: the emitter reads the variable; tests that set it emit through here.
    unsafe { std::env::set_var("VICTORY_COUNTED_VIEWS", if on { "1" } else { "0" }) };
    let out = super::tests_ptr::with_ptr_check(false, body);
    // SAFETY: as above.
    unsafe {
        match before {
            Some(v) => std::env::set_var("VICTORY_COUNTED_VIEWS", v),
            None => std::env::remove_var("VICTORY_COUNTED_VIEWS"),
        }
    }
    out
}

/// The register values left by the program over `slot`.
fn run(on: bool, slot: Slot) -> Vec<u32> {
    let m = with_switch(on, || compute_module_with(&program(), 8, layout()));
    let mut host = slot;
    let out = sim::run_hooked(&m, &[], &mut host);
    out.vars.values().filter_map(|v| if let Val::Int(u) = v { Some(*u as u32) } else { None }).collect()
}

/// `[tag, i, generation, size, ...stride]` as our stamp leaves a slot.
fn record(tag: u32, size: u32, stride: u32) -> Slot {
    Slot::new([(0, tag), (4, 3), (8, 0x55), (12, size), (24, stride)])
}

#[test]
fn an_empty_view_takes_the_exit() {
    let regs = run(true, record(TAG, 0, 16));
    assert!(regs.contains(&7) && !regs.contains(&9), "{regs:x?}");
    // The old reading: dword 2 is the generation, never 0.
    let regs = run(false, record(TAG, 0, 16));
    assert!(regs.contains(&9) && !regs.contains(&7), "{regs:x?}");
}

#[test]
fn a_structured_view_counts_elements() {
    // 0x30000 bytes of 12-byte elements: 0x4000 records.
    let regs = run(true, record(TAG, 0x3_0000, 12));
    assert!(regs.contains(&0x4000) && regs.contains(&9), "{regs:x?}");
    assert!(!regs.contains(&0x55), "the generation is gone from dword 2: {regs:x?}");
}

#[test]
fn typed_views_count_elements_despite_format_bits() {
    // 1024 R16G16_UINT pairs plus the sentinel in the light atlas LUT.
    // Also cover R16_UINT (2 bytes) and R16G16B16A16_FLOAT (8 bytes).
    for (size, word) in [(4100, 0x5300_0004), (2050, 0x4300_0002), (8200, 0x7500_0008)] {
        let regs = run(true, record(TAG, size, word));
        assert!(regs.contains(&1025), "w6 {word:#x}: {regs:x?}");
    }
}

#[test]
fn a_raw_view_or_flagged_word_counts_bytes() {
    // Stride 0 (raw / constant buffer) and a texel-buffer word with flag bits: `+12` as is.
    for w6 in [0, 0x8000_0007, 7 | (1 << 27) | (4 << 24)] {
        let regs = run(true, record(TAG, 0x2_3450, w6));
        assert!(regs.contains(&0x2_3450), "w6 {w6:#x}: {regs:x?}");
    }
}

#[test]
fn an_untagged_slot_keeps_memory() {
    let regs = run(true, record(0x1234_5678, 0, 16));
    assert!(regs.contains(&0x55) && regs.contains(&9), "{regs:x?}");
}
