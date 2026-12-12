//! `VICTORY_RESOLVE_WRITE=1`: a store's descriptor resolve as the invariant
//! `resolve_table_write` call plus the bounds test in the caller writes exactly what
//! `resolve_table_address(.., false, access_end)` writes, for every table state, and
//! two stores through one view share one call (`gvn`).
use std::collections::BTreeMap;

use victory_shader::native::{RootParam, RootType};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::sim::{self, mem::Hooks};
use super::tests::compute_module_with;

const TABLE: u64 = 0x7100_0000;
const BUFFER: u64 = 0x5_2000_0000;

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

/// `v0 = index`, `v4 = 0x11`, `v5 = 0x22`; descriptor `s[8:11]` from table slot 0; then two
/// `buffer_store_dword ... idxen` through it at byte offsets 0 and 4.
fn program(index: u32) -> Vec<u32> {
    vec![
        0x7E00_0280 | (0x80 + index), // v_mov_b32 v0, index (inline constant)
        0x7E08_02FF, 0x0000_0011,     // v_mov_b32 v4, 0x11
        0x7E0A_02FF, 0x0000_0022,     // v_mov_b32 v5, 0x22
        0xBE84_0300, 0xBE85_0380,     // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000,     // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,                  // s_waitcnt lgkmcnt(0)
        0xE070_2000, 0x8002_0400,     // buffer_store_dword v4, v0, s[8:11], 0 idxen
        0xE070_2004, 0x8002_0500,     // buffer_store_dword v5, v0, s[8:11], 0 idxen offset:4
        0xBF8C_0000,                  // s_waitcnt
        0xBF81_0000,                  // s_endpgm
    ]
}

fn emit(on: bool, index: u32) -> Vec<u8> {
    let before = std::env::var_os("VICTORY_RESOLVE_WRITE");
    // SAFETY: nextest runs each test in its own process; the emitter only reads it.
    unsafe {
        if on {
            std::env::set_var("VICTORY_RESOLVE_WRITE", "1");
        } else {
            std::env::remove_var("VICTORY_RESOLVE_WRITE");
        }
    }
    let m = super::tests_ptr::with_ptr_check(false, || compute_module_with(&program(index), 8, layout()));
    // SAFETY: as above.
    unsafe {
        match before {
            Some(v) => std::env::set_var("VICTORY_RESOLVE_WRITE", v),
            None => std::env::remove_var("VICTORY_RESOLVE_WRITE"),
        }
    }
    m
}

/// One table slot: tag (`+0`), byte length (`+12`), device address (`+16`), stride (`+24`).
fn slot(tagged: bool, byte_len: u32, stride: u32) -> BTreeMap<u64, u8> {
    let mut m = BTreeMap::new();
    let tag = if tagged { 0x4549_5676u32 } else { 0x1234_5678 };
    let words = [(0u64, tag), (12, byte_len), (16, BUFFER as u32), (20, (BUFFER >> 32) as u32), (24, stride)];
    for (off, v) in words {
        for k in 0..4 {
            m.insert(TABLE + off + k, (v >> (8 * k)) as u8);
        }
    }
    m
}

#[derive(Default)]
struct Host {
    memory: BTreeMap<u64, u8>,
    stores: Vec<(u64, u32, u64)>,
}

impl Hooks for Host {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.memory.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.stores.push((address, bytes, value));
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// Calls of the function named `name` in `module`.
fn calls_of(module: &[u8], name: &str) -> usize {
    let all = parse(module).expect("it parses");
    let want: Vec<u8> = name.bytes().collect();
    let id = all.iter().find_map(|i| {
        let o = i.operands();
        if i.op != Op::Name as u32 || o.len() < 2 {
            return None;
        }
        let bytes: Vec<u8> = o[1..].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
        (bytes == want).then_some(o[0])
    });
    let Some(id) = id else { return 0 };
    all.iter().filter(|i| i.op == Op::FunctionCall as u32 && i.operands()[2] == id).count()
}

#[test]
fn the_split_store_writes_what_the_helper_bound_writes() {
    let mut cases = 0;
    let mut written = 0;
    for index in [0u32, 1, 3, 7] {
        let (old, new) = (emit(false, index), emit(true, index));
        for tagged in [false, true] {
            for byte_len in [0u32, 4, 8, 12, 16, 28, 32, 36] {
                for stride in [0u32, 4, 8] {
                    let run = |m: &[u8]| {
                        let mut host = Host { memory: slot(tagged, byte_len, stride), ..Host::default() };
                        sim::run_hooked(m, &[], &mut host);
                        host.stores
                    };
                    let (a, b) = (run(&old), run(&new));
                    assert_eq!(a, b, "index {index} tagged {tagged} len {byte_len} stride {stride}");
                    cases += 1;
                    written += a.len();
                }
            }
        }
    }
    // Both outcomes occur: stores inside the length land, the rest are dropped.
    assert!(written > 0 && written < cases * 2, "{written} of {} stores landed", cases * 2);
}

#[test]
fn two_stores_through_one_view_share_one_resolve() {
    let (old, new) = (emit(false, 3), emit(true, 3));
    assert_eq!(calls_of(&old, "resolve_table_address"), 2);
    assert_eq!(calls_of(&new, "resolve_table_address"), 0);
    assert_eq!(calls_of(&new, "resolve_table_write"), 1, "gvn numbers the second call");
}

#[test]
fn the_split_store_validates_with_the_guard_on() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_RESOLVE_WRITE", "1") };
    let m = super::tests_ptr::with_ptr_check(true, || compute_module_with(&program(3), 8, layout()));
    assert_eq!(calls_of(&m, "resolve_table_write"), 1);
}
