//! `merged_slot`: a store through a descriptor two branches (or two moves) chose lands in the buffer
//! of the branch that ran.
use std::collections::BTreeMap;

use victory_shader::native::{RootParam, RootType};

use super::sim::{self, mem::Hooks};
use super::tests::compute_module_with;

const TABLE: u64 = 0x7100_0000;
const POOLS: [u64; 2] = [0x7300_0000, 0x7500_0000];

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

/// `s[8:11]` = slot 0 or 1 by the dword at table `+0x40`, as `8df13f17` does; `v4` (7) stored through it.
const BRANCHED: &[u32] = &[
    0x7E08_0287, // v_mov_b32 v4, 7
    0xBE84_0300, 0xBE85_0380, // s[4:5] = the table
    0xF400_0182, 0xFA00_0040, // s_load_dword s6, s[4:5], 0x40
    0xBF8C_C07F,
    0xBF07_8006, // s_cmp_lg_u32 s6, 0
    0xBF84_0003, // s_cbranch_scc0 +3
    0xF408_0202, 0xFA00_0020, // s_load_dwordx4 s[8:11], s[4:5], 0x20
    0xBF82_0002, // s_branch +2
    0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
    0xBF8C_C07F,
    0xE070_0000, 0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
    0xBF81_0000,
];

/// Both slots loaded first (one `x16`), the choice made by moves of the four words.
const MOVED: &[u32] = &[
    0x7E08_0287,
    0xBE84_0300, 0xBE85_0380,
    0xF400_0182, 0xFA00_0040,
    0xF410_0402, 0xFA00_0000, // s_load_dwordx16 s[16:31], s[4:5], 0x0
    0xBF8C_C07F,
    0xBF07_8006, // s_cmp_lg_u32 s6, 0
    0x8508_1018, 0x8509_1119, 0x850A_121A, 0x850B_131B, // s_cselect_b32 s8..s11 = s24..s27 : s16..s19
    0xE070_0000, 0x8002_0400,
    0xBF81_0000,
];

struct Mem {
    bytes: BTreeMap<u64, u8>,
    stores: Vec<(u64, u64)>,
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

fn stores(program: &[u32], pick: u32) -> Vec<(u64, u64)> {
    let mut mem = Mem { bytes: BTreeMap::new(), stores: Vec::new() };
    let mut set = |a: u64, n: u64, v: u64| (0..n).for_each(|k| { let _ = mem.bytes.insert(a + k, (v >> (8 * k)) as u8); });
    for (slot, pool) in POOLS.into_iter().enumerate() {
        let at = TABLE + 32 * slot as u64;
        set(at, 4, 0x4549_5676);
        set(at + 12, 4, 0x1000);
        set(at + 16, 8, pool);
    }
    set(TABLE + 0x40, 4, u64::from(pick));
    let module = super::tests_ptr::with_ptr_check(false, || compute_module_with(program, 8, layout()));
    sim::run_hooked(&module, &[], &mut mem);
    mem.stores
}

#[test]
fn a_store_lands_in_the_pool_its_branch_chose() {
    assert_eq!(stores(BRANCHED, 0), vec![(POOLS[0], 7)]);
    assert_eq!(stores(BRANCHED, 1), vec![(POOLS[1], 7)]);
}

#[test]
fn a_select_of_the_words_chooses_too() {
    assert_eq!(stores(MOVED, 0), vec![(POOLS[0], 7)]);
    assert_eq!(stores(MOVED, 1), vec![(POOLS[1], 7)]);
}
