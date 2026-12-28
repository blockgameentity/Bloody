//! `VICTORY_VIEW_DIRECT`: accesses through a stamped table view or a root parameter, run on the
//! interpreter over a fake memory that holds the guard header, a real range table (hot pairs or
//! the binary search) and the data. With the switch every such access is one inline bound and no
//! guarded helper call, and what the program reads and stores is exactly what the guarded module
//! reads and stores: past the end of the imported range a load is 0 and a store is dropped (the
//! console's out-of-range answers), past the view's stamped length a store is dropped, an untagged
//! slot keeps the raw fallback for loads and refuses stores, a stale address reads 0.

use std::collections::BTreeMap;

use victory_shader::native::{RootParam, RootType};

use super::ptr_check::{COUNT_AT, HOT0_AT, HOT1_AT};
use super::sim::{self, mem::Hooks};
use super::tests::compute_module_with;
use super::tests_ptr::with_guard;

pub(super) const HEADER: u64 = 0x7000_0000;
pub(super) const TABLE: u64 = 0x7100_0000;
pub(super) const DATA: u64 = 0x7300_0000;
pub(super) const ROOT: u64 = 0x7500_0000;
const GUARD: u64 = 0x7700_0000;
/// Bytes of [`DATA`] and [`ROOT`] inside an imported range.
const REACH: u64 = 32;

pub(super) struct Mem {
    bytes: BTreeMap<u64, u8>,
    pub(super) stores: Vec<(u64, u64)>,
    /// Every address loaded.
    pub(super) loads: Vec<u64>,
    /// `DATA`'s slot is stamped with this address (a stale one is outside every range).
    view_at: u64,
}

impl Mem {
    /// A view slot of `len` bytes at `view_at` (tagged when `tag`), data words `0x1111_1111 * (k + 1)` at
    /// [`DATA`] and `0x0101_0101 * (k + 1)` at [`ROOT`], and a guard table admitting the descriptor table,
    /// `REACH` bytes of each, through the hot pairs (`hot`) or the search alone.
    pub(super) fn new(len: u32, tag: bool, hot: bool, view_at: u64) -> Mem {
        let mut m = Mem { bytes: BTreeMap::new(), stores: Vec::new(), loads: Vec::new(), view_at };
        m.set(TABLE, 4, if tag { 0x4549_5676 } else { 0 });
        m.set(TABLE + 12, 4, u64::from(len));
        m.set(TABLE + 16, 8, view_at);
        for k in 0..16u64 {
            m.set(DATA + 4 * k, 4, 0x1111_1111 * (k + 1));
            m.set(ROOT + 4 * k, 4, 0x0101_0101 * (k + 1));
        }
        let ranges = [(TABLE, 0x1000), (DATA, REACH), (ROOT, REACH)];
        m.set(HEADER, 8, GUARD);
        // The flat table, for a module that asks for it (`VICTORY_GUARD_FLAT=1`).
        victory_shader::guard_flat::update(&[], &ranges, |page, word| {
            m.set(HEADER + (victory_shader::guard_flat::AT + 4 * page) as u64, 4, u64::from(word));
        });
        for (i, (base, span)) in ranges.iter().enumerate() {
            m.set(GUARD + 16 * i as u64, 8, *base);
            m.set(GUARD + 16 * i as u64 + 8, 8, *span);
        }
        m.set(GUARD + u64::from(COUNT_AT), 4, ranges.len() as u64);
        for (at, (base, span)) in [HOT0_AT, HOT1_AT].into_iter().zip([ranges[1], ranges[0]]) {
            let (lo, hi) = if hot { (base, base + span) } else { (0, 0) };
            m.set(GUARD + u64::from(at), 8, lo);
            m.set(GUARD + u64::from(at) + 8, 8, hi);
        }
        m
    }

    pub(super) fn set(&mut self, a: u64, n: u64, v: u64) {
        for k in 0..n {
            self.bytes.insert(a + k, (v >> (8 * k)) as u8);
        }
    }
}

impl Hooks for Mem {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        let mut words = vec![0u64; 64];
        words[0] = TABLE;
        words[1] = ROOT;
        words[62] = HEADER;
        Some(words)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.loads.push(address);
        // Unwritten data bytes read as a pattern, not 0, so a refused access is told from a read
        // of nothing; unwritten guard/descriptor bytes read 0.
        let data = |a: u64| (DATA..DATA + 0x100).contains(&a) || (ROOT..ROOT + 0x100).contains(&a);
        (0..u64::from(bytes)).fold(0, |v, k| {
            let a = address + k;
            v | u64::from(self.bytes.get(&a).copied().unwrap_or(if data(a) { 0xAB } else { 0 })) << (8 * k)
        })
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.stores.push((address, value));
        self.set(address, u64::from(bytes), value);
    }
    fn lane(&self) -> u32 {
        0
    }
}

pub(super) fn layout() -> Vec<RootParam> {
    vec![
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 1 },
    ]
}

/// `v0 = offset`; `s[8:11]` = table slot 0; `v4 = load(view + v0)` (`load`: dwords at a time, 1 or 2);
/// `store(view + 0) = v4`; `store(view + v0) = v4`; `s12 = s_load(root + root_off)`; `store(view + 4) = s12`.
pub(super) fn program(offset: u32, load: u32, root_off: u32) -> Vec<u32> {
    let (load_op, store_op) = match load {
        1 => (0xE030_1000, 0xE070_1000),
        _ => (0xE034_1000, 0xE074_1000), // buffer_{load,store}_dwordx2
    };
    vec![
        0x7E00_0280 | (0x80 + offset), // v_mov_b32 v0, offset (inline constant)
        0x7E08_0280,                   // v_mov_b32 v4, 0
        0x7E0A_0280,                   // v_mov_b32 v5, 0
        0xBE84_0300, 0xBE85_0380,      // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000,      // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,                   // s_waitcnt lgkmcnt(0)
        load_op, 0x8002_0400,          // buffer_load_dword{,x2} v4, v0, s[8:11], 0 offen
        0xBF8C_0000,
        store_op & !0x1000, 0x8002_0400, // buffer_store_dword{,x2} v4, off, s[8:11], 0
        store_op, 0x8002_0400,         // buffer_store_dword{,x2} v4, v0, s[8:11], 0 offen
        0xF400_0301, 0xFA00_0000 | root_off, // s_load_dword s12, s[2:3], root_off
        0xBF8C_C07F,
        0x7E0C_020C,                   // v_mov_b32 v6, s12
        0xE070_0004, 0x8002_0600,      // buffer_store_dword v6, off, s[8:11], 0 offset:4
        0xBF8C_0000,
        0xBF81_0000,                   // s_endpgm
    ]
}

pub(super) fn module(on: bool, offset: u32, load: u32, root_off: u32) -> Vec<u8> {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_VIEW_DIRECT", if on { "1" } else { "0" }) };
    // These cases are the guard-vs-direct comparison of unbounded-by-length loads.
    super::load_bounds::force(Some(false));
    let m = with_guard(true, false, || compute_module_with(&program(offset, load, root_off), 8, layout()));
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_VIEW_DIRECT") };
    m
}

/// Instructions of opcode `op` in the module.
#[allow(dead_code)] fn ops(module: &[u8], op: victory_spirv::ops::Op) -> usize {
    victory_spirv::parse::parse(module).expect("it parses").iter().filter(|i| i.op == op as u32).count()
}

/// Calls of the functions whose names start with `prefix`.
pub(super) fn calls(module: &[u8], prefix: &str) -> usize {
    use victory_spirv::ops::Op;
    let list = victory_spirv::parse::parse(module).expect("it parses");
    let ids: Vec<u32> = list
        .iter()
        .filter(|i| i.op == Op::Name as u32)
        .filter(|i| victory_spirv::parse::read_string(&i.operands()[1..]).is_some_and(|n| n.starts_with(prefix)))
        .map(|i| i.operands()[0])
        .collect();
    list.iter().filter(|i| i.op == Op::FunctionCall as u32 && ids.contains(&i.operands()[2])).count()
}

fn stores(m: &[u8], len: u32, tag: bool, hot: bool, view_at: u64) -> Vec<(u64, u64)> {
    let mut mem = Mem::new(len, tag, hot, view_at);
    sim::run_hooked(m, &[], &mut mem);
    let _ = mem.view_at;
    // The snapshot form (`GUARD_TABLE_REGS`) flags a refusal at header+12 (diagnostic only); the
    // direct path never calls the guard, so compare data stores only.
    mem.stores.into_iter().filter(|(a, _)| *a != HEADER + 12).collect()
}

#[test]
fn bounded_accesses_store_what_the_guard_stores() {
    let mut differ = Vec::new();
    let mut cases = 0;
    for load in [1, 2] {
        for offset in [0, 4, 24, 28, 30, 32, 36, 60, 64] {
            for root_off in [0, 28, 32, 40] {
                let (guarded, direct) = (module(false, offset, load, root_off), module(true, offset, load, root_off));
                assert_eq!(calls(&direct, "guarded_"), 0, "no guarded helper call under the bound");
                assert!(calls(&guarded, "guarded_") > 0);
                for len in [0, 8, 32, 64] {
                    for (tag, hot, view_at) in
                        [(true, true, DATA), (true, false, DATA), (false, true, DATA), (true, true, 0x9000_0000)]
                    {
                        cases += 1;
                        let (a, b) = (stores(&guarded, len, tag, hot, view_at), stores(&direct, len, tag, hot, view_at));
                        if a != b {
                            differ.push(format!("x{load} +{offset} root+{root_off} len {len} tag {tag} hot {hot} at {view_at:#x}: guard {a:x?} direct {b:x?}"));
                        }
                    }
                }
            }
        }
    }
    assert!(differ.is_empty(), "{} of {cases} cases differ:\n{}", differ.len(), differ.join("\n"));
}

#[test]
fn the_bound_gives_the_consoles_answers() {
    let run = |offset, len, root_off| stores(&module(true, offset, 1, root_off), len, true, true, DATA);
    // Inside the view and the range: the data, stored at +0, +offset, and the root's dword at +4.
    assert_eq!(run(4, 64, 0), vec![(DATA, 0x2222_2222), (DATA + 4, 0x2222_2222), (DATA + 4, 0x0101_0101)]);
    // Past the imported range (32 bytes) but inside the view's 64: the load reads 0, the store at +32 is dropped.
    assert_eq!(run(32, 64, 0), vec![(DATA, 0), (DATA + 4, 0x0101_0101)]);
    // A dword straddling the range's end: whole access.
    assert_eq!(run(30, 64, 0), vec![(DATA, 0), (DATA + 4, 0x0101_0101)]);
    // Past the view's stamped length (8): the store at +24 is dropped, the load (no length check) reads.
    assert_eq!(run(24, 8, 0), vec![(DATA, 0x7777_7777), (DATA + 4, 0x0101_0101)]);
    // The root parameter past its range: the scalar load reads 0.
    assert_eq!(run(0, 64, 32), vec![(DATA, 0x1111_1111), (DATA, 0x1111_1111), (DATA + 4, 0)]);
    assert_eq!(run(0, 64, 28), vec![(DATA, 0x1111_1111), (DATA, 0x1111_1111), (DATA + 4, 0x0808_0808)]);
    // A stale stamp (an address no range holds): every view access reads 0 and stores nothing.
    assert_eq!(stores(&module(true, 4, 1, 0), 64, true, true, 0x9000_0000), vec![]);
}

/// `VICTORY_BOUNDS_ROOT`: with `VICTORY_LOAD_BOUNDS` on, a load through a root-parameter table calls
/// `resolve_table_bounds_root(slot, ..)` (constant operands, one number for the value numbering)
/// instead of `resolve_table_bounds(loaded address, ..)`, and reads and stores what the old form does.
#[test]
fn a_root_table_load_resolves_by_slot_and_answers_as_before() {
    let build = |root: bool, offset: u32, load: u32| {
        // SAFETY: nextest runs each test in a process of its own.
        unsafe { std::env::set_var("VICTORY_VIEW_DIRECT", "1") };
        super::load_bounds::force(Some(true));
        super::load_bounds::force_root(Some(root));
        let m = with_guard(true, false, || compute_module_with(&program(offset, load, 0), 8, layout()));
        super::load_bounds::force_root(None);
        super::load_bounds::force(None);
        m
    };
    let (mut cases, mut differ) = (0, Vec::new());
    for load in [1, 2] {
        for offset in [0, 4, 24, 30, 32, 60] {
            let (old, new) = (build(false, offset, load), build(true, offset, load));
            assert!(calls(&new, "resolve_table_bounds_root") > 0, "the load resolves by slot");
            assert_eq!(calls(&new, "resolve_table_bounds_root"), calls(&new, "resolve_table_bounds"), "only the by-slot form is called");
            assert_eq!(calls(&old, "resolve_table_bounds_root"), 0);
            assert!(calls(&old, "resolve_table_bounds") > 0);
            for len in [0, 8, 32, 64] {
                for (tag, hot, view_at) in [(true, true, DATA), (true, false, DATA), (false, true, DATA), (true, true, 0x9000_0000)] {
                    cases += 1;
                    let (a, b) = (stores(&old, len, tag, hot, view_at), stores(&new, len, tag, hot, view_at));
                    if a != b {
                        differ.push(format!("x{load} +{offset} len {len} tag {tag} hot {hot} at {view_at:#x}: by address {a:x?} by slot {b:x?}"));
                    }
                }
            }
        }
    }
    assert!(differ.is_empty(), "{} of {cases} cases differ:\n{}", differ.len(), differ.join("\n"));
}

/// `buffer_store_dword v6, off, s[8:11], s13 offset:4` with `s13 = 24` through slot 0: the console's
/// range check leaves `soffset` out, so a view stamped 8 bytes long still takes the store at byte 28
/// (inside the imported range); `VICTORY_SOFFSET_RANGE=0` keeps the old drop (24 + 4 + 4 > 8).
#[test]
fn a_store_through_soffset_is_checked_without_it() {
    let prog = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,
        0xBE8D_0398,              // s_mov_b32 s13, 24
        0x7E0C_0287,              // v_mov_b32 v6, 7
        0xE070_0004, 0x0D02_0600, // buffer_store_dword v6, off, s[8:11], s13 offset:4
        0xBF8C_0000,
        0xBF81_0000,
    ];
    let run = |on: bool, len: u32| {
        super::soffset_range::force(Some(on));
        let m = with_guard(true, false, || compute_module_with(&prog, 8, layout()));
        super::soffset_range::force(None);
        stores(&m, len, true, true, DATA)
    };
    assert_eq!(run(true, 8), vec![(DATA + 28, 7)]);
    assert_eq!(run(false, 8), vec![], "the old rule counted soffset against the length");
    // Past the imported range (32 bytes) the whole address is still refused: soffset 24 + offset 4 + 4 = 32 fits, 28 + 4 does not.
    assert_eq!(run(true, 64), vec![(DATA + 28, 7)]);
}

/// `VICTORY_TABLE_REACH` (`table_reach.rs`): the table slot check is `off + 28 <= reach(table)`, the
/// reach a hoistable per-slot call, not a guard scan in every resolve. Stores and loads agree with the
/// scan form in every case, and the by-slot helpers take the reach as a further operand.
#[test]
fn a_table_reach_resolve_answers_as_the_scan_does() {
    let build = |reach: bool, bounds: bool, offset: u32, load: u32| {
        // SAFETY: nextest runs each test in a process of its own.
        unsafe { std::env::set_var("VICTORY_VIEW_DIRECT", "1") };
        super::load_bounds::force(Some(bounds));
        super::table_reach::force(Some(reach));
        // Counts `ptr_check_admits` calls: the per-access form (the snapshot has no such helper).
        let m = super::ptr_regs::tests::unforced(|| with_guard(true, false, || compute_module_with(&program(offset, load, 0), 8, layout())));
        super::table_reach::force(None);
        super::load_bounds::force(None);
        m
    };
    let (mut cases, mut differ) = (0, Vec::new());
    for bounds in [false, true] {
        let helper = if bounds { "resolve_table_bounds_root" } else { "resolve_table_view_root" };
        for load in [1, 2] {
            for offset in [0, 4, 24, 30, 32, 60] {
                let (old, new) = (build(false, bounds, offset, load), build(true, bounds, offset, load));
                assert!(calls(&new, helper) > 0, "{helper} is called");
                assert!(calls(&new, "ptr_check_admits") < calls(&old, "ptr_check_admits"), "the table slot is no guard scan ({helper}): {} vs {}", calls(&new, "ptr_check_admits"), calls(&old, "ptr_check_admits"));
                for len in [0, 8, 32, 64] {
                    for (tag, hot, view_at) in [(true, true, DATA), (true, false, DATA), (false, true, DATA), (true, true, 0x9000_0000)] {
                        cases += 1;
                        let (a, b) = (stores(&old, len, tag, hot, view_at), stores(&new, len, tag, hot, view_at));
                        if a != b {
                            differ.push(format!("{helper} x{load} +{offset} len {len} tag {tag} hot {hot} at {view_at:#x}: scan {a:x?} reach {b:x?}"));
                        }
                    }
                }
            }
        }
    }
    assert!(differ.is_empty(), "{} of {cases} cases differ:\n{}", differ.len(), differ.join("\n"));
}
