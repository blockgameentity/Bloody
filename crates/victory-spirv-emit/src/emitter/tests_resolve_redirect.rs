//! `VICTORY_RESOLVE_REDIRECT=1`: `resolve_table_bounds{_root}` redirects refused slot reads to
//! `header + ZEROS_AT` instead of branching on `ok`, stays exact for valid/untagged/stale views,
//! enforces table reach boundaries (`+27` refused, `+28`/`+31`/`+32` admitted), avoids reading
//! `0 + ZEROS_AT` when the guard header is absent or low, and leaves non-qualifying modes unchanged.

use std::collections::BTreeMap;

use victory_shader::guard_flat::{AT, PAGES, ZEROS_AT, ZEROS_BYTES};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use victory_spirv::ops::Op;

use super::super::tests::validate;
use super::super::tests_ptr::with_guard;
use super::super::tests_view_direct::{DATA, HEADER, ROOT, TABLE, layout};
use super::super::untagged::Mode as UntaggedMode;
use super::super::{load_bounds, ptr_regs, sim, table_reach, untagged};
use super::{force_resolve_redirect, force_root, resolve_redirect_enabled};

const REACH: u64 = 32;
const VIEW_TAG: u64 = 0x4549_5676;

fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var(name, value) };
}

fn remove(name: &str) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::remove_var(name) };
}

#[derive(Clone, Copy)]
struct BuildOpts {
    redirect: bool,
    by_slot: bool,
    with_table_reach: bool,
    guard_flat: bool,
    wide_loads: bool,
    zero_redirect: bool,
    guard_regs: bool,
    ptr_check: bool,
    untagged: UntaggedMode,
}

impl Default for BuildOpts {
    fn default() -> Self {
        Self {
            redirect: true,
            by_slot: true,
            with_table_reach: true,
            guard_flat: true,
            wide_loads: true,
            zero_redirect: true,
            guard_regs: true,
            ptr_check: true,
            untagged: UntaggedMode::Zero,
        }
    }
}

fn build_with(opts: BuildOpts, params: Vec<RootParam>, code: &[u32]) -> Vec<u8> {
    set("VICTORY_VIEW_DIRECT", "1");
    set("VICTORY_RESOLVE_BATCH", "0");
    set("VICTORY_GUARD_FLAT", if opts.guard_flat { "1" } else { "0" });
    set("VICTORY_WIDE_LOADS", if opts.wide_loads { "1" } else { "0" });
    set("VICTORY_ZERO_REDIRECT", if opts.zero_redirect { "1" } else { "0" });
    load_bounds::force(Some(true));
    force_root(Some(opts.by_slot));
    table_reach::force(Some(opts.with_table_reach));
    untagged::force(Some(opts.untagged));
    force_resolve_redirect(Some(opts.redirect));
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 12,
        layout: params,
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translate = || with_guard(opts.ptr_check, false, || crate::driver::translate_program(&program).expect("it translates").spirv);
    let m = if opts.guard_regs { ptr_regs::tests::forced(translate) } else { ptr_regs::tests::unforced(translate) };
    force_resolve_redirect(None);
    untagged::force(None);
    table_reach::force(None);
    force_root(None);
    load_bounds::force(None);
    assert_eq!(validate(&m), None);
    m
}

/// `s[8:11]` from table offset `table_off`; `s_buffer_load_dwordx4` and `buffer_load_dwordx4` at
/// `offset` stored to `ROOT + 0..32`.
fn wide_at(table_off: u32, offset: u32) -> Vec<u32> {
    let mut code = vec![
        0xBE84_0300, 0xBE85_0380,            // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000 | table_off, // s_load_dwordx4 s[8:11], s[4:5], table_off
        0xBF8C_C07F,
        0x7E00_0280 | (0x80 + offset),       // v_mov_b32 v0, offset
        0xF428_0304, 0xFA00_0000 | offset,   // s_buffer_load_dwordx4 s[12:15], s[8:11], offset
        0xE038_1000, 0x8002_0400,            // buffer_load_dwordx4 v[4:7], v0, s[8:11], 0 offen
        0xBF8C_0000,
        0x7E10_0202, 0x7E12_0203,            // v[8:9] = s[2:3]
    ];
    for k in 0..4 {
        code.extend([0xDC70_8000 | (4 * k), 0x007D_0008 | (4 + k) << 8]);
        code.push(0x7E14_020C + k);
        code.extend([0xDC70_8010 + 4 * k, 0x007D_0A08]);
        code.push(0xBF8C_0000);
    }
    code.push(0xBF81_0000);
    code
}

/// `buffer_load_dword ... idxen` (exercises `elems_used = true` in `emit_resolve_bounds_fn`).
fn idxen_load(index: u32) -> Vec<u32> {
    vec![
        0xBE84_0300, 0xBE85_0380,      // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000,      // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F,
        0x7E00_0280 | (0x80 + index),  // v_mov_b32 v0, index
        0x7E08_0280,                   // v_mov_b32 v4, 0
        0xE030_2000, 0x8002_0400,      // buffer_load_dword v4, v0, s[8:11], 0 idxen
        0xBF8C_0000,
        0x7E10_0202, 0x7E12_0203,      // v[8:9] = s[2:3]
        0xDC70_8000, 0x007D_0408,      // global_store_dword v[8:9], v4
        0xBF8C_0000,
        0xBF81_0000,
    ]
}

struct Mem {
    bytes: BTreeMap<u64, u8>,
    storage0: u64,
    header: u64,
    loads: Vec<(u64, u32)>,
    stores: Vec<(u64, u64)>,
}

impl Mem {
    fn new(table_off: u64, table_span: u64, tag: u32, len: u32, stride: u32, view_at: u64) -> Self {
        let mut m = Self { bytes: BTreeMap::new(), storage0: TABLE, header: HEADER, loads: Vec::new(), stores: Vec::new() };
        m.set(TABLE + table_off, 4, u64::from(tag));
        m.set(TABLE + table_off + 12, 4, u64::from(len));
        m.set(TABLE + table_off + 16, 8, view_at);
        m.set(TABLE + table_off + 24, 4, u64::from(stride));
        for k in 0..16u64 {
            m.set(DATA + 4 * k, 4, 0x1111_1111 * (k + 1));
            m.set(ROOT + 4 * k, 4, 0x0101_0101 * (k + 1));
        }
        let ranges = [(TABLE, table_span), (DATA, REACH), (ROOT, REACH)];
        victory_shader::guard_flat::update(&[], &ranges, |page, word| {
            m.set(HEADER + (AT + 4 * page) as u64, 4, u64::from(word));
        });
        m
    }

    fn set(&mut self, a: u64, n: u64, v: u64) {
        for k in 0..n {
            self.bytes.insert(a + k, (v >> (8 * k)) as u8);
        }
    }
}

impl sim::mem::Hooks for Mem {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        let mut words = vec![0u64; 64];
        words[0] = self.storage0;
        words[1] = ROOT;
        words[62] = self.header;
        Some(words)
    }

    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.loads.push((address, bytes));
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

fn within(a: u64, base: u64, bytes: u64) -> bool {
    (base..base + bytes).contains(&a)
}

fn assert_loads_allowed(loads: &[(u64, u32)], table_span: u64) {
    for &(a, bytes) in loads {
        let end = a.saturating_add(u64::from(bytes));
        let ok = (within(a, HEADER, 64) && end <= HEADER + 64)
            || (within(a, HEADER + AT as u64, 4 * PAGES as u64) && end <= HEADER + AT as u64 + 4 * PAGES as u64)
            || (within(a, HEADER + ZEROS_AT as u64, ZEROS_BYTES as u64)
                && end <= HEADER + ZEROS_AT as u64 + ZEROS_BYTES as u64)
            || within(a, TABLE, table_span)
            || (within(a, DATA, REACH) && end <= DATA + REACH)
            || (within(a, ROOT, REACH) && end <= ROOT + REACH);
        assert!(ok, "disallowed load {a:#x} ({bytes} bytes)");
    }
}

/// Whether the 16 bytes at `at` were read, as one load or as dwords: the simulator splits a vector load.
fn read16(loads: &[(u64, u32)], at: u64) -> bool {
    (0..4).all(|k| loads.iter().any(|&(a, n)| a <= at + 4 * k && at + 4 * k + 4 <= a + n as u64))
}

/// Whether any of the 16 bytes at `at` were read.
fn touches16(loads: &[(u64, u32)], at: u64) -> bool {
    loads.iter().any(|&(a, n)| a < at + 16 && at < a + n as u64)
}

fn run(m: &[u8], mem: &mut Mem) -> Vec<(u64, u64)> {
    sim::run_hooked(m, &[], mem);
    mem.stores.iter().copied().filter(|s| s.0 != HEADER + 12).collect()
}

fn helper_has_zeros_at(m: &[u8], name: &str) -> bool {
    let list = victory_spirv::parse::parse(m).expect("it parses");
    let fn_id = list.iter().find_map(|i| {
        if i.op != Op::Name as u32 {
            return None;
        }
        let n = victory_spirv::parse::read_string(&i.operands()[1..])?;
        (n == name).then_some(i.operands()[0])
    });
    let Some(fn_id) = fn_id else { return false };
    let mut in_fn = false;
    let zeros_const: Vec<u32> = list
        .iter()
        .filter(|i| i.op == Op::Constant as u32 && i.operands().len() == 4 && i.operands()[2] == ZEROS_AT as u32 && i.operands()[3] == 0)
        .map(|i| i.operands()[1])
        .collect();
    for i in &list {
        if i.op == Op::Function as u32 && i.operands()[1] == fn_id {
            in_fn = true;
        } else if in_fn && i.op == Op::FunctionEnd as u32 {
            break;
        } else if in_fn && i.op == Op::IAdd as u32 && zeros_const.contains(&i.operands()[3]) {
            return true;
        }
    }
    false
}

#[test]
fn tagged_untagged_and_stale_views_match_for_all_lengths() {
    let modes = [(true, true), (true, false), (false, false)];
    for (by_slot, with_table_reach) in modes {
        let off = build_with(BuildOpts { redirect: false, by_slot, with_table_reach, ..Default::default() }, layout(), &wide_at(0, 0));
        let on = build_with(BuildOpts { redirect: true, by_slot, with_table_reach, ..Default::default() }, layout(), &wide_at(0, 0));
        assert_ne!(off, on, "by_slot={by_slot} table_reach={with_table_reach}");
        let name = if by_slot { "resolve_table_bounds_root" } else { "resolve_table_bounds" };
        assert!(!helper_has_zeros_at(&off, name));
        assert!(helper_has_zeros_at(&on, name));
        for len in [0u32, 4, 8, 16, 20, 24, 32, 48, 64] {
            for (tag, at) in [(VIEW_TAG as u32, DATA), (0, DATA), (0x1234_5678, DATA), (VIEW_TAG as u32, 0x9000_0000), (VIEW_TAG as u32, 0)] {
                let mut ma = Mem::new(0, 0x1000, tag, len, 0, at);
                let mut mb = Mem::new(0, 0x1000, tag, len, 0, at);
                let (a, b) = (run(&off, &mut ma), run(&on, &mut mb));
                assert_loads_allowed(&mb.loads, 0x1000);
                assert_eq!(a, b, "by_slot={by_slot} table_reach={with_table_reach} len={len} tag={tag:#x} at={at:#x}");
            }
        }
    }
}

#[test]
fn idxen_loads_match_with_elements_field_used() {
    let off = build_with(BuildOpts { redirect: false, ..Default::default() }, layout(), &idxen_load(1));
    let on = build_with(BuildOpts { redirect: true, ..Default::default() }, layout(), &idxen_load(1));
    assert_ne!(off, on);
    for len in [0u32, 4, 8, 16, 32, 64] {
        for stride in [0u32, 4, 8] {
            for (tag, at) in [(VIEW_TAG as u32, DATA), (0, DATA), (VIEW_TAG as u32, 0x9000_0000)] {
                let mut ma = Mem::new(0, 0x1000, tag, len, stride, at);
                let mut mb = Mem::new(0, 0x1000, tag, len, stride, at);
                let (a, b) = (run(&off, &mut ma), run(&on, &mut mb));
                assert_loads_allowed(&mb.loads, 0x1000);
                assert_eq!(a, b, "len={len} stride={stride} tag={tag:#x} at={at:#x}");
            }
        }
    }
}

#[test]
fn table_reach_boundaries_27_28_31_32() {
    // `main`'s own zero redirect reads the zero page too: keep it out of the counts.
    set("VICTORY_ZERO_REDIRECT_MIN", "99");
    const TABLE_OFF: u64 = 0x20;
    for (by_slot, with_table_reach) in [(true, true), (true, false), (false, false)] {
        let code = wide_at(TABLE_OFF as u32, 0);
        let off = build_with(BuildOpts { redirect: false, by_slot, with_table_reach, ..Default::default() }, layout(), &code);
        let on = build_with(BuildOpts { redirect: true, by_slot, with_table_reach, ..Default::default() }, layout(), &code);
        for extra in [27u64, 28, 31, 32] {
            let span = TABLE_OFF + extra;
            let mut ma = Mem::new(TABLE_OFF, span, VIEW_TAG as u32, 32, 0, DATA);
            let mut mb = Mem::new(TABLE_OFF, span, VIEW_TAG as u32, 32, 0, DATA);
            let (a, b) = (run(&off, &mut ma), run(&on, &mut mb));
            assert_eq!(a, b, "by_slot={by_slot} table_reach={with_table_reach} extra={extra}");
            let zeros_at = HEADER + ZEROS_AT as u64;
            if extra == 27 {
                assert!(read16(&mb.loads, zeros_at), "extra=27 must redirect lower half: {:?}", mb.loads);
                assert!(read16(&mb.loads, zeros_at + 16), "extra=27 must redirect upper half: {:?}", mb.loads);
                assert!(
                    !mb.loads.iter().any(|&(addr, _)| addr == TABLE + TABLE_OFF + 16),
                    "extra=27 must not load upper slot half from table: {:?}",
                    mb.loads
                );
                assert!(
                    !touches16(&ma.loads, zeros_at) && !touches16(&ma.loads, zeros_at + 16),
                    "off build must not read zeros: {:?}",
                    ma.loads
                );
                assert!(b.iter().all(|&(_, v)| v == 0), "extra=27 must return zeros: {b:x?}");
            } else {
                assert!(read16(&mb.loads, TABLE + TABLE_OFF), "extra={extra} must load slot: {:?}", mb.loads);
                assert!(read16(&mb.loads, TABLE + TABLE_OFF + 16), "extra={extra} must load upper slot: {:?}", mb.loads);
                let data: Vec<u64> = (1..=4).flat_map(|k| [0x1111_1111 * k; 2]).collect();
                assert_eq!(b.iter().map(|s| s.1).collect::<Vec<_>>(), data, "extra={extra}");
            }
        }
    }
}

#[test]
fn invalid_table_pointers_redirect_to_zero_page() {
    // Keep `main`'s own zero_redirect from touching `s_load_dwordx4` so we observe the helper's redirect directly.
    set("VICTORY_ZERO_REDIRECT_MIN", "99");
    let invalid = [0u64, 0x40, 0xfff0, 0x9000_0000, 1u64 << 36, u64::MAX - 15];
    for by_slot in [true, false] {
        let off = build_with(BuildOpts { redirect: false, by_slot, ..Default::default() }, layout(), &wide_at(0, 0));
        let on = build_with(BuildOpts { redirect: true, by_slot, ..Default::default() }, layout(), &wide_at(0, 0));
        for ptr in invalid {
            let mut ma = Mem::new(0, 0x1000, VIEW_TAG as u32, 32, 0, DATA);
            let mut mb = Mem::new(0, 0x1000, VIEW_TAG as u32, 32, 0, DATA);
            ma.storage0 = ptr;
            mb.storage0 = ptr;
            let (a, b) = (run(&off, &mut ma), run(&on, &mut mb));
            assert_eq!(a, b, "by_slot={by_slot} ptr={ptr:#x}");
            assert!(b.iter().all(|&(_, v)| v == 0), "by_slot={by_slot} ptr={ptr:#x}: {b:x?}");
            let zeros_at = HEADER + ZEROS_AT as u64;
            assert!(read16(&mb.loads, zeros_at), "by_slot={by_slot} ptr={ptr:#x}: {:?}", mb.loads);
            assert!(read16(&mb.loads, zeros_at + 16), "by_slot={by_slot} ptr={ptr:#x}: {:?}", mb.loads);
            assert!(!mb.loads.iter().any(|&(addr, _)| addr < 0x10000 || within(addr, TABLE, 0x1000)));
        }
    }
}

#[test]
fn missing_or_low_guard_header_returns_defaults_without_reading_page_zero() {
    set("VICTORY_ZERO_REDIRECT_MIN", "99");
    for by_slot in [true, false] {
        let off = build_with(BuildOpts { redirect: false, by_slot, ..Default::default() }, layout(), &wide_at(0, 0));
        let on = build_with(BuildOpts { redirect: true, by_slot, ..Default::default() }, layout(), &wide_at(0, 0));
        for header in [0u64, 0x1000] {
            let mut ma = Mem::new(0, 0x1000, VIEW_TAG as u32, 32, 0, DATA);
            let mut mb = Mem::new(0, 0x1000, VIEW_TAG as u32, 32, 0, DATA);
            ma.header = header;
            mb.header = header;
            let (a, b) = (run(&off, &mut ma), run(&on, &mut mb));
            assert_eq!(a, b, "by_slot={by_slot} header={header:#x}");
            let zeros_at = header + ZEROS_AT as u64;
            assert!(
                !touches16(&mb.loads, zeros_at) && !touches16(&mb.loads, zeros_at + 16),
                "header={header:#x} must not read header + ZEROS_AT: {:?}",
                mb.loads
            );
            assert!(
                !mb.loads.iter().any(|&(addr, _)| within(addr, TABLE, 0x1000)),
                "header={header:#x} must not read table: {:?}",
                mb.loads
            );
            if header == 0 {
                assert!(
                    !mb.loads.iter().any(|&(addr, _)| addr < 0x10000),
                    "header=0 must not load page 0: {:?}",
                    mb.loads
                );
            }
        }
    }
}

#[test]
fn incompatible_modes_leave_module_unchanged() {
    let cases = [
        ("table", BuildOpts { untagged: UntaggedMode::Table, ..Default::default() }),
        ("vsharp", BuildOpts { untagged: UntaggedMode::Vsharp, ..Default::default() }),
        ("guard_flat=0", BuildOpts { guard_flat: false, ..Default::default() }),
        ("wide_loads=0", BuildOpts { wide_loads: false, ..Default::default() }),
        ("zero_redirect=0", BuildOpts { zero_redirect: false, ..Default::default() }),
        ("guard_regs=0", BuildOpts { guard_regs: false, ..Default::default() }),
        ("ptr_check=0", BuildOpts { ptr_check: false, ..Default::default() }),
    ];
    for (label, base) in cases {
        let off = build_with(BuildOpts { redirect: false, ..base }, layout(), &wide_at(0, 0));
        let on = build_with(BuildOpts { redirect: true, ..base }, layout(), &wide_at(0, 0));
        assert_eq!(off, on, "{label} must stay unchanged");
    }
    // `Auto` on a descriptor root resolves to `Table` and must stay unchanged.
    let mut desc_layout = layout();
    desc_layout[0].root = RootType::Descriptor;
    let mut desc_code = wide_at(0, 0);
    desc_code[1] = 0xBE85_0301; // s5 = s1
    let auto_desc_off = build_with(BuildOpts { redirect: false, untagged: UntaggedMode::Auto, ..Default::default() }, desc_layout.clone(), &desc_code);
    let auto_desc_on = build_with(BuildOpts { redirect: true, untagged: UntaggedMode::Auto, ..Default::default() }, desc_layout, &desc_code);
    assert_eq!(auto_desc_off, auto_desc_on, "Auto on RootType::Descriptor must stay unchanged");

    // `Auto` on a table root resolves to `Zero` and activates the redirect.
    let auto_table_off = build_with(BuildOpts { redirect: false, untagged: UntaggedMode::Auto, ..Default::default() }, layout(), &wide_at(0, 0));
    let auto_table_on = build_with(BuildOpts { redirect: true, untagged: UntaggedMode::Auto, ..Default::default() }, layout(), &wide_at(0, 0));
    assert_ne!(auto_table_off, auto_table_on);
}

#[test]
fn opt_in_switch_defaults_off() {
    force_resolve_redirect(None);
    remove("VICTORY_RESOLVE_REDIRECT");
    assert!(!resolve_redirect_enabled());
    set("VICTORY_RESOLVE_REDIRECT", "0");
    assert!(!resolve_redirect_enabled());
    set("VICTORY_RESOLVE_REDIRECT", "1");
    assert!(resolve_redirect_enabled());
    remove("VICTORY_RESOLVE_REDIRECT");
}
