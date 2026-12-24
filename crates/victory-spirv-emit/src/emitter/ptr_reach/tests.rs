//! `ptr_check_reach`'s range search (`reach_search`): the branch-free "last `base <= addr`, then one
//! containment test" form must give exactly the end the first form (stop at the first containing entry)
//! gave, for gaps, range edges, an overflowing end and every table length up to `MAX_RANGES`, while
//! reading fewer words and never an entry at or past `used`.
//!
//! Two layers: a plain model of both searches (`model_*`, exhaustive over generated tables and the
//! addresses around every edge), and the emitted module run on the interpreter (`reach_*`).

use std::collections::BTreeMap;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::super::ptr_check::{COUNT_AT, HOT0_AT, HOT1_AT, MAX_RANGES};
use super::super::sim::{self, Val, mem::Hooks};
use super::super::tests_ptr::with_guard;

type Table = Vec<(u64, u64)>;

/// The first form: stops at the first entry holding `addr`, two words read per probe.
fn first_form(table: &[(u64, u64)], used: usize, addr: u64) -> u64 {
    let (mut lo, mut hi, mut end) = (0, used, 0);
    while lo < hi && end == 0 {
        let mid = (lo + hi) / 2;
        let (base, span) = table[mid];
        let left = addr < base;
        let ceil = base.wrapping_add(span);
        end = if !left && addr < ceil { ceil } else { 0 };
        if left {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    end
}

/// The emitted form; `probes` collects the entry index of every step's word, `used` is the clamped count.
fn last_base_form(table: &[(u64, u64)], used: usize, addr: u64, probes: &mut Vec<usize>) -> u64 {
    if used == 0 {
        return 0;
    }
    let (mut idx, mut len) = (0, used);
    while len > 1 {
        let half = len / 2;
        let probe = idx + half;
        probes.push(probe);
        if table[probe].0 <= addr {
            idx = probe;
        }
        len -= half;
    }
    probes.push(idx);
    let (base, span) = table[idx];
    let ceil = base.wrapping_add(span);
    if used != 0 && addr >= base && addr < ceil {
        ceil
    } else {
        0
    }
}

/// The meaning: the end of the entry that holds `addr`, 0 for none.
fn reference(table: &[(u64, u64)], used: usize, addr: u64) -> u64 {
    table[..used]
        .iter()
        .find(|(b, s)| addr >= *b && addr < b.wrapping_add(*s))
        .map_or(0, |(b, s)| b.wrapping_add(*s))
}

/// A sorted, disjoint, never touching table of `n` ranges (the host merges touching ones).
fn generated(n: usize, seed: u64) -> Table {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut at = 0x1_0000 + next() % 0x4000;
    (0..n)
        .map(|_| {
            let span = 1 + next() % 0x2000;
            let entry = (at, span);
            at += span + 1 + next() % 0x3000;
            entry
        })
        .collect()
}

fn addresses(table: &[(u64, u64)], used: usize, seed: u64) -> Vec<u64> {
    let mut out = vec![0, 0xFFFF, 0x1_0000, u64::MAX, u64::MAX - 1];
    for (base, span) in &table[..used] {
        let end = base.wrapping_add(*span);
        out.extend([
            base - 1,
            *base,
            base + 1,
            end.wrapping_sub(1),
            end,
            end.wrapping_add(1),
        ]);
    }
    let top = table[..used]
        .last()
        .map_or(0x2_0000, |(b, s)| b + s + 0x100);
    let mut s = seed | 1;
    for _ in 0..200 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push(s % top);
    }
    out
}

fn steps(used: usize) -> usize {
    let (mut len, mut n) = (used, 0);
    while len > 1 {
        len -= len / 2;
        n += 1;
    }
    n
}

#[test]
fn model_gives_the_first_forms_end_for_every_table_length() {
    for n in 0..=MAX_RANGES as usize {
        let table = generated(n.max(1), 0x9E37_79B9_7F4A_7C15 ^ n as u64);
        let used = n.min(table.len());
        for addr in addresses(&table, used, n as u64 + 7) {
            let mut probes = vec![];
            let new = last_base_form(&table, used, addr, &mut probes);
            assert_eq!(new, first_form(&table, used, addr), "n={n} addr={addr:#x}");
            assert_eq!(
                new,
                reference(&table, used, addr),
                "n={n} addr={addr:#x} against the meaning"
            );
            assert!(
                probes.iter().all(|p| *p < used),
                "a probe at or past used={used}: {probes:?}"
            );
            assert_eq!(
                probes.len(),
                steps(used) + usize::from(used != 0),
                "the step count depends on used alone (n={n})"
            );
        }
    }
}

#[test]
fn model_reads_fewer_words_than_the_first_form() {
    // Loads: the new form reads one word per step plus base and span of the last entry; the first form two
    // words per probe, at most `floor(log2(used)) + 1` probes.
    for used in 1..=MAX_RANGES as usize {
        let new = steps(used) + 2;
        let old_worst = 2 * (used.ilog2() as usize + 1);
        assert!(
            new <= old_worst,
            "used={used}: {new} words against {old_worst}"
        );
    }
    assert_eq!(steps(MAX_RANGES as usize), MAX_RANGES.ilog2() as usize);
}

#[test]
fn model_keeps_the_gap_and_overflow_answers() {
    let h: u64 = 0x40 << 32;
    // An entry whose end wraps past 2^64 holds nothing, in either form (the end is 0 then).
    let wrap: Table = vec![
        (h, 0x1000),
        (h + 0x4000, 0x1000),
        (u64::MAX - 0xFFF, 0x2000),
    ];
    for addr in [
        h - 1,
        h,
        h + 0xFFF,
        h + 0x1000,
        h + 0x3FFF,
        h + 0x4FFF,
        h + 0x5000,
        u64::MAX - 0xFFF,
        u64::MAX,
    ] {
        let mut probes = vec![];
        let new = last_base_form(&wrap, 3, addr, &mut probes);
        assert_eq!(new, first_form(&wrap, 3, addr), "addr={addr:#x}");
    }
    // The gap between two ranges and the last byte of one: no reach.
    let t: Table = vec![
        (h + 0x1_0000, 0x1000),
        (h + 0x3_0000, 0x1000),
        (h + 0x5_0000, 0x1000),
    ];
    let mut p = vec![];
    assert_eq!(last_base_form(&t, 3, h + 0x2_0000, &mut p), 0);
    assert_eq!(last_base_form(&t, 3, h + 0x3_0FFF, &mut p), h + 0x3_1000);
    assert_eq!(last_base_form(&t, 3, h + 0x3_1000, &mut p), 0);
    // A stale decoy entry past `used` is never read, and an empty table answers 0.
    let decoy: Table = vec![(h + 0x1_0000, 0x1000), (h, u64::MAX / 2)];
    let mut p = vec![];
    assert_eq!(last_base_form(&decoy, 1, h + 0x8_0000, &mut p), 0);
    assert_eq!(last_base_form(&decoy, 0, h + 0x1_0000, &mut p), 0);
}

const H: u64 = 0x40 << 32;
const HEADER: u64 = 0x7000_0000;
const TABLE: u64 = 0x7100_0000;
/// The probe `s_load_dword s4, s[0:1], PROBE_OFFSET` reads 4 bytes there.
const PROBE_OFFSET: u64 = 0x10;
const SENTINEL: u32 = 0xDEAD_BEEF;

struct Mem {
    bytes: BTreeMap<u64, u8>,
    slot0: u64,
    header: u64,
    entries: u64,
}

impl Mem {
    fn set(&mut self, a: u64, bytes: u32, v: u64) {
        for k in 0..u64::from(bytes) {
            self.bytes.insert(a + k, (v >> (8 * k)) as u8);
        }
    }
}

impl Hooks for Mem {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        (set == 0 && binding == 0).then(|| {
            let mut words = vec![0u64; 64];
            words[0] = self.slot0;
            words[62] = self.header;
            words
        })
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        if (TABLE..TABLE + u64::from(COUNT_AT)).contains(&address) {
            assert!(address + u64::from(bytes) <= TABLE + 16 * self.entries);
        }
        (0..u64::from(bytes)).fold(0, |v, k| {
            v | u64::from(self.bytes.get(&(address + k)).copied().unwrap_or(0xAB)) << (8 * k)
        })
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.set(address, bytes, value);
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// `n` ranges spaced 0x2_0000 apart, spans 0x1000-0x1C00, the two at n/3 and 2n/3 the widest (the hot pair).
/// Entries past `n` are decoys that hold every probe address: a search reading one admits everything.
fn ranges(n: usize) -> Table {
    (0..n)
        .map(|i| {
            let span = if n >= 2 && (i == n / 3 || i == 2 * n / 3) {
                0x8000
            } else {
                0x1000 + (i as u64 % 7) * 0x200
            };
            (H + 0x1_0000 + i as u64 * 0x2_0000, span)
        })
        .collect()
}

fn memory(table: &Table, count: u32, slot0: u64, header: u64) -> Mem {
    let mut m = Mem {
        bytes: BTreeMap::new(),
        slot0,
        header,
        entries: u64::from(count.min(MAX_RANGES)),
    };
    m.set(HEADER, 8, TABLE);
    for (i, (base, span)) in table.iter().enumerate() {
        m.set(TABLE + 16 * i as u64, 8, *base);
        m.set(TABLE + 16 * i as u64 + 8, 8, *span);
    }
    for i in table.len()..(table.len() + 4).min(MAX_RANGES as usize) {
        m.set(TABLE + 16 * i as u64, 8, H);
        m.set(TABLE + 16 * i as u64 + 8, 8, 1 << 40);
    }
    m.set(TABLE + u64::from(COUNT_AT), 4, u64::from(count));
    let mut widest: Vec<(u64, u64)> = table.clone();
    widest.sort_by_key(|(_, span)| std::cmp::Reverse(*span));
    for (k, hot) in [HOT0_AT, HOT1_AT].into_iter().enumerate() {
        let (base, span) = widest.get(k).copied().unwrap_or((0, 0));
        m.set(TABLE + u64::from(hot), 8, base);
        m.set(
            TABLE + u64::from(hot) + 8,
            8,
            if span == 0 { 0 } else { base + span },
        );
    }
    m
}

fn build(snapshot: bool) -> (Vec<u8>, Vec<(Reg, u32)>) {
    // `s_load_dword s4, s[0:1], PROBE_OFFSET; s_waitcnt; v_mov_b32 v4, s4; s_endpgm`: under `VICTORY_VIEW_DIRECT`
    // the load is bounded by `ptr_check_reach` of the root descriptor's value.
    let prog: [u32; 5] = [
        0xF400_0100,
        0xFA00_0000 | PROBE_OFFSET as u32,
        0xBF8C_C07F,
        0x7E08_0204,
        0xBF81_0000,
    ];
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![victory_shader::native::RootParam {
            root: victory_shader::native::RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 0,
            threads: [64, 1, 1],
        }),
        code: prog.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_VIEW_DIRECT", "1") };
    let run = || {
        with_guard(true, false, || {
            crate::driver::translate_with_registers(&program)
        })
        .expect("it translates")
    };
    let (module, regs) = if snapshot {
        super::super::ptr_regs::tests::forced(run)
    } else {
        super::super::ptr_regs::tests::unforced(run)
    };
    if let Some(e) = super::super::tests::validate(&module) {
        panic!("invalid SPIR-V: {e}");
    }
    (module, regs)
}

/// The bytes from `base` to the end of the range holding it, 0 outside every range.
fn reach_of(table: &Table, base: u64) -> u64 {
    table
        .iter()
        .find(|(b, s)| base >= *b && base < b + s)
        .map_or(0, |(b, s)| b + s - base)
}

fn check(snapshot: bool, sizes: &[usize], count_of: impl Fn(usize) -> u32) {
    let (module, regs) = build(snapshot);
    let v4 = regs
        .iter()
        .find(|(r, _)| *r == Reg::V(4))
        .map(|(_, id)| *id)
        .expect("v4 is a register");
    for &n in sizes {
        let table = ranges(n);
        let mut bases = vec![];
        for i in [0, n / 3, n / 2, 2 * n / 3, n.saturating_sub(2), n - 1] {
            let (rb, rs) = table[i];
            bases.extend([
                rb + rs - (PROBE_OFFSET + 4), // exactly enough room: admitted
                rb + rs - (PROBE_OFFSET + 3), // one byte short: refused
                rb + 1,                       // inside, far from the end
                rb + rs + 1,                  // the gap after
                rb - 1,                       // the gap before
            ]);
        }
        for base in bases {
            for header in [HEADER, 0] {
                let mut mem = memory(&table, count_of(n), base, header);
                mem.set(base + PROBE_OFFSET, 4, u64::from(SENTINEL));
                let out = sim::run_hooked(&module, &[], &mut mem);
                let want = if header != 0 && reach_of(&table, base) >= PROBE_OFFSET + 4 {
                    SENTINEL
                } else {
                    0
                };
                assert_eq!(
                    out.vars.get(&v4).cloned(),
                    Some(Val::Int(want)),
                    "snapshot={snapshot} n={n} base={base:#x} header={header:#x} reach={}",
                    reach_of(&table, base)
                );
            }
        }
    }
}

#[test]
fn empty_table_does_not_read_an_entry() {
    for snapshot in [false, true] {
        let (module, regs) = build(snapshot);
        let mut mem = memory(&vec![], 0, H + 0x10000, HEADER);
        let out = sim::run_hooked(&module, &[], &mut mem);
        let v4 = regs.iter().find(|(r, _)| *r == Reg::V(4)).unwrap().1;
        assert_eq!(out.vars.get(&v4).cloned(), Some(Val::Int(0)));
    }
}

#[test]
fn a_range_below_the_address_floor_gives_no_reach() {
    // Neither form may reach memory from a base under 64 KiB, even when the table (here its hot pair)
    // holds it: the snapshot form applies the floor after the lookup.
    for snapshot in [false, true] {
        let (module, regs) = build(snapshot);
        let base = 0x200;
        let mut mem = memory(&vec![(0x100, 0x20000)], 1, base, HEADER);
        mem.set(base + PROBE_OFFSET, 4, u64::from(SENTINEL));
        let out = sim::run_hooked(&module, &[], &mut mem);
        let v4 = regs.iter().find(|(r, _)| *r == Reg::V(4)).unwrap().1;
        assert_eq!(out.vars.get(&v4).cloned(), Some(Val::Int(0)), "snapshot={snapshot}");
    }
}

#[test]
fn reach_per_access_form_matches_the_ranges() {
    check(false, &[1, 2, 3, 4, 5, 9, 37, 64, 255, 256], |n| n as u32);
}

#[test]
fn reach_snapshot_form_matches_the_ranges() {
    check(true, &[3, 4, 5, 9, 37, 64, 255, 256], |n| n as u32);
}

#[test]
fn reach_clamps_a_count_past_the_table() {
    // A count past `MAX_RANGES` is clamped to `MAX_RANGES`: no entry past the table is probed.
    check(false, &[MAX_RANGES as usize], |_| MAX_RANGES + 100);
}

/// `(name, function control)` of every function of `module`.
fn function_controls(module: &[u8]) -> Vec<(String, u32)> {
    let w: Vec<u32> = module.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let (mut names, mut funcs) = (BTreeMap::new(), Vec::new());
    let mut at = 5;
    while at < w.len() {
        let (n, op) = ((w[at] >> 16) as usize, w[at] & 0xffff);
        match op {
            5 => {
                let s: Vec<u8> = w[at + 2..at + n].iter().flat_map(|x| x.to_le_bytes()).take_while(|&b| b != 0).collect();
                names.insert(w[at + 1], String::from_utf8_lossy(&s).into_owned());
            }
            54 => funcs.push((w[at + 2], w[at + 3])),
            _ => {}
        }
        at += n;
    }
    funcs.into_iter().map(|(id, c)| (names.get(&id).cloned().unwrap_or_default(), c)).collect()
}

fn control_of(module: &[u8], name: &str) -> Option<u32> {
    function_controls(module).into_iter().find(|(n, _)| n == name).map(|(_, c)| c)
}

const INLINE: u32 = 1;
const DONT_INLINE: u32 = 2;

#[test]
fn reach_split_matches_the_ranges_and_pins_the_search() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_REACH_SPLIT", "1") };
    check(false, &[1, 2, 3, 4, 5, 9, 37, 64, 255, 256], |n| n as u32);
    check(true, &[3, 4, 5, 9, 37, 64, 255, 256], |n| n as u32);
    for snapshot in [false, true] {
        let (module, _) = build(snapshot);
        // The module is small: `auto` inlines every helper but the pinned search, which is still called.
        assert_eq!(control_of(&module, "ptr_check_reach_search"), Some(DONT_INLINE), "snapshot={snapshot}");
        assert_eq!(control_of(&module, "ptr_check_reach"), Some(INLINE), "snapshot={snapshot}");
    }
}

#[test]
fn reach_split_clamps_a_count_past_the_table() {
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_REACH_SPLIT", "1") };
    check(false, &[MAX_RANGES as usize], |_| MAX_RANGES + 100);
}

#[test]
fn reach_split_off_has_no_search_function() {
    for snapshot in [false, true] {
        let (module, _) = build(snapshot);
        assert_eq!(control_of(&module, "ptr_check_reach_search"), None);
    }
}

#[test]
fn reach_fuse_matches_the_ranges_and_inlines_the_reach() {
    // SAFETY: as above. Above the `auto` cap the helpers keep `DontInline`: the cap forced to zero.
    unsafe {
        std::env::set_var("VICTORY_REACH_FUSE", "1");
        std::env::set_var("VICTORY_GUARD_INLINE_MAX_KIB", "0");
    }
    // The calls the cap leaves, not the call-free module `call_free` makes of them at the end.
    crate::emitter::switch::off_in_this_test("VICTORY_GUARD_INLINE_BUDGET");
    check(false, &[1, 2, 3, 4, 5, 9, 37, 64, 255, 256], |n| n as u32);
    check(true, &[3, 4, 5, 9, 37, 64, 255, 256], |n| n as u32);
    for snapshot in [false, true] {
        let (module, _) = build(snapshot);
        assert_eq!(control_of(&module, "ptr_check_reach"), Some(INLINE), "snapshot={snapshot}");
        let resolve = control_of(&module, "ptr_check_root_reach").or_else(|| control_of(&module, "resolve_table_view_root"));
        assert_eq!(resolve, Some(DONT_INLINE), "the caller of the reach stays a call: snapshot={snapshot}");
    }
}

#[test]
fn reach_fuse_off_keeps_the_reach_a_call_above_the_cap() {
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE_MAX_KIB", "0") };
    crate::emitter::switch::off_in_this_test("VICTORY_GUARD_INLINE_BUDGET");
    for snapshot in [false, true] {
        let (module, _) = build(snapshot);
        assert_eq!(control_of(&module, "ptr_check_reach"), Some(DONT_INLINE), "snapshot={snapshot}");
    }
}

#[test]
fn inline_budget_inlines_a_module_the_byte_cap_leaves_a_call() {
    // The byte cap is zero (every module is "over"); the budget admits this small module.
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        std::env::set_var("VICTORY_GUARD_INLINE_MAX_KIB", "0");
        std::env::set_var("VICTORY_GUARD_INLINE_BUDGET", "50");
    }
    for snapshot in [false, true] {
        let (module, _) = build(snapshot);
        assert_eq!(control_of(&module, "ptr_check_reach"), Some(INLINE), "snapshot={snapshot}");
    }
    check(true, &[3, 9, 64], |n| n as u32);
}
