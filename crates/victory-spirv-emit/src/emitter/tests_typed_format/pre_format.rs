//! A typed MUBUF access takes its format code from the descriptor word `+24` that its bounds
//! (`VICTORY_LOAD_BOUNDS`) or view (`VICTORY_VIEW_DIRECT`) resolve already read, and calls
//! `resolve_table_format` (a second read of the same slot) only when neither resolve is there.
//! The tests run the guarded modules on the SPIR-V simulator over a fake memory that holds the
//! pointer guard (header, range table, hot pairs) and compare them with the unguarded
//! `resolve_table_format` form: same registers, same stores, no read of a slot the guard refuses.
use super::super::ptr_check::{COUNT_AT, HOT0_AT, HOT1_AT};
use super::super::sim::{self, mem::Hooks};
use super::super::tests::compute_module_with;
use super::super::{load_bounds, tests_ptr, typed_format, view_direct};
use super::{
    DATA, ELEMENTS, Host, MARK, OUT, TABLE, formats, layout, load_op, program, store_op, word24,
};

const HEADER: u64 = 0x7000_0000;
const GUARD: u64 = 0x7700_0000;
/// Bytes of [`TABLE`] and [`DATA`] the guard admits (the view's stamped length is `0x1000` too).
const SPAN: u64 = 0x1000;

/// A [`Host`] behind the pointer guard, recording every read and store.
pub(super) struct Guarded {
    pub(super) host: Host,
    pub(super) reads: Vec<u64>,
    writes: Vec<u64>,
}

impl Guarded {
    /// The guard admits `DATA` and, with `table`, the descriptor table; `hot` also fills the two
    /// precomputed pairs (else the range search alone answers).
    pub(super) fn new(host: Host, table: bool, hot: bool) -> Guarded {
        let mut g = Guarded {
            host,
            reads: Vec::new(),
            writes: Vec::new(),
        };
        let ranges: Vec<u64> = if table { vec![TABLE, DATA] } else { vec![DATA] };
        g.set(HEADER, 8, GUARD);
        for (i, base) in ranges.iter().enumerate() {
            g.set(GUARD + 16 * i as u64, 8, *base);
            g.set(GUARD + 16 * i as u64 + 8, 8, SPAN);
        }
        g.set(GUARD + u64::from(COUNT_AT), 4, ranges.len() as u64);
        let pairs = if hot && table {
            [(DATA, DATA + SPAN), (TABLE, TABLE + SPAN)]
        } else {
            [(0, 0); 2]
        };
        for (at, (lo, hi)) in [HOT0_AT, HOT1_AT].into_iter().zip(pairs) {
            g.set(GUARD + u64::from(at), 8, lo);
            g.set(GUARD + u64::from(at) + 8, 8, hi);
        }
        g
    }

    fn set(&mut self, at: u64, bytes: u64, value: u64) {
        for k in 0..bytes {
            self.host.memory.insert(at + k, (value >> (8 * k)) as u8);
        }
    }

    /// How often the slot's `+24` word was read.
    fn word24_reads(&self) -> usize {
        self.reads.iter().filter(|&&a| a == TABLE + 24).count()
    }
}

impl Hooks for Guarded {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        let mut words = vec![TABLE; 64];
        words[62] = HEADER;
        Some(words)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.reads.push(address);
        self.host.load(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.writes.push(address);
        self.host.store(address, bytes, value);
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// `access` with the switches set: `guard` is the pointer guard, `bounds` / `direct` the two resolves.
fn module(access: u32, regs: [u32; 4], guard: bool, bounds: bool, direct: bool) -> Vec<u8> {
    typed_format::force(Some(true));
    load_bounds::force(Some(bounds));
    view_direct::force(Some(direct));
    let m = tests_ptr::with_guard(guard, false, || {
        compute_module_with(&program(regs, access), 8, layout())
    });
    view_direct::force(None);
    load_bounds::force(None);
    typed_format::force(None);
    m
}

/// The unguarded form every format code comes from `resolve_table_format` in.
fn baseline(access: u32, regs: [u32; 4]) -> Vec<u8> {
    module(access, regs, false, false, false)
}

fn has_format_helper(m: &[u8]) -> bool {
    String::from_utf8_lossy(m).contains("resolve_table_format")
}

/// What the program left: the first dwords of the element and the registers it stored at `OUT`.
fn result(h: &Host) -> [u32; 8] {
    let mut out = [0; 8];
    for k in 0..4u64 {
        out[k as usize] = h.word(DATA + 4 * k);
        out[4 + k as usize] = h.word(DATA + OUT + 4 * k);
    }
    out
}

fn stride_of(widths: &[u32]) -> u32 {
    widths.iter().sum::<u32>().div_ceil(8).max(1)
}

/// `buffer_load_format_d16_{x,xy,xyz,xyzw}`.
fn d16_load_op(n: u32) -> u32 {
    0xE000_2000 | (0x7F + n) << 18
}

#[test]
fn the_format_helper_stays_only_where_no_resolve_carries_the_word() {
    for n in 1..=4 {
        for (bounds, direct) in [(false, false), (true, false), (false, true), (true, true)] {
            for op in [load_op(n), d16_load_op(n)] {
                let m = module(op, [MARK; 4], true, bounds, direct);
                assert_eq!(
                    has_format_helper(&m),
                    !(bounds || direct),
                    "load {op:#x} bounds {bounds} direct {direct}"
                );
            }
            // Only the view resolve is taken by a store: the length-bounded load form is a load's.
            let m = module(store_op(n), [MARK; 4], true, bounds, direct);
            assert_eq!(
                has_format_helper(&m),
                !direct,
                "store x{n} bounds {bounds} direct {direct}"
            );
        }
    }
}

#[test]
fn guarded_loads_convert_like_the_format_helper_form() {
    for named in [1, 2, 4] {
        let old = baseline(load_op(named), [MARK; 4]);
        for (bounds, direct) in [(true, false), (false, true), (true, true)] {
            let new = module(load_op(named), [MARK; 4], true, bounds, direct);
            assert!(!has_format_helper(&new));
            let mut codes: Vec<(u32, u32, u32)> = formats()
                .into_iter()
                .map(|(dxgi, widths, _, code)| (dxgi, stride_of(&widths), code))
                .collect();
            // Code 0: the plain dword access, which must stay the plain dword access.
            codes.push((0, 16, 0));
            for (dxgi, stride, code) in codes {
                for element in [ELEMENTS[0], ELEMENTS[3], ELEMENTS[4]] {
                    let mut want = Host::view(word24(stride, code), element);
                    sim::run_hooked(&old, &[], &mut want);
                    let mut got =
                        Guarded::new(Host::view(word24(stride, code), element), true, true);
                    sim::run_hooked(&new, &[], &mut got);
                    assert_eq!(
                        result(&got.host),
                        result(&want),
                        "dxgi {dxgi} x{named} element {element:02x?} bounds {bounds} direct {direct}"
                    );
                }
            }
        }
    }
}

#[test]
fn guarded_stores_pack_like_the_format_helper_form() {
    let floats = [0.25f32, 0.5, 0.75, 1.0].map(f32::to_bits);
    for regs in [[0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888], floats] {
        for named in [1, 2, 4] {
            let old = baseline(store_op(named), regs);
            for (bounds, direct, hot) in [(false, true, true), (true, true, false)] {
                let new = module(store_op(named), regs, true, bounds, direct);
                assert!(!has_format_helper(&new));
                let mut codes: Vec<(u32, u32, u32)> = formats()
                    .into_iter()
                    .map(|(dxgi, widths, _, code)| (dxgi, stride_of(&widths), code))
                    .collect();
                codes.push((0, 16, 0));
                for (dxgi, stride, code) in codes {
                    let mut want = Host::view(word24(stride, code), [0xA5; 8]);
                    sim::run_hooked(&old, &[], &mut want);
                    let mut got =
                        Guarded::new(Host::view(word24(stride, code), [0xA5; 8]), true, hot);
                    sim::run_hooked(&new, &[], &mut got);
                    assert_eq!(
                        result(&got.host),
                        result(&want),
                        "dxgi {dxgi} x{named} regs {regs:x?} bounds {bounds} direct {direct} hot {hot}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_slot_the_guard_refuses_is_neither_read_nor_followed() {
    let rgba8_unorm = formats().into_iter().find(|f| f.0 == 28).unwrap().3;
    let regs = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];
    for access in [load_op(2), store_op(2), load_op(4), store_op(4)] {
        for (bounds, direct) in [(false, false), (true, false), (false, true), (true, true)] {
            let m = module(access, regs, true, bounds, direct);
            let mut g = Guarded::new(Host::view(word24(4, rgba8_unorm), [0xA5; 8]), false, false);
            sim::run_hooked(&m, &[], &mut g);
            let slot: Vec<u64> = g
                .reads
                .iter()
                .copied()
                .filter(|a| (TABLE..TABLE + 28).contains(a))
                .collect();
            assert!(
                slot.is_empty(),
                "access {access:#x} bounds {bounds} direct {direct}: read the refused slot {slot:x?}"
            );
            let data: Vec<u64> = g
                .writes
                .iter()
                .copied()
                .filter(|a| (DATA..DATA + SPAN).contains(a))
                .collect();
            assert!(
                data.is_empty(),
                "access {access:#x} bounds {bounds} direct {direct}: stored {data:x?}"
            );
        }
    }
}

#[test]
fn the_format_word_is_read_once_less_when_the_bounds_resolve_has_it() {
    let rgba8_unorm = formats().into_iter().find(|f| f.0 == 28).unwrap().3;
    let reads = |bounds| {
        let m = module(load_op(2), [MARK; 4], true, bounds, false);
        let mut g = Guarded::new(Host::view(word24(4, rgba8_unorm), [0x11; 8]), true, true);
        sim::run_hooked(&m, &[], &mut g);
        g.word24_reads()
    };
    let (separate, shared) = (reads(false), reads(true));
    assert!(shared >= 1, "the bounds resolve reads the word");
    assert!(
        shared < separate,
        "word +24 read {shared} times with the bounds resolve, {separate} with the format helper"
    );
}
