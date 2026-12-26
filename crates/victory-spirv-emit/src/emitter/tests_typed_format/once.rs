//! `VICTORY_TYPED_ONCE`: a load on a format decoded ahead returns the registers of `typed_ld`, bit for bit, for all 128
//! run-time codes (0 and the ones no DXGI format has included), and reads the same addresses in and out of range.
use super::super::sim;
use super::super::tests::{compute_module_with, count, validate};
use super::super::{load_bounds, tests_ptr, typed_format, typed_format_outline, typed_once, view_direct};
use super::pre_format::Guarded;
use super::{DATA, ELEMENTS, Host, OUT, TABLE, layout, load_op, program_at, word24};
use victory_spirv::ops::Op;

const REGS: [u32; 4] = [0x1234_5678, 0x9ABC_DEF0, 0x3C00_4000, 0xFFFF_0001];

#[derive(Clone, Copy, PartialEq)]
enum Once {
    Off,
    On,
    /// Also for a descriptor's lone load outside every loop.
    EverySite,
}

/// `direct`: behind the pointer guard, with the view's bound inline (the bounded helpers).
fn module(code: &[u32], direct: bool, once: Once) -> Vec<u8> {
    typed_format::force(Some(true));
    typed_format_outline::force(Some(true));
    load_bounds::force(Some(false));
    view_direct::force(Some(direct));
    typed_once::force(Some(once != Once::Off));
    typed_once::force_every_site(once == Once::EverySite);
    let m = tests_ptr::with_guard(direct, false, || compute_module_with(code, 8, layout()));
    typed_once::force_every_site(false);
    typed_once::force(None);
    view_direct::force(None);
    load_bounds::force(None);
    typed_format_outline::force(None);
    typed_format::force(None);
    m
}

/// `buffer_load_format_{x..xyzw}`, then the `d16` forms.
fn loads() -> Vec<u32> {
    (1..=4).map(load_op).chain((0x80..0x84).map(|o| 0xE000_2000 | o << 18)).collect()
}

/// Bytes of an element of `code`'s layout, known format or not.
fn stride(code: u32) -> u32 {
    match code >> 2 & 3 {
        // The plain tail of code 0 reads whole dwords.
        _ if code == 0 => 4,
        0 => (code & 3) + 1,
        1 => 2 * ((code & 3) + 1),
        _ => 4,
    }
}

/// A view of `len` bytes at `DATA + base` over marker bytes, the first eight overwritten by `element`.
fn host(code: u32, base: u8, len: u32, element: [u8; 8]) -> Host {
    let mut h = Host::view(word24(stride(code), code), element);
    for k in 8..72u64 {
        h.memory.insert(DATA + k, 0xA5 ^ k as u8);
    }
    h.memory.insert(TABLE + 16, base);
    for k in 0..4 {
        h.memory.insert(TABLE + 12 + k, (len >> (8 * k)) as u8);
    }
    h
}

/// The four registers after the program, and the data addresses it read, in order.
/// (A module without the guard never reads the range table `Guarded` lays out.)
fn result(m: &[u8], h: Host) -> ([u32; 4], Vec<u64>) {
    let mut g = Guarded::new(h, true, true);
    sim::run_hooked(m, &[], &mut g);
    let regs = [0, 1, 2, 3].map(|k| g.host.word(DATA + OUT + 4 * k));
    (regs, g.reads.into_iter().filter(|a| (DATA..DATA + OUT).contains(a)).collect())
}

fn has(m: &[u8], name: &str) -> bool {
    String::from_utf8_lossy(m).contains(&format!("{name}\0"))
}

#[test]
fn every_code_loads_the_registers_of_the_per_load_decode() {
    for direct in [false, true] {
        for op in loads() {
            for index in [0, 1] {
                let code_words = program_at(REGS, op, index);
                let old = module(&code_words, direct, Once::Off);
                let new = module(&code_words, direct, Once::EverySite);
                assert!(has(&old, "typed_ld") && !has(&old, "typed_ld_once"), "op {op:#x}");
                assert!(has(&new, "typed_ld_once") && !has(&new, "typed_ld"), "op {op:#x} direct {direct}: not rewritten");
                assert_eq!(validate(&new), None);
                for code in 0..128 {
                    for element in ELEMENTS {
                        // The plain code 0 tail reads whole dwords: only a dword-aligned base.
                        for base in if code == 0 { vec![0] } else { vec![0, 3] } {
                            let mk = || host(code, base, 0x1000, element);
                            assert_eq!(
                                result(&new, mk()),
                                result(&old, mk()),
                                "code {code:#x} op {op:#x} direct {direct} index {index} base {base} element {element:02x?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn an_out_of_range_load_returns_what_it_did() {
    for op in loads() {
        for index in [0, 1, 3] {
            let code_words = program_at(REGS, op, index);
            let (old, new) = (module(&code_words, true, Once::Off), module(&code_words, true, Once::EverySite));
            assert!(has(&new, "typed_ld_once"), "op {op:#x}: not rewritten");
            for code in 0..128 {
                for len in [0, 1, 2, 3, 4, 6, 8, 12] {
                    for base in if code == 0 { vec![0] } else { vec![0, 1] } {
                        let mk = || host(code, base, len, ELEMENTS[3]);
                        assert_eq!(
                            result(&new, mk()),
                            result(&old, mk()),
                            "code {code:#x} op {op:#x} index {index} len {len} base {base}"
                        );
                    }
                }
            }
        }
    }
}

/// [`program_at`] with its access (and the wait after it) run four times in a scalar loop.
fn looped(op: u32, index: u32) -> Vec<u32> {
    let p = program_at(REGS, op, index);
    let mut out = p[..14].to_vec();
    assert_eq!(p[14], op);
    out.push(0xBE86_0380); // s_mov_b32 s6, 0
    out.extend(&p[14..17]);
    out.extend([
        0x8006_8106, // s_add_u32 s6, s6, 1
        0xBF07_8406, // s_cmp_lg_u32 s6, 4
        0xBF85_FFFA, // s_cbranch_scc1 -> the access
    ]);
    out.extend(&p[17..]);
    out
}

#[test]
fn a_view_the_loop_does_not_change_is_decoded_before_it() {
    for op in loads() {
        let code_words = looped(op, 1);
        let (old, new) = (module(&code_words, true, Once::Off), module(&code_words, true, Once::On));
        assert!(count(&new, Op::LoopMerge) >= 1);
        // The load's body may be inlined at its one site; the decode's call stays.
        assert!(has(&new, "typed_fmt_once") && !has(&new, "typed_ld"), "op {op:#x}: still decoded in the loop");
        for code in 0..128 {
            let mk = || host(code, 0, 0x1000, ELEMENTS[3]);
            assert_eq!(result(&new, mk()), result(&old, mk()), "code {code:#x} op {op:#x}");
        }
    }
}

#[test]
fn a_lone_load_outside_every_loop_keeps_the_per_load_decode() {
    let code_words = program_at(REGS, load_op(4), 0);
    let new = module(&code_words, true, Once::On);
    assert!(has(&new, "typed_ld") && !has(&new, "typed_ld_once") && !has(&new, "typed_fmt_once"));
}
