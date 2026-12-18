//! `VICTORY_TYPED_LOAD_R8`: the same registers as the generic `typed_ld` body, for every run-time format.
use victory_spirv::ops::Op;

use super::super::sim;
use super::super::tests::{compute_module_with, count, validate};
use super::super::typed_format::r8_load;
use super::super::{tests_ptr, typed_format, typed_format_outline};
use super::{DATA, ELEMENTS, Host, MARK, OUT, TABLE, formats, layout, load_op, program_at, word24};

const R8_UINT: u32 = 48;
const REGS: [u32; 4] = [MARK; 4];

/// `buffer_load_format_{x,xy,xyz,xyzw}` and their d16 forms.
fn loads() -> Vec<(u32, usize, bool)> {
    (1..=4usize)
        .map(|n| (load_op(n as u32), n, false))
        .chain((1..=4usize).map(|n| (0xE000_2000 | (0x7F + n as u32) << 18, n, true)))
        .collect()
}

fn module(op: u32, index: u32, on: bool, outline: bool) -> Vec<u8> {
    typed_format::force(Some(true));
    typed_format_outline::force(Some(outline));
    r8_load::force(Some(on));
    let m = tests_ptr::with_ptr_check(false, || {
        compute_module_with(&program_at(REGS, op, index), 8, layout())
    });
    r8_load::force(None);
    typed_format_outline::force(None);
    typed_format::force(None);
    m
}

/// A view of distinct bytes starting `base` bytes past `DATA`, the first eight overwritten by `element`.
fn host(stride: u32, code: u32, base: u8, element: [u8; 8]) -> Host {
    let mut h = Host::view(word24(stride, code), element);
    h.memory.insert(TABLE + 16, base);
    for k in 8..72u64 {
        h.memory
            .insert(DATA + k, (k as u8).wrapping_mul(37).wrapping_add(11));
    }
    h
}

fn registers(h: &Host) -> [u32; 4] {
    // The test program writes its result through the same shifted descriptor.
    let base = u64::from(h.word(TABLE + 16)) | (u64::from(h.word(TABLE + 20)) << 32);
    [0, 1, 2, 3].map(|k| h.word(base + OUT + 4 * k))
}

#[test]
fn every_run_time_format_loads_the_same_registers() {
    let mut codes: Vec<(u32, u32)> = formats()
        .into_iter()
        .map(|(_, widths, _, code)| (widths.iter().sum::<u32>().div_ceil(8).max(1), code))
        .collect();
    codes.push((4, 0));
    assert!(codes.iter().any(|c| c.1 == R8_UINT));
    for (op, n, d16) in loads() {
        for index in [0, 1, 3, 5] {
            let [old, new] = [false, true].map(|on| module(op, index, on, true));
            for &(stride, code) in &codes {
                for element in ELEMENTS {
                    // The plain code-0 tail reads whole dwords: only a dword-aligned base.
                    for base in (0..if code == 0 { 1 } else { 4 }).map(|b| b as u8) {
                        let mut want = host(stride, code, base, element);
                        let mut got = host(stride, code, base, element);
                        sim::run_hooked(&old, &[], &mut want);
                        sim::run_hooked(&new, &[], &mut got);
                        assert_eq!(
                            registers(&got),
                            registers(&want),
                            "code {code} n {n} d16 {d16} index {index} base {base} element {element:02x?}"
                        );
                        assert_eq!(got.memory, want.memory);
                    }
                }
            }
        }
    }
}

#[test]
fn r8_uint_reads_its_byte_at_any_offset() {
    for (op, n, d16) in loads() {
        for base in 0..4u8 {
            for index in 0..8u32 {
                let m = module(op, index, true, true);
                let mut h = host(
                    1,
                    R8_UINT,
                    base,
                    [0x80, 0xFF, 0x01, 0x7F, 0xA5, 0x00, 0xC3, 0x5A],
                );
                let byte = u32::from(h.memory[&(DATA + u64::from(base) + u64::from(index))]);
                sim::run_hooked(&m, &[], &mut h);
                // x, then y = z = 0 and w = the integer 1 (UINT); registers past the named channels keep their marker.
                let channels = [byte, 0, 0, 1];
                let want: [u32; 4] = if d16 {
                    // Halves pair as integers; an odd last register keeps its high half.
                    std::array::from_fn(|j| {
                        if j >= n.div_ceil(2) {
                            return MARK;
                        }
                        let lo = channels[2 * j];
                        match channels.get(2 * j + 1).filter(|_| 2 * j + 1 < n) {
                            Some(&hi) => lo | hi << 16,
                            None => lo | MARK & 0xFFFF_0000,
                        }
                    })
                } else {
                    std::array::from_fn(|k| if k < n { channels[k] } else { MARK })
                };
                assert_eq!(
                    registers(&h),
                    want,
                    "n {n} d16 {d16} base {base} index {index}"
                );
            }
        }
    }
}

#[test]
fn the_fast_arm_is_a_branch_and_the_module_stays_valid() {
    for (op, n, _) in loads() {
        let [old, new] = [false, true].map(|on| module(op, 0, on, true));
        assert_eq!(validate(&new), None, "n {n}");
        assert!(
            count(&new, Op::SelectionMerge) > count(&old, Op::SelectionMerge),
            "n {n}"
        );
        // The generic arm keeps its decode calls and the fast arm makes none.
        assert_eq!(
            count(&new, Op::FunctionCall),
            count(&old, Op::FunctionCall),
            "n {n}"
        );
    }
}

#[test]
fn nothing_else_changes() {
    // Per-site form: the switch is inert.
    for (op, _, _) in loads() {
        let [old, new] = [false, true].map(|on| module(op, 0, on, false));
        assert_eq!(old, new);
    }
    // Stores never see it.
    for n in 1..=4 {
        let store = super::store_op(n);
        let [old, new] = [false, true].map(|on| module(store, 0, on, true));
        assert_eq!(old, new, "store of {n} channels");
    }
}
