//! `VICTORY_TYPED_STORE_R8`: the same bytes as the four-channel encode, for every run-time format.
use victory_spirv::ops::Op;

use super::super::sim;
use super::super::tests::{compute_module_with, count, validate};
use super::super::typed_format::r8_store;
use super::super::{tests_ptr, typed_format, typed_format_branch, typed_format_outline};
use super::{DATA, ELEMENTS, Host, TABLE, formats, layout, program_at, store_op, word24};

const R8_UINT: u32 = 48;
const REGS: [[u32; 4]; 3] = [
    [0x5B, 0x1122_3344, 0x3C00_4000, 0xFFFF_0001],
    [0x1FF, 0xFFFF_FFFF, 0, 0x8000_0000],
    [0x3F00_0000, 0xBF80_0000, 0x7F80_0000, 0x7FC0_0000],
];

/// Stores naming XYZW: `buffer_store_format_xyzw` and its d16 form.
fn xyzw_stores() -> [u32; 2] {
    [store_op(4), 0xE000_2000 | 0x87 << 18]
}

fn module(regs: [u32; 4], op: u32, index: u32, on: bool, outline: bool) -> Vec<u8> {
    typed_format::force(Some(true));
    typed_format_outline::force(Some(outline));
    r8_store::force(Some(on));
    // These tests count the per-channel `typed_enc` calls of the old form.
    typed_format_branch::force(Some(false));
    let m = tests_ptr::with_ptr_check(false, || compute_module_with(&program_at(regs, op, index), 8, layout()));
    typed_format_branch::force(None);
    r8_store::force(None);
    typed_format_outline::force(None);
    typed_format::force(None);
    m
}

/// A view of `0xA5` bytes starting `base` bytes past `DATA`.
fn host(stride: u32, code: u32, base: u8, element: [u8; 8]) -> Host {
    let mut h = Host::view(word24(stride, code), element);
    h.memory.insert(TABLE + 16, base);
    for k in 8..72u64 {
        h.memory.insert(DATA + k, 0xA5);
    }
    h
}

#[test]
fn every_run_time_format_stores_the_same_bytes() {
    let mut codes: Vec<(u32, u32)> =
        formats().into_iter().map(|(_, widths, _, code)| (widths.iter().sum::<u32>().div_ceil(8).max(1), code)).collect();
    codes.push((4, 0));
    assert!(codes.iter().any(|c| c.1 == R8_UINT));
    for outline in [false, true] {
        for op in xyzw_stores() {
            for regs in REGS {
                let [old, new] = [false, true].map(|on| module(regs, op, 1, on, outline));
                for &(stride, code) in &codes {
                    for element in ELEMENTS {
                        let mut want = host(stride, code, 0, element);
                        let mut got = host(stride, code, 0, element);
                        sim::run_hooked(&old, &[], &mut want);
                        sim::run_hooked(&new, &[], &mut got);
                        assert_eq!(got.memory, want.memory, "code {code} op {op:#x} outline {outline} regs {regs:x?}");
                    }
                }
            }
        }
    }
}

#[test]
fn r8_uint_writes_only_its_byte_at_any_offset() {
    use victory_shader::spv_features::{support, with_features};
    for features in [0, support::NARROW_STORES] {
        for outline in [false, true] {
            for base in 0..4u8 {
                for index in 0..8u32 {
                    let m = with_features(features, || module([0x1FF; 4], store_op(4), index, true, outline));
                    let mut h = host(1, R8_UINT, base, [0xA5; 8]);
                    let mut want = h.memory.clone();
                    // UINT saturates to the field.
                    want.insert(DATA + u64::from(base) + u64::from(index), 0xFF);
                    sim::run_hooked(&m, &[], &mut h);
                    // Below the program's own dump of v4..v7 at `DATA + OUT`.
                    for k in 0..72u64 {
                        assert_eq!(h.memory.get(&(DATA + k)), want.get(&(DATA + k)), "base {base} index {index} byte {k}");
                    }
                }
            }
        }
    }
}

#[test]
fn only_xyzw_stores_change_and_the_module_stays_valid() {
    for outline in [false, true] {
        for op in xyzw_stores() {
            let [old, new] = [false, true].map(|on| module(REGS[0], op, 0, on, outline));
            assert_eq!(count(&new, Op::FunctionCall), count(&old, Op::FunctionCall) + 1, "the extra X-only encode");
            assert_eq!(validate(&new), None);
        }
        for n in 1..=3 {
            let [old, new] = [false, true].map(|on| module(REGS[0], store_op(n), 0, on, outline));
            assert_eq!(old, new, "store of {n} channels");
        }
    }
}
