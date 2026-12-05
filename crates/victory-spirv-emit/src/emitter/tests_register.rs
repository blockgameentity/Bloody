//! An address the program computes in registers: the title's raw 40-bit title
//! address, which is how its BVH traversal reads a node tree
//! (`docs/fork-ray-tracing.md`), behind `VICTORY_REGISTER_ADDRESS`.

use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::{compute_module, count};

/// Emits with `VICTORY_REGISTER_ADDRESS` set and puts the environment back
/// however the emission ends.
pub(super) fn with_register_address<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let before = std::env::var_os("VICTORY_REGISTER_ADDRESS");
    // SAFETY: the translator only reads the variable, and the test that sets
    // it emits through here.
    unsafe { std::env::set_var("VICTORY_REGISTER_ADDRESS", if on { "1" } else { "0" }) };
    let out = f();
    unsafe {
        match before {
            Some(value) => std::env::set_var("VICTORY_REGISTER_ADDRESS", value),
            None => std::env::remove_var("VICTORY_REGISTER_ADDRESS"),
        }
    }
    out
}

/// Emits with `VICTORY_ADDRESS_PHI` set and puts the environment back however
/// the emission ends.
fn with_address_phi<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let before = std::env::var_os("VICTORY_ADDRESS_PHI");
    // SAFETY: the translator only reads the variable, and the test that sets
    // it emits through here.
    unsafe { std::env::set_var("VICTORY_ADDRESS_PHI", if on { "1" } else { "0" }) };
    let out = f();
    unsafe {
        match before {
            Some(value) => std::env::set_var("VICTORY_ADDRESS_PHI", value),
            None => std::env::remove_var("VICTORY_ADDRESS_PHI"),
        }
    }
    out
}

/// A `global_load_dword` whose address control flow joins -- `v1` is 4 on one
/// path and `v0 << 6` on the other -- is the same register address a plain
/// computed one is, so with `VICTORY_ADDRESS_PHI` it translates to the same
/// shape. The register file holds whichever edge ran, so the phi's own dword
/// is the base and nothing else is needed.
#[test]
fn an_address_joined_by_control_flow_translates() {
    let words = [
        0x7E04_0280, // 0x0: v_mov_b32 v2, 0
        0xBF06_8009, // 0x4: s_cmp_eq_u32 s9, 0
        0xBF85_0002, // 0x8: s_cbranch_scc1 -> 0x14
        0x7E02_0284, // 0xc: v_mov_b32 v1, 4
        0xBF82_0001, // 0x10: s_branch -> 0x18
        0x3402_0086, // 0x14: v_lshlrev_b32 v1, 6, v0
        0xDC30_8000,
        0x037D_0001, // 0x18: global_load_dword v3, v[1:2], off
        0xBF81_0000, // s_endpgm
    ];
    let module = super::tests_ptr::with_ptr_check(false, || {
        with_address_phi(true, || compute_module(&words, 8))
    });
    assert_eq!(count(&module, Op::ConvertUToPtr), 1, "one physical pointer");
    assert!(
        count(&module, Op::Load) >= 2,
        "the guarded node read and the dwords"
    );
}

/// A `global_load_dword` each lane addresses with its own computed VGPR pair
/// -- `v1 = v0 << 6` and `v2 = 0`, no root parameter anywhere -- is the
/// title's BVH traversal reading a node by raw address
/// (`docs/fork-ray-tracing.md`). With `VICTORY_REGISTER_ADDRESS=1` it
/// translates: the 64-bit address is formed from the two dwords and read
/// through the guard, and the module is one `spirv-val` accepts.
#[test]
fn a_register_address_load_translates() {
    let words = [
        0x3402_0086, // v_lshlrev_b32 v1, 6, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xDC30_8000,
        0x037D_0001, // global_load_dword v3, v[1:2], off
        0xBF81_0000, // s_endpgm
    ];
    let module = super::tests_ptr::with_ptr_check(false, || {
        with_register_address(true, || compute_module(&words, 8))
    });
    // The address is the register pair, formed the way a root parameter's is:
    // zero-extended, shifted by 32 and OR-ed together, then converted to a
    // physical pointer and read through the null guard.
    assert!(
        count(&module, Op::UConvert) >= 1,
        "the low address dword widened"
    );
    assert!(
        count(&module, Op::ShiftLeftLogical) >= 1,
        "the high dword moved up"
    );
    assert_eq!(count(&module, Op::ConvertUToPtr), 1, "one physical pointer");
    assert!(
        count(&module, Op::Load) >= 2,
        "the guarded node read and the dwords"
    );
}
