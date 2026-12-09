//! `global_atomic_*`, and byte/short stores, at an address the program computes
//! in registers (the title's BVH builder writes its bounds this way).
//!
//! Words are the instructions the title's `XboxBvhBuilder.dll` programs hold
//! (`global_atomic_fmax v[16:17], v22, null`, `global_atomic_add v11, v[11:12],
//! v13, null offset:12 glc`); the checks are the module's shape (one atomic or
//! compare-exchange loop per instruction, through the guarded pointer) and
//! that it validates, which `compute_module` asserts.

use victory_spirv::ops::Op;

use super::tests::{compute_module, count};
use super::tests_register::with_register_address;

fn module(words: &[u32]) -> Vec<u8> {
    super::tests_ptr::with_ptr_check(false, || {
        with_register_address(true, || compute_module(words, 32))
    })
}

#[test]
fn global_atomic_add_with_a_return_is_one_atomic_add() {
    let m = module(&[
        0x3416_0086, // v_lshlrev_b32 v11, 6, v0 (address low)
        0x7E18_0280, // v_mov_b32 v12, 0 (address high)
        0x7E1A_0285, // v_mov_b32 v13, 5
        0xDCC9_800C, // global_atomic_add v11, v[11:12], v13, null offset:12 glc
        0x0B7D_0D0B,
        0xBF81_0000,
    ]);
    assert_eq!(count(&m, Op::AtomicIAdd), 1);
    assert_eq!(count(&m, Op::ConvertUToPtr), 1, "one physical pointer");
}

#[test]
fn global_atomic_fmax_is_a_compare_exchange_loop() {
    let m = module(&[
        0x3420_0086, // v_lshlrev_b32 v16, 6, v0
        0x7E22_0280, // v_mov_b32 v17, 0
        0x7E2C_0280, // v_mov_b32 v22, 0
        0xDD00_8000, // global_atomic_fmax v[16:17], v22, null
        0x007D_1610,
        0xBF81_0000,
    ]);
    assert_eq!(count(&m, Op::AtomicCompareExchange), 1, "the loop's swap");
    assert!(count(&m, Op::LoopMerge) >= 1);
}

#[test]
fn global_atomic_fmin_is_a_compare_exchange_loop() {
    let m = module(&[
        0x3420_0086,
        0x7E22_0280,
        0x7E2C_0280,
        0xDCFC_8004, // global_atomic_fmin v[16:17], v22, null offset:4
        0x007D_1610,
        0xBF81_0000,
    ]);
    assert_eq!(count(&m, Op::AtomicCompareExchange), 1);
}
