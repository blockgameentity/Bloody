//! The two `VICTORY_PTR_CHECK` sites that were code without a refusal count:
//! the atomic and the half-width load. Both had the admission test and wrote no
//! tally, so a run's `pointer_refused` under-reported by every one of them.
//!
//! Kept out of `tests.rs` for the line cap, like `tests_ptr`, `tests_heap` and
//! the rest of this module's files.

use victory_spirv::ops::Op;

use super::tests::{compute_module_with, count};

/// The atomic's refusal is counted: with `VICTORY_PTR_CHECK` on, an address
/// outside every imported range reaches no memory *and* bumps the table's
/// counter, so a report can name the count. Off, the module is the words it
/// always was.
#[test]
fn a_guarded_atomic_counts_its_refusal() {
    use super::tests_ptr::with_ptr_check;
    use victory_shader::native::{RootParam, RootType};
    let layout = || {
        vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }]
    };
    let emit = || {
        compute_module_with(
            &[
                0xBE84_0300, // s_mov_b32 s4, s0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
                0xFA00_0000,
                0x7E02_0285, // v_mov_b32 v1, 5
                0x7E04_0280, // v_mov_b32 v2, 0
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xE0D8_5000, // buffer_atomic_umin v1, v2, s[8:11], 0 offen glc
                0x8002_0102,
                0xBF81_0000, // s_endpgm
            ],
            4,
            layout(),
        )
    };
    let off = with_ptr_check(false, emit);
    let on = with_ptr_check(true, emit);
    assert_ne!(off, on, "the guard reaches the atomic path");
    // Two increments, not one: the descriptor load from the table is a
    // guarded read too, and its refusal counts as well as the atomic's.
    // `buffer_atomic_umin` itself stays one `OpAtomicUMin`.
    assert_eq!(count(&off, Op::AtomicIAdd), 0);
    assert_eq!(count(&on, Op::AtomicIAdd), 2);
    assert_eq!(count(&on, Op::AtomicUMin), 1);
}

/// The same for the half-width load: a `buffer_load_format_d16_*` outside
/// every imported range writes zero and counts the refusal, which the site did
/// not do before -- it had the admission test and no tally, so a run's
/// counter under-reported by every half-width read of a bad address.
#[test]
fn a_guarded_d16_load_counts_its_refusal() {
    use super::tests_ptr::with_ptr_check;
    use victory_shader::native::{RootParam, RootType};
    let layout = || {
        vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }]
    };
    let emit = || {
        compute_module_with(
            &[
                0xBE84_0300, // s_mov_b32 s4, s0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
                0xFA00_0000,
                0x7E04_0280, // v_mov_b32 v2, 0
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xE20C_1000, // buffer_load_format_d16_xyzw v[4:5], v2, s[8:11], 0 offen
                0x8002_0402,
                0xBF81_0000, // s_endpgm
            ],
            8,
            layout(),
        )
    };
    let off = with_ptr_check(false, emit);
    let on = with_ptr_check(true, emit);
    assert_ne!(off, on, "the guard reaches the d16 load");
    // The table read is guarded too, so the half-width read's refusal is the
    // second increment.
    assert_eq!(count(&off, Op::AtomicIAdd), 0);
    assert_eq!(count(&on, Op::AtomicIAdd), 2);
}

