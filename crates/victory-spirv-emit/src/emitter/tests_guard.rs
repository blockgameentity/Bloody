//! The two `VICTORY_PTR_CHECK` sites that were code without a refusal count:
//! the atomic and the half-width load. Both had the admission test and wrote no
//! tally, so a run's `pointer_refused` under-reported by every one of them.
//!
//! Kept out of `tests.rs` for the line cap, like `tests_ptr`, `tests_heap` and
//! the rest of this module's files.

use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::{compute_module_with, count, validate};

/// Counts `OpFunctionCall`s targeting the `ptr_check_refused` helper (the
/// single function whose body holds `OpAtomicIAdd`).
fn refusal_calls(module: &[u8]) -> usize {
    let insts = parse(module).expect("valid module");
    let mut current_fn = None;
    let mut refused_fn = None;
    for i in &insts {
        if i.op == Op::Function as u32 {
            current_fn = i.operands.get(1).copied();
        } else if i.op == Op::FunctionEnd as u32 {
            current_fn = None;
        } else if i.op == Op::AtomicIAdd as u32 {
            refused_fn = current_fn;
        }
    }
    let Some(refused_fn) = refused_fn else {
        return 0;
    };
    insts
        .iter()
        .filter(|i| i.op == Op::FunctionCall as u32 && i.operands.get(2) == Some(&refused_fn))
        .count()
}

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
    // One `OpAtomicIAdd` in the `ptr_check_refused` helper, called twice:
    // the table read and the atomic itself both count refusals via
    // `OpFunctionCall`. `buffer_atomic_umin` stays one `OpAtomicUMin`.
    assert_eq!(count(&off, Op::AtomicIAdd), 0);
    assert_eq!(count(&on, Op::AtomicIAdd), 1);
    assert_eq!(refusal_calls(&on), 2);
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
    // The table read and the half-width read both call the single
    // `ptr_check_refused` helper function.
    assert_eq!(count(&off, Op::AtomicIAdd), 0);
    assert_eq!(count(&on, Op::AtomicIAdd), 1);
    assert_eq!(refusal_calls(&on), 2);
    // The default: guarded, not counted. A count is an atomic on one word per
    // refused access, which serialized whole compute passes (`world-rel-69`).
    let uncounted = super::tests_ptr::with_guard(true, false, emit);
    assert_ne!(uncounted, off, "still guarded");
    assert_eq!(count(&uncounted, Op::AtomicIAdd), 0);
    assert_eq!(refusal_calls(&uncounted), 0);
}

/// Multiple guarded memory accesses share one `ptr_check_admits` loop helper
/// and one `ptr_check_refused` counter helper via `OpFunctionCall`.
#[test]
fn multiple_guarded_accesses_share_one_ptr_check_loop() {
    use super::tests_ptr::with_ptr_check;
    use victory_shader::native::{RootParam, RootType};
    let layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let on = with_ptr_check(true, || {
        compute_module_with(
            &[
                0xBE84_0300, // s_mov_b32 s4, s0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
                0xFA00_0000,
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xF408_0302, // s_load_dwordx4 s[12:15], s[4:5], 0x10
                0xFA00_0010,
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xBF81_0000, // s_endpgm
            ],
            4,
            layout,
        )
    });
    // Both `s_load_dwordx4` calls share one `guarded_load_4` helper, which
    // itself calls `ptr_check_admits` and `ptr_check_refused` once each.
    assert_eq!(count(&on, Op::LoopMerge), 1);
    assert_eq!(count(&on, Op::AtomicIAdd), 1);
    assert_eq!(refusal_calls(&on), 1);
    assert!(count(&on, Op::FunctionCall) >= 4);
}

/// A compute shader's 2D `image_store` bitcasts `i32` register words to `u32`
/// before `OpCompositeConstruct %v4uint` so `spirv-val` accepts it.
#[test]
fn an_image_store_compute_shader_validates() {
    use victory_shader::native::{RootParam, RootType};
    let layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let module = compute_module_with(
        &[
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E04_0280, // v_mov_b32 v2, 0
            0x7E06_0280, // v_mov_b32 v3, 0
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xF020_1F08, // image_store v[0:3], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
            0x0002_0004,
            0xBF81_0000, // s_endpgm
        ],
        8,
        layout,
    );
    if let Some(error) = validate(&module) {
        panic!("image_store module failed spirv-val: {error}");
    }
    assert_eq!(count(&module, Op::ImageWrite), 1);
}
