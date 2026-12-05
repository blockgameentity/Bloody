//! The resource heap's base has a block slot of its own.

use victory_shader::emit::RESOURCE_HEAP_SLOT;
use victory_shader::native::{RootParam, RootType};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::compute_module_with;

/// A compute program that loads a descriptor from the address in `s0`.
fn loads_through_s0(root: RootType, slot: u8) -> Vec<u8> {
    let layout = vec![RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot,
    }];
    compute_module_with(
        &[
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF81_0000, // s_endpgm
        ],
        4,
        layout,
    )
}

fn names_block_slot(module: &[u8], slot: u32) -> bool {
    let instructions = parse(module).expect("it parses");
    instructions
        .iter()
        .any(|i| i.op == Op::Constant as u32 && i.operands.get(2) == Some(&slot))
}

/// The layout gives the heap parameter slot 0, which is also the title's
/// table: reading the block there made `index << 5` an offset from the table
/// instead of from the heap, past the imported window, a GPU fault.
#[test]
fn the_resource_heap_is_read_from_its_own_block_slot() {
    let heap = loads_through_s0(RootType::ResourceHeap, 0);
    assert!(names_block_slot(&heap, RESOURCE_HEAP_SLOT));
    // The unguarded table path reads its own block slot, not the heap's. With
    // the pointer guard on (the default) the table's descriptor load is guarded
    // and references the heap, so this contrast is drawn with the guard off.
    let table = super::tests_ptr::with_ptr_check(false, || loads_through_s0(RootType::Table, 0));
    assert!(!names_block_slot(&table, RESOURCE_HEAP_SLOT));
}
