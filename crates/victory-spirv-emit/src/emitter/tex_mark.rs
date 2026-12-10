//! `VICTORY_TEX_FEEDBACK=1`: a sampled Set 1 slot marks itself in a GPU-side bitmap, so the host knows
//! which textures were really sampled (least-recently-SAMPLED eviction, `victory-gpu` `target::feedback`).
//! Same plumbing as `devmem_mark`: the bitmap's address is read from the pointer-guard header
//! ([`HEADER_SAMPLED_AT`]; 0 = none, the mark is skipped), so no parameter slot and no layout change.
//! To keep a hot texture from serializing every lane on one word (the `VICTORY_PTR_COUNT` lesson) the bit is
//! tested with a relaxed `OpAtomicLoad` first and only set with `OpAtomicOr` when clear. Off by default;
//! keyed in the three shader caches.

use victory_shader::emit::{HEADER_SAMPLED_AT, SAMPLED_MARK_BITS};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use super::ptr_check::PtrCheck;

const DEVICE: u32 = 1;
const RELAXED: u32 = 0;

pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_TEX_FEEDBACK").is_some_and(|v| v == "1")
}

impl<'a> Emitter<'a> {
    /// Marks Set 1 slot `index` (an `i32`, 0 = the stand-in, never marked) when `valid` holds.
    /// No-op unless [`enabled`] and the guard (which owns the header) is on.
    pub(crate) fn tex_mark(&mut self, b: &mut Builder, index: Id, valid: Id) {
        if !enabled() || self.ptr_check.is_none() {
            return;
        }
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        let zero_i = b.constant_i32(0);
        let nonzero = b.inotequal(bool_, index, zero_i);
        let wanted = b.logical_and(bool_, nonzero, valid);
        let table = self.table_address(b, PtrCheck);
        let array = self.physical_array(b);
        let dwords_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let header = b.convert_u_to_ptr(dwords_ptr, table);
        let at = b.constant_u32(HEADER_SAMPLED_AT);
        let bitmap = self.word_at(b, header, at);
        let null = b.constant_u64(0);
        let have = b.inotequal(bool_, bitmap, null);
        let go = b.logical_and(bool_, have, wanted);

        let then_label = b.reserve_label().label;
        let test_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, test_block, merge_block) = (b.at(then_label), b.at(test_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(go, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let slot = b.bitcast(u32_, index);
        let mask = b.constant_u32(SAMPLED_MARK_BITS - 1);
        let idx = b.bitwise_and(u32_, slot, mask);
        let five = b.constant_u32(5);
        let word = b.shift_right_logical(u32_, idx, five);
        let two = b.constant_u32(2);
        let byte = b.shift_left(u32_, word, two);
        let lane_mask = b.constant_u32(31);
        let lane = b.bitwise_and(u32_, idx, lane_mask);
        let one = b.constant_u32(1);
        let bit = b.shift_left(u32_, one, lane);
        let words = b.convert_u_to_ptr(dwords_ptr, bitmap);
        let ptr = self.dword_pointer(b, words, byte, 0);
        let scope = b.constant_u32(DEVICE).0;
        let relaxed = b.constant_u32(RELAXED).0;
        let old = b.atomic_load(u32_, ptr, scope, relaxed);
        let seen = b.bitwise_and(u32_, old, bit);
        let zero_u = b.constant_u32(0);
        let clear = b.iequal(bool_, seen, zero_u);
        b.selection_merge(test_block, 0);
        // A second diamond: set the bit only when the load shows it clear.
        let set_label = b.reserve_label().label;
        let set_block = b.at(set_label);
        b.branch_conditional(clear, set_block, test_block);
        b.label(set_label);
        self.block = set_label;
        b.atomic_or(u32_, ptr, scope, relaxed, bit);
        b.branch(test_block);
        b.label(test_label);
        self.block = test_label;
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
    }
}
