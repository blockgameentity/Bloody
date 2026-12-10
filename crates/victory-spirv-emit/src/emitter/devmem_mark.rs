//! `VICTORY_DEVMEM_BITMAP=1`: a guarded store or atomic marks its 64 KiB
//! granule in a GPU-side bitmap (the census half of `VICTORY_DEVMEM`, design
//! `docs/design/devmem.md` 3.1). The contract lives in `victory_devmem::bitmap`:
//! the header's `u64` at [`HEADER_BITMAP_AT`] is the bitmap's device address
//! (0 = no bitmap: the mark is skipped), bit `(addr >> 16) & (BITS - 1)` is
//! set with one relaxed `OpAtomicOr`. Off by default; the variable is keyed in
//! all three shader caches (a module translated with it carries the marks).
//!
//! If the guard leaves the hot path (branches `sparsewin`, `descheap`), the
//! mark moves to whatever replaces it: call [`Emitter::devmem_mark`] at the
//! store/atomic site with the final device address.

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use super::ptr_check::PtrCheck;

/// Byte offset in the table header of the bitmap's device address (`u64`).
pub use victory_devmem::bitmap::HEADER_BITMAP_AT;
/// log2 of the bitmap's bits (a power of two; `victory_devmem::bitmap::BITS_LOG2`).
use victory_devmem::bitmap::BITS_LOG2;
use victory_devmem::bitmap::GRANULE_SHIFT;
const DEVICE: u32 = 1;
const RELAXED: u32 = 0;

pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_DEVMEM_BITMAP").is_some_and(|v| v == "1")
}

impl<'a> Emitter<'a> {
    /// Marks the granule of `base_u64 + offset`. Straight-line apart from one
    /// selection on "the host published a bitmap". No-op unless [`enabled`].
    pub(crate) fn devmem_mark(&mut self, b: &mut Builder, base_u64: Id, offset: Id) {
        if !enabled() || self.ptr_check.is_none() {
            return;
        }
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let table = self.table_address(b, PtrCheck);
        let array = self.physical_array(b);
        let dwords_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let header = b.convert_u_to_ptr(dwords_ptr, table);
        let at = b.constant_u32(HEADER_BITMAP_AT);
        let bitmap = self.word_at(b, header, at);
        let null = b.constant_u64(0);
        let have = b.inotequal(bool_, bitmap, null);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(have, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let wide = b.uconvert(u64_, offset);
        let addr = b.iadd(u64_, base_u64, wide);
        let shift = b.constant_u32(GRANULE_SHIFT);
        let granule = b.shift_right_logical(u64_, addr, shift);
        let low = b.uconvert(u32_, granule);
        let mask = b.constant_u32((1 << BITS_LOG2) - 1);
        let idx = b.bitwise_and(u32_, low, mask);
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
        b.atomic_or(u32_, ptr, scope, relaxed, bit);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
    }
}
