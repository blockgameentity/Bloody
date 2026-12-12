//! `VICTORY_PTR_PAGEDIR=1` (off by default): the pointer guard's admission test as one
//! load of a page directory instead of the table scan.
//!
//! The scan (`ptr_check_admits`: header, current table, two hot ranges, then a binary
//! search over up to 256 entries) is ~6 dependent loads per guarded access and a
//! `DontInline` call. The host (`victory_vulkan::ptr_pagedir`) keeps two bits per 64 KiB
//! page of device address space below 2^40 (4 MiB): NONE, FULL or PARTIAL. The module
//! reads the guard header's directory word once per invocation (a `Private` variable,
//! filled in `main`'s entry block), and each access then costs ALU plus **one** load:
//!
//! ```text
//! a = base + offset; lo, hi = its dwords (all tests 32-bit)
//! no directory                             -> scan
//! hi >= 2^8 (a >= 2^40)                    -> COMPLETE ? refuse : scan  (wrapping accesses too)
//! (lo & 0xffff) > 0x10000 - width          -> scan    (straddles two pages)
//! state = dir[(hi << 12) | (lo >> 20)] >> ((lo >> 15) & 30) & 3
//!   FULL -> admit, NONE -> refuse, PARTIAL -> scan
//! ```
//!
//! "scan" is the existing exact test, taken in a branch (rare: edge pages and straddles;
//! `victory_vulkan::ptr_pagedir::tests` measures it on run-shaped imports). So the
//! directory is never looser than the table and never stricter where the table admits.
//! The straddle rule differs from vodka's (`larp-shader` `memory()` translates by the
//! first byte's page and lets the access run on in that host copy, bounded by the raw
//! view): with no view bound on a device address, a straddling access must prove its
//! second page too, and the scan does that.
//!
//! The decision is `victory_vulkan::ptr_pagedir::decide`; `tests_pagedir` runs the
//! emitted SPIR-V on the CPU simulator against it.

use victory_shader::emit::{
    PAGE_FULL, PAGE_NONE, PAGEDIR_COMPLETE, PAGEDIR_FLAGS, PAGEDIR_HEADER_AT, PAGEDIR_PAGE_BITS,
    PAGEDIR_PAGES_PER_WORD, PAGEDIR_PRESENT, PAGEDIR_SPAN_BITS, PAGEDIR_STATE_BITS,
};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use super::ptr_check::PtrCheck;
use crate::module::Module;

/// Whether the switch is on (`VICTORY_PTR_PAGEDIR=1`). Keyed in both shader caches.
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_PTR_PAGEDIR").is_some_and(|v| v == "1")
}

impl<'a> Emitter<'a> {
    /// Declares the `Private` copy of the header's directory word (initialised to 0, so
    /// an access before `main` fills it takes the scan).
    pub(crate) fn declare_pagedir(&mut self, module: &mut Module) {
        // No parameter block: no header can be published, every access is refused by the scan
        // anyway (`table_address` is a constant 0), so no snapshot.
        if self.ptr_check.is_none() || !enabled() || self.sparse_direct() || self.parameters.is_none() {
            return;
        }
        let b = module.builder();
        let u64_ = b.int(64, false);
        let zero = b.constant_u64(0);
        let id = b.variable(u64_, StorageClass::Private, Some(zero));
        module.include_global(id);
        self.pagedir = Some(id);
    }

    /// `main`'s entry block: copies the header's directory word (0 without a header).
    pub(crate) fn init_pagedir(&mut self, b: &mut Builder) {
        let Some(var) = self.pagedir else { return };
        let bool_ = self.types.bool_;
        let zero64 = b.constant_u64(0);
        let table = self.table_address(b, PtrCheck);
        let has = b.inotequal(bool_, table, zero64);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(has, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let header = b.convert_u_to_ptr(ptr, table);
        let at = b.constant_u32(PAGEDIR_HEADER_AT);
        let word = self.word_at(b, header, at);
        b.store(var, word);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
    }

    /// The admission test through the directory; the exact scan (`slow`) only in a
    /// branch, for the cases the directory leaves open.
    pub(crate) fn ptr_pagedir_admits(
        &mut self,
        b: &mut Builder,
        var: Id,
        base: Id,
        offset: Id,
        span: u64,
        slow: impl FnOnce(&mut Self, &mut Builder) -> Id,
    ) -> Id {
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let c64 = |b: &mut Builder, v: u64| b.constant_u64(v);
        let c32 = |b: &mut Builder, v: u32| b.constant_u32(v);

        // 32-bit halves: the address's dwords are separate registers on the GPU, so
        // `lo`/`hi` cost nothing and every test below is one 32-bit op (no 64-bit
        // shifts or compares, which are two or more SASS instructions each).
        let hw = b.load(u64_, var);
        let flags = b.uconvert(u32_, hw);
        let present_bit = c32(b, PAGEDIR_PRESENT as u32);
        let present = b.bitwise_and(u32_, flags, present_bit);
        let zero32 = c32(b, 0);
        let have = b.inotequal(bool_, present, zero32);
        let complete_bit = c32(b, PAGEDIR_COMPLETE as u32);
        let complete = b.bitwise_and(u32_, flags, complete_bit);
        let complete = b.inotequal(bool_, complete, zero32);

        let off64 = b.uconvert(u64_, offset);
        let addr = b.iadd(u64_, base, off64);
        let lo = b.uconvert(u32_, addr);
        let thirty_two = c64(b, 32);
        let hi = b.shift_right_logical(u64_, addr, thirty_two);
        let hi = b.uconvert(u32_, hi);
        // Below 2^40: the high dword below 2^8.
        let cover_top = c32(b, 1 << (PAGEDIR_SPAN_BITS - 32));
        let cover = b.ult(bool_, hi, cover_top);
        // Wholly inside one 64 KiB page: `(a & 0xffff) + span <= 0x10000`. Below 2^40
        // an access of at most 64 KiB cannot wrap, so this is also the finite test.
        let page_mask = c32(b, (1 << PAGEDIR_PAGE_BITS) - 1);
        let in_page_off = b.bitwise_and(u32_, lo, page_mask);
        let in_page = match (1u64 << PAGEDIR_PAGE_BITS).checked_sub(span) {
            Some(room) if span >= 1 => {
                let room = c32(b, room as u32);
                b.ule(bool_, in_page_off, room)
            }
            _ => b.constant_bool(false),
        };

        // The directory decides alone: present, inside the coverage, one page.
        let d = b.logical_and(bool_, have, cover);
        let decides = b.logical_and(bool_, d, in_page);

        // `dir[a >> 20]`, loaded only when the directory decides (a null or absent
        // directory is never dereferenced).
        let word_var = self.new_variable(b, u32_);
        b.store(word_var, zero32);
        let load_label = b.reserve_label().label;
        let loaded_label = b.reserve_label().label;
        let (load_block, loaded_block) = (b.at(load_label), b.at(loaded_label));
        b.selection_merge(loaded_block, 0);
        b.branch_conditional(decides, load_block, loaded_block);
        b.label(load_label);
        self.block = load_label;
        let not_flags = c64(b, !PAGEDIR_FLAGS);
        let dir = b.bitwise_and(u64_, hw, not_flags);
        let word_bits = PAGEDIR_PAGE_BITS + 4;
        let up = c32(b, 32 - word_bits);
        let down = c32(b, word_bits);
        let index_hi = b.shift_left(u32_, hi, up);
        let index_lo = b.shift_right_logical(u32_, lo, down);
        let index = b.bitwise_or(u32_, index_hi, index_lo);
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let words = b.convert_u_to_ptr(ptr_ty, dir);
        let at = self.dword_pointer_at(b, words, index, 0);
        let word = b.load_aligned(u32_, at, 4);
        b.store(word_var, word);
        b.branch(loaded_block);
        b.label(loaded_label);
        self.block = loaded_label;
        let word = b.load(u32_, word_var);

        // The page's two bits: shift `(page & 15) * 2` = `(a >> 15) & 30`.
        let fifteen = c32(b, PAGEDIR_PAGE_BITS - PAGEDIR_STATE_BITS.trailing_zeros());
        let slot = b.shift_right_logical(u32_, lo, fifteen);
        let thirty = c32(b, (PAGEDIR_PAGES_PER_WORD - 1) * PAGEDIR_STATE_BITS);
        let shift = b.bitwise_and(u32_, slot, thirty);
        let state = b.shift_right_logical(u32_, word, shift);
        let three = c32(b, (1 << PAGEDIR_STATE_BITS) - 1);
        let state = b.bitwise_and(u32_, state, three);
        let full = c32(b, PAGE_FULL);
        let none = c32(b, PAGE_NONE);
        let is_full = b.iequal(bool_, state, full);
        let is_none = b.iequal(bool_, state, none);

        let admit = b.logical_and(bool_, decides, is_full);
        let refuse_page = b.logical_and(bool_, decides, is_none);
        let outside = b.logical_not(bool_, cover);
        let refuse_far = b.logical_and(bool_, have, outside);
        let refuse_far = b.logical_and(bool_, refuse_far, complete);
        let refuse = b.logical_or(bool_, refuse_page, refuse_far);
        let settled = b.logical_or(bool_, admit, refuse);
        let scan = b.logical_not(bool_, settled);

        let admitted = self.new_variable(b, bool_);
        b.store(admitted, admit);
        let scan_label = b.reserve_label().label;
        let done_label = b.reserve_label().label;
        let (scan_block, done_block) = (b.at(scan_label), b.at(done_label));
        b.selection_merge(done_block, 0);
        b.branch_conditional(scan, scan_block, done_block);
        b.label(scan_label);
        self.block = scan_label;
        let r = slow(self, b);
        b.store(admitted, r);
        b.branch(done_block);
        b.label(done_label);
        self.block = done_label;
        b.load(bool_, admitted)
    }
}
