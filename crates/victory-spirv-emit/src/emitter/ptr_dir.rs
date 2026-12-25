//! `VICTORY_GUARD_DIR` (default on, `=0` = the search over the whole table; keyed): the range search starts from
//! the window the table's bucket directory names ([`victory_shader::guard_dir`]), not from every entry.
//!
//! With a live run's ~600 ranges the whole-table search is ten dependent loads. The bucket's cell answers nine
//! lookups in ten with one load ([`Emitter::guard_cell`]); for the rest the window is one
//! load and then a step or two. The answer is the same for every address: the window holds the last entry with
//! `base <= addr`, the only one that can contain it.

use victory_shader::guard_dir::{BUCKET_BITS, BUCKETS, CELL_WORDS, CELLS_AT, DIR_AT, PAGE_BITS, SEARCH};
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;

pub(crate) fn enabled() -> bool {
    // Unit tests that lay a table out by hand have no directory: they ask for it with `=1`.
    if cfg!(test) {
        return std::env::var_os("VICTORY_GUARD_DIR").is_some_and(|v| v == "1");
    }
    super::switch::default_on("VICTORY_GUARD_DIR")
}

impl Emitter<'_> {
    /// `(first, end)` of the entries that can hold `addr` in the table at `dwords`: the directory's window, or
    /// `(0, used)` with the switch off. The table must hold at least one entry (both callers check `used`).
    pub(super) fn guard_window(&mut self, b: &mut Builder, dwords: Id, addr: Id, used: Id) -> (Id, Id) {
        let u32_ = self.types.u32_;
        if !enabled() {
            return (b.constant_u32(0), used);
        }
        let bucket = self.guard_bucket(b, addr);
        let two = b.constant_u32(2);
        let at = b.shift_left(u32_, bucket, two);
        let dir = b.constant_u32(DIR_AT as u32);
        let at = b.iadd(u32_, at, dir);
        let ptr = self.dword_pointer(b, dwords, at, 0);
        let word = b.load_aligned(u32_, ptr, 4);
        let mask = b.constant_u32(0xffff);
        let sixteen = b.constant_u32(16);
        let first = b.bitwise_and(u32_, word, mask);
        let end = b.shift_right_logical(u32_, word, sixteen);
        (first, end)
    }

    /// `(end, search)` from the cell of `addr`'s bucket: the end of the range that holds `addr` (a `u64`, 0 when the
    /// cell holds none), and whether the answer is not in the cell.
    pub(super) fn guard_cell(&mut self, b: &mut Builder, dwords: Id, addr: Id) -> (Id, Id) {
        let (u32_, bool_, uvec4) = (self.types.u32_, self.types.bool_, self.types.u32_4);
        let u64_ = b.int(64, false);
        let bucket = self.guard_bucket(b, addr);
        let by = b.constant_u32((CELL_WORDS * 4).trailing_zeros());
        let at = b.shift_left(u32_, bucket, by);
        let cells = b.constant_u32(CELLS_AT as u32);
        let at = b.iadd(u32_, at, cells);
        let ptr = self.dword_pointer(b, dwords, at, 0);
        let wide = b.pointer(StorageClass::PhysicalStorageBuffer, uvec4);
        let ptr = b.bitcast(wide, ptr);
        let cell = b.load_aligned(uvec4, ptr, 16);
        let page_bits = b.constant_u32(PAGE_BITS);
        let page = b.shift_right_logical(u64_, addr, page_bits);
        let page = b.uconvert(u32_, page);
        let (zero, mut last) = (b.constant_u32(0), b.constant_u32(0));
        for pair in [2, 0] {
            let first = b.composite_extract(u32_, cell, pair);
            let pages = b.composite_extract(u32_, cell, pair + 1);
            let into = b.isub(u32_, page, first);
            let hit = b.ult(bool_, into, pages);
            let end = b.iadd(u32_, first, pages);
            last = b.select(u32_, hit, end, last);
        }
        let none = b.iequal(bool_, last, zero);
        let mark = b.constant_u32(SEARCH);
        let second = b.composite_extract(u32_, cell, 2);
        let marked = b.iequal(bool_, second, mark);
        let search = b.logical_and(bool_, none, marked);
        let end = b.uconvert(u64_, last);
        (b.shift_left(u64_, end, page_bits), search)
    }

    /// Looks `addr` up in its bucket's cell, stores the end it gives to `end_var` and opens a block that runs only
    /// when the cell cannot answer. The caller emits the search there and closes it with [`Self::end_guard_cell`].
    pub(super) fn begin_guard_cell(&mut self, b: &mut Builder, dwords: Id, addr: Id, end_var: Id) -> Id {
        let (end, search) = self.guard_cell(b, dwords, addr);
        b.store(end_var, end);
        let (search_label, done_label) = (b.reserve_label().label, b.reserve_label().label);
        let (search_block, done_block) = (b.at(search_label), b.at(done_label));
        b.selection_merge(done_block, 0);
        b.branch_conditional(search, search_block, done_block);
        b.label(search_label);
        self.block = search_label;
        done_label
    }

    /// Closes the block [`Self::begin_guard_cell`] opened.
    pub(super) fn end_guard_cell(&mut self, b: &mut Builder, done: Id) {
        let to = b.at(done);
        b.branch(to);
        b.label(done);
        self.block = done;
    }

    /// The bucket of `addr` ([`victory_shader::guard_dir::bucket`]).
    fn guard_bucket(&mut self, b: &mut Builder, addr: Id) -> Id {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let u64_ = b.int(64, false);
        // `min(addr >> BUCKET_BITS, BUCKETS - 1)` without a 64-bit compare: the directory's span is a whole number of
        // 4 GiB, so the high dword says whether the address is past it.
        const HIGH: u64 = (BUCKETS as u64) << BUCKET_BITS >> 32;
        const { assert!(HIGH << 32 == (BUCKETS as u64) << BUCKET_BITS) };
        let by = b.constant_u32(BUCKET_BITS);
        let near = b.shift_right_logical(u64_, addr, by);
        let near = b.uconvert(u32_, near);
        let half = b.constant_u32(32);
        let high = b.shift_right_logical(u64_, addr, half);
        let high = b.uconvert(u32_, high);
        let limit = b.constant_u32(HIGH as u32);
        let past = b.uge(bool_, high, limit);
        let last = b.constant_u32(BUCKETS as u32 - 1);
        b.select(u32_, past, last, near)
    }
}
