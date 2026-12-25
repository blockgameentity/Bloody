//! `VICTORY_GUARD_FLAT` (default on, `=0` = the hot ranges, the bucket cell and the search; keyed): the guard's answer
//! for an address is one word of a flat page table ([`victory_shader::guard_flat`]).
//!
//! `reach = max(word - low, 0)` (signed), with `low` the address's offset in its 64 KiB page: no hot ranges to hold in
//! registers and compare with, no cell to decode, no search. The table lies at a fixed offset from the header, so
//! the entry block reads the parameter slot and nothing else. Only the form that keeps the guard's state in
//! `Private` variables has it ([`super::ptr_regs::private_form`]).

use victory_shader::guard_flat::{AT, PAGE_BITS, TOP_HIGH};
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::ptr_check::PtrCheck;
use super::ptr_regs::GuardRegs;

pub(crate) fn enabled() -> bool {
    // Unit tests that lay a table out by hand have no flat one: they ask for it with `=1`.
    if cfg!(test) {
        return std::env::var_os("VICTORY_GUARD_FLAT").is_some_and(|v| v == "1");
    }
    super::switch::default_on("VICTORY_GUARD_FLAT")
}

impl Emitter<'_> {
    /// Whether this module's guard is the flat table.
    pub(crate) fn guard_flat(&self) -> bool {
        self.guard_regs.is_some() && enabled()
    }

    /// `main`'s entry block: the header's address, and the first high dword past the table: 0 without a header, so
    /// that no address passes and nothing is read.
    pub(super) fn init_guard_flat(&mut self, b: &mut Builder, regs: GuardRegs) {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let header = self.table_address(b, PtrCheck);
        let null = b.constant_u64(0);
        let has = b.inotequal(bool_, header, null);
        let (top, none) = (b.constant_u32(TOP_HIGH), b.constant_u32(0));
        let top = b.select(u32_, has, top, none);
        b.store(regs.header, header);
        b.store(regs.used, top);
    }

    /// How many bytes from `addr` (a `u64`) stay inside the one range that holds it, saturated; 0 for none.
    pub(super) fn flat_reach(&mut self, b: &mut Builder, regs: GuardRegs, addr: Id) -> Id {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let u64_ = b.int(64, false);
        let zero = b.constant_u32(0);
        let word_var = self.new_variable(b, u32_);
        b.store(word_var, zero);
        let half = b.constant_u32(32);
        let high = b.shift_right_logical(u64_, addr, half);
        let high = b.uconvert(u32_, high);
        let top = b.load(u32_, regs.used);
        let near = b.ult(bool_, high, top);
        let [read, done] = [(); 2].map(|()| b.reserve_label().label);
        let (read_block, done_block) = (b.at(read), b.at(done));
        b.selection_merge(done_block, 0);
        b.branch_conditional(near, read_block, done_block);

        b.label(read);
        self.block = read;
        let by = b.constant_u32(PAGE_BITS);
        let page = b.shift_right_logical(u64_, addr, by);
        let page = b.uconvert(u32_, page);
        let two = b.constant_u32(2);
        let at = b.shift_left(u32_, page, two);
        let at = b.uconvert(u64_, at);
        let header = b.load(u64_, regs.header);
        let table = b.constant_u64(AT as u64);
        let table = b.iadd(u64_, header, table);
        let at = b.iadd(u64_, table, at);
        let ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
        let ptr = b.convert_u_to_ptr(ptr, at);
        let word = b.load_aligned(u32_, ptr, 4);
        b.store(word_var, word);
        b.branch(done_block);

        b.label(done);
        self.block = done;
        let word = b.load(u32_, word_var);
        let low = b.uconvert(u32_, addr);
        let mask = b.constant_u32((1 << PAGE_BITS) - 1);
        let low = b.bitwise_and(u32_, low, mask);
        // Signed, word at most `i32::MAX`: the unsigned saturating form becomes eight 64-bit instructions.
        let left = b.isub(u32_, word, low);
        let inside = b.sgt(bool_, left, zero);
        b.select(u32_, inside, left, zero)
    }

    /// Whether `span` bytes at `base + offset` lie in one range.
    pub(super) fn flat_admits(&mut self, b: &mut Builder, base: Id, offset: Id, span: u64) -> Id {
        let u64_ = b.int(64, false);
        let offset = b.uconvert(u64_, offset);
        let addr = b.iadd(u64_, base, offset);
        let reach = self.ptr_check_reach(b, addr);
        let span = b.constant_u32(u32::try_from(span).expect("an access spans a few registers"));
        b.uge(self.types.bool_, reach, span)
    }
}
