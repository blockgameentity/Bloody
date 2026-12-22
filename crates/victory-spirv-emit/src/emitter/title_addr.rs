//! `VICTORY_TITLE_ADDR=1` (off; keyed): a stamped buffer address with `TITLE_ADDR_TAG` set is a title
//! address, translated through the host's page table (`victory_vulkan::title_pages`) before anything
//! uses it. Untagged addresses pass, so the host chooses per record.
//!
//! ```text
//! a < 2^63                  -> a
//! o = a & !TAG; o >= 2^36, or no table -> 0
//! e = load u32(table + 4 * (o >> 16));    0 -> 0
//! (e << 12) + (o & 0xffff)
//! ```
//!
//! The table's address is read from the guard header once, in `main`'s entry block, into a `Private`
//! variable, so a tagged resolve is one dependent load. 0 is what the resolve helpers already answer for no
//! view (loads 0, stores dropped). The guard's reach then runs on the translated device address as before,
//! which is what keeps a stale entry from reaching freed memory. Without the guard the address passes
//! untouched (the host must not tag then).

use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_ENTRY_SHIFT, TITLE_PAGE_BITS, TITLE_PAGES_HEADER_AT, TITLE_SPAN_BITS};
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::memory_guard::MIN_DEVICE_ADDRESS;
use super::ptr_check::PtrCheck;

thread_local! {
    /// Tests: `Some(on)` in place of the environment.
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|c| c.set(on));
}

pub(crate) fn enabled() -> bool {
    FORCE.with(std::cell::Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_TITLE_ADDR").is_some_and(|v| v == "1"))
}

impl Emitter<'_> {
    /// Declares the `Private` variable holding the table's device address, when this module translates.
    pub(crate) fn declare_title_table(&mut self, module: &mut crate::module::Module) {
        if !enabled() || self.ptr_check.is_none() || self.parameters.is_none() {
            return;
        }
        let b = module.builder();
        let u64_ = b.int(64, false);
        let zero = b.constant_u64(0);
        let id = b.variable(u64_, StorageClass::Private, Some(zero));
        module.include_global(id);
        self.title_table = Some(id);
    }

    /// `main`'s entry block: reads the table's address (`+48`) from the guard header once.
    pub(crate) fn init_title_table(&mut self, b: &mut Builder) {
        let Some(var) = self.title_table else { return };
        let (bool_, u64_) = (self.types.bool_, b.int(64, false));
        let header = self.table_address(b, PtrCheck);
        let min = b.constant_u64(MIN_DEVICE_ADDRESS);
        let has = b.uge(bool_, header, min);
        let at = b.constant_u64(u64::from(TITLE_PAGES_HEADER_AT));
        let at = b.iadd(u64_, header, at);
        self.title_step(b, has, |e, b| {
            let table = e.load_word(b, u64_, at, 8);
            b.store(var, table);
        });
    }

    /// The device address of the stamped address `addr` (`addr` itself in a module that does not translate).
    pub(crate) fn title_address(&mut self, b: &mut Builder, addr: Id) -> Id {
        if self.title_table.is_none() {
            return addr;
        }
        let u64_ = b.int(64, false);
        let fn_id = *self.helpers.title_address.get_or_insert_with(|| b.id());
        b.call(u64_, fn_id, &[addr])
    }

    /// Emits `translate_title(u64) -> u64` if anything called it.
    pub(crate) fn emit_title_address_fn(&mut self, b: &mut Builder) {
        let (Some(fn_id), Some(var)) = (self.helpers.title_address, self.title_table) else { return };
        let (bool_, u64_, u32_) = (self.types.bool_, b.int(64, false), self.types.u32_);
        let (function, params) = b.function_with_params_at(fn_id, "translate_title", u64_, &[u64_], self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let addr = params[0];
        let out = self.new_variable(b, u64_);
        b.store(out, addr);
        let tag = b.constant_u64(TITLE_ADDR_TAG);
        let tagged = b.uge(bool_, addr, tag);
        self.title_step(b, tagged, |e, b| {
            let zero = b.constant_u64(0);
            b.store(out, zero);
            let not_tag = b.constant_u64(!TITLE_ADDR_TAG);
            let offset = b.bitwise_and(u64_, addr, not_tag);
            let span = b.constant_u64(1 << TITLE_SPAN_BITS);
            let inside = b.ult(bool_, offset, span);
            let table = b.load(u64_, var);
            let min = b.constant_u64(MIN_DEVICE_ADDRESS);
            let published = b.uge(bool_, table, min);
            let inside = b.logical_and(bool_, inside, published);
            // Its own diamond: nothing is loaded through a zero.
            e.title_step(b, inside, |e, b| {
                let shift = b.constant_u64(u64::from(TITLE_PAGE_BITS));
                let index = b.shift_right_logical(u64_, offset, shift);
                let four = b.constant_u64(4);
                let index = b.imul(u64_, index, four);
                let at = b.iadd(u64_, table, index);
                let entry = e.load_word(b, u32_, at, 4);
                let zero32 = b.constant_u32(0);
                let have = b.inotequal(bool_, entry, zero32);
                let entry = b.uconvert(u64_, entry);
                let up = b.constant_u64(u64::from(TITLE_ENTRY_SHIFT));
                let page = b.shift_left(u64_, entry, up);
                let low = b.constant_u64((1 << TITLE_PAGE_BITS) - 1);
                let low = b.bitwise_and(u64_, offset, low);
                let device = b.iadd(u64_, page, low);
                let zero = b.constant_u64(0);
                let device = b.select(u64_, have, device, zero);
                b.store(out, device);
            });
        });
        let result = b.load(u64_, out);
        b.return_value(result);
        b.end_function(function);
    }

    /// `if cond { body }` with its own merge block; the caller goes on after it.
    pub(super) fn title_step(&mut self, b: &mut Builder, cond: Id, body: impl FnOnce(&mut Self, &mut Builder)) {
        let (then_label, merge_label) = (b.reserve_label().label, b.reserve_label().label);
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(cond, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        body(self, b);
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
    }

    pub(super) fn load_word(&mut self, b: &mut Builder, ty: Id, address: Id, align: u32) -> Id {
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, ty);
        let ptr = b.convert_u_to_ptr(ptr_ty, address);
        b.load_aligned(ty, ptr, align)
    }
}
