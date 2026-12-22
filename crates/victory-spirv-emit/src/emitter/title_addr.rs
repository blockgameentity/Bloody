//! `VICTORY_TITLE_ADDR=1` (off; keyed): a stamped buffer address with `TITLE_ADDR_TAG` set is a title
//! address, translated through the host's page table (`victory_vulkan::title_pages`) before anything
//! uses it. Untagged addresses pass, so the host chooses per record.
//!
//! ```text
//! a < 2^63                           -> a
//! a &= !TAG; a >= 2^40, or header word 0 -> 0
//! leaf = load(root + 8 * (a >> 28));      0 -> 0
//! page = load(leaf + 8 * (a >> 16 & 0xfff)); 0 -> 0
//! page + (a & 0xffff)
//! ```
//!
//! 0 is what the resolve helpers already answer for no view (loads 0, stores dropped). The guard's reach
//! then runs on the translated device address as before. Needs the guard's header: without the guard the
//! address passes untouched (the host must not tag then).

use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_LEAF_BITS, TITLE_PAGE_BITS, TITLE_PAGES_HEADER_AT, TITLE_SPAN_BITS};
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
    /// The device address of the stamped address `addr` (`addr` itself while the switch is off).
    pub(crate) fn title_address(&mut self, b: &mut Builder, addr: Id) -> Id {
        if !enabled() || self.ptr_check.is_none() {
            return addr;
        }
        let u64_ = b.int(64, false);
        let fn_id = *self.helpers.title_address.get_or_insert_with(|| b.id());
        b.call(u64_, fn_id, &[addr])
    }

    /// Emits `translate_title(u64) -> u64` if anything called it.
    pub(crate) fn emit_title_address_fn(&mut self, b: &mut Builder) {
        let Some(fn_id) = self.helpers.title_address else { return };
        let (bool_, u64_) = (self.types.bool_, b.int(64, false));
        let (function, params) = b.function_with_params_at(fn_id, "translate_title", u64_, &[u64_], self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let addr = params[0];
        let out = self.new_variable(b, u64_);
        b.store(out, addr);
        let tag = b.constant_u64(TITLE_ADDR_TAG);
        let tagged = b.uge(bool_, addr, tag);
        let merge_label = b.reserve_label().label;
        let merge_block = b.at(merge_label);
        let then_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(tagged, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let zero = b.constant_u64(0);
        b.store(out, zero);
        let not_tag = b.constant_u64(!TITLE_ADDR_TAG);
        let title = b.bitwise_and(u64_, addr, not_tag);
        let span = b.constant_u64(1 << TITLE_SPAN_BITS);
        let inside = b.ult(bool_, title, span);
        let header = self.table_address(b, PtrCheck);
        let min = b.constant_u64(MIN_DEVICE_ADDRESS);
        let published = b.uge(bool_, header, min);
        let inside = b.logical_and(bool_, inside, published);
        // Each step is its own diamond: nothing is loaded through a zero.
        let at = b.constant_u64(u64::from(TITLE_PAGES_HEADER_AT));
        let at = b.iadd(u64_, header, at);
        self.title_step(b, inside, |e, b| {
            let root = e.load_u64(b, at);
            let have = e.nonzero(b, root);
            e.title_step(b, have, |e, b| {
                let shift = b.constant_u64(u64::from(TITLE_PAGE_BITS + TITLE_LEAF_BITS));
                let index = b.shift_right_logical(u64_, title, shift);
                let eight = b.constant_u64(8);
                let index = b.imul(u64_, index, eight);
                let at = b.iadd(u64_, root, index);
                let leaf = e.load_u64(b, at);
                let have = e.nonzero(b, leaf);
                e.title_step(b, have, |e, b| {
                    let shift = b.constant_u64(u64::from(TITLE_PAGE_BITS));
                    let page = b.shift_right_logical(u64_, title, shift);
                    let mask = b.constant_u64((1 << TITLE_LEAF_BITS) - 1);
                    let page = b.bitwise_and(u64_, page, mask);
                    let eight = b.constant_u64(8);
                    let page = b.imul(u64_, page, eight);
                    let at = b.iadd(u64_, leaf, page);
                    let entry = e.load_u64(b, at);
                    let have = e.nonzero(b, entry);
                    let low = b.constant_u64((1 << TITLE_PAGE_BITS) - 1);
                    let low = b.bitwise_and(u64_, title, low);
                    let device = b.iadd(u64_, entry, low);
                    let zero = b.constant_u64(0);
                    let device = b.select(u64_, have, device, zero);
                    b.store(out, device);
                });
            });
        });
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(u64_, out);
        b.return_value(result);
        b.end_function(function);
    }

    /// `if cond { body }` with its own merge block; the caller goes on after it.
    fn title_step(&mut self, b: &mut Builder, cond: Id, body: impl FnOnce(&mut Self, &mut Builder)) {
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

    fn nonzero(&mut self, b: &mut Builder, value: Id) -> Id {
        let zero = b.constant_u64(0);
        b.inotequal(self.types.bool_, value, zero)
    }

    fn load_u64(&mut self, b: &mut Builder, address: Id) -> Id {
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, u64_);
        let ptr = b.convert_u_to_ptr(ptr_ty, address);
        b.load_aligned(u64_, ptr, 8)
    }
}
