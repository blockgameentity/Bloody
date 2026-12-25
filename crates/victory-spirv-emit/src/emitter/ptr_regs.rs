//! The pointer guard's table state, read once per invocation instead of once
//! per access.
//!
//! The old `ptr_check_admits` helper re-read, on **every** guarded access, the
//! parameter block's slot 62, the header's table pointer and the two hot
//! ranges' four words: seven dependent device loads before the first compare.
//! A table is immutable once visible (`victory_vulkan::sanitize_publish`), so
//! one snapshot taken in `main`'s entry block is as good as the per-access
//! read. It lives in seven `Private` variables; the helpers read them (ALU
//! after the driver's mem2reg), compare the access against the two widest
//! ranges, and call the binary-search function only when both miss.
//!
//! A refused access also stores `1` to the header's flag word
//! ([`FLAG_AT`], a plain store: every writer writes the same value, so unlike
//! the atomic tally it does not serialise billions of refusals).
//! `VICTORY_PTR_FORM=snap` enables it (default: per-access reads).

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use super::ptr_check::{COUNT_AT, HEADER_TABLE_AT, HOT0_AT, HOT1_AT, MAX_RANGES, PtrCheck};
use crate::module::Module;

/// Where the header's "a refusal happened" flag is, one `u32`.
pub(crate) const FLAG_AT: u32 = 12;

/// The snapshot form is opt-in (`VICTORY_PTR_FORM=snap`): measured on TL_PS
/// `e67f10d56c96acf3` it was not cheaper than the per-access reads (driver
/// 1088 ms vs 1065 ms, guard off 856 ms), so the per-access form stays default.
pub(crate) fn private_form() -> bool {
    // `VICTORY_GUARD_TABLE_REGS` (default on, `=0` = per-access reads; keyed): the table pointer,
    // count and hot ranges read once at entry.
    let setting = std::env::var_os("VICTORY_GUARD_TABLE_REGS");
    let regs = setting.as_ref().is_none_or(|v| v != "0");
    // Unit tests keep the per-access form unless one asks for the snapshot
    // (`forced`) or sets the switch: a `Private` store is an external effect to
    // the optimiser, which would stop it pruning the register variables the
    // simulators read.
    #[cfg(test)]
    {
        // Tests keep the per-access form unless the switch is set to 1 explicitly.
        return tests::FORCED.with(std::cell::Cell::get).unwrap_or(setting.is_some_and(|v| v == "1"));
    }
    #[cfg(not(test))]
    {
        regs || std::env::var_os("VICTORY_PTR_FORM").is_some_and(|v| v == "snap" || v == "hot")
    }
}

/// The `Private` variables holding the snapshot. The flat table ([`super::ptr_flat`]) uses `header` and `used`, and the last two for
/// the sparse window: its first high dword and how many it has.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GuardRegs {
    pub header: Id,
    pub current: Id,
    pub h0_base: Id,
    pub h0_end: Id,
    pub h1_base: Id,
    pub h1_end: Id,
    pub used: Id,
    pub window: Id,
    pub window_highs: Id,
}

impl<'a> Emitter<'a> {
    /// Declares the seven `Private` variables (guard on, private form, non-sparse).
    pub(crate) fn declare_guard_regs(&mut self, module: &mut Module) {
        if self.ptr_check.is_none() || self.sparse_direct() || !private_form() {
            return;
        }
        let u64_ = module.builder().int(64, false);
        let u32_ = module.u32_ty;
        let mut g = |ty| module.global(ty, StorageClass::Private).id;
        let used = g(u32_);
        let flat = super::ptr_flat::enabled();
        let [window, window_highs] = [(); 2].map(|()| if flat { g(u32_) } else { used });
        self.guard_regs = Some(GuardRegs {
            header: g(u64_),
            current: g(u64_),
            h0_base: g(u64_),
            h0_end: g(u64_),
            h1_base: g(u64_),
            h1_end: g(u64_),
            used,
            window,
            window_highs,
        });
    }

    /// `main`'s entry block: zero the snapshot, then fill it when the host has
    /// published a table. A zero snapshot admits nothing (`end > addr >= 0`
    /// can never be `<= 0`, and `used == 0` skips the search).
    pub(crate) fn init_guard_regs(&mut self, b: &mut Builder) {
        let Some(regs) = self.guard_regs else { return };
        let bool_ = self.types.bool_;
        if self.guard_flat() {
            return self.init_guard_flat(b, regs);
        }
        let zero64 = b.constant_u64(0);
        let zero32 = b.constant_u32(0);
        let table = self.table_address(b, PtrCheck);
        for v in [regs.current, regs.h0_base, regs.h0_end, regs.h1_base, regs.h1_end] {
            b.store(v, zero64);
        }
        b.store(regs.used, zero32);
        b.store(regs.header, table);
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
        let at = b.constant_u32(HEADER_TABLE_AT);
        let current = self.word_at(b, header, at);
        let dwords = b.convert_u_to_ptr(ptr, current);
        for (off, var) in [
            (HOT0_AT, regs.h0_base),
            (HOT0_AT + 8, regs.h0_end),
            (HOT1_AT, regs.h1_base),
            (HOT1_AT + 8, regs.h1_end),
        ] {
            let at = b.constant_u32(off);
            let w = self.word_at(b, dwords, at);
            b.store(var, w);
        }
        b.store(regs.current, current);
        let count_at = b.constant_u32(COUNT_AT);
        let count_ptr = self.dword_pointer(b, dwords, count_at, 0);
        let count = b.load_aligned(self.types.u32_, count_ptr, 4);
        let most = b.constant_u32(MAX_RANGES);
        let over = b.ugt(bool_, count, most);
        let used = b.select(self.types.u32_, over, most, count);
        b.store(regs.used, used);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
    }

    /// The admission test from the snapshot: ALU against the two hot ranges,
    /// and the search function (one call, taken only when both miss).
    pub(crate) fn ptr_check_admits_regs(
        &mut self,
        b: &mut Builder,
        regs: GuardRegs,
        base: Id,
        offset: Id,
        span: u64,
    ) -> Id {
        if self.guard_flat() {
            return self.flat_admits(b, base, offset, span);
        }
        let bool_ = self.types.bool_;
        let u64_ = b.int(64, false);
        let width = b.constant_u64(span);
        let off64 = b.uconvert(u64_, offset);
        let addr = b.iadd(u64_, base, off64);
        let end = b.iadd(u64_, addr, width);
        let finite = b.ugt(bool_, end, addr);
        let mut hits = [None; 2];
        for (slot, (lo, hi)) in [(regs.h0_base, regs.h0_end), (regs.h1_base, regs.h1_end)]
            .into_iter()
            .enumerate()
        {
            let lo = b.load(u64_, lo);
            let hi = b.load(u64_, hi);
            let ge = b.uge(bool_, addr, lo);
            let le = b.ule(bool_, end, hi);
            hits[slot] = Some(b.logical_and(bool_, ge, le));
        }
        let fast = b.logical_or(bool_, hits[0].unwrap(), hits[1].unwrap());
        let fast = b.logical_and(bool_, fast, finite);
        let used = b.load(self.types.u32_, regs.used);
        let two = b.constant_u32(2);
        let more = b.ugt(bool_, used, two);
        let miss = b.logical_not(bool_, fast);
        let live = b.logical_and(bool_, finite, more);
        let search = b.logical_and(bool_, miss, live);
        let search = if std::env::var("VICTORY_PTR_FORM").is_ok_and(|v| v == "hot") {
            b.constant_bool(false)
        } else {
            search
        };
        let admitted = self.new_variable(b, bool_);
        b.store(admitted, fast);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(search, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let fn_id = *self.helpers.search.get_or_insert_with(|| b.id());
        let current = b.load(u64_, regs.current);
        let r = b.call(bool_, fn_id, &[current, addr, end, used]);
        b.store(admitted, r);
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
        b.load(bool_, admitted)
    }

    /// The refusal flag: `if header != 0 { header[+12] = 1 }`, a plain store.
    pub(crate) fn mark_refused(&mut self, b: &mut Builder, live: Id) {
        let Some(regs) = self.guard_regs else { return };
        let bool_ = self.types.bool_;
        let u64_ = b.int(64, false);
        let table = b.load(u64_, regs.header);
        let zero = b.constant_u64(0);
        let has = b.inotequal(bool_, table, zero);
        let has = b.logical_and(bool_, has, live);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(has, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let dwords = b.convert_u_to_ptr(ptr, table);
        let at = b.constant_u32(FLAG_AT);
        let p = self.dword_pointer(b, dwords, at, 0);
        let one = b.constant_u32(1);
        b.store_aligned(p, one, 4);
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
    }

    /// `ptr_check_search(current, addr, end, used) -> bool`: the binary search
    /// over the table's first `used` entries, or the address's window of them ([`Self::guard_window`]).
    pub(crate) fn emit_ptr_check_search_fn(&mut self, b: &mut Builder, fn_id: Id, entry_arr: Id) {
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "ptr_check_search",
            bool_,
            &[u64_, u64_, u64_, u32_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [current, addr, end, used] = [params[0], params[1], params[2], params[3]];
        let ptr = b.pointer(StorageClass::PhysicalStorageBuffer, entry_arr);
        let entries = b.convert_u_to_ptr(ptr, current);
        let field_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u64_);
        let admitted = self.new_variable(b, bool_);
        let lo_var = self.new_variable(b, u32_);
        let hi_var = self.new_variable(b, u32_);
        let no = b.constant_bool(false);
        let zero = b.constant_u32(0);
        let one = b.constant_u32(1);
        b.store(admitted, no);
        let array = self.physical_array(b);
        let dwords_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let dwords = b.convert_u_to_ptr(dwords_ptr, current);
        b.store(lo_var, zero);
        b.store(hi_var, zero);
        // One read of the address's bucket first: the loop below runs only when that cannot answer.
        let cell = super::ptr_dir::enabled().then(|| {
            let cell_end = self.new_variable(b, u64_);
            let done = self.begin_guard_cell(b, dwords, addr, cell_end);
            (cell_end, done)
        });
        let (first, past) = self.guard_window(b, dwords, addr, used);
        b.store(lo_var, first);
        b.store(hi_var, past);
        if let Some((cell_end, done)) = cell {
            self.end_guard_cell(b, done);
            let cell_end = b.load(u64_, cell_end);
            let inside = b.ule(bool_, end, cell_end);
            b.store(admitted, inside);
        }
        let header = b.reserve_label().label;
        let body = b.reserve_label().label;
        let next = b.reserve_label().label;
        let done = b.reserve_label().label;
        let (header_b, body_b, next_b, done_b) = (b.at(header), b.at(body), b.at(next), b.at(done));
        b.branch(header_b);

        b.label(header);
        self.block = header;
        let lo = b.load(u32_, lo_var);
        let hi = b.load(u32_, hi_var);
        let more = b.ult(bool_, lo, hi);
        let found = b.load(bool_, admitted);
        let searching = b.logical_not(bool_, found);
        let go = b.logical_and(bool_, more, searching);
        b.loop_merge(done_b, next_b, 0);
        b.branch_conditional(go, body_b, done_b);

        b.label(body);
        self.block = body;
        let sum = b.iadd(u32_, lo, hi);
        let mid = b.shift_right_logical(u32_, sum, one);
        let base_ptr = b.access_chain(field_ptr, entries, &[mid, zero]);
        let entry = b.load_aligned(u64_, base_ptr, 8);
        let less = b.ult(bool_, addr, entry);
        let span_ptr = b.access_chain(field_ptr, entries, &[mid, one]);
        let span = b.load_aligned(u64_, span_ptr, 8);
        let ceil = b.iadd(u64_, entry, span);
        let inside = b.ule(bool_, end, ceil);
        let mid1 = b.iadd(u32_, mid, one);
        // addr < entry: go left (hi = mid); else go right (lo = mid + 1) and
        // the access is admitted when it ends within this entry.
        let new_hi = b.select(u32_, less, mid, hi);
        let new_lo = b.select(u32_, less, lo, mid1);
        let not_less = b.logical_not(bool_, less);
        let admit = b.logical_and(bool_, not_less, inside);
        b.store(hi_var, new_hi);
        b.store(lo_var, new_lo);
        b.store(admitted, admit);
        b.branch(next_b);

        b.label(next);
        self.block = next;
        b.branch(header_b);

        b.label(done);
        self.block = done;
        let result = b.load(bool_, admitted);
        b.return_value(result);
        b.end_function(function);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    thread_local! {
        pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    /// Runs `body` with the snapshot form on.
    pub(crate) fn forced<T>(body: impl FnOnce() -> T) -> T {
        let before = FORCED.with(|s| s.replace(Some(true)));
        let out = body();
        FORCED.with(|s| s.set(before));
        out
    }

    /// Runs `body` with the per-access form, whatever the environment says: a test of
    /// the module's shape (op counts, helper bodies) that is not about the snapshot.
    pub(crate) fn unforced<T>(body: impl FnOnce() -> T) -> T {
        let before = FORCED.with(|s| s.replace(Some(false)));
        let out = body();
        FORCED.with(|s| s.set(before));
        out
    }
}
