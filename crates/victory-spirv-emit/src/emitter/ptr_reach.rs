//! `ptr_check_reach(addr) -> u32`: how many bytes from `addr` stay inside the one
//! guard range that holds it (`VICTORY_VIEW_DIRECT`, [`super::view_direct`]).
//!
//! The per-access guard (`ptr_check_admits`) answers "is `base + offset .. + span`
//! inside one range" at every access. A base that many accesses share (a stamped
//! view's device address, a root parameter) can ask once instead: the range that
//! holds the base ends at `end`, so an access at `base + offset` of `span` bytes is
//! admitted iff `offset + span <= end - base` -- one compare at the access. The ranges
//! are disjoint and touching ones are merged (`victory_vulkan::sanitize::ImportTable`),
//! so an access that starts at the base's range and ends inside it is exactly an
//! access the scan admits; the only accesses the two disagree on reach from the base's
//! range into a *different* one past a gap, which the scan admits and this refuses
//! (two imports are not device-contiguous unless the table merged them).
//!
//! Same table, same snapshot, same header as the scan: the hot pair first, then the
//! search over `min(count, MAX_RANGES)` entries (last `base <= addr`, one containment test). 0 for a null table, an
//! address below 64 KiB or one outside every range; saturated at `u32::MAX`.

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::memory_guard::MIN_DEVICE_ADDRESS;
use super::ptr_check::{COUNT_AT, HEADER_TABLE_AT, HOT0_AT, HOT1_AT, MAX_RANGES, PtrCheck};

/// Bytes of one table entry: `(base, span)`, both `u64`.
const ENTRY_BYTES: u32 = 16;

/// `VICTORY_REACH_SPLIT=1`: see [`Emitter::reach_split`].
pub(crate) fn split_enabled() -> bool {
    std::env::var_os("VICTORY_REACH_SPLIT").is_some_and(|v| v == "1")
}

/// `VICTORY_REACH_FUSE=1`: see [`Emitter::reach_control`].
pub(crate) fn fuse_enabled() -> bool {
    std::env::var_os("VICTORY_REACH_FUSE").is_some_and(|v| v == "1")
}

impl Emitter<'_> {
    /// The call `ptr_check_reach(addr)` (a `u32`), or an inline null check under `VICTORY_SPARSE_DIRECT`.
    pub(crate) fn ptr_check_reach(&mut self, b: &mut Builder, addr: Id) -> Id {
        if self.sparse_direct() {
            let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
            let live = b.uge(self.types.bool_, addr, min_addr);
            let all = b.constant_u32(u32::MAX);
            let zero = b.constant_u32(0);
            return b.select(self.types.u32_, live, all, zero);
        }
        let fn_id = *self.helpers.reach.get_or_insert_with(|| b.id());
        let reach = b.call(self.types.u32_, fn_id, &[addr]);
        if cfg!(test) && std::env::var_os("ARCHDIFF_SIGNED_BOUNDS").is_some() && !super::ptr_flat::enabled() {
            // As the flat guard answers: at most `i32::MAX`.
            let most = b.constant_u32(i32::MAX as u32);
            let long = b.ugt(self.types.bool_, reach, most);
            return b.select(self.types.u32_, long, most, reach);
        }
        reach
    }

    /// The call `ptr_check_root_reach(slot)`: the reach of parameter-block slot `slot`'s value.
    /// Keyed by the slot, not by the loaded value, so `gvn` merges every root access's reach
    /// wherever one dominates the next, even in a program that stores (the block is the host's,
    /// read-only to every dispatch: no admitted range holds it), and `licm` can hoist it.
    pub(crate) fn root_reach(&mut self, b: &mut Builder, slot: u32) -> Id {
        let fn_id = *self.helpers.root_reach.get_or_insert_with(|| b.id());
        let slot = b.constant_u32(slot);
        b.call(self.types.u32_, fn_id, &[slot])
    }

    /// Emits `ptr_check_root_reach(slot) -> u32` if anything called it.
    pub(crate) fn emit_root_reach_fn(&mut self, b: &mut Builder) {
        let Some(fn_id) = self.helpers.root_reach else { return };
        let Some(block) = self.parameters else { return };
        let (u32_, u64_) = (self.types.u32_, b.int(64, false));
        let (function, params) = b.function_with_params_at(fn_id, "ptr_check_root_reach", u32_, &[u32_], self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let at = b.access_chain(ptr_ty, array, &[params[0]]);
        let value = b.load(u64_, at);
        let reach = self.ptr_check_reach(b, value);
        b.return_value(reach);
        b.end_function(function);
    }

    /// Emits `ptr_check_reach_search(current, addr, used) -> u64`: the end of the range holding `addr`
    /// (0 for none) in the table `current` names, over its first `used >= 1` entries.
    pub(crate) fn emit_reach_search_fn(&mut self, b: &mut Builder) {
        let Some(fn_id) = self.helpers.reach_search else { return };
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let (function, params) =
            b.function_with_params_at(fn_id, "ptr_check_reach_search", u64_, &[u64_, u64_, u32_], self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [current, addr, used] = [params[0], params[1], params[2]];
        let array = self.physical_array(b);
        let dwords_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let dwords = b.convert_u_to_ptr(dwords_ptr, current);
        let end_var = self.new_variable(b, u64_);
        let zero64 = b.constant_u64(0);
        b.store(end_var, zero64);
        self.reach_search(b, dwords, addr, end_var, used);
        let end = b.load(u64_, end_var);
        b.return_value(end);
        b.end_function(function);
    }

    /// Emits the body of `ptr_check_reach` if anything called it.
    pub(crate) fn emit_ptr_check_reach_fn(&mut self, b: &mut Builder) {
        let Some(fn_id) = self.helpers.reach else { return };
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let control = self.reach_control();
        let (function, params) = b.function_with_params_at(fn_id, "ptr_check_reach", u32_, &[u64_], control);
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let addr = params[0];
        if let Some(regs) = self.guard_regs.filter(|_| super::ptr_flat::enabled()) {
            let reach = self.flat_reach(b, regs, addr);
            b.return_value(reach);
            b.end_function(function);
            return;
        }
        let zero64 = b.constant_u64(0);
        // The end of the range holding `addr`, 0 while none is found.
        let end_var = self.new_variable(b, u64_);
        b.store(end_var, zero64);
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let min_ok = b.uge(bool_, addr, min_addr);
        if let Some(regs) = self.guard_regs {
            // No outer "is there a table" branch: without one the snapshot is all zeros
            // (`init_guard_regs`), so the hot pairs hold nothing and `used == 0` skips the search.
            let used = b.load(u32_, regs.used);
            // The two widest ranges' `(base, end)` pairs from the entry snapshot.
            let mut fast = zero64;
            for (lo_var, hi_var) in [(regs.h1_base, regs.h1_end), (regs.h0_base, regs.h0_end)] {
                let lo = b.load(u64_, lo_var);
                let hi = b.load(u64_, hi_var);
                let ge = b.uge(bool_, addr, lo);
                let lt = b.ult(bool_, addr, hi);
                let hit = b.logical_and(bool_, ge, lt);
                fast = b.select(u64_, hit, hi, fast);
            }
            b.store(end_var, fast);
            let two = b.constant_u32(2);
            let more = b.ugt(bool_, used, two);
            let missed = b.iequal(bool_, fast, zero64);
            let search = b.logical_and(bool_, missed, more);
            let search = b.logical_and(bool_, search, min_ok);
            let (slow_label, slow_done) = (b.reserve_label().label, b.reserve_label().label);
            let (slow_block, slow_done_block) = (b.at(slow_label), b.at(slow_done));
            b.selection_merge(slow_done_block, 0);
            b.branch_conditional(search, slow_block, slow_done_block);

            b.label(slow_label);
            self.block = slow_label;
            let array = self.physical_array(b);
            let dwords_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
            let current = b.load(u64_, regs.current);
            let dwords = b.convert_u_to_ptr(dwords_ptr, current);
            self.reach_slow(b, current, dwords, addr, end_var, used);
            b.branch(slow_done_block);

            b.label(slow_done);
            self.block = slow_done;
        } else {
            let table = self.table_address(b, PtrCheck);
            let has_table = b.inotequal(bool_, table, zero64);
            let live = b.logical_and(bool_, has_table, min_ok);
            let (then_label, merge_label) = (b.reserve_label().label, b.reserve_label().label);
            let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
            b.selection_merge(merge_block, 0);
            b.branch_conditional(live, then_block, merge_block);

            b.label(then_label);
            self.block = then_label;
            let array = self.physical_array(b);
            let dwords_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
            let header = b.convert_u_to_ptr(dwords_ptr, table);
            let at = b.constant_u32(HEADER_TABLE_AT);
            let current = self.word_at(b, header, at);
            let dwords = b.convert_u_to_ptr(dwords_ptr, current);
            // The two widest ranges' `(base, end)` pairs: an empty `(0, 0)` pair holds nothing.
            let mut fast = zero64;
            for hot in [HOT1_AT, HOT0_AT] {
                let (b_at, e_at) = (b.constant_u32(hot), b.constant_u32(hot + 8));
                let lo = self.word_at(b, dwords, b_at);
                let hi = self.word_at(b, dwords, e_at);
                let ge = b.uge(bool_, addr, lo);
                let lt = b.ult(bool_, addr, hi);
                let hit = b.logical_and(bool_, ge, lt);
                fast = b.select(u64_, hit, hi, fast);
            }
            b.store(end_var, fast);
            let missed = b.iequal(bool_, fast, zero64);
            let (slow_label, slow_done) = (b.reserve_label().label, b.reserve_label().label);
            let (slow_block, slow_done_block) = (b.at(slow_label), b.at(slow_done));
            b.selection_merge(slow_done_block, 0);
            b.branch_conditional(missed, slow_block, slow_done_block);

            b.label(slow_label);
            self.block = slow_label;
            let count_at = b.constant_u32(COUNT_AT);
            let count_ptr = self.dword_pointer(b, dwords, count_at, 0);
            let count = b.load_aligned(u32_, count_ptr, 4);
            let most = b.constant_u32(MAX_RANGES);
            let over = b.ugt(bool_, count, most);
            let used = b.select(u32_, over, most, count);
            // Even the final containment check needs a live entry.
            let zero = b.constant_u32(0);
            let nonempty = b.inotequal(bool_, used, zero);
            let [search, done] = [(); 2].map(|()| b.reserve_label().label);
            let (search_block, done_block) = (b.at(search), b.at(done));
            b.selection_merge(done_block, 0);
            b.branch_conditional(nonempty, search_block, done_block);
            b.label(search);
            self.block = search;
            self.reach_slow(b, current, dwords, addr, end_var, used);
            b.branch(done_block);
            b.label(done);
            self.block = done;
            b.branch(slow_done_block);

            b.label(slow_done);
            self.block = slow_done;
            b.branch(merge_block);

            b.label(merge_label);
            self.block = merge_label;
        }
        let end = b.load(u64_, end_var);
        // `end > addr` whenever a range was found (half-open, `addr < end`).
        let room = b.isub(u64_, end, addr);
        let most = b.constant_u64(u64::from(u32::MAX));
        let over = b.ugt(bool_, room, most);
        let room = b.select(u64_, over, most, room);
        let mut found = b.inotequal(bool_, end, zero64);
        if self.guard_regs.is_some() {
            // The snapshot form has not applied the address floor yet.
            found = b.logical_and(bool_, found, min_ok);
        }
        let room = b.select(u64_, found, room, zero64);
        let room = b.uconvert(u32_, room);
        b.return_value(room);
        b.end_function(function);
    }

    /// The range search for `addr` when the hot pair missed: inline ([`Self::reach_search`]), or under
    /// `VICTORY_REACH_SPLIT` one call of the module's single `ptr_check_reach_search` (the loop is not
    /// copied into every `ptr_check_reach` the driver inlines). `used >= 1`, as `reach_search` needs.
    fn reach_slow(&mut self, b: &mut Builder, current: Id, dwords: Id, addr: Id, end_var: Id, used: Id) {
        // One read of the address's bucket first; the search only when the bucket holds too many ranges.
        let done = super::ptr_dir::enabled().then(|| self.begin_guard_cell(b, dwords, addr, end_var));
        if self.reach_split() {
            let u64_ = b.int(64, false);
            let fn_id = *self.helpers.reach_search.get_or_insert_with(|| b.id());
            let end = b.call(u64_, fn_id, &[current, addr, used]);
            b.store(end_var, end);
        } else {
            self.reach_search(b, dwords, addr, end_var, used);
        }
        if let Some(done) = done {
            self.end_guard_cell(b, done);
        }
    }

    /// `VICTORY_REACH_SPLIT=1` (off, keyed; unset/`0` = the search inline in `ptr_check_reach`): the range
    /// search is the module's one `ptr_check_reach_search`, kept `DontInline` ([`super::inline_auto::pinned_ids`]).
    /// A module the driver inlines whole (`VICTORY_GUARD_INLINE=auto`, up to the cap) otherwise carries a
    /// copy of the ~45-instruction loop in every `ptr_check_reach` (one per resolved view: 124 of them in
    /// `d296ec86`), and the loop only runs when the access misses the two hot ranges. Not for `Inline`
    /// helpers (mesh): a `DontInline` call returned junk to host subgroups 1-3 there ([`Self::helper_control`]).
    pub(crate) fn reach_split(&self) -> bool {
        use victory_spirv::enums::function_control::DONT_INLINE;
        self.helper_control() == DONT_INLINE && split_enabled()
    }

    /// `VICTORY_REACH_FUSE=1` (off, keyed): `ptr_check_reach` is `Inline` inside the (still `DontInline`)
    /// `resolve_table_view*` and `ptr_check_root_reach` helpers, so a resolve in a module the driver does
    /// not inline whole (above the cap: `d296ec86`, `fbbc5d5f`, the skinning kernels) is one call, not a
    /// call that makes another call.
    pub(crate) fn reach_control(&self) -> u32 {
        use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
        let control = self.helper_control();
        // The flat form is a dozen instructions: a call costs more than its body.
        if control == DONT_INLINE && (fuse_enabled() || self.guard_flat()) { INLINE } else { control }
    }

    /// The search for the range that holds `addr`: the last entry with `base <= addr` (the table is sorted by
    /// base and disjoint, so no earlier entry can hold it), then one containment test. Branch-free narrowing,
    /// one 8-byte load per step, `ceil(log2(n))` steps over the `n` entries of the address's window
    /// ([`Self::guard_window`]; the whole table with `VICTORY_GUARD_DIR=0`), and every probe index is `< used`. The first form stopped at the first containing entry and
    /// loaded both `base` and `span` of the probe at each step (two loads and a 64-bit add per step, plus an
    /// potentially divergent early-exit test). Both callers guarantee `used >= 1`.
    fn reach_search(&mut self, b: &mut Builder, dwords: Id, addr: Id, end_var: Id, used: Id) {
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let zero64 = b.constant_u64(0);
        let (one, eight) = (b.constant_u32(1), b.constant_u32(8));
        let shift = b.constant_u32(ENTRY_BYTES.trailing_zeros());
        // The answer lies in `[idx, idx + len)` (`idx + len <= used` always); its first entry stands for "none"
        // until the last test says whether it holds.
        let (first, past) = self.guard_window(b, dwords, addr, used);
        let window = b.isub(u32_, past, first);
        let idx_var = self.new_variable(b, u32_);
        let len_var = self.new_variable(b, u32_);
        b.store(idx_var, first);
        b.store(len_var, window);
        let [header, body, next, done] = [(); 4].map(|()| b.reserve_label().label);
        let (header_block, body_block, next_block, done_block) = (b.at(header), b.at(body), b.at(next), b.at(done));
        b.branch(header_block);

        b.label(header);
        self.block = header;
        let len = b.load(u32_, len_var);
        let go = b.ugt(bool_, len, one);
        b.loop_merge(done_block, next_block, 0);
        b.branch_conditional(go, body_block, done_block);

        b.label(body);
        self.block = body;
        let idx = b.load(u32_, idx_var);
        let half = b.shift_right_logical(u32_, len, one);
        let probe = b.iadd(u32_, idx, half);
        let at = b.shift_left(u32_, probe, shift);
        let base = self.word_at(b, dwords, at);
        let take = b.ule(bool_, base, addr);
        let new_idx = b.select(u32_, take, probe, idx);
        let new_len = b.isub(u32_, len, half);
        b.store(idx_var, new_idx);
        b.store(len_var, new_len);
        b.branch(next_block);

        b.label(next);
        self.block = next;
        b.branch(header_block);

        b.label(done);
        self.block = done;
        let idx = b.load(u32_, idx_var);
        let at = b.shift_left(u32_, idx, shift);
        let base = self.word_at(b, dwords, at);
        let span_at = b.iadd(u32_, at, eight);
        let span = self.word_at(b, dwords, span_at);
        let ceil = b.iadd(u64_, base, span);
        let above = b.uge(bool_, addr, base);
        let below = b.ult(bool_, addr, ceil);
        let inside = b.logical_and(bool_, above, below);
        let end = b.select(u64_, inside, ceil, zero64);
        b.store(end_var, end);
    }
}

#[cfg(test)]
mod tests;
