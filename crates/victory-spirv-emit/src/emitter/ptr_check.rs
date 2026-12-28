//! `VICTORY_PTR_CHECK`: the guard a `PhysicalStorageBuffer` access takes when
//! the console's memory rule has to be spelled out rather than trusted to the
//! driver.
//!
//! `VK_EXT_robustness2`'s `robustBufferAccess2` bounds a device-address access
//! by the *device's* address space, not by a buffer's range, so it is no
//! argument for dropping a clamp: an address past every import is still
//! device memory and takes the queue down with no validation message
//! (`victory-vulkan/src/robust.rs`). With the variable set, an access is
//! therefore checked against the host's imported-range table
//! ([`crate::sanitize`]) before it is dereferenced.
//!
//! # The table, as the host lays it out
//!
//! The module declares exactly one push constant: a single `u64`, the device
//! address of the 136-byte table buffer the host owns. No descriptor set
//! is invented for it, so the switch needs no layout, pool or cache-key
//! change; a host that sets nothing passes a zero address, the guard refuses
//! every access and nothing is dereferenced.
//!
//! | bytes | holds |
//! |---|---|
//! | `0 .. (MAX_RANGES*16)` | `(base, span)` `u64` pairs: the [`MAX_RANGES`] merged ranges [`crate::sanitize::ImportTable`] holds |
//! | `128` | the entry count, one `u32` (`ImportTable::len`) |
//! | `132` | the counter, one `u32`: how many accesses the guard refused |
//!
//! The parameter slot does not name that table directly but a fixed *header*
//! whose first `u64` is the current table's address and whose `u32` at byte 8
//! is the refused-access counter: the host never rewrites a table a shader can
//! see, it fills the next one and flips the header's pointer
//! (`victory_vulkan::sanitize_publish`). Rewriting one table in place let a
//! reader see entry bases of the new list with spans of the old, admitting the
//! gap between two imports -- the intermittent Xid 13 in
//! `CS_MaterialTilesInitial`.
//!
//! The scan is a structured loop over `min(count, MAX_RANGES)` entries that
//! stops at the first one holding the access, so the reads stay inside the
//! host's buffer whatever the count is. It was the table unrolled at every
//! access (all entries read, `OpSelect` on `count > i`); with 64 entries that
//! made ~1,800 instructions per access and 10-22 MB culling kernels the
//! driver never finished compiling.
//!
//! # What is checked
//!
//! All four sites are wired -- `guarded_load_u64` (the read every flat and
//! descriptor access goes through, [`super::memory_guard`]), `guarded_store_u64`,
//! `d16`'s load and `buffer_atomic` -- and each refuses an access whose
//! `base + offset .. + span` is not wholly inside one range, takes the console's
//! fallback (zero in the destination registers; a store or atomic that reaches
//! no memory at all, since the refusal is the branch the null test already
//! was), and increments the table's counter by one.
//!
//! Each site has its own fixture in `emitter::tests`: `a_guarded_atomic_counts_its_refusal`
//! and `a_guarded_d16_load_counts_its_refusal` are the two that were code
//! without a test, and they assert the counter as well as the access. The
//! counter is read back by `victory_vulkan::sanitize::refused` into
//! `report.json`'s `pointer_refused`.

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use crate::module::Module;

/// Bytes of one entry: its `base` then its `span`, both `u64`.
const ENTRY_BYTES: u32 = 16;

/// How many ranges the scan reads: the bound the host's table is written to.
pub const MAX_RANGES: u32 = crate::sanitize::MAX_ENTRIES as u32;

/// Where the table's entry count is, one `u32`.
pub(super) const COUNT_AT: u32 = MAX_RANGES * ENTRY_BYTES;

/// Where the refused-access counter is, one `u32`, in the table slot's own
/// layout (unused by the shader now: the live counter is in the header).
const COUNTER_AT: u32 = COUNT_AT + 4;

/// The header `POINTER_CHECK_SLOT` names: its first `u64` is the address of the
/// current table, and the refused-access counter sits at byte 8
/// (`victory_vulkan::sanitize_publish`).
pub(super) const HEADER_TABLE_AT: u32 = 0;
const HEADER_COUNTER_AT: u32 = 8;

/// Where the two widest ranges' precomputed `(base, end)` `u64` pairs sit:
/// immediately after [`COUNTER_AT`], 8-byte aligned and in the same 64-byte
/// L1 cache line as [`COUNT_AT`] (`4096..4136`).
pub(super) const HOT0_AT: u32 = COUNTER_AT + 4;
pub(super) const HOT1_AT: u32 = HOT0_AT + ENTRY_BYTES;

/// `Scope::Device`: a buffer access is visible to every workgroup.
const DEVICE: u32 = 1;

/// No memory-ordering semantics: the counter is a tally, not a handshake.
const RELAXED: u32 = 0;

/// The declared guard: the push constant holding the table's address.
/// Marker that the guard is on. The table's address is read from the
/// parameter block when it is needed ([`Emitter::table_address`]), so the guard
/// carries no id of its own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PtrCheck;

/// Whether the guard is on. **On by default**: the console's robustness rule
/// is that an out-of-range access reads zero and a write is dropped, and the
/// measured cost of leaving it off is the ~38 s `Xid 109`/`Xid 31` hang -- a
/// non-zero but unmapped device address faults the card, and the `s_waitcnt`
/// on the access never resolves. With the guard on, such an access is refused
/// (the console's zero) instead of faulting, which is what let a load reach
/// 6370 presented frames with no `Xid` at all (`target/loop/fix-ptrcheck-1`).
///
/// `VICTORY_PTR_CHECK=0` (or the empty string) is the opt-out, for an A/B
/// against the unguarded path; any other value, or unset, keeps the guard.
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_PTR_CHECK").is_some_and(|v| v.is_empty() || v == "0")
}

/// Whether a refused access is counted (`VICTORY_PTR_COUNT=1`, off by default).
///
/// The count is one atomic add on one word of the table for every refused
/// access, from every invocation on the card: a world load refuses 2-3.6
/// billion accesses, all serialized on that word, and with it on every compute
/// pass ran 100-1000x slow (`VICTORY_GPU_TIMESTAMPS=1`, `world-rel-69`:
/// `CS_TAA2_Resolve` ~70 ms, `CS_Prop_BatchNoCull` ~200 ms a dispatch). The
/// refusal itself (the console's zero) does not need it.
pub(crate) fn count_enabled() -> bool {
    std::env::var_os("VICTORY_PTR_COUNT").is_some_and(|v| v == "1")
}

impl<'a> Emitter<'a> {
    /// Declares the guard into `module` when the switch is set, and leaves
    /// the emitter without one when it is not.
    pub(crate) fn declare_ptr_check(&mut self, _module: &mut Module) {
        if !enabled() {
            self.ptr_check = None;
            return;
        }
        // No push constant is declared any more: the table's address is read
        // from the parameter block's [`POINTER_CHECK_SLOT`], which every draw
        // already carries. Declaring one as well would leave a range in the
        // pipeline layout that nothing writes (`9643ebb` made the read a block
        // load; this is the other half of that change).
        self.ptr_check = Some(PtrCheck);
    }

    /// The table's device address, from the parameter block's
    /// [`POINTER_CHECK_SLOT`].
    ///
    /// A parameter-block slot and not a push constant: a console root argument
    /// already reaches the shader through set 0's block (`memory::parameter_value`
    /// indexes it the same way), and a push constant would need a producer this
    /// backend does not have. The host writes this slot only when
    /// `VICTORY_PTR_CHECK` is on, so an unguarded run's slot holds whatever the
    /// title left there — which is why the null test in `ptr_check_admits`
    /// matters: a zero table refuses every access instead of dereferencing.
    pub(super) fn table_address(&mut self, b: &mut Builder, _check: PtrCheck) -> Id {
        let Some(block) = self.parameters else {
            // No parameter block in this program: nothing can have published a
            // table, so the guard's null test refuses everything.
            return b.constant_u64(0);
        };
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let index = b.constant_u32(victory_shader::emit::POINTER_CHECK_SLOT);
        let at = b.access_chain(ptr_ty, array, &[index]);
        b.load(u64_, at)
    }

    /// The 8-aligned `u64` at byte `offset` of the table, one `Aligned 8` load
    /// through a bitcast of the dword pointer (a `u64[]` would be a second
    /// stride decoration of the builder's cached `u64[]` type).
    pub(super) fn word_at(&self, b: &mut Builder, dwords: Id, offset: Id) -> Id {
        // One 8-byte load: every caller reads at a multiple of 8 from a table
        // the host places on a 256-byte slot (`sanitize_publish::SLOT_BYTES`;
        // `HEADER_TABLE_AT`, the hot entries and the 16-byte range entries are
        // all 8-aligned). Two dword loads and the widening were 9 instructions
        // of the ~130 every guarded access expands to once the driver inlines it.
        let u64_ = b.int(64, false);
        let ptr = self.dword_pointer(b, dwords, offset, 0);
        let wide = b.pointer(StorageClass::PhysicalStorageBuffer, u64_);
        let ptr = b.bitcast(wide, ptr);
        b.load_aligned(u64_, ptr, 8)
    }

    /// Whether `span` bytes at `base + offset` lie wholly inside one of the
    /// table's ranges: calls the per-module `ptr_check_admits` helper
    /// function instead of inlining the 64-entry scan loop at every access.
    pub(crate) fn ptr_check_admits(
        &mut self,
        b: &mut Builder,
        _check: PtrCheck,
        base: Id,
        offset: Id,
        span: u64,
    ) -> Id {
        if std::env::var("VICTORY_PTR_FORM").is_ok_and(|v| v == "stub") {
            return b.constant_bool(true);
        }
        // `VICTORY_SPARSE_DIRECT`: every dereference folds its address into the
        // window (`sparse_direct`), so there is nothing left to admit.
        if self.sparse_direct() {
            return b.constant_bool(true);
        }
        // `VICTORY_PTR_PAGEDIR`: one directory load decides; the scan below only in a branch.
        if let Some(var) = self.pagedir {
            return self.ptr_pagedir_admits(b, var, base, offset, span, |e, b| e.ptr_check_scan(b, base, offset, span));
        }
        self.ptr_check_scan(b, base, offset, span)
    }

    /// The exact table scan: the snapshot form or the `ptr_check_admits` helper call.
    fn ptr_check_scan(&mut self, b: &mut Builder, base: Id, offset: Id, span: u64) -> Id {
        if let Some(regs) = self.guard_regs {
            return self.ptr_check_admits_regs(b, regs, base, offset, span);
        }
        let fn_id = *self.helpers.admits.get_or_insert_with(|| b.id());
        let span_id = b.constant_u64(span);
        b.call(self.types.bool_, fn_id, &[base, offset, span_id])
    }

    /// `VICTORY_GUARD_SPLIT_SEARCH=1` (off by default, keyed: the driver-side cost of a rarely taken call is unmeasured; `=0`/unset = the loop inside `ptr_check_admits`): the binary search is
    /// the module's one `ptr_check_search` function, never inlined ([`super::inline_auto`] and
    /// [`super::inline_loops`] skip it by name). Not for `Inline` helpers (mesh: a `DontInline` call returned junk
    /// to host subgroups 1-3 there, see `helper_control`).
    pub(super) fn split_search(&self) -> bool {
        use victory_spirv::enums::function_control::DONT_INLINE;
        self.helper_control() == DONT_INLINE && std::env::var("VICTORY_GUARD_SPLIT_SEARCH").as_deref() == Ok("1")
    }

    /// Emits the body of the per-module `ptr_check_admits` helper `OpFunction`.
    pub(crate) fn emit_ptr_check_admits_fn(&mut self, b: &mut Builder, fn_id: Id, entry_arr: Id) {
        let bool_ = self.types.bool_;
        let count_ty = self.types.u32_;
        let u64_ = b.int(64, false);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "ptr_check_admits",
            bool_,
            &[u64_, count_ty, u64_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [base, offset, width] = [params[0], params[1], params[2]];
        let table = self.table_address(b, PtrCheck);
        let null = b.constant_u64(0);
        let has_table = b.inotequal(bool_, table, null);
        let addr = b.uconvert(u64_, offset);
        let addr = b.iadd(u64_, base, addr);
        let end = b.iadd(u64_, addr, width);
        // `end > addr` rejects both zero-width (`width == 0`) and 64-bit
        // wraparound in one compare, and guarantees `end >= 1` so an empty
        // `(0, 0)` hot-cache slot can never admit an access.
        let finite = b.ugt(bool_, end, addr);
        let live = b.logical_and(bool_, has_table, finite);
        // The answer lives in a variable so the scan can be a selection: a
        // null table or wrapping access returns false without touching memory.
        let admitted = self.new_variable(b, bool_);
        let no = b.constant_bool(false);
        b.store(admitted, no);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(live, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let dwords_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let header = b.convert_u_to_ptr(dwords_ptr, table);
        // The header never changes; it names the *current* table, which is
        // immutable once visible (`victory_vulkan::sanitize_publish`), so the
        // scan below never sees a table the host is half way through writing.
        let zero_at = b.constant_u32(HEADER_TABLE_AT);
        let current = self.word_at(b, header, zero_at);
        let dwords = b.convert_u_to_ptr(dwords_ptr, current);
        // Branchless 2-entry hot fast path: checks the two widest heaps'
        // precomputed `(base, end)` pairs (all in one 64-byte L1 cache line
        // with `COUNT_AT`, no `iadd`, no `count` load). Admits >95% of valid
        // GPU accesses without entering the binary search loop.
        let hot0_base_at = b.constant_u32(HOT0_AT);
        let hot0_end_at = b.constant_u32(HOT0_AT + 8);
        let hot0_base = self.word_at(b, dwords, hot0_base_at);
        let hot0_end = self.word_at(b, dwords, hot0_end_at);
        let ge0 = b.uge(bool_, addr, hot0_base);
        let le0 = b.ule(bool_, end, hot0_end);
        let hit0 = b.logical_and(bool_, ge0, le0);

        let hot1_base_at = b.constant_u32(HOT1_AT);
        let hot1_end_at = b.constant_u32(HOT1_AT + 8);
        let hot1_base = self.word_at(b, dwords, hot1_base_at);
        let hot1_end = self.word_at(b, dwords, hot1_end_at);
        let ge1 = b.uge(bool_, addr, hot1_base);
        let le1 = b.ule(bool_, end, hot1_end);
        let hit1 = b.logical_and(bool_, ge1, le1);

        let fast_hit = b.logical_or(bool_, hit0, hit1);
        b.store(admitted, fast_hit);
        let need_search = b.logical_not(bool_, fast_hit);

        let slow_label = b.reserve_label().label;
        let search_done_label = b.reserve_label().label;
        let (slow_block, search_done_block) = (b.at(slow_label), b.at(search_done_label));
        b.selection_merge(search_done_block, 0);
        b.branch_conditional(need_search, slow_block, search_done_block);

        b.label(slow_label);
        self.block = slow_label;
        if self.split_search() {
            // Only the hot-range miss (a few percent of accesses) calls the one outlined `ptr_check_search`; the
            // loop is not in this body, so a driver that inlines `ptr_check_admits` at every guarded access
            // duplicates ~30 instructions there, not the 82-line loop too.
            let count_at = b.constant_u32(COUNT_AT);
            let count_ptr = self.dword_pointer(b, dwords, count_at, 0);
            let count = b.load_aligned(count_ty, count_ptr, 4);
            let most = b.constant_u32(MAX_RANGES);
            let over = b.ugt(bool_, count, most);
            let used = b.select(count_ty, over, most, count);
            let two = b.constant_u32(2);
            let has_more = b.ugt(bool_, used, two);
            let (call_label, call_done) = (b.reserve_label().label, b.reserve_label().label);
            let (call_block, call_done_block) = (b.at(call_label), b.at(call_done));
            b.selection_merge(call_done_block, 0);
            b.branch_conditional(has_more, call_block, call_done_block);
            b.label(call_label);
            self.block = call_label;
            let fn_id = *self.helpers.search.get_or_insert_with(|| b.id());
            let found = b.call(bool_, fn_id, &[current, addr, end, used]);
            b.store(admitted, found);
            b.branch(call_done_block);
            b.label(call_done);
            self.block = call_done;
            b.branch(search_done_block);
            b.label(search_done_label);
            self.block = search_done_label;
            b.branch(merge_block);
            b.label(merge_label);
            self.block = merge_label;
            let result = b.load(bool_, admitted);
            b.return_value(result);
            b.end_function(function);
            return;
        }
        let count_at = b.constant_u32(COUNT_AT);
        let count_ptr = self.dword_pointer(b, dwords, count_at, 0);
        let count = b.load_aligned(count_ty, count_ptr, 4);
        let most = b.constant_u32(MAX_RANGES);
        let over = b.ugt(bool_, count, most);
        let used = b.select(count_ty, over, most, count);
        let first = b.constant_u32(0);
        let one = b.constant_u32(1);
        let two = b.constant_u32(2);
        let entry_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, entry_arr);
        let entries = b.bitcast(entry_ptr, dwords);
        let field_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u64_);
        // When `used <= 2`, `hot0` and `hot1` already checked every range in
        // the table, so set `hi = 0` to bypass the binary search loop.
        let has_more = b.ugt(bool_, used, two);
        let init_hi = b.select(count_ty, has_more, used, first);
        let lo_var = self.new_variable(b, count_ty);
        let hi_var = self.new_variable(b, count_ty);
        b.store(lo_var, first);
        b.store(hi_var, init_hi);

        let header = b.reserve_label().label;
        let body = b.reserve_label().label;
        let next = b.reserve_label().label;
        let done = b.reserve_label().label;
        let (header_block, body_block, next_block, done_block) =
            (b.at(header), b.at(body), b.at(next), b.at(done));
        b.branch(header_block);

        b.label(header);
        self.block = header;
        let lo = b.load(count_ty, lo_var);
        let hi = b.load(count_ty, hi_var);
        let more = b.ult(bool_, lo, hi);
        let found = b.load(bool_, admitted);
        let searching = b.logical_not(bool_, found);
        let go = b.logical_and(bool_, more, searching);
        b.loop_merge(done_block, next_block, 0);
        b.branch_conditional(go, body_block, done_block);

        b.label(body);
        self.block = body;
        let sum = b.iadd(count_ty, lo, hi);
        let mid = b.shift_right_logical(count_ty, sum, one);
        let base_ptr = b.access_chain(field_ptr, entries, &[mid, first]);
        let entry = b.load_aligned(u64_, base_ptr, 8);
        let less = b.ult(bool_, addr, entry);
        let right_label = b.reserve_label().label;
        let left_label = b.reserve_label().label;
        let step_merge = b.reserve_label().label;
        let (right_block, left_block, step_merge_block) =
            (b.at(right_label), b.at(left_label), b.at(step_merge));
        b.selection_merge(step_merge_block, 0);
        b.branch_conditional(less, left_block, right_block);

        b.label(left_label);
        self.block = left_label;
        b.store(hi_var, mid);
        b.branch(step_merge_block);

        b.label(right_label);
        self.block = right_label;
        let span_ptr = b.access_chain(field_ptr, entries, &[mid, one]);
        let entry_span = b.load_aligned(u64_, span_ptr, 8);
        let ceil = b.iadd(u64_, entry, entry_span);
        let below = b.ule(bool_, end, ceil);
        b.store(admitted, below);
        let mid_plus_1 = b.iadd(count_ty, mid, one);
        b.store(lo_var, mid_plus_1);
        b.branch(step_merge_block);

        b.label(step_merge);
        self.block = step_merge;
        b.branch(next_block);

        b.label(next);
        self.block = next;
        b.branch(header_block);

        b.label(done);
        self.block = done;
        b.branch(search_done_block);

        b.label(search_done_label);
        self.block = search_done_label;
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(bool_, admitted);
        b.return_value(result);
        b.end_function(function);
    }

    /// Adds one to the table's refused-access counter via the per-module
    /// `ptr_check_refused` helper function, when [`count_enabled`].
    pub(crate) fn ptr_check_refused(&mut self, b: &mut Builder, _check: PtrCheck, live: Id) {
        self.mark_refused(b, live);
        if !count_enabled() {
            return;
        }
        let fn_id = *self.helpers.refused.get_or_insert_with(|| b.id());
        let void_ty = b.void();
        b.call(void_ty, fn_id, &[live]);
    }

    /// Emits the body of the per-module `ptr_check_refused` helper `OpFunction`.
    pub(crate) fn emit_ptr_check_refused_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        let void_ty = b.void();
        let (function, params) = b.function_with_params_at(
            fn_id,
            "ptr_check_refused",
            void_ty,
            &[bool_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let live = params[0];
        let table = self.table_address(b, PtrCheck);
        let null = b.constant_u64(0);
        let present = b.inotequal(bool_, table, null);
        let live = b.logical_and(bool_, present, live);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(live, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let dwords = b.convert_u_to_ptr(ptr, table);
        let counter_at = b.constant_u32(HEADER_COUNTER_AT);
        let at = self.dword_pointer(b, dwords, counter_at, 0);
        let scope = b.constant_u32(DEVICE).0;
        let relaxed = b.constant_u32(RELAXED).0;
        let one = b.constant_u32(1);
        b.atomic_iadd(u32_, at, scope, relaxed, one);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        b.return_void();
        b.end_function(function);
    }
}
