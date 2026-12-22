//! `VICTORY_RESOLVE_WRITE=1` (off by default): a buffer store's descriptor resolve as a
//! loop-invariant helper call plus the bounds test in the caller.
//!
//! A store or atomic through a table view resolves its base with
//! `resolve_table_address(table, off, false, access_end)`: one pointer-range check and
//! four descriptor loads, then `access_end <= byte_len` inside the helper. The access end
//! depends on the lane's index, so the call is different at every store: neither `gvn`
//! (one call per distinct operand list) nor `licm` (operands must be loop-invariant) can
//! touch it, although the descriptor words it reads are the same for every store through
//! that view. `CS_SolvePerSplineConstraint` (`3476ab1802095759`, the frame's costliest
//! kernel) stores four times per iteration of its spline loop through one view: four
//! resolves per iteration, each on the store's critical path.
//!
//! With the switch on, a store calls `resolve_table_write(table, off) -> { u64, u32 }`
//! (the view's device address, or 0 when the table is null, refused by the guard or not
//! a view; and its stamped byte length) and tests the bounds itself:
//!
//! ```text
//! (addr, len) = resolve_table_write(table, off)
//! base = (access_end != 0 && (len == 0 || access_end <= len)) ? addr : 0
//! ```
//!
//! which is `resolve_table_address`'s store result for every input (`tests_resolve_write`
//! runs both on the CPU simulator over every table state). The call is a table helper
//! (`gvn::Roles::table`): repeated stores through one view share one call, and
//! `VICTORY_RESOLVE_LICM` hoists it out of loops.

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::memory_guard::{DWORD, MIN_DEVICE_ADDRESS, SLOT_BYTE_LEN_OFFSET, SLOT_DEV_ADDR_OFFSET, VIEW_TAG};
use crate::Error;
use victory_shader::ir::Inst;

/// Whether the switch is on (`VICTORY_RESOLVE_WRITE=1`). Keyed in both shader caches.
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_RESOLVE_WRITE").is_some_and(|v| v == "1")
}

impl<'a> Emitter<'a> {
    /// A store's base through the table view at `(table_u64, table_off)`: the invariant
    /// `resolve_table_write` call, then the store's own bounds test against `access_end`
    /// (0 = the access wrapped: discarded).
    pub(crate) fn resolve_table_write(
        &mut self,
        b: &mut Builder,
        table_u64: Id,
        table_off: Id,
        access_end: Id,
    ) -> Result<Id, Error> {
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let ret_ty = b.struct_of(&[u64_, u32_]);
        let fn_id = *self.helpers.resolve_write.get_or_insert_with(|| b.id());
        let pair = b.call(ret_ty, fn_id, &[table_u64, table_off]);
        let addr = b.composite_extract(u64_, pair, 0);
        let byte_len = b.composite_extract(u32_, pair, 1);
        let zero32 = b.constant_u32(0);
        let zero64 = b.constant_u64(0);
        let no_len = b.iequal(bool_, byte_len, zero32);
        let end_nz = b.inotequal(bool_, access_end, zero32);
        let within = b.ule(bool_, access_end, byte_len);
        let len_ok = b.logical_or(bool_, no_len, within);
        let in_bounds = b.logical_and(bool_, end_nz, len_ok);
        Ok(b.select(u64_, in_bounds, addr, zero64))
    }

    /// A MUBUF access's table view base: a store (`!allow_fallback`) through the split helper
    /// when the switch is on, else `resolve_table_address` as before.
    pub(crate) fn resolve_store_base(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: victory_shader::resource::Address,
        allow_fallback: bool,
        access_end: Id,
    ) -> Result<Id, Error> {
        if allow_fallback || !enabled() {
            return self.resolve_table_address(b, inst, table_addr, allow_fallback, access_end);
        }
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        self.resolve_table_write(b, table_u64, table_off, access_end)
    }

    /// Emits `resolve_table_write(table_u64, table_off) -> { u64 addr, u32 byte_len }` if a
    /// store called it: `{ 0, 0 }` unless the table is live, admitted for the slot's 24 bytes
    /// and the slot carries the view tag.
    pub(super) fn emit_resolve_write_fn(&mut self, b: &mut Builder) {
        let Some(fn_id) = self.helpers.resolve_write else { return };
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let ret_ty = b.struct_of(&[u64_, u32_]);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "resolve_table_write",
            ret_ty,
            &[u64_, u32_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off] = [params[0], params[1]];
        let zero64 = b.constant_u64(0);
        let zero32 = b.constant_u32(0);
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let none = b.composite_construct(ret_ty, &[zero64, zero32]);
        let out_var = self.new_variable(b, ret_ty);
        b.store(out_var, none);

        let live = b.uge(self.types.bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                // Reads tag (+0), byte_len (+12) and dev_addr (+16..+24), as `resolve_table_address`.
                let inside = self.ptr_check_admits(b, check, table_u64, table_off, 24);
                b.logical_and(self.types.bool_, live, inside)
            }
        };
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);
        let off12 = b.constant_u32(SLOT_BYTE_LEN_OFFSET);
        let at12 = b.iadd(u32_, table_off, off12);
        let len_ptr = self.dword_pointer(b, base, at12, 0);
        let byte_len = b.load_aligned(u32_, len_ptr, DWORD);
        let off16 = b.constant_u32(SLOT_DEV_ADDR_OFFSET);
        let at16 = b.iadd(u32_, table_off, off16);
        let base_idx = self.dword_index(b, at16);
        let lo_ptr = self.dword_pointer_at(b, base, base_idx, 0);
        let hi_ptr = self.dword_pointer_at(b, base, base_idx, 1);
        let lo = b.load_aligned(u32_, lo_ptr, DWORD);
        let hi = b.load_aligned(u32_, hi_ptr, DWORD);
        let lo64 = b.uconvert(u64_, lo);
        let hi64 = b.uconvert(u64_, hi);
        let shift = b.constant_u64(32);
        let hi_shifted = b.shift_left(u64_, hi64, shift);
        let dev_addr = b.bitwise_or(u64_, lo64, hi_shifted);
        let dev_addr = self.title_address(b, dev_addr);
        let addr = b.select(u64_, is_view, dev_addr, zero64);
        let len = b.select(u32_, is_view, byte_len, zero32);
        let chosen = b.composite_construct(ret_ty, &[addr, len]);
        b.store(out_var, chosen);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(ret_ty, out_var);
        b.return_value(result);
        b.end_function(function);
    }
}
