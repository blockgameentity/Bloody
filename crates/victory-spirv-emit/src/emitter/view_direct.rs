//! `VICTORY_VIEW_DIRECT` (on by default since 2026-12-13, `=0` the old guard call per access): accesses
//! through a stamped buffer view or a root parameter check one bound, inline, instead of
//! calling the pointer guard per access. `s_buffer_load` through a table view under
//! `VICTORY_SMEM_BOUNDS=whole` (the default) takes the bound too: `min(stamped length, reach)`,
//! the whole access `(o & !3) + 4n` under it (`memory.rs`).
//!
//! # What it replaces
//!
//! Every MUBUF/MTBUF/SMEM access called a `DontInline` guard (`guarded_load_N`,
//! `guarded_store_N`, or the inline `ptr_check_admits` of an atomic / `d16` load) that scans
//! the import range table for `base + offset .. + span`. The hottest kernels pay it in their
//! inner loops (`smh_sim_1:CS_SolvePerSplineConstraint` 33 helper calls per iteration,
//! `CS_Gather_Classified_0` 223), and the cost is the call around live registers (22 % of
//! SASS, 43 % of spills with the guard on), not the scan.
//!
//! # Provenance: one base, one bound
//!
//! An access's base is one of
//!
//! * a **stamped view** (`AccessBase::Table`: the V# was loaded from a descriptor table or the
//!   heap): `resolve_table_view(table, off, fallback, by_len, stride)` reads the slot once
//!   (behind the guard's own check of the slot, as every resolve) and returns the view's device
//!   address, its **bound** and its stride. The bound is `min(len, reach(addr))`, where `len`
//!   is the stamped byte length for a store (the console's `num_records` discard, as
//!   `resolve_table_address` did) or, with `VICTORY_VIEW_BOUNDED_LOADS=1`, for a load too, and
//!   `u32::MAX` otherwise; `reach(addr)` ([`super::ptr_reach`]) is how many bytes from `addr`
//!   stay inside the guard range holding it. A slot without the view tag keeps its raw
//!   fallback for a load (the table's own address, bounded by its reach) and resolves to
//!   nothing (bound 0) for a store, as before.
//! * a **root parameter** (`AccessBase::Direct`, not a register-built address and not the
//!   program's code): bound = `reach(root)`, as `ptr_check_root_reach(slot)`.
//!
//! A table that is itself a root parameter is resolved by `resolve_table_view_root(slot, ..)`
//! and a root base's reach by `ptr_check_root_reach(slot)`: their operands are the parameter
//! block slot and constants, never a value loaded in the body, so `gvn` (they are `table`
//! helpers in `gvn::Roles`) numbers every resolve of one slot as one call wherever one
//! dominates the next (the block is the host's, read-only to every dispatch: no admitted range
//! holds it), and `VICTORY_RESOLVE_LICM=1` hoists them out of loops. A register-built table
//! takes `resolve_table_view(table_u64, ..)`.
//!
//! Every access through such a base is then `offset <= bound && bound - offset >= span`: one
//! compare pair, a selection, and one plain `OpLoad`/`OpStore` of the whole value (a vector of
//! up to four dwords; zeros otherwise, through an `OpPhi`) or the atomic, no call.
//!
//! # Why it is safe (no access the guard would refuse reaches memory)
//!
//! The bound never exceeds `reach(base)`, computed from the same immutable table snapshot the
//! guard scans: an admitted access lies in `[base, base + reach)`, inside one range, which the
//! scan admits too. Nothing is trusted from the stamp but the base itself: a stale stamp (an
//! import retired since; `list/stamp_index.rs` reopens such slots at the next publish) or a
//! host address `device_address_of` fell back to has reach 0 and reads zero. The runtime clamps
//! a stamped length to the import that holds the view (`victory-gpu` `list/stamp_room.rs`), so a view whose
//! window runs past its import keeps its in-range part. The two forms differ only where an
//! access starts in the base's range and ends in another one past a gap (the scan admits it,
//! this does not): imports are not device-contiguous unless the table merged them, so such an
//! access read a neighbour's bytes. `VICTORY_PTR_COUNT=1` (the refusal count, a diagnostic)
//! keeps the guard call so that every refusal is counted.
//!
//! # With `VICTORY_LOAD_BOUNDS`
//!
//! A buffer load or `s_buffer_load` through a table view takes `resolve_table_bounds`' result
//! (descriptor range: stamped length, elements) and, under this switch, one more field, the reach
//! (`FIELD_REACH`). The descriptor's range check `ok` is not folded into a null base any more: the
//! inline bound is `ok ? reach : 0` (`bind_bounded_view`), so one resolve serves both and no guard
//! call remains (`821d3abe93c582a1`: 338 guarded calls -> 0 with both on).
//!
//! Off, and under `VICTORY_SPARSE_DIRECT` / `VICTORY_PTR_FORM=stub` / `VICTORY_PTR_COUNT=1` / no
//! guard, nothing changes.

use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::Address;
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::memory_guard::{DWORD, MIN_DEVICE_ADDRESS, SLOT_BYTE_LEN_OFFSET, SLOT_DEV_ADDR_OFFSET, SLOT_STRIDE_OFFSET, VIEW_TAG};
use super::ptr_check::PtrCheck;
use crate::Error;

thread_local! {
    /// A sweep's side (`Some(on)`) in place of the environment, so a parallel A/B translates
    /// both sides at once (`archdiff/tests_view_sweep.rs`).
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces the switch on this thread (`None`: the environment again). Tests and sweeps.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|c| c.set(on));
}

/// Whether the switch is on: by default, `VICTORY_VIEW_DIRECT=0` turns it off (the guard call per
/// access). Keyed in both shader caches (`victory-shaders`).
pub(crate) fn enabled() -> bool {
    FORCE.with(std::cell::Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_VIEW_DIRECT").is_none_or(|v| v != "0"))
}

/// The base of the access being emitted and its bound in bytes from it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ViewBound {
    pub base: Id,
    pub len: Id,
    /// Where the access starts in a row the address is known to be on (`wide_loads.rs`).
    pub row: Option<super::wide_loads::Row>,
}

/// Format code field index in `resolve_table_view{_root}`'s returned struct.
pub(crate) const FIELD_FORMAT: u32 = 5;

/// What `resolve_table_view` answers: the base, its bound and the element stride (the
/// stamped one, else the access's default), plus the stamped format code.
#[derive(Clone, Copy, Debug)]
pub(crate) struct View {
    pub base: Id,
    pub len: Id,
    pub stride: Id,
    /// The stamped length alone (`u32::MAX`: none or not used), before the `min` with `reach`.
    pub want: Id,
    /// Bytes from `base` inside the guard range holding it.
    pub reach: Id,
    /// The stride the stamp wrote (0: none, a raw view).
    pub stamped: Id,
    /// Decoded 7-bit typed-format code from word `+24` (`0` when untagged or off).
    pub format: Id,
}

/// The words of a stamped descriptor slot that a resolve reads.
pub(super) struct SlotRecord {
    pub tag: Id,
    pub byte_len: Id,
    pub lo: Id,
    pub hi: Id,
    /// Word `+24`: the stride, with the format code in its high bits.
    pub stride: Id,
}

// The tail of the record is one vector: `+12, +16, +20, +24`.
const _: () = assert!(
    SLOT_DEV_ADDR_OFFSET == SLOT_BYTE_LEN_OFFSET + DWORD && SLOT_STRIDE_OFFSET == SLOT_BYTE_LEN_OFFSET + 3 * DWORD
);

impl Emitter<'_> {
    /// Reads the record at `table_u64 + table_off` (`base`: the table as a dword array) in two
    /// loads: its halves ([`Self::slot_halves`]), or without `VICTORY_WIDE_LOADS` the tag, and a `uvec4` over `+12..+28` (nothing past the 28 bytes the guard admits).
    /// `Aligned 4` is all that may be claimed: the load runs before the tag is known, and an
    /// untagged V# is only dword aligned.
    pub(super) fn slot_record(&mut self, b: &mut Builder, base: Id, table_u64: Id, table_off: Id) -> SlotRecord {
        if super::wide_loads::enabled() {
            return self.slot_halves(b, table_u64, table_off);
        }
        let u32_ = self.types.u32_;
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(u32_, tag_ptr, DWORD);
        let ty = b.vector(u32_, 4);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, ty);
        let at = b.constant_u32(SLOT_BYTE_LEN_OFFSET);
        let at = b.iadd(u32_, table_off, at);
        let ptr = self.byte_pointer(b, ptr_ty, table_u64, at);
        let tail = b.load_aligned(ty, ptr, DWORD);
        let [byte_len, lo, hi, stride] = [0, 1, 2, 3].map(|k| b.composite_extract(u32_, tail, k));
        SlotRecord { tag, byte_len, lo, hi, stride }
    }

    /// Whether accesses take the bounded form ([`enabled`] under the guard).
    pub(crate) fn view_direct(&self) -> bool {
        enabled()
            && self.ptr_check.is_some()
            && !std::env::var("VICTORY_PTR_FORM").is_ok_and(|v| v == "stub")
            // The refusal count is a diagnostic of every guarded access: it keeps the guard call.
            && !super::ptr_check::count_enabled()
    }

    /// Runs one memory instruction's emission and forgets its bound afterwards.
    pub(crate) fn scoped_view<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.view_bound = None;
        let out = f(self);
        self.view_bound = None;
        out
    }

    /// The view the table slot at `table_addr` names (module docs). `fallback`: a load (an
    /// untagged slot reads the table's own bytes); else a store or atomic.
    pub(crate) fn resolve_table_view(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        fallback: bool,
        default_stride: Id,
    ) -> Result<View, Error> {
        let by_len = !fallback || super::view_bounds::enabled();
        self.resolve_table_view_with(b, inst, table_addr, fallback, by_len, default_stride)
    }

    /// [`Self::resolve_table_view`] with the stamped length's use said by the caller: `by_len`
    /// bounds the view by it (an `s_buffer_load` under `VICTORY_SMEM_BOUNDS`, a store).
    pub(crate) fn resolve_table_view_with(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        fallback: bool,
        by_len: bool,
        default_stride: Id,
    ) -> Result<View, Error> {
        // A table that is a root parameter is named by its block slot, so the call's operands
        // are constants (`ptr_check_root_reach`'s argument); a register-built one by its value.
        let mut root_slot = None;
        let (fn_slot, table) = match self.parameter_slot(table_addr.param) {
            Ok(slot) if Self::bounded_root(table_addr) => {
                root_slot = Some(slot);
                (&mut self.helpers.resolve_view_root, b.constant_u32(slot))
            }
            _ => {
                let table_u64 = self.base_address(b, inst, table_addr)?;
                (&mut self.helpers.resolve_view, table_u64)
            }
        };
        let fn_id = *fn_slot.get_or_insert_with(|| b.id());
        let reach = match root_slot {
            Some(slot) if self.table_reach_on() => Some(self.root_reach(b, slot)),
            _ => None,
        };
        let table_off = self.byte_offset(b, table_addr)?;
        let by_len = b.constant_bool(by_len);
        let fallback = b.constant_bool(fallback);
        let (u64_, u32_) = (b.int(64, false), self.types.u32_);
        let ret_ty = b.struct_of(&[u64_, u32_, u32_, u32_, u32_, u32_]);
        // The default stride is applied here, not in the helper, so every width's access
        // through one view shares one call (`gvn` numbers calls by their operands).
        let r = match reach {
            Some(reach) => b.call(ret_ty, fn_id, &[table, table_off, fallback, by_len, reach]),
            None => b.call(ret_ty, fn_id, &[table, table_off, fallback, by_len]),
        };
        let stamped = b.composite_extract(u32_, r, 2);
        let zero = b.constant_u32(0);
        let none = b.iequal(self.types.bool_, stamped, zero);
        Ok(View {
            base: b.composite_extract(u64_, r, 0),
            len: b.composite_extract(u32_, r, 1),
            stride: b.select(u32_, none, default_stride, stamped),
            want: b.composite_extract(u32_, r, 3),
            reach: b.composite_extract(u32_, r, 4),
            stamped,
            format: b.composite_extract(u32_, r, FIELD_FORMAT),
        })
    }

    /// Sets the bound of the access being emitted: `view`'s, or for a root-parameter base
    /// (`root`, whose value `base` is) its reach.
    pub(crate) fn bind_view(&mut self, b: &mut Builder, view: Option<View>, root: Option<Address>, base: Id) {
        self.view_bound = match (view, root) {
            (Some(v), _) => Some(ViewBound { base: v.base, len: v.len, row: None }),
            (None, Some(a)) if Self::bounded_root(a) => match self.parameter_slot(a.param) {
                Ok(slot) => Some(ViewBound {
                    base,
                    len: if self.sparse_direct() {
                        self.ptr_check_reach(b, base)
                    } else {
                        self.root_reach(b, slot)
                    },
                    row: None,
                }),
                Err(_) => None,
            },
            _ => None,
        };
    }

    /// Whether a direct access through `address` has a root parameter's value as its base.
    pub(crate) fn bounded_root(address: Address) -> bool {
        address.param != victory_shader::resource::CODE && address.param != victory_shader::resource::REGISTER
    }

    /// The bound of `base` when it is the access's bounded base.
    pub(crate) fn bound_for(&self, base: Id) -> Option<Id> {
        self.view_bound.filter(|v| v.base == base).map(|v| v.len)
    }

    /// `span` bytes at `offset` fit under `len`: `offset <= len && len - offset >= span`.
    pub(crate) fn view_fits(&mut self, b: &mut Builder, len: Id, offset: Id, span: u32) -> Id {
        let (bool_, u32_) = (self.types.bool_, self.types.u32_);
        // A constant offset: `len >= offset + span`, one compare (never, when the end wraps).
        if let Some(c) = b.int32_value(offset) {
            return match c.checked_add(span) {
                Some(end) => {
                    let end = b.constant_u32(end);
                    b.uge(bool_, len, end)
                }
                None => b.constant_bool(false),
            };
        }
        let start_ok = b.ule(bool_, offset, len);
        let room = b.isub(u32_, len, offset);
        let span = b.constant_u32(span);
        let room_ok = b.uge(bool_, room, span);
        b.logical_and(bool_, start_ok, room_ok)
    }

    /// Whether `span` bytes at `base + offset` may be touched: the bound when `base` is the
    /// bounded base, the guard's scan otherwise.
    pub(crate) fn access_admits(&mut self, b: &mut Builder, check: PtrCheck, base: Id, offset: Id, span: u64) -> Id {
        match self.bound_for(base) {
            Some(len) => self.view_fits(b, len, offset, span as u32),
            None => self.ptr_check_admits(b, check, base, offset, span),
        }
    }

    /// `n` dwords at `base + offset` as the guarded helpers return them (`i32`, `v{n}i32`,
    /// `[i32; n]`): inline under the bound, the helper call otherwise.
    pub(crate) fn load_dwords(&mut self, b: &mut Builder, base: Id, offset: Id, n: u8) -> Id {
        let ret_ty = self.guarded_load_ret_ty(b, n);
        let Some(len) = self.bound_for(base) else {
            let slot = match n {
                8 => &mut self.helpers.guarded_load_8,
                16 => &mut self.helpers.guarded_load_16,
                _ => &mut self.helpers.guarded_load[usize::from(n - 1)],
            };
            let fn_id = *slot.get_or_insert_with(|| b.id());
            return b.call(ret_ty, fn_id, &[base, offset]);
        };
        let chunks = self.load_chunks(b, base, len, offset, n);
        if n <= 4 {
            return chunks[0];
        }
        let words: Vec<Id> =
            chunks.iter().flat_map(|&c| (0..4).map(move |k| (c, k))).map(|(c, k)| b.composite_extract(self.types.i32_, c, k)).collect();
        b.composite_construct(ret_ty, &words)
    }

    /// `n` dwords at `base + offset` under the bound `len` (whole access: all or zeros), as
    /// one value of up to four dwords (`i32` / `v{n}i32`) or, past four, `v4i32` chunks: one
    /// compare, one branch, one vector load per 16 bytes and one `OpPhi` per chunk.
    fn load_chunks(&mut self, b: &mut Builder, base: Id, len: Id, offset: Id, n: u8) -> Vec<Id> {
        let width = n.min(4);
        let ty = self.guarded_load_ret_ty(b, width);
        let zero = b.constant_i32(0);
        let zero_ty = if width == 1 { zero } else { b.constant_composite(ty, &[zero; 4][..usize::from(width)]) };
        let ok = self.view_fits(b, len, offset, u32::from(n) * DWORD);
        let before = b.at(b.current_label().expect("inside a block"));
        let (then_label, merge_label) = (b.reserve_label().label, b.reserve_label().label);
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, ty);
        let row = self.view_bound.and_then(|v| v.row);
        let values: Vec<Id> = if let Some(row) = row {
            self.load_rows(b, base, offset, row, n)
        } else {
            (0..u32::from(n / width)).map(|k| {
                let at = match (k, b.int32_value(offset)) {
                    (0, _) => offset,
                    (_, Some(c)) => b.constant_u32(c.wrapping_add(16 * k)),
                    (_, None) => {
                        let step = b.constant_u32(16 * k);
                        b.iadd(self.types.u32_, offset, step)
                    }
                };
                let at = self.byte_pointer(b, ptr_ty, base, at);
                b.load_aligned(ty, at, DWORD)
            })
            .collect()
        };
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
        values.into_iter().map(|v| b.phi(ty, &[(v, then_block), (zero_ty, before)])).collect()
    }

    /// A physical pointer of type `ptr_ty` to `base + (offset & !3)`: the dword the helpers'
    /// `offset >> 2` index names (a dword access ignores the offset's low bits).
    fn byte_pointer(&mut self, b: &mut Builder, ptr_ty: Id, base: Id, offset: Id) -> Id {
        let u64_ = b.int(64, false);
        let wide = match b.int32_value(offset) {
            // A constant offset is aligned here; at 0 the base is the address.
            Some(c) if c & !3 == 0 => return self.direct_ptr(b, ptr_ty, base),
            Some(c) => b.constant_u64(u64::from(c & !3)),
            None => {
                let mask = b.constant_u32(!3);
                let offset = b.bitwise_and(self.types.u32_, offset, mask);
                b.uconvert(u64_, offset)
            }
        };
        let address = b.iadd(u64_, base, wide);
        self.direct_ptr(b, ptr_ty, address)
    }

    /// [`Self::load_dwords`] into `dst(0..n)`, under the bound (whole access: all `n` or zeros).
    pub(crate) fn view_load(&mut self, b: &mut Builder, base: Id, offset: Id, n: u8, dst: impl Fn(u8) -> Reg) {
        let Some(len) = self.bound_for(base) else {
            let value = self.load_dwords(b, base, offset, n);
            for k in 0..n {
                let elem = if n == 1 { value } else { b.composite_extract(self.types.i32_, value, u32::from(k)) };
                self.store_i32(b, dst(k), elem);
            }
            return;
        };
        let width = n.min(4);
        for (c, value) in self.load_chunks(b, base, len, offset, n).into_iter().enumerate() {
            for k in 0..width {
                let elem = if width == 1 { value } else { b.composite_extract(self.types.i32_, value, u32::from(k)) };
                self.store_i32(b, dst(c as u8 * width + k), elem);
            }
        }
    }

    /// `values` (`u32`s) at `base + offset` under the bound `len`: all of them or none.
    pub(crate) fn view_store(&mut self, b: &mut Builder, base: Id, len: Id, offset: Id, values: &[Id]) {
        let ok = self.view_fits(b, len, offset, values.len() as u32 * DWORD);
        let (then_label, merge_label) = (b.reserve_label().label, b.reserve_label().label);
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let (ty, value) = match values.len() {
            1 => (self.types.u32_, values[0]),
            n => {
                let ty = b.vector(self.types.u32_, n as u32);
                (ty, b.composite_construct(ty, values))
            }
        };
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, ty);
        let at = self.byte_pointer(b, ptr_ty, base, offset);
        b.store_aligned(at, value, DWORD);
        self.devmem_mark(b, base, offset);
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
    }


    /// Emits whichever of `resolve_table_view(table_u64, ..)` / `resolve_table_view_root(slot, ..)`
    /// was called (module docs).
    pub(crate) fn emit_resolve_view_fn(&mut self, b: &mut Builder) {
        if let Some(fn_id) = self.helpers.resolve_view {
            self.emit_resolve_view_body(b, fn_id, false);
        }
        if let Some(fn_id) = self.helpers.resolve_view_root {
            self.emit_resolve_view_body(b, fn_id, true);
        }
    }

    /// `(table, off, fallback, by_len) -> { u64 base, u32 bound, u32 stride, u32 want, u32 reach, u32 format }` (stride 0 = none
    /// stamped); `by_slot`: `table` is the parameter-block slot holding the table's address.
    fn emit_resolve_view_body(&mut self, b: &mut Builder, fn_id: Id, by_slot: bool) {
        let (bool_, u32_, u64_) = (self.types.bool_, self.types.u32_, b.int(64, false));
        let ret_ty = b.struct_of(&[u64_, u32_, u32_, u32_, u32_, u32_]);
        let (name, first) = if by_slot { ("resolve_table_view_root", u32_) } else { ("resolve_table_view", u64_) };
        let with_reach = by_slot && self.table_reach_on();
        let sig: &[Id] = if with_reach { &[first, u32_, bool_, bool_, u32_] } else { &[first, u32_, bool_, bool_] };
        let (function, params) = b.function_with_params_at(fn_id, name, ret_ty, sig, self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table, table_off, fallback, by_len] = [params[0], params[1], params[2], params[3]];
        let table_u64 = match (by_slot, self.parameters) {
            (true, Some(block)) => {
                let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
                let array = b.runtime_array(u64_);
                let array_ty = b.pointer(StorageClass::StorageBuffer, array);
                let member = b.constant_u32(0);
                let array = b.access_chain(array_ty, block, &[member]);
                let at = b.access_chain(ptr_ty, array, &[table]);
                b.load(u64_, at)
            }
            (true, None) => b.constant_u64(0),
            (false, _) => table,
        };
        let (zero64, zero32) = (b.constant_u64(0), b.constant_u32(0));
        let none = b.composite_construct(ret_ty, &[zero64, zero32, zero32, zero32, zero32, zero32]);
        let out = self.new_variable(b, ret_ty);
        b.store(out, none);
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let live = b.uge(bool_, table_u64, min_addr);
        // Reads tag (+0), byte_len (+12), dev_addr (+16..+24) and stride (+24..+28).
        let inside = if with_reach {
            self.table_slot_fits(b, table_off, params[4])
        } else {
            self.ptr_check_admits(b, PtrCheck, table_u64, table_off, 28)
        };
        let ok = b.logical_and(bool_, live, inside);
        let (then_label, merge_label) = (b.reserve_label().label, b.reserve_label().label);
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let slot = self.direct_ptr(b, ptr_ty, table_u64);
        let SlotRecord { tag, byte_len, lo, hi, stride: raw_stride } = self.slot_record(b, slot, table_u64, table_off);
        let stride = self.strip(b, raw_stride);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(bool_, tag, want_tag);
        let fmt_code = self.format_code_from_word(b, is_view, raw_stride);
        let (lo64, hi64) = (b.uconvert(u64_, lo), b.uconvert(u64_, hi));
        let shift = b.constant_u64(32);
        let hi64 = b.shift_left(u64_, hi64, shift);
        let dev_addr = b.bitwise_or(u64_, lo64, hi64);
        let dev_addr = self.title_address(b, dev_addr);
        let untagged = self.untagged_base(b, slot, table_off, table_u64);
        let raw = b.select(u64_, fallback, untagged, zero64);
        let addr = b.select(u64_, is_view, dev_addr, raw);
        // The stamped length bounds a store always, a load under `VICTORY_VIEW_BOUNDED_LOADS`;
        // 0 = unknown: the reach alone.
        let has_len = b.inotequal(bool_, byte_len, zero32);
        let use_len = b.logical_and(bool_, is_view, has_len);
        let use_len = b.logical_and(bool_, use_len, by_len);
        let all = b.constant_u32(u32::MAX);
        let want = b.select(u32_, use_len, byte_len, all);
        let reach = self.ptr_check_reach(b, addr);
        let shorter = b.ult(bool_, want, reach);
        let len = b.select(u32_, shorter, want, reach);
        let stride = b.select(u32_, is_view, stride, zero32);
        let view = b.composite_construct(ret_ty, &[addr, len, stride, want, reach, fmt_code]);
        b.store(out, view);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(ret_ty, out);
        b.return_value(result);
        b.end_function(function);
    }
}
