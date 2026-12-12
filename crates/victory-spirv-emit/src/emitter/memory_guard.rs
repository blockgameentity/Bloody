//! Null-address guards and table-descriptor indirection for
//! `PhysicalStorageBuffer` loads and stores.
//!
//! A root parameter the title has not set holds `0` in the descriptor block.
//! Converting `0` with `OpConvertUToPtr` and dereferencing it faults the GPU's
//! MMU with no validation message and hangs the queue. Guarding every physical
//! access on `addr != 0` matches the console's rule (an unbound buffer reads as
//! zero and discards writes) without risking a lost device.
//!
//! For a buffer descriptor loaded out of a descriptor table (`Source::Loaded`),
//! `victory-gpu` writes the resolved 64-bit Vulkan device address at byte
//! offset `+16` inside each 32-byte descriptor slot. `resolve_table_address`
//! performs that one null-guarded `u64` indirection so `s_buffer_load_*` and
//! `buffer_load_*` read the actual CBV/SRV buffer instead of the table bytes.

use victory_shader::gfx10::Operand;
use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::Address;
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use crate::Error;

/// Alignment of a 32-bit dword access.
pub(super) const DWORD: u32 = 4;

/// Minimum valid 64-bit GPU device address. Any value below 64 KiB (including
/// `0` and inline root-constants slice indices `64..128` in `block[slot]`) is
/// treated as null so a stale or non-pointer slot can never fault page 0.
pub(super) const MIN_DEVICE_ADDRESS: u64 = 0x10000;

/// Maximum clamped byte offset within an imported range.
const IMPORT_SPAN: u32 = 64 * 1024 * 1024;

/// Byte offset inside each 32-byte descriptor slot where `victory-gpu` writes
/// the buffer's byte length (`0` for textures/unknown) for D3D12 OOB write
/// discard.
pub(super) const SLOT_BYTE_LEN_OFFSET: u32 = 12;

/// Byte offset inside each 32-byte descriptor slot where `victory-gpu` writes
/// the resolved 64-bit Vulkan device address of the view's underlying buffer.
pub(super) const SLOT_DEV_ADDR_OFFSET: u32 = 16;

/// Byte offset inside each 32-byte descriptor slot where `victory-gpu` writes
/// the buffer's element stride (`StructureByteStride` / typed element width)
/// for buffer views (`tex_slot == 0`), used by `idxen` MUBUF accesses.
pub(super) const SLOT_STRIDE_OFFSET: u32 = 24;

/// Magic tag (`"vVIE"`, `0x4549_5676`) written at byte `+0` of every 32-byte
/// descriptor slot. Checking this before reading `+16` prevents non-table root
/// buffers from having their payload bytes dereferenced as 64-bit pointers.
pub(crate) const VIEW_TAG: u32 = 0x4549_5676;

/// Reserved ids for per-module helper functions, emitted lazily after `main`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HelperFns {
    pub admits: Option<Id>,
    pub refused: Option<Id>,
    pub search: Option<Id>,
    pub resolve_table: Option<Id>,
    pub resolve_bounded: Option<Id>,
    pub resolve_stride: Option<Id>,
    pub resolve_load_stride: Option<Id>,
    pub resolve_write: Option<Id>,
    pub texbuf: Option<Id>,
    pub guarded_load: [Option<Id>; 4],
    pub guarded_load_8: Option<Id>,
    pub guarded_load_16: Option<Id>,
    pub guarded_store: [Option<Id>; 4],
}

/// Per-SPIR-V-block cache of read-only root parameter loads and resolved
/// descriptor-table addresses/strides. Cleared automatically whenever
/// `Builder::current_label()` changes so every cached `Id` strictly dominates
/// its reuse in the same SPIR-V basic block.
#[derive(Clone, Debug, Default)]
pub(crate) struct BlockAddrCache {
    block: Option<Id>,
    params: Vec<(u32, Id)>,
    table_loads: Vec<(Address, Id)>,
    table_strides: Vec<((Address, Id), Id)>,
}

impl BlockAddrCache {
    fn sync(&mut self, block: Option<Id>) {
        if self.block != block || block.is_none() {
            self.block = block;
            self.params.clear();
            self.table_loads.clear();
            self.table_strides.clear();
        }
    }

    pub(crate) fn get_param(&mut self, block: Option<Id>, slot: u32) -> Option<Id> {
        self.sync(block);
        self.params.iter().find(|&&(s, _)| s == slot).map(|&(_, id)| id)
    }

    pub(crate) fn put_param(&mut self, block: Option<Id>, slot: u32, id: Id) {
        self.sync(block);
        if block.is_some() {
            self.params.push((slot, id));
        }
    }

    fn get_table_load(&mut self, block: Option<Id>, addr: Address) -> Option<Id> {
        self.sync(block);
        self.table_loads.iter().find(|&&(a, _)| a == addr).map(|&(_, id)| id)
    }

    fn put_table_load(&mut self, block: Option<Id>, addr: Address, id: Id) {
        self.sync(block);
        if block.is_some() {
            self.table_loads.push((addr, id));
        }
    }

    fn get_table_stride(&mut self, block: Option<Id>, addr: Address, default_stride: Id) -> Option<Id> {
        self.sync(block);
        self.table_strides
            .iter()
            .find(|&&((a, d), _)| a == addr && d == default_stride)
            .map(|&(_, id)| id)
    }

    fn put_table_stride(&mut self, block: Option<Id>, addr: Address, default_stride: Id, id: Id) {
        self.sync(block);
        if block.is_some() {
            self.table_strides.push(((addr, default_stride), id));
        }
    }
}

impl<'a> Emitter<'a> {
    /// Offsets go unclamped under the pointer guard (it refuses `base + offset` outside every import):
    /// the 64 MiB fence cut the 174 MB instance buffer, so `CS_*_BatchCull` read every batch past
    /// 64 MiB at exactly +64 MiB. `VICTORY_OFFSET_CLAMP=1` (or `VICTORY_PTR_FORM=stub`) keeps it.
    pub(crate) fn offsets_unclamped(&self) -> bool {
        self.ptr_check.is_some()
            && !std::env::var("VICTORY_OFFSET_CLAMP").is_ok_and(|v| v == "1")
            && !std::env::var("VICTORY_PTR_FORM").is_ok_and(|v| v == "stub")
    }

    /// Adds an SMEM `s_buffer_load_*` immediate + `soffset` to `offset`,
    /// clamped to `IMPORT_SPAN`.
    pub(crate) fn add_smem_offset(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        mut offset: Id,
        imm: i32,
        soffset: Operand,
    ) -> Id {
        let has_soff = !matches!(
            soffset,
            Operand::Scalar { code: 125, .. } | Operand::Const(128)
        );
        if imm != 0 {
            let add = b.constant_u32(imm as u32);
            offset = b.iadd(self.types.u32_, offset, add);
        }
        if has_soff {
            let bits = self.bits_of(b, inst, soffset);
            let add = b.bitcast(self.types.u32_, bits);
            offset = b.iadd(self.types.u32_, offset, add);
        }
        if self.offsets_unclamped() {
            return offset;
        }
        let ceiling = b.constant_u32(IMPORT_SPAN);
        let over = b.ugt(self.types.bool_, offset, ceiling);
        b.select(self.types.u32_, over, ceiling, offset)
    }

    /// Computes an SMEM `s_buffer_load_*` offset from base `0` + `imm` +
    /// `soffset`, folding constant offsets at emit time.
    pub(crate) fn add_smem_offset_from_zero(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        imm: i32,
        soffset: Operand,
    ) -> Id {
        let has_soff = !matches!(
            soffset,
            Operand::Scalar { code: 125, .. } | Operand::Const(128)
        );
        if !has_soff {
            let imm = imm as u32;
            return b.constant_u32(if self.offsets_unclamped() { imm } else { imm.min(IMPORT_SPAN) });
        }
        let zero = b.constant_u32(0);
        self.add_smem_offset(b, inst, zero, imm, soffset)
    }
    /// Reads the 64-bit buffer device address stored at `table_addr + 16` (`0` for a
    /// null table root) through the per-module `resolve_table_address` helper.
    /// When `allow_raw_fallback` is `false` (used for stores and atomics), a
    /// slot that does not carry the `"vVIE"` view tag resolves to `0`, and any
    /// write past the stamped buffer byte length at `+12` (`access_end > byte_len`)
    /// or with `access_end == 0` (overflow) also resolves to `0`, matching
    /// D3D12 / RDNA2 hardware `num_records` OOB write discard.
    pub(crate) fn resolve_table_address(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        allow_raw_fallback: bool,
        access_end: Id,
    ) -> Result<Id, Error> {
        let cur_block = b.current_label();
        let cacheable = table_addr.dynamic.is_none() && table_addr.register.is_none();
        if allow_raw_fallback
            && cacheable
            && let Some(cached) = self.addr_cache.get_table_load(cur_block, table_addr)
        {
            return Ok(cached);
        }
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let fallback = b.constant_bool(allow_raw_fallback);
        let u64_ = b.int(64, false);
        let fn_id = *self.helpers.resolve_table.get_or_insert_with(|| b.id());
        let resolved = b.call(u64_, fn_id, &[table_u64, table_off, fallback, access_end]);
        if allow_raw_fallback && cacheable {
            self.addr_cache.put_table_load(cur_block, table_addr, resolved);
        }
        Ok(resolved)
    }

    /// Reads the stamped buffer element stride at `table_addr + 24`, returning
    /// `default_stride` when the table is null, lacks the `"vVIE"` tag, or has
    /// stride `0` (e.g. CBV/unknown).
    pub(crate) fn resolve_table_stride(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        default_stride: Id,
    ) -> Result<Id, Error> {
        let cur_block = b.current_label();
        let cacheable = table_addr.dynamic.is_none() && table_addr.register.is_none();
        if cacheable
            && let Some(cached) = self
                .addr_cache
                .get_table_stride(cur_block, table_addr, default_stride)
        {
            return Ok(cached);
        }
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let fn_id = *self.helpers.resolve_stride.get_or_insert_with(|| b.id());
        let stride = b.call(self.types.u32_, fn_id, &[table_u64, table_off, default_stride]);
        if cacheable {
            self.addr_cache
                .put_table_stride(cur_block, table_addr, default_stride, stride);
        }
        Ok(stride)
    }

    /// Resolves both the read-only buffer device address (`+16`) and element
    /// stride (`+24`) for a table load in a single `ptr_check_admits` call.
    pub(crate) fn resolve_table_load_and_stride(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        default_stride: Id,
    ) -> Result<(Id, Id), Error> {
        let cur_block = b.current_label();
        let cacheable = table_addr.dynamic.is_none() && table_addr.register.is_none();
        if cacheable
            && let (Some(addr), Some(stride)) = (
                self.addr_cache.get_table_load(cur_block, table_addr),
                self.addr_cache
                    .get_table_stride(cur_block, table_addr, default_stride),
            )
        {
            return Ok((addr, stride));
        }
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let u64_ = b.int(64, false);
        let ret_ty = b.struct_of(&[u64_, self.types.u32_]);
        let fn_id = *self
            .helpers
            .resolve_load_stride
            .get_or_insert_with(|| b.id());
        let pair = b.call(ret_ty, fn_id, &[table_u64, table_off, default_stride]);
        let addr = b.composite_extract(u64_, pair, 0);
        let stride = b.composite_extract(self.types.u32_, pair, 1);
        if cacheable {
            self.addr_cache.put_table_load(cur_block, table_addr, addr);
            self.addr_cache
                .put_table_stride(cur_block, table_addr, default_stride, stride);
        }
        Ok((addr, stride))
    }

    /// Emits the body of the per-module `resolve_table_stride` helper `OpFunction`.
    fn emit_resolve_stride_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let u64_ = b.int(64, false);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "resolve_table_stride",
            self.types.u32_,
            &[u64_, self.types.u32_, self.types.u32_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off, default_stride] = [params[0], params[1], params[2]];
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let zero32 = b.constant_u32(0);
        let out_var = self.new_variable(b, self.types.u32_);
        b.store(out_var, default_stride);

        let live = b.uge(self.types.bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                // Reads tag at +0 and stamped stride at +24 (28 bytes total).
                let inside = self.ptr_check_admits(b, check, table_u64, table_off, 28);
                b.logical_and(self.types.bool_, live, inside)
            }
        };
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        let merge_block = b.at(merge_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(self.types.u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);
        let off24 = b.constant_u32(SLOT_STRIDE_OFFSET);
        let at24 = b.iadd(self.types.u32_, table_off, off24);
        let stride_ptr = self.dword_pointer(b, base, at24, 0);
        let stride = b.load_aligned(self.types.u32_, stride_ptr, DWORD);
        let nonzero = b.inotequal(self.types.bool_, stride, zero32);
        let use_stamped = b.logical_and(self.types.bool_, is_view, nonzero);
        let chosen = b.select(self.types.u32_, use_stamped, stride, default_stride);
        b.store(out_var, chosen);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(self.types.u32_, out_var);
        b.return_value(result);
        b.end_function(function);
    }

    /// Emits the body of the per-module `resolve_table_address` helper `OpFunction`.
    pub(super) fn emit_resolve_table_fn(&mut self, b: &mut Builder, fn_id: Id, bounded: bool) {
        let u64_ = b.int(64, false);
        let (function, params) = b.function_with_params_at(
            fn_id,
            if bounded { "resolve_table_bounded" } else { "resolve_table_address" },
            u64_,
            &[u64_, self.types.u32_, self.types.bool_, self.types.u32_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off, allow_fallback, access_end] =
            [params[0], params[1], params[2], params[3]];
        let zero64 = b.constant_u64(0);
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let zero32 = b.constant_u32(0);
        let out_var = self.new_variable(b, u64_);
        b.store(out_var, zero64);

        let live = b.uge(self.types.bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                // Reads tag (+0), byte_len (+12), and dev_addr (+16..+24).
                let inside = self.ptr_check_admits(b, check, table_u64, table_off, 24);
                b.logical_and(self.types.bool_, live, inside)
            }
        };
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        let merge_block = b.at(merge_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(self.types.u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);
        let off12 = b.constant_u32(SLOT_BYTE_LEN_OFFSET);
        let at12 = b.iadd(self.types.u32_, table_off, off12);
        let len_ptr = self.dword_pointer(b, base, at12, 0);
        let byte_len = b.load_aligned(self.types.u32_, len_ptr, DWORD);
        let off16 = b.constant_u32(SLOT_DEV_ADDR_OFFSET);
        let at = b.iadd(self.types.u32_, table_off, off16);
        let base_idx = self.dword_index(b, at);
        let lo_ptr = self.dword_pointer_at(b, base, base_idx, 0);
        let hi_ptr = self.dword_pointer_at(b, base, base_idx, 1);
        let lo = b.load_aligned(self.types.u32_, lo_ptr, DWORD);
        let hi = b.load_aligned(self.types.u32_, hi_ptr, DWORD);
        let lo64 = b.uconvert(u64_, lo);
        let hi64 = b.uconvert(u64_, hi);
        let shift = b.constant_u64(32);
        let hi_shifted = b.shift_left(u64_, hi64, shift);
        let dev_addr = b.bitwise_or(u64_, lo64, hi_shifted);
        // For stores/atomics (`!allow_fallback`), discard writes past `byte_len`
        // (when `byte_len != 0`) or with wrapped/zero `access_end`.
        let no_len = b.iequal(self.types.bool_, byte_len, zero32);
        let end_nz = b.inotequal(self.types.bool_, access_end, zero32);
        let within = b.ule(self.types.bool_, access_end, byte_len);
        let len_ok = b.logical_or(self.types.bool_, no_len, within);
        let store_in_bounds = b.logical_and(self.types.bool_, end_nz, len_ok);
        let bounds_ok = if bounded { store_in_bounds } else { b.logical_or(self.types.bool_, allow_fallback, store_in_bounds) };
        let bounded_dev = b.select(u64_, bounds_ok, dev_addr, zero64);
        let fallback_addr = b.select(u64_, allow_fallback, table_u64, zero64);
        let chosen = b.select(u64_, is_view, bounded_dev, fallback_addr);
        b.store(out_var, chosen);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(u64_, out_var);
        b.return_value(result);
        b.end_function(function);
    }

    /// Emits whichever helper functions `main` called, after `main` ends.
    pub(crate) fn emit_helper_functions(&mut self, b: &mut Builder) {
        // Emit guarded_load / guarded_store first because their bodies may
        // lazily request `admits` and `refused` helpers.
        let loads = self.helpers.guarded_load;
        for (idx, maybe_id) in loads.into_iter().enumerate() {
            if let Some(id) = maybe_id {
                self.emit_guarded_load_fn(b, id, (idx + 1) as u8);
            }
        }
        if let Some(id) = self.helpers.guarded_load_8 {
            self.emit_guarded_load_fn(b, id, 8);
        }
        if let Some(id) = self.helpers.guarded_load_16 {
            self.emit_guarded_load_fn(b, id, 16);
        }
        let stores = self.helpers.guarded_store;
        for (idx, maybe_id) in stores.into_iter().enumerate() {
            if let Some(id) = maybe_id {
                self.emit_guarded_store_fn(b, id, (idx + 1) as u8);
            }
        }
        if let Some(id) = self.helpers.resolve_table {
            self.emit_resolve_table_fn(b, id, false);
        }
        if let Some(id) = self.helpers.resolve_bounded {
            self.emit_resolve_table_fn(b, id, true);
        }
        if let Some(id) = self.helpers.resolve_stride {
            self.emit_resolve_stride_fn(b, id);
        }
        if let Some(id) = self.helpers.resolve_load_stride {
            self.emit_resolve_load_stride_fn(b, id);
        }
        self.emit_resolve_write_fn(b);
        if let Some(id) = self.helpers.texbuf {
            self.emit_texbuf_fn(b, id);
        }
        let helpers = self.helpers;
        if let Some(id) = helpers.admits {
            self.emit_ptr_check_admits_fn(b, id);
        }
        if let Some(id) = helpers.search {
            self.emit_ptr_check_search_fn(b, id);
        }
        if let Some(id) = helpers.refused {
            self.emit_ptr_check_refused_fn(b, id);
        }
        self.decls_at = None;
    }

    /// Reads `n` dwords from `base_u64 + offset` into `dst(0..n)`, storing
    /// zero when `base_u64` is null or refused by `VICTORY_PTR_CHECK`.
    pub(crate) fn guarded_load_u64(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        if matches!(n, 8 | 16) {
            let ret_ty = self.guarded_load_ret_ty(b, n);
            let slot = if n == 8 {
                &mut self.helpers.guarded_load_8
            } else {
                &mut self.helpers.guarded_load_16
            };
            let fn_id = *slot.get_or_insert_with(|| b.id());
            let result = b.call(ret_ty, fn_id, &[base_u64, offset]);
            for k in 0..n {
                let elem = b.composite_extract(self.types.i32_, result, u32::from(k));
                self.store_i32(b, dst(k), elem);
            }
            return Ok(());
        }
        let mut chunk = 0u8;
        while chunk < n {
            let take = (n - chunk).min(4);
            let chunk_off = if chunk == 0 {
                offset
            } else {
                let delta = b.constant_u32(u32::from(chunk) * DWORD);
                b.iadd(self.types.u32_, offset, delta)
            };
            let ret_ty = self.guarded_load_ret_ty(b, take);
            let fn_id = *self.helpers.guarded_load[usize::from(take - 1)]
                .get_or_insert_with(|| b.id());
            let result = b.call(ret_ty, fn_id, &[base_u64, chunk_off]);
            if take == 1 {
                self.store_i32(b, dst(chunk), result);
            } else {
                for k in 0..take {
                    let elem = b.composite_extract(self.types.i32_, result, u32::from(k));
                    self.store_i32(b, dst(chunk + k), elem);
                }
            }
            chunk += take;
        }
        Ok(())
    }

    /// Reads `n` dwords from `address` + `offset` into `dst(0..n)`.
    pub(crate) fn guarded_load(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: Address,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let slot = self.base_address(b, inst, address)?;
        self.guarded_load_u64(b, slot, offset, n, dst)
    }

    /// Writes `values` (already bitcast to `u32`) to `base_u64 + offset`,
    /// skipping the store when `base_u64` is null or refused by `VICTORY_PTR_CHECK`.
    pub(crate) fn guarded_store_u64(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        offset: Id,
        values: &[Id],
    ) -> Result<(), Error> {
        let mut chunk = 0usize;
        while chunk < values.len() {
            let take = (values.len() - chunk).min(4);
            let chunk_off = if chunk == 0 {
                offset
            } else {
                let delta = b.constant_u32((chunk as u32) * DWORD);
                b.iadd(self.types.u32_, offset, delta)
            };
            let fn_id = *self.helpers.guarded_store[take - 1].get_or_insert_with(|| b.id());
            let mut args = [base_u64; 6];
            args[0] = base_u64;
            args[1] = chunk_off;
            for (k, &v) in values[chunk..chunk + take].iter().enumerate() {
                args[2 + k] = v;
            }
            let void = b.void();
            let _ = b.call(void, fn_id, &args[..2 + take]);
            chunk += take;
        }
        Ok(())
    }

    /// Writes `values` (already bitcast to `u32`) to `address` + `offset`.
    pub(crate) fn guarded_store(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: Address,
        offset: Id,
        values: &[Id],
    ) -> Result<(), Error> {
        let slot = self.base_address(b, inst, address)?;
        self.guarded_store_u64(b, slot, offset, values)
    }
}
