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
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::Id;

use super::Emitter;
use crate::Error;

/// Alignment of a 32-bit dword access.
const DWORD: u32 = 4;

/// Maximum clamped byte offset within an imported range.
const IMPORT_SPAN: u32 = 64 * 1024 * 1024;

/// Byte offset inside each 32-byte descriptor slot where `victory-gpu` writes
/// the resolved 64-bit Vulkan device address of the view's underlying buffer.
const SLOT_DEV_ADDR_OFFSET: u32 = 16;

/// Magic tag (`"vVIE"`, `0x4549_5676`) written at byte `+0` of every 32-byte
/// descriptor slot. Checking this before reading `+16` prevents non-table root
/// buffers from having their payload bytes dereferenced as 64-bit pointers.
const VIEW_TAG: u32 = 0x4549_5676;

impl<'a> Emitter<'a> {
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
        if imm != 0 {
            let add = b.constant_u32(imm as u32);
            offset = b.iadd(self.types.u32_, offset, add);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: 125, .. } | Operand::Const(128)
        ) {
            let bits = self.bits_of(b, inst, soffset);
            let add = b.bitcast(self.types.u32_, bits);
            offset = b.iadd(self.types.u32_, offset, add);
        }
        let ceiling = b.constant_u32(IMPORT_SPAN);
        let over = b.ugt(self.types.bool_, offset, ceiling);
        b.select(self.types.u32_, over, ceiling, offset)
    }
    /// Reads the 64-bit buffer device address stored at `table_addr + 16`,
    /// returning `0` if the table's root parameter is null.
    pub(crate) fn resolve_table_address(
        &mut self,
        b: &mut Builder,
        table_addr: Address,
    ) -> Result<Id, Error> {
        let table_u64 = self.base_address(b, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let u64_ = b.int(64, false);
        let zero64 = b.constant_u64(0);
        let out_var = self.new_variable(b, u64_);
        b.store(out_var, zero64);

        let ok = b.inotequal(self.types.bool_, table_u64, zero64);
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
        let base = b.convert_u_to_ptr(ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(self.types.u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);
        let off16 = b.constant_u32(SLOT_DEV_ADDR_OFFSET);
        let at = b.iadd(self.types.u32_, table_off, off16);
        let lo_ptr = self.dword_pointer(b, base, at, 0);
        let hi_ptr = self.dword_pointer(b, base, at, 1);
        let lo = b.load_aligned(self.types.u32_, lo_ptr, DWORD);
        let hi = b.load_aligned(self.types.u32_, hi_ptr, DWORD);
        let lo64 = b.uconvert(u64_, lo);
        let hi64 = b.uconvert(u64_, hi);
        let shift = b.constant_u64(32);
        let hi_shifted = b.shift_left(u64_, hi64, shift);
        let dev_addr = b.bitwise_or(u64_, lo64, hi_shifted);
        let chosen = b.select(u64_, is_view, dev_addr, table_u64);
        b.store(out_var, chosen);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        Ok(b.load(u64_, out_var))
    }

    /// Reads `n` dwords from `base_u64 + offset` into `dst(0..n)`, storing
    /// zero when `base_u64` is null.
    pub(crate) fn guarded_load_u64(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let zero64 = b.constant_u64(0);
        let ok = b.inotequal(self.types.bool_, base_u64, zero64);
        let then_label = b.reserve_label().label;
        let else_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        let else_block = b.at(else_label);
        let merge_block = b.at(merge_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, else_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = b.convert_u_to_ptr(ptr_ty, base_u64);
        for k in 0..n {
            let ptr = self.dword_pointer(b, base, offset, k);
            let value = b.load_aligned(self.types.u32_, ptr, DWORD);
            let bits = b.bitcast(self.types.i32_, value);
            self.store_i32(b, dst(k), bits);
        }
        b.branch(merge_block);

        b.label(else_label);
        self.block = else_label;
        let zero = b.constant_i32(0);
        for k in 0..n {
            self.store_i32(b, dst(k), zero);
        }
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        Ok(())
    }

    /// Reads `n` dwords from `address` + `offset` into `dst(0..n)`.
    pub(crate) fn guarded_load(
        &mut self,
        b: &mut Builder,
        address: Address,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let slot = self.base_address(b, address)?;
        self.guarded_load_u64(b, slot, offset, n, dst)
    }

    /// Writes `values` (already bitcast to `u32`) to `base_u64 + offset`,
    /// skipping the store when `base_u64` is null.
    pub(crate) fn guarded_store_u64(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        offset: Id,
        values: &[Id],
    ) -> Result<(), Error> {
        let zero64 = b.constant_u64(0);
        let ok = b.inotequal(self.types.bool_, base_u64, zero64);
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
        let base = b.convert_u_to_ptr(ptr_ty, base_u64);
        for (k, &bits) in values.iter().enumerate() {
            let ptr = self.dword_pointer(b, base, offset, k as u8);
            b.store_aligned(ptr, bits, DWORD);
        }
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        Ok(())
    }

    /// Writes `values` (already bitcast to `u32`) to `address` + `offset`.
    pub(crate) fn guarded_store(
        &mut self,
        b: &mut Builder,
        address: Address,
        offset: Id,
        values: &[Id],
    ) -> Result<(), Error> {
        let slot = self.base_address(b, address)?;
        self.guarded_store_u64(b, slot, offset, values)
    }
}
