//! Null-address guards for `PhysicalStorageBuffer` loads and stores.
//!
//! A root parameter the title has not set holds `0` in the descriptor block.
//! Converting `0` with `OpConvertUToPtr` and dereferencing it faults the GPU's
//! MMU with no validation message and hangs the queue. Guarding every physical
//! access on `slot != 0` matches the console's rule (an unbound buffer reads as
//! zero and discards writes) without risking a lost device.

use victory_shader::ir::Reg;
use victory_shader::resource::Address;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::Id;

use super::Emitter;
use crate::Error;

/// Alignment of a 32-bit dword access.
const DWORD: u32 = 4;

impl<'a> Emitter<'a> {
    /// Reads `n` dwords from `address` + `offset` into `dst(0..n)`, storing
    /// zero when the root parameter holds a null device address.
    pub(crate) fn guarded_load(
        &mut self,
        b: &mut Builder,
        address: Address,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let slot = self.base_address(b, address)?;
        let zero64 = b.constant_u64(0);
        let ok = b.inotequal(self.types.bool_, slot, zero64);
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
        let base = b.convert_u_to_ptr(ptr_ty, slot);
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

    /// Writes `values` (already bitcast to `u32`) to `address` + `offset`,
    /// skipping the store when the root parameter holds a null device address.
    pub(crate) fn guarded_store(
        &mut self,
        b: &mut Builder,
        address: Address,
        offset: Id,
        values: &[Id],
    ) -> Result<(), Error> {
        let slot = self.base_address(b, address)?;
        let zero64 = b.constant_u64(0);
        let ok = b.inotequal(self.types.bool_, slot, zero64);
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
        let base = b.convert_u_to_ptr(ptr_ty, slot);
        for (k, &bits) in values.iter().enumerate() {
            let ptr = self.dword_pointer(b, base, offset, k as u8);
            b.store_aligned(ptr, bits, DWORD);
        }
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        Ok(())
    }
}
