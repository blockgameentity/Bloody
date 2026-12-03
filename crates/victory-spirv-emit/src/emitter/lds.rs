//! LDS: the workgroup's shared memory, and the instructions that use it.
//!
//! The console's LDS is a byte-addressed scratch space per workgroup, and
//! Vulkan's `Workgroup` storage class is exactly that, so one `Workgroup`
//! variable holds it and an access indexes it by the address's dword index.
//!
//! It lives apart from `memory.rs` because everything here is workgroup-local
//! while everything there is addressed through a device address: the two share
//! no operand, no address form and no failure, and this file was over the line
//! cap with the LDS arms in it.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::lds_rmw::ds_rmw;
use super::names::{ReadValue, dwords};
use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// LDS: the workgroup's shared memory, one `Workgroup` variable.
    ///
    /// The console's LDS is a byte-addressed scratch space per workgroup.
    /// Vulkan's `Workgroup` storage class is exactly that, so the variable is
    /// a runtime array of dwords and an access indexes it by the address's
    /// dword index.
    pub(crate) fn ds(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        // `ds_swizzle_b32` is a cross-lane read of one VGPR, with the
        // permutation in the instruction's 16-bit immediate rather than in a
        // control register. Its source is the `addr` operand, not a `data`
        // one, because the encoding reuses that field for the value.
        if name == "ds_swizzle_b32" {
            let pattern = u16::from(*offset0) | u16::from(*offset1) << 8;
            let Some(source) = *addr else {
                return Err(unsupported(inst));
            };
            let Some(Operand::Vector { reg: source_reg, .. }) = Some(source) else {
                return Err(unsupported(inst));
            };
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(source_reg))) else {
                return Err(unsupported(inst));
            };
            let Some(lane) = self.lane_index(b).ok() else {
                return Err(unsupported(inst));
            };
            let u32_ = self.types.u32_;
            // `0x80xx`: the low byte holds four 2-bit lane selectors, applied
            // within each quad — the same permutation DPP's `quad_perm` names.
            // Otherwise bitmask mode (below), `((lane & and) | or) ^ xor`
            // inside the lane's group of 32.
            // Every lane of a quad reads one of its four lanes, so the index
            // is the quad's base with the selected lane in the low two bits.
            let base = {
                let mask = b.constant_u32(!3u32);
                b.bitwise_and(u32_, lane, mask)
            };
            let index = if pattern & 0x8000 != 0 {
                let quad = {
                    let mask = b.constant_u32(3);
                    b.bitwise_and(u32_, lane, mask)
                };
                let two = b.constant_u32(2);
                let by = b.imul(u32_, quad, two);
                let selectors = b.constant_u32(u32::from(pattern & 0xFF));
                let shifted = b.shift_right_logical(u32_, selectors, by);
                let three = b.constant_u32(3);
                let picked = b.bitwise_and(u32_, shifted, three);
                b.bitwise_or(u32_, picked, base)
            } else {
                // Bitmask mode: `and = offset[4:0]`, `or = offset[9:5]`,
                // `xor = offset[14:10]`, applied to the lane's index inside
                // its group of 32; the group itself is kept.
                let and = b.constant_u32(u32::from(pattern & 0x1F));
                let or = b.constant_u32(u32::from(pattern >> 5 & 0x1F));
                let xor = b.constant_u32(u32::from(pattern >> 10 & 0x1F));
                let kept = b.bitwise_and(u32_, lane, and);
                let set = b.bitwise_or(u32_, kept, or);
                let flipped = b.bitwise_xor(u32_, set, xor);
                let group = b.constant_u32(!0x1Fu32);
                let group_base = b.bitwise_and(u32_, lane, group);
                b.bitwise_or(u32_, group_base, flipped)
            };
            let group = b.constant_u32(super::dpp::SUBGROUP);
            let shuffled = b.group_shuffle(self.types.i32_, group, value, index);
            let Some(Operand::Vector { reg: dst_reg, .. }) = *dst else {
                return Err(unsupported(inst));
            };
            self.store_i32(b, Reg::V(dst_reg), shuffled);
            return Ok(());
        }
        // `ds_write2_b32` / `ds_write2st64_b32`: two dwords, at `offset0` and
        // `offset1`, each written by its own store. The `st64` form expresses
        // both offsets in units of 64 dwords.
        if name.starts_with("ds_write2") {
            let Fields::Ds {
                data,
                offset0,
                offset1,
                addr,
                ..
            } = &inst.fields
            else {
                return Err(unsupported(inst));
            };
            let scale = if name.contains("st64") { 64u32 } else { 1 };
            let shared = self.shared_memory(b);
            let base = self.ds_address(b, inst, *addr, 0)?;
            let ptr_ty = b.pointer(StorageClass::Workgroup, self.types.u32_);
            for (k, offset) in [*offset0, *offset1].into_iter().enumerate() {
                let Some(Operand::Vector { reg, .. }) = data.get(k).copied() else {
                    return Err(unsupported(inst));
                };
                let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(reg))) else {
                    return Err(unsupported(inst));
                };
                let bits = b.bitcast(self.types.u32_, value);
                let add = b.constant_u32(u32::from(offset) * scale);
                let at = b.iadd(self.types.u32_, base, add);
                let ptr = b.access_chain(ptr_ty, shared, &[at]);
                b.store(ptr, bits);
            }
            return Ok(());
        }
        // `ds_read2_b32` / `ds_read2st64_b32`: the same two offsets, read into
        // `dst` and `dst + 1`.
        if name.starts_with("ds_read2") {
            let Fields::Ds {
                dst,
                offset0,
                offset1,
                addr,
                ..
            } = &inst.fields
            else {
                return Err(unsupported(inst));
            };
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err(unsupported(inst));
            };
            let scale = if name.contains("st64") { 64u32 } else { 1 };
            let shared = self.shared_memory(b);
            let base = self.ds_address(b, inst, *addr, 0)?;
            let ptr_ty = b.pointer(StorageClass::Workgroup, self.types.u32_);
            for (k, offset) in [*offset0, *offset1].into_iter().enumerate() {
                let add = b.constant_u32(u32::from(offset) * scale);
                let at = b.iadd(self.types.u32_, base, add);
                let ptr = b.access_chain(ptr_ty, shared, &[at]);
                let value = b.load(self.types.u32_, ptr);
                let bits = b.bitcast(self.types.i32_, value);
                self.store_i32(b, Reg::V(reg.wrapping_add(k as u8)), bits);
            }
            return Ok(());
        }
        // `ds_cmpst_[rtn_]b32 vdst, vaddr, data0, data1` (RDNA2 ISA):
        // `tmp = MEM[addr]; MEM[addr] = (tmp == data0) ? data1 : tmp;
        // vdst = tmp`. `data0` is the compare value and `data1` the new one,
        // which is `OpAtomicCompareExchange`'s comparator and value; it
        // returns the old content either way.
        if matches!(name, "ds_cmpst_rtn_b32" | "ds_cmpst_b32") {
            let [Operand::Vector { reg: compare, .. }, Operand::Vector { reg: new, .. }] = data[..]
            else {
                return Err(unsupported(inst));
            };
            let shared = self.shared_memory(b);
            let at = self.ds_address(b, inst, *addr, *offset0)?;
            let ptr_ty = b.pointer(StorageClass::Workgroup, self.types.u32_);
            let ptr = b.access_chain(ptr_ty, shared, &[at]);
            let mut compare_new = [0; 2];
            for (slot, reg) in compare_new.iter_mut().zip([compare, new]) {
                let value = self.load_i32(b, self.read_value(inst, Reg::V(reg)));
                let value = value.ok_or_else(|| unsupported(inst))?;
                *slot = b.bitcast(self.types.u32_, value).0;
            }
            // Scope and semantics are ids of constants, not literals.
            let scope = b.constant_u32(2).0;
            let relaxed = b.constant_u32(0).0;
            let old = b.atomic_compare_exchange(
                self.types.u32_,
                ptr,
                scope,
                relaxed,
                relaxed,
                Id(compare_new[1]),
                Id(compare_new[0]),
            );
            if let Some(Operand::Vector { reg, .. }) = *dst {
                let bits = b.bitcast(self.types.i32_, old);
                self.store_i32(b, Reg::V(reg), bits);
            }
            return Ok(());
        }
        // The read-modify-write forms: `ds_add_u32` adds a lane's dword into
        // LDS, `ds_add_rtn_u32` does the same and reads the *old* value back.
        // One load, one operation, one store, which is what the console does
        // (LDS ops are per-lane, not atomics).
        if let Some((operation, rtn)) = ds_rmw(name) {
            let Fields::Ds { dst, data, .. } = &inst.fields else {
                return Err(unsupported(inst));
            };
            let shared = self.shared_memory(b);
            let at = self.ds_address(b, inst, *addr, *offset0)?;
            let ptr_ty = b.pointer(StorageClass::Workgroup, self.types.u32_);
            let ptr = b.access_chain(ptr_ty, shared, &[at]);
            let old = b.load(self.types.u32_, ptr);
            let Some(Operand::Vector { reg, .. }) = data.first().copied() else {
                return Err(unsupported(inst));
            };
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(reg))) else {
                return Err(unsupported(inst));
            };
            let value = b.bitcast(self.types.u32_, value);
            let fresh = self.ds_combine(b, operation, old, value)?;
            b.store(ptr, fresh);
            if rtn {
                let Some(Operand::Vector { reg, .. }) = *dst else {
                    return Err(unsupported(inst));
                };
                let bits = b.bitcast(self.types.i32_, old);
                self.store_i32(b, Reg::V(reg), bits);
            }
            return Ok(());
        }
        let storing = name.starts_with("ds_write");
        let n = dwords(name).ok_or_else(|| unsupported(inst))?;
        let shared = self.shared_memory(b);
        let at = self.ds_address(b, inst, *addr, *offset0)?;
        let ptr_ty = b.pointer(StorageClass::Workgroup, self.types.u32_);
        for k in 0..n {
            let index = if k == 0 {
                at
            } else {
                let step = b.constant_u32(u32::from(k));
                b.iadd(self.types.u32_, at, step)
            };
            let ptr = b.access_chain(ptr_ty, shared, &[index]);
            if storing {
                let Some(Operand::Vector { reg, .. }) = data.first().copied() else {
                    return Err(unsupported(inst));
                };
                let value = self.load_i32(b, self.read_value(inst, Reg::V(reg.wrapping_add(k))));
                let Some(value) = value else {
                    return Err(unsupported(inst));
                };
                let bits = b.bitcast(self.types.u32_, value);
                b.store(ptr, bits);
            } else {
                let Some(Operand::Vector { reg, .. }) = *dst else {
                    return Err(unsupported(inst));
                };
                let value = b.load(self.types.u32_, ptr);
                let bits = b.bitcast(self.types.i32_, value);
                self.store_i32(b, Reg::V(reg.wrapping_add(k)), bits);
            }
        }
        Ok(())
    }

    /// An LDS address as a `u32` dword index: the immediate offset plus what
    /// the lane computed.
    fn ds_address(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: Option<Operand>,
        offset: u8,
    ) -> Result<Id, Error> {
        let mut at = b.constant_i32(i32::from(offset));
        if let Some(Operand::Vector { reg, .. }) = addr {
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(reg))) else {
                return Err(unsupported(inst));
            };
            at = b.iadd(self.types.i32_, value, at);
        }
        // The address was computed as `i32` and the array indexes it as `u32`:
        // the same 32 bits, so this is a bitcast, not `OpUConvert` (which
        // `spirv-val` refuses when its operand is the same width: "Expected
        // input to have different bit width from Result Type: UConvert").
        Ok(b.bitcast(self.types.u32_, at))
    }
}
