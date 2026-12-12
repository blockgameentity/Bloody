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

use super::names::ReadValue;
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
            let Some(Operand::Vector {
                reg: source_reg, ..
            }) = Some(source)
            else {
                return Err(unsupported(inst));
            };
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(source_reg))) else {
                return Err(unsupported(inst));
            };
            if let Some(read) = self.lane_native(b, value, &super::lane_native::swizzle_table(pattern)) {
                let Some(Operand::Vector { reg: dst_reg, .. }) = *dst else {
                    return Err(unsupported(inst));
                };
                self.store_i32(b, Reg::V(dst_reg), read);
                return Ok(());
            }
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
        // `ds_bpermute_b32 vdst, vaddr, vdata`: a backward permute, each lane
        // reading `vdata` from the lane its own address names (the address
        // over four, plus the immediate offset over four). RDNA permutes
        // within each half of 32 lanes, which is a shuffle with the group of
        // 32 kept.
        if name == "ds_bpermute_b32" {
            let (
                Some(Operand::Vector { reg: address, .. }),
                Some(Operand::Vector { reg: source, .. }),
            ) = (*addr, data.first().copied())
            else {
                return Err(unsupported(inst));
            };
            let Some(Operand::Vector { reg: dst_reg, .. }) = *dst else {
                return Err(unsupported(inst));
            };
            let (u32_, i32_) = (self.types.u32_, self.types.i32_);
            let lane = self.lane_index(b)?;
            let lane = b.bitcast(u32_, lane);
            let Some(wanted) = self.load_i32(b, self.read_value(inst, Reg::V(address))) else {
                return Err(unsupported(inst));
            };
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(source))) else {
                return Err(unsupported(inst));
            };
            let wanted = b.bitcast(u32_, wanted);
            let offset = b.constant_u32(u32::from(*offset0) | u32::from(*offset1) << 8);
            let byte = b.iadd(u32_, wanted, offset);
            let two = b.constant_u32(2);
            let index = b.shift_right_logical(u32_, byte, two);
            let within = b.constant_u32(31);
            let index = b.bitwise_and(u32_, index, within);
            let group = b.constant_u32(!0x1F);
            let group_base = b.bitwise_and(u32_, lane, group);
            let index = b.bitwise_or(u32_, group_base, index);
            let scope = b.constant_u32(super::dpp::SUBGROUP);
            let shuffled = b.group_shuffle(i32_, scope, value, index);
            self.store_i32(b, Reg::V(dst_reg), shuffled);
            return Ok(());
        }
        self.ds_memory(b, inst)
    }
}
