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
use victory_spirv::module::Id;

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
            let table = super::lane_native::swizzle_table(pattern);
            if let Some(read) = self.swizzle_native_ok(&table).then_some(()).and_then(|()| self.lane_native(b, value, &table)) {
                let Some(Operand::Vector { reg: dst_reg, .. }) = *dst else {
                    return Err(unsupported(inst));
                };
                self.store_i32(b, Reg::V(dst_reg), read);
                return Ok(());
            }
            if let Some(read) = self.quad_swizzle(b, value, &table) {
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
            let own = b.bitcast(u32_, lane);
            let shuffled = self.shuffle_from_exec(b, value, index, own);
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
            let (u32_, _i32_) = (self.types.u32_, self.types.i32_);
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
            let shuffled = self.shuffle_from_exec(b, value, index, lane);
            self.store_i32(b, Reg::V(dst_reg), shuffled);
            return Ok(());
        }
        self.ds_memory(b, inst)
    }

    /// The `ds_swizzle_b32` / `ds_bpermute_b32` read of `value` from subgroup
    /// lane `index`: 0 when that lane is outside EXEC, as the ISA has both
    /// (`thread_valid[j] ? data[j] : 0`; bpermute: "EXEC is applied to the
    /// source VGPR reads"). A guarded instruction runs inside `if (lane in
    /// EXEC)`, so the invocations running it are the lanes in EXEC: a ballot of
    /// `true` there is EXEC, and a shuffle from a lane outside it is undefined
    /// in SPIR-V (the register's stale contents on NVIDIA; a thread index in
    /// `CS_AlphTransmissionPrefilterMip` at the image's edge). Ported from vodka
    /// (GPL-3.0, `larp-shader` `Rules::swizzle_exec`, there per program), here
    /// for every program; `VICTORY_SWIZZLE_EXEC=0` = the plain shuffle.
    ///
    /// A lane whose source is outside EXEC shuffles from itself (`own`, its
    /// subgroup lane) and takes 0, so no invocation reads an inactive one.
    pub(super) fn shuffle_from_exec(&mut self, b: &mut Builder, value: Id, index: Id, own: Id) -> Id {
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        if !swizzle_exec() {
            return b.group_shuffle(i32_, group, value, index);
        }
        let on = self.source_in_exec(b, index);
        let from = b.select(u32_, on, index, own);
        let shuffled = b.group_shuffle(i32_, group, value, from);
        let zero = b.constant_i32(0);
        b.select(i32_, on, shuffled, zero)
    }

    /// True where subgroup lane `index` (a `u32`) is in EXEC: inside a guarded
    /// instruction a ballot of `true` is EXEC ([`Self::shuffle_from_exec`]).
    fn source_in_exec(&mut self, b: &mut Builder, index: Id) -> Id {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let ballot = self.exec_ballot(b);
        // A subgroup has at most 64 invocations: the bit is in `.x` or `.y`.
        let x = b.composite_extract(u32_, ballot, 0);
        let y = b.composite_extract(u32_, ballot, 1);
        let thirty_two = b.constant_u32(32);
        let low_word = b.ult(bool_, index, thirty_two);
        let word = b.select(u32_, low_word, x, y);
        let low = b.constant_u32(31);
        let bit_at = b.bitwise_and(u32_, index, low);
        let moved = b.shift_right_logical(u32_, word, bit_at);
        let one = b.constant_u32(1);
        let bit = b.bitwise_and(u32_, moved, one);
        let zero_u = b.constant_u32(0);
        b.inotequal(bool_, bit, zero_u)
    }

    /// Whether a `ds_swizzle_b32` of pattern table `t` may take `lane_native`'s
    /// xor / quad-broadcast form: only when no source can be outside EXEC
    /// (`Identity`) or the EXEC rule is off. Under the rule the general path
    /// picks the source lane first ([`Self::shuffle_from_exec`]), so no
    /// invocation reads an inactive one (a shuffle of it is undefined).
    fn swizzle_native_ok(&self, t: &super::lane_native::Table) -> bool {
        use super::lane_native::{Shape, classify};
        !swizzle_exec() || matches!(classify(t), Some(Shape::Identity))
    }
}

/// `VICTORY_SWIZZLE_EXEC` (on unless `0`): cross-lane LDS reads from a lane
/// outside EXEC give 0 ([`Emitter::shuffle_from_exec`]).
pub(crate) fn swizzle_exec() -> bool {
    std::env::var_os("VICTORY_SWIZZLE_EXEC").is_none_or(|v| v != "0")
}
