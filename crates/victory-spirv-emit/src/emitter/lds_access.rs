//! LDS reads and writes, byte addressed.
//!
//! The address a `ds_*` instruction names is a *byte* address: the lane's
//! VGPR plus the instruction's immediate offset, in bytes. One `Workgroup`
//! array of dwords holds the memory, so a dword access indexes it by the
//! address over four, and a byte or half access reads or writes its part of
//! that dword (a write is two atomics, an `and` that clears the field and an
//! `or` that sets it, so neighbouring bytes written by other lanes survive).
//!
//! The offset of a single-address instruction is the 16 bits of `offset1:offset0`;
//! the two-address forms (`read2`, `write2`) read them as two 8-bit offsets in
//! units of the element size (and, for `st64`, of 64 elements).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::lds_rmw::ds_rmw;
use super::names::{ReadValue, dwords};
use super::{Emitter, unsupported};
use crate::Error;

/// `Scope::Workgroup`.
const WORKGROUP: u32 = 2;

impl<'a> Emitter<'a> {
    /// The lane's byte address: its address register plus `offset`.
    fn lds_byte_address(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: Option<Operand>,
        offset: u32,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let mut at = b.constant_u32(offset);
        self.lds_known = if matches!(addr, Some(Operand::Vector { .. })) { None } else { Some(offset) };
        if let Some(Operand::Vector { reg, .. }) = addr {
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(reg))) else {
                return Err(unsupported(inst));
            };
            let value = b.bitcast(u32_, value);
            at = b.iadd(u32_, value, at);
        }
        Ok(at)
    }

    /// A pointer to the LDS dword holding byte address `byte`, `extra` dwords on,
    /// and, under `VICTORY_LDS_EXACT`, the in-range flag (`None`: provably in
    /// range or unchecked). An out-of-range pointer is the spare dword past the
    /// allocation, so a store lands nowhere anyone reads; a load or an atomic's
    /// old value must go through [`Self::lds_gate`].
    fn lds_dword(&mut self, b: &mut Builder, byte: Id, extra: u32) -> (Id, Option<Id>) {
        let u32_ = self.types.u32_;
        let shared = self.shared_memory(b);
        let two = b.constant_u32(2);
        let mut index = b.shift_right_logical(u32_, byte, two);
        if extra != 0 {
            let step = b.constant_u32(extra);
            index = b.iadd(u32_, index, step);
        }
        let mut ok = None;
        let known = self.lds_known.map(|k| (k >> 2).saturating_add(extra));
        if let Some(bound) = super::lds_size::lds_bound(self.program) {
            if !known.is_some_and(|i| i < bound) {
                let limit = b.constant_u32(bound);
                let inside = b.ult(self.types.bool_, index, limit);
                index = b.select(u32_, inside, index, limit);
                ok = Some(inside);
            }
        } else if !known.is_some_and(|i| i < super::memory::LDS_DWORDS) {
            // The 64 KiB array (no size in the header, or `VICTORY_LDS_EXACT=0`) has
            // no spare dword: an address past it reads 0 (the console's answer) from
            // the last dword's place, and a store lands on the last dword rather than
            // outside the array. Before, the index went out unchecked: an address
            // register holding a float's bits (a lane the console keeps out of the
            // read, vodka's `idle_lds_reads`) indexed past the `Workgroup` variable,
            // which is undefined in SPIR-V and an "Out-Of-Range Address" on NVIDIA
            // with shader error reporting on.
            let last = b.constant_u32(super::memory::LDS_DWORDS - 1);
            let inside = b.ule(self.types.bool_, index, last);
            index = b.select(u32_, inside, index, last);
            ok = Some(inside);
        }
        let ptr_ty = b.pointer(StorageClass::Workgroup, u32_);
        (b.access_chain(ptr_ty, shared, &[index]), ok)
    }

    /// `value`, or 0 when the access was out of range (the console's answer).
    fn lds_gate(&mut self, b: &mut Builder, ok: Option<Id>, value: Id) -> Id {
        let Some(ok) = ok else { return value };
        let zero = b.constant_u32(0);
        b.select(self.types.u32_, ok, value, zero)
    }

    /// The `u32` a VGPR holds.
    fn vgpr_u32(&mut self, b: &mut Builder, inst: &Inst, reg: u8) -> Result<Id, Error> {
        let value = self.load_i32(b, self.read_value(inst, Reg::V(reg)));
        let value = value.ok_or_else(|| unsupported(inst))?;
        Ok(b.bitcast(self.types.u32_, value))
    }

    fn vgpr_of(operand: Option<Operand>, inst: &Inst) -> Result<u8, Error> {
        match operand {
            Some(Operand::Vector { reg, .. }) => Ok(reg),
            _ => Err(unsupported(inst)),
        }
    }

    /// Every LDS instruction but the cross-lane shuffles.
    pub(super) fn ds_memory(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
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
        // Vulkan's `Workgroup` storage class belongs to compute (and mesh and
        // task) stages: a vertex-stage program (a merged NGG stage) that
        // shares data between its lanes through LDS has no form here, and a
        // private copy per lane would be the wrong answer.
        if !matches!(self.stage(), super::Stage::Compute | super::Stage::Mesh) {
            return Err(Error::Unsupported {
                offset: inst.machine.offset,
                what: "LDS in a stage that is not compute or mesh",
            });
        }
        let name = inst.name();
        let (dst, addr) = (*dst, *addr);
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let wide_offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        // `read2` / `write2`: two elements at their own offsets.
        if name.starts_with("ds_read2") || name.starts_with("ds_write2") {
            let element: u32 = if name.ends_with("_b64") { 8 } else { 4 };
            let scale = element * if name.contains("st64") { 64 } else { 1 };
            let base = self.lds_byte_address(b, inst, addr, 0)?;
            let per = element / 4;
            for (k, offset) in [*offset0, *offset1].into_iter().enumerate() {
                let at = b.constant_u32(u32::from(offset) * scale);
                let byte = b.iadd(u32_, base, at);
                let known = self.lds_known;
                for d in 0..per {
                    self.lds_known = known.map(|k| k + u32::from(offset) * scale);
                    let (ptr, ok) = self.lds_dword(b, byte, d);
                    if name.starts_with("ds_read2") {
                        let reg = Self::vgpr_of(dst, inst)?;
                        let value = b.load(u32_, ptr);
                        let value = self.lds_gate(b, ok, value);
                        let bits = b.bitcast(i32_, value);
                        let slot = (k as u32 * per + d) as u8;
                        self.store_i32(b, Reg::V(reg.wrapping_add(slot)), bits);
                    } else {
                        let reg = Self::vgpr_of(data.get(k).copied(), inst)?;
                        let value = self.vgpr_u32(b, inst, reg.wrapping_add(d as u8))?;
                        b.store(ptr, value);
                    }
                }
            }
            return Ok(());
        }
        // `ds_cmpst_[rtn_]b32 vdst, vaddr, data0, data1` (RDNA2 ISA):
        // `tmp = MEM[addr]; MEM[addr] = (tmp == data0) ? data1 : tmp;
        // vdst = tmp`: `OpAtomicCompareExchange` with `data0` the comparator
        // and `data1` the new value, returning the old content either way.
        if matches!(name, "ds_cmpst_rtn_b32" | "ds_cmpst_b32") {
            let (
                Some(Operand::Vector { reg: compare, .. }),
                Some(Operand::Vector { reg: new, .. }),
            ) = (data.first().copied(), data.get(1).copied())
            else {
                return Err(unsupported(inst));
            };
            let byte = self.lds_byte_address(b, inst, addr, wide_offset)?;
            let (ptr, ok) = self.lds_dword(b, byte, 0);
            let compare = self.vgpr_u32(b, inst, compare)?;
            let new = self.vgpr_u32(b, inst, new)?;
            let scope = b.constant_u32(WORKGROUP).0;
            let relaxed = b.constant_u32(0).0;
            let old = b.atomic_compare_exchange(u32_, ptr, scope, relaxed, relaxed, new, compare);
            let old = self.lds_gate(b, ok, old);
            if let Some(Operand::Vector { reg, .. }) = dst {
                let bits = b.bitcast(i32_, old);
                self.store_i32(b, Reg::V(reg), bits);
            }
            return Ok(());
        }
        // The read-modify-writes.
        if let Some((operation, returns)) = ds_rmw(name) {
            let byte = self.lds_byte_address(b, inst, addr, wide_offset)?;
            let (ptr, ok) = self.lds_dword(b, byte, 0);
            let wanted = if operation.two_operands() { 2 } else { 1 };
            let mut values = Vec::with_capacity(wanted);
            for k in 0..wanted {
                let reg = Self::vgpr_of(data.get(k).copied(), inst)?;
                values.push(self.vgpr_u32(b, inst, reg)?);
            }
            let old = self.ds_atomic(b, operation, ptr, &values);
            let old = self.lds_gate(b, ok, old);
            if returns {
                let reg = Self::vgpr_of(dst, inst)?;
                let bits = b.bitcast(i32_, old);
                self.store_i32(b, Reg::V(reg), bits);
            }
            return Ok(());
        }
        // Bytes and halves of a dword. The `_d16` reads put the field in a half
        // of the register and keep the other (`_hi`: the upper); the `_d16_hi`
        // writes take their data from the upper half of the register.
        let hi = name.ends_with("_d16_hi");
        let d16 = hi || name.ends_with("_d16");
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        if let Some(bits) = sub {
            let byte = self.lds_byte_address(b, inst, addr, wide_offset)?;
            let (ptr, ok) = self.lds_dword(b, byte, 0);
            // The field's place in its dword: the address within the dword,
            // in bits (a half is two-byte aligned).
            let within = b.constant_u32(if bits == 8 { 3 } else { 2 });
            let lane_bits = b.bitwise_and(u32_, byte, within);
            let eight = b.constant_u32(8);
            let shift = b.imul(u32_, lane_bits, eight);
            let mask = b.constant_u32(if bits == 8 { 0xFF } else { 0xFFFF });
            if name.starts_with("ds_write") {
                let reg = Self::vgpr_of(data.first().copied(), inst)?;
                let value = self.vgpr_u32(b, inst, reg)?;
                let value = if hi {
                    let sixteen = b.constant_u32(16);
                    b.shift_right_logical(u32_, value, sixteen)
                } else {
                    value
                };
                let field = b.bitwise_and(u32_, value, mask);
                let placed = b.shift_left(u32_, field, shift);
                let field_mask = b.shift_left(u32_, mask, shift);
                let clear = b.bitwise_not(u32_, field_mask);
                let scope = b.constant_u32(WORKGROUP).0;
                let relaxed = b.constant_u32(0).0;
                b.atomic_and(u32_, ptr, scope, relaxed, clear);
                b.atomic_or(u32_, ptr, scope, relaxed, placed);
                return Ok(());
            }
            let reg = Self::vgpr_of(dst, inst)?;
            let word = b.load(u32_, ptr);
            let word = self.lds_gate(b, ok, word);
            let moved = b.shift_right_logical(u32_, word, shift);
            let field = b.bitwise_and(u32_, moved, mask);
            let mut value = b.bitcast(i32_, field);
            if base.contains("_i") {
                value = self.sign_extend(b, value, bits);
            }
            if d16 {
                let half = b.constant_i32(0xFFFF);
                let field = b.bitwise_and(i32_, value, half);
                let old = inst.read(Reg::V(reg)).and_then(|v| self.load_i32(b, v));
                let old = old.unwrap_or_else(|| b.constant_i32(0));
                value = if hi {
                    let sixteen = b.constant_u32(16);
                    let placed = b.shift_left(i32_, field, sixteen);
                    let kept = b.bitwise_and(i32_, old, half);
                    b.bitwise_or(i32_, placed, kept)
                } else {
                    let high = b.constant_i32(0xFFFF_0000_u32 as i32);
                    let kept = b.bitwise_and(i32_, old, high);
                    b.bitwise_or(i32_, field, kept)
                };
            }
            self.store_i32(b, Reg::V(reg), value);
            return Ok(());
        }
        // Whole dwords: `b32` to `b128`.
        let storing = name.starts_with("ds_write");
        let n = dwords(name).ok_or_else(|| unsupported(inst))?;
        let byte = self.lds_byte_address(b, inst, addr, wide_offset)?;
        for k in 0..u32::from(n) {
            let (ptr, ok) = self.lds_dword(b, byte, k);
            if storing {
                let reg = Self::vgpr_of(data.first().copied(), inst)?;
                let value = self.vgpr_u32(b, inst, reg.wrapping_add(k as u8))?;
                b.store(ptr, value);
            } else {
                let reg = Self::vgpr_of(dst, inst)?;
                let value = b.load(u32_, ptr);
                let value = self.lds_gate(b, ok, value);
                let bits = b.bitcast(i32_, value);
                self.store_i32(b, Reg::V(reg.wrapping_add(k as u8)), bits);
            }
        }
        Ok(())
    }
}
