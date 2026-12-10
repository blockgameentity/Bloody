//! An address the program computes in registers: the console's raw 40-bit
//! title address, legal there and the basis of the title's BVH traversal
//! (`docs/fork-ray-tracing.md`, "Title memory by raw address from shaders").
//!
//! A base the resource tracker could not trace to a root parameter arrives as
//! [`REGISTER`](victory_shader::resource::REGISTER) instead of a refusal, and
//! this is where it is lowered: the 64-bit value is formed from the dwords the
//! program computed, the way [`super::flat`] forms one for a root parameter's
//! address, and dereferenced through
//! [`Emitter::guarded_load_u64`]'s null check (and, under `VICTORY_PTR_CHECK`,
//! its imported-range check), so a bad address reads zero rather than faulting
//! the card.
//!
//! Only a per-lane `global_*` load or store gets this far (the tracker carries
//! no other shape), unless the program joined the address by control flow:
//! under `VICTORY_ADDRESS_PHI` a phi whose every edge is a computed dword is
//! the same address with the base the edge that ran chose, and since the
//! register file already holds that edge's value, `lo` is the phi itself and
//! nothing here has to change.

use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::{Address, Register};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// The 64-bit device address `register` holds, as a `u64`.
    ///
    /// The low dword is zero-extended and the high dword shifted into place.
    /// The console's own address is 40 bits, and every bit above that the
    /// program computed is kept: a title address above 4 GB is one the host's
    /// page directory answers for, so masking to 40 bits would be a lie about
    /// what was computed.
    pub(super) fn register_u64(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        register: Register,
    ) -> Result<Id, Error> {
        let u64_ = b.int(64, false);
        let dword = |emit: &mut Self, b: &mut Builder, value, which| -> Result<Id, Error> {
            let bits = emit.load_addr_term(b, value).ok_or(Error::Unsupported {
                offset: inst.machine.offset,
                what: super::body::static_name(which),
            })?;
            let bits = b.bitcast(emit.types.u32_, bits);
            Ok(b.uconvert(u64_, bits))
        };
        let low = dword(self, b, register.lo, "a register address's low dword")?;
        let high = match register.hi {
            Some(value) => dword(self, b, value, "a register address's high dword")?,
            // Folded to a constant by the program (`v_mov_b32 v2, 0`).
            None => b.constant_u64(u64::from(register.high)),
        };
        let shift = b.constant_u64(32);
        let high = b.shift_left(u64_, high, shift);
        Ok(b.bitwise_or(u64_, low, high))
    }

    /// [`Self::register_u64`] plus the instruction's byte `offset`, which is a
    /// *signed* 32-bit value (`offset:-8`): added as a 64-bit two's complement
    /// sum, because passed on as an unsigned dword index it reads 4 GiB away.
    pub(super) fn register_at(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        register: Register,
        offset: u32,
    ) -> Result<Id, Error> {
        let base = self.register_u64(b, inst, register)?;
        if offset == 0 {
            return Ok(base);
        }
        let step = b.constant_u64(i64::from(offset as i32) as u64);
        let u64_ = b.int(64, false);
        Ok(b.iadd(u64_, base, step))
    }

    /// The 64-bit address `address` names when it is a register address, or
    /// `None` when a root parameter holds it.
    ///
    /// A `global_*` access reads this through [`Self::register_load`]; a
    /// *typed or scalar* access (`buffer_load_*`, `s_buffer_load_*`) resolves
    /// its base here instead of through a root parameter, because the console's
    /// memory is one address space: a descriptor a program builds from computed
    /// registers names a place in title memory, not a Vulkan binding.
    pub(super) fn register_base_of(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: Address,
    ) -> Result<Option<Id>, Error> {
        match address.register {
            Some(register) => self.register_u64(b, inst, register).map(Some),
            None => Ok(None),
        }
    }

    /// Reads `n` dwords from a register address into `dst(0..n)`, zero when
    /// the address is null. The tracker's constant offset is the byte offset
    /// within title memory.
    pub(super) fn register_load(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: Address,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let Some(register) = address.register else {
            return Err(unsupported(inst));
        };
        let base = self.register_at(b, inst, register, address.offset)?;
        let offset = b.constant_u32(0);
        self.guarded_load_u64(b, base, offset, n, dst)
    }

    /// Writes `values` to a register address, dropping the store when it is
    /// null.
    pub(super) fn register_store(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: Address,
        values: &[Id],
    ) -> Result<(), Error> {
        let Some(register) = address.register else {
            return Err(unsupported(inst));
        };
        let base = self.register_at(b, inst, register, address.offset)?;
        let offset = b.constant_u32(0);
        self.guarded_store_u64(b, base, offset, values)
    }
}
