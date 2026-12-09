//! Byte and halfword memory accesses (`*_load_ubyte`, `*_store_short`, ...).
//!
//! Memory is read and written as dwords, so an access narrower than a dword
//! works on the dword that holds it. A load shifts the field down and extends
//! it; a store must not touch the neighbours' bytes (other lanes write them in
//! the same instruction), so it clears the field with an atomic AND and sets it
//! with an atomic OR: each lane changes only its own bits.
//!
//! An element never straddles a dword (bytes and aligned halves); a halfword at
//! byte 3 would, and is not a layout the console's compilers produce.

use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::buffer_atomic::Rmw;
use crate::Error;

/// A sub-dword access named by a mnemonic suffix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sub {
    pub bits: u32,
    pub signed: bool,
    /// A store taking the high half of the data register (`*_d16_hi`).
    pub hi: bool,
}

/// The sub-dword access of a `buffer_`/`global_`/`flat_` load or store.
pub(crate) fn sub_kind(name: &str) -> Option<Sub> {
    let (_, rest) = name.split_once("_load_").or_else(|| name.split_once("_store_"))?;
    let (bits, signed, hi) = match rest {
        "ubyte" => (8, false, false),
        "sbyte" => (8, true, false),
        "ushort" => (16, false, false),
        "sshort" => (16, true, false),
        "byte" => (8, false, false),
        "short" => (16, false, false),
        "byte_d16_hi" => (8, false, true),
        "short_d16_hi" => (16, false, true),
        _ => return None,
    };
    Some(Sub { bits, signed, hi })
}

impl Emitter<'_> {
    /// `(dword-aligned byte offset, bit shift of the field)` of `offset`.
    pub(super) fn dword_field(&mut self, b: &mut Builder, offset: Id) -> (Id, Id) {
        let u32_ = self.types.u32_;
        let three = b.constant_u32(3);
        let low = b.bitwise_and(u32_, offset, three);
        // bytes -> bits: x8
        let shift = b.shift_left(u32_, low, three);
        let keep = b.constant_u32(!3);
        (b.bitwise_and(u32_, offset, keep), shift)
    }

    /// Loads the field at `at` into `v[dst]`, zero when the address is null.
    pub(super) fn sub_load(
        &mut self,
        b: &mut Builder,
        sub: Sub,
        at: (Id, Id),
        dst: u8,
    ) -> Result<(), Error> {
        let (aligned, shift) = self.dword_field(b, at.1);
        self.guarded_load_u64(b, at.0, aligned, 1, |_| Reg::V(dst))?;
        self.sub_extract(b, sub, shift, dst);
        Ok(())
    }

    /// A sub-dword read from the program's own code (a constant table): the
    /// holding dword comes from the code array.
    pub(super) fn sub_code_load(
        &mut self,
        b: &mut Builder,
        sub: Sub,
        offset: Id,
        dst: u8,
    ) -> Result<(), Error> {
        let (aligned, shift) = self.dword_field(b, offset);
        self.code_read(b, aligned, 1, |_| Reg::V(dst))?;
        self.sub_extract(b, sub, shift, dst);
        Ok(())
    }

    /// Shifts the field out of the dword in `v[dst]` and extends it.
    fn sub_extract(&mut self, b: &mut Builder, sub: Sub, shift: Id, dst: u8) {
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let raw = self.load_reg_i32(b, Reg::V(dst));
        let raw = b.bitcast(u32_, raw);
        let field = b.shift_right_logical(u32_, raw, shift);
        let value = if sub.signed {
            let narrow = b.constant_u32(32 - sub.bits);
            let up = b.shift_left(u32_, field, narrow);
            let up = b.bitcast(i32_, up);
            b.shift_right_arithmetic(i32_, up, narrow)
        } else {
            let mask = b.constant_u32((1u32 << sub.bits) - 1);
            b.bitwise_and(u32_, field, mask)
        };
        self.store_i32(b, Reg::V(dst), value);
    }

    /// Stores the low (or, `hi`, the high) `bits` of `v[src]` at `at`.
    pub(super) fn sub_store(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        sub: Sub,
        at: (Id, Id),
        src: u8,
    ) -> Result<(), Error> {
        let u32_ = self.types.u32_;
        let data = self.dword_values(b, inst, src, 1)?[0];
        let data = if sub.hi {
            let sixteen = b.constant_u32(16);
            b.shift_right_logical(u32_, data, sixteen)
        } else {
            data
        };
        let (aligned, shift) = self.dword_field(b, at.1);
        let width = b.constant_u32((1u32 << sub.bits) - 1);
        let field = b.bitwise_and(u32_, data, width);
        let value = b.shift_left(u32_, field, shift);
        let mask = b.shift_left(u32_, width, shift);
        let keep = b.bitwise_not(u32_, mask);
        let at = (at.0, aligned);
        self.atomic_values(b, Rmw::And, at, &[keep], None)?;
        self.atomic_values(b, Rmw::Or, at, &[value], None)
    }
}
