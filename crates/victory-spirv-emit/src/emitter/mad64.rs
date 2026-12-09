//! `v_mad_u64_u32` / `v_mad_i64_i32`: a 32x32 -> 64-bit product plus a 64-bit
//! addend, the address arithmetic of the title's compute shaders.
//!
//! `D.u64 = S0.u32 * S1.u32 + S2.u64`, and the carry out of the 64-bit addition
//! goes to the lane-mask destination. The signed form multiplies as `i32` and
//! adds in two's complement, so its sum is the same bits; its carry is the
//! unsigned carry of that addition, as the hardware's adder reports it.

use victory_shader::gfx10::Valu;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::bitops::next_dword;
use super::{Emitter, unsupported};
use crate::Error;

impl Emitter<'_> {
    pub(crate) fn mad64(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        signed: bool,
    ) -> Result<Id, Error> {
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let (u64_, i64_) = (b.int(64, false), b.int(64, true));
        let a = self.bits_of(b, inst, v.src[0]);
        let c = self.bits_of(b, inst, v.src[1]);
        let product = if signed {
            let (a, c) = (b.sconvert(i64_, a), b.sconvert(i64_, c));
            let wide = b.imul(i64_, a, c);
            b.bitcast(u64_, wide)
        } else {
            let (a, c) = (b.bitcast(u32_, a), b.bitcast(u32_, c));
            let (a, c) = (b.uconvert(u64_, a), b.uconvert(u64_, c));
            b.imul(u64_, a, c)
        };
        let (low, high) = self.pair(b, inst, v.src[2]);
        let addend = self.combine(b, low, high);
        let sum = b.iadd(u64_, product, addend);
        let carry = b.ult(self.types.bool_, sum, product);
        self.store_carry(b, v, carry);
        let out_low = b.uconvert(u32_, sum);
        let literal = b.constant_u32(32);
        let thirty_two = b.uconvert(u64_, literal);
        let dropped = b.shift_right_logical(u64_, sum, thirty_two);
        let out_high = b.uconvert(u32_, dropped);
        let out_low = b.bitcast(i32_, out_low);
        let out_high = b.bitcast(i32_, out_high);
        let Some(dst) = v.dst else {
            return Err(unsupported(inst));
        };
        let reg = super::operands::register_of(dst);
        self.store_i32(b, reg, out_low);
        self.store_i32(b, next_dword(reg), out_high);
        Ok(out_low)
    }
}
