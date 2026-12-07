//! Vector instructions that are a few operations each and have no family:
//! the cube-map helpers, the find-first-bit pair, the signed multiplies, the
//! carry chains and `v_swap_b32`.
//!
//! Each arm returns the dword its destination receives; [`Emitter::vector`]
//! does the store, the SDWA destination and the float-to-dword cast, so none
//! of that is repeated here.

use victory_shader::gfx10::Valu;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::operands::register_of;
use super::trans::Glsl;
use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// The families [`Self::vector`] hands on when it has no arm of its own:
    /// the half-precision and 16-bit forms first, then these.
    pub(crate) fn vector_more(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
    ) -> Result<Id, Error> {
        let name = inst.name();
        let i32_ = self.types.i32_;
        if super::double::is_double(name) {
            return self.double(b, inst, v, dst);
        }
        if super::half::is_half(name) {
            return self.half(b, inst, v, dst);
        }
        Ok(match name {
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                self.cube(b, inst, v, name)?
            }
            // `v_ffbh_u32`: the distance from the top bit to the first set
            // one, so 0 for a dword with bit 31 set and -1 for zero.
            // `v_ffbh_i32` looks for the first bit that differs from the sign
            // instead, and answers -1 for both 0 and -1.
            "v_ffbh_u32" | "v_ffbh_i32" => {
                let which = if name == "v_ffbh_u32" {
                    Glsl::FindUMsb
                } else {
                    Glsl::FindSMsb
                };
                let a = self.src_bits(b, inst, v, 0);
                let msb = self.glsl(b, i32_, which, &[a]);
                let minus_one = b.constant_i32(-1);
                let none = b.iequal(self.types.bool_, msb, minus_one);
                let thirty_one = b.constant_i32(31);
                let from_top = b.isub(i32_, thirty_one, msb);
                b.select(i32_, none, minus_one, from_top)
            }
            // `v_mul_hi_i32`: the high dword of the signed 64-bit product.
            "v_mul_hi_i32" => {
                let a = self.src_bits(b, inst, v, 0);
                let c = self.src_bits(b, inst, v, 1);
                self.mul_hi_i32(b, a, c)
            }
            // The 24-bit signed multiplies: both operands are the low three
            // bytes, sign extended, and the product is 48 bits wide.
            "v_mul_i32_i24" | "v_mul_hi_i32_i24" | "v_mad_i32_i24" => {
                let a = self.src_bits(b, inst, v, 0);
                let c = self.src_bits(b, inst, v, 1);
                let a = self.sign_extend(b, a, 24);
                let c = self.sign_extend(b, c, 24);
                match name {
                    "v_mul_i32_i24" => b.imul(i32_, a, c),
                    "v_mul_hi_i32_i24" => self.mul_hi_i32(b, a, c),
                    _ => {
                        let product = b.imul(i32_, a, c);
                        let extra = self.src_bits(b, inst, v, 2);
                        b.iadd(i32_, product, extra)
                    }
                }
            }
            "v_xnor_b32" => {
                let a = self.src_bits(b, inst, v, 0);
                let c = self.src_bits(b, inst, v, 1);
                let x = b.bitwise_xor(i32_, a, c);
                b.bitwise_not(i32_, x)
            }
            // `v_swap_b32 vdst, vsrc`: the two registers exchange values, so
            // the instruction writes its source too.
            "v_swap_b32" => {
                let Some(source) = v.src.first().copied() else {
                    return Err(unsupported(inst));
                };
                let incoming = self.src_bits(b, inst, v, 0);
                let outgoing = inst
                    .read(dst)
                    .and_then(|value| self.load_i32(b, value))
                    .ok_or_else(|| unsupported(inst))?;
                self.store_i32(b, register_of(source), outgoing);
                incoming
            }
            "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => self.sub_co_ci(b, inst, v, name)?,
            "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" => {
                let a = self.src_bits(b, inst, v, 0);
                let c = self.src_bits(b, inst, v, 1);
                let bool_ = self.types.bool_;
                let mask16 = b.constant_i32(0xffff);
                let sixteen = b.constant_i32(16);
                let (lo, hi) = if name == "v_cvt_pk_u16_u32" {
                    let lo_hi = b.ugt(bool_, a, mask16);
                    let hi_hi = b.ugt(bool_, c, mask16);
                    (
                        b.select(i32_, lo_hi, mask16, a),
                        b.select(i32_, hi_hi, mask16, c),
                    )
                } else {
                    let min_i = b.constant_i32(-32768);
                    let max_i = b.constant_i32(32767);
                    let clamp_i16 = |b: &mut Builder, x: Id| {
                        let lt = b.slt(bool_, x, min_i);
                        let x = b.select(i32_, lt, min_i, x);
                        let gt = b.sgt(bool_, x, max_i);
                        let x = b.select(i32_, gt, max_i, x);
                        b.bitwise_and(i32_, x, mask16)
                    };
                    (clamp_i16(b, a), clamp_i16(b, c))
                };
                let shifted = b.shift_left(i32_, hi, sixteen);
                b.bitwise_or(i32_, lo, shifted)
            }
            "v_cvt_pknorm_u16_f32" | "v_cvt_pknorm_i16_f32" => {
                let f32_ = self.types.f32_;
                let a = self.float_of(b, inst, v.src[0], Some(v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(v), 1)?;
                let signed = name == "v_cvt_pknorm_i16_f32";
                let lo_bound = b.constant_f32(if signed { -1.0 } else { 0.0 });
                let hi_bound = b.constant_f32(1.0);
                let scale = b.constant_f32(if signed { 32767.0 } else { 65535.0 });
                let mask16 = b.constant_i32(0xffff);
                let sixteen = b.constant_i32(16);
                let mut pack_one = |x: Id| {
                    let x = self.glsl(b, f32_, super::trans::Glsl::NMax, &[x, lo_bound]);
                    let x = self.glsl(b, f32_, super::trans::Glsl::NMin, &[x, hi_bound]);
                    let scaled = b.fmul(f32_, x, scale);
                    let rounded = self.glsl(b, f32_, super::trans::Glsl::RoundEven, &[scaled]);
                    let int_val = if signed {
                        b.convert_f_to_s(i32_, rounded)
                    } else {
                        let u = b.convert_f_to_u(self.types.u32_, rounded);
                        b.bitcast(i32_, u)
                    };
                    b.bitwise_and(i32_, int_val, mask16)
                };
                let lo = pack_one(a);
                let hi = pack_one(c);
                let shifted = b.shift_left(i32_, hi, sixteen);
                b.bitwise_or(i32_, lo, shifted)
            }
            _ => return Err(unsupported(inst)),
        })
    }

    /// `v_cubeid_f32` / `v_cubesc_f32` / `v_cubetc_f32` / `v_cubema_f32` of the
    /// direction `(S0, S1, S2)`: which face it hits, the coordinates within
    /// that face (before the divide by the major axis) and twice the major
    /// axis, with its sign.
    ///
    /// The major axis is the largest magnitude, Z before Y before X on a tie
    /// (the ISA's own `if`/`else if` order), and a NaN compares false so it
    /// falls through to X, as there.
    ///
    /// | face | axis | id | sc  | tc  | ma     |
    /// |------|------|----|-----|-----|--------|
    /// | +Z/-Z (4/5) | Z | 4 + (z<0) | z<0 ? -x : x | -y | 2z |
    /// | +Y/-Y (2/3) | Y | 2 + (y<0) | x | y<0 ? -z : z | 2y |
    /// | +X/-X (0/1) | X | 0 + (x<0) | x<0 ? z : -z | -y | 2x |
    fn cube(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, name: &str) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let bool_ = self.types.bool_;
        let x = self.float_of(b, inst, v.src[0], Some(v), 0)?;
        let y = self.float_of(b, inst, v.src[1], Some(v), 1)?;
        let z = self.float_of(b, inst, v.src[2], Some(v), 2)?;
        let ax = self.glsl(b, f32_, Glsl::FAbs, &[x]);
        let ay = self.glsl(b, f32_, Glsl::FAbs, &[y]);
        let az = self.glsl(b, f32_, Glsl::FAbs, &[z]);
        let z_over_x = b.ford_greater_than_equal(bool_, az, ax);
        let z_over_y = b.ford_greater_than_equal(bool_, az, ay);
        let major_z = b.logical_and(bool_, z_over_x, z_over_y);
        let y_over_x = b.ford_greater_than_equal(bool_, ay, ax);
        let y_over_z = b.ford_greater_than_equal(bool_, ay, az);
        let y_wins = b.logical_and(bool_, y_over_x, y_over_z);
        let zero = b.constant_f32(0.0);
        let x_neg = b.ford_less_than(bool_, x, zero);
        let y_neg = b.ford_less_than(bool_, y, zero);
        let z_neg = b.ford_less_than(bool_, z, zero);
        let out = match name {
            "v_cubeid_f32" => {
                let [c0, c1, c2, c3, c4, c5] =
                    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0].map(|n| b.constant_f32(n));
                let face_x = b.select(f32_, x_neg, c1, c0);
                let face_y = b.select(f32_, y_neg, c3, c2);
                let face_z = b.select(f32_, z_neg, c5, c4);
                let not_z = b.select(f32_, y_wins, face_y, face_x);
                b.select(f32_, major_z, face_z, not_z)
            }
            "v_cubesc_f32" => {
                let minus_x = b.fnegate(f32_, x);
                let minus_z = b.fnegate(f32_, z);
                let on_z = b.select(f32_, z_neg, minus_x, x);
                let on_x = b.select(f32_, x_neg, z, minus_z);
                let not_z = b.select(f32_, y_wins, x, on_x);
                b.select(f32_, major_z, on_z, not_z)
            }
            "v_cubetc_f32" => {
                let minus_y = b.fnegate(f32_, y);
                let minus_z = b.fnegate(f32_, z);
                let on_y = b.select(f32_, y_neg, minus_z, z);
                // Both Z and X faces run `t` the other way: `-y`.
                let not_z = b.select(f32_, y_wins, on_y, minus_y);
                b.select(f32_, major_z, minus_y, not_z)
            }
            _ => {
                let two = b.constant_f32(2.0);
                let [two_x, two_y, two_z] = [x, y, z].map(|axis| b.fmul(f32_, axis, two));
                let not_z = b.select(f32_, y_wins, two_y, two_x);
                b.select(f32_, major_z, two_z, not_z)
            }
        };
        self.output_modifier(b, out, v)
    }

    /// The high dword of the signed 64-bit product of two dwords.
    ///
    /// The unsigned high half is off by `b` when `a` is negative and by `a`
    /// when `b` is: a negative `a` is `a + 2^32` as an unsigned number, which
    /// adds `b * 2^32` to the product. Taking both away (mod 2^32) is the
    /// signed answer, with no 64-bit type needed.
    pub(crate) fn mul_hi_i32(&mut self, b: &mut Builder, a: Id, c: Id) -> Id {
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let unsigned_high = self.mul_hi_u32(b, a, c);
        let zero = b.constant_i32(0);
        let a_neg = b.slt(bool_, a, zero);
        let c_neg = b.slt(bool_, c, zero);
        let by_a = b.select(i32_, a_neg, c, zero);
        let by_c = b.select(i32_, c_neg, a, zero);
        let first = b.isub(i32_, unsigned_high, by_a);
        b.isub(i32_, first, by_c)
    }

    /// `v_sub_co_ci_u32` (`S0 - S1 - carry`) and `v_subrev_co_ci_u32`
    /// (`S1 - S0 - carry`): the carry in is the third source's low bit, and
    /// the borrow out goes to the carry register.
    fn sub_co_ci(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        name: &str,
    ) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let first = self.src_bits(b, inst, v, 0);
        let second = self.src_bits(b, inst, v, 1);
        let (minuend, subtrahend) = if name == "v_sub_co_ci_u32" {
            (first, second)
        } else {
            (second, first)
        };
        let carry_bits = self.src_bits(b, inst, v, 2);
        let one = b.constant_i32(1);
        let carry = b.bitwise_and(i32_, carry_bits, one);
        let difference = b.isub(i32_, minuend, subtrahend);
        let out = b.isub(i32_, difference, carry);
        // A borrow when the subtrahend is bigger, or when the difference is
        // zero and a carry still has to come off it.
        let below = b.ult(bool_, minuend, subtrahend);
        let short = b.ult(bool_, difference, carry);
        let borrow = b.logical_or(bool_, below, short);
        self.store_carry(b, v, borrow);
        Ok(out)
    }

    /// Writes a carry or borrow out, as the lane's 1 or 0, to the register
    /// the instruction names for it (VCC, or an SGPR pair for the VOP3 form).
    pub(crate) fn store_carry(&mut self, b: &mut Builder, v: &Valu, carry: Id) {
        if let Some(register) = v.carry {
            self.store_bit(b, register_of(register), carry);
        }
    }
}
