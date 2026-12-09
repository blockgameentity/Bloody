//! The bit-manipulation instructions: field extracts, byte permutes, the
//! byte-to-float conversions, the shift-and-or address forms, and the float
//! class compare.
//!
//! Each is a handful of SPIR-V instructions and none of them needs the
//! emitter's own state beyond the operand reads, which is why they live here
//! rather than in `vector.rs`: an instruction that is four `Op`s of bit
//! arithmetic reads better on its own than as another arm of a hundred-arm
//! match, and `vector.rs` was at the line cap.
//!
//! Two statements per result, never one nested expression: each `Builder`
//! method borrows the module mutably, so `b.a(b.b(..))` does not compile.

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// `v_cvt_f32_ubyte<n>`: `f32(bits [8n+7 : 8n])`.
    ///
    /// The byte is masked, not just shifted: the console converts eight
    /// unsigned bits, and a shift with no mask converts more of the dword,
    /// which is what the one form that existed did for byte 0.
    pub(crate) fn cvt_ubyte(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, byte: u32) -> Id {
        let u32_ = self.types.u32_;
        // SDWA narrows the source first (`src0_sel:BYTE_1` converts byte 1 as `ubyte0`).
        let bits = self.src_bits(b, inst, v, 0);
        let value = b.bitcast(u32_, bits);
        let mut out = value;
        if byte != 0 {
            let shift = b.constant_u32(byte * 8);
            out = b.shift_right_logical(u32_, value, shift);
        }
        let mask = b.constant_u32(0xff);
        let masked = b.bitwise_and(u32_, out, mask);
        b.convert_u_to_f(self.types.f32_, masked)
    }

    /// `v_lshl_or_b32`: `(S0 << S1[4:0]) | S2`.
    pub(crate) fn lshl_or(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let value = self.bits_of(b, inst, v.src[0]);
        let raw_shift = self.bits_of(b, inst, v.src[1]);
        let mask31 = b.constant_i32(31);
        let shift = b.bitwise_and(i32_, raw_shift, mask31);
        let extra = self.bits_of(b, inst, v.src[2]);
        let shifted = b.shift_left(i32_, value, shift);
        Ok(b.bitwise_or(i32_, shifted, extra))
    }

    /// `v_mad_u32_u24`: `S0[23:0] * S1[23:0] + S2`.
    ///
    /// Both multiplicands are masked to 24 bits, because the product of the
    /// full dwords is a different number: the console multiplies exactly the
    /// low three bytes of each.
    pub(crate) fn mad_u24(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let reach = b.constant_u32(0x00ff_ffff);
        let a = self.unsigned_bits(b, inst, v.src[0]);
        let c = self.unsigned_bits(b, inst, v.src[1]);
        let a = b.bitwise_and(u32_, a, reach);
        let c = b.bitwise_and(u32_, c, reach);
        let product = b.imul(u32_, a, c);
        let extra = self.unsigned_bits(b, inst, v.src[2]);
        Ok(b.iadd(u32_, product, extra))
    }

    /// `v_bfe_u32` / `v_bfe_i32`: the `width`-bit field at `offset`.
    ///
    /// The offset is the low five bits of `S1`, the width the low five bits of
    /// `S2`, and a width of zero means 32 — the encoding's own rule, which a
    /// plain shift would get wrong for the whole-register case. The signed
    /// form replicates the field's top bit, which is a shift pair.
    pub(crate) fn bfe(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        signed: bool,
    ) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let value_i = self.bits_of(b, inst, v.src[0]);
        let offset = self.bits_of(b, inst, v.src[1]);
        let width = self.bits_of(b, inst, v.src[2]);
        let thirty_one = b.constant_u32(31);
        let offset_bits = b.bitcast(u32_, offset);
        let width_bits = b.bitcast(u32_, width);
        let offset = b.bitwise_and(u32_, offset_bits, thirty_one);
        let raw_width = b.bitwise_and(u32_, width_bits, thirty_one);
        let zero = b.constant_u32(0);
        let thirty_two = b.constant_u32(32);
        let is_zero = b.iequal(bool_, raw_width, zero);
        if !signed {
            let width = b.select(u32_, is_zero, thirty_two, raw_width);
            let all = b.constant_u32(!0u32);
            let bits = b.isub(u32_, thirty_two, width);
            let reach = b.shift_right_logical(u32_, all, bits);
            let value = b.bitcast(u32_, value_i);
            let field = b.shift_right_logical(u32_, value, offset);
            let masked = b.bitwise_and(u32_, field, reach);
            let out = b.select(u32_, is_zero, zero, masked);
            return Ok(b.bitcast(i32_, out));
        }
        // RDNA2 `v_bfe_i32`: when `offset + width >= 32`, `D.i = S0.i >> offset`
        // (arithmetic shift); else `(S0.i << (32 - offset - width)) >>_a (32 - width)`.
        let sum = b.iadd(u32_, offset, raw_width);
        let ge32 = b.uge(bool_, sum, thirty_two);
        let use_full = b.logical_or(bool_, is_zero, ge32);
        let arith_full = b.shift_right_arithmetic(i32_, value_i, offset);
        let shl_raw = b.isub(u32_, thirty_two, sum);
        let shr_raw = b.isub(u32_, thirty_two, raw_width);
        let safe_shl = b.select(u32_, use_full, zero, shl_raw);
        let safe_shr = b.select(u32_, use_full, zero, shr_raw);
        let shifted = b.shift_left(i32_, value_i, safe_shl);
        let normal = b.shift_right_arithmetic(i32_, shifted, safe_shr);
        let extended = b.select(i32_, ge32, arith_full, normal);
        let zero_i = b.constant_i32(0);
        Ok(b.select(i32_, is_zero, zero_i, extended))
    }

    /// `v_perm_b32`: four output bytes, each one selector byte's choice from
    /// `{S0, S1}` (`S1` = low bytes `0..3`, `S0` = high bytes `4..7`).
    ///
    /// Per AMD RDNA2 ISA:
    /// - `0x00..=0x03`: byte `sel` of `S1`
    /// - `0x04..=0x07`: byte `sel - 4` of `S0`
    /// - `0x08`: `(S1 >> 15) & 1 != 0 ? 0xff : 0x00`
    /// - `0x09`: `(S1 >> 31) & 1 != 0 ? 0xff : 0x00`
    /// - `0x0A`: `(S0 >> 15) & 1 != 0 ? 0xff : 0x00`
    /// - `0x0B`: `(S0 >> 31) & 1 != 0 ? 0xff : 0x00`
    /// - `0x0C`: `0x00`
    /// - `>= 0x0D`: `0xFF`
    pub(crate) fn permute(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        if let Some(sel_val) = const_u32(v.src[2]) {
            return Ok(self.permute_const(b, inst, v, sel_val));
        }
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let high = self.unsigned_bits(b, inst, v.src[0]);
        let low = self.unsigned_bits(b, inst, v.src[1]);
        let selector = self.unsigned_bits(b, inst, v.src[2]);
        let mask = b.constant_u32(0xff);
        let one = b.constant_u32(1);
        let two = b.constant_u32(2);
        let three = b.constant_u32(3);
        let four = b.constant_u32(4);
        let eight = b.constant_u32(8);
        let twelve = b.constant_u32(12);
        let fifteen = b.constant_u32(15);
        let thirty_one = b.constant_u32(31);
        let zero_byte = b.constant_u32(0);
        let full_byte = b.constant_u32(0xff);

        // Precompute the four sign-extension bytes (selectors 0x08..=0x0B).
        let lo15 = b.shift_right_logical(u32_, low, fifteen);
        let lo15 = b.bitwise_and(u32_, lo15, one);
        let lo15_neg = b.inotequal(bool_, lo15, zero_byte);
        let sign_08 = b.select(u32_, lo15_neg, full_byte, zero_byte);

        let lo31 = b.shift_right_logical(u32_, low, thirty_one);
        let lo31_neg = b.inotequal(bool_, lo31, zero_byte);
        let sign_09 = b.select(u32_, lo31_neg, full_byte, zero_byte);

        let hi15 = b.shift_right_logical(u32_, high, fifteen);
        let hi15 = b.bitwise_and(u32_, hi15, one);
        let hi15_neg = b.inotequal(bool_, hi15, zero_byte);
        let sign_0a = b.select(u32_, hi15_neg, full_byte, zero_byte);

        let hi31 = b.shift_right_logical(u32_, high, thirty_one);
        let hi31_neg = b.inotequal(bool_, hi31, zero_byte);
        let sign_0b = b.select(u32_, hi31_neg, full_byte, zero_byte);

        let mut out = zero_byte;
        for i in 0u32..4 {
            let at = b.constant_u32(i * 8);
            let sel = b.shift_right_logical(u32_, selector, at);
            let sel = b.bitwise_and(u32_, sel, mask);

            // Data byte for 0x00..=0x07 (`S1` for 0..3, `S0` for 4..7).
            let which = b.bitwise_and(u32_, sel, three);
            let high_bit = b.bitwise_and(u32_, sel, four);
            let is_high = b.inotequal(bool_, high_bit, zero_byte);
            let shift = b.imul(u32_, which, eight);
            let from_low = b.shift_right_logical(u32_, low, shift);
            let from_high = b.shift_right_logical(u32_, high, shift);
            let source = b.select(u32_, is_high, from_high, from_low);
            let data_byte = b.bitwise_and(u32_, source, mask);

            // Sign-extension byte for 0x08..=0x0B.
            let bit0 = b.bitwise_and(u32_, sel, one);
            let is_b3 = b.inotequal(bool_, bit0, zero_byte);
            let bit1 = b.bitwise_and(u32_, sel, two);
            let is_s0 = b.inotequal(bool_, bit1, zero_byte);
            let sign_s1 = b.select(u32_, is_b3, sign_09, sign_08);
            let sign_s0 = b.select(u32_, is_b3, sign_0b, sign_0a);
            let sign_byte = b.select(u32_, is_s0, sign_s0, sign_s1);

            // Constant byte: 0x0C -> 0x00, >= 0x0D -> 0xFF.
            let is_data = b.ult(bool_, sel, eight);
            let is_sign = b.ult(bool_, sel, twelve);
            let is_zero_sel = b.iequal(bool_, sel, twelve);
            let const_byte = b.select(u32_, is_zero_sel, zero_byte, full_byte);
            let upper_byte = b.select(u32_, is_sign, sign_byte, const_byte);
            let picked = b.select(u32_, is_data, data_byte, upper_byte);

            let placed = b.shift_left(u32_, picked, at);
            out = b.bitwise_or(u32_, out, placed);
        }
        Ok(out)
    }

    /// Constant-selector fast path for `v_perm_b32`: groups output bytes by
    /// `(source, shift_delta)`, sign-fill selector, and constant `0xFF` bytes
    /// so patterns like `0x0C060500` emit ~3 SPIR-V ops instead of ~50.
    fn permute_const(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, sel_val: u32) -> Id {
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        // data_masks[src_idx][delta + 3] = output byte mask for src (0=S1, 1=S0), delta in -3..=3.
        let mut data_masks = [[0u32; 7]; 2];
        // sign_masks[k] = output byte mask for selector 0x08 + k.
        let mut sign_masks = [0u32; 4];
        let mut const_bits = 0u32;
        let mut need_low = false;
        let mut need_high = false;

        for i in 0u32..4 {
            let sel = (sel_val >> (i * 8)) & 0xFF;
            let byte_mask = 0xFFu32 << (i * 8);
            match sel {
                0x00..=0x03 => {
                    need_low = true;
                    let delta = (i as i32 - sel as i32 + 3) as usize;
                    data_masks[0][delta] |= byte_mask;
                }
                0x04..=0x07 => {
                    need_high = true;
                    let delta = (i as i32 - (sel - 4) as i32 + 3) as usize;
                    data_masks[1][delta] |= byte_mask;
                }
                0x08..=0x09 => {
                    need_low = true;
                    sign_masks[(sel - 0x08) as usize] |= byte_mask;
                }
                0x0A..=0x0B => {
                    need_high = true;
                    sign_masks[(sel - 0x08) as usize] |= byte_mask;
                }
                0x0C => {}
                _ => const_bits |= byte_mask,
            }
        }

        let high = need_high.then(|| self.unsigned_bits(b, inst, v.src[0]));
        let low = need_low.then(|| self.unsigned_bits(b, inst, v.src[1]));
        let mut acc: Option<Id> = None;
        let mut or_into = |b: &mut Builder, part: Id| {
            acc = Some(match acc {
                None => part,
                Some(prev) => b.bitwise_or(u32_, prev, part),
            });
        };

        for (src_idx, src_opt) in [(0usize, low), (1usize, high)] {
            let Some(src) = src_opt else { continue };
            for (d_idx, &dst_mask) in data_masks[src_idx].iter().enumerate() {
                if dst_mask == 0 {
                    continue;
                }
                let delta = d_idx as i32 - 3;
                let (shifted, full_mask) = if delta == 0 {
                    (src, u32::MAX)
                } else if delta > 0 {
                    let s = (delta as u32) * 8;
                    let shift = b.constant_u32(s);
                    (b.shift_left(u32_, src, shift), u32::MAX << s)
                } else {
                    let s = (-delta as u32) * 8;
                    let shift = b.constant_u32(s);
                    (b.shift_right_logical(u32_, src, shift), u32::MAX >> s)
                };
                let part = if dst_mask == full_mask {
                    shifted
                } else {
                    let m = b.constant_u32(dst_mask);
                    b.bitwise_and(u32_, shifted, m)
                };
                or_into(b, part);
            }
        }

        for (k, &smask) in sign_masks.iter().enumerate() {
            if smask == 0 {
                continue;
            }
            let src = if k < 2 { low.unwrap() } else { high.unwrap() };
            let mut val_i = b.bitcast(i32_, src);
            if k % 2 == 0 {
                // Bit 15 sign-fill: `(src << 16) >>_a 31`.
                let sixteen = b.constant_u32(16);
                val_i = b.shift_left(i32_, val_i, sixteen);
            }
            let thirty_one = b.constant_u32(31);
            let fill_i = b.shift_right_arithmetic(i32_, val_i, thirty_one);
            let mut fill = b.bitcast(u32_, fill_i);
            if smask != u32::MAX {
                let m = b.constant_u32(smask);
                fill = b.bitwise_and(u32_, fill, m);
            }
            or_into(b, fill);
        }

        if const_bits != 0 {
            let c = b.constant_u32(const_bits);
            or_into(b, c);
        }
        acc.unwrap_or_else(|| b.constant_u32(0))
    }

    /// `v_cmp_class_f32`: whether the first source's value is in any of the
    /// classes the second source names.
    ///
    /// RDNA2's ten bits are: sNaN (0), qNaN (1), -Inf (2), -Normal (3),
    /// -Subnormal (4), -0 (5), +0 (6), +Subnormal (7), +Normal (8), +Inf (9).
    /// Built from sign, exponent and mantissa rather than float compares,
    /// which cannot distinguish zeros, subnormals, or quiet vs signaling NaN.
    pub(crate) fn compare_class(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let bits = self.bits_of(b, inst, v.src[0]);
        let mask = self.bits_of(b, inst, v.src[1]);
        let bits = b.bitcast(u32_, bits);
        let mask = b.bitcast(u32_, mask);
        let zero = b.constant_u32(0);
        let one = b.constant_u32(1);
        let thirty_one = b.constant_u32(31);
        let twenty_three = b.constant_u32(23);
        let exponent_mask = b.constant_u32(0xff);
        let mantissa_mask = b.constant_u32(0x007f_ffff);
        let sign = b.shift_right_logical(u32_, bits, thirty_one);
        let negative = b.iequal(bool_, sign, one);
        let positive = b.logical_not(bool_, negative);
        let exponent = b.shift_right_logical(u32_, bits, twenty_three);
        let exponent = b.bitwise_and(u32_, exponent, exponent_mask);
        let mantissa = b.bitwise_and(u32_, bits, mantissa_mask);
        let mantissa_zero = b.iequal(bool_, mantissa, zero);
        let has_mantissa = b.logical_not(bool_, mantissa_zero);
        let exponent_zero = b.iequal(bool_, exponent, zero);
        let exponent_full = b.iequal(bool_, exponent, exponent_mask);
        let is_zero = b.logical_and(bool_, exponent_zero, mantissa_zero);
        let is_subnormal = b.logical_and(bool_, exponent_zero, has_mantissa);
        let is_nan = b.logical_and(bool_, exponent_full, has_mantissa);
        let is_infinity = b.logical_and(bool_, exponent_full, mantissa_zero);
        let has_exponent = b.logical_not(bool_, exponent_zero);
        let finite = b.logical_not(bool_, exponent_full);
        let is_normal = b.logical_and(bool_, has_exponent, finite);
        let twenty_two = b.constant_u32(22);
        let quiet_bit = b.shift_right_logical(u32_, bits, twenty_two);
        let quiet_bit = b.bitwise_and(u32_, quiet_bit, one);
        let is_qnan = b.iequal(bool_, quiet_bit, one);
        let is_snan = b.logical_not(bool_, is_qnan);
        // (bit, class, extra_condition) in RDNA2 V_CMP_CLASS_F32 mask order.
        let classes = [
            (0u32, is_nan, is_snan),
            (1, is_nan, is_qnan),
            (2, is_infinity, negative),
            (3, is_normal, negative),
            (4, is_subnormal, negative),
            (5, is_zero, negative),
            (6, is_zero, positive),
            (7, is_subnormal, positive),
            (8, is_normal, positive),
            (9, is_infinity, positive),
        ];
        let mut hit = b.constant_bool(false);
        for (bit, class, side) in classes {
            let at = b.constant_u32(bit);
            let shifted = b.shift_right_logical(u32_, mask, at);
            let named = b.bitwise_and(u32_, shifted, one);
            let asked = b.iequal(bool_, named, one);
            let in_class = b.logical_and(bool_, class, side);
            let both = b.logical_and(bool_, in_class, asked);
            hit = b.logical_or(bool_, hit, both);
        }
        Ok(hit)
    }

    /// `v_mul_u32_u24`: `S0[23:0] * S1[23:0]`, the low 24 bits of each.
    pub(crate) fn mul_u24(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let reach = b.constant_u32(0x00ff_ffff);
        let a = self.unsigned_bits(b, inst, v.src[0]);
        let c = self.unsigned_bits(b, inst, v.src[1]);
        let a = b.bitwise_and(u32_, a, reach);
        let c = b.bitwise_and(u32_, c, reach);
        Ok(b.imul(u32_, a, c))
    }

    /// `v_xad_u32`: `(a ^ b) + c`.
    pub(crate) fn xad(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let a = self.bits_of(b, inst, v.src[0]);
        let c = self.bits_of(b, inst, v.src[1]);
        let d = self.bits_of(b, inst, v.src[2]);
        let xored = b.bitwise_xor(i32_, a, c);
        Ok(b.iadd(i32_, xored, d))
    }

    /// `v_add_co_u32` / `v_subrev_co_u32`: the add or reverse subtract, with
    /// SCC set to the carry or borrow out.
    pub(crate) fn add_co(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        name: &str,
    ) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let a = self.bits_of(b, inst, v.src[0]);
        let c = self.bits_of(b, inst, v.src[1]);
        let (out, out_of_range) = match name {
            "v_add_co_u32" => {
                let sum = b.iadd(i32_, a, c);
                // A carry is the sum being below either addend.
                let below = b.ult(bool_, sum, a);
                (sum, below)
            }
            "v_sub_co_u32" => {
                let out = b.isub(i32_, a, c);
                let borrow = b.ult(bool_, a, c);
                (out, borrow)
            }
            _ => {
                let out = b.isub(i32_, c, a);
                let borrow = b.ult(bool_, c, a);
                (out, borrow)
            }
        };
        self.store_carry(b, v, out_of_range);
        Ok(out)
    }

    /// `v_alignbit_b32` / `v_alignbyte_b32`: the low dword of the 64-bit
    /// `{S0, S1}` (`src0` high, `src1` low) shifted right by `S2 & 31` (bit
    /// form) or `(S2 & 3) * 8` (byte form).
    ///
    /// When `shift == 0`, `32 - shift` would be 32 (UB in SPIR-V
    /// `OpShiftLeftLogical`), so `safe_inv` is clamped to 0 and the `shift == 0`
    /// case selects `low` directly.
    pub(crate) fn align(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        name: &str,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let high = self.unsigned_bits(b, inst, v.src[0]);
        let low = self.unsigned_bits(b, inst, v.src[1]);
        let amount = self.unsigned_bits(b, inst, v.src[2]);
        let shift = if name == "v_alignbyte_b32" {
            let three = b.constant_u32(3);
            let eight = b.constant_u32(8);
            let masked = b.bitwise_and(u32_, amount, three);
            b.imul(u32_, masked, eight)
        } else {
            let thirty_one = b.constant_u32(31);
            b.bitwise_and(u32_, amount, thirty_one)
        };
        let zero = b.constant_u32(0);
        let thirty_two = b.constant_u32(32);
        let is_zero = b.iequal(bool_, shift, zero);
        let inv = b.isub(u32_, thirty_two, shift);
        let safe_inv = b.select(u32_, is_zero, zero, inv);
        let lo_part = b.shift_right_logical(u32_, low, shift);
        let hi_part = b.shift_left(u32_, high, safe_inv);
        let combined = b.bitwise_or(u32_, lo_part, hi_part);
        let res = b.select(u32_, is_zero, low, combined);
        Ok(b.bitcast(i32_, res))
    }

    /// `v_lshlrev_b64` / `v_lshrrev_b64` / `v_ashrrev_b64`: a 64-bit pair
    /// shifted by a dword.
    ///
    /// Done as one 64-bit shift, not two 32-bit ones: a shift of 32 or more
    /// moves bits between the halves, and a pair of dword shifts can only say
    /// that by selecting between two forms. `Int64` is declared already (a
    /// device address is 64 bits wide) and SPIR-V's own 64-bit shift is exact,
    /// with the shift amount masked to six bits as the hardware's shifter does.
    pub(crate) fn shift64(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        name: &str,
    ) -> Result<Id, Error> {
        let u64_ = b.int(64, false);
        let i64_ = b.int(64, true);
        let u32_ = self.types.u32_;
        // `v_*rev_b64`/`i64` are reverse-order: `src0` is the 32-bit shift
        // amount (low 6 bits) and `src1` is the 64-bit register pair.
        let amount = self.unsigned_bits(b, inst, v.src[0]);
        let (low, high) = self.pair(b, inst, v.src[1]);
        let joined = self.combine(b, low, high);
        let whole = b.bitcast(u64_, joined);
        let sixty_three = b.constant_u32(63);
        let amount32 = b.bitwise_and(u32_, amount, sixty_three);
        let amount = b.uconvert(u64_, amount32);
        let shifted = match name {
            "v_lshlrev_b64" => b.shift_left(u64_, whole, amount),
            "v_lshrrev_b64" => b.shift_right_logical(u64_, whole, amount),
            _ => {
                let signed = b.bitcast(i64_, whole);
                let shifted = b.shift_right_arithmetic(i64_, signed, amount);
                b.bitcast(u64_, shifted)
            }
        };
        let out_low = b.uconvert(u32_, shifted);
        let literal = b.constant_u32(32);
        let thirty_two = b.uconvert(u64_, literal);
        let dropped = b.shift_right_logical(u64_, shifted, thirty_two);
        let out_high = b.uconvert(u32_, dropped);
        let out_low = b.bitcast(self.types.i32_, out_low);
        let out_high = b.bitcast(self.types.i32_, out_high);
        // The pair's low dword is the destination and the high one the next
        // register, which is how the console addresses a `b64`.
        let Some(dst) = v.dst else {
            return Err(unsupported(inst));
        };
        let reg = super::operands::register_of(dst);
        self.store_i32(b, reg, out_low);
        self.store_i32(b, next_dword(reg), out_high);
        Ok(out_low)
    }

    /// An operand's 64-bit pair as `(low, high)` dwords.
    pub(super) fn pair(&mut self, b: &mut Builder, inst: &Inst, operand: Operand) -> (Id, Id) {
        let low = self.bits_of(b, inst, operand);
        let reg = super::operands::register_of(operand);
        let high = match inst.read(next_dword(reg)) {
            Some(value) => self.load_i32(b, value),
            None => None,
        };
        let high = high.unwrap_or_else(|| b.constant_i32(0));
        (low, high)
    }

    /// `{high:low}` as one 64-bit integer value.
    pub(super) fn combine(&mut self, b: &mut Builder, low: Id, high: Id) -> Id {
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let low = b.bitcast(u32_, low);
        let high = b.bitcast(u32_, high);
        let low = b.uconvert(u64_, low);
        let high = b.uconvert(u64_, high);
        let literal = b.constant_u32(32);
        let thirty_two = b.uconvert(u64_, literal);
        let placed = b.shift_left(u64_, high, thirty_two);
        b.bitwise_or(u64_, low, placed)
    }

    /// An operand's `u32` bits, for the arms that read the dword unsigned.
    fn unsigned_bits(&mut self, b: &mut Builder, inst: &Inst, operand: Operand) -> Id {
        let bits = self.bits_of(b, inst, operand);
        b.bitcast(self.types.u32_, bits)
    }
}

/// Compile-time `u32` constant value of an inline-constant or literal operand.
fn const_u32(operand: Operand) -> Option<u32> {
    match operand {
        Operand::Literal(value) => Some(value),
        Operand::Const(code) if matches!(code, 128..=208 | 240..=248) => {
            Some(super::operands::const_value(code) as u32)
        }
        _ => None,
    }
}

/// The register holding the second dword of the pair at `reg`.
pub(crate) fn next_dword(reg: Reg) -> Reg {
    match reg {
        Reg::V(code) => Reg::V(code.wrapping_add(1)),
        Reg::S(code) => Reg::S(code.wrapping_add(1)),
        other => other,
    }
}
