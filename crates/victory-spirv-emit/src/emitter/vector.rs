//! Vector instructions: the VALU's arithmetic, comparisons and selects.
//!
//! Every arm reads its operands from their registers and writes its results
//! back, in the IR's own numbering, so the translated module has one
//! instruction per machine instruction and the register file is the state.
//!
//! A VOP3 instruction's operands pass through their modifiers (negate,
//! absolute) before the operation, and its result through the output
//! modifier and clamp after it. The SDWA and DPP forms are refused rather
//! than approximated: a wrong lane permutation or byte selection is a wrong
//! picture with no error anywhere.

use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::compare::is_compare;
use super::operands::register_of;
use super::trans::Glsl;
use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// One VALU instruction.
    pub(crate) fn vector(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Valu(v) = inst.fields.clone() else {
            return Err(unsupported(inst));
        };
        if matches!(inst.name(), "v_movrels_b32" | "v_movreld_b32") {
            return self.movrel(b, inst, &v);
        }
        // A DPP operand is a cross-lane permutation within the wave, which
        // nothing here does yet. An SDWA one is a bit move within the dword,
        // and `sdwa.rs` does both halves of it — unless the same operand is
        // named twice with two different selections, which a single read of
        // "the operand's bits" cannot express.
        let refused = match v.dpp {
            // A DPP16 control the emitter can express as a lane index is
            // handled by `src_bits`; anything else is refused rather than
            // guessed, because a wrong permutation is a wrong picture.
            Some(victory_shader::gfx10::Dpp::Row {
                ctrl,
                row_mask: _,
                bank_mask: _,
                bound_ctrl: _,
                ..
            }) if super::dpp::known(ctrl) => None,
            // Any other DPP16 control (an unknown shape) is refused by name.
            Some(victory_shader::gfx10::Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            }) => Some(format!(
                "{} with DPP ctrl={ctrl:#05x} row={row_mask} bank={bank_mask} bound={bound_ctrl}",
                inst.name()
            )),
            // A DPP8 selector is a lane index too, and `src_bits` computes it.
            Some(victory_shader::gfx10::Dpp::Lanes { .. }) => None,
            None if v.sdwa.is_some_and(|s| s.dst_sel == 7) => {
                Some(format!("{} with a reserved SDWA dst_sel", inst.name()))
            }
            None => None,
        };
        if let Some(what) = refused {
            return Err(Error::Unsupported {
                offset: inst.machine.offset,
                what: super::body::static_name(&what),
            });
        }
        let dst = match v.dst {
            // GFX10 `v_cmpx_*` writes EXEC and nothing else, whatever its
            // VOP3 form names (the IR records the same).
            _ if inst.name().starts_with("v_cmpx_") => Reg::S(victory_shader::ir::EXEC),
            Some(operand) => register_of(operand),
            None => return Err(unsupported(inst)),
        };
        let name = inst.name();
        // The operands, as bit patterns or floats, as the arm needs them.
        let i32_ = self.types.i32_;
        let f32_ = self.types.f32_;
        let bool_ = self.types.bool_;
        let zero = b.constant_i32(0);
        let one = b.constant_i32(1);

        let result: Id = match name {
            "v_mov_b32" => self.src_bits(b, inst, &v, 0),
            "v_add_u32" | "v_add_i32" => {
                let a = self.signed_of(b, inst, v.src[0], &v, 0);
                let c = self.signed_of(b, inst, v.src[1], &v, 1);
                b.iadd(i32_, a, c)
            }
            "v_sub_u32" | "v_sub_i32" => {
                let a = self.signed_of(b, inst, v.src[0], &v, 0);
                let c = self.signed_of(b, inst, v.src[1], &v, 1);
                b.isub(i32_, a, c)
            }
            // The low half of a 32-bit product, which is the whole of what
            // `v_mul_lo_u32` promises: `OpIMul` on the bits, signed or
            // unsigned, since the low 32 bits of a product are the same
            // either way (SPIR-V's `IMul` is sign-agnostic for exactly this
            // reason). A title's first frames call this on every index and
            // offset arithmetic, and without it no pipeline translated at
            // all -- `v_mul_lo_u32 has no SPIR-V form` refused the first two
            // pipelines a bound list asked for.
            "v_mul_lo_u32" | "v_mul_lo_i32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                b.imul(i32_, a, c)
            }
            // The high half of the unsigned product: `OpUMulExtended` gives
            // both halves as a struct, and the second member is the one this
            // keeps.
            "v_mul_hi_u32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                self.mul_hi_u32(b, a, c)
            }
            "v_and_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                b.bitwise_and(i32_, a, c)
            }
            "v_or_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                b.bitwise_or(i32_, a, c)
            }
            "v_xor_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                b.bitwise_xor(i32_, a, c)
            }
            "v_not_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                b.bitwise_not(i32_, a)
            }
            // `v_permlanex16_b32`: cross-16-lane nibble permutation of `src0`
            // using 4-bit selectors from `src1` (lanes 0..7) and `src2` (8..15).
            "v_permlanex16_b32" => self.permlanex16(b, inst, &v)?,
            // `v_cvt_pk_u8_f32`: one f32 clamped to `0.0..=1.0`, scaled to
            // 0..=255 and placed in byte `(S1 & 3)` of the destination, keeping
            // the other bytes.
            "v_cvt_pk_u8_f32" => {
                let f32_ = self.types.f32_;
                let u32_ = self.types.u32_;
                let value = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let byte = self.src_bits(b, inst, &v, 1);
                let previous = self.src_bits(b, inst, &v, 2);
                let zero = b.constant_f32(0.0);
                let one = b.constant_f32(1.0);
                // Clamp with IEEE minNum/maxNum so NaN safely becomes 0.0 before FToU.
                let clamped = self.glsl(b, f32_, Glsl::NMax, &[value, zero]);
                let clamped = self.glsl(b, f32_, Glsl::NMin, &[clamped, one]);
                let scale = b.constant_f32(255.0);
                let scaled = b.fmul(f32_, clamped, scale);
                let rounded = self.glsl(b, f32_, Glsl::RoundEven, &[scaled]);
                let number = b.convert_f_to_u(u32_, rounded);
                let mask = b.constant_u32(0xFF);
                let bits = b.bitwise_and(u32_, number, mask);
                // Byte index `S1[1:0]` scales by 8 bits (`at << 3`), not 3.
                let three = b.constant_u32(3);
                let byte_bits = b.bitcast(u32_, byte);
                let at = b.bitwise_and(u32_, byte_bits, three);
                let by = b.shift_left(u32_, at, three);
                let placed = b.shift_left(u32_, bits, by);
                let clear = b.shift_left(u32_, mask, by);
                let keep = b.bitwise_not(u32_, clear);
                let previous_bits = b.bitcast(u32_, previous);
                let old = b.bitwise_and(u32_, previous_bits, keep);
                let out = b.bitwise_or(u32_, old, placed);
                b.bitcast(i32_, out)
            }
            // `v_bcnt_u32_b32`: the number of set bits, `OpBitCount`.
            // `v_bfm_b32`: a mask of `size` bits at `offset`, the vector twin
            // of `s_bfm_b32`.
            "v_bfm_b32" => {
                let u32_ = self.types.u32_;
                let bool_ = self.types.bool_;
                let size = self.src_bits(b, inst, &v, 0);
                let offset = self.src_bits(b, inst, &v, 1);
                let thirty_one = b.constant_u32(31);
                let size_bits = b.bitcast(u32_, size);
                let offset_bits = b.bitcast(u32_, offset);
                let size = b.bitwise_and(u32_, size_bits, thirty_one);
                let offset = b.bitwise_and(u32_, offset_bits, thirty_one);
                let zero = b.constant_u32(0);
                let one_u = b.constant_u32(1);
                let empty = b.iequal(bool_, size, zero);
                let safe_size = b.select(u32_, empty, one_u, size);
                let all = b.constant_u32(!0u32);
                let thirty_two = b.constant_u32(32);
                let below = b.isub(u32_, thirty_two, safe_size);
                let reach = b.shift_right_logical(u32_, all, below);
                let mask = b.select(u32_, empty, zero, reach);
                let shifted = b.shift_left(u32_, mask, offset);
                b.bitcast(i32_, shifted)
            }
            "v_bcnt_u32_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                let count = b.bit_count(i32_, a);
                b.iadd(i32_, count, c)
            }
            "v_lshlrev_b32" => {
                let raw = self.src_bits(b, inst, &v, 0);
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, raw, mask31);
                let value = self.src_bits(b, inst, &v, 1);
                b.shift_left(i32_, value, shift)
            }
            "v_lshrrev_b32" => {
                let raw = self.src_bits(b, inst, &v, 0);
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, raw, mask31);
                let value = self.src_bits(b, inst, &v, 1);
                b.shift_right_logical(i32_, value, shift)
            }
            "v_ashrrev_i32" => {
                let raw = self.src_bits(b, inst, &v, 0);
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, raw, mask31);
                let value = self.src_bits(b, inst, &v, 1);
                b.shift_right_arithmetic(i32_, value, shift)
            }
            "v_add_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let sum = b.fadd(f32_, a, c);
                self.output_modifier(b, sum, &v)?
            }
            "v_sub_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let difference = b.fsub(f32_, a, c);
                self.output_modifier(b, difference, &v)?
            }
            // The reversed form, `src1 - src0`: each source keeps its own
            // modifiers, which belong to the operand rather than the order.
            "v_subrev_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let difference = b.fsub(f32_, c, a);
                self.output_modifier(b, difference, &v)?
            }
            "v_mul_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let product = b.fmul(f32_, a, c);
                self.output_modifier(b, product, &v)?
            }
            "v_min_f32" | "v_max_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let op = if name == "v_min_f32" {
                    super::trans::Glsl::NMin
                } else {
                    super::trans::Glsl::NMax
                };
                let picked = self.glsl(b, f32_, op, &[a, c]);
                self.output_modifier(b, picked, &v)?
            }
            // `a * b + c`, fused: one instruction on the console and one in
            // SPIR-V, so the rounding is the hardware's in both.
            // `a * b + c`, fused: one instruction on the console and one in
            // SPIR-V, so the rounding is the hardware's in both. The VOP2
            // forms carry two sources (`v_mad_f32` a literal third), so the
            // accumulator is the destination's own value, which is what the
            // hardware reads.
            // The `mk`/`ak` forms carry their literal as a source the decoder
            // already puts in place (`fields::valu`: `a * K + c`, `a * b + K`),
            // so they are this same three-source form.
            "v_fmac_f32" | "v_fma_f32" | "v_mad_f32" | "v_fmaak_f32" | "v_fmamk_f32"
            | "v_madak_f32" | "v_madmk_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let d = match v.src.get(2).copied() {
                    Some(third) => self.float_of(b, inst, third, Some(&v), 2)?,
                    None => {
                        let value = inst.read(dst);
                        match value.and_then(|v| self.load_f32(b, v)) {
                            Some(float) => float,
                            None => b.constant_f32(0.0),
                        }
                    }
                };
                // GLSL.std.450's Fma, not a core opcode: SPIR-V has none,
                // and the id this used to write (259) is `OpGroupAsyncCopy`,
                // which is why every module with a fused multiply-add in it
                // failed `spirv-val` with "End of input reached while
                // decoding OpGroupAsyncCopy".
                let out = self.glsl(b, f32_, Glsl::Fma, &[a, c, d]);
                self.output_modifier(b, out, &v)?
            }
            "v_mac_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                // `D = S0 * S1 + D`: the accumulator is the destination's own
                // old value (the second operand's own value was `S0` here).
                let d = match inst.read(dst).and_then(|value| self.load_f32(b, value)) {
                    Some(float) => float,
                    None => b.constant_f32(0.0),
                };
                let sum = b.fmul(f32_, a, c);
                let out = b.fadd(f32_, sum, d);
                self.output_modifier(b, out, &v)?
            }
            // `1 / x`, with the hardware's approximation off: SPIR-V's
            // `OpFDiv` is the exact divide, and the console's `iflag` form
            // only promises a reciprocal, so the exact one is at least as
            // good.
            "v_rcp_iflag_f32" | "v_rcp_f32" => {
                let one = b.constant_f32(1.0);
                let c = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let out = b.fdiv(f32_, one, c);
                self.output_modifier(b, out, &v)?
            }
            // The no-carry integer add (VOP3's `v_add_nc_u32`): the same
            // `OpIAdd`, since the console's carry flag has no reader here.
            "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                match name {
                    "v_add_nc_u32" => b.iadd(i32_, a, c),
                    "v_sub_nc_u32" => b.isub(i32_, a, c),
                    _ => b.isub(i32_, c, a),
                }
            }
            // `v_writelane_b32 vdst, src0, lane`: writes `src0` only into the
            // target lane of `vdst`, keeping all other lanes' previous values.
            "v_writelane_b32" => {
                // The lane is the second source; one at or past the host's
                // wave belongs to the other half (PLAN §24 R7).
                if let Some(past) = self.lane_past_host_wave(inst, v.src.get(1).copied()) {
                    return Err(past);
                }
                if self.split_wave()
                    && let Reg::V(reg) = dst
                    && let Some(lane) = super::wave::constant_lane(v.src[1])
                    && let Some(&var) = self.hi_lane_spills.get(&(reg, lane))
                {
                    let new_val = self.bits_of(b, inst, v.src[0]);
                    b.store(var, new_val);
                    return Ok(());
                }
                self.write_lane(b, inst, &v, dst)?
            }
            // Bitfield insert: `(a & b) | (!a & c)`, a mask choosing each bit from
            // `b` or `c` -- `copysign(1.0, x)` is `v_bfi_b32 0x7fffffff, 1.0, x`.
            "v_bfi_b32" => {
                let mask = self.src_bits(b, inst, &v, 0);
                let from = self.src_bits(b, inst, &v, 1);
                let rest = self.src_bits(b, inst, &v, 2);
                let kept = b.bitwise_and(i32_, mask, from);
                let inverse = b.bitwise_not(i32_, mask);
                let other = b.bitwise_and(i32_, inverse, rest);
                b.bitwise_or(i32_, kept, other)
            }
            // A 64-bit shift of a register pair: `v_lshlrev_b64` and its
            // rightward forms. The pair is one 64-bit value, so the shift is
            // SPIR-V's own.
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" | "v_ashrrev_b64" => {
                self.shift64(b, inst, &v, name)?;
                return Ok(());
            }
            // `v_mul_u32_u24`: `S0[23:0] * S1[23:0]`, the offset arithmetic.
            "v_mul_u32_u24" => self.mul_u24(b, inst, &v)?,
            // `v_xad_u32`: `a ^ b + c`, one instruction on the console.
            "v_xad_u32" => self.xad(b, inst, &v)?,
            // `v_add_co_u32` / `v_subrev_co_u32`: the add or reverse subtract
            // with SCC set to the carry or borrow out.
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" => {
                self.add_co(b, inst, &v, name)?
            }
            // `v_alignbit_b32` / `v_alignbyte_b32`: the 64-bit `{src0:src1}`
            // shifted right by `src2 & 31` (bit) or `(src2 & 3) * 8` (byte),
            // keeping the low dword.
            "v_alignbit_b32" | "v_alignbyte_b32" => self.align(b, inst, &v, name)?,
            // The three-input forms: `a | b | c`, and `a + b + c`. Both are
            // two of the instruction the name says.
            "v_or3_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                let d = self.src_bits(b, inst, &v, 2);
                let first = b.bitwise_or(i32_, a, c);
                b.bitwise_or(i32_, first, d)
            }
            // `v_bfrev_b32`: the dword reversed, bit 0 to bit 31.
            "v_bfrev_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                b.bit_reverse(i32_, a)
            }
            // `v_ffbl_b32`: the index of the least significant set bit, or -1
            // when there is none, which is exactly `FindILsb`.
            "v_ffbl_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                self.glsl(b, i32_, Glsl::FindILsb, &[a])
            }
            // `v_add_lshl_u32`: `(a + b) << (c & 31)`, an address in one instruction.
            "v_add_lshl_u32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                let raw = self.src_bits(b, inst, &v, 2);
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, raw, mask31);
                let sum = b.iadd(i32_, a, c);
                b.shift_left(i32_, sum, shift)
            }
            // `v_add_co_ci_u32`: `a + b + carry_in`, with SCC set to the carry
            // out. The carry in is the SCC dword, which [`Self::load_bit`]
            // reads as 1 or 0; the carry out is a wrap, which is one compare
            // per add.
            "v_add_co_ci_u32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                // The carry in is the third source's low bit, read as data.
                let carry_bits = self.src_bits(b, inst, &v, 2);
                let carry = b.bitwise_and(i32_, carry_bits, one);
                let partial = b.iadd(i32_, a, c);
                let sum = b.iadd(i32_, partial, carry);
                let wrapped = b.ult(bool_, partial, a);
                let wrapped_again = b.ult(bool_, sum, partial);
                let out = b.logical_or(bool_, wrapped, wrapped_again);
                self.store_carry(b, &v, out);
                sum
            }
            "v_add3_u32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                let d = self.src_bits(b, inst, &v, 2);
                let first = b.iadd(i32_, a, c);
                b.iadd(i32_, first, d)
            }
            // `v_mad_legacy_f32`: DX9 legacy MAD where `0.0 * anything = +0.0`
            // (so `0.0 * Inf/NaN + d == 0.0 + d`), plus VOP3 output modifiers.
            "v_mad_legacy_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let d = match v.src.get(2).copied() {
                    Some(third) => self.float_of(b, inst, third, Some(&v), 2)?,
                    None => b.constant_f32(0.0),
                };
                let zero = b.constant_f32(0.0);
                let a_zero = b.ford_equal(bool_, a, zero);
                let c_zero = b.ford_equal(bool_, c, zero);
                let zero_prod = b.logical_or(bool_, a_zero, c_zero);
                let mad = self.glsl(b, f32_, Glsl::Fma, &[a, c, d]);
                let zero_sum = b.fadd(f32_, zero, d);
                let out = b.select(f32_, zero_prod, zero_sum, mad);
                self.output_modifier(b, out, &v)?
            }
            // The three-input bitwise form: `(a & b) | c`.
            "v_and_or_b32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                let d = self.src_bits(b, inst, &v, 2);
                let and = b.bitwise_and(i32_, a, c);
                b.bitwise_or(i32_, and, d)
            }
            // `(a << b) + c`: the first source shifts by the second, then the
            // third is added (RDNA `V_LSHL_ADD_U32`). It was `(b + c) << a`,
            // which made a vertex shader's `idx * 6` into `((idx << 1) + 2) << idx`
            // and sent every glyph quad of a string but one off the screen.
            "v_lshl_add_u32" => {
                let value = self.src_bits(b, inst, &v, 0);
                let raw = self.src_bits(b, inst, &v, 1);
                let extra = self.src_bits(b, inst, &v, 2);
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, raw, mask31);
                let shifted = b.shift_left(i32_, value, shift);
                b.iadd(i32_, shifted, extra)
            }
            // `v_mul_legacy_f32`: DX9 legacy multiply where `0.0 * anything = +0.0`
            // (so `0.0 * Inf/NaN == +0.0`), plus VOP3 output modifiers and clamp.
            "v_mul_legacy_f32" | "v_mul_f32_legacy" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let zero = b.constant_f32(0.0);
                let a_zero = b.ford_equal(bool_, a, zero);
                let c_zero = b.ford_equal(bool_, c, zero);
                let zero_prod = b.logical_or(bool_, a_zero, c_zero);
                let product = b.fmul(f32_, a, c);
                let out = b.select(f32_, zero_prod, zero, product);
                self.output_modifier(b, out, &v)?
            }
            // `f32(byte n)` of a dword: bits 7:0, 15:8, 23:16, 31:24.
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let byte = u32::from(name.as_bytes()[name.len() - 1] - b'0');
                let out = self.cvt_ubyte(b, inst, &v, byte);
                self.output_modifier(b, out, &v)?
            }
            // `(S0 << S1[4:0]) | S2`, an address built in two.
            "v_lshl_or_b32" => self.lshl_or(b, inst, &v)?,
            // `S0[23:0] * S1[23:0] + S2`, the offset arithmetic.
            "v_mad_u32_u24" => self.mad_u24(b, inst, &v)?,
            // `v_bfe_u32`: the `width`-bit field at `offset`.
            "v_bfe_u32" | "v_bfe_i32" => self.bfe(b, inst, &v, name == "v_bfe_i32")?,
            // `v_perm_b32`: four bytes picked out of `{src0:src1}`.
            "v_perm_b32" => self.permute(b, inst, &v)?,
            // The lane's index within its wave: the console's
            // `v_mbcnt_lo_u32_b32` / `v_mbcnt_hi_u32_b32`: lane-ID idiom when
            // `src0 == -1`, or active-lane exclusive prefix count otherwise.
            "v_mbcnt_lo_u32_b32" => self.mbcnt(b, inst, &v, false)?,
            "v_mbcnt_hi_u32_b32" => self.mbcnt(b, inst, &v, true)?,
            // Every lane's copy of the first active lane's value: a wave
            // broadcast, `OpGroupNonUniformBroadcastFirst`.
            "v_readfirstlane_b32" => self.first_lane(b, inst, &v)?,
            // `v_readlane_b32` names its lane in an SGPR, so it is a shuffle
            // to that index and not the first active lane's value: folding
            // the two read lane 0 where the program named lane 33. The index
            // is masked to the wave's own width, which is what makes it a
            // lane of this wave rather than of a 32-lane host subgroup.
            "v_readlane_b32" => {
                // A uniform point on a split wave exchanged it through
                // workgroup memory already (`lane_xchg.rs`).
                if let Some(word) = self.take_lane_xchg() {
                    word
                } else {
                    if let Some(past) = self.lane_past_host_wave(inst, v.src.get(1).copied()) {
                        return Err(past);
                    }
                    self.read_lane(b, inst, &v)?
                }
            }
            // A compare writes a lane mask. Its value as a dword is the
            // per-lane condition, which is what a lane reading its own bit
            // sees; a mask read as data goes through a ballot.
            _ if is_compare(name) => {
                let condition = self.compare(b, inst, name, &v)?;
                b.select(i32_, condition, one, zero)
            }
            _ => self.vector_more(b, inst, &v, dst)?,
        };
        // A register variable holds `i32`, so a float-producing arm's result
        // is bitcast back before the store (`spirv-val`: "pointer's type
        // does not match object's type").
        let result = if Self::produces_float(name) {
            b.bitcast(i32_, result)
        } else {
            result
        };
        // A DPP16 writes only the lanes its row/bank masks name — and, for a
        // `row_shl`/`row_shr` whose source leaves the row, only those lanes
        // `bound_ctrl` allows, reading zero in them when it is set. The lanes
        // it does not write keep the destination's old word.
        let result = match v.dpp {
            Some(victory_shader::gfx10::Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            }) if super::dpp::known(ctrl) => {
                self.dpp_write(b, ctrl, row_mask, bank_mask, bound_ctrl, inst, dst, result)?
            }
            _ => result,
        };
        // An SDWA destination selects which bytes of the dword receive the
        // result and what the rest hold, so the dword is assembled before the
        // store rather than after it.
        let result = if v.sdwa.is_some() {
            let previous = inst.read(dst).and_then(|value| self.load_i32(b, value));
            self.sdwa_destination(b, &v, previous, result)
        } else {
            result
        };
        self.store_i32(b, dst, result);
        if is_compare(name) && !name.starts_with("v_cmpx_") {
            let pred = b.inotequal(self.types.bool_, result, zero);
            self.record_wave_mask_ballot(b, dst, pred);
        }
        Ok(())
    }
}
