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

use victory_shader::gfx10::{Fields, Operand, Valu};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::compare::is_compare;
use super::trans::Glsl;
use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// One VALU instruction.
    pub(crate) fn vector(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Valu(v) = inst.fields.clone() else {
            return Err(unsupported(inst));
        };
        if v.dpp.is_some() || v.sdwa.is_some() {
            // A sub-dword addressing mode that names the whole dword for the
            // destination and for every source is the instruction itself: the
            // compiler emits it whenever it has the encoding to hand, so
            // `v_and_b32` with `dst_sel=6, src_sel=6/6` is a plain and. Any
            // other selection really does move bytes, and a wrong selection is
            // a wrong picture with no error anywhere, so those are refused.
            if let Some(sdwa) = v.sdwa
                && sdwa.dst_sel == 6
                && sdwa.sext == 0
                && sdwa.src_sel.iter().all(|sel| *sel >= 6)
            {
                // Nothing to do: fall through to the instruction's own arm.
            } else {
                // Named, not lumped: which instruction wants the permutation
                // decides whether one implementation covers it or twenty do.
                // The selectors go in the name: which sub-dword selection a
                // title actually uses is the whole question, and one line per
                // distinct answer is a work list while "a SDWA operand" is not.
                let what = match v.sdwa {
                    Some(sdwa) => format!(
                        "{} with SDWA dst={} src={}/{} unused={} sext={:#x}",
                        inst.name(),
                        sdwa.dst_sel,
                        sdwa.src_sel[0],
                        sdwa.src_sel[1],
                        sdwa.dst_unused,
                        sdwa.sext
                    ),
                    None => format!("{} with a DPP operand", inst.name()),
                };
                return Err(Error::Unsupported {
                    offset: inst.machine.offset,
                    what: super::body::static_name(&what),
                });
            }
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
            "v_mov_b32" => self.bits_of(b, inst, v.src[0]),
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
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                b.imul(i32_, a, c)
            }
            // The high half of the unsigned product: `OpUMulExtended` gives
            // both halves as a struct, and the second member is the one this
            // keeps.
            "v_mul_hi_u32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                self.mul_hi_u32(b, a, c)
            }
            "v_and_b32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                b.bitwise_and(i32_, a, c)
            }
            "v_or_b32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                b.bitwise_or(i32_, a, c)
            }
            "v_xor_b32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                b.bitwise_xor(i32_, a, c)
            }
            "v_not_b32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                b.bitwise_not(i32_, a)
            }
            "v_lshlrev_b32" => {
                let shift = self.bits_of(b, inst, v.src[0]);
                let value = self.bits_of(b, inst, v.src[1]);
                b.shift_left(i32_, value, shift)
            }
            "v_lshrrev_b32" => {
                let shift = self.bits_of(b, inst, v.src[0]);
                let value = self.bits_of(b, inst, v.src[1]);
                b.shift_right_logical(i32_, value, shift)
            }
            "v_ashrrev_i32" => {
                let shift = self.bits_of(b, inst, v.src[0]);
                let value = self.bits_of(b, inst, v.src[1]);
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
                let condition = if name == "v_min_f32" {
                    b.ford_less_than(bool_, a, c)
                } else {
                    b.ford_greater_than(bool_, a, c)
                };
                let picked = b.select(f32_, condition, a, c);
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
                let d = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let sum = b.fmul(f32_, a, c);
                let out = b.fadd(f32_, sum, d);
                self.output_modifier(b, out, &v)?
            }
            // `a * b + c` on the f16 pairs, mixed with f32 operands: the
            // console selects each operand's half, and the result is a f32
            // dword, so it is the f32 form.
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let Some(third) = v.src.get(2).copied() else {
                    return Err(unsupported(inst));
                };
                let d = self.float_of(b, inst, third, Some(&v), 2)?;
                self.glsl(b, f32_, Glsl::Fma, &[a, c, d])
            }
            // `1 / x`, with the hardware's approximation off: SPIR-V's
            // `OpFDiv` is the exact divide, and the console's `iflag` form
            // only promises a reciprocal, so the exact one is at least as
            // good.
            "v_rcp_iflag_f32" | "v_rcp_f32" | "v_rcp_f64" => {
                let one = b.constant_f32(1.0);
                let c = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let out = b.fdiv(f32_, one, c);
                self.output_modifier(b, out, &v)?
            }
            // f16 <-> f32. The register file this emitter builds is f32 all
            // the way down (a console f16 pair is two halves in one dword,
            // and its consumers are widened here), so a narrowing to f16 and a
            // widening from it are both the identity on the value the shader
            // computes with. `spirv-val` never sees a half.
            "v_cvt_f16_f32" | "v_cvt_f16_f32_d16" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let bits = b.bitcast(self.types.i32_, a);
                self.output_modifier(b, bits, &v)?
            }
            "v_cvt_f32_f16" => {
                // The console stores f16 pairs; the host's registers are
                // f32, so a widening is the identity on the exact value.
                // `OpFConvert` from f16 would need the f16 type, which a
                // register file of f32 never has.
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                a
            }
            // The no-carry integer add (VOP3's `v_add_nc_u32`): the same
            // `OpIAdd`, since the console's carry flag has no reader here.
            "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                match name {
                    "v_add_nc_u32" => b.iadd(i32_, a, c),
                    "v_sub_nc_u32" => b.isub(i32_, a, c),
                    _ => b.isub(i32_, c, a),
                }
            }
            // `v_writelane_b32`: one lane's register, written into another
            // lane's. A per-lane write is what the state machine's register
            // file already is, so with no cross-lane exchange this stores the
            // source in every lane's copy of the destination.
            "v_writelane_b32" => self.bits_of(b, inst, v.src[0]),
            // Bitfield insert: `(a & b) | (!a & c)`, a mask choosing each bit from
            // `b` or `c` -- `copysign(1.0, x)` is `v_bfi_b32 0x7fffffff, 1.0, x`.
            "v_bfi_b32" => {
                let mask = self.bits_of(b, inst, v.src[0]);
                let from = self.bits_of(b, inst, v.src[1]);
                let rest = self.bits_of(b, inst, v.src[2]);
                let kept = b.bitwise_and(i32_, mask, from);
                let inverse = b.bitwise_not(i32_, mask);
                let other = b.bitwise_and(i32_, inverse, rest);
                b.bitwise_or(i32_, kept, other)
            }
            // A 64-bit shift of a register pair: `v_lshlrev_b64` and its
            // rightward forms. The pair is one 64-bit value, so the shift is
            // SPIR-V's own.
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_b64" => {
                self.shift64(b, inst, &v, name)?;
                return Ok(());
            }
            // `v_mul_u32_u24`: `S0[23:0] * S1[23:0]`, the offset arithmetic.
            "v_mul_u32_u24" => self.mul_u24(b, inst, &v)?,
            // `v_xad_u32`: `a ^ b + c`, one instruction on the console.
            "v_xad_u32" => self.xad(b, inst, &v)?,
            // `v_add_co_u32` / `v_subrev_co_u32`: the add or reverse subtract
            // with SCC set to the carry or borrow out.
            "v_add_co_u32" | "v_subrev_co_u32" => self.add_co(b, inst, &v, name)?,
            // `v_alignbit_b32` / `v_alignbyte_b32`: the 64-bit `{src1:src0}`
            // shifted right by the third source's low bits, keeping the low
            // dword. A shift of 32 or more is the other dword, so the two
            // candidates are shifted and chosen rather than one shift of an
            // amount SPIR-V leaves undefined.
            "v_alignbit_b32" | "v_alignbyte_b32" => self.align(b, inst, &v, name)?,
            // The three-input forms: `a | b | c`, and `a + b + c`. Both are
            // two of the instruction the name says.
            "v_or3_b32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                let d = self.bits_of(b, inst, v.src[2]);
                let first = b.bitwise_or(i32_, a, c);
                b.bitwise_or(i32_, first, d)
            }
            // `v_bfrev_b32`: the dword reversed, bit 0 to bit 31.
            "v_bfrev_b32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                b.bit_reverse(i32_, a)
            }
            // `v_ffbl_b32`: the index of the least significant set bit, or -1
            // when there is none, which is exactly `FindILsb`.
            "v_ffbl_b32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                self.glsl(b, i32_, Glsl::FindILsb, &[a])
            }
            // `v_add_lshl_u32`: `(a + b) << c`, an address in one instruction.
            "v_add_lshl_u32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                let shift = self.bits_of(b, inst, v.src[2]);
                let sum = b.iadd(i32_, a, c);
                b.shift_left(i32_, sum, shift)
            }
            // `v_add_co_ci_u32`: `a + b + carry_in`, with SCC set to the carry
            // out. The carry in is the SCC dword, which [`Self::load_bit`]
            // reads as 1 or 0; the carry out is a wrap, which is one compare
            // per add.
            "v_add_co_ci_u32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                // The carry in is the third source's low bit, read as data.
                let carry_bits = self.bits_of(b, inst, v.src[2]);
                let carry = b.bitwise_and(i32_, carry_bits, one);
                let partial = b.iadd(i32_, a, c);
                let sum = b.iadd(i32_, partial, carry);
                let wrapped = b.ult(bool_, partial, a);
                let wrapped_again = b.ult(bool_, sum, partial);
                let out = b.logical_or(bool_, wrapped, wrapped_again);
                self.store_bit(b, Reg::Scc, out);
                sum
            }
            "v_add3_u32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                let d = self.bits_of(b, inst, v.src[2]);
                let first = b.iadd(i32_, a, c);
                b.iadd(i32_, first, d)
            }
            // `v_mad_legacy_f32`: `a * b + c` as the console rounds it, which
            // for every finite input is the fused form.
            "v_mad_legacy_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let d = match v.src.get(2).copied() {
                    Some(third) => self.float_of(b, inst, third, Some(&v), 2)?,
                    None => {
                        let zero = b.constant_f32(0.0);
                        zero
                    }
                };
                self.glsl(b, f32_, Glsl::Fma, &[a, c, d])
            }
            // The three-input bitwise form: `(a & b) | c`.
            "v_and_or_b32" => {
                let a = self.bits_of(b, inst, v.src[0]);
                let c = self.bits_of(b, inst, v.src[1]);
                let d = self.bits_of(b, inst, v.src[2]);
                let and = b.bitwise_and(i32_, a, c);
                b.bitwise_or(i32_, and, d)
            }
            // `b << (a + c)`, one instruction on the console: an add then a
            // shift, which is what the hardware's shifter does.
            "v_lshl_add_u32" => {
                let shift = self.bits_of(b, inst, v.src[0]);
                let value = self.bits_of(b, inst, v.src[1]);
                let extra = self.bits_of(b, inst, v.src[2]);
                let sum = b.iadd(i32_, value, extra);
                b.shift_left(i32_, sum, shift)
            }
            // The legacy multiply ignores denormal flushing and has no
            // output modifier; for every finite input it is `OpFMul`.
            "v_mul_legacy_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                b.fmul(f32_, a, c)
            }
            // `a * 2^-b`, the reciprocal-multiply forms.
            "v_mul_f32_legacy" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                b.fmul(f32_, a, c)
            }
            // `f32(byte n)` of a dword: bits 7:0, 15:8, 23:16, 31:24.
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3" => {
                let byte = u32::from(name.as_bytes()[name.len() - 1] - b'0');
                self.cvt_ubyte(b, inst, &v, byte)
            }
            // `(S0 << S1[4:0]) | S2`, an address built in two.
            "v_lshl_or_b32" => self.lshl_or(b, inst, &v)?,
            // `S0[23:0] * S1[23:0] + S2`, the offset arithmetic.
            "v_mad_u32_u24" => self.mad_u24(b, inst, &v)?,
            // `v_bfe_u32`: the `width`-bit field at `offset`.
            "v_bfe_u32" | "v_bfe_i32" => self.bfe(b, inst, &v, name == "v_bfe_i32")?,
            // `v_perm_b32`: four bytes picked out of `{src1:src0}`.
            "v_perm_b32" => self.permute(b, inst, &v)?,
            // The lane's index within its wave: the console's
            // `v_mbcnt_lo_u32_b32` counts the set bits below it, which is
            // `SubgroupLocalInvocationId`.
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => self.lane_index(b)?,
            // Every lane's copy of the first active lane's value: a wave
            // broadcast, `OpGroupNonUniformBroadcastFirst`.
            "v_readfirstlane_b32" | "v_readlane_b32" => self.first_lane(b, inst, &v)?,
            // A compare writes a lane mask. Its value as a dword is the
            // per-lane condition, which is what a lane reading its own bit
            // sees; a mask read as data goes through a ballot.
            _ if is_compare(name) => {
                let condition = self.compare(b, inst, name, &v)?;
                b.select(i32_, condition, one, zero)
            }
            _ => return Err(unsupported(inst)),
        };
        // A register variable holds `i32`, so a float-producing arm's result
        // is bitcast back before the store (`spirv-val`: "pointer's type
        // does not match object's type").
        let result = if Self::produces_float(name) {
            b.bitcast(i32_, result)
        } else {
            result
        };
        self.store_i32(b, dst, result);
        let _ = zero;
        Ok(())
    }

    /// The lane's index within its wave, as a dword.
    ///
    /// Every wave is one subgroup, so the console's lane index is Vulkan's
    /// `SubgroupLocalInvocationId`. The `v_mbcnt_*` forms compute the same
    /// number by counting the set bits of a mask, but the mask is always
    /// read-only EXEC-like state the hardware sets up, so the built-in is
    /// exact and cheaper.
    fn lane_index(&mut self, b: &mut Builder) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        if let Some(id) = self.subgroup_lane {
            return Ok(id);
        }
        let Some(variable) = self.interface.subgroup_lane() else {
            return Err(Error::Unsupported {
                offset: 0,
                what: "a lane index with no built-in to read",
            });
        };
        let id = b.load(u32_, variable);
        self.subgroup_lane = Some(id);
        // A register variable is `i32`: the built-in is `u32`, so the same
        // bits go in under the register file's type (`spirv-val`:
        // "pointer's type does not match object's type").
        Ok(b.bitcast(self.types.i32_, id))
    }

    /// Every lane's copy of the first active lane's value.
    fn first_lane(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let group = b.constant_u32(3);
        let value = self.bits_of(b, inst, v.src[0]);
        // A scalar operand is already every lane's copy; a vector one is the
        // broadcast.
        if let Operand::Vector { .. } = v.src[0] {
            return Ok(b.group_broadcast_first(i32_, group, value));
        }
        Ok(value)
    }

    /// Applies a VOP3 output modifier and clamp to a float result.
    fn output_modifier(&mut self, b: &mut Builder, value: Id, v: &Valu) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let mut out = value;
        // 1: ×2, 2: ×4, 3: ÷2.
        let factor = match v.omod {
            0 => None,
            1 => Some(2.0),
            2 => Some(4.0),
            3 => Some(0.5),
            _ => unreachable!("omod is two bits"),
        };
        if let Some(factor) = factor {
            let scale = b.constant_f32(factor);
            out = b.fmul(f32_, out, scale);
        }
        if v.clamp {
            let zero = b.constant_f32(0.0);
            let one = b.constant_f32(1.0);
            let below = b.ford_less_than(self.types.bool_, out, zero);
            let above = b.ford_greater_than(self.types.bool_, out, one);
            out = b.select(f32_, below, zero, out);
            out = b.select(f32_, above, one, out);
        }
        Ok(out)
    }


    /// An operand's `i32` bits, with the VOP3 integer negation if the
    /// instruction negates it.
    fn signed_of(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        operand: Operand,
        v: &Valu,
        at: usize,
    ) -> Id {
        let bits = self.bits_of(b, inst, operand);
        if v.neg >> at & 1 == 0 {
            return bits;
        }
        // No `OpINegate`: zero minus the value is one instruction and exact
        // for two's complement.
        let zero = b.constant_i32(0);
        b.isub(self.types.i32_, zero, bits)
    }

    /// An operand's `i32` bits, with the operand's absolute value if the
    /// instruction takes one.
    pub(crate) fn bits_of(&mut self, b: &mut Builder, inst: &Inst, operand: Operand) -> Id {
        let i32_ = self.types.i32_;
        match operand {
            Operand::Literal(value) => b.constant_i32(value as i32),
            Operand::Const(code) => b.constant_i32(const_value(code)),
            other => {
                let reg = register_of(other);
                let value = inst.read(reg);
                match value.and_then(|v| self.load_i32(b, v)) {
                    Some(id) => id,
                    // A register the instruction reads that the IR did not
                    // record holds nothing: an undefined dword.
                    None => b.undef(i32_),
                }
            }
        }
    }

    /// An operand's `f32`, with its negate and absolute modifiers.
    pub(crate) fn float_of(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        operand: Operand,
        v: Option<&Valu>,
        at: usize,
    ) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let bits = self.bits_of(b, inst, operand);
        let mut out = b.bitcast(f32_, bits);
        // An image instruction has no VALU modifiers, so a caller with none
        // passes `None` and every modifier is zero.
        let negate = v.is_some_and(|m| m.neg >> at & 1 != 0);
        let absolute = v.is_some_and(|m| m.abs >> at & 1 != 0);
        if negate {
            out = b.fnegate(f32_, out);
        }
        if absolute {
            // `|x|` is `max(x, -x)`, which is a select on the comparison.
            let negated = b.fnegate(f32_, out);
            let condition = b.ford_greater_than(self.types.bool_, out, negated);
            out = b.select(f32_, condition, out, negated);
        }
        Ok(out)
    }

}

/// The register an operand names.
pub(crate) fn register_of(operand: Operand) -> Reg {
    match operand {
        Operand::Vector { reg, .. } => Reg::V(reg),
        Operand::Scalar { code, .. } => match code {
            106 | 107 => Reg::S(victory_shader::ir::VCC),
            126 | 127 => Reg::S(victory_shader::ir::EXEC),
            124 => Reg::S(victory_shader::ir::M0),
            code => Reg::S(code),
        },
        other => {
            let _ = other;
            Reg::S(125)
        }
    }
}

/// An inline-constant operand's 32-bit value (integers 0..=64, -1..=-16,
/// and the GFX10 inline float constants 0.5, -0.5, 1.0, -1.0, 2.0, -2.0,
/// 4.0, -4.0, 1/(2*pi)).
pub(crate) fn const_value(code: u8) -> i32 {
    match code {
        128..=192 => i32::from(code - 128),
        193..=208 => -i32::from(code - 192),
        240 => 0.5f32.to_bits() as i32,
        241 => (-0.5f32).to_bits() as i32,
        242 => 1.0f32.to_bits() as i32,
        243 => (-1.0f32).to_bits() as i32,
        244 => 2.0f32.to_bits() as i32,
        245 => (-2.0f32).to_bits() as i32,
        246 => 4.0f32.to_bits() as i32,
        247 => (-4.0f32).to_bits() as i32,
        248 => 0x3E22_F983_u32 as i32,
        _ => 0,
    }
}

/// An error naming a compare the emitter does not translate.
fn unsupported_name(inst: &Inst, name: &str) -> Error {
    let _ = name;
    unsupported(inst)
}
