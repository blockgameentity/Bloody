//! Scalar instructions: the SALU and its immediate forms.
//!
//! A scalar instruction runs once per wave, so every lane holds the same
//! value; that is one `i32` in one function variable, exactly as a vector
//! instruction's is per lane. Nothing here needs to know the wave's size.

use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// One scalar instruction.
    pub(crate) fn scalar(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let _ = imm;
        let name = inst.name();
        // Instructions with no value of their own: the mode registers SPIR-V
        // does not have (a float mode is denormal handling and rounding, and
        // Vulkan's is its own), and the vertex-fetch call whose results come
        // in as user SGPRs rather than from the call.
        if matches!(
            name,
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_version" | "s_swappc_b64" | "s_setpc_b64"
        ) || name.starts_with("s_waitcnt")
        {
            return Ok(());
        }
        // `s_wqm` widens a mask to whole quads. A lane's own bit is in its
        // quad exactly when the bit is set, so per lane the result is the
        // source; the widening only matters for lanes that do not run.
        if name == "s_wqm_b32" || name == "s_wqm_b64" {
            let dst_operand = dst.unwrap_or(victory_shader::gfx10::Operand::Literal(0));
            let dst = super::operands::register_of(dst_operand);
            // Of a live mask past a kill dead lanes run on from: every lane here (`quad_kill.rs`).
            let all = victory_shader::structure::quad_live::widened(inst).is_some_and(|v| self.st.quad.live.contains(&v));
            let a = match src.first() {
                _ if all => b.constant_i32(1),
                Some(operand) => self.scalar_operand(b, inst, *operand),
                None => b.constant_i32(0),
            };
            self.store_i32(b, dst, a);
            if name == "s_wqm_b64"
                && let Reg::S(code) = dst
            {
                let hi = match src.first() {
                    _ if all => a,
                    Some(operand) => self.high_dword(b, inst, *operand),
                    None => b.constant_i32(0),
                };
                self.store_i32(b, Reg::S(code.wrapping_add(1)), hi);
            }
            return Ok(());
        }
        // `s_addk_i32` / `s_mulk_i32`: the *destination* is the accumulator and
        // the other operand is the embedded literal, so the instruction has no
        // source field at all and reading one refused every shader that used
        // one for a loop's step.
        if matches!(name, "s_addk_i32" | "s_mulk_i32") {
            let operand = dst.unwrap_or(victory_shader::gfx10::Operand::Literal(0));
            let dst = super::operands::register_of(operand);
            let old = self.load_reg_i32(b, dst);
            let literal = b.constant_i32(i32::from(imm.unwrap_or(0) as i16));
            let out = if name == "s_addk_i32" {
                b.iadd(self.types.i32_, old, literal)
            } else {
                b.imul(self.types.i32_, old, literal)
            };
            self.store_i32(b, dst, out);
            if name == "s_addk_i32" {
                self.store_scc_addk(b, old, literal, out);
            }
            return Ok(());
        }
        let dst_operand = dst.unwrap_or(victory_shader::gfx10::Operand::Literal(0));
        let dst = super::operands::register_of(dst_operand);
        let a_reg = src.first().copied().unwrap_or(dst_operand);
        let a = match src.first() {
            Some(operand) => self.scalar_operand(b, inst, *operand),
            // `s_movk_i32` is a destination and a literal, and
            // `s_getpc_b64` a destination alone: they read no source, so
            // requiring one refused the whole shader for them -- including
            // `s_getpc_b64`, whose own arm below was therefore unreachable.
            None if matches!(name, "s_movk_i32" | "s_getpc_b64") => b.constant_i32(0),
            None => return Err(unsupported(inst)),
        };
        let i32_ = self.types.i32_;
        let result = match name {
            "s_mov_b32" | "s_mov_b64" => a,
            "s_add_u32" => {
                let c = self.scalar_operand(b, inst, src[1]);
                let sum = b.iadd(i32_, a, c);
                let carry = b.ult(self.types.bool_, sum, a);
                self.store_bit(b, Reg::Scc, carry);
                sum
            }
            "s_add_i32" => {
                let c = self.scalar_operand(b, inst, src[1]);
                b.iadd(i32_, a, c)
            }
            "s_sub_u32" => {
                let c = self.scalar_operand(b, inst, src[1]);
                let diff = b.isub(i32_, a, c);
                let borrow = b.ult(self.types.bool_, a, c);
                self.store_bit(b, Reg::Scc, borrow);
                diff
            }
            "s_sub_i32" => {
                let c = self.scalar_operand(b, inst, src[1]);
                b.isub(i32_, a, c)
            }
            "s_and_b32" | "s_and_b64" => {
                let c = self.scalar_operand(b, inst, src[1]);
                b.bitwise_and(i32_, a, c)
            }
            "s_or_b32" | "s_or_b64" => {
                let c = self.scalar_operand(b, inst, src[1]);
                b.bitwise_or(i32_, a, c)
            }
            "s_xor_b32" | "s_xor_b64" => {
                let c = self.scalar_operand(b, inst, src[1]);
                b.bitwise_xor(i32_, a, c)
            }
            "s_not_b32" | "s_not_b64" => b.bitwise_not(i32_, a),
            // `s_brev_b32`: the whole dword reversed, bit 0 to bit 31. The
            // core instruction, not a loop of shifts: one opcode and exact.
            "s_brev_b32" => b.bit_reverse(i32_, a),
            "s_mul_i32" | "s_mulk_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                b.imul(i32_, a, c)
            }
            "s_mul_hi_u32" => {
                // The high dword of the unsigned product: `OpUMulExtended`
                // gives both halves as a struct.
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                self.mul_hi_u32(b, a, c)
            }
            "s_mul_hi_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                self.mul_hi_i32(b, a, c)
            }
            "s_min_u32" | "s_min_i32" | "s_max_u32" | "s_max_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let signed = name.ends_with("i32");
                let less = match (name.starts_with("s_min"), signed) {
                    (true, true) => b.slt(self.types.bool_, a, c),
                    (true, false) => b.ult(self.types.bool_, a, c),
                    (false, true) => b.sgt(self.types.bool_, a, c),
                    (false, false) => b.ugt(self.types.bool_, a, c),
                };
                b.select(i32_, less, a, c)
            }
            "s_movk_i32" => b.constant_i32(i32::from(imm.unwrap_or(0) as i16)),
            // `s_lshl_b32` / `s_lshr_b32` / `s_ashr_i32`: RDNA2 masks the
            // shift amount to 5 bits (`& 31`), whereas SPIR-V leaves shifts
            // >= 32 undefined (NVIDIA SASS returns 0).
            "s_lshl_b32" => {
                let raw = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, raw, mask31);
                b.shift_left(i32_, a, shift)
            }
            "s_lshr_b32" => {
                let raw = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, raw, mask31);
                b.shift_right_logical(i32_, a, shift)
            }
            "s_ashr_i32" => {
                let raw = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, raw, mask31);
                b.shift_right_arithmetic(i32_, a, shift)
            }
            // `s_lshl_b64` / `s_lshr_b64` / `s_ashr_i64`: full 64-bit pair
            // shift with 6-bit shift count (`& 63`), writing both `dst` and
            // `dst + 1`.
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let u32_ = self.types.u32_;
                let u64_ = b.int(64, false);
                let i64_ = b.int(64, true);
                let hi_in = self.high_dword(b, inst, a_reg);
                let lo_u = b.bitcast(u32_, a);
                let hi_u = b.bitcast(u32_, hi_in);
                let lo64 = b.uconvert(u64_, lo_u);
                let hi64 = b.uconvert(u64_, hi_u);
                let c32_64 = b.constant_u64(32);
                let hi_shifted = b.shift_left(u64_, hi64, c32_64);
                let whole = b.bitwise_or(u64_, lo64, hi_shifted);
                let raw_sh = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let raw_sh_u = b.bitcast(u32_, raw_sh);
                let mask63 = b.constant_u32(63);
                let sh32 = b.bitwise_and(u32_, raw_sh_u, mask63);
                let sh64 = b.uconvert(u64_, sh32);
                let shifted = match name {
                    "s_lshl_b64" => b.shift_left(u64_, whole, sh64),
                    "s_lshr_b64" => b.shift_right_logical(u64_, whole, sh64),
                    _ => {
                        let signed = b.bitcast(i64_, whole);
                        let res = b.shift_right_arithmetic(i64_, signed, sh64);
                        b.bitcast(u64_, res)
                    }
                };
                let lo_u32 = b.uconvert(u32_, shifted);
                let out_lo = b.bitcast(i32_, lo_u32);
                let dropped = b.shift_right_logical(u64_, shifted, c32_64);
                let hi_u32 = b.uconvert(u32_, dropped);
                let out_hi = b.bitcast(i32_, hi_u32);
                self.store_i32(b, dst, out_lo);
                if let Reg::S(code) = dst {
                    self.store_i32(b, Reg::S(code.wrapping_add(1)), out_hi);
                }
                self.store_scc_nonzero64(b, out_lo, out_hi);
                return Ok(());
            }
            // `s_bfe_u32` / `s_bfe_i32`: `(value >> offset) & mask`, where the
            // offset is bits 0..4 and width is bits 16..22 of control.
            "s_bfe_u32" | "s_bfe_i32" => {
                let control = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                self.bitfield_extract(b, a, control, name.ends_with("i32"))
            }
            // `s_bfe_u64` / `s_bfe_i64`: full 64-bit bitfield extract with
            // 6-bit offset (0..63) and 7-bit width (0..64), writing both `dst`
            // and `dst + 1`.
            "s_bfe_u64" | "s_bfe_i64" => {
                let hi_in = self.high_dword(b, inst, a_reg);
                let control = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let (out_lo, out_hi) =
                    self.bitfield_extract_64(b, a, hi_in, control, name.ends_with("i64"));
                self.store_i32(b, dst, out_lo);
                if let Reg::S(code) = dst {
                    self.store_i32(b, Reg::S(code.wrapping_add(1)), out_hi);
                }
                self.store_scc_nonzero64(b, out_lo, out_hi);
                return Ok(());
            }
            // `s_and_or_b32`: `(a & b) | c`, the three-input bitwise form.
            "s_and_or_b32" => {
                let c0 = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let c1 = self.scalar_operand(b, inst, src.get(2).copied().unwrap_or(a_reg));
                let and = b.bitwise_and(i32_, a, c0);
                b.bitwise_or(i32_, and, c1)
            }
            "s_xnor_b32" | "s_xnor_b64" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let x = b.bitwise_xor(i32_, a, c);
                b.bitwise_not(i32_, x)
            }
            "s_andn2_b32" | "s_andn2_b64" => {
                // `a & ~b`.
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let not = b.bitwise_not(i32_, c);
                b.bitwise_and(i32_, a, not)
            }
            "s_orn2_b32" | "s_orn2_b64" => {
                // `a | ~b`.
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let not = b.bitwise_not(i32_, c);
                b.bitwise_or(i32_, a, not)
            }
            "s_nand_b32" | "s_nand_b64" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let x = b.bitwise_and(i32_, a, c);
                b.bitwise_not(i32_, x)
            }
            "s_nor_b32" | "s_nor_b64" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let x = b.bitwise_or(i32_, a, c);
                b.bitwise_not(i32_, x)
            }
            // `s_cmp_*` writes SCC, not a register: the condition is the
            // value, stored as the SCC bit's `i32` (1 or 0).
            "s_cmp_eq_u32" | "s_cmp_eq_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.iequal(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_lg_u32" | "s_cmp_lg_i32" | "s_cmp_ne_u32" | "s_cmp_ne_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.inotequal(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_gt_u32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.ugt(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_ge_u32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.uge(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_gt_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.sgt(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_ge_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.sge(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_lt_u32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.ult(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_le_u32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.ule(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_lt_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.slt(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            "s_cmp_le_i32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let condition = b.sle(self.types.bool_, a, c);
                self.bool_value(b, condition)
            }
            // `s_cmpk_*` (SOPK): the register against a 16-bit immediate, sign
            // extended for the `_i32` forms and zero extended for `_u32`.
            n if n.starts_with("s_cmpk_") => self.compare_k(b, inst, n, a, *imm)?,
            // `s_cselect_b32`: SCC picks between the two operands.
            "s_cselect_b32" | "s_cselect_b64" | "s_cselect_f32" => {
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let scc = self.load_bit_scc(b);
                b.select(i32_, scc, a, c)
            }
            // `s_brev_b32`: reverse the 32 bits. SPIR-V core has no
            // bit-reverse, so it is done with the byte-reverse the
            // `GLSL.std.450` set has plus a per-nibble swap... which is not
            // cheaper than refusing. Instead the whole word is reversed by
            // shifting each bit: 32 shifts is *worse* than the refusal, so
            // this is refused with a reason that names the work.
            // `s_and_saveexec_b32/b64`, `s_or_saveexec_b32/b64`: SOP1 instructions
            // `D = EXEC; EXEC = S0 op EXEC`.
            // `VICTORY_SAVEEXEC_EXEC=0` (keyed, default on): legacy `S0 op S0`. Unset/`1`:
            // combine per-lane truth of `S0` and `EXEC` (0 or 1).
            "s_and_saveexec_b64" | "s_and_saveexec_b32" | "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
                let is_or = name.starts_with("s_or_");
                if std::env::var_os("VICTORY_SAVEEXEC_EXEC").is_none_or(|v| v != "0") {
                    let bool_ = self.types.bool_;
                    let zero = b.constant_i32(0);
                    let one = b.constant_i32(1);
                    let exec_lo = self.load_reg_i32(b, Reg::S(victory_shader::ir::EXEC));
                    let a_bit = b.inotequal(bool_, a, zero);
                    let e_bit = b.inotequal(bool_, exec_lo, zero);
                    let bit = if is_or {
                        b.logical_or(bool_, a_bit, e_bit)
                    } else {
                        b.logical_and(bool_, a_bit, e_bit)
                    };
                    let out_lo = b.select(i32_, bit, one, zero);
                    let high = if self.ir.wave64 && name.ends_with("_b64") {
                        let a_hi = self.high_dword(b, inst, a_reg);
                        let exec_hi = self.load_reg_i32(b, Reg::S(victory_shader::ir::EXEC + 1));
                        let a_hi_bit = b.inotequal(bool_, a_hi, zero);
                        let e_hi_bit = b.inotequal(bool_, exec_hi, zero);
                        let hi_bit = if is_or {
                            b.logical_or(bool_, a_hi_bit, e_hi_bit)
                        } else {
                            b.logical_and(bool_, a_hi_bit, e_hi_bit)
                        };
                        Some(b.select(i32_, hi_bit, one, zero))
                    } else {
                        None
                    };
                    self.save_exec(b, dst, out_lo, high);
                } else {
                    let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                    let second = src.get(1).copied().unwrap_or(a_reg);
                    let (out, op) = if is_or {
                        (b.bitwise_or(i32_, a, c), super::masks::MaskOp::Or)
                    } else {
                        (b.bitwise_and(i32_, a, c), super::masks::MaskOp::And)
                    };
                    let high = self.mask_high(b, inst, name, a_reg, second, op);
                    self.save_exec(b, dst, out, high);
                }
                return Ok(());
            }
            // `s_ff1_i32_b32`: the index of the least significant set bit, or
            // -1 when there is none, which is `FindILsb` exactly.
            "s_ff1_i32_b32" => self.glsl(b, i32_, super::trans::Glsl::FindILsb, &[a]),
            // `s_ff1_i32_b64`: the pair's lowest set bit, and -1 when neither
            // dword has one. For `EXEC` (a per-lane active boolean in the
            // emitter), ballot across the host subgroup and, on Wave32 running
            // a Wave64 Compute/Mesh shader, offset by `(LocalInvocationIndex & 32)`
            // so Wave 1 matches `v_mbcnt`'s `0..63` lane IDs.
            "s_ff1_i32_b64" => {
                let bool_ = self.types.bool_;
                let u32_ = self.types.u32_;
                let is_exec =
                    matches!(a_reg, victory_shader::gfx10::Operand::Scalar { code: 126, .. });
                let (lo_i32, hi_i32) = if is_exec {
                    let zero = b.constant_i32(0);
                    let pred = b.inotequal(bool_, a, zero);
                    let group = b.constant_u32(super::dpp::SUBGROUP);
                    let uvec4 = b.vector(u32_, 4);
                    let ballot = b.group_ballot(uvec4, group, pred);
                    let bx = b.composite_extract(u32_, ballot, 0);
                    let by = b.composite_extract(u32_, ballot, 1);
                    (b.bitcast(i32_, bx), b.bitcast(i32_, by))
                } else {
                    (a, self.high_dword(b, inst, a_reg))
                };
                let low = self.glsl(b, i32_, super::trans::Glsl::FindILsb, &[lo_i32]);
                let high = self.glsl(b, i32_, super::trans::Glsl::FindILsb, &[hi_i32]);
                let minus_one = b.constant_i32(-1);
                let none_low = b.iequal(bool_, low, minus_one);
                let thirty_two = b.constant_i32(32);
                let placed = b.iadd(i32_, high, thirty_two);
                let picked = b.select(i32_, none_low, placed, low);
                // Neither dword set: the high's -1 + 32 would be 31, so the
                // pair answers -1 explicitly.
                let none_high = b.iequal(bool_, high, minus_one);
                let both = b.logical_and(bool_, none_low, none_high);
                let lsb = b.select(i32_, both, minus_one, picked);
                if is_exec
                    && self.split_wave()
                    && let Some(row) = self
                        .interface
                        .builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex)
                        .copied()
                {
                    let idx = b.load(u32_, row.variable.id);
                    let c32_u = b.constant_u32(32);
                    let wave_bits = b.bitwise_and(u32_, idx, c32_u);
                    let wave_off = b.bitcast(i32_, wave_bits);
                    let shifted = b.iadd(i32_, lsb, wave_off);
                    // That is this half's first lane; the console wave's is the lower
                    // half's when it has one (`wave_first_set`).
                    let own = b.select(i32_, both, minus_one, shifted);
                    self.wave_first_set(b, own)
                } else {
                    if is_exec {
                        self.split_hazard("lane-count", false);
                    }
                    lsb
                }
            }
            // `s_flbit_i32_b32`: 31 minus the most significant set bit, so a
            // zero answers 32: `31 - FindUMsb`, which is -1 for zero.
            "s_flbit_i32_b32" => {
                let high = self.glsl(b, i32_, super::trans::Glsl::FindUMsb, &[a]);
                let thirty_one = b.constant_i32(31);
                b.isub(i32_, thirty_one, high)
            }
            // `s_flbit_i32`: count leading bits matching the sign bit, or -1
            // when the operand is 0 or -1 (`FindSMsb` returns -1 there).
            "s_flbit_i32" => {
                let bool_ = self.types.bool_;
                let msb = self.glsl(b, i32_, super::trans::Glsl::FindSMsb, &[a]);
                let minus_one = b.constant_i32(-1);
                let none = b.iequal(bool_, msb, minus_one);
                let thirty_one = b.constant_i32(31);
                let count = b.isub(i32_, thirty_one, msb);
                b.select(i32_, none, minus_one, count)
            }
            // `s_andn2_wrexec_b32/b64`: SOP1 instruction `D = S0 & ~EXEC; EXEC = D`.
            "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                let exec_lo = self.load_reg_i32(b, Reg::S(victory_shader::ir::EXEC));
                let not_lo = b.bitwise_not(i32_, exec_lo);
                let out_lo = b.bitwise_and(i32_, a, not_lo);
                self.store_i32(b, Reg::S(victory_shader::ir::EXEC), out_lo);
                self.store_i32(b, dst, out_lo);
                if name == "s_andn2_wrexec_b64" {
                    let a_hi = self.high_dword(b, inst, a_reg);
                    let exec_hi = self.load_reg_i32(b, Reg::S(victory_shader::ir::EXEC + 1));
                    let not_hi = b.bitwise_not(i32_, exec_hi);
                    let out_hi = b.bitwise_and(i32_, a_hi, not_hi);
                    self.store_exec_high(b, out_hi);
                    if let Reg::S(code) = dst {
                        self.store_i32(b, Reg::S(code.wrapping_add(1)), out_hi);
                    }
                }
                return Ok(());
            }
            // The 64-bit compares: the console's `s[code:code+1]` pair against
            // another pair, unsigned. Two dwords each, so the comparison is
            // lexicographic: the high halves decide unless they are equal.
            "s_cmp_eq_u64" | "s_cmp_ne_u64" | "s_cmp_lg_u64" | "s_cmp_lt_u64" | "s_cmp_le_u64"
            | "s_cmp_gt_u64" | "s_cmp_ge_u64" => {
                let bool_ = self.types.bool_;
                let u32_ = self.types.u32_;
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                // The second dword of each pair, read through the same
                // register map the first came from.
                let high_of =
                    |this: &mut Self,
                     b: &mut Builder,
                     first: Id,
                     operand: victory_shader::gfx10::Operand| {
                        match operand {
                            victory_shader::gfx10::Operand::Scalar { code, .. } => {
                                let reg = super::operands::register_of(operand);
                                let next = match reg {
                                    Reg::S(code) => Reg::S(code.wrapping_add(1)),
                                    other => other,
                                };
                                match inst.read(next).and_then(|v| this.load_i32(b, v)) {
                                    Some(id) => id,
                                    None => b.constant_i32(0),
                                }
                            }
                            _ => b.constant_i32(0),
                        }
                    };
                let a_high = high_of(self, b, a, src[0]);
                let c_high = high_of(self, b, c, src.get(1).copied().unwrap_or(a_reg));
                let low_a = b.bitcast(u32_, a);
                let low_c = b.bitcast(u32_, c);
                let high_a = b.bitcast(u32_, a_high);
                let high_c = b.bitcast(u32_, c_high);
                let same_high = b.iequal(bool_, high_a, high_c);
                let above = b.ugt(bool_, high_a, high_c);
                let below = b.ult(bool_, high_a, high_c);
                let low_above = b.ugt(bool_, low_a, low_c);
                let low_below = b.ult(bool_, low_a, low_c);
                let low_same = b.iequal(bool_, low_a, low_c);
                let equal = b.logical_and(bool_, same_high, low_same);
                // Less, as `high <` or `high ==` and `low <`.
                let same_and_below = b.logical_and(bool_, same_high, low_below);
                let less = b.logical_or(bool_, below, same_and_below);
                let same_and_above = b.logical_and(bool_, same_high, low_above);
                let greater = b.logical_or(bool_, above, same_and_above);
                let condition = match name {
                    "s_cmp_eq_u64" => equal,
                    "s_cmp_ne_u64" | "s_cmp_lg_u64" => b.logical_not(bool_, equal),
                    "s_cmp_lt_u64" => less,
                    "s_cmp_ge_u64" => b.logical_not(bool_, less),
                    "s_cmp_gt_u64" => greater,
                    _ => b.logical_not(bool_, greater),
                };
                self.bool_value(b, condition)
            }
            // `s_bcnt1_i32_b32`: the number of set bits, one instruction.
            // `s_bcnt1_i32_b32` / `s_bcnt1_i32_b64`: the number of set bits.
            // The 64-bit form counts the pair, and `OpBitCount` of the two
            // dwords summed is the same number.
            "s_bcnt1_i32_b32" => b.bit_count(i32_, a),
            "s_bcnt1_i32_b64" => {
                if matches!(a_reg, victory_shader::gfx10::Operand::Scalar { code: 126, .. }) {
                    let bool_ = self.types.bool_;
                    let u32_ = self.types.u32_;
                    let zero = b.constant_i32(0);
                    let pred = b.inotequal(bool_, a, zero);
                    let group = b.constant_u32(super::dpp::SUBGROUP);
                    let uvec4 = b.vector(u32_, 4);
                    let ballot = b.group_ballot(uvec4, group, pred);
                    // GroupOperation::Reduce = 0.
                    let count = b.group_ballot_bit_count(u32_, group, 0, ballot);
                    let count = self.wave_count_total(b, count);
                    b.bitcast(i32_, count)
                } else {
                    let c = self.high_dword(b, inst, a_reg);
                    let low = b.bit_count(i32_, a);
                    let high = b.bit_count(i32_, c);
                    b.iadd(i32_, low, high)
                }
            }
            // `s_addc_u32` / `s_subb_u32`: the add or subtract with SCC as the
            // carry in, and SCC set to the carry out (a wrap) or the borrow
            // (the subtrahend was above the minuend).
            "s_addc_u32" | "s_subb_u32" => {
                let bool_ = self.types.bool_;
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let scc = self.load_bit_scc(b);
                let carry = self.bool_value(b, scc);
                let (out, carried) = if name == "s_addc_u32" {
                    let partial = b.iadd(i32_, a, c);
                    let sum = b.iadd(i32_, partial, carry);
                    let wrapped = b.ult(bool_, partial, a);
                    let again = b.ult(bool_, sum, partial);
                    (sum, b.logical_or(bool_, wrapped, again))
                } else {
                    let partial = b.isub(i32_, a, c);
                    let out = b.isub(i32_, partial, carry);
                    let under = b.ult(bool_, a, c);
                    // The carry-in borrows too when `partial == 0 && carry == 1`.
                    let more = b.ult(bool_, partial, carry);
                    (out, b.logical_or(bool_, under, more))
                };
                self.store_bit(b, Reg::Scc, carried);
                out
            }
            // `s_bitcmp0_b32` / `s_bitcmp1_b32`: tests bit `(src1 & 31)` of
            // `src0` and writes the boolean result to SCC.
            "s_bitcmp0_b32" | "s_bitcmp1_b32" => {
                let bool_ = self.types.bool_;
                let c = self.scalar_operand(b, inst, src[1]);
                let mask31 = b.constant_i32(31);
                let shift = b.bitwise_and(i32_, c, mask31);
                let shifted = b.shift_right_logical(i32_, a, shift);
                let one = b.constant_i32(1);
                let bit = b.bitwise_and(i32_, shifted, one);
                let zero = b.constant_i32(0);
                let cond = if name == "s_bitcmp0_b32" {
                    b.iequal(bool_, bit, zero)
                } else {
                    b.inotequal(bool_, bit, zero)
                };
                self.store_bit(b, Reg::Scc, cond);
                return Ok(());
            }
            // `s_bfm_b32`: a mask of `size` bits starting at `offset`, each
            // taken from the low five bits of its operand. A size of 0 makes
            // the whole mask 0, which the shift-then-mask pair cannot say on
            // its own (a 32-bit shift is undefined in SPIR-V).
            "s_bfm_b32" => {
                let u32_ = self.types.u32_;
                let bool_ = self.types.bool_;
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let thirty_one = b.constant_u32(31);
                let a_bits = b.bitcast(u32_, a);
                let c_bits = b.bitcast(u32_, c);
                let size = b.bitwise_and(u32_, a_bits, thirty_one);
                let offset = b.bitwise_and(u32_, c_bits, thirty_one);
                let zero = b.constant_u32(0);
                let one = b.constant_u32(1);
                let empty = b.iequal(bool_, size, zero);
                let safe_size = b.select(u32_, empty, one, size);
                let all = b.constant_u32(!0u32);
                let thirty_two = b.constant_u32(32);
                let below = b.isub(u32_, thirty_two, safe_size);
                let reach = b.shift_right_logical(u32_, all, below);
                let mask = b.select(u32_, empty, zero, reach);
                let shifted = b.shift_left(u32_, mask, offset);
                b.bitcast(i32_, shifted)
            }
            "s_bfm_b64" => {
                let u32_ = self.types.u32_;
                let u64_ = b.int(64, false);
                let bool_ = self.types.bool_;
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let sixty_three = b.constant_u32(63);
                let sixty_four = b.constant_u32(64);
                let zero32 = b.constant_u32(0);
                let one32 = b.constant_u32(1);
                let a_bits = b.bitcast(u32_, a);
                let c_bits = b.bitcast(u32_, c);
                let size32 = b.bitwise_and(u32_, a_bits, sixty_three);
                let off32 = b.bitwise_and(u32_, c_bits, sixty_three);
                let empty = b.iequal(bool_, size32, zero32);
                let safe_size = b.select(u32_, empty, one32, size32);
                let below32 = b.isub(u32_, sixty_four, safe_size);
                let below64 = b.uconvert(u64_, below32);
                let offset = b.uconvert(u64_, off32);
                let zero = b.constant_u64(0);
                let all64 = b.constant_u64(!0u64);
                let raw_mask = b.shift_right_logical(u64_, all64, below64);
                let mask = b.select(u64_, empty, zero, raw_mask);
                let shifted = b.shift_left(u64_, mask, offset);
                let lo32 = b.uconvert(u32_, shifted);
                let sh32 = b.constant_u64(32);
                let hi64 = b.shift_right_logical(u64_, shifted, sh32);
                let hi32 = b.uconvert(u32_, hi64);
                if let Reg::S(code) = dst {
                    let hi_bits = b.bitcast(i32_, hi32);
                    self.store_i32(b, Reg::S(code.wrapping_add(1)), hi_bits);
                }
                b.bitcast(i32_, lo32)
            }
            // `s_bitset0_b32` / `s_bitset1_b32` (SOP1): clear or set one bit in
            // `dst`, chosen by the low five bits of `src0`.
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let old = self.load_reg_i32(b, dst);
                let thirty_one = b.constant_i32(31);
                let at = b.bitwise_and(i32_, a, thirty_one);
                let one = b.constant_i32(1);
                let bit = b.shift_left(i32_, one, at);
                if name == "s_bitset1_b32" {
                    b.bitwise_or(i32_, old, bit)
                } else {
                    let clear = b.bitwise_not(i32_, bit);
                    b.bitwise_and(i32_, old, clear)
                }
            }
            "s_abs_i32" => self.absolute(b, a),
            "s_absdiff_i32" => {
                // `|a - c|` without signed 32-bit overflow (`1 - INT_MIN = 0x8000_0001`):
                // compute `max_signed(a, c) - min_signed(a, c)` in two's complement.
                let c = self.scalar_operand(b, inst, src.get(1).copied().unwrap_or(a_reg));
                let a_gt = b.sgt(self.types.bool_, a, c);
                let hi = b.select(i32_, a_gt, a, c);
                let lo = b.select(i32_, a_gt, c, a);
                b.isub(i32_, hi, lo)
            }
            "s_getpc_b64" => {
                // The program counter's value has no host meaning; what the
                // code reads it for is a table in the code, which resource
                // tracing resolves. As data it is the bit pattern the
                // console's own constant-buffer base would have, so a
                // program that only compares it still works.
                let zero = b.constant_i32(0);
                b.isub(i32_, zero, zero)
            }
            _ => return Err(unsupported(inst)),
        };
        // `s_cmp_*` writes SCC and no register: its destination is the SCC
        // bit, which is why the trace's `writes` names `Reg::Scc` for it and
        // no register at all. Storing the comparison into `dst` therefore put
        // the value nowhere -- `dst` is a literal for these opcodes -- and left
        // the SCC variable at `undef` for every later test.
        //
        // Measured on the vertex program whose draws paint this title's frame:
        // the IR reports 13 SCC writes and 2 reads, the emitted module had no
        // store to the SCC variable at all, and its loop selector was chosen
        // twice from that uninitialised bit, so whether the fetch that fills
        // the exported registers ran was the driver's choice.
        if name.starts_with("s_cmp_") || name.starts_with("s_cmpk_") {
            self.store_i32(b, Reg::Scc, result);
            return Ok(());
        }
        // SCC's inputs are read before `dst` (which may be a source) changes.
        let scc_in = super::scalar_scc::SccInputs {
            a,
            c: src.get(1).map(|&o| self.scalar_operand(b, inst, o)),
        };
        self.store_i32(b, dst, result);
        // 64-bit scalar moves, bitwise ops, and `s_cselect_b64` write both
        // `dst` and `dst + 1` (whether `dst` is `EXEC` or a regular SGPR pair).
        let second = src.get(1).copied().unwrap_or(a_reg);
        // `s_getpc_b64` writes both dwords of its pair; the PC has no host
        // meaning, so both are 0 (the low one is stored above).
        let high = if name == "s_getpc_b64" {
            Some(b.constant_i32(0))
        } else {
            self.pair_high_of(b, inst, name, dst, a_reg, second)
        };
        if let Some(high) = high
            && let Reg::S(code) = dst
        {
            self.store_i32(b, Reg::S(code.wrapping_add(1)), high);
        }
        let wide = high.filter(|_| !name.starts_with("s_bcnt"));
        if let Some(scc) = super::scalar_scc::scc_of(self, b, name, scc_in, result, wide) {
            self.store_bit(b, Reg::Scc, scc);
        }
        Ok(())
    }

    /// SCC, as the `bool` a select on it takes.
    fn load_bit_scc(&mut self, b: &mut Builder) -> Id {
        self.load_reg_scc(b)
    }

    /// A `bool` as the dword `s_cmp_*` leaves behind: 1 or 0.
    pub(crate) fn bool_value(&mut self, b: &mut Builder, condition: Id) -> Id {
        let one = b.constant_i32(1);
        let zero = b.constant_i32(0);
        b.select(self.types.i32_, condition, one, zero)
    }

    /// `s_bfe_*`: the field `control` selects, out of `value`.
    ///
    /// The console packs the offset in bits 0-4 and the width in bits 16-22
    /// (7 bits) of the control dword: a width of 0 returns 0, a width >= 32
    /// extracts all remaining bits from `offset`, and the signed form sign-
    /// extends from bit `width - 1` (or bit `31 - offset` when `offset + width >= 32`).
    fn bitfield_extract(&mut self, b: &mut Builder, value: Id, control: Id, signed: bool) -> Id {
        let i32_ = self.types.i32_;
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let thirty_one = b.constant_u32(31);
        let mask127 = b.constant_u32(0x7f);
        let sixteen = b.constant_u32(16);
        let zero_u = b.constant_u32(0);
        let zero_i = b.constant_i32(0);
        let thirty_two = b.constant_u32(32);
        // offset = control & 31; width = (control >> 16) & 0x7f.
        let offset = b.bitwise_and(u32_, control, thirty_one);
        let shifted = b.shift_right_logical(u32_, control, sixteen);
        let raw_width = b.bitwise_and(u32_, shifted, mask127);
        let is_zero = b.iequal(bool_, raw_width, zero_u);
        if !signed {
            let ge32 = b.uge(bool_, raw_width, thirty_two);
            let one_u = b.constant_u32(1);
            let safe_w = b.select(u32_, is_zero, one_u, raw_width);
            let width = b.select(u32_, ge32, thirty_two, safe_w);
            let bits = b.isub(u32_, thirty_two, width);
            let field = b.shift_right_logical(i32_, value, offset);
            let all = b.constant_u32(!0u32);
            let reach = b.shift_right_logical(u32_, all, bits);
            let reach = b.bitcast(i32_, reach);
            let masked = b.bitwise_and(i32_, field, reach);
            return b.select(i32_, is_zero, zero_i, masked);
        }
        // RDNA2 `s_bfe_i32`: when `offset + width >= 32`, `D.i = S0.i >> offset`
        // (arithmetic shift); else `(S0.i << (32 - offset - width)) >>_a (32 - width)`.
        let sum = b.iadd(u32_, offset, raw_width);
        let ge32 = b.uge(bool_, sum, thirty_two);
        let use_full = b.logical_or(bool_, is_zero, ge32);
        let arith_full = b.shift_right_arithmetic(i32_, value, offset);
        let shl_raw = b.isub(u32_, thirty_two, sum);
        let shr_raw = b.isub(u32_, thirty_two, raw_width);
        let safe_shl = b.select(u32_, use_full, zero_u, shl_raw);
        let safe_shr = b.select(u32_, use_full, zero_u, shr_raw);
        let shl = b.shift_left(i32_, value, safe_shl);
        let normal = b.shift_right_arithmetic(i32_, shl, safe_shr);
        let extended = b.select(i32_, ge32, arith_full, normal);
        b.select(i32_, is_zero, zero_i, extended)
    }

    /// `s_bfe_u64` / `s_bfe_i64`: 64-bit bitfield extract with 6-bit offset
    /// (`control[5:0]`) and 7-bit width (`control[22:16]`), clamped to 64.
    fn bitfield_extract_64(
        &mut self,
        b: &mut Builder,
        lo: Id,
        hi: Id,
        control: Id,
        signed: bool,
    ) -> (Id, Id) {
        let i32_ = self.types.i32_;
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let i64_ = b.int(64, true);
        let bool_ = self.types.bool_;
        let lo_u = b.bitcast(u32_, lo);
        let hi_u = b.bitcast(u32_, hi);
        let lo64 = b.uconvert(u64_, lo_u);
        let hi64 = b.uconvert(u64_, hi_u);
        let c32_64 = b.constant_u64(32);
        let hi_sh = b.shift_left(u64_, hi64, c32_64);
        let val64 = b.bitwise_or(u64_, lo64, hi_sh);

        let ctrl_u = b.bitcast(u32_, control);
        let mask63 = b.constant_u32(63);
        let mask127 = b.constant_u32(0x7f);
        let sixteen = b.constant_u32(16);
        let zero_u32 = b.constant_u32(0);
        let one_u32 = b.constant_u32(1);
        let c64_u32 = b.constant_u32(64);
        let off32 = b.bitwise_and(u32_, ctrl_u, mask63);
        let off64 = b.uconvert(u64_, off32);
        let shifted_ctrl = b.shift_right_logical(u32_, ctrl_u, sixteen);
        let raw_w = b.bitwise_and(u32_, shifted_ctrl, mask127);
        let is_zero = b.iequal(bool_, raw_w, zero_u32);
        let out = if !signed {
            let ge64 = b.uge(bool_, raw_w, c64_u32);
            let safe_w = b.select(u32_, is_zero, one_u32, raw_w);
            let width32 = b.select(u32_, ge64, c64_u32, safe_w);
            let bits32 = b.isub(u32_, c64_u32, width32);
            let bits64 = b.uconvert(u64_, bits32);
            let field = b.shift_right_logical(u64_, val64, off64);
            let shl = b.shift_left(u64_, field, bits64);
            b.shift_right_logical(u64_, shl, bits64)
        } else {
            let sum32 = b.iadd(u32_, off32, raw_w);
            let ge64 = b.uge(bool_, sum32, c64_u32);
            let use_full = b.logical_or(bool_, is_zero, ge64);
            let s_val64 = b.bitcast(i64_, val64);
            let arith_full = b.shift_right_arithmetic(i64_, s_val64, off64);
            let shl_raw = b.isub(u32_, c64_u32, sum32);
            let shr_raw = b.isub(u32_, c64_u32, raw_w);
            let shl32 = b.select(u32_, use_full, zero_u32, shl_raw);
            let shr32 = b.select(u32_, use_full, zero_u32, shr_raw);
            let shl64 = b.uconvert(u64_, shl32);
            let shr64 = b.uconvert(u64_, shr32);
            let shl = b.shift_left(i64_, s_val64, shl64);
            let normal = b.shift_right_arithmetic(i64_, shl, shr64);
            let picked = b.select(i64_, ge64, arith_full, normal);
            b.bitcast(u64_, picked)
        };
        let zero64 = b.constant_u64(0);
        let final64 = b.select(u64_, is_zero, zero64, out);
        let out_lo_u = b.uconvert(u32_, final64);
        let out_lo = b.bitcast(i32_, out_lo_u);
        let dropped = b.shift_right_logical(u64_, final64, c32_64);
        let out_hi_u = b.uconvert(u32_, dropped);
        let out_hi = b.bitcast(i32_, out_hi_u);
        (out_lo, out_hi)
    }

    /// `|x|`, as `max(x, -x)`.
    fn absolute(&mut self, b: &mut Builder, value: Id) -> Id {
        let i32_ = self.types.i32_;
        let zero = b.constant_i32(0);
        let negated = b.isub(i32_, zero, value);
        let negative = b.slt(self.types.bool_, value, zero);
        b.select(i32_, negative, negated, value)
    }

    /// The `i32` a scalar operand holds.
    pub(super) fn scalar_operand(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        operand: victory_shader::gfx10::Operand,
    ) -> Id {
        match operand {
            victory_shader::gfx10::Operand::Literal(value) => b.constant_i32(value as i32),
            victory_shader::gfx10::Operand::Const(code) => {
                b.constant_i32(super::operands::const_value(code))
            }
            other => {
                let reg = super::operands::register_of(other);
                if let Some(word) = self.mask_word_of(reg) {
                    return word;
                }
                let value = inst.read(reg);
                match value.and_then(|v| self.load_i32(b, v)) {
                    Some(id) => id,
                    None => b.constant_i32(0),
                }
            }
        }
    }
}
