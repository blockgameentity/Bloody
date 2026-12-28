//! Transcendentals, rounding and the three-input FMA family, which SPIR-V
//! core has no opcode for and `GLSL.std.450` provides.
//!
//! Each of these is one machine instruction standing for one extended
//! instruction, so the mapping is direct once the operands are floats:
//! `v_sqrt_f32` is `Sqrt`, `v_fma_f32` is `Fma`, `v_min3_f32` is two
//! `FMin`. What is *not* direct is the `f16` forms — GFX10 packs two halves
//! in a dword, and a translated dword holds one f32 — so those are
//! converted rather than approximated.

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::operands::{const_value, register_of};
use super::{Emitter, unsupported};
use crate::Error;

/// The `GLSL.std.450` instruction numbers this emitter uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] pub enum Glsl {
    Round = 1,
    RoundEven = 2,
    Trunc = 3,
    FAbs = 4,
    Floor = 8,
    Ceil = 9,
    Fract = 10,
    Radians = 11,
    Degrees = 12,
    Sin = 13,
    Cos = 14,
    Tan = 15,
    Asin = 16,
    Acos = 17,
    Atan = 18,
    Sinh = 19,
    Cosh = 20,
    Tanh = 21,
    Exp = 27,
    Log = 28,
    Exp2 = 29,
    Log2 = 30,
    Sqrt = 31,
    InverseSqrt = 32,
    /// The 0-based index of the least significant set bit, or -1.
    FindILsb = 73,
    /// The 0-based index of the most significant set bit, or -1: for a signed
    /// value the highest bit that differs from the sign.
    /// `x * 2^exp` (`GLSL.std.450` `Ldexp = 71`).
    Ldexp = 71,
    FindSMsb = 74,
    /// The 0-based index of the most significant set bit of an unsigned value,
    /// or -1.
    FindUMsb = 75,
    /// `min`/`max` that answer the other operand when one is NaN (IEEE-754
    /// `minNum`/`maxNum`, which is what the console's `v_min_f32` does).
    NMin = 79,
    NMax = 80,
    /// `vec2<f32>` → two halves in one `uint`: component 0 is the low half.
    PackHalf2x16 = 58,
    /// One `uint` → `vec2<f32>` of its two halves; the low half is component 0.
    UnpackHalf2x16 = 62,
    Fma = 50,
    SMax = 42,
    SMin = 39,
    Pow = 26,
    Atan2 = 25,
}

impl<'a> Emitter<'a> {
    /// One extended instruction of `ty` over `args`.
    pub(crate) fn glsl(&mut self, b: &mut Builder, ty: Id, which: Glsl, args: &[Id]) -> Id {
        b.ext_inst(ty, self.glsl_set, which as u32, args)
    }

    /// Whether `name` is one of the families here, so the caller knows to
    /// try this before reporting a gap.
    pub(crate) fn is_trans(&self, name: &str) -> bool {
        matches!(
            name,
            "v_sqrt_f32"
                | "v_rsq_f32"
                | "v_rcp_f32"
                | "v_sin_f32"
                | "v_cos_f32"
                | "v_exp_f32"
                | "v_log_f32"
                | "v_floor_f32"
                | "v_ceil_f32"
                | "v_trunc_f32"
                | "v_rndne_f32"
                | "v_fract_f32"
                | "v_fma_f32"
                | "v_mad_f32"
                | "v_ldexp_f32"
                | "v_min3_f32"
                | "v_max3_f32"
                | "v_med3_f32"
                | "v_min3_i32"
                | "v_max3_i32"
                | "v_min3_u32"
                | "v_max3_u32"
                | "v_med3_i32"
                | "v_med3_u32"
                | "v_min_i32"
                | "v_max_i32"
                | "v_min_u32"
                | "v_max_u32"
                | "v_cvt_f32_i32"
                | "v_cvt_f32_u32"
                | "v_cvt_i32_f32"
                | "v_cvt_u32_f32"
                | "v_cvt_flr_i32_f32"
                | "v_cvt_rpi_i32_f32"
                | "v_cndmask_b32"
        )
    }

    /// Sine or cosine of an angle in turns (`v_sin_f32`, `v_cos_f32`: the
    /// console computes `sin(2 * pi * x)`), as the hardware takes it. The whole
    /// turns are taken off first (`x - round_even(x)`, exact, within half a
    /// turn), so a large angle keeps its fraction where scaling to radians
    /// first rounds it away; a zero passes unreduced (the sine of -0 is -0).
    /// The sine of a half turn and the cosine of a quarter turn are exactly +0
    /// on the hardware, where the host's function of the rounded angle gives
    /// about 1e-7. Infinities and NaN give NaN. Ported from vodka (GPL-3.0,
    /// `larp-shader/src/emit/lower.rs` `trig_turns`).
    pub(super) fn sin_cos_turns(&mut self, b: &mut Builder, x: Id, cosine: bool) -> Id {
        let (f32_, bool_) = (self.types.f32_, self.types.bool_);
        let whole = self.glsl(b, f32_, Glsl::RoundEven, &[x]);
        let part = b.fsub(f32_, x, whole);
        let zero = b.constant_f32(0.0);
        let is_zero = b.ford_equal(bool_, x, zero);
        let part = b.select(f32_, is_zero, x, part);
        let tau = b.constant_f32(std::f32::consts::TAU);
        let angle = b.fmul(f32_, part, tau);
        let r = self.glsl(b, f32_, if cosine { Glsl::Cos } else { Glsl::Sin }, &[angle]);
        let at = b.constant_f32(if cosine { 0.25 } else { 0.5 });
        let size = self.glsl(b, f32_, Glsl::FAbs, &[part]);
        let exact = b.ford_equal(bool_, size, at);
        b.select(f32_, exact, zero, r)
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where the host
    /// rounds it to 1.0 or above (a tiny negative `a`), `below_one`, the largest
    /// value under 1.0 in the operation's width. The compare is against a
    /// `threshold` distinct from `below_one` so that a driver cannot fold the
    /// select into a min that swallows NaN (vodka observed it on NVIDIA). Ported
    /// from vodka (GPL-3.0, `larp-shader/src/emit/lower.rs` `fract`).
    pub(super) fn fract_below_one(&mut self, b: &mut Builder, a: Id, threshold: f32, below_one: f32) -> Id {
        let (f32_, bool_) = (self.types.f32_, self.types.bool_);
        let r = self.glsl(b, f32_, Glsl::Fract, &[a]);
        let limit = b.constant_f32(threshold);
        let k = b.constant_f32(below_one);
        let over = b.ford_greater_than_equal(bool_, r, limit);
        b.select(f32_, over, k, r)
    }

    /// RDNA and Vodka's D3D conversions saturate and return zero for NaN
    /// (skuza-oss/vodka, larp-shader/emit/lower.rs). SPIR-V leaves overflow
    /// undefined. Keep the conversion itself in range, even on an unselected
    /// path. Neither integer maximum is exactly representable in f32.
    fn saturating_int(&self, b: &mut Builder, value: Id, signed: bool) -> Id {
        let (f, i, flag) = (self.types.f32_, self.types.i32_, self.types.bool_);
        let zero = b.constant_f32(0.0);
        let limit = b.constant_f32(if signed { 2147483648.0 } else { 4294967296.0 });
        let high = b.ford_greater_than_equal(flag, value, limit);
        let bounded = if signed {
            let min = b.constant_f32(-2147483648.0);
            let low = b.ford_less_than(flag, value, min);
            let number = b.ford_equal(flag, value, value);
            let clean = b.select(f, number, value, zero);
            b.select(f, low, min, clean)
        } else {
            // Ordered comparison rejects both negative values and NaNs.
            let nonnegative = b.ford_greater_than_equal(flag, value, zero);
            b.select(f, nonnegative, value, zero)
        };
        let safe = b.select(f, high, zero, bounded);
        let bits = if signed {
            b.convert_f_to_s(i, safe)
        } else {
            let u = b.convert_f_to_u(self.types.u32_, safe);
            b.bitcast(i, u)
        };
        let max = b.constant_i32(if signed { i32::MAX } else { -1 });
        b.select(i, high, max, bits)
    }

    /// One instruction of the families above.
    pub(crate) fn trans(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let victory_shader::gfx10::Fields::Valu(v) = inst.fields.clone() else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        let f32_ = self.types.f32_;
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let dst = match v.dst {
            Some(operand) => register_of(operand),
            None => return Err(unsupported(inst)),
        };
        // `v_cndmask_b32 vdst, src0, src1, mask`: AMD RDNA2 ISA specifies
        // `D.u = mask[i] ? S1.u : S0.u` (`src1` when mask bit is set, `src0`
        // when clear). `OpSelect` takes `(cond, true_val, false_val)`.
        if name == "v_cndmask_b32" {
            // A constant selector is the console's whole mask: this lane takes its own bit.
            let condition = match self.literal_select(b, inst, v.src[2]) {
                Some(bit) => bit,
                None => {
                    let bits = self.src_bits(b, inst, &v, 2);
                    let zero = b.constant_i32(0);
                    b.inotequal(self.types.bool_, bits, zero)
                }
            };
            // VOP3 `abs`/`neg` apply to the two sources as float sign bits
            // (`v_cndmask_b32 v13, v12, -v12, vcc`: the octahedral normal
            // decode of the title's tiled lighting). Dropping them picked `v12`.
            let a = self.src_bits(b, inst, &v, 0);
            let a = self.sign_modified(b, a, &v, 0);
            let c = self.src_bits(b, inst, &v, 1);
            let c = self.sign_modified(b, c, &v, 1);
            let picked = b.select(i32_, condition, c, a);
            self.store_i32(b, dst, picked);
            return Ok(());
        }
        // An int->float conversion reads its source as an integer and is
        // exact for every 32-bit value (SPIR-V's convert is defined for
        // the whole range, so no rounding fix-up is needed).
        let result: Id = match name {
            "v_cvt_f32_i32" => {
                let bits = self.src_bits(b, inst, &v, 0);
                b.convert_s_to_f(f32_, bits)
            }
            "v_cvt_f32_u32" => {
                let bits = self.src_bits(b, inst, &v, 0);
                b.convert_u_to_f(f32_, bits)
            }
            "v_cvt_i32_f32" | "v_cvt_u32_f32" => {
                let value = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.saturating_int(b, value, name == "v_cvt_i32_f32")
            }
            // Rounds toward -inf / to nearest before converting, which is
            // what these two mnemonics mean and what a plain convert does
            // not do.
            "v_cvt_flr_i32_f32" => {
                let value = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let floored = b.ext_inst(f32_, self.glsl_set, Glsl::Floor as u32, &[value]);
                self.saturating_int(b, floored, true)
            }
            "v_cvt_rpi_i32_f32" => {
                let value = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let rounded = if rpi_half_up() {
                    // RDNA2: `floor(x + 0.5)`, halves go up (vodka `round_rpi`, GPL-3.0,
                    // `larp-shader/src/emit/lower.rs`): the floor plus one where the exact fraction is >= 0.5.
                    let down = self.glsl(b, f32_, Glsl::Floor, &[value]);
                    let frac = b.fsub(f32_, value, down);
                    let half = b.constant_f32(0.5);
                    let up = b.ford_greater_than_equal(bool_, frac, half);
                    let one = b.constant_f32(1.0);
                    let next = b.fadd(f32_, down, one);
                    b.select(f32_, up, next, down)
                } else {
                    b.ext_inst(f32_, self.glsl_set, Glsl::RoundEven as u32, &[value])
                };
                self.saturating_int(b, rounded, true)
            }
            "v_sqrt_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.glsl(b, f32_, Glsl::Sqrt, &[a])
            }
            "v_rsq_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.glsl(b, f32_, Glsl::InverseSqrt, &[a])
            }
            // `1/x` is a division; `v_rcp_iflag_f32` differs only in the
            // flush it does for denormals, which SPIR-V leaves to the
            // implementation.
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let one = b.constant_f32(1.0);
                let r = b.fdiv(f32_, one, a);
                // Rounded to nearest where a whole-number rounding reads it (`rcp_round`).
                if self.rcp_quantized(inst) { self.rcp_rounded(b, a, r) } else { r }
            }
            "v_sin_f32" | "v_cos_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                // The input is in turns: `sin(2 * pi * x)`.
                self.sin_cos_turns(b, a, name == "v_cos_f32")
            }
            "v_exp_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.glsl(b, f32_, Glsl::Exp2, &[a])
            }
            "v_log_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                // GLSL.std.450 `Log2(x)` is undefined for `x <= 0.0`, while
                // RDNA2 defines `v_log_f32(±0.0) = -Inf` (so `exp2(-Inf) = 0`).
                let zero = b.constant_f32(0.0);
                let is_zero = b.ford_equal(bool_, a, zero);
                let neg_inf = b.constant_f32(f32::NEG_INFINITY);
                let logged = self.glsl(b, f32_, Glsl::Log2, &[a]);
                b.select(f32_, is_zero, neg_inf, logged)
            }
            "v_floor_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.glsl(b, f32_, Glsl::Floor, &[a])
            }
            "v_ceil_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.glsl(b, f32_, Glsl::Ceil, &[a])
            }
            "v_trunc_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.glsl(b, f32_, Glsl::Trunc, &[a])
            }
            "v_rndne_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.glsl(b, f32_, Glsl::RoundEven, &[a])
            }
            "v_fract_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                self.fract_below_one(b, a, 1.0, f32::from_bits(0x3F7F_FFFF))
            }
            "v_fma_f32" | "v_mad_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let d = self.float_of(b, inst, v.src[2], Some(&v), 2)?;
                if super::mad_unfused::is_unfused_mad(name) {
                    // RDNA's MAD rounds the product on its own (`mad_unfused.rs`).
                    self.mad_separate(b, a, c, d)
                } else {
                    self.glsl(b, f32_, Glsl::Fma, &[a, c, d])
                }
            }
            "v_ldexp_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let exp = self.src_bits(b, inst, &v, 1);
                self.glsl(b, f32_, Glsl::Ldexp, &[a, exp])
            }
            "v_min3_f32" | "v_max3_f32" | "v_med3_f32" => {
                let a = self.float_of(b, inst, v.src[0], Some(&v), 0)?;
                let c = self.float_of(b, inst, v.src[1], Some(&v), 1)?;
                let d = self.float_of(b, inst, v.src[2], Some(&v), 2)?;
                if name == "v_med3_f32" && nan_minmax() {
                    self.med3_f32(b, inst, &v, [a, c, d])
                } else {
                    self.three(b, name, a, c, d, true)
                }
            }
            "v_min3_i32" | "v_max3_i32" | "v_med3_i32" | "v_min3_u32" | "v_max3_u32"
            | "v_med3_u32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                let d = self.src_bits(b, inst, &v, 2);
                self.three(b, name, a, c, d, false)
            }
            "v_min_i32" | "v_max_i32" | "v_min_u32" | "v_max_u32" => {
                let a = self.src_bits(b, inst, &v, 0);
                let c = self.src_bits(b, inst, &v, 1);
                let signed = name.ends_with("i32");
                let less = match (name.starts_with("v_min"), signed) {
                    (true, true) => b.slt(bool_, a, c),
                    (true, false) => b.ult(bool_, a, c),
                    (false, true) => b.sgt(bool_, a, c),
                    (false, false) => b.ugt(bool_, a, c),
                };
                b.select(i32_, less, a, c)
            }
            other => {
                return Err(Error::Unsupported {
                    offset: inst.machine.offset,
                    what: other,
                });
            }
        };
        // A register variable holds a dword, so a float-producing
        // instruction's result is bitcast back to `i32` before the store:
        // storing `float` into an `int` variable is what `spirv-val`
        // reports as "pointer's type does not match object's type".
        let result = if Self::produces_float(name) {
            // The VOP3 output modifier and clamp belong to float results.
            let modified = self.output_modifier(b, result, &v)?;
            b.bitcast(i32_, modified)
        } else {
            result
        };
        let result = if v.sdwa.is_some() {
            let previous = inst.read(dst).and_then(|value| self.load_i32(b, value));
            self.sdwa_destination(b, &v, previous, result)
        } else {
            result
        };
        self.store_i32(b, dst, result);
        Ok(())
    }

    /// Whether `name`'s result is a float.
    ///
    /// The register file is dwords, and an instruction's result type must
    /// match the variable it lands in, so every arm that computes in
    /// `float` has to be known here. The conversions *out of* float and the
    /// half/pack forms are the exceptions: they produce integers.
    pub(super) fn produces_float(name: &str) -> bool {
        // A comparison's result is a lane mask, whatever its sources are.
        if name.starts_with("v_cmp") {
            return false;
        }
        // `v_cvt_<result>_<source>` names its result first (`v_cvt_f32_u32`
        // is a float); every other vector instruction names its result type
        // last (`v_add_f32`). A conversion's modifier (`v_cvt_flr_i32_f32`)
        // sits where the result type would, and is not `f32`, which is the
        // answer for those too.
        let tokens: Vec<&str> = name.split('_').collect();
        let result = if tokens.len() > 2 && tokens.get(1) == Some(&"cvt") {
            tokens[2]
        } else {
            tokens.last().copied().unwrap_or_default()
        };
        result == "f32" || name == "v_mul_f32_legacy"
    }

    /// `v_med3_f32` under the console's NaN rule, with the tests the operands leave needless dropped.
    ///
    /// Two constant bounds (`med3(x, 0, 1)`, the usual clamp): `min(max(x, lo), hi)` is exact, a NaN `x`
    /// included (it answers `lo`, which is `min3` of the three). Otherwise only the operands the facts do
    /// not prove finite are tested for NaN.
    fn med3_f32(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, src: [Id; 3]) -> Id {
        let (f32_, bool_) = (self.types.f32_, self.types.bool_);
        let k = [0, 1, 2].map(|at| constant_source(v, at).filter(|x| !x.is_nan()));
        for x in 0..3 {
            let (i, j) = ((x + 1) % 3, (x + 2) % 3);
            if let (Some(ki), Some(kj)) = (k[i], k[j]) {
                let (lo, hi) = if ki.total_cmp(&kj).is_le() { (src[i], src[j]) } else { (src[j], src[i]) };
                let raised = self.glsl(b, f32_, Glsl::NMax, &[src[x], lo]);
                return self.glsl(b, f32_, Glsl::NMin, &[raised, hi]);
            }
        }
        let [a, c, d] = src;
        let low = self.glsl(b, f32_, Glsl::NMin, &[a, c]);
        let high = self.glsl(b, f32_, Glsl::NMax, &[a, c]);
        let middle = self.glsl(b, f32_, Glsl::NMin, &[high, d]);
        let median = self.glsl(b, f32_, Glsl::NMax, &[low, middle]);
        let mut any = None;
        for (at, &operand) in src.iter().enumerate() {
            if self.facts.operand(inst, v, at) & super::finite::FIN != 0 {
                continue;
            }
            let nan = b.isnan(bool_, operand);
            any = Some(match any {
                Some(seen) => b.logical_or(bool_, seen, nan),
                None => nan,
            });
        }
        let Some(any) = any else {
            return median;
        };
        let min3 = self.glsl(b, f32_, Glsl::NMin, &[low, d]);
        b.select(f32_, any, min3, median)
    }

    /// `min3`/`max3`/`med3` of `a`, `c`, `d`: two two-input picks, since
    /// the extended set's three-input forms are not in the subset every
    /// driver validates. `med3` is the median, which is `max(min(a, c),
    /// min(max(a, c), d))`.
    pub(super) fn three(
        &mut self,
        b: &mut Builder,
        name: &str,
        a: Id,
        c: Id,
        d: Id,
        float: bool,
    ) -> Id {
        if float {
            // RDNA2 `v_min3_f32`/`v_max3_f32`/`v_med3_f32` follow IEEE-754
            // minNum/maxNum (NaN-ignoring): use `GLSL.std.450` `NMin`/`NMax`.
            let f32_ = self.types.f32_;
            if name.contains("med3") {
                let low = self.glsl(b, f32_, Glsl::NMin, &[a, c]);
                let high = self.glsl(b, f32_, Glsl::NMax, &[a, c]);
                let middle = self.glsl(b, f32_, Glsl::NMin, &[high, d]);
                let median = self.glsl(b, f32_, Glsl::NMax, &[low, middle]);
                if !nan_minmax() {
                    return median;
                }
                // With a NaN among the three the console's `v_med3_f32` is
                // `v_min3_f32` (ISA manual; LLVM's `fmed3` fold agrees): the
                // plain median answers the larger of the other two when the
                // NaN is `d`. vodka does the same (larp-shader/src/emit/lower.rs `Lower::med3`, GPL-3.0).
                let bool_ = self.types.bool_;
                let (na, nc, nd) = (b.isnan(bool_, a), b.isnan(bool_, c), b.isnan(bool_, d));
                let any = b.logical_or(bool_, na, nc);
                let any = b.logical_or(bool_, any, nd);
                let min3 = self.glsl(b, f32_, Glsl::NMin, &[low, d]);
                return b.select(f32_, any, min3, median);
            }
            let op = if name.contains("min3") {
                Glsl::NMin
            } else {
                Glsl::NMax
            };
            let first = self.glsl(b, f32_, op, &[a, c]);
            return self.glsl(b, f32_, op, &[first, d]);
        }
        let bool_ = self.types.bool_;
        let ty = self.types.i32_;
        let signed = !name.ends_with("u32");
        let less = |b: &mut Builder, x: Id, y: Id| -> Id {
            if signed {
                b.slt(bool_, x, y)
            } else {
                b.ult(bool_, x, y)
            }
        };
        let pick = |b: &mut Builder, min: bool, x: Id, y: Id| -> Id {
            let condition = less(b, x, y);
            b.select(
                ty,
                condition,
                if min { x } else { y },
                if min { y } else { x },
            )
        };
        if name.contains("med3") {
            // median(a, c, d) = max(min(a, c), min(max(a, c), d))
            let low = pick(b, true, a, c);
            let high = pick(b, false, a, c);
            let middle = pick(b, true, high, d);
            return pick(b, false, low, middle);
        }
        let min = name.contains("min3");
        let first = pick(b, min, a, c);
        pick(b, min, first, d)
    }
}

/// `VICTORY_NAN_MINMAX=0`: `v_med3_f32` with a NaN operand is the plain median (old). Keyed.
pub(crate) fn nan_minmax() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_NAN_MINMAX").map_or(true, |v| v.trim() != "0"))
}

/// Source `at` as the value it has when it is a literal or inline constant, `abs` and `neg` applied.
fn constant_source(v: &Valu, at: usize) -> Option<f32> {
    if v.sdwa.is_some() || v.dpp.is_some() {
        return None;
    }
    let mut bits = match *v.src.get(at)? {
        Operand::Literal(word) => word,
        Operand::Const(code @ (128..=208 | 240..=248)) => const_value(code) as u32,
        _ => return None,
    };
    if v.abs >> at & 1 != 0 {
        bits &= 0x7fff_ffff;
    }
    if v.neg >> at & 1 != 0 {
        bits ^= 0x8000_0000;
    }
    Some(f32::from_bits(bits))
}

/// `VICTORY_CVT_RPI` (on unless `0`, keyed): `v_cvt_rpi_i32_f32` is `floor(x + 0.5)` as the ISA says, not
/// round-half-even (0 for 0.5 and 2 for 2.5 where the console gives 1 and 3).
fn rpi_half_up() -> bool {
    std::env::var_os("VICTORY_CVT_RPI").is_none_or(|v| v != "0")
}
