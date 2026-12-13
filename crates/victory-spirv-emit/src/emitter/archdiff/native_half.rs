//! The reference's 16-bit float VALU (VOP1/VOP2/VOP3, not packed): `v_add/sub/subrev/mul/
//! min/max_f16`, `v_fma/fmac/med3/min3/max3_f16`, and the conversions `v_cvt_f16_f32`,
//! `v_cvt_f32_f16`, `v_cvt_pkrtz_f16_f32`, `v_pack_b32_f16`, over `victory_isa_ref::half`
//! (IEEE binary16, the reset denormal mode: f16 subnormals kept, f32 subnormal inputs flushed).
//!
//! Operands: a 16-bit source is the low half of its register, or the high half when its VOP3
//! `op_sel` bit is set; VOP3 `abs`/`neg` clear/flip the half's sign. The result goes to the low
//! half with the high half zeroed, or with `op_sel[3]` to the high half with the low half kept.
//! (The zeroing is the GFX9+ rule for these opcodes as LLVM's `zeroesHigh16BitsOfDest` states
//! it; the manual's text was not at hand when this was written.) DPP, SDWA (except a source
//! select on `v_cvt_f32_f16`) and `omod` are refused.

use victory_isa_ref::half::{self, Mode};
use victory_shader::gfx10::{Operand, Valu};

use super::native::Native;
use super::native_src::sdwa_pick;

/// The 16-bit float ops this file computes.
pub(super) const HALF: &[&str] = &[
    "v_add_f16", "v_sub_f16", "v_subrev_f16", "v_mul_f16", "v_min_f16", "v_max_f16", "v_fma_f16",
    "v_fmac_f16", "v_med3_f16", "v_min3_f16", "v_max3_f16", "v_cvt_f16_f32", "v_cvt_f32_f16",
    "v_cvt_pkrtz_f16_f32", "v_pack_b32_f16", "v_rcp_f16", "v_sqrt_f16", "v_rsq_f16", "v_floor_f16",
    "v_ceil_f16", "v_trunc_f16", "v_rndne_f16", "v_fract_f16",
];

/// The one-source ops among [`HALF`] (`unary_half`).
const UNARY: &[&str] =
    &["v_rcp_f16", "v_sqrt_f16", "v_rsq_f16", "v_floor_f16", "v_ceil_f16", "v_trunc_f16", "v_rndne_f16", "v_fract_f16"];

/// The one-source 16-bit ops, computed on the half's exact `f64` value and rounded once onto the
/// half grid through `f32` (`rcp`/`sqrt`/`rsq` are exact or far from a half tie in `f32`, so the
/// two roundings agree with one; the hardware's own `rcp`/`rsq` are specified to about 1 ulp).
fn unary_half(name: &str, x: f32) -> f32 {
    let d = f64::from(x);
    let r = match name {
        "v_rcp_f16" => 1.0 / d,
        "v_sqrt_f16" => d.sqrt(),
        "v_rsq_f16" => 1.0 / d.sqrt(),
        "v_floor_f16" => d.floor(),
        "v_ceil_f16" => d.ceil(),
        "v_trunc_f16" => d.trunc(),
        "v_rndne_f16" => d.round_ties_even(),
        // `x - floor(x)`, kept below 1.0 (the largest half under it) and NaN/inf to NaN.
        _ if x.is_infinite() => f64::NAN,
        _ => (d - d.floor()).min(f64::from(half::to_f32(0x3bff))),
    };
    r as f32
}

impl Native<'_> {
    /// Source `k` of a 16-bit op: its half by `op_sel`, then `abs`, then `neg`.
    fn half_src(&self, v: &Valu, k: usize, op: &Operand) -> Result<u16, String> {
        let mut w = self.read(op)?;
        if let Some(s) = v.sdwa {
            w = sdwa_pick(w, s.src_sel[k.min(1)], false);
        }
        let mut h = if v.opsel >> k & 1 != 0 { (w >> 16) as u16 } else { w as u16 };
        if v.abs >> k & 1 != 0 {
            h &= 0x7fff;
        }
        if v.neg >> k & 1 != 0 {
            h ^= 0x8000;
        }
        Ok(h)
    }

    /// Source `k` of a 32-bit float operand: `abs`, `neg`, then an `f32` subnormal read as zero.
    fn f32_src(&self, v: &Valu, k: usize, op: &Operand) -> Result<f32, String> {
        let mut w = self.read(op)?;
        if v.abs >> k & 1 != 0 {
            w &= 0x7fff_ffff;
        }
        if v.neg >> k & 1 != 0 {
            w ^= 0x8000_0000;
        }
        if w & 0x7f80_0000 == 0 {
            w &= 0x8000_0000;
        }
        Ok(f32::from_bits(w))
    }

    /// One of [`HALF`] at the executing lane; `Ok(false)` for any other name.
    pub(super) fn half_lane(&mut self, name: &str, v: &Valu) -> Result<bool, String> {
        if !HALF.contains(&name) {
            return Ok(false);
        }
        let cvt_up = name == "v_cvt_f32_f16";
        if v.dpp.is_some() || v.omod != 0 || (v.sdwa.is_some() && !(cvt_up && v.sdwa.is_some_and(|s| s.dst_sel == 6))) {
            return Err(format!("ref: dpp/sdwa/omod on {name}"));
        }
        let Some(dst @ Operand::Vector { .. }) = v.dst else { return Err(format!("ref: destination of {name}")) };
        let mut srcs: Vec<Operand> = v.src.clone();
        if name == "v_fmac_f16" {
            if v.opsel != 0 {
                return Err(format!("ref: op_sel on {name}"));
            }
            srcs.truncate(2);
            srcs.push(dst);
        }
        let unary = UNARY.contains(&name);
        let need = match name {
            "v_cvt_f16_f32" | "v_cvt_f32_f16" => 1,
            _ if unary => 1,
            "v_fma_f16" | "v_fmac_f16" | "v_med3_f16" | "v_min3_f16" | "v_max3_f16" => 3,
            _ => 2,
        };
        if srcs.len() < need {
            return Err(format!("ref: {name} operand shape"));
        }
        self.tainting = srcs[..need].iter().any(|s| self.tainted(s));
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(true);
        }
        let mode = Mode { clamp: v.clamp, ..Mode::default() };
        let h = |n: &Self, k: usize| n.half_src(v, k, &srcs[k]);
        let word = match name {
            "v_cvt_f32_f16" => {
                let x = half::to_f32(h(self, 0)?);
                let x = if v.clamp { victory_isa_ref::float::clamp_01(x) } else { x };
                x.to_bits()
            }
            "v_cvt_pkrtz_f16_f32" | "v_pack_b32_f16" => {
                if v.clamp {
                    return Err(format!("ref: clamp on {name}"));
                }
                let (lo, hi) = if name == "v_pack_b32_f16" {
                    (h(self, 0)?, h(self, 1)?)
                } else {
                    (
                        half::to_f16_bits_rtz(self.f32_src(v, 0, &srcs[0])?, true),
                        half::to_f16_bits_rtz(self.f32_src(v, 1, &srcs[1])?, true),
                    )
                };
                half::pack(lo, hi)
            }
            _ => {
                let r = match name {
                    "v_cvt_f16_f32" => half::store(self.f32_src(v, 0, &srcs[0])?, mode),
                    _ if unary => half::store(unary_half(name, half::read(h(self, 0)?, mode)), mode),
                    "v_add_f16" => half::add(h(self, 0)?, h(self, 1)?, mode),
                    "v_sub_f16" => half::add(h(self, 0)?, h(self, 1)? ^ 0x8000, mode),
                    "v_subrev_f16" => half::add(h(self, 1)?, h(self, 0)? ^ 0x8000, mode),
                    "v_mul_f16" => half::mul(h(self, 0)?, h(self, 1)?, mode),
                    "v_min_f16" => half::min(h(self, 0)?, h(self, 1)?, mode),
                    "v_max_f16" => half::max(h(self, 0)?, h(self, 1)?, mode),
                    "v_fma_f16" | "v_fmac_f16" => half::fma(h(self, 0)?, h(self, 1)?, h(self, 2)?, mode),
                    "v_med3_f16" => half::med3(h(self, 0)?, h(self, 1)?, h(self, 2)?, mode),
                    _ => {
                        // min3/max3: two minNum/maxNum steps, one rounding (each input is a half).
                        let plain = Mode { clamp: false, ..mode };
                        let (a, b, c) = (h(self, 0)?, h(self, 1)?, h(self, 2)?);
                        let ab = if name == "v_min3_f16" { half::min(a, b, plain) } else { half::max(a, b, plain) };
                        if name == "v_min3_f16" { half::min(ab, c, mode) } else { half::max(ab, c, mode) }
                    }
                };
                if v.opsel >> 3 & 1 != 0 {
                    u32::from(r) << 16 | (self.read(&dst)? & 0xffff)
                } else {
                    u32::from(r)
                }
            }
        };
        self.write32(&dst, word)?;
        Ok(true)
    }

    /// `v_fma_mix_f32` / `v_fma_mixlo_f16` / `v_fma_mixhi_f16` at the executing lane: `op_sel_hi[k]`
    /// set = source k is a half (`op_sel[k]` picks which of the dword), clear = a single; `neg_hi`
    /// takes the absolute value first, then `neg` negates; one fused `f32` multiply-add; `clamp`
    /// to [0, 1]; the half forms round to nearest even into one half and keep the other.
    /// `Ok(false)` for any other name.
    pub(super) fn fma_mix_lane(&mut self, name: &str, v: &Valu) -> Result<bool, String> {
        if !matches!(name, "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16") {
            return Ok(false);
        }
        if v.dpp.is_some() || v.sdwa.is_some() || v.omod != 0 || v.src.len() < 3 {
            return Err(format!("ref: dpp/sdwa/omod on {name}"));
        }
        let Some(dst @ Operand::Vector { .. }) = v.dst else { return Err(format!("ref: destination of {name}")) };
        self.tainting = v.src[..3].iter().any(|s| self.tainted(s));
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(true);
        }
        let mut x = [0f32; 3];
        for (k, slot) in x.iter_mut().enumerate() {
            let w = self.read(&v.src[k])?;
            let mut f = if v.opsel_hi >> k & 1 != 0 {
                half::to_f32(if v.opsel >> k & 1 != 0 { (w >> 16) as u16 } else { w as u16 })
            } else if w & 0x7f80_0000 == 0 {
                f32::from_bits(w & 0x8000_0000)
            } else {
                f32::from_bits(w)
            };
            if v.neg_hi >> k & 1 != 0 {
                f = f.abs();
            }
            if v.neg >> k & 1 != 0 {
                f = -f;
            }
            *slot = f;
        }
        let mut r = x[0].mul_add(x[1], x[2]);
        if v.clamp {
            r = victory_isa_ref::float::clamp_01(r);
        }
        let word = match name {
            "v_fma_mix_f32" => r.to_bits(),
            _ => {
                let h = u32::from(half::store(r, Mode::default()));
                let old = self.read(&dst)?;
                if name == "v_fma_mixlo_f16" { (old & 0xffff_0000) | h } else { (old & 0xffff) | h << 16 }
            }
        };
        self.write32(&dst, word)?;
        Ok(true)
    }

    /// `v_cmp[x]_<cond>_f16` and `v_cmp[x]_class_f16`, every lane the model runs: the mask goes to
    /// the destination (VCC or an SGPR pair) or, for `v_cmpx`, to EXEC. `Ok(false)` for other names.
    pub(super) fn half_cmp(&mut self, name: &str, v: &Valu) -> Result<bool, String> {
        let Some(cond) = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_")).and_then(|n| n.strip_suffix("_f16")) else {
            return Ok(false);
        };
        if v.dpp.is_some() || v.clamp || v.omod != 0 {
            return Err(format!("ref: dpp/clamp/omod on {name}"));
        }
        let (Some(dst), [s0, s1, ..]) = (v.dst, v.src.as_slice()) else { return Err(format!("ref: operands of {name}")) };
        let class = cond == "class";
        if !class && cmp_half(cond, 0.0, 0.0).is_none() {
            return Err(format!("ref: no semantics for {name}"));
        }
        let lanes: Vec<usize> = if self.full { (0..victory_isa_ref::WAVE_LANES).collect() } else { vec![self.lane] };
        let (lane, exec) = (self.lane, self.wave.exec & self.mask_all());
        let tainted = self.tainted(s0) || self.tainted(s1);
        let mut m = 0u64;
        for l in lanes.into_iter().filter(|l| exec >> l & 1 != 0) {
            self.lane = l;
            let a = self.half_src(v, 0, s0);
            let hit = match a {
                // The class mask is a plain 32-bit operand (no half select, no modifiers).
                Ok(a) if class => self.read(s1).map(|mask| class_half(a, mask)),
                Ok(a) => self.half_src(v, 1, s1).map(|b| cmp_half(cond, half::to_f32(a), half::to_f32(b)) == Some(true)),
                Err(e) => Err(e),
            };
            let hit = match hit {
                Ok(h) => h,
                Err(e) => {
                    self.lane = lane;
                    return Err(e);
                }
            };
            m |= u64::from(hit) << l;
        }
        self.lane = lane;
        if name.starts_with("v_cmpx_") {
            self.wave.exec = m & exec;
        } else {
            self.write_mask(&dst, m & exec)?;
        }
        if tainted && !self.full {
            self.tainting = true;
        }
        Ok(true)
    }
}

/// `v_cmp_<cond>_f16` at one lane: IEEE comparisons of the two halves (`-0 == +0`); the `n*`
/// forms are the negations, so they hold for an unordered (NaN) pair.
fn cmp_half(cond: &str, a: f32, b: f32) -> Option<bool> {
    let unordered = a.is_nan() || b.is_nan();
    Some(match cond {
        "f" => false,
        "lt" => a < b,
        "eq" => a == b,
        "le" => a <= b,
        "gt" => a > b,
        "lg" => a < b || a > b,
        "ge" => a >= b,
        "o" => !unordered,
        "u" => unordered,
        "nge" => !(a >= b),
        "nlg" => !(a < b || a > b),
        "ngt" => !(a > b),
        "nle" => !(a <= b),
        "neq" => a != b,
        "nlt" => !(a < b),
        "tru" => true,
        _ => return None,
    })
}

/// `v_cmp_class_f16`: whether the half is in a class `mask` names (bit 0 signalling NaN, 1 quiet
/// NaN, 2 -inf, 3 -normal, 4 -subnormal, 5 -0, 6 +0, 7 +subnormal, 8 +normal, 9 +inf).
pub(super) fn class_half(h: u16, mask: u32) -> bool {
    let (neg, exp, mant) = (h >> 15 != 0, h >> 10 & 0x1f, h & 0x3ff);
    let bit = match (exp, mant) {
        (0x1f, 0) => if neg { 2 } else { 9 },
        (0x1f, m) => if m & 0x200 != 0 { 1 } else { 0 },
        (0, 0) => if neg { 5 } else { 6 },
        (0, _) => if neg { 4 } else { 7 },
        _ => if neg { 3 } else { 8 },
    };
    mask >> bit & 1 != 0
}
