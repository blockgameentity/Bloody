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
    "v_cvt_pkrtz_f16_f32", "v_pack_b32_f16",
];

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
        let need = match name {
            "v_cvt_f16_f32" | "v_cvt_f32_f16" => 1,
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
}
