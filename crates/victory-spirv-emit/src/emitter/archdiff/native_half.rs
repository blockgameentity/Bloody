//! The reference's 16-bit float VALU (VOP1/VOP2/VOP3, not packed): `v_add/sub/subrev/mul/
//! min/max_f16`, `v_fma/fmac/med3/min3/max3_f16`, and the conversions `v_cvt_f16_f32`,
//! `v_cvt_f32_f16`, `v_cvt_pkrtz_f16_f32`, `v_pack_b32_f16`, over `victory_isa_ref::half`
//! (IEEE binary16, the reset denormal mode: f16 subnormals kept, f32 subnormal inputs flushed).
//!
//! Operands: a 16-bit source is the low half of its register, or the high half when its VOP3
//! `op_sel` bit is set; VOP3 `abs`/`neg` clear/flip the half's sign. The result goes to the low
//! half with the high half zeroed, or with `op_sel[3]` to the high half with the low half kept.
//! (The zeroing is the GFX9+ rule for these opcodes as LLVM's `zeroesHigh16BitsOfDest` states
//! it; the manual's text was not at hand when this was written.) SDWA selects sources and a half
//! or whole destination. DPP half adds read the wave before any lane writes.
//! Other DPP forms and `omod` are refused.

use victory_isa_ref::half::{self, Mode};
use victory_shader::gfx10::{Operand, Valu};

use super::native::Native;
use super::native_src::sdwa_pick;

/// The 16-bit float ops this file computes.
pub(super) const HALF: &[&str] = &[
    "v_add_f16", "v_sub_f16", "v_subrev_f16", "v_mul_f16", "v_min_f16", "v_max_f16", "v_fma_f16",
    "v_fmac_f16", "v_med3_f16", "v_min3_f16", "v_max3_f16", "v_cvt_f16_f32", "v_cvt_f32_f16",
    "v_cvt_pkrtz_f16_f32", "v_pack_b32_f16", "v_rcp_f16", "v_sqrt_f16", "v_rsq_f16", "v_floor_f16",
    "v_ceil_f16", "v_trunc_f16", "v_rndne_f16", "v_fract_f16", "v_exp_f16", "v_log_f16",
];

/// The one-source ops among [`HALF`] (`unary_half`).
const UNARY: &[&str] =
    &["v_rcp_f16", "v_sqrt_f16", "v_rsq_f16", "v_floor_f16", "v_ceil_f16", "v_trunc_f16", "v_rndne_f16", "v_fract_f16", "v_exp_f16", "v_log_f16"];

/// The one-source 16-bit ops, computed on the half's exact `f64` value and rounded once onto the
/// half grid through `f32` (`rcp`/`sqrt`/`rsq` are exact or far from a half tie in `f32`, so the
/// two roundings agree with one; the hardware's own `rcp`/`rsq` are specified to about 1 ulp).
fn unary_half(name: &str, x: f32) -> f32 {
    let d = f64::from(x);
    let r = match name {
        "v_rcp_f16" => 1.0 / d,
        "v_sqrt_f16" => d.sqrt(),
        "v_rsq_f16" => 1.0 / d.sqrt(),
        "v_exp_f16" => d.exp2(),
        "v_log_f16" => d.log2(),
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
        Ok(Self::select_half(v, k, self.read16(op)?))
    }

    fn select_half(v: &Valu, k: usize, mut w: u32) -> u16 {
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
        h
    }

    /// Take one snapshot for the whole wave. A reduction can overwrite the
    /// very register its neighbour still needs, as in 37c17107 at PC 0x1a8.
    pub(super) fn half_instruction(&mut self, name: &str, v: &Valu) -> Result<(), String> {
        let Some(dpp) = v.dpp else {
            return self.per_lane(|n| n.half_lane(name, v).map(|_| ()));
        };
        let [first @ Operand::Vector { .. }, second, ..] = v.src.as_slice() else {
            return Err(format!("ref: DPP operands of {name}"));
        };
        let Some(dst @ Operand::Vector { .. }) = v.dst else { return Err(format!("ref: DPP destination of {name}")) };
        if name != "v_add_f16" || v.omod != 0 || v.sdwa.is_some() || v.opsel & 8 != 0 {
            return Err(format!("ref: unhandled half DPP on {name}"));
        }
        let (source, writes) = self.dpp_source(&self.source(first, false)?, dpp)?;
        let mode = Mode { clamp: v.clamp, ..Mode::default() };
        self.tainting = self.tainted(first) || self.tainted(second);
        self.per_lane(|n| {
            if (writes & n.wave.exec) >> n.lane & 1 == 0 {
                return Ok(());
            }
            let a = Self::select_half(v, 0, source.lanes[n.lane]);
            let b = n.half_src(v, 1, second)?;
            n.write32(&dst, u32::from(half::add(a, b, mode)))
        })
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
        // SDWA: source selects on every op; a whole-dword or half destination (`dst_sel` 4, 5, 6).
        let sdwa_ok = v.sdwa.is_none_or(|s| if cvt_up { s.dst_sel == 6 } else { (4..=6).contains(&s.dst_sel) && v.opsel >> 3 & 1 == 0 });
        if v.dpp.is_some() || v.omod != 0 || !sdwa_ok {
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
                    "v_cvt_f16_f32" => self.store_half(self.f32_src(v, 0, &srcs[0])?, mode),
                    _ if unary => self.store_half(unary_half(name, half::read(h(self, 0)?, mode)), mode),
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
                let sdwa = v.sdwa.filter(|s| s.dst_sel != 6);
                if let Some(s) = sdwa {
                    // The other half: zero, the result's sign, or the old value (`dst_unused`).
                    let (r, old) = (u32::from(r), self.read(&dst)?);
                    match (s.dst_sel == 5, s.dst_unused) {
                        (true, 2) => r << 16 | old & 0xffff,
                        (true, _) => r << 16,
                        (false, 2) => old & 0xffff_0000 | r,
                        (false, 1) => r as u16 as i16 as i32 as u32,
                        (false, _) => r,
                    }
                } else if v.opsel >> 3 & 1 != 0 {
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
            let is_half = v.opsel_hi >> k & 1 != 0;
            let w = if is_half { self.read16(&v.src[k])? } else { self.read(&v.src[k])? };
            let mut f = if is_half {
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
                let h = u32::from(self.store_half(r, Mode::default()));
                let old = self.read(&dst)?;
                if name == "v_fma_mixlo_f16" { (old & 0xffff_0000) | h } else { (old & 0xffff) | h << 16 }
            }
        };
        self.write32(&dst, word)?;
        Ok(true)
    }

    fn store_half(&self, x: f32, mode: Mode) -> u16 {
        if !self.round_rtz {
            return half::store(x, mode);
        }
        let x = if mode.clamp { victory_isa_ref::float::clamp_01(x) } else { x };
        half::to_f16_bits_rtz(x, mode.canonical_nan)
    }

    /// `v_cmp[x]_<cond>_f16` and `v_cmp[x]_class_f16`, every lane the model runs: the mask goes to
    /// the destination (VCC or an SGPR pair) or, for `v_cmpx`, to EXEC. `Ok(false)` for other names.
    pub(super) fn half_cmp(&mut self, name: &str, v: &Valu) -> Result<bool, String> {
        let Some((cond, ty)) = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_")).and_then(|n| n.rsplit_once('_')) else {
            return Ok(false);
        };
        if !matches!(ty, "f16" | "u16" | "i16") {
            return Ok(false);
        }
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
                Ok(a) if ty == "u16" => self.half_src(v, 1, s1).map(|b| cmp_half(cond, f32::from(a), f32::from(b)) == Some(true)),
                Ok(a) if ty == "i16" => self.half_src(v, 1, s1).map(|b| cmp_half(cond, f32::from(a as i16), f32::from(b as i16)) == Some(true)),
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
        "lg" | "ne" => a != b,
        "ge" => a >= b,
        "o" => !unordered,
        "u" => unordered,
        "nge" => !matches!(a.partial_cmp(&b), Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)),
        "nlg" => !(a != b),
        "ngt" => !matches!(a.partial_cmp(&b), Some(std::cmp::Ordering::Greater)),
        "nle" => !matches!(a.partial_cmp(&b), Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)),
        "neq" => a != b,
        "nlt" => !matches!(a.partial_cmp(&b), Some(std::cmp::Ordering::Less)),
        "tru" | "t" => true,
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

#[test]
fn dpp_half_add_reads_the_neighbour_before_either_lane_writes() {
    use super::fake::{Mem, Side};
    use victory_isa_ref::Wave;
    // v_add_f16 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
    let code = [0x6402_02e9u32, 0xde54_c101, 0xbf81_0000].map(u32::to_le_bytes).concat();
    let ops = victory_shader::gfx10::decode(&code).unwrap();
    let mut mem = Mem::new(0, Side::Native, Vec::new());
    let mut wave = Wave::new();
    wave.exec = 0x3_0000_0003;
    wave.vgpr[1].fill(0x3c00);
    wave.vgpr[1][1] = 0x4000;
    wave.vgpr[1][32] = 0xbc00;
    let mut n = Native::new(wave, true, 0, &mut mem, Default::default());
    n.full = true;
    n.step(&ops, &Default::default(), 0).unwrap();
    assert_eq!(n.wave.vgpr[1][0..3], [0x4200, 0x4200, 0x3c00]);
    assert_eq!(n.wave.vgpr[1][32..35], [0, 0, 0x3c00]);
}
