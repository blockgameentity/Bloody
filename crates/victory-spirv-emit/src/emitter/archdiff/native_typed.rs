//! `tbuffer_load_format_*` of the reference, from the manual's data-format
//! table (written out independently of the translator's `typed.rs`): the
//! channels of a packed 8- or 16-bit format converted to floats or integers,
//! the channels the format lacks defaulting to 0 (alpha: 1).

use victory_shader::gfx10::{Fields, NULL, Operand};

use super::native::Native;
use super::native_mem::width;

/// `(bits per channel, channels, signed, normalised)` of a MTBUF data format.
fn layout(format: u8) -> Option<(u32, u32, bool, bool)> {
    Some(match format {
        56 => (8, 4, false, true),  // 8_8_8_8_UNORM
        57 => (8, 4, true, true),   // 8_8_8_8_SNORM
        60 => (8, 4, false, false), // 8_8_8_8_UINT
        61 => (8, 4, true, false),  // 8_8_8_8_SINT
        23 => (16, 2, false, true), // 16_16_UNORM
        24 => (16, 2, true, true),  // 16_16_SNORM
        27 => (16, 2, false, false),
        28 => (16, 2, true, false),
        69 => (16, 4, false, false), // 16_16_16_16_UINT
        70 => (16, 4, true, false),
        // 2_10_10_10: x at bit 0, y 10, z 20, w (2 bits) 30; `bits` here is the colour width.
        50 => (10, 4, false, true),
        51 => (10, 4, true, true),
        54 => (10, 4, false, false),
        55 => (10, 4, true, false),
        _ => return None,
    })
}

impl Native<'_> {
    /// `tbuffer_load_format_{x,xy,xyz,xyzw}` through a descriptor with an
    /// offset (and optionally an index) address.
    pub(super) fn typed_load(&mut self, name: &str, f: &Fields) -> Result<(), String> {
        let Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, .. } = f else {
            return Err(format!("ref: operands of {name}"));
        };
        let (Some(Operand::Vector { reg: d, .. }), Operand::Scalar { code: r, .. }) = (data, rsrc) else {
            return Err(format!("ref: operands of {name}"));
        };
        let descriptor = self.wave.sgpr[usize::from(*r) + 3];
        let format = format.unwrap_or(((descriptor >> 12) & 127) as u8);
        let (bits, channels, signed, norm) = layout(format).ok_or_else(|| format!("ref: {name}, format {format}"))?;
        let want = width(name).ok_or_else(|| format!("ref: {name}"))?;
        let w = |k: u8| self.wave.sgpr[(*r + k) as usize];
        let base = u64::from(w(0)) | u64::from(w(1) & 0xffff) << 32;
        let stride = u64::from(w(1) >> 16 & 0x3fff);
        let vaddr = match addr {
            Operand::Vector { reg, .. } => *reg,
            _ => 0,
        };
        let vg = |this: &Self, k: u8| u64::from(this.wave.vgpr[(vaddr + k) as usize][this.lane]);
        let (index, voff) = match (*idxen, *offen) {
            (true, true) => (vg(self, 0), vg(self, 1)),
            (true, false) => (vg(self, 0), 0),
            (false, true) => (0, vg(self, 0)),
            (false, false) => (0, 0),
        };
        let soff = if matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
            0
        } else {
            u64::from(self.read(soffset)?)
        };
        let payload = if bits == 10 { 32 } else { bits * channels };
        let words = [w(0), w(1), w(2), w(3)];
        let (dwords, bytes) = if payload < 32 { (1, payload / 8) } else { (payload / 32, 0) };
        let in_range = super::native_mem::range_mask(words, index, voff + u64::from(*offset), self.lane, dwords, bytes, true) != 0
            && !(*idxen && super::native_mem::starts_past_4g(words, index, stride));
        let at = super::native_mem::buffer_at(base, index * stride + voff + u64::from(*offset) + soff);
        self.tainting = (0..bits * channels / 32).any(|k| self.mem.in_window(at + 4 * u64::from(k)));
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(());
        }
        let per_dword = (32 / bits).max(1);
        for k in 0..want {
            let value = if k >= channels {
                // Missing channels: 0, alpha 1 (1.0 normalised, 1 integer).
                match (k == 3, norm) {
                    (true, true) => 1.0f32.to_bits(),
                    (true, false) => 1,
                    _ => 0,
                }
            } else if !in_range {
                0
            } else {
                let dword = self.mem.read(at + 4 * u64::from(if bits == 10 { 0 } else { k / per_dword }), 4) as u32;
                let (shift, bits) = if bits == 10 { ([0, 10, 20, 30][k as usize], if k == 3 { 2 } else { 10 }) } else { (bits * (k % per_dword), bits) };
                let raw = dword >> shift & ((1u64 << bits) - 1) as u32;
                let int = if signed { ((raw << (32 - bits)) as i32) >> (32 - bits) } else { raw as i32 };
                match (norm, signed) {
                    // UINT/SINT return the integer (USCALED/SSCALED would convert it).
                    (false, true) => int as u32,
                    (false, false) => raw,
                    (true, true) => (int as f32 / ((1u32 << (bits - 1)) - 1) as f32).max(-1.0).to_bits(),
                    (true, false) => (raw as f32 / ((1u64 << bits) - 1) as f32).to_bits(),
                }
            };
            self.write32(&Operand::Vector { reg: d + k as u8, dwords: 1 }, value)?;
        }
        Ok(())
    }

    /// `image_load`: textures are not simulated on either side, so the
    /// reference returns zeros and what is compared is everything that does not
    /// depend on the texel.
    pub(super) fn image_zero(&mut self, f: &Fields, gather: bool) -> Result<(), String> {
        let Fields::Image { data: Operand::Vector { reg, .. }, dmask, tfe: false, d16, dim, .. } = f else {
            return Err("ref: image_load operands".into());
        };
        if self.wave.exec >> self.lane & 1 != 0
            && !*d16
            && let Some(t) = super::knobs::texel_for_dim(*dim)
        {
            // The channels the mask enables, in order, from the shared constant texel
            // (zero on a lane `ARCHDIFF_TEXEL_LANES` leaves out).
            let t = if super::run::texel_lane_on(self.lane) { super::run::texel_alt(self.lane).filter(|_| *dim & 7 != 2).unwrap_or(t) } else { [0.0; 4] };
            let mut k = 0u8;
            // A gather fills four registers whatever channel its mask names.
            for c in (0..4).filter(|c| gather || dmask >> c & 1 != 0) {
                self.write32(&Operand::Vector { reg: reg + k, dwords: 1 }, t[c].to_bits())?;
                k += 1;
            }
            return Ok(());
        }
        if self.wave.exec >> self.lane & 1 != 0 {
            // `ARCHDIFF_TEXEL` (`run::texel`, zero by default): the channels `dmask` names, in order.
            // Only 2D (and 2D arrays, which the module reads through the 2D tag): the stamped fake
            // descriptors carry the 2D tag, so the module skips 1D, 3D and cube reads.
            let on = matches!(*dim & 7, 1 | 5) && super::run::texel_lane_on(self.lane);
            let t = if on { super::run::texel_alt(self.lane).unwrap_or_else(super::run::texel) } else { [0.0; 4] };
            // A gather fills four registers; the module answers it with the texel's four channels.
            let mask = if *dmask == 0 || gather { 0xf } else { *dmask };
            let words: Vec<u32> = (0..4).filter(|c| mask >> c & 1 != 0).map(|c| t[c].to_bits()).collect();
            let n = if gather { 4 } else if *d16 { dmask.count_ones().div_ceil(2) } else { dmask.count_ones() };
            // A `d16` load packs two half channels a register. Answered as zero except under
            // `ARCHDIFF_IMAGES`, where what is stored from it is compared.
            let halves = *d16 && !gather && std::env::var_os("ARCHDIFF_IMAGES").is_some();
            let half = |k: usize| words.get(k).map_or(0, |&w| victory_isa_ref::half::to_f16_bits(f32::from_bits(w), true));
            for k in 0..n.max(1) as u8 {
                let at = usize::from(k);
                let word = if halves {
                    victory_isa_ref::half::pack(half(2 * at), half(2 * at + 1))
                } else if *d16 {
                    0
                } else {
                    words.get(at).copied().unwrap_or(0)
                };
                self.write32(&Operand::Vector { reg: reg + k, dwords: 1 }, word)?;
            }
        }
        Ok(())
    }

}

/// Half-precision conversions the reference has no semantics for.
pub(super) const OPAQUE: &[&str] = &[
    "v_fma_mixlo_f16", "v_fma_mixhi_f16", "v_pack_b32_f16", "v_cvt_f16_f32", "v_cvt_pkrtz_f16_f32",
    // Value ops the reference has no rule for (`v_mac`/`v_mad_legacy` are unfused): a
    // tainted zero keeps them out of the comparison and the rest of the program in it.
    "v_cvt_f32_f16", "v_mac_f32", "v_madak_f32", "v_madmk_f32", "v_mad_legacy_f32", "v_mac_legacy_f32",
    "v_fma_mix_f32", "v_cubema_f32", "v_cubesc_f32", "v_cubetc_f32", "v_cubeid_f32",
    "v_lshrrev_b16",
];

impl Native<'_> {
    /// One of [`OPAQUE`]: the destination becomes a tainted zero, so everything computed from it is
    /// left out of the comparison (they feed packed 16-bit parameter exports,
    /// not positions). `Ok(true)` when `name` was one of them.
    pub(super) fn opaque(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        let Fields::Valu(v) = f else { return Ok(false) };
        if !OPAQUE.contains(&name) {
            return Ok(false);
        }
        let Some(dst @ Operand::Vector { .. }) = &v.dst else { return Err(format!("ref: destination of {name}")) };
        // The conversions `native_half.rs` computes exactly; a modifier it refuses leaves the
        // old opaque answer (a tainted zero) rather than stopping the run.
        if let Ok(true) = self.half_lane(name, v) {
            return Ok(true);
        }
        if let Ok(true) = self.fma_mix_lane(name, v) {
            return Ok(true);
        }
        if super::native_cube::CUBE.contains(&name) && self.cube_lane(name, v)? {
            return Ok(true);
        }
        if let Some(word) = self.unfused_mad(name, v, dst)? {
            self.write32(dst, word)?;
            return Ok(true);
        }
        // `v_cvt_f32_f16` without modifiers (an SDWA source select is fine): the half's exact
        // float, so the half-float constants of a light (colours, directions) stay compared.
        if name == "v_cvt_f32_f16"
            && v.neg == 0
            && v.abs == 0
            && !v.clamp
            && v.omod == 0
            && v.dpp.is_none()
            && v.opsel == 0
            && v.sdwa.is_none_or(|s| s.dst_sel == 6)
            && let Some(src) = v.src.first()
        {
            self.tainting = self.tainted(src);
            let mut w = self.read(src)?;
            if let Some(s) = v.sdwa {
                w = super::native_src::sdwa_pick(w, s.src_sel[0], false);
            }
            if self.wave.exec >> self.lane & 1 != 0 {
                self.write32(dst, half_to_f32(w as u16).to_bits())?;
            }
            return Ok(true);
        }
        self.tainting = true;
        self.write32(dst, 0)?;
        Ok(true)
    }

    /// The unfused multiply-adds (`v_mad*`, `v_mac*`, legacy: `0 * x = 0`), computed for the lane:
    /// `a * b` rounded, then `+ c`, with VOP3 `neg`/`abs`, `clamp` and `omod`. `None` for the others.
    fn unfused_mad(&mut self, name: &str, v: &victory_shader::gfx10::Valu, dst: &Operand) -> Result<Option<u32>, String> {
        let legacy = name.contains("legacy");
        let mac = name.starts_with("v_mac");
        if !matches!(name, "v_mac_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" | "v_mac_legacy_f32") {
            return Ok(None);
        }
        let mut f = [0f32; 3];
        for (k, slot) in f.iter_mut().enumerate() {
            let op = if mac && k == 2 { dst } else { v.src.get(k).ok_or_else(|| format!("ref: operands of {name}"))? };
            let mut w = self.read(op)?;
            if v.abs >> k & 1 != 0 {
                w &= 0x7fff_ffff;
            }
            if v.neg >> k & 1 != 0 {
                w ^= 0x8000_0000;
            }
            // The program's `f32` denormal mode reads a denormal source as zero (the legacy forms
            // always do: `v_mad_legacy_f32` flushes whatever the mode).
            let field = if legacy { 0 } else { super::float_env::denorm32_here() };
            *slot = f32::from_bits(super::float_env::flush_if(field, 1, w));
        }
        let mode = if legacy { 0 } else { super::float_env::denorm32_here() };
        let product = if legacy && (f[0] == 0.0 || f[1] == 0.0) { 0.0 } else { f[0] * f[1] };
        let product = f32::from_bits(super::float_env::flush_if(mode, 2, product.to_bits()));
        let mut r = product + f[2];
        r *= match v.omod {
            1 => 2.0,
            2 => 4.0,
            3 => 0.5,
            _ => 1.0,
        };
        if v.clamp {
            r = if r.is_nan() { 0.0 } else { r.clamp(0.0, 1.0) };
        }
        Ok(Some(super::float_env::flush_if(mode, 2, r.to_bits())))
    }

    /// `exp pos0..pos3` and `exp mrt0..mrt7`: the enabled channels of the lane, if the lane is
    /// on (each dword exactly as exported: what the CB stores for a 32-bit colour format).
    /// Whole waves: primitives and parameters too. Compressed exports are not recorded.
    pub(super) fn record_export(&mut self, f: &Fields) -> Result<(), String> {
        let Fields::Exp { target, src, compr: false, .. } = f else { return Ok(()) };
        let prim = *target == 20 && self.full;
        let colour = *target < 8;
        let param = (32..64).contains(target) && self.full;
        if !((12..=15).contains(target) || prim || colour || param) || self.wave.exec >> self.lane & 1 == 0 {
            return Ok(());
        }
        let mut channels = [None; 4];
        for (k, s) in src.iter().enumerate() {
            if let Some(op) = s {
                channels[k] = Some(self.read(op)?);
            }
        }
        self.exports.push((self.lane, *target, channels));
        Ok(())
    }

    /// `v_ffbl_b32`: the index of the lowest set bit, -1 for none (`victory_isa_ref` has no op
    /// for it). `Ok(false)` for any other instruction.
    pub(super) fn ffbl(&mut self, name: &str, v: &victory_shader::gfx10::Valu) -> Result<bool, String> {
        let (true, Some(d), [s]) = (matches!(name, "v_ffbl_b32" | "v_ffbh_i32"), v.dst, v.src.as_slice()) else { return Ok(false) };
        if v.dpp.is_some() || v.sdwa.is_some() {
            return Err(format!("ref: modifier on {name}"));
        }
        let s = *s;
        self.per_lane(|n| {
            if n.wave.exec >> n.lane & 1 != 0 {
                let x = n.read(&s)?;
                // `v_ffbh_i32`: the first bit from the MSB that differs from the sign, -1 for 0 and -1.
                let r = if name == "v_ffbl_b32" {
                    if x == 0 { u32::MAX } else { x.trailing_zeros() }
                } else {
                    let y = if x >> 31 != 0 { !x } else { x };
                    if y == 0 { u32::MAX } else { y.leading_zeros() }
                };
                n.write32(&d, r)?;
            }
            Ok(())
        })?;
        Ok(true)
    }
}

/// IEEE half to float, exactly (denormals, infinities and NaNs included).
pub(super) fn half_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = (u32::from(h >> 15), u32::from(h >> 10 & 0x1f), u32::from(h & 0x3ff));
    let bits = match (exp, man) {
        (0, 0) => sign << 31,
        (0, m) => {
            // Denormal: m * 2^-24, exact in f32.
            let f = m as f32 * f32::from_bits(0x3380_0000);
            return if sign != 0 { -f } else { f };
        }
        (0x1f, m) => sign << 31 | 0x7f80_0000 | m << 13,
        (e, m) => sign << 31 | (e + 112) << 23 | m << 13,
    };
    f32::from_bits(bits)
}
