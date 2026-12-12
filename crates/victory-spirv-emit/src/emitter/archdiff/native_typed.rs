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
        let Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format: Some(format), .. } = f else {
            return Err(format!("ref: operands of {name}"));
        };
        let (Some(Operand::Vector { reg: d, .. }), Operand::Scalar { code: r, .. }) = (data, rsrc) else {
            return Err(format!("ref: operands of {name}"));
        };
        let (bits, channels, signed, norm) = layout(*format).ok_or_else(|| format!("ref: {name}, format {format}"))?;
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
        let in_range = super::native_mem::range_mask(words, index, voff + u64::from(*offset), self.lane, dwords, bytes, true) != 0;
        let at = base + index * stride + voff + u64::from(*offset) + soff;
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
    pub(super) fn image_zero(&mut self, f: &Fields) -> Result<(), String> {
        let Fields::Image { data: Operand::Vector { reg, .. }, dmask, tfe: false, d16, .. } = f else {
            return Err("ref: image_load operands".into());
        };
        if self.wave.exec >> self.lane & 1 != 0 {
            let n = if *d16 { dmask.count_ones().div_ceil(2) } else { dmask.count_ones() };
            for k in 0..n.max(1) as u8 {
                self.write32(&Operand::Vector { reg: reg + k, dwords: 1 }, 0)?;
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
    "v_fma_mix_f32", "v_subrev_co_ci_u32", "v_cubema_f32", "v_cubesc_f32", "v_cubetc_f32", "v_cubeid_f32",
    "v_cvt_pk_u8_f32",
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
        self.tainting = true;
        self.write32(dst, 0)?;
        Ok(true)
    }

    /// `exp pos0..pos3`: the enabled channels of the lane, if the lane is on.
    /// Parameter, primitive and compressed exports are not recorded.
    pub(super) fn record_export(&mut self, f: &Fields) -> Result<(), String> {
        let Fields::Exp { target, src, compr: false, .. } = f else { return Ok(()) };
        let prim = *target == 20 && self.full;
        if !((12..=15).contains(target) || prim) || self.wave.exec >> self.lane & 1 == 0 {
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
}
