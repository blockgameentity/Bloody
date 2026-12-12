//! The reference's EXEC-writing scalar rules and SOPK moves (`native.rs`):
//! `s_*_saveexec_*`, `s_*_wrexec_*`, `s_movk_i32`, and `v_ffbl_b32`.

use victory_shader::gfx10::Fields;

use super::native::{Key, Native};

impl Native<'_> {
    /// Rules `run_one` has no op for: SOPK moves, the `saveexec` and `wrexec` families and
    /// `v_ffbl_b32` (the lowest set bit's index, -1 for none).
    pub(super) fn special(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        if let Fields::Valu(v) = f {
            // The 16-bit float ALU (`native_half.rs`); the conversions among them that used to be
            // opaque are reached through `opaque` first, which falls back to a tainted zero.
            if super::native_half::HALF.contains(&name) {
                self.per_lane(|n| n.half_lane(name, v).map(|_| ()))?;
                return Ok(true);
            }
            return self.ffbl(name, v);
        }
        let Fields::Sop { dst, src, imm } = f else { return Ok(false) };
        if name == "s_movk_i32" {
            let (Some(d), Some(i)) = (dst, imm) else { return Ok(false) };
            self.write32(d, i32::from(*i as i16) as u32)?;
            return Ok(true);
        }
        // `wrexec`: EXEC and the destination both take the new mask.
        let wrexec = name.contains("_wrexec_");
        let Some(base) = name
            .strip_suffix("_saveexec_b64")
            .or(name.strip_suffix("_saveexec_b32"))
            .or(name.strip_suffix("_wrexec_b64"))
            .or(name.strip_suffix("_wrexec_b32"))
        else {
            return Ok(false);
        };
        let (Some(d), [s]) = (dst, src.as_slice()) else { return Ok(false) };
        let wide = name.ends_with("b64");
        self.tainting = true;
        if self.full {
            (self.tainting, self.masking) = (false, true);
        }
        let a = if wide { self.read64(s)? } else { u64::from(self.read(s)?) };
        let e = self.wave.exec;
        let r = match base {
            "s_and" => a & e,
            "s_or" => a | e,
            "s_xor" => a ^ e,
            "s_andn2" => a & !e,
            "s_orn2" => a | !e,
            "s_andn1" => !a & e,
            "s_orn1" => !a | e,
            "s_nand" => !(a & e),
            "s_nor" => !(a | e),
            "s_xnor" => !(a ^ e),
            other => return Err(format!("ref: {other}_saveexec")),
        };
        let r = if wide { r } else { r & 0xffff_ffff };
        let saved = if wrexec { r & self.mask_all() } else { e };
        if wide { self.write64(d, saved)? } else { self.write32(d, saved as u32)? }
        self.wave.exec = r & self.mask_all();
        self.wave.scc = self.wave.exec != 0;
        self.set_writer(Key::Scc);
        Ok(true)
    }
}
