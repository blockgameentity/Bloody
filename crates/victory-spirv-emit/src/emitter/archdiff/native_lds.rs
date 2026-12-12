//! The reference's LDS: dword reads, writes and read-modify-writes of one
//! lane, over a zeroed 64 KiB array (the console's LDS, one workgroup).

use victory_shader::gfx10::{Fields, Operand};

use super::native::Native;

impl Native<'_> {
    fn lds_word(&self, at: u32) -> u32 {
        let a = (at as usize) & 0xffff;
        (0..4).fold(0, |v, k| v | u32::from(self.lds[(a + k) & 0xffff]) << (8 * k))
    }

    fn lds_put(&mut self, at: u32, bytes: usize, value: u32) {
        for k in 0..bytes {
            self.lds[(at as usize + k) & 0xffff] = (value >> (8 * k)) as u8;
        }
    }

    pub(super) fn lds(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        let Fields::Ds { dst, addr, data, offset0, offset1, gds } = f else { return Ok(false) };
        if *gds || name.contains("d16") {
            return Err(format!("ref: {name}"));
        }
        let Some(Operand::Vector { reg, .. }) = addr else { return Err(format!("ref: operands of {name}")) };
        let lane = self.lane;
        let base = self.wave.vgpr[*reg as usize][lane];
        let live = self.wave.exec >> lane & 1 != 0;
        let one = base.wrapping_add(u32::from(*offset1) << 8 | u32::from(*offset0));
        let d = |k: usize| -> Result<u32, String> {
            data.get(k).map_or(Ok(0), |o| self.read(o))
        };
        let (step, two) = if name.contains("2st64") { (256, true) } else if name.contains("2_") { (4, true) } else { (0, false) };
        let a0 = base.wrapping_add(u32::from(*offset0) * step);
        let a1 = base.wrapping_add(u32::from(*offset1) * step);
        let out = |this: &mut Self, k: u8, v: u32| -> Result<(), String> {
            match dst {
                Some(Operand::Vector { reg, .. }) => {
                    this.write32(&Operand::Vector { reg: reg + k, dwords: 1 }, v)
                }
                _ => Err("ref: no ds destination".into()),
            }
        };
        if !live {
            return Ok(true);
        }
        match name {
            "ds_write_b32" => {
                let v = d(0)?;
                self.lds_put(one, 4, v);
            }
            "ds_write_b16" => {
                let v = d(0)?;
                self.lds_put(one, 2, v);
            }
            "ds_write_b8" => {
                let v = d(0)?;
                self.lds_put(one, 1, v);
            }
            "ds_write2_b32" | "ds_write2st64_b32" if two => {
                let (x, y) = (d(0)?, d(1)?);
                self.lds_put(a0, 4, x);
                self.lds_put(a1, 4, y);
            }
            "ds_read_b32" => out(self, 0, self.lds_word(one))?,
            "ds_read_u16" => out(self, 0, self.lds_word(one) & 0xffff)?,
            "ds_read_i16" => out(self, 0, self.lds_word(one) as u16 as i16 as i32 as u32)?,
            "ds_read_u8" => out(self, 0, self.lds_word(one) & 0xff)?,
            "ds_read_i8" => out(self, 0, self.lds_word(one) as u8 as i8 as i32 as u32)?,
            "ds_read2_b32" | "ds_read2st64_b32" if two => {
                let (x, y) = (self.lds_word(a0), self.lds_word(a1));
                out(self, 0, x)?;
                out(self, 1, y)?;
            }
            _ => {
                let Some(rest) = name.strip_prefix("ds_") else { return Ok(false) };
                let (rtn, rest) = match rest.split_once("_rtn_") {
                    Some((op, ty)) => (true, format!("{op}_{ty}")),
                    None => (false, rest.to_owned()),
                };
                let old = self.lds_word(one);
                let v = d(0)?;
                let new = match rest.as_str() {
                    "add_u32" => old.wrapping_add(v),
                    "sub_u32" => old.wrapping_sub(v),
                    "min_u32" => old.min(v),
                    "max_u32" => old.max(v),
                    "min_i32" => (old as i32).min(v as i32) as u32,
                    "max_i32" => (old as i32).max(v as i32) as u32,
                    "and_b32" => old & v,
                    "or_b32" => old | v,
                    "xor_b32" => old ^ v,
                    "wrxchg_b32" => v,
                    _ => return Err(format!("ref: {name}")),
                };
                self.lds_put(one, 4, new);
                if rtn {
                    out(self, 0, old)?;
                }
            }
        }
        Ok(true)
    }
}
