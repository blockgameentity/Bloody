//! The reference's EXEC-writing scalar rules and SOPK moves (`native.rs`):
//! `s_*_saveexec_*`, `s_*_wrexec_*`, `s_movk_i32`, and `v_ffbl_b32`.

use victory_shader::gfx10::{Fields, Operand, Valu};

use super::native::{CODE_BASE, Key, Native};

impl Native<'_> {
    /// Rules `run_one` has no op for: SOPK moves, the `saveexec` and `wrexec` families and
    /// `v_ffbl_b32` (the lowest set bit's index, -1 for none).
    pub(super) fn special(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        if let Fields::Valu(v) = f {
            // The 16-bit float ALU (`native_half.rs`); the conversions among them that used to be
            // opaque are reached through `opaque` first, which falls back to a tainted zero.
            if super::native_half::HALF.contains(&name) {
                self.half_instruction(name, v)?;
                return Ok(true);
            }
            if self.half_cmp(name, v)? || self.movrel(name, v)? {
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
        if matches!(name, "s_cmp_eq_u64" | "s_cmp_lg_u64") {
            // SOPC 64-bit equality: SCC only.
            let [a, b] = src.as_slice() else { return Ok(false) };
            let tainted = self.tainted(a) || self.tainted(b);
            let eq = self.read64(a)? == self.read64(b)?;
            self.wave.scc = eq == (name == "s_cmp_eq_u64");
            if tainted {
                self.taint.insert(Key::Scc);
            } else {
                self.taint.remove(&Key::Scc);
            }
            self.set_writer(Key::Scc);
            return Ok(true);
        }
        if matches!(name, "s_flbit_i32_b32" | "s_flbit_i32") {
            // The first bit from the MSB that is set (`_b32`) or differs from the sign (`_i32`),
            // counted from bit 31; -1 when there is none. SCC is not written.
            let (Some(d), [s]) = (dst, src.as_slice()) else { return Ok(false) };
            self.tainting = self.tainted(s);
            let x = self.read(s)?;
            let x = if name == "s_flbit_i32" && x >> 31 != 0 { !x } else { x };
            self.write32(d, if x == 0 { u32::MAX } else { x.leading_zeros() })?;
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
        self.scc_written();
        Ok(true)
    }

    /// `v_movrels_b32` (`D = V[src0 + M0]`), `v_movreld_b32` (`V[D + M0] = src0`) and
    /// `v_movrelsd_b32` (`V[D + M0] = V[src0 + M0]`): register indexing by M0, a register count.
    /// An index past v255 or a tainted M0 is refused.
    pub(super) fn movrel(&mut self, name: &str, v: &Valu) -> Result<bool, String> {
        let (src_rel, dst_rel) = match name {
            "v_movrels_b32" => (true, false),
            "v_movreld_b32" => (false, true),
            "v_movrelsd_b32" => (true, true),
            _ => return Ok(false),
        };
        if v.dpp.is_some() || v.sdwa.is_some() || v.clamp || v.omod != 0 || v.neg != 0 || v.abs != 0 {
            return Err(format!("ref: modifier on {name}"));
        }
        let m0 = Operand::Scalar { code: 124, dwords: 1 };
        if self.tainted(&m0) {
            return Err(format!("ref: {name} with a tainted M0"));
        }
        let m = self.read(&m0)?;
        let shift = |op: Operand, rel: bool| -> Result<Operand, String> {
            match op {
                Operand::Vector { reg, .. } if rel => {
                    // A 32-bit sum: the BC compressors index `v18 + (i - 1)` with M0 = -1 for v17.
                    let r = u32::from(reg).wrapping_add(m);
                    u8::try_from(r).map(|reg| Operand::Vector { reg, dwords: 1 }).map_err(|_| format!("ref: {name} index v{r}"))
                }
                _ if rel => Err(format!("ref: operands of {name}")),
                other => Ok(other),
            }
        };
        let (Some(d), Some(s)) = (v.dst, v.src.first().copied()) else { return Err(format!("ref: operands of {name}")) };
        let (d, s) = (shift(d, dst_rel)?, shift(s, src_rel)?);
        self.per_lane(|n| {
            n.tainting = n.tainted(&s);
            if n.wave.exec >> n.lane & 1 != 0 {
                let x = n.read(&s)?;
                n.write32(&d, x)?;
            }
            Ok(())
        })?;
        Ok(true)
    }

    /// `s_getpc_b64` (the next instruction's address, the code at `CODE_BASE`), `s_setpc_b64`
    /// and `s_swappc_b64` (the next address into the destination, then the jump): the byte offset
    /// to continue at, `None` for no jump. A target outside the program or tainted is refused.
    pub(super) fn pc_op(&mut self, name: &str, f: &Fields, next: usize) -> Result<Option<usize>, String> {
        let Fields::Sop { dst, src, .. } = f else { return Err(format!("ref: {name} form")) };
        if name == "s_getpc_b64" {
            let Some(d) = dst else { return Err("ref: s_getpc_b64 form".into()) };
            self.write64(d, CODE_BASE + next as u64)?;
            return Ok(None);
        }
        let Some(s) = src.first() else { return Err(format!("ref: {name} form")) };
        if self.tainted(s) {
            return Err(format!("ref: {name} to a tainted address"));
        }
        let to = self.read64(s)?;
        if name == "s_swappc_b64" {
            let Some(d) = dst else { return Err(format!("ref: {name} form")) };
            self.write64(d, CODE_BASE + next as u64)?;
        }
        let off = to.checked_sub(CODE_BASE).filter(|o| o % 4 == 0 && *o < 1 << 24);
        off.map(|o| Some(o as usize)).ok_or_else(|| format!("ref: {name} to {to:#x}, outside the program"))
    }
}
