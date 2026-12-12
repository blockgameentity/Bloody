//! `buffer_atomic_*` (dword forms) of the reference: one lane's read-modify-write
//! of the descriptor's memory. Lanes and waves step in workgroup order (as the
//! LDS atomics do), so a returned old value is the one the order produces.

use victory_shader::gfx10::{Fields, NULL, Operand};

use super::native::Native;

/// The memory after `op` combined `old` with `v` (`c` is cmpswap's compare value).
pub fn atomic_new(op: &str, old: u32, v: u32, c: u32) -> Option<u32> {
    Some(match op {
        "swap" => v,
        "cmpswap" => if old == c { v } else { old },
        "add" => old.wrapping_add(v),
        "sub" => old.wrapping_sub(v),
        "smin" => (old as i32).min(v as i32) as u32,
        "umin" => old.min(v),
        "smax" => (old as i32).max(v as i32) as u32,
        "umax" => old.max(v),
        "and" => old & v,
        "or" => old | v,
        "xor" => old ^ v,
        "inc" => if old >= v { 0 } else { old + 1 },
        "dec" => if old == 0 || old > v { v } else { old - 1 },
        _ => return None,
    })
}

impl Native<'_> {
    pub(super) fn buffer_atomic(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        let Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds, tfe, cache } = f else {
            return Ok(false);
        };
        let op = &name["buffer_atomic_".len()..];
        if format.is_some() || *lds || *tfe || atomic_new(op, 0, 0, 0).is_none() {
            return Err(format!("ref: {name}"));
        }
        let (Some(Operand::Vector { reg: d, .. }), Operand::Scalar { code: r, .. }) = (data, rsrc) else {
            return Err(format!("ref: operands of {name}"));
        };
        let w = |k: u8| self.wave.sgpr[(*r + k) as usize];
        let base = u64::from(w(0)) | u64::from(w(1) & 0xffff) << 32;
        let stride = u64::from(w(1) >> 16 & 0x3fff);
        let vaddr = match addr {
            Operand::Vector { reg, .. } => *reg,
            _ => 0,
        };
        let lane = self.lane;
        let vg = |this: &Self, k: u8| u64::from(this.wave.vgpr[(vaddr + k) as usize][lane]);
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
        let in_range = super::native_mem::range_mask([w(0), w(1), w(2), w(3)], index, voff + u64::from(*offset), lane, 1, 0, true) != 0;
        // The translation indexes dwords from the base (`offset >> 2`); an unaligned atomic is undefined on the console.
        let at = super::native_mem::buffer_at(base, (index * stride + voff + u64::from(*offset) + soff) & !3);
        self.tainting = self.mem.in_window(at);
        if self.wave.exec >> lane & 1 == 0 {
            return Ok(true);
        }
        let reg = |k: u8| Operand::Vector { reg: d + k, dwords: 1 };
        let v = self.read(&reg(0))?;
        let c = if op == "cmpswap" { self.read(&reg(1))? } else { 0 };
        let old = if in_range { self.mem.read(at, 4) as u32 } else { 0 };
        if in_range {
            let new = atomic_new(op, old, v, c).unwrap_or(old);
            self.mem.write(at, 4, u64::from(new));
        }
        if cache.glc {
            self.write32(&reg(0), old)?;
        }
        Ok(true)
    }
}
