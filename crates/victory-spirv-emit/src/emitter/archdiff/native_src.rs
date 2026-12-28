//! Source operands, modifiers and SDWA/omod helpers of the reference side (`native.rs`).

use victory_isa_ref::{Source, WAVE_LANES};
use victory_shader::gfx10::{Operand, Valu};

use super::native::Native;

impl Native<'_> {
    /// [`Self::read`] for a 16-bit operand: an inline float constant is the half's own pattern in the
    /// low half (`1.0` is `0x3c00`), not the single's.
    pub(super) fn read16(&self, op: &Operand) -> Result<u32, String> {
        Ok(match *op {
            Operand::Const(240) => 0x3800,
            Operand::Const(241) => 0xb800,
            Operand::Const(242) => 0x3c00,
            Operand::Const(243) => 0xbc00,
            Operand::Const(244) => 0x4000,
            Operand::Const(245) => 0xc000,
            Operand::Const(246) => 0x4400,
            Operand::Const(247) => 0xc400,
            Operand::Const(248) => 0x3118,
            _ => self.read(op)?,
        })
    }

    /// One source operand as the oracle's [`Source`].
    pub(super) fn source(&self, op: &Operand, wide: bool) -> Result<Source, String> {
        if wide {
            if let Operand::Vector { reg, dwords: 2 } = *op {
                if self.full {
                    return Ok(Source::pair_of(&self.wave.vgpr[reg as usize], &self.wave.vgpr[reg as usize + 1]));
                }
                let (mut lo, mut hi) = ([0; WAVE_LANES], [0; WAVE_LANES]);
                lo[self.lane] = self.wave.vgpr[reg as usize][self.lane];
                hi[self.lane] = self.wave.vgpr[reg as usize + 1][self.lane];
                return Ok(Source::pair_of(&lo, &hi));
            }
            return Ok(Source::pair(self.read64(op)?));
        }
        if let (true, Operand::Vector { reg, .. }) = (self.full, op) {
            let mut s = Source::of(0);
            s.lanes = self.wave.vgpr[*reg as usize];
            s.scalar = s.lanes[self.lane];
            return Ok(s);
        }
        if let Operand::Vector { .. } = op {
            let mut s = Source::of(0);
            s.lanes[self.lane] = self.read(op)?;
            s.scalar = s.lanes[self.lane];
            return Ok(s);
        }
        Ok(Source::of(self.read(op)?))
    }

    /// VOP3 `neg`/`abs` on a 32-bit float source (and on `v_cndmask_b32`, whose
    /// sources the modifiers flip as floats too); anything else is refused.
    pub(super) fn modify(&self, mut s: Source, v: &Valu, k: usize, name: &str) -> Result<Source, String> {
        let (neg, abs) = (v.neg >> k & 1 != 0, v.abs >> k & 1 != 0);
        if !neg && !abs {
            return Ok(s);
        }
        if !name.ends_with("_f32") && !name.contains("_f32_") && name != "v_cndmask_b32" {
            return Err(format!("ref: neg/abs on {name}"));
        }
        let xf = |w: u32| { let w = if abs { w & 0x7fff_ffff } else { w }; if neg { w ^ 0x8000_0000 } else { w } };
        #[allow(clippy::redundant_closure_call)] { s.scalar = xf(s.scalar); }
        s.lanes = s.lanes.map(xf);
        Ok(s)
    }
}

/// Whether source `k` of `name` is read as 64 bits: a register pair, or a
/// constant feeding the 64-bit operand of a `_b64`/`_i64`/`_u64` op (a shift
/// count or bit-field operand stays 32-bit).
pub(super) fn is_wide(op: &Operand, name: &str, k: usize) -> bool {
    match op {
        Operand::Scalar { dwords: 2, .. } | Operand::Vector { dwords: 2, .. } => true,
        Operand::Const(_) | Operand::Literal(_) => {
            let sixty_four = name.ends_with("_b64") || name.ends_with("_i64") || name.ends_with("_u64");
            let count = k == 1 && (name.contains("lsh") || name.contains("ash") || name.contains("bfe"));
            sixty_four && !count
        }
        _ => false,
    }
}

/// An SDWA source select: byte 0-3, word 4-5 (low, high) or the dword, with
/// the selected field zero- or sign-extended.
pub(super) fn sdwa_pick(w: u32, sel: u8, sext: bool) -> u32 {
    let (shift, bits) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 => (0, 16),
        5 => (16, 16),
        _ => return w,
    };
    let field = (w >> shift) & ((1u32 << bits) - 1);
    if sext { (((field << (32 - bits)) as i32) >> (32 - bits)) as u32 } else { field }
}

/// An SDWA destination: the result lands in the selected field; the rest
/// pads with zeros (0), the sign (1) or keeps `old` (2).
pub(super) fn sdwa_put(r: u32, old: u32, sel: u8, unused: u8) -> u32 {
    let (shift, bits) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 => (0, 16),
        5 => (16, 16),
        _ => return r,
    };
    let mask = ((1u32 << bits) - 1) << shift;
    let field = (r << shift) & mask;
    match unused {
        1 => {
            let signed = ((((r << (32 - bits)) as i32) >> (32 - bits)) as u32) & !mask;
            signed | field
        }
        2 => (old & !mask) | field,
        _ => field,
    }
}

/// The VOP3 output modifier on a 32-bit float result: x2, x4 or /2.
pub(super) fn omod(name: &str, mode: u8, bits: u32) -> u32 {
    if mode == 0 || !name.contains("f32") {
        return bits;
    }
    let f = f32::from_bits(bits);
    (match mode {
        1 => f * 2.0,
        2 => f * 4.0,
        _ => f * 0.5,
    })
    .to_bits()
}
