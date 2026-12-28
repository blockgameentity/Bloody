//! The reference's DPP sources, VOP3P half selection and the VOP3 output
//! modifiers, from the manual (`victory_isa_ref::lane::dpp16_read`/`dpp8_read`
//! hold the lane rules).

use victory_isa_ref::lane::{DppRead, dpp8_read, dpp16_read, swizzle};
use victory_isa_ref::{Source, WAVE_LANES};
use victory_shader::gfx10::{Dpp, Fields, Operand, Valu};

use super::native::Native;

impl Native<'_> {
    /// Source 0 as a DPP control reads it, and the lanes the result may be written to.
    ///
    /// Whole-wave runs answer every lane. The one-lane model answers its lane only, and only
    /// where the manual makes the answer independent of the lanes it does not run: the lane
    /// reads itself, or an invalid source (out of its row, or disabled without `fi`) gives zero
    /// or no write. A source that is another lane's live register (EXEC on, or `fi`) is
    /// refused: the one-lane model does not hold it.
    pub(super) fn dpp_source(&self, s: &Source, dpp: Dpp) -> Result<(Source, u64), String> {
        let mut out = *s;
        let mut writes = 0u64;
        let exec = self.wave.exec;
        let lanes: Vec<usize> = if self.full { (0..WAVE_LANES).collect() } else { vec![self.lane] };
        for lane in lanes {
            let read = match dpp {
                Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi } => {
                    dpp16_read(ctrl, lane, exec, row_mask, bank_mask, bound_ctrl, fi)
                        .ok_or_else(|| format!("ref: dpp control {ctrl:#x} is not RDNA2's"))?
                }
                Dpp::Lanes { sel, fi } => dpp8_read(sel, lane, exec, fi),
            };
            let (low, high) = match read {
                DppRead::Keep => continue,
                DppRead::Zero => (0, 0),
                DppRead::Lane(from) if !self.full && from != self.lane => {
                    return Err(format!("ref: dpp reads lane {from} the one-lane model does not run"));
                }
                DppRead::Lane(from) => (s.lanes[from], s.high[from]),
            };
            out.lanes[lane] = low;
            out.high[lane] = high;
            writes |= 1 << lane;
        }
        if !self.full {
            out.scalar = out.lanes[self.lane];
        }
        Ok((out, writes))
    }

    /// A VOP3P (`v_pk_*`) instruction's sources with their halves chosen: source `k`'s low
    /// lane reads the half `op_sel[k]` names and its high lane the half `op_sel_hi[k]` names,
    /// each negated by `neg[k]` / `neg_hi[k]` (a sign flip of the half, f16 forms only). The
    /// words handed on hold `(high << 16) | low`, so the oracle reads them with `op_sel = 0`,
    /// `op_sel_hi = 0b111`. (The reference ran every `v_pk_*` with both selectors zero: the
    /// high lane read the *low* half of every source.)
    pub(super) fn packed_halves(&self, sources: &mut [Source], v: &Valu, name: &str) -> Result<(), String> {
        let float = name.ends_with("_f16");
        if (v.neg | v.neg_hi) != 0 && !float {
            return Err(format!("ref: neg on integer {name}"));
        }
        if v.clamp && !float {
            return Err(format!("ref: clamp (saturation) on {name}"));
        }
        for (k, s) in sources.iter_mut().enumerate() {
            let bit = |m: u8| m >> k & 1 != 0;
            let pick = |w: u32, upper: bool, neg: bool| -> u32 {
                let h = if upper { w >> 16 } else { w & 0xffff };
                if neg { h ^ 0x8000 } else { h }
            };
            let opsel = |w: u32| pick(w, bit(v.opsel_hi), bit(v.neg_hi)) << 16 | pick(w, bit(v.opsel), bit(v.neg));
            #[allow(clippy::redundant_closure_call)] { s.scalar = opsel(s.scalar); }
            s.lanes = s.lanes.map(opsel);
        }
        Ok(())
    }
}

impl Native<'_> {
    /// The lane a cross-lane read of the one-lane model takes its word from: the lane itself
    /// (its own register), or a disabled lane, which `ds_swizzle`/`ds_bpermute` read as zero.
    /// Another enabled lane's register is one the model never computed: refused.
    fn one_lane_read(&self, from: usize, own: u32, what: &str) -> Result<u32, String> {
        if from == self.lane {
            Ok(own)
        } else if self.wave.exec >> from & 1 == 0 {
            Ok(0)
        } else {
            Err(format!("ref: {what} reads lane {from} the one-lane model does not run"))
        }
    }

    /// The cross-lane instructions in the one-lane model, where the manual's answer for the
    /// modelled lane does not depend on a lane it does not run: `v_writelane_b32` (writes one
    /// lane, whatever EXEC says: this one or none of the modelled state), `v_readlane_b32` of
    /// its own lane, `ds_swizzle_b32`/`ds_bpermute_b32` (a disabled source reads zero) and
    /// `ds_permute_b32` (a lane nobody pushes to reads zero). `Ok(false)`: not one of them.
    pub(super) fn one_lane_cross(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        let width = if self.wave64 { 63 } else { 31 };
        match (name, f) {
            ("v_writelane_b32" | "v_readlane_b32", Fields::Valu(v)) => {
                let (Some(d), [src, sel, ..]) = (v.dst, v.src.as_slice()) else {
                    return Err(format!("ref: operands of {name}"));
                };
                let lane = self.read(sel)? as usize & width;
                self.tainting = self.tainted(src);
                if name == "v_writelane_b32" {
                    if lane == self.lane {
                        let value = self.read(src)?;
                        self.write32(&d, value)?;
                    }
                } else if lane == self.lane {
                    let value = self.read(src)?;
                    self.write32(&d, value)?;
                } else {
                    return Err(format!("ref: v_readlane_b32 reads lane {lane} the one-lane model does not run"));
                }
                Ok(true)
            }
            ("ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32", Fields::Ds { dst, addr, data, offset0, offset1, .. }) => {
                let (Some(d @ Operand::Vector { .. }), Some(a @ Operand::Vector { .. })) = (dst, addr) else {
                    return Err(format!("ref: operands of {name}"));
                };
                if self.wave.exec >> self.lane & 1 == 0 {
                    return Ok(true);
                }
                let offset = u32::from(*offset1) << 8 | u32::from(*offset0);
                let src = if name == "ds_swizzle_b32" { *a } else { *data.first().ok_or_else(|| format!("ref: operands of {name}"))? };
                self.tainting = self.tainted(&src) || (name == "ds_swizzle_b32" && self.tainted(a));
                let own = self.read(&src)?;
                // Both permutes stay in the lane's half of 32 (as the whole-wave rule in `native_wave.rs`).
                let at = (self.lane & 32) | (self.read(a)?.wrapping_add(offset) >> 2) as usize & 31;
                let value = match name {
                    "ds_swizzle_b32" => self.one_lane_read(swizzle(offset as u16, self.lane), own, name)?,
                    "ds_bpermute_b32" => self.one_lane_read(at, own, name)?,
                    _ => {
                        if self.wave.exec & self.mask_all() != 1 << self.lane {
                            return Err("ref: ds_permute_b32 with lanes the one-lane model does not run".into());
                        }
                        if at == self.lane { own } else { 0 }
                    }
                };
                self.write32(d, value)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// Whether a VOP3 `clamp` on `name` is the float clamp to `[0, 1]` the oracle applies.
/// On an integer op the bit saturates instead, which the oracle has no rule for.
pub(super) fn float_clamp(name: &str) -> bool {
    name.contains("_f32") || name.contains("_f16") || name.contains("_f64")
}

/// The VOP3 output stage of a float result: `omod` (x2, x4, /2), then `clamp` (the manual
/// applies the output modifier first). `clamp` here is the bit the oracle was *not* given.
pub(super) fn finish(name: &str, omod: u8, clamp: bool, bits: u32) -> u32 {
    let r = super::native_src::omod(name, omod, bits);
    if clamp { victory_isa_ref::float::clamp_01(f32::from_bits(r)).to_bits() } else { r }
}
