//! The reference's whole-wave mode (`Native::full`): every lane of EXEC runs,
//! and the cross-lane instructions read the wave's other lanes as the console
//! does -- DPP, `ds_swizzle`/`ds_[b]permute`, `v_writelane`, the mesh
//! allocation message. The one-lane model stays the default (`run`).

use victory_isa_ref::lane::swizzle;
use victory_isa_ref::WAVE_LANES;
use victory_shader::gfx10::{Fields, Operand};

use super::native::{Key, Native};

/// `s_sendmsg` id of NGG's output allocation (`m0 = vertices | primitives << 12`).
const GS_ALLOC_REQ: u16 = 9;

impl Native<'_> {
    /// The lanes `f` runs at: the one lane, or every lane of EXEC.
    pub(super) fn per_lane(&mut self, mut f: impl FnMut(&mut Self) -> Result<(), String>) -> Result<(), String> {
        if !self.full {
            return f(self);
        }
        let lane = self.lane;
        let exec = self.wave.exec;
        for l in (0..WAVE_LANES).filter(|l| exec >> l & 1 != 0) {
            self.lane = l;
            let r = f(self);
            if r.is_err() {
                self.lane = lane;
                return r;
            }
        }
        self.lane = lane;
        Ok(())
    }

    pub(super) fn opaque_any(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        if !self.full {
            return self.opaque(name, f);
        }
        if !super::native_typed::OPAQUE.contains(&name) {
            return Ok(false);
        }
        self.per_lane(|n| n.opaque(name, f).map(|_| ()))?;
        Ok(true)
    }

    /// Memory and LDS: scalar loads once, vector accesses per lane.
    pub(super) fn memory_any(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        if !self.full || matches!(f, Fields::Smem { .. }) {
            return Ok(self.memory(name, f)? || self.lds(name, f)?);
        }
        if !matches!(f, Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Image { .. } | Fields::Ds { .. }) {
            return Ok(false);
        }
        // `ARCHDIFF_LANE_MAJOR=1`: every dword of a lane before the next lane (the old order). It is
        // also the translation's under `VICTORY_VIEW_DIRECT`, whose bounded store is one vector
        // `OpStore` per invocation (`view_direct::view_store`), not one per dword.
        let lane_major = std::env::var_os("ARCHDIFF_LANE_MAJOR").is_some() || crate::emitter::view_direct::enabled();
        if let Some(split) = dword_stores(name, f).filter(|_| !lane_major) {
            // Lanes whose elements overlap store in an order the ISA leaves open; the translation
            // stores dword by dword over the wave (one `OpStore` per dword, invocations in step),
            // so the reference does too and a fake stride shorter than the element (4 bytes) does
            // not show up as a difference.
            for f in &split {
                self.per_lane(|n| n.memory(dword_name(name), f).map(|_| ()))?;
            }
            return Ok(true);
        }
        let mut known = true;
        self.per_lane(|n| {
            known = n.memory(name, f)? || n.lds(name, f)?;
            if known { Ok(()) } else { Err(format!("ref: {name}")) }
        })?;
        Ok(known)
    }

    /// SCC written by a scalar op: its writer, and its taint and mask marks as the destination's.
    /// A mask op's SCC ("any lane of the new mask": `s_and_saveexec_b64`, `s_andn2_b64 vcc, exec,
    /// s[18:19]`) is a wave-wide fact the translation never stores as a register: the
    /// structurizer turns it into a per-lane condition at its branch (`scalar_scc.rs`), so it is
    /// not compared (it showed as `reg:s_andn2_b64 Scc` in MST_DS_PNTri 305664b5a4106465).
    pub(super) fn scc_written(&mut self) {
        self.set_writer(Key::Scc);
        self.taint_key(Key::Scc);
    }

    /// Whether `op` reads a lane mask (VCC, EXEC or an SGPR pair holding one).
    pub(super) fn is_mask(&self, op: &Operand) -> bool {
        match *op {
            Operand::Scalar { code: 106 | 107 | 126 | 127, .. } => true,
            Operand::Scalar { code, dwords } if code <= 105 || (108..=123).contains(&code) => {
                (0..dwords.max(1)).any(|k| self.mask_keys.contains(&Key::S(code + k)))
            }
            _ => false,
        }
    }

    /// Whether a 32-bit scalar op makes a lane mask of the masks it reads, as its `_b64` form does in a wave64 program:
    /// wave32, a copy, bitwise op or select (`s_cselect_b32 s15, exec_lo, 0`), and no constant but "no lane" and "every lane"
    /// (with another one the result is a number, which is compared).
    pub(super) fn mask_word_op(&self, name: &str, srcs: &[Operand]) -> bool {
        let op = name.strip_prefix("s_").and_then(|n| n.strip_suffix("_b32"));
        !self.wave64
            && matches!(op, Some("mov" | "cselect" | "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor" | "not"))
            && srcs.iter().all(|s| !matches!(*s, Operand::Const(c) if !matches!(c, 128 | 193)) && !matches!(s, Operand::Literal(_)))
    }

    /// `s_sendmsg`: the allocation request's `m0`.
    pub(super) fn message(&mut self, f: &Fields) {
        if let Fields::Sopp { imm } = f
            && imm & 0xf == GS_ALLOC_REQ
        {
            self.sent = Some(self.wave.sgpr[124]);
        }
    }

    /// Cross-lane instructions no per-lane rule covers.
    pub(super) fn wave_op(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        if !self.full {
            return self.one_lane_cross(name, f);
        }
        match (name, f) {
            ("v_writelane_b32", Fields::Valu(v)) => {
                // Writes one lane, whatever EXEC says.
                let (Some(d @ Operand::Vector { .. }), [src, sel, ..]) = (v.dst, v.src.as_slice()) else {
                    return Err("ref: operands of v_writelane_b32".into());
                };
                (self.tainting, self.masking) = (self.tainted(src), self.is_mask(src));
                let (value, lane) = (self.read(src)?, self.read(sel)? as usize & 63);
                let Operand::Vector { reg, .. } = d else { unreachable!() };
                self.wave.vgpr[reg as usize][lane] = value;
                self.set_writer(Key::V(reg));
                // The other lanes hold other spilled words: this one's marks are its own.
                self.taint_key(Key::Lane(reg, lane as u8));
                self.masking = false;
                Ok(true)
            }
            ("v_readlane_b32", Fields::Valu(v)) => {
                let (Some(d), [src @ Operand::Vector { reg, .. }, sel, ..]) = (v.dst, v.src.as_slice()) else {
                    return Ok(false);
                };
                let lane = self.read(sel)? as usize & if self.wave64 { 63 } else { 31 };
                let slot = Key::Lane(*reg, lane as u8);
                let keep = std::mem::replace(&mut self.lane, lane);
                (self.tainting, self.masking) = (self.tainted(src), self.mask_keys.contains(&slot));
                self.lane = keep;
                self.write32(&d, self.wave.vgpr[*reg as usize][lane])?;
                self.masking = false;
                Ok(true)
            }
            ("ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32", Fields::Ds { dst, addr, data, offset0, offset1, .. }) => {
                let (Some(d @ Operand::Vector { .. }), Some(Operand::Vector { reg: a, .. })) = (dst, addr) else {
                    return Err(format!("ref: operands of {name}"));
                };
                let src = match (name, data.first()) {
                    ("ds_swizzle_b32", _) => self.wave.vgpr[*a as usize],
                    (_, Some(Operand::Vector { reg, .. })) => self.wave.vgpr[*reg as usize],
                    _ => return Err(format!("ref: operands of {name}")),
                };
                self.tainting = data.iter().any(|o| self.tainted(o)) || (name == "ds_swizzle_b32" && self.tainted(&addr.expect("checked")));
                let exec = self.wave.exec;
                let offset = u32::from(*offset1) << 8 | u32::from(*offset0);
                let mut result = self.wave.vgpr[match d { Operand::Vector { reg, .. } => *reg as usize, _ => 0 }];
                match name {
                    "ds_swizzle_b32" => {
                        for l in (0..WAVE_LANES).filter(|l| exec >> l & 1 != 0) {
                            let from = swizzle(offset as u16, l);
                            result[l] = if exec >> from & 1 != 0 { src[from] } else { 0 };
                        }
                    }
                    "ds_bpermute_b32" => {
                        for l in (0..WAVE_LANES).filter(|l| exec >> l & 1 != 0) {
                            // GFX10 wave64 permutes within each half of 32 lanes (ACO emulates a
                            // whole-wave bpermute for that reason); the emitter does the same.
                            let from = l & 32 | (self.wave.vgpr[*a as usize][l].wrapping_add(offset) >> 2) as usize & 31;
                            result[l] = if exec >> from & 1 != 0 { src[from] } else { 0 };
                        }
                    }
                    _ => {
                        // Push: lane l's data lands at lane `addr[l] / 4`; unwritten active lanes read 0.
                        let mut pushed = [0u32; WAVE_LANES];
                        for l in (0..WAVE_LANES).filter(|l| exec >> l & 1 != 0) {
                            let to = l & 32 | (self.wave.vgpr[*a as usize][l].wrapping_add(offset) >> 2) as usize & 31;
                            pushed[to] = src[l];
                        }
                        for l in (0..WAVE_LANES).filter(|l| exec >> l & 1 != 0) {
                            result[l] = pushed[l];
                        }
                    }
                }
                let keep = self.lane;
                for l in (0..WAVE_LANES).filter(|l| exec >> l & 1 != 0) {
                    self.lane = l;
                    self.write32(&d, result[l])?;
                }
                self.lane = keep;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

impl Native<'_> {
    /// Bit counts the reference has no op for: `s_bcnt1_i32_b32/b64` (SCC = result != 0)
    /// and `v_bcnt_u32_b32` (`popcount(src0) + src1`, per lane): the popcount of a lane
    /// mask is the split's own question, so it is computed, not tainted.
    pub(super) fn counts(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        match (name, f) {
            ("s_bcnt1_i32_b32" | "s_bcnt1_i32_b64", Fields::Sop { dst: Some(d), src, .. }) if src.len() == 1 => {
                let v = if name.ends_with("b64") { self.read64(&src[0])? } else { u64::from(self.read(&src[0])?) };
                let n = v.count_ones();
                self.write32(d, n)?;
                self.wave.scc = n != 0;
                self.set_writer(Key::Scc);
                Ok(true)
            }
            ("v_bcnt_u32_b32", Fields::Valu(v)) => {
                let Some(d) = v.dst else { return Err("ref: v_bcnt_u32_b32 destination".into()) };
                let (a, b) = (v.src[0], v.src[1]);
                self.per_lane(|n| {
                    let r = n.read(&a)?.count_ones().wrapping_add(n.read(&b)?);
                    n.write32(&d, r)
                })?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// A multi-dword `buffer_store_dwordxN` / `global_store_dwordxN` as N one-dword stores, dword
/// `k` at `offset + 4k` from `data + k`; `None` for anything else.
fn dword_stores(name: &str, f: &Fields) -> Option<Vec<Fields>> {
    let n: u8 = match name.strip_prefix("buffer_store_dwordx").or(name.strip_prefix("global_store_dwordx"))? {
        "2" => 2,
        "3" => 3,
        "4" => 4,
        _ => return None,
    };
    let one = |reg: u8| Some(Operand::Vector { reg, dwords: 1 });
    let split = |k: u8| {
        let mut g = f.clone();
        match &mut g {
            Fields::Buffer { data: data @ Some(Operand::Vector { .. }), offset, format: None, lds: false, tfe: false, .. } => {
                let Some(Operand::Vector { reg, .. }) = *data else { return None };
                (*data, *offset) = (one(reg + k), *offset + 4 * u16::from(k));
            }
            Fields::Flat { data: data @ Some(Operand::Vector { .. }), offset, lds: false, .. } => {
                let Some(Operand::Vector { reg, .. }) = *data else { return None };
                (*data, *offset) = (one(reg + k), *offset + 4 * i16::from(k));
            }
            _ => return None,
        }
        Some(g)
    };
    (0..n).map(split).collect()
}

/// The one-dword mnemonic of a split store.
fn dword_name(name: &str) -> &'static str {
    if name.starts_with("global_") { "global_store_dword" } else { "buffer_store_dword" }
}
