//! Reading an operand: a source's dword, its float, its modifiers, and the
//! register it names.
//!
//! Every instruction arm asks the same questions of an operand — where its
//! value is, whether the instruction negates or absolute-values it, which
//! register the result goes to — and none of the answers depends on which
//! instruction is asking. They live here rather than at the end of
//! `vector.rs`, which is at the line cap.

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::trans::Glsl;
use super::Emitter;
use crate::Error;

impl<'a> Emitter<'a> {
    /// Physical subgroup lane for shuffles. Guest lane arithmetic uses console_lane.
    pub(crate) fn lane_index(&mut self, b: &mut Builder) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let Some(variable) = self.interface.subgroup_lane() else {
            return Err(Error::Unsupported {
                offset: 0,
                what: "a lane index with no built-in to read",
            });
        };
        // Loaded where it is used: an id cached from the first use is defined
        // in whichever block that was, and does not dominate a use in another
        // (spirv-val: "ID defined in block X does not dominate its use").
        let id = b.load(u32_, variable);
        // A register variable is `i32`: the built-in is `u32`, so the same
        // bits go in under the register file's type (`spirv-val`:
        // "pointer's type does not match object's type").
        Ok(b.bitcast(self.types.i32_, id))
    }

    /// Each half counts its source dword below the console lane. A mask
    /// carried as lane predicates is materialized by MaskWords first. An
    /// ordinary integer (even a different one per lane) needs no ballot.
    pub(crate) fn mbcnt(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        high: bool,
    ) -> Result<Id, Error> {
        let (u, i) = (self.types.u32_, self.types.i32_);
        let add = self.bits_of(b, inst, v.src[1]);
        if high && !self.ir.wave64 {
            return Ok(add);
        }
        let lane = self.console_lane(b).ok_or(Error::Unsupported {
            offset: inst.machine.offset,
            what: "prefix count without a console lane",
        })?;
        let ones = matches!(v.src[0], Operand::Const(193) | Operand::Literal(u32::MAX))
            || self.entry_prefix(inst, v.src[0], high);
        // Consecutive LO(-1, 0), HI(-1, lo) with an unmodified VGPR link
        // are exactly the guest lane. Keep LO intact for any other readers.
        if high && ones && v.dpp.is_none() && v.sdwa.is_none()
            && let Operand::Vector { reg, .. } = v.src[1]
            && let (block, Some(prev)) = (self.site.0, self.site.1.checked_sub(1))
            && let Some(prev) = self.ir.blocks.get(block).and_then(|b| b.insts.get(prev))
            && prev.name() == "v_mbcnt_lo_u32_b32"
            && let victory_shader::gfx10::Fields::Valu(lo) = &prev.fields
            && lo.dpp.is_none() && lo.sdwa.is_none()
            && (matches!(lo.src[0], Operand::Const(193) | Operand::Literal(u32::MAX))
                || self.entry_prefix(prev, lo.src[0], false))
            && matches!(lo.src[1], Operand::Const(128) | Operand::Literal(0))
            && let Some(link) = prev.write(Reg::V(reg))
            && inst.read(Reg::V(reg)) == Some(link)
        {
            return Ok(b.bitcast(i, lane));
        }
        let word_lane = if self.ir.wave64 {
            let mask = b.constant_u32(31);
            b.bitwise_and(u, lane, mask)
        } else {
            lane
        };
        let part = if ones {
            word_lane
        } else {
            // Shift by 0..31 only. In the upper half, LO counts all 32
            // bits, including bit 31, without an undefined shift by 32.
            let one = b.constant_u32(1);
            let bit = b.shift_left(u, one, word_lane);
            let mut below = b.isub(u, bit, one);
            if self.ir.wave64 && !high {
                let full = b.constant_u32(u32::MAX);
                let lower = b.iequal(self.types.bool_, lane, word_lane);
                below = b.select(u, lower, below, full);
            }
            let word = self.mask_word_of(register_of(v.src[0]))
                .unwrap_or_else(|| self.bits_of(b, inst, v.src[0]));
            let word = b.bitcast(u, word);
            let masked = b.bitwise_and(u, word, below);
            b.bit_count(u, masked)
        };
        let count = if self.ir.wave64 && (high || ones) {
            let lower = b.iequal(self.types.bool_, lane, word_lane);
            if high {
                let zero = b.constant_u32(0);
                b.select(u, lower, zero, part)
            } else {
                let full = b.constant_u32(32);
                b.select(u, lower, part, full)
            }
        } else {
            part
        };
        let count = b.bitcast(i, count);
        if matches!(v.src[1], Operand::Const(128) | Operand::Literal(0)) {
            return Ok(count);
        }
        Ok(b.iadd(i, count, add))
    }

    /// Applies a VOP3 output modifier and clamp to a float result.
    pub(crate) fn output_modifier(
        &mut self,
        b: &mut Builder,
        value: Id,
        v: &Valu,
    ) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let mut out = value;
        // 1: ×2, 2: ×4, 3: ÷2.
        let factor = match v.omod {
            0 => None,
            1 => Some(2.0),
            2 => Some(4.0),
            3 => Some(0.5),
            _ => unreachable!("omod is two bits"),
        };
        if let Some(factor) = factor {
            let scale = b.constant_f32(factor);
            out = b.fmul(f32_, out, scale);
        }
        if v.clamp {
            let zero = b.constant_f32(0.0);
            let one = b.constant_f32(1.0);
            // IEEE minNum/maxNum order maps NaN and -0.0 cleanly to +0.0.
            out = self.glsl(b, f32_, Glsl::NMax, &[out, zero]);
            out = self.glsl(b, f32_, Glsl::NMin, &[out, one]);
        }
        Ok(out)
    }

    /// An operand's `i32` bits, with the VOP3 integer negation if the
    /// instruction negates it.
    pub(crate) fn signed_of(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        operand: Operand,
        v: &Valu,
        at: usize,
    ) -> Id {
        let _ = operand;
        let bits = self.src_bits(b, inst, v, at);
        if v.neg >> at & 1 == 0 {
            return bits;
        }
        // No `OpINegate`: zero minus the value is one instruction and exact
        // for two's complement.
        let zero = b.constant_i32(0);
        b.isub(self.types.i32_, zero, bits)
    }

    /// The dword source `at` contributes, with its SDWA selection applied.
    ///
    /// SDWA narrows each source separately, so the selection only means
    /// anything for the source's own index — which is why this takes one and
    /// [`Self::bits_of`] does not.
    /// `bits` (an `i32` source) with VOP3 `abs`/`neg` of source `at` applied as a float sign
    /// bit: clear it, then flip it. Bit-exact, so it is right for a select (`v_cndmask_b32`)
    /// whose sources are not otherwise read as floats.
    pub(crate) fn sign_modified(&mut self, b: &mut Builder, bits: Id, v: &Valu, at: usize) -> Id {
        let mut bits = bits;
        if v.abs >> at & 1 != 0 {
            let mask = b.constant_i32(0x7fff_ffff);
            bits = b.bitwise_and(self.types.i32_, bits, mask);
        }
        if v.neg >> at & 1 != 0 {
            let sign = b.constant_i32(i32::MIN);
            bits = b.bitwise_xor(self.types.i32_, bits, sign);
        }
        bits
    }

    pub(crate) fn src_bits(&mut self, b: &mut Builder, inst: &Inst, v: &Valu, at: usize) -> Id {
        let raw = self.bits_of(b, inst, v.src[at]);
        if at == 0
            && let Some(read) = self.dpp_read(b, v, raw)
        {
            // Under a lane guard the instruction runs in every lane (`guard.rs`, cross-lane
            // shape); a source lane outside the guard reads 0 unless `fi` (fetch inactive) is set.
            let fi = match v.dpp {
                Some(victory_shader::gfx10::Dpp::Row { fi, .. } | victory_shader::gfx10::Dpp::Lanes { fi, .. }) => fi,
                None => true,
            };
            let Some(on) = self.guards.cross_condition.filter(|_| !fi) else {
                return read;
            };
            let i32_ = self.types.i32_;
            let (one, zero) = (b.constant_i32(1), b.constant_i32(0));
            let word = b.select(i32_, on, one, zero);
            let Some(theirs) = self.dpp_read(b, v, word) else {
                return read;
            };
            let src_on = b.inotequal(self.types.bool_, theirs, zero);
            return b.select(i32_, src_on, read, zero);
        }
        self.sdwa_bits(b, v, at, raw)
    }

    /// `raw` (source 0) permuted as the instruction's DPP control reads it, or `None`
    /// without DPP.
    fn dpp_read(&mut self, b: &mut Builder, v: &Valu, raw: Id) -> Option<Id> {
        v.dpp?;
        // A permutation of a constant shape is its own subgroup operation (`lane_native`).
        {
            let shape = match v.dpp {
                Some(victory_shader::gfx10::Dpp::Row { ctrl, .. }) if super::dpp::known(ctrl) => {
                    super::lane_native::dpp16_table(ctrl)
                }
                Some(victory_shader::gfx10::Dpp::Lanes { sel, .. }) => Some(super::lane_native::dpp8_table(sel)),
                _ => None,
            };
            if let Some(t) = shape
                && let Some(read) = self.lane_native(b, raw, &t)
            {
                return Some(read);
            }
        }
        // DPP permutes source 0 across the lanes of the wave, so every lane's
        // copy is the value the lane it reads from holds.
        let lane = self.lane_index(b).ok()?;
        let index = match v.dpp {
            Some(victory_shader::gfx10::Dpp::Row { ctrl, bound_ctrl, .. }) if super::dpp::known(ctrl) => {
                self.dpp_index(b, ctrl, bound_ctrl, lane)
            }
            Some(victory_shader::gfx10::Dpp::Lanes { sel, .. }) => Some(self.dpp8_index(b, sel, lane)),
            _ => None,
        }?;
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let shuffled = b.group_shuffle(self.types.i32_, group, raw, index);
        if let Some(victory_shader::gfx10::Dpp::Row { ctrl, bound_ctrl: true, .. }) = v.dpp
            && let Some(bounded) = self.dpp_bounded(b, ctrl, lane)
        {
            let zero = b.constant_i32(0);
            return Some(b.select(self.types.i32_, bounded, zero, shuffled));
        }
        Some(shuffled)
    }

    /// Source `at` with its SDWA selection applied, if any.
    fn sdwa_bits(&mut self, b: &mut Builder, v: &Valu, at: usize, raw: Id) -> Id {
        let Some(sdwa) = v.sdwa else {
            return raw;
        };
        if at > 1 || sdwa.src_sel[at] >= 6 {
            return raw;
        }
        let sext = sdwa.sext >> at & 1 != 0;
        let selected = self.sdwa_source(b, raw, sdwa.src_sel[at], sext);
        // A register is an `i32` everywhere (an `OpSelect` wants its objects
        // of exactly its type), and the field's mask leaves a `u32`.
        match b.type_of(selected) {
            Some(ty) if ty != self.types.i32_ => b.bitcast(self.types.i32_, selected),
            _ => selected,
        }
    }

    /// An operand's `i32` bits, with the operand's absolute value if the
    /// instruction takes one.
    pub(crate) fn bits_of(&mut self, b: &mut Builder, inst: &Inst, operand: Operand) -> Id {
        let i32_ = self.types.i32_;
        match operand {
            Operand::Literal(value) => b.constant_i32(value as i32),
            Operand::Const(code) => b.constant_i32(const_value(code)),
            other => {
                let reg = register_of(other);
                let value = inst.read(reg);
                match value.and_then(|v| self.load_i32(b, v)) {
                    Some(id) => id,
                    // A register the instruction reads that the IR did not
                    // record holds nothing: an undefined dword.
                    None => b.undef(i32_),
                }
            }
        }
    }

    /// An operand's `f32`, with its negate and absolute modifiers.
    pub(crate) fn float_of(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        operand: Operand,
        v: Option<&Valu>,
        at: usize,
    ) -> Result<Id, Error> {
        let f32_ = self.types.f32_;
        let bits = match v {
            // A VALU operand carries an SDWA selection, which narrows the
            // source before the float modifiers apply.
            Some(v) => self.src_bits(b, inst, v, at),
            None => self.bits_of(b, inst, operand),
        };
        // `src_bits` reads `v.src[at]`, which is this operand for every
        // caller that passes a `Valu`.
        let mut out = b.bitcast(f32_, bits);
        // An image instruction has no VALU modifiers, so a caller with none
        // passes `None` and every modifier is zero.
        // RDNA2 applies `abs` before `neg` so `abs + neg` produces `-|x|`.
        let negate = v.is_some_and(|m| m.neg >> at & 1 != 0);
        let absolute = v.is_some_and(|m| m.abs >> at & 1 != 0);
        if absolute {
            out = self.glsl(b, f32_, super::trans::Glsl::FAbs, &[out]);
        }
        if negate {
            out = b.fnegate(f32_, out);
        }
        Ok(out)
    }
}

/// The register an operand names.
pub(crate) fn register_of(operand: Operand) -> Reg {
    match operand {
        Operand::Vector { reg, .. } => Reg::V(reg),
        Operand::Scalar { code, .. } => match code {
            106 => Reg::S(victory_shader::ir::VCC),
            107 => Reg::S(victory_shader::ir::VCC + 1),
            // EXEC is the pair `s[126:127]`, and code 127 names its *high*
            // dword. Folding it onto 126 read lanes 0-31 where the program
            // named lanes 32-63, and wrote them there too.
            126 => Reg::S(victory_shader::ir::EXEC),
            127 => Reg::S(victory_shader::ir::EXEC + 1),
            124 => Reg::S(victory_shader::ir::M0),
            code => Reg::S(code),
        },
        other => {
            let _ = other;
            Reg::S(125)
        }
    }
}

/// An inline-constant operand's 32-bit value (integers 0..=64, -1..=-16,
/// and the GFX10 inline float constants 0.5, -0.5, 1.0, -1.0, 2.0, -2.0,
/// 4.0, -4.0, 1/(2*pi)).
pub(crate) fn const_value(code: u8) -> i32 {
    match code {
        128..=192 => i32::from(code - 128),
        193..=208 => -i32::from(code - 192),
        240 => 0.5f32.to_bits() as i32,
        241 => (-0.5f32).to_bits() as i32,
        242 => 1.0f32.to_bits() as i32,
        243 => (-1.0f32).to_bits() as i32,
        244 => 2.0f32.to_bits() as i32,
        245 => (-2.0f32).to_bits() as i32,
        246 => 4.0f32.to_bits() as i32,
        247 => (-4.0f32).to_bits() as i32,
        248 => 0x3E22_F983_u32 as i32,
        _ => 0,
    }
}
