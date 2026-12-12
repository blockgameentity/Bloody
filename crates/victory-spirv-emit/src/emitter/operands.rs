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
    /// The lane's index within its wave, as a dword.
    ///
    /// Every wave is one subgroup, so the console's lane index is Vulkan's
    /// `SubgroupLocalInvocationId`. The `v_mbcnt_*` forms compute the same
    /// number by counting the set bits of a mask, but the mask is always
    /// read-only EXEC-like state the hardware sets up, so the built-in is
    /// exact and cheaper.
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

    /// `v_mbcnt_lo_u32_b32` / `v_mbcnt_hi_u32_b32`:
    ///
    /// - When `src0 == -1` (the lane-ID idiom `v_mbcnt_lo(-1, 0)` +
    ///   `v_mbcnt_hi(-1, v)`), uses `LocalInvocationIndex & 63` in Compute/Mesh
    ///   wave64 shaders (so threads 0..63 keep their full 64-lane ID on 32-lane
    ///   GPUs) and `SubgroupLocalInvocationId` otherwise:
    ///   `lo = min(lane, 32) + src1`, `hi = select(lane >= 32, lane - 32, 0) + src1`.
    /// - When `src0 != -1` (e.g. `v_mbcnt_lo(exec_lo, 0)` + `v_mbcnt_hi(exec_hi, v)`
    ///   active-lane prefix count), `lo` ballots `src0 != 0` across the subgroup
    ///   and computes `OpGroupNonUniformBallotBitCount(ExclusiveScan) + src1`,
    ///   while `hi` passes `src1` through (the subgroup ballot already scanned
    ///   every active lane in the host subgroup).
    pub(crate) fn mbcnt(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        high: bool,
    ) -> Result<Id, Error> {
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let all_ones = matches!(
            v.src[0],
            Operand::Const(193) | Operand::Literal(0xffff_ffff)
        );
        let add = {
            let bits = self.bits_of(b, inst, v.src[1]);
            b.bitcast(u32_, bits)
        };
        if all_ones {
            let lane = if self.ir.wave64
                && let Some(row) = self
                    .interface
                    .builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex)
                    .copied()
            {
                let idx = b.load(u32_, row.variable.id);
                let mask63 = b.constant_u32(63);
                b.bitwise_and(u32_, idx, mask63)
            } else {
                let id = self.lane_index(b)?;
                b.bitcast(u32_, id)
            };
            let c32 = b.constant_u32(32);
            let zero = b.constant_u32(0);
            let in_lo = b.ult(bool_, lane, c32);
            let part = if high {
                let hi = b.isub(u32_, lane, c32);
                b.select(u32_, in_lo, zero, hi)
            } else {
                b.select(u32_, in_lo, lane, c32)
            };
            let sum = b.iadd(u32_, part, add);
            return Ok(b.bitcast(i32_, sum));
        }
        if high {
            return Ok(b.bitcast(i32_, add));
        }
        let mask_bits = self.bits_of(b, inst, v.src[0]);
        let zero_i = b.constant_i32(0);
        let pred = b.inotequal(bool_, mask_bits, zero_i);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(u32_, 4);
        let ballot = b.group_ballot(uvec4, group, pred);
        // GroupOperation::ExclusiveScan = 2.
        let count = b.group_ballot_bit_count(u32_, group, 2, ballot);
        // The upper host half's prefix starts after every set bit of the lower
        // half (`lane_rendezvous.rs`); each half's own ballot is its subgroup.
        if !self.can_exchange() {
            self.split_hazard("lane-count", false);
        }
        let count = if self.can_exchange() {
            let own = b.group_ballot_bit_count(u32_, group, 0, ballot);
            let below = self.lower_half_count(b, own);
            b.iadd(u32_, count, below)
        } else {
            count
        };
        let sum = b.iadd(u32_, count, add);
        Ok(b.bitcast(i32_, sum))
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
            106 | 107 => Reg::S(victory_shader::ir::VCC),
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
