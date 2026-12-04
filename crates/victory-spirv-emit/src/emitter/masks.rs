//! The EXEC mask as what it is in a wave64 program: the pair `s[126:127]`.
//!
//! A console wave is 64 lanes wide, so EXEC is a 64-bit mask in two SGPRs and
//! every instruction that saves, restores or narrows it works on both. The
//! emitter computes one dword per arm, which was right for a wave32 program
//! and silently wrong for a wave64 one: `s_and_saveexec_b64` saved only
//! lanes 0-31, and the `s_mov_b64 exec, s[0:1]` that follows put those back
//! and left 32-63 at whatever `exec_hi` held by then. The mask was not split
//! across two host subgroups and it was not refused; the half above lane 31
//! was dropped.
//!
//! These are the helpers that carry the second dword along with the first.
//! Nothing here runs for a wave32 program: a mask is one dword there
//! (`self.ir.wave64` is false) and the arms are unchanged.

use victory_shader::gfx10::Operand;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// How a `_b64` instruction combines two source dwords into the mask's.
#[derive(Clone, Copy)]
pub(crate) enum MaskOp {
    /// A move: the first source alone.
    Copy,
    And,
    Or,
    Xor,
    /// `a & ~b`, the `s_andn2_*` family.
    AndNot,
    /// `~a`, the `s_not_b64` form.
    Not,
}

impl<'a> Emitter<'a> {
    /// Whether a mask instruction's second dword exists at all: only a
    /// wave64 program's `_b64` form has one.
    fn has_mask_high(&self, name: &str) -> bool {
        self.ir.wave64 && name.ends_with("_b64")
    }

    /// The high dword of the mask a wave64 `_b64` instruction computes: the
    /// same combination of the two sources' high dwords.
    pub(crate) fn mask_high(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        name: &str,
        first: Operand,
        second: Operand,
        op: MaskOp,
    ) -> Option<Id> {
        if !self.has_mask_high(name) {
            return None;
        }
        let i32_ = self.types.i32_;
        let a = self.high_dword(b, inst, first);
        let out = match op {
            MaskOp::Copy => a,
            MaskOp::Not => b.bitwise_not(i32_, a),
            _ => {
                let c = self.high_dword(b, inst, second);
                match op {
                    MaskOp::Or => b.bitwise_or(i32_, a, c),
                    MaskOp::Xor => b.bitwise_xor(i32_, a, c),
                    MaskOp::AndNot => {
                        let not = b.bitwise_not(i32_, c);
                        b.bitwise_and(i32_, a, not)
                    }
                    _ => b.bitwise_and(i32_, a, c),
                }
            }
        };
        Some(out)
    }

    /// Writes the high dword of EXEC, for the arms that return early.
    pub(crate) fn store_exec_high(&mut self, b: &mut Builder, value: Id) {
        self.store_i32(b, Reg::S(victory_shader::ir::EXEC + 1), value);
    }

    /// `s_*_saveexec_*`: the old mask into `dst`, the new one into EXEC.
    ///
    /// Both dwords, in a wave64 program: the restore the console writes
    /// after it (`s_mov_b64 exec, s[0:1]`) reads back what was saved, so
    /// saving one dword is losing half the mask.
    pub(crate) fn save_exec(&mut self, b: &mut Builder, dst: Reg, mask: Id, high: Option<Id>) {
        let exec = Reg::S(victory_shader::ir::EXEC);
        let old = {
            let var = self.var_of(b, exec);
            b.load(self.types.i32_, var)
        };
        self.store_i32(b, dst, old);
        self.store_i32(b, exec, mask);
        let Some(mask_high) = high else {
            return;
        };
        let exec_high = Reg::S(victory_shader::ir::EXEC + 1);
        let old_high = {
            let var = self.var_of(b, exec_high);
            b.load(self.types.i32_, var)
        };
        self.store_i32(b, super::bitops::next_dword(dst), old_high);
        self.store_exec_high(b, mask_high);
    }

    /// The second dword of the mask `dst` names, when `dst` is a wave64
    /// EXEC pair and `name` is an instruction that moves or combines masks:
    /// the generic arms compute one dword, so without this every
    /// `s_mov_b64 exec, s[0:1]` and `s_andn2_b64 exec` would write lanes
    /// 0-31 only.
    pub(crate) fn exec_high_of(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        name: &str,
        dst: Reg,
        first: Operand,
        second: Operand,
    ) -> Option<Id> {
        if dst != Reg::S(victory_shader::ir::EXEC) {
            return None;
        }
        let op = match name {
            "s_mov_b64" => MaskOp::Copy,
            "s_not_b64" => MaskOp::Not,
            "s_and_b64" => MaskOp::And,
            "s_or_b64" => MaskOp::Or,
            "s_xor_b64" => MaskOp::Xor,
            "s_andn2_b64" => MaskOp::AndNot,
            _ => return None,
        };
        self.mask_high(b, inst, name, first, second, op)
    }
}
