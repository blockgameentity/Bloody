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

/// How a `_b64` instruction combines two source dwords into the high dword.
#[derive(Clone, Copy)]
pub(crate) enum MaskOp {
    /// A move: the first source alone.
    Copy,
    And,
    Or,
    Xor,
    /// `a & ~b`, the `s_andn2_*` family.
    AndNot,
    /// `a | ~b`, the `s_orn2_*` family.
    OrNot,
    /// `~(a & b)`, the `s_nand_*` family.
    Nand,
    /// `~(a | b)`, the `s_nor_*` family.
    Nor,
    /// `~(a ^ b)`, the `s_xnor_*` family.
    Xnor,
    /// `~a`, the `s_not_b64` form.
    Not,
}

impl<'a> Emitter<'a> {
    /// Whether a mask instruction's second dword exists at all: only a
    /// wave64 program's `_b64` form has one for EXEC-only helpers.
    fn has_mask_high(&self, name: &str) -> bool {
        self.ir.wave64 && name.ends_with("_b64")
    }

    /// Computes the high dword of a 64-bit scalar bitwise/move operation from
    /// its source operands' high dwords.
    fn combine_high(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        first: Operand,
        second: Operand,
        op: MaskOp,
    ) -> Id {
        let i32_ = self.types.i32_;
        let a = self.high_dword(b, inst, first);
        match op {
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
                    MaskOp::OrNot => {
                        let not = b.bitwise_not(i32_, c);
                        b.bitwise_or(i32_, a, not)
                    }
                    MaskOp::Nand => {
                        let x = b.bitwise_and(i32_, a, c);
                        b.bitwise_not(i32_, x)
                    }
                    MaskOp::Nor => {
                        let x = b.bitwise_or(i32_, a, c);
                        b.bitwise_not(i32_, x)
                    }
                    MaskOp::Xnor => {
                        let x = b.bitwise_xor(i32_, a, c);
                        b.bitwise_not(i32_, x)
                    }
                    _ => b.bitwise_and(i32_, a, c),
                }
            }
        }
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
        Some(self.combine_high(b, inst, first, second, op))
    }

    /// EXEC at the program's entry: the invocation runs, so its lane is on (a lane mask is the
    /// lane's own bool, 1 = on). Without this the register variable started undefined, and a
    /// program that reads EXEC as data before writing it (`s_cselect_b32 s80, exec_lo, 0`, or
    /// `s_mov_b32 s2, exec_lo` ... `s_mov_b32 exec_lo, s2` around a `v_cmpx`) saved and later
    /// restored garbage (0 on the CPU model): the title's tiled-lighting pixel shaders
    /// (`TL_PS_*`) then ran their material and light branches with the wrong masks.
    pub(crate) fn seed_exec(&mut self, b: &mut Builder) {
        let one = b.constant_i32(1);
        self.store_i32(b, Reg::S(victory_shader::ir::EXEC), one);
        // A saveexec before the first EXEC write saves both per-lane bits.
        if self.ir.wave64 && self.ir.inputs.iter().any(|(r, _)| *r == Reg::S(victory_shader::ir::EXEC + 1)) {
            self.store_exec_high(b, one);
        }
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
        let old = self.load_reg_i32(b, exec);
        self.store_i32(b, dst, old);
        self.store_i32(b, exec, mask);
        let Some(mask_high) = high else {
            return;
        };
        let exec_high = Reg::S(victory_shader::ir::EXEC + 1);
        let old_high = self.load_reg_i32(b, exec_high);
        self.store_i32(b, super::bitops::next_dword(dst), old_high);
        self.store_exec_high(b, mask_high);
    }

    /// The second dword of a 64-bit scalar destination `Reg::S(code)` (`dst + 1`),
    /// for all `_b64` moves, bitwise ops, and `s_cselect_b64`.
    pub(crate) fn pair_high_of(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        name: &str,
        dst: Reg,
        first: Operand,
        second: Operand,
    ) -> Option<Id> {
        let Reg::S(_) = dst else {
            return None;
        };
        if name == "s_cselect_b64" {
            let a_hi = self.high_dword(b, inst, first);
            let c_hi = self.high_dword(b, inst, second);
            let scc = self.load_reg_scc(b);
            return Some(b.select(self.types.i32_, scc, a_hi, c_hi));
        }
        let op = match name {
            "s_mov_b64" => MaskOp::Copy,
            "s_not_b64" => MaskOp::Not,
            "s_and_b64" => MaskOp::And,
            "s_or_b64" => MaskOp::Or,
            "s_xor_b64" => MaskOp::Xor,
            "s_andn2_b64" => MaskOp::AndNot,
            "s_orn2_b64" => MaskOp::OrNot,
            "s_nand_b64" => MaskOp::Nand,
            "s_nor_b64" => MaskOp::Nor,
            "s_xnor_b64" => MaskOp::Xnor,
            _ => return None,
        };
        Some(self.combine_high(b, inst, first, second, op))
    }
}
