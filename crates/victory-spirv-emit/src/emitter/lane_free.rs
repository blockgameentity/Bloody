//! The emitter's half of `victory_shader::lane_free`: a chain of lane-independent VALU ops
//! feeding a `v_readfirstlane_b32` is run in every invocation (guard shape `Select`) and its
//! results are also kept in shadow variables, which the lane read returns without an exchange.
//!
//! Operands of a marked instruction read the shadows, so the chain's words in an invocation
//! outside EXEC are the chain's own and not the stale ones its register kept.

use victory_shader::ir::{Inst, Reg, Value};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

impl Emitter<'_> {
    /// The shadow of `value` when the instruction being emitted reads shadows.
    pub(crate) fn shadow_of(&self, value: Value) -> Option<Id> {
        if !self.raw_mode {
            return None;
        }
        self.pure_shadow.get(&value).copied()
    }

    /// Before `inst` is emitted: its operands read shadows if it is part of a chain.
    pub(crate) fn lane_free_enter(&mut self, inst: &Inst) {
        self.raw_mode = inst.lane_free;
    }

    /// After `inst` was emitted: the vector word it wrote is also the chain's shadow.
    pub(crate) fn lane_free_leave(&mut self, b: &mut Builder, inst: &Inst) {
        self.raw_mode = false;
        if !inst.lane_free || inst.name() == "v_readfirstlane_b32" {
            return;
        }
        for &(reg, value) in &inst.writes {
            if !matches!(reg, Reg::V(_)) {
                continue;
            }
            let word = self.load_reg_i32(b, reg);
            let var = match self.pure_shadow.get(&value) {
                Some(&var) => var,
                None => {
                    let var = self.new_variable(b, self.types.i32_);
                    self.pure_shadow.insert(value, var);
                    var
                }
            };
            b.store(var, word);
        }
    }
}

/// The vector registers the marked chain instructions of `ir` write.
pub(crate) fn dsts(ir: &victory_shader::ir::Program) -> std::collections::HashSet<Reg> {
    ir.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.lane_free && i.name() != "v_readfirstlane_b32")
        .flat_map(|i| i.writes.iter().map(|w| w.0))
        .filter(|r| matches!(r, Reg::V(_)))
        .collect()
}
