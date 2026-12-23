//! Which IR values are the same in every active lane of a console wave: the
//! question a split-wave hazard turns on (`split_hazard.rs`). A cross-lane read
//! of such a value gives the console's answer in either host subgroup.
//!
//! One lattice for vector values and lane masks. A value is *uniform* (the same
//! in every live lane), *uniform under X* (the same in every lane of the EXEC
//! value X, which is all an instruction running under X reads), or not shown
//! uniform. The rule is conservative:
//! * a VGPR input is uniform when the wave shares it (the mesh group base, a
//!   group id); the entry EXEC is a uniform mask;
//! * a lane-blind instruction (not `v_mbcnt*`, `v_writelane`, a swizzle or a
//!   permute) whose sources are uniform or uniform under its EXEC writes a
//!   result uniform under that EXEC, uniform outright when EXEC is; SGPR
//!   values are uniform; a memory load is uniform when its address is;
//! * a lane mask is uniform when every active lane holds the same bit: a
//!   constant, the EXEC the instruction runs under (relative to it), a compare
//!   of uniform sources (0 outside its EXEC, so relative to it), and bitwise /
//!   select combinations of those; a `v_cndmask` or carry selects by a mask,
//!   which must be uniform too.

use std::collections::HashMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::io::{Input, Io};
use victory_shader::ir::{EXEC, Inst, Program, Reg, VCC, Value};

/// How uniform a value is: `None` = the same in every live lane, `Some(x)` =
/// the same in every lane of EXEC value `x`.
type Scope = Option<Value>;

/// The uniform values of one program.
#[derive(Debug, Default)]
pub(crate) struct Uniform {
    wave64: bool,
    vector: HashMap<Value, Scope>,
    masks: HashMap<Value, Scope>,
}

/// Instructions whose result depends on the lane executing them.
fn lane_variant(name: &str) -> bool {
    // An atomic returns each lane its own old value, even at one address.
    name.contains("atomic")
        || name.contains("_rtn_")
        || name.starts_with("ds_append")
        || name.starts_with("ds_consume")
        || name.starts_with("v_mbcnt") || name == "v_writelane_b32" || name.starts_with("v_interp") || name.starts_with("ds_swizzle")
        || name.starts_with("ds_permute") || name.starts_with("ds_bpermute") || name.starts_with("v_permlane")
}

/// Mask-combining scalar ops: uniform masks in, a uniform mask out.
fn mask_op(name: &str) -> bool {
    let base = name.trim_end_matches("_b64").trim_end_matches("_b32");
    matches!(base, "s_and" | "s_or" | "s_xor" | "s_andn2" | "s_orn2" | "s_nand" | "s_nor" | "s_xnor" | "s_not" | "s_mov" | "s_cselect")
        || name.contains("_saveexec_")
}

/// Joins the scopes of two inputs: outright only when both are; two relative
/// scopes must name the same EXEC.
fn join(a: Option<Scope>, b: Option<Scope>) -> Option<Scope> {
    match (a?, b?) {
        (None, s) | (s, None) => Some(s),
        (Some(x), Some(y)) => (x == y).then_some(Some(x)),
    }
}

impl Uniform {
    pub(crate) fn analyze(ir: &Program, io: &Io) -> Self {
        let mut u = Uniform { wave64: ir.wave64, ..Uniform::default() };
        for (reg, value) in &ir.inputs {
            match reg {
                Reg::V(_) => {
                    if io.inputs.iter().any(|(v, i)| v == value && matches!(i, Input::MeshGroup | Input::GroupId(_))) {
                        u.vector.insert(*value, None);
                    }
                }
                // EXEC on entry: every live lane holds its bit.
                Reg::S(r) if *r == EXEC || *r == EXEC + 1 => drop(u.masks.insert(*value, None)),
                _ => {}
            }
        }
        // Optimistic phis need a fixpoint; a few rounds settle structured code.
        for _ in 0..4 {
            let before = (u.vector.len(), u.masks.len());
            for block in &ir.blocks {
                for phi in &block.phis {
                    let set = if matches!(phi.reg, Reg::V(_)) { &u.vector } else { &u.masks };
                    // Only an outright-uniform join is safe across edges with different EXECs.
                    if phi.args.iter().all(|v| set.get(v) == Some(&None)) {
                        if matches!(phi.reg, Reg::V(_)) { &mut u.vector } else { &mut u.masks }.insert(phi.value, None);
                    }
                }
                for inst in &block.insts {
                    u.step(inst);
                }
            }
            if (u.vector.len(), u.masks.len()) == before {
                break;
            }
        }
        u
    }

    /// The value `reg` holds as `inst` reads it.
    fn read(inst: &Inst, reg: Reg) -> Option<Value> {
        inst.reads.iter().find(|(r, _)| *r == reg).map(|(_, v)| *v)
    }

    fn exec(inst: &Inst) -> Option<Value> {
        Self::read(inst, Reg::S(EXEC))
    }

    fn operand_regs(op: &Operand) -> Vec<Reg> {
        match *op {
            Operand::Scalar { code, dwords } => (0..dwords).map(|k| Reg::S(code + k)).collect(),
            Operand::Vector { reg, dwords } => (0..dwords).map(|k| Reg::V(reg + k)).collect(),
            _ => Vec::new(),
        }
    }

    /// A value's scope as `inst` reads it: a relative scope must name `inst`'s own EXEC.
    fn scope(set: &HashMap<Value, Scope>, inst: &Inst, v: Value) -> Option<Scope> {
        match set.get(&v)? {
            None => Some(None),
            // An instruction that does not read EXEC (SALU) carries the scope on.
            Some(x) if Self::exec(inst).is_none_or(|e| e == *x) => Some(Some(*x)),
            Some(_) => None,
        }
    }

    /// Scope of operand `op` of `inst` as a value (SGPRs and constants are uniform).
    fn operand_scope(&self, inst: &Inst, op: &Operand) -> Option<Scope> {
        Self::operand_regs(op).iter().try_fold(None, |acc, r| match r {
            Reg::V(_) => join(Some(acc), Self::scope(&self.vector, inst, Self::read(inst, *r)?)),
            _ => Some(acc),
        })
    }

    /// Scope of operand `op` of `inst` as a lane mask.
    fn operand_mask(&self, inst: &Inst, op: &Operand) -> Option<Scope> {
        match *op {
            // Only all-zeros (`Const(128)` / `Literal(0)`) and all-ones (`Const(193)`,
            // or `Literal(u32::MAX)` in wave32 — 32-bit literals zero-extend to 64 bits
            // in wave64) hold the same bit in every lane.
            Operand::Const(128 | 193) | Operand::Literal(0) => return Some(None),
            Operand::Literal(u32::MAX) if !self.wave64 => return Some(None),
            Operand::Const(_) | Operand::Literal(_) => return None,
            _ => {}
        }
        let (exec, exec_hi) = (Self::exec(inst), Self::read(inst, Reg::S(EXEC + 1)));
        Self::operand_regs(op).iter().try_fold(None, |acc, r| {
            let v = Self::read(inst, *r)?;
            let s = if Some(v) == exec || Some(v) == exec_hi { exec } else { Self::scope(&self.masks, inst, v)? };
            join(Some(acc), Some(s))
        })
    }

    fn step(&mut self, inst: &Inst) {
        let name = inst.name();
        let exec = Self::exec(inst);
        let exec_scope = exec.and_then(|e| Self::scope(&self.masks, inst, e));
        let scope = match &inst.fields {
            Fields::Sop { src, .. } => {
                if mask_op(name) {
                    let s = src.iter().try_fold(None, |acc, s| join(Some(acc), self.operand_mask(inst, s)));
                    if let Some(s) = s {
                        for (r, v) in &inst.writes {
                            if matches!(r, Reg::S(_)) {
                                self.masks.insert(*v, s);
                            }
                        }
                    }
                }
                return;
            }
            Fields::Smem { .. } => return,
            // A DPP source is another lane's register, which may lie outside EXEC.
            Fields::Valu(v) if !lane_variant(name) && v.dpp.is_none() => {
                let mut s = v.src.iter().try_fold(None, |acc, s| join(Some(acc), self.operand_scope(inst, s)));
                let selects = name.starts_with("v_cndmask") || name.contains("_co_ci_") || name.starts_with("v_div_fmas");
                if selects {
                    for m in v.src.iter().filter(|s| matches!(s, Operand::Scalar { dwords: 2, .. })) {
                        s = join(s, self.operand_mask(inst, m));
                    }
                    if let Some(vcc) = Self::read(inst, Reg::S(VCC)) {
                        s = join(s, Self::scope(&self.masks, inst, vcc));
                    }
                }
                // A compare writes 0 outside EXEC: its mask is uniform under that EXEC.
                if name.starts_with("v_cmp") && s.is_some() {
                    let Some(m) = join(s, if exec_scope == Some(None) { Some(None) } else { exec.map(Some) }) else { return };
                    for (r, val) in &inst.writes {
                        if matches!(r, Reg::S(_)) {
                            self.masks.insert(*val, m);
                        }
                    }
                }
                s
            }
            // With neither `offen` nor `idxen` the address VGPR is not read: SGPRs only.
            Fields::Buffer { offen: false, idxen: false, .. } if !lane_variant(name) => Some(None),
            Fields::Buffer { addr, .. } if !lane_variant(name) => self.operand_scope(inst, addr),
            Fields::Flat { addr: Some(a), .. } if !lane_variant(name) => self.operand_scope(inst, a),
            Fields::Ds { addr: Some(a), .. } if !lane_variant(name) => self.operand_scope(inst, a),
            Fields::Image { addr, .. } if !lane_variant(name) => addr.iter().try_fold(None, |acc, a| join(Some(acc), self.operand_scope(inst, a))),
            _ => None,
        };
        // Written under a lane-varying EXEC, a result is uniform only among its lanes.
        if let Some(s) = scope {
            let s = if exec.is_none() || exec_scope == Some(None) { s } else { exec };
            for (r, v) in &inst.writes {
                if matches!(r, Reg::V(_)) {
                    self.vector.insert(*v, s);
                }
            }
        }
    }

    /// Whether operand `op` of `inst` is the same in every lane `inst` runs in.
    pub(crate) fn is_uniform(&self, inst: &Inst, op: &Operand) -> bool {
        self.operand_scope(inst, op).is_some()
    }

    /// Whether operand `op` of `inst` is the same in every live lane, whatever EXEC is.
    pub(crate) fn is_outright(&self, inst: &Inst, op: &Operand) -> bool {
        self.operand_scope(inst, op) == Some(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::gfx10::{Encoding, Instruction};

    fn dummy_inst() -> Inst {
        Inst {
            machine: Instruction { offset: 0, encoding: Encoding::Sopp, opcode: 0, words: Vec::new() },
            fields: Fields::Sopp { imm: 0 },
            reads: Vec::new(),
            writes: Vec::new(),
            lane_free: false,
            src_reads: 0,
        }
    }

    #[test]
    fn constant_lane_masks_must_be_all_zeros_or_all_ones() {
        let inst = dummy_inst();
        let w32 = Uniform { wave64: false, ..Uniform::default() };
        let w64 = Uniform { wave64: true, ..Uniform::default() };

        for u in [&w32, &w64] {
            assert_eq!(u.operand_mask(&inst, &Operand::Const(128)), Some(None));
            assert_eq!(u.operand_mask(&inst, &Operand::Const(193)), Some(None));
            assert_eq!(u.operand_mask(&inst, &Operand::Literal(0)), Some(None));
            assert_eq!(u.operand_mask(&inst, &Operand::Const(129)), None);
            assert_eq!(u.operand_mask(&inst, &Operand::Const(194)), None);
            assert_eq!(u.operand_mask(&inst, &Operand::Literal(1)), None);
            assert_eq!(u.operand_mask(&inst, &Operand::Literal(0x5555_5555)), None);
        }
        assert_eq!(w32.operand_mask(&inst, &Operand::Literal(u32::MAX)), Some(None));
        assert_eq!(w64.operand_mask(&inst, &Operand::Literal(u32::MAX)), None);
    }
}
