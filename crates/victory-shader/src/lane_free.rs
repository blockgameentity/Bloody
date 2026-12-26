//! Lane reads of values that do not depend on the lane (`VICTORY_READFIRST_PURE`).
//!
//! A scalar divide on the console is a vector expansion: `v_cvt_f32_ubyte0 v6, s39`,
//! `v_rcp_iflag_f32`, a multiply, `v_cvt_u32_f32 v6, v6` and then `v_readfirstlane_b32 s46, v6`
//! to bring the estimate back to an SGPR. The VGPR is a function of SGPRs and constants only:
//! every lane holds the same word, so "the first active lane's word" is that word, whichever
//! lane that is. On a split wave64 (two 32-lane host subgroups) the read nevertheless counts as a
//! cross-half exchange: a half whose lanes are all outside EXEC never ran the chain, and the
//! exact plan exchanges the words (workgroup barriers, a whole wave64 emulation of the program:
//! `smh_sim_3:CS_SolvePerVertConstraint` 4105abc0 is +1106 SPIR-V instructions, 3 barriers and 12
//! workgroup variables for four such reads).
//!
//! [`mark`] finds those reads and the chain feeding them, and sets [`Inst::lane_free`] on both:
//! * the read, whose answer is the chain's word computed in every invocation (so it makes no
//!   exchange and is no collective: `lane_rendezvous::is_collective_kind`);
//! * each chain instruction, which the emitter runs in every invocation (guard shape `Select`)
//!   and whose result it also keeps in a shadow variable no EXEC mask touches.
//!
//! The proof, per read: its source VGPR value is *pure* when it is made by a whitelisted
//! lane-blind VALU op (no memory, no carry, no SDWA/DPP, no read of its old destination) whose
//! every source is a constant, a wave-uniform SGPR ([`Scalars`]) or a pure value, **all under
//! the same EXEC value as the read** (a lane the chain did not run in must not be the first lane
//! that is read, so the read must run under the EXEC the chain ran under). A value that joins
//! paths is a phi and never pure. A wave with no lane in EXEC reads lane 0's stale word on the
//! console; here it reads the chain's word (as `readfirst_mov` does).

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, M0, Program, Reg, VCC, Value};

/// `VICTORY_READFIRST_PURE` (default on; `0` keeps every lane read an exchange). Keyed.
pub fn enabled() -> bool {
    !std::env::var_os("VICTORY_READFIRST_PURE").is_some_and(|v| v == "0")
}

/// VALU ops that compute their result from their sources alone, in every lane alike.
pub(crate) fn pure_op(name: &str) -> bool {
    matches!(
        name,
        "v_mov_b32"
            | "v_cvt_f32_u32"
            | "v_cvt_f32_i32"
            | "v_cvt_u32_f32"
            | "v_cvt_i32_f32"
            | "v_cvt_f32_ubyte0"
            | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3"
            | "v_rcp_f32"
            | "v_rcp_iflag_f32"
            | "v_rsq_f32"
            | "v_sqrt_f32"
            | "v_floor_f32"
            | "v_ceil_f32"
            | "v_trunc_f32"
            | "v_fract_f32"
            | "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_mul_legacy_f32"
            | "v_fma_f32"
            | "v_max_f32"
            | "v_min_f32"
            | "v_add_nc_u32"
            | "v_sub_nc_u32"
            | "v_subrev_nc_u32"
            | "v_mul_lo_u32"
            | "v_mul_hi_u32"
            | "v_mul_u32_u24"
            | "v_lshlrev_b32"
            | "v_lshrrev_b32"
            | "v_ashrrev_i32"
            | "v_and_b32"
            | "v_or_b32"
            | "v_xor_b32"
            | "v_not_b32"
            | "v_max_u32"
            | "v_min_u32"
            | "v_max_i32"
            | "v_min_i32"
            | "v_bfe_u32"
            | "v_bfe_i32"
            | "v_lshl_add_u32"
            | "v_add_lshl_u32"
            | "v_lshl_or_b32"
            | "v_and_or_b32"
            | "v_or3_b32"
            | "v_add3_u32"
    )
}

/// SALU ops on dwords whose result is a function of their operands alone (no mask, no SCC read).
pub(crate) fn pure_salu(name: &str) -> bool {
    matches!(
        name,
        "s_mov_b32"
            | "s_add_i32"
            | "s_add_u32"
            | "s_sub_i32"
            | "s_sub_u32"
            | "s_mul_i32"
            | "s_mul_hi_u32"
            | "s_mul_hi_i32"
            | "s_lshl_b32"
            | "s_lshr_b32"
            | "s_ashr_i32"
            | "s_and_b32"
            | "s_or_b32"
            | "s_xor_b32"
            | "s_andn2_b32"
            | "s_not_b32"
            | "s_min_u32"
            | "s_max_u32"
            | "s_min_i32"
            | "s_max_i32"
            | "s_bfe_u32"
            | "s_bfe_i32"
            | "s_abs_i32"
            | "s_movk_i32"
            | "s_addk_i32"
            | "s_mulk_i32"
    )
}

pub(crate) fn special_scalar(code: u8) -> bool {
    matches!(code, VCC | 107 | M0 | EXEC | 127)
}

/// What the dataflow knows about the values of one program.
struct Facts<'a> {
    p: &'a Program,
    defs: HashMap<Value, (usize, usize)>,
    phis: HashSet<Value>,
    inputs: HashSet<Value>,
    scalar: HashMap<Value, bool>,
}

impl<'a> Facts<'a> {
    fn new(p: &'a Program) -> Self {
        let mut defs = HashMap::new();
        let mut phis = HashSet::new();
        for (b, block) in p.blocks.iter().enumerate() {
            phis.extend(block.phis.iter().map(|ph| ph.value));
            for (i, inst) in block.insts.iter().enumerate() {
                for (_, v) in &inst.writes {
                    defs.insert(*v, (b, i));
                }
            }
        }
        let inputs = p.inputs.iter().map(|(_, v)| *v).collect();
        Facts { p, defs, phis, inputs, scalar: HashMap::new() }
    }

    fn inst(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.defs.get(&v)?;
        Some(&self.p.blocks[b].insts[i])
    }

    /// Whether the SGPR `value` is the same word in every invocation of a wave and holds no lane
    /// state: a user SGPR on entry, a scalar-memory load, or whitelisted SALU of such values.
    fn scalar_uniform(&mut self, value: Value, depth: u32) -> bool {
        if let Some(&known) = self.scalar.get(&value) {
            return known;
        }
        if depth > 24 || self.phis.contains(&value) {
            return false;
        }
        let ok = if self.inputs.contains(&value) {
            // An entry SGPR is user data or a group id. EXEC and VCC are inputs too, as masks.
            self.p.inputs.iter().any(|(r, v)| *v == value && matches!(r, Reg::S(c) if !special_scalar(*c)))
        } else if let Some(inst) = self.inst(value) {
            let name = inst.name();
            if name.starts_with("s_load_") || name.starts_with("s_buffer_load_") {
                // The address is scalar by construction; its inputs must be uniform words too.
                self.reads_uniform(inst, depth)
            } else if pure_salu(name) {
                self.reads_uniform(inst, depth)
            } else {
                false
            }
        } else {
            false
        };
        self.scalar.insert(value, ok);
        ok
    }

    /// Every scalar register `inst` reads is uniform (SCC, EXEC and VCC are not data).
    fn reads_uniform(&mut self, inst: &Inst, depth: u32) -> bool {
        let reads: Vec<(Reg, Value)> = inst.reads.clone();
        reads.iter().all(|&(r, v)| match r {
            Reg::S(c) if special_scalar(c) => false,
            Reg::S(_) => self.scalar_uniform(v, depth + 1),
            Reg::Scc | Reg::V(_) => false,
        })
    }
}

/// Marks the lane reads of pure values and their chains; returns how many reads it marked.
pub fn mark(p: &mut Program) -> usize {
    if !enabled() || !p.wave64 {
        return 0;
    }
    let mut chain: HashSet<(usize, usize)> = HashSet::new();
    let mut reads: Vec<(usize, usize)> = Vec::new();
    let wide = crate::lane_free_wide::mode();
    if wide != crate::lane_free_wide::Wide::Off {
        (reads, chain) = crate::lane_free_wide::sites(p, wide);
    } else {
        let mut facts = Facts::new(p);
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.name() != "v_readfirstlane_b32" {
                    continue;
                }
                let Fields::Valu(v) = &inst.fields else { continue };
                let (Some(Operand::Scalar { code: 0..=105, .. }), Some(Operand::Vector { reg, dwords: 1 })) =
                    (v.dst, v.src.first().copied())
                else {
                    continue;
                };
                if v.sdwa.is_some() || v.dpp.is_some() || v.src.len() != 1 {
                    continue;
                }
                let Some(src) = inst.read(Reg::V(reg)) else { continue };
                let exec = exec_of(inst);
                let mut found = HashSet::new();
                if pure_value(&mut facts, src, exec, &mut found, 0) {
                    chain.extend(found);
                    reads.push((b, i));
                }
            }
        }
    }
    for &(b, i) in chain.iter().chain(&reads) {
        p.blocks[b].insts[i].lane_free = true;
    }
    reads.len()
}

/// The EXEC values `inst` runs under.
pub(crate) fn exec_of(inst: &Inst) -> (Option<Value>, Option<Value>) {
    (inst.read(Reg::S(EXEC)), inst.read(Reg::S(EXEC + 1)))
}

/// Whether VGPR `value` is a pure function of uniform scalars made under `exec`; the defining
/// instructions of the chain are added to `found`.
fn pure_value(
    f: &mut Facts<'_>,
    value: Value,
    exec: (Option<Value>, Option<Value>),
    found: &mut HashSet<(usize, usize)>,
    depth: u32,
) -> bool {
    if depth > 24 || f.phis.contains(&value) {
        return false;
    }
    let Some(&at) = f.defs.get(&value) else { return false };
    if found.contains(&at) {
        return true;
    }
    let inst = f.inst(value).expect("defined");
    let Fields::Valu(v) = &inst.fields else { return false };
    if !pure_op(inst.name())
        || v.sdwa.is_some()
        || v.dpp.is_some()
        || v.carry.is_some()
        || exec_of(inst) != exec
        || inst.writes.len() != 1
        || !matches!(v.dst, Some(Operand::Vector { dwords: 1, .. }))
    {
        return false;
    }
    for op in &v.src {
        let ok = match *op {
            Operand::Const(code) => (128..=248).contains(&code),
            Operand::Literal(_) => true,
            Operand::Scalar { code, dwords: 1 } if !special_scalar(code) => {
                inst.read(Reg::S(code)).is_some_and(|s| f.scalar_uniform(s, 0))
            }
            Operand::Vector { reg, dwords: 1 } => {
                inst.read(Reg::V(reg)).is_some_and(|x| pure_value(f, x, exec, found, depth + 1))
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    found.insert(at);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut p = crate::ir::build(&code, true, 256).unwrap();
        mark(&mut p);
        p
    }

    fn flagged(p: &Program) -> Vec<&'static str> {
        p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.lane_free).map(|i| i.name()).collect()
    }

    const END: u32 = 0xBF81_0000;
    const RFL: u32 = 0x7E5C_0506; // v_readfirstlane_b32 s46, v6
    const RCP: u32 = 0x7E0C_5706; // v_rcp_iflag_f32 v6, v6

    /// A reciprocal estimate of an SGPR, read back: the lane read and its chain are marked.
    #[test]
    fn estimate_of_an_sgpr_is_lane_free() {
        let p = build(&[0x7E0C_2205, RCP, RFL, END]); // v_cvt_f32_ubyte0 v6, s5
        assert_eq!(flagged(&p), ["v_cvt_f32_ubyte0", "v_rcp_iflag_f32", "v_readfirstlane_b32"]);
    }

    /// A chain that reads the lane's own VGPR (`v0`) is not.
    #[test]
    fn lane_dependent_chain_is_not() {
        let p = build(&[0x7E0C_2300, RCP, RFL, END]); // v_cvt_f32_ubyte0 v6, v0
        assert!(flagged(&p).is_empty());
    }

    /// A lane mask (`vcc_lo`) is lane state, not a wave-uniform word.
    #[test]
    fn mask_source_is_not() {
        let p = build(&[0x7E0C_226A, RCP, RFL, END]); // v_cvt_f32_ubyte0 v6, vcc_lo
        assert!(flagged(&p).is_empty());
    }

    /// The read runs under another EXEC than the chain did: its first lane may not have the word.
    #[test]
    fn exec_changed_between_chain_and_read_is_not() {
        let p = build(&[0x7E0C_2205, RCP, 0xBEFE_0402, RFL, END]); // ... s_mov_b64 exec, s[2:3]
        assert!(flagged(&p).is_empty());
    }

    /// `VICTORY_READFIRST_PURE=0` keeps every read an exchange.
    #[test]
    fn switch_off_marks_nothing() {
        // SAFETY: single-threaded under nextest (one process per test).
        unsafe { std::env::set_var("VICTORY_READFIRST_PURE", "0") };
        let p = build(&[0x7E0C_2205, RCP, RFL, END]);
        assert!(flagged(&p).is_empty());
    }
}
