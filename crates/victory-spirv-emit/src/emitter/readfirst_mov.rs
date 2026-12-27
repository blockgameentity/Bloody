//! `v_mov_b32 vN, sK` then `v_readfirstlane_b32 sD, vN`: the wave's answer is `sK`.
//!
//! The light loop of `ptfx_CS_lightAtlas_Sprite` (5b5e531f, `0x3978`) walks the set bits of a
//! scalar mask the way the console compiler writes a scalar loop over a lane read:
//!
//! ```text
//! loop: v_mov_b32 v81, s10            ; EXEC lanes only
//!       v_readfirstlane_b32 s67, v81  ; the first lane *in EXEC*
//!       s_ff1_i32_b32 s83, s67 ... s_xor_b32 s10, s80, s67
//!       s_cmp_eq_u32 s67, s80 ; s_cbranch_scc0 loop
//! ```
//!
//! On a split wave64 (two 32-lane host subgroups) the half with no lane in EXEC answers the read
//! from its own subgroup (`scalar_uniform.rs`: lane 0 when its ballot is empty): lane 0's `v81`,
//! which the `v_mov` never wrote there. `s67` then never changes, the "more than one bit left"
//! branch is taken for ever, and that half runs the loop to `VICTORY_LOOP_LIMIT` (65,535 trips,
//! four times over with the chunk loop around it: `archdiff/tests_lightatlas.rs`, invocations
//! 34-46 of a wave, 262,138 header entries) while the other half leaves after a few trips: a
//! warp held for ~65k iterations whenever a sprite's wave has one empty half.
//!
//! The console's answer is the value every EXEC lane holds, which here is the scalar the `v_mov`
//! copied; an SGPR is the wave's and every invocation has it. So the read is that SGPR (or
//! inline constant / literal), whichever half runs it. Only the straight-line shape is taken: the
//! `v_mov` and the read in one block, nothing between them writing EXEC, the vector register
//! or the source SGPR, the `v_mov` plain (no modifier, SDWA, DPP). A wave with no lane in EXEC
//! at all would read lane 0's stale word on the console; there it reads the SGPR.
//!
//! `VICTORY_READFIRST_MOV=0` = the shuffle again (keyed).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Inst, M0, Reg, VCC};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::operands::register_of;

/// `VICTORY_READFIRST_MOV` (default on; `0` keeps the shuffle).
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_READFIRST_MOV").is_some_and(|v| v == "0")
}

/// The source of the `v_mov_b32` that last wrote `vreg` before instruction `k` of `block`, when
/// the read at `k` may use it in place of the lane read.
pub(super) fn mov_source(block: &[Inst], k: usize, vreg: Reg) -> Option<(usize, Operand)> {
    for j in (0..k).rev() {
        let i = &block[j];
        // EXEC changes between the copy and the read: the read's first lane is not the copy's.
        if i.writes.iter().any(|(r, _)| matches!(r, Reg::S(e) if *e == EXEC || *e == EXEC + 1)) || i.name().contains("exec") || i.name().starts_with("v_cmpx") {
            return None;
        }
        if !i.writes.iter().any(|(r, _)| *r == vreg) {
            continue;
        }
        let Fields::Valu(v) = &i.fields else { return None };
        if i.name() != "v_mov_b32" || v.src.len() != 1 || v.neg | v.abs | v.neg_hi | v.omod != 0 || v.clamp || v.sdwa.is_some() || v.dpp.is_some() {
            return None;
        }
        let src = v.src[0];
        let plain = match src {
            Operand::Literal(_) => true,
            // Inline integers and floats; 251-254 (vccz, execz, scc, lds_direct) are lane or wave state.
            Operand::Const(code) => (128..=248).contains(&code),
            Operand::Scalar { dwords: 1, .. } => {
                let reg = register_of(src);
                // VCC and M0 are fine as data but not worth a case; EXEC is the lane state itself.
                let ok = matches!(reg, Reg::S(n) if n != VCC && n != VCC + 1 && n != M0 && n != EXEC && n != EXEC + 1);
                // The SGPR is not rewritten between the copy and the read.
                ok && !block[j + 1..k].iter().any(|x| x.writes.iter().any(|(r, _)| *r == reg))
            }
            _ => false,
        };
        return plain.then_some((j, src));
    }
    None
}

/// The `v_mov_b32` whose scalar source answers the first-lane read at `k` ([`Emitter::readfirst_of_mov`]).
pub(super) fn copy_of(block: &[Inst], k: usize) -> Option<&Inst> {
    if !enabled() {
        return None;
    }
    let vreg = block[k].reads.iter().map(|(r, _)| *r).find(|r| matches!(r, Reg::V(_)))?;
    mov_source(block, k, vreg).map(|(j, _)| &block[j])
}

impl Emitter<'_> {
    /// `v_readfirstlane_b32` of a VGPR the instruction before it copied from an SGPR: that SGPR's
    /// word (see the module comment), or `None` when the read is any other shape.
    pub(crate) fn readfirst_of_mov(&mut self, b: &mut Builder, inst: &Inst) -> Option<Id> {
        if !enabled() || !(self.split_wave() || self.lane_xchg.collective) {
            return None;
        }
        let vreg = inst.reads.iter().map(|(r, _)| *r).find(|r| matches!(r, Reg::V(_)))?;
        // Structurisation can clone a block. Offsets alone do not identify
        // the reaching definition, and scanning all blocks costs O(program size).
        let (bi, k) = self.site;
        let block = &self.ir.blocks.get(bi)?.insts;
        if block.get(k)?.machine.offset != inst.machine.offset {
            return None;
        }
        let (j, src) = mov_source(block, k, vreg)?;
        let def: Inst = block[j].clone();
        // Still a recorded read (the census and `VICTORY_SPLIT_STRICT` count it), and a uniform one.
        self.split_hazard("readfirstlane", true);
        Some(self.bits_of(b, &def, src))
    }
}
