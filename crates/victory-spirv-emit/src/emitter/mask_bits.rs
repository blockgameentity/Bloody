//! A lane mask's scalar operation as the lane's own bit.
//!
//! A lane-mask register here holds the invocation's own bit as the dword 0 or 1 (`v_cmp_*`
//! writes `select(cond, 1, 0)`, EXEC starts at 1), and every reader of a mask as a condition
//! tests the dword for non-zero (`v_cndmask_b32`'s mask, a carry in, [`super::Emitter::load_bit`]).
//! The plain scalar arms computed `s_xor_b64 s[0:1], vcc, -1` on those dwords as data: `1 ^ -1`
//! is `0xfffffffe`, not zero, so a lane whose VCC was set still read its negation as set. The
//! console's result for that lane is 0 (`MSTS_VS_TerrainTransformPassthrough` 6fe1b7b5806b7b3a
//! at 0x1140: `v_cmp_eq_u32 vcc, -1, v25; s_xor_b64 s[0:1], vcc, -1; v_cndmask_b32 v22, 0, -1,
//! s[0:1]` gave v22 = -1 where the console has 0, and the program then skipped its
//! `buffer_atomic_add`). Every "not" form (`s_not`, `s_orn2`, `s_nand`, `s_nor`, `s_xnor`, an
//! xor with a constant) had the same fault, and a constant mask operand (`0x0000ffff`) was its
//! low dword for every lane rather than the lane's bit.
//!
//! Where the structure pass knows the destination as a lane mask (`Structured::masks`: derived
//! from EXEC or a VALU compare/carry), the operation is done on the lanes' bits instead: a
//! register source is its non-zero test, a constant the console lane's bit of it, and the
//! result is 0 or 1. The high dword keeps its data form (`masks.rs`). `VICTORY_MASK_BITS=0`
//! is the old data form (keyed).

use victory_shader::gfx10::Operand;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// Off with `VICTORY_MASK_BITS=0`.
fn enabled() -> bool {
    std::env::var("VICTORY_MASK_BITS").map_or(true, |v| v != "0")
}

/// A wave32 program's `s_bcnt1_i32_b32` of a lane mask counts the wave's lanes (`masks.rs`
/// tracks its masks as the `_b64` count does in a wave64 one). `VICTORY_BCNT32=0` = old (the
/// dword's bits: 1 for a lane's own bit). Keyed.
pub(crate) fn wave32_counts() -> bool {
    std::env::var("VICTORY_BCNT32").map_or(true, |v| v != "0")
}

impl<'a> Emitter<'a> {
    /// `s_bcnt1_i32_b32` of a wave32 program: EXEC as a ballot of the lanes here, a tracked mask
    /// its count from where it was written (`select_wave_mask_bcnt`), anything else the dword's
    /// bits. `DXC`'s `WaveActiveCountBits` under `WaveIsFirstLane()` saves EXEC (`s_mov_b32 s0,
    /// exec_lo`), narrows to one lane and counts the saved mask there: the dword's bits were the
    /// one lane's 1 (`indirect_light_probes:CS_IrradianceCache_Schedule` 9ca8a3e75e4cb80e added
    /// 1 to its `buffer_atomic_add` counter where the console adds the wave's lanes).
    pub(crate) fn lane_count_b32(&mut self, b: &mut Builder, a: Id, a_reg: Operand) -> Id {
        let (i32_, u32_, bool_) = (self.types.i32_, self.types.u32_, self.types.bool_);
        if matches!(a_reg, Operand::Scalar { code: victory_shader::ir::EXEC, .. }) {
            let zero = b.constant_i32(0);
            let pred = b.inotequal(bool_, a, zero);
            let group = b.constant_u32(super::dpp::SUBGROUP);
            let uvec4 = b.vector(u32_, 4);
            let ballot = b.group_ballot(uvec4, group, pred);
            // GroupOperation::Reduce = 0.
            let count = b.group_ballot_bit_count(u32_, group, 0, ballot);
            return b.bitcast(i32_, count);
        }
        let bits = b.bit_count(i32_, a);
        self.select_wave_mask_bcnt(b, a_reg, bits)
    }

    /// `s_ff1_i32_b32 s, exec_lo` of a wave32 program: the first lane of the ballot of EXEC.
    /// `FindILsb` of the lane's own bit answered 0 in every lane, so the "first lane does the
    /// wave's atomic" election (`v_cmpx_eq_i32 exec_lo, s2, v_lane`) picked lane 0 even when
    /// lane 0 was off, and no lane did it (9ca8a3e75e4cb80e: its `buffer_atomic_add` and the
    /// stores indexed by the counter it returns were missing).
    pub(crate) fn lane_ff1_b32(&mut self, b: &mut Builder, a: Id) -> Id {
        let (i32_, u32_, bool_) = (self.types.i32_, self.types.u32_, self.types.bool_);
        let zero = b.constant_i32(0);
        let pred = b.inotequal(bool_, a, zero);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(u32_, 4);
        let ballot = b.group_ballot(uvec4, group, pred);
        let low = b.composite_extract(u32_, ballot, 0);
        let low = b.bitcast(i32_, low);
        self.glsl(b, i32_, super::trans::Glsl::FindILsb, &[low])
    }

    /// The low dword (0 or 1) of a lane-width bitwise operation whose result is a lane mask, or
    /// `None` when the operation is data (or not one of these forms).
    pub(crate) fn lane_mask_scalar(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        name: &str,
        dst: Reg,
        src: &[Operand],
    ) -> Option<Id> {
        let width = if self.ir.wave64 { "_b64" } else { "_b32" };
        let op = name.strip_prefix("s_")?.strip_suffix(width)?;
        if !matches!(op, "mov" | "not" | "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor")
            || !enabled()
        {
            return None;
        }
        let value = inst.write(dst)?;
        if !self.st.masks.contains_key(&value) {
            return None;
        }
        let a = self.mask_operand_bit(b, inst, *src.first()?)?;
        let bool_ = self.types.bool_;
        let bit = match op {
            "mov" => a,
            "not" => b.logical_not(bool_, a),
            _ => {
                let c = self.mask_operand_bit(b, inst, *src.get(1)?)?;
                let (na, nc) = (b.logical_not(bool_, a), b.logical_not(bool_, c));
                match op {
                    "and" => b.logical_and(bool_, a, c),
                    "or" => b.logical_or(bool_, a, c),
                    "andn2" => b.logical_and(bool_, a, nc),
                    "orn2" => b.logical_or(bool_, a, nc),
                    "nand" => {
                        let x = b.logical_and(bool_, a, c);
                        b.logical_not(bool_, x)
                    }
                    "nor" => {
                        let x = b.logical_or(bool_, a, c);
                        b.logical_not(bool_, x)
                    }
                    _ => {
                        // xor: exactly one; xnor: both or neither.
                        let (p, q) = (b.logical_and(bool_, a, nc), b.logical_and(bool_, na, c));
                        let x = b.logical_or(bool_, p, q);
                        if op == "xnor" { b.logical_not(bool_, x) } else { x }
                    }
                }
            }
        };
        Some(self.bool_value(b, bit))
    }

    /// A mask operand as the lane's bit: a register's dword is non-zero, a constant's bit is the
    /// console lane's (inline negatives sign-extend to the high dword, literals zero-extend, as
    /// `high_dword` and the structure pass read them).
    fn mask_operand_bit(&mut self, b: &mut Builder, inst: &Inst, operand: Operand) -> Option<Id> {
        let constant = match operand {
            Operand::Const(c @ 128..=192) => Some(u64::from(c - 128)),
            Operand::Const(c @ 193..=208) => Some((192 - i64::from(c)) as u64),
            Operand::Literal(x) => Some(u64::from(x)),
            Operand::Const(_) => return None,
            _ => None,
        };
        if let Some(mask) = constant {
            return self.constant_lane_bit(b, mask);
        }
        let reg = super::operands::register_of(operand);
        let word = match inst.read(reg).and_then(|v| self.load_i32(b, v)) {
            Some(id) => id,
            None => b.constant_i32(0),
        };
        let zero = b.constant_i32(0);
        Some(b.inotequal(self.types.bool_, word, zero))
    }
}
