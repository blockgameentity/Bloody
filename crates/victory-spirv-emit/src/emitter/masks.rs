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

use victory_spirv::det::{HashMap, HashSet};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// Tracks SGPR pairs (`s[code:code+1]`) that flow into `s_bcnt1_i32_b64`.
///
/// In this emitter, `EXEC`, `VCC`, and `v_cmp_*` destinations hold a per-lane
/// `0`/`1` boolean rather than a 64-bit wave bitmask. DXC's `WaveActiveCountBits`
/// inside `if (WaveIsFirstLane())` emits `s_mov_b64 s[d:d+1], exec`, narrows
/// `EXEC` to one lane, and runs `s_bcnt1_i32_b64 s_out, s[d:d+1]` inside the
/// 1-lane branch. Computing `OpGroupNonUniformBallotBitCount(Reduce)` at the
/// wave-mask write site (while all active lanes are still together) and caching
/// it in a shadow `(popcnt_var, valid_var)` pair preserves the true wave count
/// across control-flow narrowing while falling back to `OpBitCount(lo)+OpBitCount(hi)`
/// for ordinary 64-bit integers.
#[derive(Default)]
pub(crate) struct WaveMaskBcnt {
    tracked: HashSet<u8>,
    vars: HashMap<u8, (Id, Id)>,
}

impl WaveMaskBcnt {
    const MASK_PROP_OPS: &'static [&'static str] = &[
        "s_mov_b64",
        "s_wqm_b64",
        "s_not_b64",
        "s_and_b64",
        "s_or_b64",
        "s_xor_b64",
        "s_andn2_b64",
        "s_orn2_b64",
        "s_nand_b64",
        "s_nor_b64",
        "s_xnor_b64",
        "s_cselect_b64",
    ];

    /// The `_b64` name of a lane-width mask move/op: the name itself in a wave64 program, the
    /// `_b32` form's `_b64` twin in a wave32 one (a wave32 lane mask is one dword).
    pub(crate) fn lane_op(name: &str, wave64: bool) -> Option<&'static str> {
        let wide = match name.strip_suffix("_b32") {
            Some(stem) if !wave64 => format!("{stem}_b64"),
            _ if wave64 => name.to_owned(),
            _ => return None,
        };
        Self::MASK_PROP_OPS.iter().copied().find(|op| *op == wide)
    }

    /// Whether `name` counts a lane mask of the program's width: `s_bcnt1_i32_b64` in a wave64
    /// program, `s_bcnt1_i32_b32` in a wave32 one (`IrradianceCache_Schedule` 9ca8a3e75e4cb80e
    /// counted a saved `exec_lo` inside its one-lane branch as 1, not as the wave's lanes).
    pub(crate) fn lane_count(name: &str, wave64: bool) -> bool {
        if wave64 { name == "s_bcnt1_i32_b64" } else { name == "s_bcnt1_i32_b32" && super::mask_bits::wave32_counts() }
    }

    pub(crate) fn from_program(ir: &Program) -> Self {
        Self::from_program_except(ir, &Default::default())
    }

    /// Whether SGPR pair `code` keeps write-time counts.
    pub(crate) fn tracks(&self, code: u8) -> bool {
        self.tracked.contains(&code)
    }

    /// [`Self::from_program`] with the counts at `sites` (`(block, instruction)`) left out:
    /// those are counted where they stand ([`super::bcnt_site`]).
    pub(crate) fn from_program_except(ir: &Program, sites: &HashSet<(usize, usize)>) -> Self {
        let mut tracked = HashSet::default();
        for (bi, block) in ir.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                if Self::lane_count(inst.name(), ir.wave64)
                    && !sites.contains(&(bi, ii))
                    && let Fields::Sop { src, .. } = &inst.fields
                    && let Some(Operand::Scalar { code, .. }) = src.first()
                    && *code != victory_shader::ir::EXEC
                {
                    tracked.insert(*code);
                }
            }
        }
        if tracked.is_empty() {
            return Self::default();
        }
        // Transitive backwards closure through 64-bit scalar mask moves/ops.
        loop {
            let mut added = false;
            for block in &ir.blocks {
                for inst in &block.insts {
                    if Self::lane_op(inst.name(), ir.wave64).is_none() {
                        continue;
                    }
                    let Fields::Sop { dst, src, .. } = &inst.fields else {
                        continue;
                    };
                    let Some(Operand::Scalar { code: d, .. }) = *dst else {
                        continue;
                    };
                    if !tracked.contains(&d) {
                        continue;
                    }
                    for &op in src {
                        if let Operand::Scalar { code: s, .. } = op
                            && s != victory_shader::ir::EXEC
                            && tracked.insert(s)
                        {
                            added = true;
                        }
                    }
                }
            }
            if !added {
                break;
            }
        }
        Self { tracked, vars: HashMap::default() }
    }
}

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
        let zero = b.constant_i32(0);
        let pred = b.inotequal(self.types.bool_, old, zero);
        self.record_wave_mask_ballot(b, dst, pred);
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

    /// Declares and zero-initializes shadow `(popcnt, is_wave_mask)` variables
    /// in the entry block for every SGPR pair flowing into `s_bcnt1_i32_b64`.
    pub(crate) fn init_wave_mask_bcnt(&mut self, b: &mut Builder) {
        if self.wave_mask_bcnt.tracked.is_empty() {
            return;
        }
        let mut codes: Vec<u8> = self.wave_mask_bcnt.tracked.iter().copied().collect();
        codes.sort_unstable();
        let zero = b.constant_i32(0);
        let f = b.constant_bool(false);
        for code in codes {
            let popcnt_var = self.new_variable(b, self.types.i32_);
            let valid_var = self.new_variable(b, self.types.bool_);
            b.store(popcnt_var, zero);
            b.store(valid_var, f);
            self.wave_mask_bcnt.vars.insert(code, (popcnt_var, valid_var));
        }
    }

    /// Computes `OpGroupNonUniformBallotBitCount(Reduce)` of `pred_bool` and
    /// stores it as the wave-mask popcount for `dst` (when `dst` is tracked).
    pub(crate) fn record_wave_mask_ballot(&mut self, b: &mut Builder, dst: Reg, pred_bool: Id) {
        let Reg::S(code) = dst else {
            return;
        };
        let Some(&(popcnt_var, valid_var)) = self.wave_mask_bcnt.vars.get(&code) else {
            return;
        };
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(u32_, 4);
        let ballot = b.group_ballot(uvec4, group, pred_bool);
        // GroupOperation::Reduce = 0.
        let count = b.group_ballot_bit_count(u32_, group, 0, ballot);
        let count = self.wave_count_total(b, count);
        let count_i32 = b.bitcast(i32_, count);
        b.store(popcnt_var, count_i32);
        let t = b.constant_bool(true);
        b.store(valid_var, t);
    }

    /// Whether SGPR pair `code` flows into an `s_bcnt1_i32_b64` and so keeps a
    /// shadow population count.
    pub(crate) fn wave_mask_tracks(&self, code: u8) -> bool {
        self.wave_mask_bcnt.tracked.contains(&code)
    }

    /// Marks a tracked SGPR pair as no longer holding a wave mask (called on
    /// every plain register write; wave-mask producers re-set it right after).
    pub(crate) fn clear_wave_mask(&mut self, b: &mut Builder, reg: Reg) {
        let Reg::S(code) = reg else {
            return;
        };
        let Some(&(_, valid_var)) = self.wave_mask_bcnt.vars.get(&code) else {
            return;
        };
        let f = b.constant_bool(false);
        b.store(valid_var, f);
    }

    fn operand_wave_mask_valid(&self, b: &mut Builder, op: Operand) -> Option<Id> {
        let Operand::Scalar { code, .. } = op else {
            return None;
        };
        if code == victory_shader::ir::EXEC || code == victory_shader::ir::VCC {
            return Some(b.constant_bool(true));
        }
        let &(_, valid_var) = self.wave_mask_bcnt.vars.get(&code)?;
        Some(b.load(self.types.bool_, valid_var))
    }

    /// Prepares a `(popcnt_i32, valid_bool)` update before `store_i32` clears
    /// `dst`'s validity flag (so in-place ops like `s_not_b64 s[48:49], s[48:49]`
    /// still read `dst`'s prior wave-mask status).
    pub(crate) fn prepare_wave_mask_from_scalar(
        &mut self,
        b: &mut Builder,
        name: &str,
        dst: Reg,
        result_lo: Id,
        first: Operand,
        second: Option<Operand>,
    ) -> Option<(u8, Id, Id)> {
        let Reg::S(code) = dst else {
            return None;
        };
        let op = WaveMaskBcnt::lane_op(name, self.ir.wave64);
        if op.is_none() || !self.wave_mask_bcnt.vars.contains_key(&code) {
            return None;
        }
        // Direct copy from another tracked SGPR pair preserves its pre-narrowed
        // ballot count even if the copy runs inside a narrowed branch.
        if op == Some("s_mov_b64")
            && let Operand::Scalar { code: src_code, .. } = first
            && src_code != victory_shader::ir::EXEC
            && src_code != victory_shader::ir::VCC
            && let Some(&(src_popcnt, src_valid)) = self.wave_mask_bcnt.vars.get(&src_code)
        {
            let cnt = b.load(self.types.i32_, src_popcnt);
            let valid = b.load(self.types.bool_, src_valid);
            return Some((code, cnt, valid));
        }
        let v1 = self.operand_wave_mask_valid(b, first);
        let v2 = second.and_then(|op| self.operand_wave_mask_valid(b, op));
        let is_mask = match (v1, v2) {
            (Some(a), Some(c)) => b.logical_or(self.types.bool_, a, c),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return None,
        };
        let zero = b.constant_i32(0);
        let pred = b.inotequal(self.types.bool_, result_lo, zero);
        let u32_ = self.types.u32_;
        let i32_ = self.types.i32_;
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(u32_, 4);
        let ballot = b.group_ballot(uvec4, group, pred);
        let count = b.group_ballot_bit_count(u32_, group, 0, ballot);
        let count = self.wave_count_total(b, count);
        let count_i32 = b.bitcast(i32_, count);
        Some((code, count_i32, is_mask))
    }

    /// Commits a wave-mask update prepared by [`Self::prepare_wave_mask_from_scalar`].
    pub(crate) fn apply_wave_mask_update(&self, b: &mut Builder, update: Option<(u8, Id, Id)>) {
        let Some((code, count_i32, is_mask)) = update else {
            return;
        };
        if let Some(&(popcnt_var, valid_var)) = self.wave_mask_bcnt.vars.get(&code) {
            b.store(popcnt_var, count_i32);
            b.store(valid_var, is_mask);
        }
    }

    /// Selects the cached wave-mask popcount when `a_reg` holds a tracked wave
    /// mask, falling back to `int_cnt` (`OpBitCount(lo) + OpBitCount(hi)`) for
    /// ordinary 64-bit integers.
    pub(crate) fn select_wave_mask_bcnt(
        &self,
        b: &mut Builder,
        a_reg: Operand,
        int_cnt: Id,
    ) -> Id {
        let Operand::Scalar { code, .. } = a_reg else {
            return int_cnt;
        };
        let Some(&(popcnt_var, valid_var)) = self.wave_mask_bcnt.vars.get(&code) else {
            return int_cnt;
        };
        let is_mask = b.load(self.types.bool_, valid_var);
        let mask_cnt = b.load(self.types.i32_, popcnt_var);
        b.select(self.types.i32_, is_mask, mask_cnt, int_cnt)
    }
}
