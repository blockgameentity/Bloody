//! `VICTORY_MASK_HALVES` (keyed; on by default, `=0` = old): half a wave64 lane mask that is copied and then used as a
//! number is the wave's word.
//!
//! RDNA2 ISA: a VOP3 compare writes one bit per lane to an SGPR pair, and `s_mov_b32` / `s_cselect_b32` copy 32 of them.
//! `tiled_lighting:CS_ClusterLightsWorldSpace` (993228c80de75c41) tests 64 lights at once, one a lane, and goes over the
//! bits of each half: `v_cmp_ne_u32 s[26:27]`, `s_mov_b32 s40, s26`, `s_cmp_lg_u32 s40, 0`, `s_ff1_i32_b32 s0, s40`,
//! `s_xor_b32`. [`super::mask_words`] took every move of a mask for a move of the lane's own bit, so `s40` was 1 in the
//! lanes whose light had passed and 0 in the others: a cluster kept no light but the first of each 32.
//!
//! A move counts as a read of the word if nothing made from it is a mask again (half of a pair that structurisation
//! knows, EXEC, a `v_writelane_b32` that may spill it, a register read as a lane mask: [`reads_mask`]) and something
//! else than such moves reads it. A copy read both ways stays the lane's bit, so its number is wrong, as before.
//! On a 32-lane host the other half's word needs the exact plan (`lane_exact`), which this rule does not ask for: the two
//! archive programs it changes (993228c8, e7f24940) have it.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Inst, Program, Reg, Value};
use victory_shader::structure::Structured;
use victory_spirv::builder::Builder;
use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::module::Id;

use super::Emitter;
use super::mask_words::mask_op;

fn enabled() -> bool {
    std::env::var_os("VICTORY_MASK_HALVES").is_none_or(|v| v != "0")
}

/// Whether `inst` takes `v` for lane bits: two halves moved apart and used as a pair again (`v_cndmask_b32 .., s[6:7]`,
/// `s_and_saveexec_b64 .., s[6:7]`) are no mask structurisation lists, and such a reader asks if the register is 0.
fn reads_mask(inst: &Inst, v: Value) -> bool {
    let name = inst.name();
    if name.starts_with("s_cbranch_vcc") || mask_op(name, true).is_some() {
        return true;
    }
    let Fields::Valu(f) = &inst.fields else { return false };
    let fmas = name.starts_with("v_div_fmas");
    if !(fmas || name.starts_with("v_cndmask") || name.contains("_co_ci_")) {
        return false;
    }
    // The other operands are numbers; `v_div_fmas` has three and reads VCC.
    let numbers = if fmas { 3 } else { 2 };
    let number = |r: Reg| f.src.iter().take(numbers).any(|o| matches!(*o, Operand::Scalar { code, .. } if Reg::S(code) == r));
    inst.reads.iter().any(|r| r.1 == v && !number(r.0))
}

/// `(block, instruction)` of each `_b32` move of half a mask whose result is only ever a number.
pub(super) fn read_as_numbers(ir: &Program, st: &Structured) -> HashSet<(usize, usize)> {
    let mut out = HashSet::default();
    if !ir.wave64 || !enabled() {
        return out;
    }
    let is_mask = |v: &Value| st.masks.contains_key(v) || st.highs.contains_key(v);
    let mut readers: HashMap<Value, Vec<(usize, usize)>> = HashMap::default();
    let mut joins: HashMap<Value, Vec<Value>> = HashMap::default();
    let mut moves = Vec::new();
    for (b, block) in ir.blocks.iter().enumerate() {
        for phi in &block.phis {
            phi.args.iter().for_each(|a| joins.entry(*a).or_default().push(phi.value));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            inst.reads.iter().for_each(|r| readers.entry(r.1).or_default().push((b, i)));
            let copies = matches!(inst.name(), "s_mov_b32" | "s_cselect_b32");
            let half = |r: &(Reg, Value)| is_mask(&r.1) && !matches!(r.0, Reg::S(c) if c == EXEC || c == EXEC + 1);
            if copies && inst.reads.iter().any(half) {
                moves.push((b, i));
            }
        }
    }
    'moves: for site in moves {
        let made = |(b, i): (usize, usize)| ir.blocks[b].insts[i].writes.iter().filter(|w| w.0 != Reg::Scc);
        let mut work: Vec<Value> = made(site).map(|w| w.1).collect();
        if made(site).any(|w| matches!(w.0, Reg::S(c) if c == EXEC || c == EXEC + 1)) {
            continue;
        }
        let (mut seen, mut number) = (HashSet::default(), false);
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if is_mask(&v) {
                continue 'moves;
            }
            work.extend(joins.get(&v).into_iter().flatten());
            for &at in readers.get(&v).into_iter().flatten() {
                let inst = &ir.blocks[at.0].insts[at.1];
                if inst.name() == "v_writelane_b32" || reads_mask(inst, v) {
                    continue 'moves;
                }
                if mask_op(inst.name(), false).is_none() {
                    number = true;
                } else if made(at).any(|w| matches!(w.0, Reg::S(c) if c == EXEC || c == EXEC + 1)) {
                    continue 'moves;
                } else {
                    work.extend(made(at).map(|w| w.1));
                }
            }
        }
        if number {
            out.insert(site);
        }
    }
    out
}

/// A register pair may lose one half of its mask while the other is still read, so each half is kept for itself.
impl Emitter<'_> {
    pub(super) fn init_half_holds(&mut self, b: &mut Builder, code: u8) {
        if self.mask_words.halves.is_empty() {
            return;
        }
        let holds = (self.new_variable(b, self.types.bool_), self.new_variable(b, self.types.bool_));
        let no = b.constant_bool(false);
        b.store(holds.0, no);
        b.store(holds.1, no);
        self.mask_words.half_holds.insert(code, holds);
    }

    /// SGPR `code` was written by something that is no mask: the low half of its own pair, the high one of the pair below.
    pub(super) fn clear_half_holds(&mut self, b: &mut Builder, code: u8) {
        let low = self.mask_words.half_holds.get(&code).map(|h| h.0);
        let high = code.checked_sub(1).and_then(|c| self.mask_words.half_holds.get(&c)).map(|h| h.1);
        for holds in [low, high].into_iter().flatten() {
            let no = b.constant_bool(false);
            b.store(holds, no);
        }
    }

    pub(super) fn set_half_holds(&mut self, b: &mut Builder, code: Option<u8>) {
        if let Some(&(low, high)) = code.and_then(|c| self.mask_words.half_holds.get(&c)) {
            let yes = b.constant_bool(true);
            b.store(low, yes);
            b.store(high, yes);
        }
    }

    /// The words a move of half a mask reads from the pair at `base`; `found` at every other read.
    pub(super) fn half_alone(&mut self, b: &mut Builder, inst: &Inst, base: u8, found: (Id, Id)) -> (Id, Id) {
        let words = &self.mask_words;
        if !words.halves.contains(&self.site) || words.here.contains(&self.site) {
            return found;
        }
        let (Some(&(lo, hi, _)), Some(&holds)) = (words.vars.get(&base), words.half_holds.get(&base)) else { return found };
        let mut half = |b: &mut Builder, code: u8, word: Id, holds: Id, found: Id| {
            let Some(raw) = inst.read(Reg::S(code)).and_then(|v| self.load_i32(b, v)) else { return found };
            let holds = b.load(self.types.bool_, holds);
            let word = b.load(self.types.i32_, word);
            b.select(self.types.i32_, holds, word, raw)
        };
        (half(b, base, lo, holds.0, found.0), half(b, base + 1, hi, holds.1, found.1))
    }
}
