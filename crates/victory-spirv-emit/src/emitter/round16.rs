//! The round mode of 16-bit float results (`VICTORY_MODE_ROUND`, on unless `0`).
//!
//! Console semantics: `MODE` bits 3:2 are the rounding mode of `f16`/`f64` results (0 nearest even,
//! 1 +inf, 2 -inf, 3 toward zero). Every program of the archive starts at 0 (`FLOAT_MODE` 0xc0), and
//! the only run-time writes are `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2)` (census
//! `archdiff::tests_float_mode`, 2026-12-12): 3 in 390 pixel programs (around their 16-bit work),
//! back to 0 in 571 compute, 127 mesh, 456 pixel and 18 vertex programs. Until now every narrowing of
//! a float to 16 bits here was `PackHalf2x16` (nearest even) whatever the program had set, so the
//! results written between such a write and the restore were up to one half-ulp high.
//!
//! The mode is a forward constant dataflow over the program's blocks: nearest even at entry,
//! then as `s_round_mode` / `s_setreg_*` of the field set it on the way; `None` where paths that
//! set it differently join or the written value is not a constant. Only mode 3 changes the
//! translation (`Emitter::narrow_toward_zero`); `None`, 1 and 2 stay nearest even (the title has
//! neither 1 nor 2). A program with no `MODE` write has no plan and its translation is unchanged.
//!
//! Ported from vodka/larp (GPL-3.0, skuza-oss/vodka): `round16_after` / `round16` in
//! `crates/larp-shader/src/emit/lower.rs` (vodka lowers its DXIL f16 narrowing with the same
//! `mode16 == Some(3)` test, `Lower::f16_narrow`).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program};

/// `VICTORY_MODE_ROUND` (on unless `0`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_MODE_ROUND").is_none_or(|v| v != "0")
}

/// The round mode of 16-bit results (MODE bits 3:2) after `inst`, from `mode` before it (`None`: not
/// known).
pub(crate) fn after(inst: &Inst, mode: Option<u8>) -> Option<u8> {
    match (inst.name(), &inst.fields) {
        ("s_round_mode", Fields::Sopp { imm }) => Some((imm >> 2 & 3) as u8),
        ("s_setreg_imm32_b32" | "s_setreg_b32", Fields::Sop { src, imm: Some(h), .. }) => {
            let (id, off, size) = (u32::from(*h) & 0x3F, u32::from(*h) >> 6 & 0x1F, (u32::from(*h) >> 11 & 0x1F) + 1);
            // Register 1 is MODE; a write that misses bits 3:2 leaves them.
            if id != 1 || off >= 4 || off + size <= 2 {
                return mode;
            }
            match src.first() {
                Some(&Operand::Literal(x)) if off <= 2 && off + size >= 4 => Some((x >> (2 - off) & 3) as u8),
                _ => None,
            }
        }
        _ => mode,
    }
}

/// Whether `inst` writes the MODE register's rounding field at all.
fn writes_mode(inst: &Inst) -> bool {
    matches!(inst.name(), "s_round_mode" | "s_setreg_imm32_b32" | "s_setreg_b32")
}

/// The mode before every instruction (`plan[block][index]`), or `None` for a program that never writes
/// the field (all nearest even) or with the switch off.
pub(crate) fn plan(p: &Program) -> Option<Vec<Vec<Option<u8>>>> {
    if !enabled() || !p.blocks.iter().any(|b| b.insts.iter().any(writes_mode)) {
        return None;
    }
    // None: not reached yet; Some(m): reached with mode m (m None: not known).
    let mut entry: Vec<Option<Option<u8>>> = vec![None; p.blocks.len()];
    entry[0] = Some(Some(0));
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        let Some(mut m) = entry[b] else { continue };
        for inst in &p.blocks[b].insts {
            m = after(inst, m);
        }
        for s in p.blocks[b].exit.successors() {
            let new = match entry[s] {
                None => Some(m),
                Some(old) if old == m => continue,
                Some(_) => Some(None),
            };
            if entry[s] != new {
                entry[s] = new;
                work.push(s);
            }
        }
    }
    Some(
        p.blocks
            .iter()
            .enumerate()
            .map(|(b, blk)| {
                // A block never reached keeps nearest even.
                let mut m = entry[b].unwrap_or(Some(0));
                blk.insts
                    .iter()
                    .map(|inst| {
                        let here = m;
                        m = after(inst, m);
                        here
                    })
                    .collect()
            })
            .collect(),
    )
}

impl super::Emitter<'_> {
    /// Whether the instruction being emitted rounds its 16-bit float results toward zero.
    pub(crate) fn rounds_16_toward_zero(&self) -> bool {
        let (b, i) = self.site;
        self.round16.as_ref().and_then(|p| p.get(b)).and_then(|blk| blk.get(i)).is_some_and(|m| *m == Some(3))
    }
}
