//! Span and pre-body scalar restoration helpers for `cut::listed`
//! (used by wave32 two-level BVH walks whose exit `X` is a shared merge block
//! past another walk, and whose candidate body reads a hoisted scalar constant
//! or top-level instance SGPR).

use super::asm;
use crate::gfx10::Instruction;
use crate::ir::Program;
use crate::rt_tables;

/// Contiguous byte span end of walk `[entry, exit)`: equals `exit` for contiguous walks,
/// or the end offset of the last block reachable from `entry` without passing `exit` when
/// the walk jumps via `s_branch exit` past unrelated blocks (e.g. a sibling walk).
pub(super) fn span_end(p: &Program, raw: &[Instruction], entry: usize, exit: usize) -> usize {
    let Some(e) = p.blocks.iter().position(|b| b.offset == entry) else { return exit };
    let Some(x) = p.blocks.iter().position(|b| b.offset == exit) else { return exit };
    let mut w = vec![false; p.blocks.len()];
    let mut work = vec![e];
    w[e] = true;
    while let Some(b) = work.pop() {
        for s in p.blocks[b].exit.successors() {
            if s != x && !w[s] {
                w[s] = true;
                work.push(s);
            }
        }
    }
    let mut max_end = entry;
    for (b, blk) in p.blocks.iter().enumerate() {
        if !w[b] {
            continue;
        }
        let end = blk
            .insts
            .last()
            .map(|last| {
                let len = raw
                    .iter()
                    .find(|i| i.offset == last.machine.offset)
                    .map_or(4, |i| 4 * i.words.len());
                last.machine.offset + len
            })
            .unwrap_or(blk.offset);
        if end > max_end {
            max_end = end;
        }
    }
    if max_end >= exit {
        return exit;
    }
    // Verify no block outside `w` lies inside `[entry, max_end)`.
    let contiguous = p
        .blocks
        .iter()
        .enumerate()
        .all(|(b, blk)| w[b] || !(entry..max_end).contains(&blk.offset));
    if contiguous { max_end } else { exit }
}

/// Encodes `s_mov_b32 s, val` (1 dword for inline constants `-16..=64`, 2 dwords otherwise).
pub(super) fn s_mov_const(s: u8, val: u32) -> Vec<u32> {
    if val <= 64 {
        vec![asm::s_mov(u32::from(s), asm::int(val))]
    } else if (val as i32) >= -16 && (val as i32) < 0 {
        vec![asm::s_mov(u32::from(s), 192 + (-(val as i32)) as u32)]
    } else {
        // SOP1 `s_mov_b32 s_dst, literal`: src0 = 255 (0xFF), followed by literal word.
        vec![asm::s_mov(u32::from(s), 255), val]
    }
}

/// Pre-body scalar setup `(hoisted_consts, cmp_instance_sgprs, kind_select_nop)` for `site`.
pub(super) fn body_extras(
    p: &Program,
    site: &rt_tables::Site,
) -> (Vec<(u8, u32)>, Vec<u8>, Option<usize>) {
    rt_tables::body_pre::extras_for_cut(p, site)
}

/// Non-waterfall `v_readfirstlane_b32 s_idx, v_idx` inside candidate body `[c, j)`.
/// Single-block waterfall loops (`s_andn2_wrexec` + `s_cbranch_execnz`) are kept as-is
/// because they already execute per distinct descriptor index; bare reads are replaced
/// with `Op::OwnLane` so each lane reads its own descriptor.
pub(super) fn bare_body_rfl(p: &Program, c: usize, j: usize) -> Vec<(usize, u8)> {
    use crate::gfx10::{Fields, Operand};
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        let in_body: Vec<_> = block
            .insts
            .iter()
            .filter(|i| (c..j).contains(&i.machine.offset))
            .collect();
        if in_body.is_empty() {
            continue;
        }
        let is_waterfall = block.exit.successors().contains(&b)
            && in_body.last().is_some_and(|i| i.name() == "s_cbranch_execnz")
            && in_body.iter().any(|i| i.name().starts_with("s_andn2_wrexec"));
        if is_waterfall {
            continue;
        }
        for inst in in_body {
            if inst.name() == "v_readfirstlane_b32"
                && let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector { reg, dwords: 1 }) = v.src.first()
            {
                out.push((inst.machine.offset, *reg));
            }
        }
    }
    out
}
